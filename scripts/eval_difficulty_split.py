
#!/usr/bin/env python3

import sys, os, json, argparse

from collections import defaultdict

os.environ['HF_HUB_OFFLINE'] = '1'

os.environ['TRANSFORMERS_OFFLINE'] = '1'

sys.path.insert(0, os.path.expanduser('~/project/verl-agent'))



from vllm import LLM, SamplingParams

from agent_system.environments.env_package.alfworld import envs

from agent_system.environments.env_manager import AlfWorldEnvironmentManager

from agent_system.environments.env_package.alfworld import alfworld_projection



MODEL_PATH = os.path.expanduser("~/data/verl-agent/sft/checkpoints/global_step_9")

ALF_CONFIG = os.path.expanduser("~/project/verl-agent/agent_system/environments/env_package/alfworld/configs/config_tw_eval.yaml")

MAX_STEPS = 50



def build_chat_prompt(obs_text, tokenizer):

    messages = [

        {"role": "system", "content": "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."},

        {"role": "user", "content": obs_text}

    ]

    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)



def classify_task(gamefile):

    if not gamefile: return "unknown"

    for t in ["pick_two_obj_and_place", "look_at_obj_in_light", "pick_clean_then_place_in_recep",

              "pick_heat_then_place_in_recep", "pick_cool_then_place_in_recep", "pick_and_place_simple"]:

        if t in gamefile: return t

    return "unknown"



def save_results(game_results, output_path, round_num):

    result = {}

    for gf, data in game_results.items():

        result[gf] = {

            "success_rate": data["success"] / data["total"] if data["total"] > 0 else 0,

            "success": data["success"],

            "total": data["total"],

            "task_type": data["task_type"]

        }

    with open(output_path, 'w') as f:

        json.dump(result, f, indent=2)

    easy = sum(1 for v in result.values() if v["success_rate"] >= 0.5)

    medium = sum(1 for v in result.values() if 0 < v["success_rate"] < 0.5)

    hard = sum(1 for v in result.values() if v["success_rate"] == 0)

    print(f">>> Saved after round {round_num}: {len(result)} games, Easy={easy}, Medium={medium}, Hard={hard}")



def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--rounds", type=int, default=4)

    parser.add_argument("--output", type=str, required=True)

    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()



    output_path = os.path.expanduser(f"~/data/verl-agent/sft/{args.output}")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)



    print(f">>> Loading model")

    llm = LLM(model=MODEL_PATH, tensor_parallel_size=1, gpu_memory_utilization=0.85,

              dtype="bfloat16", enforce_eager=False, max_model_len=4096)

    tokenizer = llm.get_tokenizer()

    sampling_params = SamplingParams(temperature=0.4, top_p=0.95, max_tokens=512, stop=["<|im_end|>"])



    print(f">>> Building env with seed={args.seed}...")

    alfworld_envs = envs.AlfworldEnvs(alf_config_path=ALF_CONFIG, seed=args.seed, env_num=1, group_n=1, is_train=True)

    env_manager = AlfWorldEnvironmentManager(alfworld_envs, alfworld_projection, "alfworld/AlfredTWEnv")



    total_games = 3553

    game_results = defaultdict(lambda: {"success": 0, "total": 0, "task_type": ""})



    for round_idx in range(args.rounds):

        print(f"\n>>> === Round {round_idx + 1}/{args.rounds} ===")

        for game_idx in range(total_games):

            obs, infos = env_manager.reset()

            gamefile = infos[0].get("extra.gamefile", "unknown")

            task_type = classify_task(gamefile)

            game_results[gamefile]["task_type"] = task_type

            game_results[gamefile]["total"] += 1



            done = False

            for step in range(MAX_STEPS):

                if done: break

                prompt = obs["text"][0]

                chat_prompt = build_chat_prompt(prompt, tokenizer)

                output = llm.generate([chat_prompt], sampling_params, use_tqdm=False)

                response = output[0].outputs[0].text

                obs, rewards, dones, infos = env_manager.step([response])

                if dones[0]: done = True



            won = float(infos[0].get("won", 0)) > 0.5

            if won: game_results[gamefile]["success"] += 1



            if (game_idx + 1) % 100 == 0:

                print(f"    Round {round_idx + 1}, Game {game_idx + 1}/{total_games}")



        save_results(game_results, output_path, round_idx + 1)



    print(f"\n>>> All done!")

    for remote in alfworld_envs.parent_remotes:

        remote.send(('close', None))



if __name__ == "__main__":

    main()

