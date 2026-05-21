#!/usr/bin/env python3
"""
用 SFT 模型评估全部 3553 个训练 game 的难度。
顺序遍历所有 game，每个 game 跑 8 次，记录成功率。
输出 game_difficulty.json
"""
import sys, os, json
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
OUTPUT_FILE = os.path.expanduser("~/data/verl-agent/sft/game_difficulty.json")
MAX_STEPS = 50
NUM_ROUNDS = 8  # 每个 game 跑 8 次

def build_chat_prompt(obs_text, tokenizer):
    messages = [
        {"role": "system", "content": "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."},
        {"role": "user", "content": obs_text}
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

def main():
    print(f">>> Loading model: {MODEL_PATH}")
    llm = LLM(
        model=MODEL_PATH,
        tensor_parallel_size=1,
        gpu_memory_utilization=0.85,
        dtype="bfloat16",
        enforce_eager=False,
        max_model_len=4096,
    )
    tokenizer = llm.get_tokenizer()
    sampling_params = SamplingParams(
        temperature=0.4, top_p=0.95, max_tokens=512, stop=["<|im_end|>"]
    )

    print(f">>> Building ALFWorld env...")
    alfworld_envs = envs.AlfworldEnvs(
        alf_config_path=ALF_CONFIG,
        seed=42,
        env_num=1,
        group_n=1,
        is_train=True,
    )
    env_manager = AlfWorldEnvironmentManager(alfworld_envs, alfworld_projection, "alfworld/AlfredTWEnv")

    # 获取 game 总数
    # 从环境子进程获取不到，但我们知道是 3553
    total_games = 3553
    print(f">>> Total games: {total_games}")
    print(f">>> Rounds per game: {NUM_ROUNDS}")
    print(f">>> Total episodes: {total_games * NUM_ROUNDS}")

    # 记录每个 game 的成功次数
    game_results = defaultdict(lambda: {"success": 0, "total": 0, "task_type": ""})

    for round_idx in range(NUM_ROUNDS):
        print(f"\n>>> === Round {round_idx + 1}/{NUM_ROUNDS} ===")
        for game_idx in range(total_games):
            # reset 环境（顺序遍历）
            obs, infos = env_manager.reset()
            gamefile = infos[0].get("extra.gamefile", "unknown")

            # 识别任务类型
            task_type = "unknown"
            for t in ["pick_two_obj_and_place", "look_at_obj_in_light",
                       "pick_clean_then_place_in_recep", "pick_heat_then_place_in_recep",
                       "pick_cool_then_place_in_recep", "pick_and_place_simple"]:
                if t in gamefile:
                    task_type = t
                    break

            game_results[gamefile]["task_type"] = task_type
            game_results[gamefile]["total"] += 1

            # 跑一个 episode
            done = False
            for step in range(MAX_STEPS):
                if done:
                    break
                prompt = obs["text"][0]
                chat_prompt = build_chat_prompt(prompt, tokenizer)
                output = llm.generate([chat_prompt], sampling_params, use_tqdm=False)
                response = output[0].outputs[0].text

                obs, rewards, dones, infos = env_manager.step([response])
                if dones[0]:
                    done = True

            # 检查是否成功
            won = float(infos[0].get("won", 0)) > 0.5
            if won:
                game_results[gamefile]["success"] += 1

            if (game_idx + 1) % 100 == 0:
                print(f"    Round {round_idx + 1}, Game {game_idx + 1}/{total_games}")

    # 计算成功率并划分难度
    difficulty_data = {}
    easy_count = 0
    medium_count = 0
    hard_count = 0

    for gamefile, data in game_results.items():
        success_rate = data["success"] / data["total"]
        if success_rate >= 0.5:
            difficulty = "easy"
            easy_count += 1
        elif success_rate > 0:
            difficulty = "medium"
            medium_count += 1
        else:
            difficulty = "hard"
            hard_count += 1

        difficulty_data[gamefile] = {
            "success_rate": success_rate,
            "success": data["success"],
            "total": data["total"],
            "difficulty": difficulty,
            "task_type": data["task_type"]
        }

    # 保存
    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    with open(OUTPUT_FILE, 'w') as f:
        json.dump(difficulty_data, f, indent=2)

    print(f"\n>>> Results saved to {OUTPUT_FILE}")
    print(f">>> Easy: {easy_count}, Medium: {medium_count}, Hard: {hard_count}")
    print(f">>> Total games evaluated: {len(difficulty_data)}")

    # 按任务类型统计难度分布
    from collections import Counter
    type_difficulty = defaultdict(Counter)
    for gf, data in difficulty_data.items():
        type_difficulty[data["task_type"]][data["difficulty"]] += 1

    print(f"\n>>> Difficulty distribution by task type:")
    for task_type, counts in sorted(type_difficulty.items()):
        print(f"    {task_type}: easy={counts['easy']}, medium={counts['medium']}, hard={counts['hard']}")

    # 关闭环境
    for remote in alfworld_envs.parent_remotes:
        remote.send(('close', None))

if __name__ == "__main__":
    main()
