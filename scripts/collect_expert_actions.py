#!/usr/bin/env python3
"""
用 HandCodedTWAgent expert 跑全部 3553 个训练 game，
收集每个 game 的 (observation, expert_action) 序列。
"""
import sys, os, json
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
sys.path.insert(0, os.path.expanduser('~/project/verl-agent'))

import textworld
from agent_system.environments.env_package.alfworld.alfworld.agents.environment.alfred_tw_env import (
    AlfredTWEnv, AlfredExpert, AlfredExpertType, AlfredDemangler, AlfredInfos
)
from agent_system.environments.env_package.alfworld import envs

ALF_CONFIG = os.path.expanduser(
    "~/project/verl-agent/agent_system/environments/env_package/alfworld/configs/config_tw_eval.yaml")
OUTPUT_FILE = os.path.expanduser("~/data/verl-agent/sft/expert_actions.json")
MAX_STEPS = 200

def classify_task(gamefile):
    if not gamefile: return "unknown"
    for t in ["pick_two_obj_and_place", "look_at_obj_in_light", "pick_clean_then_place_in_recep",
              "pick_heat_then_place_in_recep", "pick_cool_then_place_in_recep", "pick_and_place_simple"]:
        if t in gamefile: return t
    return "unknown"

def main():
    config = envs.load_config_file(ALF_CONFIG)
    config['env']['task_types'] = [1, 2, 3, 4, 5, 6]

    env_obj = AlfredTWEnv(config, train_eval='train')
    game_files = env_obj.game_files
    total_games = len(game_files)
    print(f">>> Total games: {total_games}")

    # 用 expert wrapper 注册环境
    alfred_demangler = AlfredDemangler(shuffle=False)
    expert = AlfredExpert(expert_type=AlfredExpertType.HANDCODED)
    wrappers = [alfred_demangler, AlfredInfos, expert]
    request_infos = textworld.EnvInfos(
        won=True, admissible_commands=True,
        extras=["gamefile", "expert_plan"]
    )

    env_id = textworld.gym.register_games(
        game_files, request_infos,
        batch_size=1, asynchronous=True,
        max_episode_steps=200, wrappers=wrappers
    )
    tw_env = textworld.gym.make(env_id)

    results = {}
    for game_idx in range(total_games):
        obs, infos = tw_env.reset()
        gamefile = infos["extra.gamefile"][0]
        task_type = classify_task(gamefile)

        trajectory = []
        done = False
        for step in range(MAX_STEPS):
            if done:
                break

            expert_plan = infos.get("extra.expert_plan", [["look"]])
            if isinstance(expert_plan, list) and len(expert_plan) > 0:
                if isinstance(expert_plan[0], list) and len(expert_plan[0]) > 0:
                    expert_action = expert_plan[0][0]
                elif isinstance(expert_plan[0], str):
                    expert_action = expert_plan[0]
                else:
                    expert_action = "look"
            else:
                expert_action = "look"

            observation_text = obs[0]

            trajectory.append({
                "step": step,
                "observation": observation_text,
                "expert_action": expert_action
            })

            obs, scores, dones, infos = tw_env.step([expert_action])
            done = dones[0]

        won = infos.get("won", [False])[0]
        results[gamefile] = {
            "task_type": task_type,
            "expert_success": bool(won),
            "num_steps": len(trajectory),
            "trajectory": trajectory
        }

        if (game_idx + 1) % 100 == 0:
            print(f"    Game {game_idx + 1}/{total_games}, expert_success={won}")

        if (game_idx + 1) % 500 == 0:
            with open(OUTPUT_FILE, 'w') as f:
                json.dump(results, f, indent=2)
            print(f"    >>> Intermediate save at game {game_idx + 1}")

    with open(OUTPUT_FILE, 'w') as f:
        json.dump(results, f, indent=2)

    success = sum(1 for v in results.values() if v["expert_success"])
    print(f"\n>>> Done! Total: {total_games}, Expert success: {success}, Fail: {total_games - success}")

    tw_env.close()

if __name__ == "__main__":
    main()
