#!/usr/bin/env python3
"""
用 GiGPO-7B 模型在 ALFWorld 上跑 rollout，收集成功轨迹作为 SFT 数据。
"""
import os, sys, argparse
from collections import defaultdict
sys.path.insert(0, os.path.expanduser('~/project/verl-agent'))
import numpy as np
import pandas as pd
from vllm import LLM, SamplingParams
from agent_system.environments.env_package.alfworld import build_alfworld_envs, alfworld_projection
from agent_system.environments.env_manager import AlfWorldEnvironmentManager

MODEL_PATH = "$HOME/data/GiGPO-Qwen2.5-7B-Instruct-ALFWorld"
ALF_CONFIG = os.path.expanduser("~/project/verl-agent/agent_system/environments/env_package/alfworld/configs/config_tw.yaml")
OUTPUT_FILE = os.path.expanduser("~/data/verl-agent/sft/alfworld_sft.parquet")
TASK_TYPES = {1:"pick_and_place_simple",2:"look_at_obj_in_light",3:"pick_clean_then_place_in_recep",4:"pick_heat_then_place_in_recep",5:"pick_cool_then_place_in_recep",6:"pick_two_obj_and_place"}
SUCCESS_PER_TYPE = 15
ENV_NUM = 8
MAX_ROUNDS = 50
MAX_STEPS = 50

def build_chat_prompt(obs_text, tokenizer):
    messages = [{"role":"system","content":"You are Qwen, created by Alibaba Cloud. You are a helpful assistant."},{"role":"user","content":obs_text}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

def classify_task(gamefile):
    if not gamefile: return "unknown"
    for t in ["pick_two_obj_and_place","look_at_obj_in_light","pick_clean_then_place_in_recep","pick_heat_then_place_in_recep","pick_cool_then_place_in_recep","pick_and_place_simple"]:
        if t in gamefile: return t
    return "unknown"

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--success_per_type", type=int, default=SUCCESS_PER_TYPE)
    parser.add_argument("--env_num", type=int, default=ENV_NUM)
    parser.add_argument("--output", type=str, default=OUTPUT_FILE)
    parser.add_argument("--temperature", type=float, default=0.4)
    parser.add_argument("--max_rounds", type=int, default=MAX_ROUNDS)
    args = parser.parse_args()
    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    print(f">>> Loading model: {MODEL_PATH}")
    llm = LLM(model=MODEL_PATH, tensor_parallel_size=2, gpu_memory_utilization=0.85, dtype="bfloat16", enforce_eager=False, max_model_len=4096)
    tokenizer = llm.get_tokenizer()
    sampling_params = SamplingParams(temperature=args.temperature, top_p=0.95, max_tokens=512, stop=["<|im_end|>"])

    print(f">>> Building {args.env_num} ALFWorld envs...")
    envs = build_alfworld_envs(alf_config_path=ALF_CONFIG, seed=42, env_num=args.env_num, group_n=1, is_train=True)
    env_manager = AlfWorldEnvironmentManager(envs, alfworld_projection, "alfworld/AlfredTWEnv")

    success_count = defaultdict(int)
    collected_samples = []
    round_idx = 0

    while round_idx < args.max_rounds:
        if all(success_count[t] >= args.success_per_type for t in TASK_TYPES.values()):
            print(">>> All task types collected. Done.")
            break
        round_idx += 1
        print(f"\n>>> Round {round_idx}: {dict(success_count)}")

        result = env_manager.reset()
        obs, infos = (result if isinstance(result, tuple) else (result, [{}]*args.env_num))
        gamefiles = [info.get("extra.gamefile","") for info in infos]
        task_types_round = [classify_task(gf) for gf in gamefiles]
        print(f"    Tasks: {task_types_round}")

        trajectories = [[] for _ in range(args.env_num)]
        dones = [False]*args.env_num
        final_infos = list(infos)

        for step in range(MAX_STEPS):
            if all(dones): break
            prompts = obs["text"]
            active = [i for i in range(args.env_num) if not dones[i]]
            active_prompts = [build_chat_prompt(prompts[i], tokenizer) for i in active]
            outputs = llm.generate(active_prompts, sampling_params, use_tqdm=False)
            responses = [""]*args.env_num
            for idx, ai in enumerate(active):
                resp = outputs[idx].outputs[0].text
                responses[ai] = resp
                trajectories[ai].append({"prompt": prompts[ai], "response": resp})
            obs, rewards, new_dones, infos = env_manager.step(responses)
            for i in range(args.env_num):
                if not dones[i]: final_infos[i] = infos[i]
                if new_dones[i] and not dones[i]: dones[i] = True

        for i in range(args.env_num):
            won = float(final_infos[i].get("won", 0)) > 0.5
            task_type = task_types_round[i]
            if not won or task_type == "unknown" or success_count[task_type] >= args.success_per_type:
                continue
            for sd in trajectories[i]:
                collected_samples.append({"prompt":sd["prompt"],"response":sd["response"],"task_type":task_type})
            success_count[task_type] += 1
            print(f"    OK: type={task_type}, steps={len(trajectories[i])}")

    print(f"\n>>> Final: {dict(success_count)}")
    print(f">>> Total SFT samples: {len(collected_samples)}")
    if not collected_samples:
        print(">>> WARNING: No samples collected!")
        return
    df = pd.DataFrame(collected_samples)
    df.to_parquet(args.output, index=False)
    print(f">>> Saved: {args.output}")
    print("\n>>> Distribution:")
    print(df["task_type"].value_counts())

if __name__ == "__main__":
    main()
