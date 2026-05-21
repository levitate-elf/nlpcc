# Anonymous ALFWorld Curriculum RL

This repository contains the code and configuration for a double-blind submission on reinforcement learning for large language model agents in ALFWorld. The implementation builds on a `verl`-style PPO training loop, wraps ALFWorld/TextWorld environments, and uses difficulty-aware curriculum stages for training compact Qwen2.5 instruction models.

No author names, affiliations, or machine-specific absolute paths are included in this README. Paths below are written as placeholders and should be replaced locally.

## Main Results

![Main ALFWorld performance](assets/main_results.svg)

The figure reports ALFWorld success rates across six task types: pick-and-place, look-in-light, clean-and-place, heat-and-place, cool-and-place, and pick-two-and-place. The proposed curriculum RL setup improves the overall score to `92.6` for Qwen2.5-1.5B-Instruct and `93.8` for Qwen2.5-7B-Instruct.

## Repository Layout

```text
configs/   ALFWorld environment and difficulty-split configs
data/      Precomputed game difficulty annotations
envs/      ALFWorld environment wrapper and action projection
scripts/   Data preparation, difficulty evaluation, SFT collection, training, and evaluation scripts
assets/    README figures
```

## Method Overview

The training pipeline has four main parts:

1. Evaluate ALFWorld training games with an SFT policy to estimate per-game difficulty.
2. Split games into `easy`, `medium`, and `hard` groups using the JSON files in `data/`.
3. Train agents with curriculum RL: easy-only, easy+medium, then all games.
4. Evaluate checkpoints on the six ALFWorld task categories and report average success rate.

The environment wrapper in `envs/envs.py` runs ALFWorld subprocesses and returns text observations, rewards, done flags, and admissible commands. The action projection in `envs/projection.py` extracts `<think>...</think>` and `<action>...</action>` formatted responses, rejects malformed actions, and supports invalid-action penalties during RL.

## Requirements

The code assumes a CUDA environment with the following components installed:

- Python 3.10+
- PyTorch
- `verl`
- `vllm`
- `gymnasium`
- `numpy`, `pandas`, `pyarrow`, `pyyaml`
- ALFWorld and its ALFRED/TextWorld data

Set the ALFWorld data root before running experiments:

```bash
export ALFWORLD_DATA=<path-to-alfworld-data>
```

For offline model and dataset use, the training scripts also set:

```bash
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export WANDB_MODE=offline
```

## Data Preparation

Create the minimal parquet files expected by the trainer:

```bash
python scripts/create_minimal_text_parquet.py \
  --output-dir <workspace-data>/text \
  --train-size 16 \
  --val-size 128
```

Optional: collect successful trajectories from a trained policy for SFT:

```bash
python scripts/collect_sft_data.py \
  --success_per_type 15 \
  --env_num 8 \
  --output <workspace-data>/sft/alfworld_sft.parquet
```

Optional: recompute difficulty annotations:

```bash
python scripts/eval_difficulty_split.py \
  --rounds 4 \
  --output game_difficulty_alpha05.json \
  --seed 42
```

The repository already includes three difficulty files:

- `data/game_difficulty.json`
- `data/game_difficulty_alpha05.json`
- `data/game_difficulty_alpha10.json`

## Curriculum Training

Before each stage, edit `configs/config_tw.yaml`:

```yaml
dataset:
  difficulty_file: <workspace-data>/sft/game_difficulty_alpha05.json
  difficulty_levels: ["easy"]
```

Use the following curriculum:

| Stage | Difficulty levels | 1.5B script | 7B script |
| --- | --- | --- | --- |
| 1 | `["easy"]` | `scripts/run_alfworld_1.5b_stage1.sh` | `scripts/run_alfworld_7b_stage1.sh` |
| 2 | `["easy", "medium"]` | `scripts/run_alfworld_1.5b_stage2.sh` | `scripts/run_alfworld_7b_stage2.sh` |
| 3 | `[]` | `scripts/run_alfworld_1.5b_stage3.sh` | `scripts/run_alfworld_7b_stage3.sh` |

Run a stage with:

```bash
bash scripts/run_alfworld_1.5b_stage1.sh
```

For 1.5B stage 2 and stage 3, update `RESUME_CKPT` in the script to the best checkpoint from the previous stage. For 7B experiments, the scripts enable LoRA and use four GPUs by default.

## Evaluation

Evaluate checkpoints with:

```bash
bash scripts/eval_checkpoint.sh
```

This script evaluates selected checkpoints on a 128-game validation subset, writes a CSV summary, and records the best checkpoint by validation metric. Replace all placeholder checkpoint and data locations with local paths before running.

## Configuration Notes

- `env.max_steps=50` is used in the training scripts.
- `env.rollout.n=8` samples grouped rollouts for policy optimization.
- `algorithm.adv_estimator=gigpo` selects the GiGPO-style advantage estimator.
- `algorithm.gamma=0.95` is used for discounted returns.
- `actor_rollout_ref.actor.use_invalid_action_penalty=True` penalizes malformed or invalid projected actions.
- `actor_rollout_ref.rollout.val_kwargs.temperature=0.4` enables sampled validation rollouts.

## Citation

This repository is anonymized for review. Citation information will be added after the double-blind period.
