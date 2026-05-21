#!/usr/bin/env bash
set -euo pipefail

source ~/miniconda3/etc/profile.d/conda.sh
conda activate gigpo_paper

export VLLM_ATTENTION_BACKEND=XFORMERS
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export WANDB_MODE=offline
export HYDRA_FULL_ERROR=1
export RAY_TMPDIR=$HOME/tmp_ray

unset PYTORCH_CUDA_ALLOC_CONF

mkdir -p "$RAY_TMPDIR"

cd ~/project/verl-agent

CONFIG_PATH=~/project/verl-agent/agent_system/environments/env_package/alfworld/configs/config_tw.yaml

sed -i 's/  difficulty_levels: .*/  difficulty_levels: []/' "$CONFIG_PATH"
grep 'difficulty_levels' "$CONFIG_PATH"

MODEL_PATH=~/data/verl-agent/sft/checkpoints_7b/global_step_9

CKPT_ROOT=~/project/verl-agent/checkpoints/verl_agent_alfworld_curriculum_v3_7b/sft7b_curriculum_difficulty_stage1

VAL_SRC=$HOME/data/verl-agent/text/test.parquet
VAL_128=$HOME/data/verl-agent/text/test_128.parquet

EVAL_LOG_DIR=~/project/verl-agent/eval_logs/stage1_128_from_sft7b_v2
mkdir -p "$EVAL_LOG_DIR"

python3 - "$VAL_SRC" "$VAL_128" <<'PY'
import sys
import pandas as pd
from pathlib import Path

src = Path(sys.argv[1]).expanduser()
dst = Path(sys.argv[2]).expanduser()

if not src.exists():
    raise FileNotFoundError(f"Validation parquet not found: {src}")

df = pd.read_parquet(src)
print(f"Original validation rows: {len(df)}")

if len(df) < 128:
    raise RuntimeError(f"Validation set only has {len(df)} rows, fewer than 128.")

df.iloc[:128].to_parquet(dst)
print(f"Wrote 128-game validation file: {dst}")
PY

CSV_FILE="$EVAL_LOG_DIR/summary.csv"
SUMMARY_FILE="$EVAL_LOG_DIR/summary.txt"

echo "step,primary_metric,primary_key,success_rate,test_score,checkpoint,log_file" > "$CSV_FILE"
echo "Stage-1 checkpoint 128-game evaluation" > "$SUMMARY_FILE"
echo "MODEL_PATH=$MODEL_PATH" >> "$SUMMARY_FILE"
echo "CKPT_ROOT=$CKPT_ROOT" >> "$SUMMARY_FILE"
echo "VAL_FILE=$VAL_128" >> "$SUMMARY_FILE"
echo "" >> "$SUMMARY_FILE"

STEPS=(5 10 15 20 25 30)

for STEP in "${STEPS[@]}"; do
  CKPT_PATH="$CKPT_ROOT/global_step_${STEP}"
  LOG_FILE="$EVAL_LOG_DIR/eval_global_step_${STEP}.log"

  if [ ! -d "$CKPT_PATH" ]; then
    echo "[SKIP] checkpoint not found: $CKPT_PATH" | tee -a "$SUMMARY_FILE"
    echo "${STEP},NA,NA,NA,NA,${CKPT_PATH},${LOG_FILE}" >> "$CSV_FILE"
    continue
  fi

  echo "============================================================"
  echo "[EVAL] global_step_${STEP}"
  echo "[CKPT] $CKPT_PATH"
  echo "[LOG ] $LOG_FILE"
  echo "============================================================"

  ray stop --force || true

  CMD=(
    python3 -m verl.trainer.main_ppo
    algorithm.adv_estimator=gigpo
    data.train_files=$HOME/data/verl-agent/text/train.parquet
    data.val_files=$VAL_128
    data.train_batch_size=16
    data.val_batch_size=128
    data.max_prompt_length=2048
    data.max_response_length=512
    data.filter_overlong_prompts=True
    data.truncation=error
    data.return_raw_chat=True
    actor_rollout_ref.model.path=$MODEL_PATH
    +actor_rollout_ref.model.lora_rank=64
    +actor_rollout_ref.model.lora_alpha=64
    actor_rollout_ref.actor.optim.lr=3e-6
    actor_rollout_ref.model.use_remove_padding=True
    actor_rollout_ref.model.enable_gradient_checkpointing=True
    +actor_rollout_ref.model.enable_activation_offload=True
    actor_rollout_ref.actor.ppo_mini_batch_size=256
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=8
    actor_rollout_ref.actor.use_kl_loss=False
    actor_rollout_ref.actor.kl_loss_type=low_var_kl
    actor_rollout_ref.actor.fsdp_config.param_offload=True
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=8
    actor_rollout_ref.rollout.tensor_model_parallel_size=4
    actor_rollout_ref.rollout.name=vllm
    actor_rollout_ref.rollout.gpu_memory_utilization=0.4
    actor_rollout_ref.rollout.enable_chunked_prefill=False
    actor_rollout_ref.rollout.enforce_eager=True
    actor_rollout_ref.rollout.free_cache_engine=True
    actor_rollout_ref.rollout.val_kwargs.temperature=0.4
    actor_rollout_ref.rollout.val_kwargs.do_sample=True
    actor_rollout_ref.rollout.val_kwargs.n=1
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=8
    actor_rollout_ref.ref.fsdp_config.param_offload=True
    actor_rollout_ref.actor.use_invalid_action_penalty=True
    actor_rollout_ref.actor.invalid_action_penalty_coef=0.1
    algorithm.use_kl_in_reward=False
    algorithm.gamma=0.95
    algorithm.gigpo.step_advantage_w=1.0
    algorithm.gigpo.mode=mean_std_norm
    env.env_name=alfworld/AlfredTWEnv
    env.seed=0
    env.max_steps=50
    env.rollout.n=8
    trainer.critic_warmup=0
    "trainer.logger=['console']"
    trainer.project_name=verl_agent_alfworld_curriculum_v3_7b_eval
    trainer.experiment_name=eval_stage1_global_step_${STEP}_128
    trainer.n_gpus_per_node=4
    trainer.nnodes=1
    trainer.save_freq=-1
    trainer.test_freq=-1
    trainer.total_epochs=1
    trainer.val_before_train=True
    +trainer.val_only=True
    trainer.resume_mode=resume_path
    trainer.resume_from_path=$CKPT_PATH
  )

  CUDA_VISIBLE_DEVICES=1,4,6,7 "${CMD[@]}" 2>&1 | tee "$LOG_FILE"

  PARSED=$(python3 - "$LOG_FILE" <<'PY'
import re
import sys
import json
from pathlib import Path

log_path = Path(sys.argv[1])
text = log_path.read_text(errors="ignore")

pairs = re.findall(
    r"""['"](?P<key>val/[^'"]+)['"]\s*:\s*(?:np\.\w+\()?""" +
    r"""(?P<val>[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)(?:\))?""",
    text
)

metrics = {}
for k, v in pairs:
    try:
        metrics[k] = float(v)
    except Exception:
        pass

json_path = log_path.with_suffix(".metrics.json")
json_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False))

success_items = [(k, v) for k, v in metrics.items() if "success_rate" in k]
test_items = [(k, v) for k, v in metrics.items() if k.endswith("/test_score")]

success_rate = "NA"
test_score = "NA"

if success_items:
    success_rate = str(success_items[-1][1])

if test_items:
    test_score = str(test_items[-1][1])

if success_items:
    primary_key, primary_metric = success_items[-1]
elif test_items:
    primary_key, primary_metric = test_items[-1]
else:
    primary_key, primary_metric = "NA", "NA"

print(f"{primary_metric}\t{primary_key}\t{success_rate}\t{test_score}")
PY
)

  PRIMARY_METRIC=$(echo "$PARSED" | awk -F '\t' '{print $1}')
  PRIMARY_KEY=$(echo "$PARSED" | awk -F '\t' '{print $2}')
  SUCCESS_RATE=$(echo "$PARSED" | awk -F '\t' '{print $3}')
  TEST_SCORE=$(echo "$PARSED" | awk -F '\t' '{print $4}')

  echo "global_step_${STEP}: primary_metric=${PRIMARY_METRIC}, primary_key=${PRIMARY_KEY}, success_rate=${SUCCESS_RATE}, test_score=${TEST_SCORE}" | tee -a "$SUMMARY_FILE"
  echo "${STEP},${PRIMARY_METRIC},${PRIMARY_KEY},${SUCCESS_RATE},${TEST_SCORE},${CKPT_PATH},${LOG_FILE}" >> "$CSV_FILE"

done

python3 - "$CSV_FILE" "$SUMMARY_FILE" <<'PY'
import csv
import sys
from pathlib import Path

csv_file = Path(sys.argv[1])
summary_file = Path(sys.argv[2])

rows = []
with csv_file.open() as f:
    reader = csv.DictReader(f)
    for r in reader:
        try:
            metric = float(r["primary_metric"])
        except Exception:
            continue
        rows.append((metric, r))

with summary_file.open("a") as f:
    f.write("\n")
    if not rows:
        msg = "No valid validation metric parsed. Please check eval logs.\n"
        print(msg.strip())
        f.write(msg)
    else:
        best_metric, best = max(rows, key=lambda x: x[0])
        msg = (
            "BEST_RESULT\n"
            f"best_step={best['step']}\n"
            f"best_metric={best_metric}\n"
            f"best_metric_key={best['primary_key']}\n"
            f"best_success_rate={best['success_rate']}\n"
            f"best_test_score={best['test_score']}\n"
            f"best_checkpoint={best['checkpoint']}\n"
            f"best_log={best['log_file']}\n"
        )
        print(msg)
        f.write(msg)

print(f"CSV: {csv_file}")
print(f"Summary: {summary_file}")
PY
