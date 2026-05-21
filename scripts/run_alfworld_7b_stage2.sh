#!/bin/bash
# 7B Stage 2: Train on Easy + Medium instances with LoRA
# Set difficulty_levels: ["easy", "medium"] in configs/config_tw.yaml before running

export VLLM_ATTENTION_BACKEND=XFORMERS
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export WANDB_MODE=offline

MODEL_PATH=~/data/verl-agent/sft/checkpoints_7b/global_step_9

CUDA_VISIBLE_DEVICES=0,1,2,3 python3 -m verl.trainer.main_ppo \
  algorithm.adv_estimator=gigpo \
  data.train_files=~/data/verl-agent/text/train.parquet \
  data.val_files=~/data/verl-agent/text/test.parquet \
  data.train_batch_size=16 data.val_batch_size=128 \
  data.max_prompt_length=2048 data.max_response_length=512 \
  data.filter_overlong_prompts=True data.truncation='error' data.return_raw_chat=True \
  actor_rollout_ref.model.path=$MODEL_PATH \
  actor_rollout_ref.actor.optim.lr=1e-6 \
  actor_rollout_ref.actor.ppo_mini_batch_size=256 \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=8 \
  actor_rollout_ref.actor.use_kl_loss=True \
  actor_rollout_ref.actor.kl_loss_coef=0.01 \
  actor_rollout_ref.actor.kl_loss_type=low_var_kl \
  actor_rollout_ref.model.use_remove_padding=True \
  actor_rollout_ref.model.enable_gradient_checkpointing=True \
  actor_rollout_ref.model.enable_lora=True \
  actor_rollout_ref.model.lora_rank=32 \
  actor_rollout_ref.model.lora_alpha=32 \
  actor_rollout_ref.actor.fsdp_config.param_offload=True \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=8 \
  actor_rollout_ref.rollout.tensor_model_parallel_size=4 \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.5 \
  actor_rollout_ref.rollout.enable_chunked_prefill=False \
  actor_rollout_ref.rollout.enforce_eager=True \
  actor_rollout_ref.rollout.free_cache_engine=True \
  actor_rollout_ref.rollout.val_kwargs.temperature=0.4 \
  actor_rollout_ref.rollout.val_kwargs.do_sample=True \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=8 \
  actor_rollout_ref.ref.fsdp_config.param_offload=True \
  actor_rollout_ref.actor.use_invalid_action_penalty=True \
  actor_rollout_ref.actor.invalid_action_penalty_coef=0.1 \
  algorithm.use_kl_in_reward=False algorithm.gamma=0.95 \
  algorithm.gigpo.step_advantage_w=1.0 algorithm.gigpo.mode=mean_std_norm \
  env.env_name=alfworld/AlfredTWEnv env.seed=0 env.max_steps=50 env.rollout.n=8 \
  trainer.critic_warmup=0 trainer.logger='[console,wandb]' \
  trainer.project_name='curriculum_v3_7b' trainer.experiment_name='7b_stage2' \
  trainer.n_gpus_per_node=4 trainer.nnodes=1 \
  trainer.save_freq=5 trainer.test_freq=5 trainer.total_epochs=35 \
  trainer.val_before_train=False
