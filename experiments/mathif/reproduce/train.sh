#!/bin/bash
set -eu -o pipefail  # 把实际退出状态交还串行队列。
source "$(dirname "$0")/env.sh"  # 五路复用同一环境。
seed="${MATHIF_SEED:?Set MATHIF_SEED}"; job="$1_$seed"; fit=fit.parquet  # 每次运行独立保存。
export MATHIF_GEMMA=0 MATH_METHOD="$1" RAY_TMPDIR="${MATHIF_RAY_DIR:-/tmp/mif_${USER}_$job}"  # 每个并发任务独立的 Ray 目录。
out="$ROOT/$job";mkdir -p "$out"  # 不重用其他种子的目录。
export TENSORBOARD_DIR="$out/curves"  # 保存原始训练指标。
args=(algorithm.adv_estimator=grpo algorithm.use_kl_in_reward=False algorithm.kl_ctrl.kl_coef=0.0)  # 无参考模型，优势挂接见 method.py。
args+=(reward_model.reward_manager=batch "custom_reward_function.path=$ROOT/method.py" custom_reward_function.name=score_batch)  # 奖励和检查器完全共用。
args+=("data.train_files=$ROOT/$fit" "data.val_files=$ROOT/dev.parquet" data.shuffle=False data.train_batch_size=64 data.val_batch_size=64 data.max_prompt_length=2048 data.max_response_length=8192 data.filter_overlong_prompts=False)  # 使用预制题序。
args+=("actor_rollout_ref.model.path=$MODEL" actor_rollout_ref.model.use_remove_padding=True actor_rollout_ref.model.enable_gradient_checkpointing=True)  # 不改模型注意力。
args+=(actor_rollout_ref.actor.ppo_mini_batch_size=16 actor_rollout_ref.actor.ppo_epochs=1 actor_rollout_ref.actor.shuffle=False actor_rollout_ref.actor.optim.lr=1e-6 actor_rollout_ref.actor.optim.weight_decay=0.01 actor_rollout_ref.actor.grad_clip=1.0)  # 每步四次更新。
args+=(actor_rollout_ref.actor.fsdp_config.optimizer_offload=True actor_rollout_ref.actor.use_dynamic_bsz=True actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 actor_rollout_ref.actor.ppo_max_token_len_per_gpu=10240 actor_rollout_ref.actor.entropy_from_logits_with_chunking=True)  # 更新间卸载优化器状态。
args+=(actor_rollout_ref.actor.use_kl_loss=False actor_rollout_ref.actor.entropy_coeff=0.0 actor_rollout_ref.actor.clip_ratio=0.2 actor_rollout_ref.actor.clip_ratio_c=1.0e+9 actor_rollout_ref.actor.loss_agg_mode=token-mean)  # 统一有效输出 token 平均。
args+=(actor_rollout_ref.rollout.name=vllm actor_rollout_ref.rollout.n=8 actor_rollout_ref.rollout.temperature=1.0 actor_rollout_ref.rollout.top_p=1.0 actor_rollout_ref.rollout.top_k=-1 actor_rollout_ref.rollout.tensor_model_parallel_size=1 "+actor_rollout_ref.rollout.seed=$seed")  # 每个提示八次生成。
args+=(actor_rollout_ref.rollout.max_model_len=18432 actor_rollout_ref.rollout.max_num_batched_tokens=18432 actor_rollout_ref.rollout.gpu_memory_utilization=0.64 +actor_rollout_ref.rollout.engine_kwargs.vllm.max_num_seqs=48 actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1)  # 单卡 80 GiB 上扩大生成缓存，反传前仍由 veRL 休眠释放。
args+=(actor_rollout_ref.rollout.val_kwargs.do_sample=True actor_rollout_ref.rollout.val_kwargs.n=1 actor_rollout_ref.rollout.val_kwargs.temperature=1.0 actor_rollout_ref.rollout.val_kwargs.top_p=0.95 actor_rollout_ref.rollout.val_kwargs.top_k=-1)  # 固定评测采样。
args+=('actor_rollout_ref.actor.checkpoint.save_contents=[model,optimizer,extra,hf_model]' 'actor_rollout_ref.actor.checkpoint.load_contents=[model,optimizer,extra]' trainer.max_actor_ckpt_to_keep=1)  # 使用上游滚动保留一份完整断点。
args+=(trainer.n_gpus_per_node=1 trainer.nnodes=1 ray_init.num_cpus=8 trainer.total_epochs=1 trainer.total_training_steps=48 trainer.save_freq=12 trainer.test_freq=12 trainer.val_before_train=True trainer.balance_batch=False)  # 保留预排的四个小批与阶段验证。
args+=(trainer.project_name=MathIF "trainer.experiment_name=${MODEL##*/}-$1-s$seed" 'trainer.logger=[console,tensorboard]' "trainer.default_local_dir=$out/checkpoints" "trainer.rollout_data_dir=$out/rollouts" "trainer.validation_data_dir=$out/validation")  # 用实际模型目录命名曲线。
if [[ "${2:-}" == config ]]; then args+=(--cfg job --resolve); fi  # 仅手动 CPU 检查参数时使用。
exec python3 -m verl.trainer.main_ppo "${args[@]}"  # 原训练入口。
