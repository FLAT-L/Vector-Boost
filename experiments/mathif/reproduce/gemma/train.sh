#!/bin/bash
set -eu -o pipefail  # 把实际退出状态交还串行队列。
source "$(dirname "$0")/../env.sh"  # 加载公共环境。
export PYTHONPATH="$ROOT/gemma:$ROOT/.cache/engine-gemma:$PYTHONPATH"  # 使用续写评分和局部注意力。
seed="$MATHIF_SEED"; job="gemma_$1_$seed"; fit=fit.parquet  # 每次复现单独准备题序。
export MATHIF_GEMMA=1 MATH_METHOD="$1" RAY_TMPDIR="${MATHIF_RAY_DIR:-/tmp/mif_gemma_${USER}_$job}"  # 每个并发任务独立的 Ray 目录。
out="$ROOT/runs/$job";mkdir -p "$out"  # 不重用其他种子的目录。
export MATHIF_JUDGE_RECORD="$out/judge_pause.json"  # 异常记录仅保存在本地。
export TENSORBOARD_DIR="$out/curves"  # 保存原始训练指标。
args=(algorithm.adv_estimator=grpo algorithm.use_kl_in_reward=False algorithm.kl_ctrl.kl_coef=0.0)  # 无参考模型，优势挂接见 method.py。
args+=(reward_model.reward_manager=batch "custom_reward_function.path=$ROOT/method.py" custom_reward_function.name=score_batch)  # 奖励和检查器完全共用。
args+=("data.train_files=$ROOT/$fit" "data.val_files=$ROOT/dev.parquet" data.shuffle=False data.train_batch_size=64 data.val_batch_size=64 data.max_prompt_length=2048 data.max_response_length=8192 data.filter_overlong_prompts=False)  # 预制顺序已经按当前种子打散。
args+=("actor_rollout_ref.model.path=$MODEL" actor_rollout_ref.model.use_remove_padding=True actor_rollout_ref.model.enable_gradient_checkpointing=True)  # 不改模型注意力。
args+=('+actor_rollout_ref.actor.fsdp_config.wrap_policy.transformer_layer_cls_to_wrap=[Gemma3DecoderLayer]')  # 纯文本模型没有父类列表中的 SigLIP 视觉层。
args+=(actor_rollout_ref.actor.ppo_mini_batch_size=16 actor_rollout_ref.actor.ppo_epochs=1 actor_rollout_ref.actor.shuffle=False actor_rollout_ref.actor.optim.lr=1e-6 actor_rollout_ref.actor.optim.weight_decay=0.01 actor_rollout_ref.actor.grad_clip=1.0)  # 每步四次更新。
args+=(actor_rollout_ref.actor.fsdp_config.optimizer_offload=False actor_rollout_ref.actor.use_dynamic_bsz=True actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 actor_rollout_ref.actor.ppo_max_token_len_per_gpu=10240 actor_rollout_ref.actor.entropy_from_logits_with_chunking=True)  # 1B 优化器常驻，保留原动态微批上限以控制大词表峰值。
args+=(actor_rollout_ref.actor.use_kl_loss=False actor_rollout_ref.actor.entropy_coeff=0.0 actor_rollout_ref.actor.clip_ratio=0.2 actor_rollout_ref.actor.clip_ratio_c=1.0e+9 actor_rollout_ref.actor.loss_agg_mode=token-mean)  # 统一有效输出 token 平均。
args+=(actor_rollout_ref.rollout.name=vllm actor_rollout_ref.rollout.n=8 actor_rollout_ref.rollout.temperature=1.0 actor_rollout_ref.rollout.top_p=1.0 actor_rollout_ref.rollout.top_k=-1 actor_rollout_ref.rollout.tensor_model_parallel_size=1 "+actor_rollout_ref.rollout.seed=$seed")  # 每个提示八次生成。
args+=(actor_rollout_ref.rollout.max_model_len=18432 actor_rollout_ref.rollout.max_num_batched_tokens=18432 actor_rollout_ref.rollout.gpu_memory_utilization=0.55 +actor_rollout_ref.rollout.engine_kwargs.vllm.max_num_seqs=96 actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1)  # 单 KV 头降低每 token 缓存，增加并行序列数，反传前仍由 veRL 休眠释放。
args+=(actor_rollout_ref.rollout.val_kwargs.do_sample=True actor_rollout_ref.rollout.val_kwargs.n=1 actor_rollout_ref.rollout.val_kwargs.temperature=1.0 actor_rollout_ref.rollout.val_kwargs.top_p=0.95 actor_rollout_ref.rollout.val_kwargs.top_k=-1)  # 固定评测采样。
args+=('actor_rollout_ref.actor.checkpoint.save_contents=[model,optimizer,extra,hf_model]' 'actor_rollout_ref.actor.checkpoint.load_contents=[model,optimizer,extra]' trainer.max_actor_ckpt_to_keep=2)  # 使用框架原生断点管理。
args+=(trainer.n_gpus_per_node=1 trainer.nnodes=1 ray_init.num_cpus=8 trainer.total_epochs=1 trainer.total_training_steps=48 trainer.save_freq=12 trainer.test_freq=12 trainer.val_before_train=False trainer.balance_batch=False)  # 新训练与断点恢复都跳过启动验证，仍每 12 步验证和保存。
args+=(trainer.project_name=MathIF "trainer.experiment_name=${MODEL##*/}-$1-s$seed" 'trainer.logger=[console,tensorboard]' "trainer.default_local_dir=$out/checkpoints" "trainer.rollout_data_dir=$out/rollouts" "trainer.validation_data_dir=$out/validation")  # 用实际模型目录命名曲线。
args+=(actor_rollout_ref.rollout.load_format=safetensors)  # 用 Gemma 原始权重初始化，保留词嵌入缩放常量，后续仍逐步同步 actor。
args+=(+actor_rollout_ref.rollout.logprobs=null)  # 关闭未使用的生成端逐词概率回传，旧策略概率仍由 actor 重算。
args+=(actor_rollout_ref.rollout.enforce_eager=False actor_rollout_ref.rollout.free_cache_engine=False +actor_rollout_ref.rollout.engine_kwargs.vllm.disable_async_output_proc=True +actor_rollout_ref.rollout.engine_kwargs.vllm.max_seq_len_to_capture=18432)  # 解码复用 CUDA Graph，当前 vLLM 仍由分片管理器休眠和唤醒。
args+=("+actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_capture_sizes=[$(seq -s, 1 96)]")  # 为 1 到 96 条序列逐一录图，减少补齐开销。
if [[ "${2:-}" == config ]]; then args+=(--cfg job --resolve); fi  # 仅手动 CPU 检查参数时使用。
exec python3 -m verl.trainer.main_ppo "${args[@]}"  # 原训练入口。
