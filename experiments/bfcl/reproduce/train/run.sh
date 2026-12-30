#!/usr/bin/env bash
set -eu -o pipefail  # 保留训练与评测的原始返回值。
cd "$(dirname "$0")/../.."  # 以本实验目录为起点。
export PYTHONPATH="$PWD/.cache/train-deps:$PWD/../..:$PWD:$PWD/.cache:$PWD/.cache/verl:$PWD/reproduce/train:$PWD/reproduce/eval"  # 只引用固定快照与共享前沿。
export CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false VLLM_USE_V1=0  # 由调用方分配单卡。
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 RAY_ADDRESS=local RAY_USAGE_STATS_ENABLED=0 NCCL_NVLS_ENABLE=0  # 离线运行。
export WITHLENGTH=0 REFINEDREWARD=0 COARSEREWARD=0 STRICTMATCH=0 CORRECTMAX1=0 MAX1STEP30MAX3=0 SCHEDULEREWARD=0 SCHEDULELENGTH=0 INTERMEDIATEREWARD=0  # 固定参考评分器。
python3 - "$@" <<'PY'  # 参数依次是相对配置路径、种子编号、可选模式。
import os,sys,yaml,subprocess  # Hydra 参数逐项传递。
from pathlib import Path  # 结果按配置与种子隔离。
root=Path.cwd()  # BFCL 目录。
cfg=yaml.safe_load(Path(sys.argv[1]).read_text())  # 实验组或对照组。
method=cfg['method']  # 历史标识。
seed=int(sys.argv[2])  # 使用 0 到 6。
os.environ.update(BFCL_NOISE_METHOD=cfg.get("variant",""),BFCL_NOISE=str(cfg.get("noise",0)),BFCL_NOISE_SEED=str(seed))  # 三组噪声共用相同随机序列。
mode=sys.argv[3] if len(sys.argv)>3 else "run"  # 默认完整流程。
cache=root/".cache"  # 固定数据快照。
model=Path(os.getenv("VB_MODEL",cache/"model")).resolve()  # 支持已有的本地权重。
run=root/"runs"/method/str(seed)  # 单次输出目录。
baseline=root/"runs"/"baseline"/str(seed)  # 同种子共用裸模。
os.environ.update(EXPERIMENT_NAME="qwen2.5-1.5b-"+method,TENSORBOARD_DIR=str(run/"curves"),VB_RUN=str(run))  # 复用上游模型标识与指标目录。
if seed or cfg.get("backend"):os.environ["BFCL_EVAL_SEED"]=str(seed)  # 显式请求与引擎种子。
else:os.environ.pop("BFCL_EVAL_SEED",None)  # 首个实验遵循原生默认值。
def evaluate(stage,weights,out):  # 逐阶段复用同一套评测入口。
    subprocess.run([sys.executable,str(root/"reproduce/eval/evaluate.py"),stage,str(weights)],env=dict(os.environ,VB_RUN=str(out)),check=True)  # 只使用本地服务。
if mode=="run":evaluate("baseline",model,baseline)  # 同种子已完成的初测会被复用。
if cfg["stage"]=="baseline":sys.exit(0)  # 裸模没有更新阶段。
args=yaml.safe_load((root/"reproduce/train/common.yaml").read_text())["overrides"]+cfg["overrides"]  # 公共参数与方法差异。
if cfg.get("backend")=="gspo":  # 序列目标先对有效词元平均，再对回答平均。
    args=[a.replace("loss_agg_mode=token-mean","loss_agg_mode=seq-mean-token-mean") for a in args]  # 避免重复覆盖。
data=cache/"ToolRL/dataset/rlla_4k"  # 留出与训练分离。
args += [f"data.train_files={data}/train.parquet",f"data.val_files={data}/test.parquet",f"actor_rollout_ref.model.path={model}"]  # 固定数据和权重。
args += ["reward_model.reward_manager=batch",f"custom_reward_function.path={root}/reproduce/train/{cfg['scorer']}.py"]  # 载入对应评分器。
args += ["trainer.project_name=VectorBoost",f"trainer.experiment_name={method}-{seed}","trainer.logger=[console,tensorboard]"]  # 方便跟踪。
args += [f"trainer.default_local_dir={run}/checkpoints",f"trainer.rollout_data_dir={run}/rollouts",f"trainer.validation_data_dir={run}/validation"]  # 不把结果写入源码。
if seed or cfg.get("backend"):  # 复测只在终点保存权重。
    args += [f"+data.seed={seed+1}",f"+actor_rollout_ref.rollout.seed={seed}","trainer.save_freq=100","trainer.max_actor_ckpt_to_keep=1","actor_rollout_ref.actor.checkpoint.save_contents=[hf_model]"]  # 沿用复测配置。
else:  # 首测保留优化器。
    args += ["trainer.save_freq=5","trainer.max_actor_ckpt_to_keep=2","actor_rollout_ref.actor.checkpoint.save_contents=[model,optimizer,extra,hf_model]"]  # 每五步存储。
args += ["actor_rollout_ref.actor.checkpoint.load_contents=[model,optimizer,extra]"]  # 原恢复字段。
if mode=="args":print(*args,sep="\n")  # 仅打印命令配置，无 GPU 依赖。
elif mode in {"run","config"}:  # 使用同一套配置供解析和训练。
    if mode=="config":args=["--cfg","job","--resolve"]+args  # 仅在明确选择配置核验时使用。
    subprocess.run([sys.executable,"-m","verl.trainer.main_ppo",*args],check=True)  # 与原始 actor 相同。
if mode in {"run","final"}:evaluate("final",run/"checkpoints/global_step_100/actor/huggingface",run)  # 完整终测。
PY
