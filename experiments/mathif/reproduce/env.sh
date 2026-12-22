cd "$(dirname "${BASH_SOURCE[0]}")"  # 所有路径以此目录为基准。
export ROOT="$PWD" MODEL="${MATHIF_MODEL:?Set MATHIF_MODEL}"  # 使用本机模型目录。
export PYTHONPATH="$PWD:$PWD/engine:$PWD/upstream:$PWD/.cache"  # 仅依赖本地项目和上游。
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1  # 使用预下载模型。
export OMP_NUM_THREADS=4 VLLM_USE_V1=0 NCCL_NVLS_ENABLE=0 RAY_ADDRESS=local  # 保持推理配置。
export PYTHONHASHSEED="${MATHIF_SEED:?Set MATHIF_SEED}"  # 由复现实验者传入。
