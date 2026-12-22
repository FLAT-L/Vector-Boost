# 训练与终测

在独立的 Linux 工作目录运行。原实验使用单张 80 GiB A100 或 H100，四种方法使用相同的模型、训练提示和判据。复现实验以每次运行单独的工作目录保存输入和输出，避免不同配置写入同一路径。

## 依赖和输入

1. 下载 [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B)，将绝对路径赋给环境变量 `MATHIF_MODEL`。
2. 从 [MathIF](https://github.com/TingchenFu/MathIF) 取得评测数据和评分工具。将 15 个题库 JSONL 放入 `data/`，将 constraint_checker.py、constraint_registry.py、constraint_util.py 和 prime_math 包放入 `upstream/`。按 sources.json 的文件指纹核对所用版本。
3. 将 MATH 训练集置于 `train.parquet`，按原始行序提供 problem、level、solution、type 四列。将 [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500) 的 JSONL 置于 `math500.jsonl`，用于训练题过滤。上游数据依原项目条款获取。
4. 在 Python 3.12 环境下安装依赖。setup.py 根据 sources.json 拉取 veRL 和 GDPO 指定提交。首次准备需网络和匹配 PyTorch 的 CUDA 工具链。

```bash
python -m pip install -r requirements.txt  # 安装训练核心依赖。
python -m pip install --no-build-isolation flash-attn==2.7.4.post1  # 构建注意力后端。
python -m nltk.downloader punkt_tab  # 准备分词资源。
python setup.py  # 获取后端，检查本地输入指纹。
python backend.py  # 生成本地 veRL 适配副本。
```

## 运行

由复现实验者设置正整数环境变量 `MATHIF_ORDER`（共同的初始题序）及 `MATHIF_SEED`（当前运行的随机流）。若要在三个区段内再次洗牌，设置整数 `MATHIF_REORDER`。同一轮四个方法使用一致的输入和随机设置。切换轮次时使用新目录。下列命令从 reproduce 目录执行。

```bash
source env.sh  # 加载本地项目路径。
python prepare.py  # 构建 3072 个训练提示、384 个开发提示与终测题序。
python evaluate.py baseline "$MODEL"  # 评测裸模。
method=vb  # 其余方法取 rate、gdpo、layer。
bash train.sh "$method" config  # 展开训练配置。
bash train.sh "$method"  # 单卡训练。
run="${method}_${MATHIF_SEED}"  # 当前方法的运行目录。
python evaluate.py "$run/final" "$run/checkpoints/global_step_48/actor/huggingface"  # 评测末步。
```

公开入口使用 veRL 内置断点轮转，保存最新训练状态。输出到运行目录下的 final/summary.json，三个数值均为 0 到 1 的比例。每次训练应先完成一次独立终测，再对各次得分计算均值与样本标准差。固定版本和相同提示有助于复核，设备、底层算子与生成采样仍可能产生差异。
