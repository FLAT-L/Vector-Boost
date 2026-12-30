# 复现 ToolRL 训练与 BFCL-v3 评测

[技术报告](https://flat-l.github.io/Vector-Boost/#fig1) · [只复算已有数据](../results/) · [对照配置](../)

## 环境

从仓库根进入 experiments/bfcl。使用 Linux 单卡、Python 3.12、与 PyTorch 2.6 匹配的 CUDA 及 Git。训练环境和官方评测客户端分开安装。原实验使用 A100 或 H100。缓存目录请预留足够的模型、训练轨迹和存档空间。每次运行仅使用调用者分配的一张卡。

```bash
cd experiments/bfcl  # 下文均以本目录为起点。
python3.12 -m venv .cache/train-env  # 创建训练环境。
source .cache/train-env/bin/activate  # 后续命令使用这个环境。
python -m pip install -r reproduce/setup/train.txt  # 核心依赖固定到实测版本。
python -m pip install --no-build-isolation flash-attn==2.7.4.post1  # 使用对应 CUDA 构建工具链。
python reproduce/setup/prepare.py  # 获取固定上游提交及模型；已有模型可加 --no-model 并设置 VB_MODEL。
python -m venv .cache/bfcl-env  # 单独安装评测依赖。
.cache/bfcl-env/bin/python -m pip install -r reproduce/setup/eval.txt -e .cache/gorilla/berkeley-function-call-leaderboard  # 固定 BFCL 快照。
```

[来源与文件指纹](setup/sources.json)记录模型、框架、数据和评测版本。准备脚本从 NVIDIA GDPO 提取 RewardManager 和 compute_advantage，保留函数体，适配导入。veRL 使用固定提交，未应用训练器补丁。原始环境包含机器专属的 CUDA 库路径和进程管理脚本，公开入口省去这些操作。依赖表记录核心版本，未锁定所有传递依赖。

## 选择运行

第二个参数取种子编号 0–6。相同种子共享同一份初测。首次运行某一编号时先评测裸模，再训练 100 步并终测。下列命令为各配置示例。

```bash
bash reproduce/train/run.sh vb/hd.yaml 0 args  # 打印参数。
bash reproduce/train/run.sh vb/hd.yaml 0 config  # 只解析 Hydra，不训练。
bash reproduce/train/run.sh baselines/base.yaml 0  # 仅做初测。
bash reproduce/train/run.sh vb/hd.yaml 0  # 高维 VB。
bash reproduce/train/run.sh vb/2d.yaml 0  # 二维 VB。
bash reproduce/train/run.sh baselines/gdpo/hd.yaml 0  # 等权高维 GDPO。
bash reproduce/train/run.sh baselines/gdpo/2d.yaml 0  # 官方双通道 GDPO。
bash reproduce/train/run.sh baselines/grpo/scalar.yaml 0  # 标量对照。
```

训练使用 3,920 题，留出 80 题，每 10 步验证。每步 512 题，每题 4 条，温度 1，最大输出 1,024 token。每 128 题更新一次，动态微批上限 8,192 token，按响应 token 平均损失。所有方法都关闭 actor KL 损失。仅原二维标量 GRPO 在奖励中加入 0.001 倍 KL。单卡动态微批梯度聚合与上游原始多卡训练存在差异。

高维两组共用仅回答解码与工具判据，二维两组和 GRPO 共用上游完整提示解码。高维 VB 先输出第一前沿标签，再由 veRL 减同题均值。二维 VB 直接计算连续前沿并中心化。高维 GDPO 是本组扩展，按维标准化、等权求和，再做有效 token 批内白化。

编号 0 保留默认洗牌和采样设置，每 5 步滚动保存含优化器的两个存档。其他编号使用编号加一作为洗牌种子、编号作为采样及评测种子，只在最后导出权重。公开入口没有部署清理或排队任务。历史 BFCL 请求温度 0.001，服务端曾调整为 0.01。最终分数取原始 17 类 4,441 题，保留多轮推理错误。

## 高维对照与噪声实验

下表的路径可直接作为 `bash reproduce/train/run.sh` 的第一个参数。高维对照关闭奖励 KL。噪声实验在训练批次重排前为每条回答独立采一位，根据种子、训练步和原始位置配对，验证与终测沿用真实判据。

| 方法 | 原方法 | 接入 VB |
|---|---|---|
| 高维 GRPO | `baselines/grpo/hd.yaml` | `vb/hd.yaml` |
| 高维 GRPO 加噪 | `baselines/grpo/noise.yaml` | `vb/noise.yaml` |
| 高维 GDPO 加噪 | `baselines/gdpo/noise.yaml` | — |
| GSPO | `baselines/gspo/hd.yaml` | `vb/gspo.yaml` |
| CISPO | `baselines/cispo/hd.yaml` | `vb/cispo.yaml` |

GSPO 和 CISPO 通过 veRL 的 external_lib 加载策略损失，种子 0 也显式指定。GSPO 先按回答内部有效词元取均值，再按回答平均。CISPO 采用词元平均。两种后端的原方法都对各位求和后做组内标准化，接入 VB 后只中心化前沿标签。

## 复核

```bash
export PYTHONPATH="$PWD/../..:$PWD:$PWD/.cache:$PWD/.cache/verl:$PWD/reproduce/train:$PWD/reproduce/eval"  # 与入口共用依赖。
python reproduce/tests/test_adapter.py  # 在训练环境中用合成数据对照上游优势。
python reproduce/tests/test_scoring.py  # 在 CPU 上检查异常、重号、拒调。
python reproduce/eval/rescore.py runs/bvb/0/bfcl/final runs/new-score  # 从已生成的回答重评。
python reproduce/eval/audit_refusal.py runs/bvb/0/bfcl/final  # 打印分类计数和修正前后的总分。
python reproduce/eval/weakest.py runs/bvb/*/validation/100.jsonl  # 同一方法各次运行的五维统计。
```

拒调复核只从原得分中扣除可恢复的调用与残缺具名动作，保留分母。最弱维度分析单独使用 ToolRL 留出题，按每次运行的适用分母计算通过率，再按种子等权平均，由低到高输出。比较两种方法时，若最弱项不同，分别在这两项上做同维比较。

评测在隔离环境中使用官方模拟器与本地循环地址。请在独立环境运行，不向模型提供真实应用的凭据。
