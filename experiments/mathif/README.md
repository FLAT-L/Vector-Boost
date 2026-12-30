# MathIF · Vector Boost

[在线技术报告](https://flat-l.github.io/Vector-Boost/#fig2) · [奖励相关性与优势余弦](https://flat-l.github.io/Vector-Boost/mathif/geometry.html) · [离线 HTML](https://raw.githubusercontent.com/FLAT-L/Vector-Boost/main/docs/report/index.html) · [结果与绘图](results/) · [复现实验](reproduce/)

使用 Qwen3-4B 在相同题序和判据下比较 GRPO-VB、GRPO-Rate、GDPO 与自定义分层 Pareto。报告中的裸模成绩来自同一套本地评测。每次终测共 420 题。

## 训练方法与对照组

完成[环境与数据准备](reproduce/README.md)后，在 `reproduce/` 目录选择对应命令。四个方法使用同一套[判据](reproduce/scoring.py)、[优势计算入口](reproduce/method.py)和[训练后端](reproduce/train.sh)。

| 方法 | 单卡训练命令 | 优势计算 |
|---|---|---|
| GRPO-VB | `bash train.sh vb` | 第一前沿记 1，其余记 0，减去组均值 |
| GRPO-Rate | `bash train.sh rate` | 各项判据取平均，再做组内标准化 |
| GDPO | `bash train.sh gdpo` | 各维度分别做组内标准化，等权求和，再按有效 token 做批内白化 |
| 分层 Pareto | `bash train.sh layer` | 逐层剥离前沿，用低层回答数减去高层回答数，再除以全组回答数 |

分层 Pareto 是本实验的冷启动对照，用于考察第一前沿之外的层级信息。四种方法均从同一个 Qwen3-4B 初始模型训练。

## 文件索引

| 文件 | 内容 |
|---|---|
| results/test.csv | 全集、五个题目来源及三种指令数量的得分与样本标准差 |
| results/dev.csv | 第 0、12、24、36、48 步的开发集统计 |
| results/steps.csv | 48 个训练步的统计 |
| reproduce/method.py | 共享优势入口与四种计算方式 |
| reproduce/scoring.py | 向量构造和三项指标 |
| reproduce/backend.py | veRL 单卡训练适配 |

四种方法各完成三次训练和终测，裸模完成两次独立采样评测。所有训练和开发集曲线均覆盖三次运行。

在本目录使用 Python 3.10 或更新版本执行以下命令即可从汇总表离线生成报告。

```bash
python results/report.py  # 输出 report.html。
```
