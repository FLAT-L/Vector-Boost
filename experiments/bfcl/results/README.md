# BFCL-v3 公开统计

[技术报告](https://flat-l.github.io/Vector-Boost/#fig1) · [可下载的 HTML](https://raw.githubusercontent.com/FLAT-L/Vector-Boost/main/docs/report/index.html) · [训练与评测](../reproduce/)

在仓库根目录运行以下命令。回算与制图只使用 Python 3.10 及以上的标准库，无需下载模型或生成新回答。

```bash
python3 experiments/bfcl/results/analysis/summarize.py  # 打印分项均值、标准差、样本方差与配对比较。
python3 experiments/bfcl/reproduce/tests/test_results.py  # 核验完整性和逐次成绩。
python3 experiments/bfcl/results/analysis/report.py bfcl-report.html  # 用公开 CSV 重建七种子报告。
(cd experiments/bfcl && shasum -a 256 -c results/SHA256SUMS)  # 核对发布文件。
```

## 文件和口径

| 文件 | 行数 | 含义 |
|---|---:|---|
| measurements/runs.csv | 42 | 35 次终测与 7 次初测。准确率用百分数，延迟用秒，摘要指纹用于核验实验来源 |
| measurements/categories.csv | 714 | 17 类逐次分子、分母、推理错误、结构计数及对总分的贡献 |
| measurements/train.csv | 3,500 | 逐步评分、组数、优势诊断、实际训练日志中的梯度、熵、吞吐与时间 |
| measurements/validation.csv | 385 | 80 题留出验证，每 10 步一次，含第 0 步 |
| measurements/overlap.csv | 10 | 同种子单轮逐题输赢，去除无法一一配对的重号记录 |
| refusal/counts.csv | 84 | 两类应拒调题的八种互斥输出计数 |
| refusal/controls.csv | 84 | 应调用与应拒调两组里仅输出 None 的次数和生成长度分布 |

标识 bvb、bvb2d 对应 GRPO-VB 高维与二维，gdpohd、gdpo 对应 GDPO 高维与二维，grpo 为标量 GRPO，baseline 为未训练模型。host 只给出卡型。七个种子等权，方差按样本方差计算。三类大项等权。Live 依题数加权，Multi-Turn 四类等权，Non-Live 将三种语言 Simple 先平均，再与另外四项等权平均。拒调是两类准确率的均值，不直接作为第四个大项加入总分。

train 中 format、full、acc、bit_fraction 用 0–1 比例。correctness 用原始分，score 为格式分加正确性分。full 统计 4 分，acc 仅在高维表示全位达标。groups 为可唯一重建的组数。vary、signal、comparable、diff、deep 依次统计向量有差异、具有组内学习信号、存在严格支配、前沿与等权最高分集合不同、至少三层的组。空列表示缺测。GRPO 的 signal 不含 KL，GDPO 在批内白化前计算。实际梯度还受损失函数与模型影响。

拒调列 reply、noop、bare、marker、recovered、broken、unclear、called 对应直接答复、明确空操作、纯 None、其他 None 标记、完整漏判、残缺具名动作、待定、官方判为调用。主表保留官方成绩。审计只提供敏感性分析。公开计数可以重算比率，无法重新判断私有回答的语义。分析脚本中的文字解读、抽查和异常说明限本次实验。

若有自己的运行记录，用 `python3 results/analysis/collect.py runs/bvb/0 > runs/curve.csv` 在实验目录提取核心训练曲线。官方分项在各次评测的 score 目录中。请勿公开未脱敏的输出。
