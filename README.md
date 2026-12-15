# Vector Boost

## [BFCL-v3 · 阅读完整实验报告 ↗](https://flat-l.github.io/Vector-Boost/bfcl/)

Qwen2.5-1.5B-Instruct · 5 种训练配置 · 7 个种子 · 42 次全量评测

[下载 HTML](https://raw.githubusercontent.com/FLAT-L/Vector-Boost/main/experiments/bfcl/report.html) · [实验与对照组](experiments/bfcl/) · [实测数据](experiments/bfcl/results/) · [复现步骤](experiments/bfcl/reproduce/)

## Vector Boost 解决什么问题？

一条回答格式合规，但工具参数只对了一部分。另一条调用完全正确，却没遵守输出格式。训练时该鼓励哪一条？

**Vector Boost（VB）用同题回答之间的逐项比较来计算优势，无需给各项奖励指定权重。** 在本仓库的 **GRPO-VB** 中，VB 决定每条回答获得多少正负反馈，GRPO 沿用原有的采样和策略更新方式。

假设同一道题采样了四条回答。两项奖励都越高越好。

| 回答 | 格式分 | 工具正确性分 | 直接相加 | VB 前沿标记 | VB 优势 |
|:---:|---:|---:|---:|---:|---:|
| A | 1 | 1 | 2 | 1 | +0.5 |
| B | 0 | 3 | 3 | 1 | +0.5 |
| C | 1 | 0 | 1 | 0 | −0.5 |
| D | 0 | 2 | 2 | 0 | −0.5 |

**A 和 D 的总分都是 2，为什么 VB 给它们相反的优势？** B 和 D 的格式分相同，B 的工具正确性更高，所以 B 明确优于 D。换成 A 和 B，A 的格式更好，B 的工具调用更准确。没有预先指定取舍时，VB 保留两者。

若一条回答在所有维度上都不比另一条差，且至少一维更好，就称它**支配**另一条回答。组内没有被任何回答支配的样本组成**第一帕累托前沿**。

VB 给前沿回答标记 1，其余标记 0。每条回答的优势等于它的标记减去组内标记的平均值。上例中两条入选，均值为 0.5。若全部入选，整组优势均为 0。

## 使用

安装 NumPy 后在仓库根目录运行。

```python
from vector_boost import frontier_advantage  # 导入 VB 优势计算函数。
rewards = [[1, 1], [0, 3], [1, 0], [0, 2]]  # 对应上表 A 到 D，奖励也可以是连续值。
uids = [0, 0, 0, 0]  # 四条回答来自同一道题，不同题目使用不同编号。
print(frontier_advantage(rewards, uids))  # 输出 [ 0.5  0.5 -0.5 -0.5]。
```

[Apache-2.0](LICENSE) · [引用](CITATION.cff) · [上游项目](NOTICE)
