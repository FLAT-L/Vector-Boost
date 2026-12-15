# Vector Boost

## [BFCL-v3 · 阅读完整实验报告 ↗](https://flat-l.github.io/Vector-Boost/bfcl/)

Qwen2.5-1.5B-Instruct · 5 种训练配置 · 7 个种子 · 42 次全量评测

[下载 HTML](https://raw.githubusercontent.com/FLAT-L/Vector-Boost/main/experiments/bfcl/report.html) · [实验与对照组](experiments/bfcl/) · [实测数据](experiments/bfcl/results/) · [复现步骤](experiments/bfcl/reproduce/)

## 方法

每道题独立比较多条回答的奖励向量。若没有其他回答在所有维度上都不差、且至少一个维度更好，该回答就属于第一帕累托前沿。前沿回答记 1，其余记 0，再减去组内均值。输入可包含连续值，不需要手工给各维分配权重。

本次公开 GRPO 后端的二维与高维实验。

## 使用

安装 NumPy 后在仓库根目录运行。

```python
from vector_boost import frontier_advantage  # 输入依次为奖励向量和同题标识。
print(frontier_advantage([[0, 0], [0, 1], [1, 0], [1, 0]], [0, 0, 0, 0]))  # 输出 [-0.75, 0.25, 0.25, 0.25]。
```

[Apache-2.0](LICENSE) · [引用](CITATION.cff) · [上游项目](NOTICE)
