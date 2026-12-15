# Vector Boost

## [BFCL-v3 · 阅读完整实验报告 ↗](https://flat-l.github.io/Vector-Boost/bfcl/)

Qwen2.5-1.5B-Instruct · 5 种训练配置 · 7 个种子 · 42 次全量评测

[下载 HTML](https://raw.githubusercontent.com/FLAT-L/Vector-Boost/main/experiments/bfcl/report.html) · [实验与对照组](experiments/bfcl/) · [实测数据](experiments/bfcl/results/) · [复现步骤](experiments/bfcl/reproduce/)

## 使用

安装 NumPy 后在仓库根目录运行。

```python
from vector_boost import frontier_advantage  # 导入 VB 优势计算函数。
rewards = [[1, 1], [0, 3], [1, 0], [0, 2]]  # 每条回答依次记录格式分和工具正确性分。
uids = [0, 0, 0, 0]  # 四条回答来自同一道题，不同题目使用不同编号。
print(frontier_advantage(rewards, uids))  # 输出 [ 0.5  0.5 -0.5 -0.5]。
```

[Apache-2.0](LICENSE) · [引用](CITATION.cff) · [上游项目](NOTICE)
