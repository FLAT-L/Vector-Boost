# Vector Boost · [VB 技术报告 ↗](https://flat-l.github.io/Vector-Boost/)

如果一个人能给学生出卷子，他能不能也给大模型做后训练？

[阅读技术报告](https://flat-l.github.io/Vector-Boost/) · [下载离线 HTML](https://raw.githubusercontent.com/FLAT-L/Vector-Boost/main/docs/report/index.html) · [BFCL-v3](https://flat-l.github.io/Vector-Boost/#fig1) · [MathIF](https://flat-l.github.io/Vector-Boost/#fig2) · [数据与文献](https://flat-l.github.io/Vector-Boost/#sources)

## 使用

安装 NumPy 后在仓库根目录运行。

```python
from vector_boost import frontier_advantage  # 导入 VB 优势计算函数。
rewards = [[1, 1], [0, 3], [1, 0], [0, 2]]  # 每条回答依次记录格式分和工具正确性分。
uids = [0, 0, 0, 0]  # 四条回答来自同一道题，不同题目使用不同编号。
print(frontier_advantage(rewards, uids))  # 输出 [ 0.5  0.5 -0.5 -0.5]。
```

## 实验数据与复现

- [BFCL-v3](experiments/bfcl/) · [原始统计](experiments/bfcl/results/) · [复现步骤](experiments/bfcl/reproduce/)
- [MathIF](experiments/mathif/) · [原始统计](experiments/mathif/results/) · [复现步骤](experiments/mathif/reproduce/)

[Apache-2.0](LICENSE) · [引用](CITATION.cff) · [上游项目](NOTICE)
