# BFCL-v3

## [阅读完整实验报告 ↗](https://flat-l.github.io/Vector-Boost/bfcl/)

报告包含七种子分布、训练曲线、17 类能力、配对比较、拒调审计和训练成本。下载 HTML 后可离线浏览。

[下载完整 HTML](https://raw.githubusercontent.com/FLAT-L/Vector-Boost/main/experiments/bfcl/report.html) · [复算数据与图表](results/) · [从头复现](reproduce/)

## 如何选择对照

| 要比较的内容 | 实验组 | 对照组 |
|---|---|---|
| 同样的格式分与正确性分 | GRPO-VB 二维 | GDPO 二维 |
| 同样的工具与参数判据 | GRPO-VB 高维 | GDPO 高维 |
| 改变奖励表示的影响 | 两种高维配置 | 各自的二维配置 |
| 相对标量基线的变化 | 两种 VB 配置 | GRPO，奖励中保留 0.001 的 KL |
| 相对训练前的变化 | 五种训练配置 | 同种子裸模初测 |

基模为 Qwen2.5-1.5B-Instruct。在 ToolRL 的 RLLA-4K 上训练，用单独的 80 题留出集跟踪训练，以 BFCL-v3 全集终测。每种方法从相同基模开始。GDPO 高维是本实验扩展的对照，所有真实维度权重为 1。

## 目录

- `baselines/` 保存裸模、GRPO 和两种 GDPO 的实现入口与配置。
- `vb/` 保存两个 GRPO-VB 实验的配置和适配代码。
- `reproduce/` 保存共享数据、评分、训练、评测及测试流程。
- `results/` 保存可复算报告的公开数据和分析代码。
