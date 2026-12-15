"""二维使用上游实现，高维对每个真实维度等权处理。"""
import torch  # 保持张量类型和设备。
from official.advantage import compute_advantage  # 使用固定提交的计算过程。
from official.core_algos import compute_grpo_outcome_advantage  # 原版逐维标准化。
from official.torch_functional import masked_whiten  # 原版批内白化。

def gdpo(data, gamma, lam, num_repeat):  # 两通道使用原始入口。
    return compute_advantage(data, "gdpo", gamma=gamma, lam=lam, num_repeat=num_repeat)  # 直接复用。

def gdpo_vector_advantage(reward_vectors, uids, response_mask):  # 输入N×D真实奖励加零填充；所有真实维度权重为1。
    total = torch.zeros_like(reward_vectors[:, :1])  # 每回答一个累加值，不为每维重复创建完整token张量。
    scalar_mask = torch.ones_like(total)  # 单个outcome载体与原末token奖励求和等价。
    for j in range(reward_vectors.shape[1]):  # 缺失维度在同题整组全零，经原标准化自然贡献零。
        normalized, _ = compute_grpo_outcome_advantage(reward_vectors[:, j:j+1], scalar_mask, uids)  # 样本标准差和epsilon完全采用原GDPO函数。
        total = total + normalized  # 所有真实维度等权求和，不除以维数、不加入人工权重。
    return masked_whiten(total * response_mask, response_mask) * response_mask  # 最后一次广播并按原GDPO规则进行有效token批内白化。
