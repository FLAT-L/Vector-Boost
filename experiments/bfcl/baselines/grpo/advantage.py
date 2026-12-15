"""标量分支从 veRL 读取包含奖励 KL 的张量。"""
from official.advantage import compute_advantage  # 共享 NVIDIA 原版入口。
def grpo(data, gamma, lam, num_repeat):  # 保持标准化行为。
    return compute_advantage(data, "grpo", gamma=gamma, lam=lam, num_repeat=num_repeat)  # 不重复扣 KL。
