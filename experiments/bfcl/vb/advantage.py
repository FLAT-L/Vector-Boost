"""GRPO-VB 的两个入口，保留历史数据的数值类型。"""
import numpy as np  # 连续向量沿列拼接。
from vector_boost import frontier_advantage as centered, maximal_masks  # 共享算法。

def frontier_advantage(fmt, correctness, uids):  # 利用同题标识分组。
    return centered(np.column_stack((fmt, correctness)), uids)  # 二维直接返回中心化优势。

def frontier_masks(patterns):  # 高维先返回前沿，随后交给 veRL 减均值。
    return maximal_masks(patterns)  # 同分重复项不互相支配。
