"""同题回答在第一帕累托前沿上取一，再减同题均值。"""
import numpy as np  # 复用训练时的单精度比较。

def maximal_masks(patterns):  # 二值向量以置位的整数表示。
    patterns = set(patterns)  # 去重只影响支配查询，奖励仍按每条回答分配。
    return {m for m in patterns if not any(m != n and m & n == m for n in patterns)}  # 严格超集对应支配者。

def frontier_advantage(vectors, uids):  # 所有维度按越大越好比较；返回每条回答的前沿标记减同题均值。
    points = np.asarray(vectors, dtype=np.float32)  # 与官方奖励 token 张量采用同样的 float32 表示，不做阈值化。
    groups = {}  # 仅用原 UID 分组，允许批次中的同题回答不相邻。
    for i, uid in enumerate(uids): groups.setdefault(uid, []).append(i)  # 保留重复回答的实际出现次数。
    centered = np.zeros(len(points), dtype=np.float32)  # CPU 每回答一个优势，随后复用原 token 掩码。
    for ids in groups.values():  # 正式配置每组四条，不进行跨题比较。
        values = points[ids]  # 本题原始连续多维奖励，负数与部分分原样保留。
        dominates = (values[None, :, :] >= values[:, None, :]).all(-1) & (values[None, :, :] > values[:, None, :]).any(-1)  # 第 i 行第 j 列表示 j 严格支配 i；相同点不互相支配。
        frontier = (~dominates.any(axis=1)).astype(np.float32)  # 只区分第一前沿与其余样本，不计算后续层级。
        centered[ids] = frontier - frontier.mean()  # 只减均值，不除标准差；全前沿与单样本组均为零。
    return centered  # 不做批内白化，不改变各题之间的优势尺度。
