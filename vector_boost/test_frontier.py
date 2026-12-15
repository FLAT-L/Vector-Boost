"""对照枚举法核对连续与二值奖励前沿。"""
import unittest,itertools  # 标准测试框架。
import numpy as np  # 训练使用单精度向量。
from vector_boost import frontier_advantage,maximal_masks  # 被测函数。

class Frontier(unittest.TestCase):  # 只做 CPU 测试。
    def test_ties(self):  # 重复项及交错分组。
        rewards=[[0,-2],[1,0],[1,-1],[0,1],[1,-1],[0,1]]  # 第二组互不支配。
        got=frontier_advantage(rewards,[1,2,1,2,1,2])  # 不假设相邻。
        np.testing.assert_allclose(got,[-2/3,0,1/3,0,1/3,0],atol=1e-7)  # 重复回答单独计重。
    def test_binary(self):  # 遍历三位向量的四回答无序组合。
        for masks in itertools.combinations_with_replacement(range(8),4):  # 包含重复、全同和不可比。
            values=[[int(bit) for bit in f"{m:03b}"] for m in masks]  # 展开每一位。
            ref=np.array([not any(v!=w and all(a<=b for a,b in zip(v,w)) for w in values) for v in values])  # 逐坐标定义。
            self.assertEqual(maximal_masks(masks),{m for m,yes in zip(masks,ref) if yes})  # 位掩码。
            np.testing.assert_array_equal(frontier_advantage(values,[0]*4),ref-ref.mean())  # 优势等价。
    def test_precision(self):  # 分数未被二值化。
        np.testing.assert_array_equal(frontier_advantage([[0,.3],[0,.4]],[1,1]),[-.5,.5])  # 较高的部分分应胜出。

if __name__=="__main__":unittest.main()  # 独立调用。
