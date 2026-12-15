"""在原训练依赖下，用合成张量核对优势入口。"""
import unittest, torch,numpy as np  # 不使用 CUDA。
from types import SimpleNamespace  # 只构造原始函数实际读取的字段。
import adapter  # 加载 veRL 适配入口。
from official.advantage import compute_advantage  # NVIDIA 原函数。
from rewards import vector  # 原高维判据。

class Adapter(unittest.TestCase):  # 单独核对不同优势规则。
    def test_methods(self):  # 四回答、不同长度、有填充。
        fmt=torch.tensor([1.,0.,1.,1.])  # 包括重复与不可比。
        corr=torch.tensor([0.,1.,1.,1.])  # 同一组两条全对。
        mask=torch.tensor([[1,0],[1,1],[1,1],[1,0]])  # 响应有效位。
        uids=np.array(["q"]*4)  # 同一道题。
        def tensor(x):return torch.zeros(4,2).scatter_(1,mask.sum(1,keepdim=True)-1,x[:,None])  # 奖励位。
        def sample():  # 分支使用独立数据。
            batch=dict(responses=mask,attention_mask=mask,token_level_scores=tensor(fmt+corr),token_level_rewards=tensor(fmt+corr)-.001*mask)  # 非零 KL。
            extra=dict(uid=uids,format=fmt.numpy(),correctness=corr.numpy(),n_bits=[2]*4,bit_mask=[1,2,3,3])  # 可控奖励。
            return SimpleNamespace(batch=batch,non_tensor_batch=extra)  # 最小字段。
        for name in ("gdpo","grpo","gdpohd","bvb2d"):  # 高维 VB 原生 veRL 另验。
            actual=adapter.advantage(sample(),"grpo",config=SimpleNamespace(official_estimator=name)).batch["advantages"]  # 入口。
            ref=sample()  # 官方独立输入。
            ref.batch.update(token_level_scores_format=tensor(fmt),token_level_scores_correctness=tensor(corr))  # 不用适配器回填。
            expected=compute_advantage(ref,"grpo" if name=="grpo" else "gdpo").batch["advantages"]  # 二值两通道版本。
            if name=="bvb2d":expected=torch.tensor([-.5,-.5,.5,.5])[:,None]*mask  # 前沿标记减均值。
            torch.testing.assert_close(actual,expected)  # 含 padding。
    def test_vector(self):  # 部分正确回答和冗余动作。
        gold='<tool_call>\n{"name":"f","parameters":{"x":1}}\n</tool_call>'  # 一个工具和一个参数。
        self.assertEqual(vector(gold,gold,1),[1,1,1,1])  # 完全正确。
        self.assertEqual(vector(gold+gold,gold,1),[1,1,1,0])  # 有额外调用。
        self.assertEqual(vector("<response>ok</response>","<response>ok</response>",1),[1,1])  # 非调用。

if __name__=="__main__":unittest.main()  # 在训练环境中执行。
