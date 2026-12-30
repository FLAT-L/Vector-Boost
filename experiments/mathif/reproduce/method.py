import os  # 读取本次队列选择的算法。
import numpy as np  # 沿用 BFCL 的按题分组实现。
import torch  # 沿用原后端数据设备。
from official.core_algos import compute_grpo_outcome_advantage  # NVIDIA 原版组内标准化。
from official.torch_functional import masked_whiten  # GDPO 最后一次批内白化。
if os.getenv("MATHIF_GEMMA")=="1":  # 显式区分基模续写和思考模板。
    from gemma.scoring import score_batch  # 整段续写使用隔离判分。
else:  # 默认保持原 Qwen 口径。
    from scoring import score_batch  # 只检查思考后的回答。
from verl.trainer.ppo import ray_trainer  # 与 BFCL 使用同一个优势接口。
def frontier_advantage(points, uids, layered=False):  # 两种方法共用同题分组和严格支配矩阵。
    groups = {}  # 仅用原 UID 分组，允许批次中的同题回答不相邻。
    for i, uid in enumerate(uids): groups.setdefault(uid, []).append(i)  # 保留重复回答的实际出现次数。
    centered = np.zeros(len(points), dtype=np.float32)  # CPU 每回答一个优势，随后复用原 token 掩码。
    for ids in groups.values():  # 本次同题八条，不进行跨题比较。
        values = points[ids]  # 保留每条回答和全部真实判据。
        dominates = (values[None, :, :] >= values[:, None, :]).all(-1) & (values[None, :, :] > values[:, None, :]).any(-1)  # 第 i 行第 j 列表示 j 严格支配 i；相同点不互相支配。
        frontier = (~dominates.any(axis=1)).astype(np.float32)  # 只区分第一前沿与其余样本，不计算后续层级。
        if not layered:  # 保留原 VB 计算。
            centered[ids] = frontier - frontier.mean()  # 只减组均值。
            continue  # VB 不计算下层。
        remaining = np.ones(len(ids), dtype=bool)  # 同层重复回答分别计数。
        while remaining.any():  # 每轮同时剥离一个非空前沿。
            layer = remaining & ~dominates[:, remaining].any(axis=1)  # 只在未剥离回答中找支配者。
            better = len(ids) - remaining.sum()  # 此前已移除的回答均在更高层。
            remaining[layer] = False  # 此后剩下的回答都在更低层。
            centered[np.asarray(ids)[layer]] = (remaining.sum() - better) / len(ids)  # 组内层间净胜率，分母含自身。
    return centered  # 不做批内白化，不改变各题之间的优势尺度。


def gdpo_vector_advantage(reward_vectors, uids, response_mask):  # 输入N×D真实奖励加零填充；所有真实维度权重为1。
    total = torch.zeros_like(reward_vectors[:, :1])  # 每回答一个累加值，不为每维重复创建完整token张量。
    scalar_mask = torch.ones_like(total)  # 单个outcome载体与原末token奖励求和等价。
    for j in range(reward_vectors.shape[1]):  # 缺失维度在同题整组全零，经原标准化自然贡献零。
        normalized, _ = compute_grpo_outcome_advantage(reward_vectors[:, j:j+1], scalar_mask, uids)  # 样本标准差和epsilon完全采用原GDPO函数。
        total = total + normalized  # 所有真实维度等权求和，不除以维数、不加入人工权重。
    return masked_whiten(total * response_mask, response_mask) * response_mask  # 最后一次广播并按原GDPO规则进行有效token批内白化。



def compute(data,adv_estimator=None,gamma=1.,lam=1.,num_repeat=1,multi_turn=False,norm_adv_by_std_in_grpo=True,config=None,**kwargs):  # 兼容 veRL 0.4.1。
    b=data.batch;n=data.non_tensor_batch;uid=n['uid']  # 保留每条回答的题组。
    mask=b['attention_mask'][:,-b['responses'].size(1):];b['response_mask']=mask  # 只在有效输出上计损失。
    method=os.environ['MATH_METHOD']  # 队列指定方法。
    if method in ('rate','mathonly'):  # 末词元记录平均通过率或数学正确性。
        adv,_=compute_grpo_outcome_advantage(b['token_level_scores'],mask,uid)  # 原版样本标准差与稳定项。
    else:  # 逐题不同宽度，尾部常数零在同题比较中不起作用。
        points=((np.asarray(n['bit_mask'],dtype=np.int64)[:,None]>>np.arange(max(n['n_bits'])))&1).astype(np.float32)  # 恢复原始奖励向量。
        if method in ('vb','layer'):adv=torch.as_tensor(frontier_advantage(points,uid,layered=method=='layer'),device=mask.device)[:,None]*mask  # 整条回答共享优势，不做方差缩放。
        elif method=='gdpo':adv=gdpo_vector_advantage(torch.as_tensor(points,device=mask.device),uid,mask)  # 各位权重全为一。
    b['advantages']=adv;b['returns']=adv  # 各组均不需要 critic。
    return data  # 原样交给统一 actor。
ray_trainer.compute_advantage=compute  # 与旧版一样只在加载本实验评分器时挂接。
