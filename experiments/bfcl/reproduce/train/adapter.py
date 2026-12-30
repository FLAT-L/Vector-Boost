"""将 NVIDIA 原版奖励、GDPO/GRPO 优势接到已跑 BVB 的 veRL 后端。"""
import os  # 只抑制官方评分器逐回答打印，不改变评分。
from contextlib import redirect_stdout  # 日志过滤不影响任何张量。
import torch  # 奖励通道的设备、类型与原响应张量一致。
from official.reward import RewardManager  # 直接使用作者完整提示解码及四通道评分。
from vb.advantage import frontier_advantage  # 连续二维前沿。
from baselines.gdpo.advantage import gdpo, gdpo_vector_advantage  # 原始和扩展对照。
from baselines.grpo.advantage import grpo  # 标量对照。
from official.rlla import compute_score  # 满足现有后端的自定义评分入口导入约定。
from verl.workers.reward_manager.batch import BatchRewardManager  # 复用已有日志、验证和奖励张量封装。
from verl.trainer.ppo import ray_trainer  # 仅替换优势接口，不修改 actor、采样器或优化器。
original_batch_verify = BatchRewardManager.verify  # 保留历史 BVB 的 response-only 解码方法，高维对照原样复用。


if os.environ.get("BFCL_NOISE_METHOD"):  # 仅扩展实验需要训练批次标记。
    from robust import add_bit  # 在长度重排之前生成配对随机位。

def highdim_score(data_sources, solution_strs, ground_truths, extra_infos, **kwargs):  # 与旧 BVB 相同的奖励输入接口，不进行前沿选取。
    from rewards import vector, original_score  # 直接调用历史高维 BVB 的两项函数，禁止另造奖励定义。
    records = []  # 每回答仍沿用 bit_mask/n_bits 载体，允许超过64维的Python整数。
    with open(os.devnull, 'w') as sink, redirect_stdout(sink):  # 仅过滤原评分器的重复打印。
        for answer, gold in zip(solution_strs, ground_truths):  # 题目顺序与旧 BatchRewardManager 解码结果一致。
            _, fmt, corr, _ = original_score(answer, gold)  # 格式位与原 BVB 完全同源。
            bits = vector(answer, gold, fmt)  # 原维度、原顺序、原匹配规则不变。
            records.append(dict(score=float(fmt + corr), format=float(fmt), correctness=float(corr), acc=int(all(bits)), bit_fraction=sum(bits)/len(bits), bit_mask=sum(v << j for j, v in enumerate(bits)), n_bits=len(bits)))  # score仅作观察，优势读取每一真实位而非合成分。
            if os.environ.get("BFCL_NOISE_METHOD"): add_bit(extra_infos[len(records)-1],records[-1])  # 只改变训练奖励。
    return records  # 不计算支配关系，不调用旧 BVB 的前沿选择。


def verify(self, data):  # 输入是同一次采样后的原始 DataProto，题号与顺序不变。
    if 'robust_slot' in data.non_tensor_batch or os.environ.get('EXPERIMENT_NAME', '').endswith(('-gdpohd','-gdpohd_noise')): return original_batch_verify(self, data)  # 高维对照复用旧BVB解码及highdim_score，其他实验保持原路径。
    with open(os.devnull, "w") as sink, redirect_stdout(sink):  # 官方原函数会逐次打印，避免日志占据主要时间。
        score, fmt, correctness, length = RewardManager(self.tokenizer, 0)(data, 0)  # 奖励调度均关闭，因此 step 不参与公式。
    values = torch.stack([score.sum(-1), fmt.sum(-1), correctness.sum(-1), length.sum(-1)], dim=-1).tolist()  # 四通道的终点奖励还原为逐回答标量。
    return [dict(score=s, format=f, correctness=c, length_reward=l) for s, f, c, l in values]  # 保留作者原始各通道；不把最高奖励误标成包含拒调任务的整题准确率。


def advantage(data, adv_estimator, gamma=1.0, lam=1.0, num_repeat=1, multi_turn=False, norm_adv_by_std_in_grpo=True, config=None):  # 接受现代 veRL 原生调用签名。
    response_mask = data.batch["attention_mask"][:, -data.batch["responses"].shape[-1]:]  # 有效响应 token 掩码，包括 EOS，排除 padding。
    data.batch["response_mask"] = response_mask  # 保留现代 actor 和统计函数需要的同一掩码。
    if config.official_estimator == 'gdpohd':  # 只更换奖励通道数量，保留GDPO标准化与白化公式。
        widths = data.non_tensor_batch['n_bits']  # 每题真实维数由旧BVB评分器决定，同题四回答维数相同。
        masks = data.non_tensor_batch['bit_mask']  # Python整数保留任意长度向量，不转换为固定64位整数。
        dimension = int(max(widths))  # 每批只求一次最大维数，避免每回答重复扫描整个批次。
        vectors = torch.tensor([[float((int(bits) >> j) & 1) if j < int(width) else 0.0 for j in range(dimension)] for bits, width in zip(masks, widths)], dtype=data.batch['token_level_scores'].dtype, device=response_mask.device)  # 仅为批次载体补零，不添加奖励维度。
        data.batch['advantages'] = gdpo_vector_advantage(vectors, data.non_tensor_batch['uid'], response_mask)  # 不执行任何Pareto或排名计算。
        data.batch['returns'] = data.batch['advantages']  # 无critic接口继续复用。
        return data  # 其余旧分支完全不变。
    if config.official_estimator == "bvb2d":  # 新对照只替换优势映射，verify 完全复用 GDPO 官方 RewardManager。
        centered = frontier_advantage(data.non_tensor_batch["format"], data.non_tensor_batch["correctness"], data.non_tensor_batch["uid"])  # 严格使用同题的官方两个奖励通道。
        values = torch.as_tensor(centered, dtype=data.batch["token_level_scores"].dtype, device=response_mask.device)  # 每回答仅传一个标量到既有张量设备。
        data.batch["advantages"] = values[:, None] * response_mask  # 将整条回答优势广播至有效 token，padding 为零。
        data.batch["returns"] = data.batch["advantages"]  # 无 critic 的接口继续复用优势张量。
        return data  # 不进入 GDPO 的通道标准化或批内白化。
    for name in ("format", "correctness"):  # GDPO 两通道从官方评分额外信息恢复，不从标量反推。
        channel = torch.zeros_like(data.batch["token_level_scores"])  # 每条回答只在最后一个有效 token 放置该通道奖励。
        values = torch.as_tensor(data.non_tensor_batch[name].astype(float), dtype=channel.dtype, device=channel.device)  # 重排后附属信息仍与原回答对齐。
        channel[torch.arange(len(values), device=channel.device), response_mask.sum(-1).long() - 1] = values  # 与作者 RewardManager 的赋值位置完全一致。
        data.batch["token_level_scores_" + name] = channel  # 作者 GDPO 分支直接读取这两个字段。
    return {"grpo": grpo, "gdpo": gdpo}[config.official_estimator](data, gamma, lam, num_repeat)  # GDPO 按通道组内标准化再 token 批内白化；GRPO 读含 KL 的总奖励。


BatchRewardManager.verify = verify  # 既有奖励管理器只更换评分入口；生命周期和结果存档不变。
ray_trainer.compute_advantage = advantage  # 训练驾驶进程使用官方优势，GPU worker 仍完全复用 BVB 后端。
