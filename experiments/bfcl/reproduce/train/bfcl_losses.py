# SPDX-License-Identifier: Apache-2.0
# 依照 verl-project/verl 的 verl/trainer/ppo/core_algos.py，将两个策略损失适配到 0.4.1 的四返回值接口。
# 上游实现见 https://github.com/verl-project/verl/blob/main/verl/trainer/ppo/core_algos.py 。
import torch  # 复用当前训练环境的张量运算。
from verl.trainer.ppo.core_algos import agg_loss, register_policy_loss  # 使用原框架的聚合与注册方法。
from verl.utils.torch_functional import masked_mean  # 统计值与旧 actor 保持一致。


@register_policy_loss("gspo")  # 只在导入此模块的独立训练进程中注册。
def gspo(old_log_prob, log_prob, advantages, response_mask, loss_agg_mode, config):  # 标量组和 VB 组共用同一接口。
    delta = log_prob.float() - old_log_prob.float()  # 小截断幅度要求至少以单精度求对数概率差。
    length = response_mask.sum(-1, keepdim=True).clamp_min(1)  # 排除填充，仅保留生成部分。
    mean_delta = (delta.detach() * response_mask).sum(-1, keepdim=True) / length  # 每条回答共享一个对数比。
    ratio = (delta - delta.detach() + mean_delta).clamp_max(10.0).exp()  # 与上游一致，前向取序列比，反向在各有效位置传播。
    bounded = ratio.clamp(1.0 - config.clip_ratio_low, 1.0 + config.clip_ratio_high)  # 两侧截断宽度由训练配置提供。
    raw, clipped = -advantages * ratio, -advantages * bounded  # 保持组内优势的原符号和尺度。
    loss = agg_loss(torch.maximum(raw, clipped), response_mask, loss_agg_mode)  # 先在回答内平均，再按回答平均。
    fraction = masked_mean((clipped > raw).float(), response_mask)  # 沿用上游按有效 token 统计的截断比例。
    return loss, fraction, masked_mean(-delta.detach(), response_mask), loss.new_zeros(())  # 最后一项为未使用的双截断统计。


@register_policy_loss("cispo")  # 在同一个 0.4.1 注册表中新增独立损失项。
def cispo(old_log_prob, log_prob, advantages, response_mask, loss_agg_mode, config):  # 优势在原有的上游评分器产生。
    delta = (log_prob.detach().float() - old_log_prob.detach().float()).clamp(-20.0, 20.0)  # 重要性权重停止梯度，保留上游数值保护。
    ratio = delta.exp()  # 逐个生成 token 求新旧概率比。
    weight = ratio.clamp(1.0 - config.clip_ratio_low, 1.0 + config.clip_ratio_high)  # 低侧宽度取 1 时没有正的下限。
    loss = agg_loss(-weight * advantages * log_prob.float(), response_mask, loss_agg_mode)  # 权重到达上限后仍对当前策略的对数概率求导。
    fraction = masked_mean((ratio != weight).float(), response_mask)  # 仅报告权重被截断的有效位置比例。
    return loss, fraction, masked_mean(-delta, response_mask), loss.new_zeros(())  # 延用原 actor 的指标顺序。
