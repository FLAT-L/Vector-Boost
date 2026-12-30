"""BFCL 高维噪声与干净对照。由实验评分器导入，复用原训练器和评分器。"""
import os  # 读取原实验的采样种子和算法名。
import numpy as np  # 单独生成随机位，避免动到训练框架的随机状态。
from verl.trainer.ppo.ray_trainer import RayPPOTrainer  # 复用单卡原始重排函数。

original_balance = RayPPOTrainer._balance_batch  # 此模块只在首次导入时安装一次。

def paired_balance(self, batch, *args, **kwargs):  # 训练每步的四次采样已合并，此时还未按长度重排。
    seed = int(os.environ["BFCL_NOISE_SEED"])  # 与原始采样种子对齐。
    slots = np.arange(len(batch))  # 以题序和题内采样序号确定位置，不使用随机 UUID。
    batch.non_tensor_batch["robust_slot"] = slots  # 仅训练需要切换到高维打分。
    noisy = os.environ["BFCL_NOISE"] == "1"  # 干净组完全不加入新位。
    bits = np.random.default_rng([20261224, seed, int(self.global_steps)]).integers(0, 2, size=len(batch)) if noisy else [None] * len(batch)  # 逐回答独立采样，三种算法配对。
    meta = batch.non_tensor_batch["extra_info"]  # veRL 将该字段传给原版批量评分器。
    batch.non_tensor_batch["extra_info"] = np.array([dict(item, rb_slot=i, rb_noise=bit) for i,(item,bit) in enumerate(zip(meta,bits))], dtype=object)  # 每行单独复制，防止同题四条共享字典覆盖噪声。
    return original_balance(self, batch, *args, **kwargs)  # 伴随原批次重排，回答和随机位始终一起移动。

RayPPOTrainer._balance_batch = paired_balance  # 原版验证和 BFCL 终测都不走训练批重排。

def add_bit(extra, row):  # 评分器已按题目构建真实的高维整数掩码。
    if "rb_slot" not in extra: return  # 保持原验证字段和评分。
    width, mask = row["n_bits"], row["bit_mask"]  # 原真实维数和位掩码。
    row.update(slot=extra["rb_slot"], clean_n_bits=width, clean_mask=mask, clean_sum=mask.bit_count())  # 原始准确率和满足比例也按真实维度保留。
    if extra["rb_noise"] is not None:  # 只有噪声组走此分支。
        bit = int(extra["rb_noise"])  # 精确二值，不重新采样。
        row.update(noise=bit, n_bits=width+1, bit_mask=mask | (bit << width))  # 附加在本题末尾，零也占一维。
    if os.environ["BFCL_NOISE_METHOD"] == "grpo": row["score"] = float(row["bit_mask"].bit_count())  # 真实位和新增位等权求和，保留组内标准化。
