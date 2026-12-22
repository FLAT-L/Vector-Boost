from pathlib import Path  # 在本实验私有副本中对齐更新口径。
import shutil  # 复制只读参考后端，避免污染其他实验。
root=Path("engine/verl")  # 本地副本会优先于全局依赖导入。
if not root.exists():shutil.copytree('.cache/verl/verl',root,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))  # 首次部署。
def edit(f,before,after):  # 仅在准备阶段对固定版本做局部替换。
    path=root/f;text=path.read_text()  # 保留旧路径和其他代码。
    if after in text:return  # 允许重复部署。
    assert text.count(before)==1,(path,before)  # 离线核对版本。
    path.write_text(text.replace(before,after))  # 不接触原始 veRL。
a='workers/actor/dp_actor.py'  # 只调整动态微批之间的累积权重。
edit(a,'                for data in micro_batches:\n                    # Support all hardwares','                token_total = mini_batch["attention_mask"][:, -mini_batch["responses"].shape[1]:].sum()  # 当前优化小批的完整输出长度。\n                for data in micro_batches:\n                    # Support all hardwares')  # 单轮回答无工具掩码。
edit(a,'loss = policy_loss * (len(data) / self.config.ppo_mini_batch_size)','loss = policy_loss * (response_mask.sum() / token_total.to(response_mask.device))  # 按输出 token 占比合并均值。')  # 真实 token 平均。
edit('workers/fsdp_workers.py','actor_module_fsdp.parameters(),\n                lr=optim_config.lr,','actor_module_fsdp.parameters(),\n                foreach=False,  # 逐参数更新，单卡不额外创建整模大小的中间列表。\n                lr=optim_config.lr,')  # 保留同一个 AdamW 优化器。
w='workers/fsdp_workers.py'  # 只在本轮独立的 FSDP actor 中改变状态搬运时机。
save_actor='        self.checkpoint_manager.save_checkpoint(local_path=local_path, hdfs_path=hdfs_path, global_step=global_step, max_ckpt_to_keep=max_ckpt_to_keep)\n        dist.barrier()'  # 仅匹配 actor 的保存出口。
edit(w,save_actor,save_actor+'''
        import gc  # PyTorch 2.6 的序列化闭包可能在保存返回后继续引用模型快照。
        device = get_torch_device()  # 使用当前 worker 所在设备。
        before = device.memory_allocated()  # 记录回收前的活跃张量字节数。
        gc.collect()  # 保存函数已退出，此时可以解开快照的循环引用。
        device.empty_cache()  # 将可释放的缓存归还驱动，供 vLLM 重新映射 KV。
        print(f"MathIF checkpoint GC step={global_step} freed={(before-device.memory_allocated())/2**30:.2f} GiB", flush=True)  # 随断点记录实际回收量。''')  # 不修改训练更新或采样设置。
edit(w,'        if self._is_offload_optimizer:\n            load_fsdp_optimizer(optimizer=self.actor_optimizer, device_id=get_device_id())','        self.actor.offload_per_step = self._is_offload_optimizer  # 反传期间让两个 AdamW 矩留在主存。')  # 沿用 worker 的实际卸载配置。
edit(a,'from verl.utils.fsdp_utils import FSDPModule, fsdp2_clip_grad_norm_','from verl.utils.fsdp_utils import FSDPModule, fsdp2_clip_grad_norm_, load_fsdp_optimizer, offload_fsdp_optimizer  # 复用 veRL 的搬运函数。')  # 不改变优化器实现。
edit(a,'            self.actor_optimizer.step()','''            offload = getattr(self, "offload_per_step", False)  # 保留未启用卸载时的原路径。
            if offload:  # 仅在梯度累积和裁剪都完成后需要 AdamW 状态。
                load_fsdp_optimizer(self.actor_optimizer, get_device_id())  # 原精度复制到本卡。
            self.actor_optimizer.step()  # 沿用原优化器、步数和学习率。
            if offload:  # 不让状态与下一小批的激活同时驻留。
                offload_fsdp_optimizer(self.actor_optimizer)  # 复制回主存，不清零动量。
                torch.cuda.current_stream().synchronize()  # 确保异步回传在读取主存状态前完成。''')  # 保持每步四次更新。
v='workers/rollout/vllm_rollout/vllm_rollout_spmd.py'  # 训练和验证使用独立的生成上限。
edit(v,'        self.inference_engine = LLM(','''        torch.cuda.empty_cache()  # 单次初始化时先归还未使用的缓存，保留常驻主权重。
        free_bytes, total_bytes = torch.cuda.mem_get_info()  # 读取当前卡加载 actor 后的实际余量。
        rollout_fraction = min(config.gpu_memory_utilization, 0.84 * free_bytes / total_bytes)  # 预留剩余空间的 16% 给运行时临时分配。
        print(f"MathIF vLLM: free={free_bytes/2**30:.2f} GiB, budget={rollout_fraction*total_bytes/2**30:.2f} GiB", flush=True)  # 记录各模型实际预算。
        self.inference_engine = LLM(''')  # 不手工假设层数、KV 头数、缓存精度或注意力架构。
edit(v,'gpu_memory_utilization=config.gpu_memory_utilization,','gpu_memory_utilization=rollout_fraction,  # 交给 vLLM 实测非 KV 开销和缓存块大小。')  # 不改变采样参数。
edit(v,'        # Offload vllm model to reduce peak memory usage','''        cache = getattr(getattr(self.inference_engine, "llm_engine", None), "cache_config", None)  # 引擎可提供的实际块数。
        print("MathIF KV: blocks", getattr(cache, "num_gpu_blocks", None), "tokens/block", getattr(cache, "block_size", None), flush=True)  # 不依赖统计字段继续执行。
        # Offload vllm model to reduce peak memory usage''')  # 新模型可直接检查缓存容量。
edit(v,'"top_k": self.config.val_kwargs.top_k,','"max_tokens": 16384, "seed": 42,  # 验证与终测同口径，训练结束自动还原配置。\n                "top_k": self.config.val_kwargs.top_k,')  # 原生上下文负责保存和恢复。
t='trainer/ppo/ray_trainer.py'  # 额外保存优势、真实长度和同题标识。
edit(t,'inputs = self.tokenizer.batch_decode(batch.batch["prompts"], skip_special_tokens=True)','reward_extra_infos_dict.update(group_id=batch.non_tensor_batch["uid"].tolist(), advantage=batch.batch["advantages"][:, 0].detach().cpu().tolist(), length=batch.batch["response_mask"].sum(-1).cpu().tolist())  # 训练逐回答留档。\n                            inputs = self.tokenizer.batch_decode(batch.batch["prompts"], skip_special_tokens=True)')  # 只丰富输出文件。
edit('workers/sharding_manager/fsdp_vllm.py','get_torch_device().manual_seed(gen_dp_rank + 1000)','from os import getenv  # 训练流需跟随实验种子，用外部参数设置。\n            get_torch_device().manual_seed(gen_dp_rank + 999 + int(getenv("MATHIF_SEED")))  # 同一张量并行组共享随机流。')  # vLLM 接管前创建的生成流。
c='utils/checkpoint/fsdp_checkpoint_manager.py'  # 仅改 MathIF 已有独立副本。
edit(c,'        if self.should_save_hf_model:', '        if self.should_save_hf_model and global_step == 48:  # 仅终测需要导出完整权重，中间步保留原生状态。')  # 配置和词表沿用上游。
edit(t,'        with open(local_latest_checkpointed_iteration, "w") as f:\n            f.write(str(self.global_steps))','''        pending = local_latest_checkpointed_iteration + ".writing"  # 旧指针在本次提交前始终有效。
        with open(pending, "w") as f:  # 所有原生文件及数据游标写完才会走到此处。
            f.write(str(self.global_steps))  # 保持 veRL 原有格式。
            f.flush()  # 提交缓冲。
            os.fsync(f.fileno())  # 先落盘。
        os.replace(pending, local_latest_checkpointed_iteration)  # 同目录原子替换。''')  # 避免写满盘时丢失恢复指针。
