"""为当前 Gemma 私有 veRL 副本校正局部注意力左边界。"""
from pathlib import Path  # 只处理本实验独立引擎。
import shutil  # 不修改已有 Qwen 或共享包。

def align(model):  # 仅在模型载入后、FSDP 包装前调用。
    if model.config.model_type=='gemma3_text' and model.config._attn_implementation=='flash_attention_2':  # 仅处理已核实的组合。
        for layer in model.model.layers:  # 全局注意力不启用局部窗口。
            attn=layer.self_attn  # 修改运行时的距离参数，导出配置保持原样。
            if attn.is_sliding:attn.sliding_window=model.config.sliding_window-1  # 左边 511 个位置，加上当前位置为 512。

def keep_allocator():  # 仅在 veRL 的休眠推理引擎创建后登记。
    import atexit  # 只在 Python 正常退出时调用。
    from vllm.device_allocator.cumem import CuMemAllocator  # 使用 vLLM 0.8.5.post1。
    alloc=CuMemAllocator.get_instance()  # 只使用当前进程的专用分配器。
    @atexit.register  # 正常退出时执行。
    def release_pools():  # PyTorch 2.6 需先释放缓存池，再析构持有的自定义分配器。
        alloc._mathif_keepalive=[pair[1] for pair in alloc.allocator_and_pools.values()]  # 保留底层分配器到内存池销毁后。
        alloc.allocator_and_pools.clear()  # 仅退出时移除池引用，训练中不做回收。

if __name__=='__main__':  # 只在部署时准备私有副本。
    import os,json  # 仅读取用户本地提供的模型。
    model=Path(os.environ['MATHIF_MODEL']).resolve()  # 基模保持只读。
    dest=Path('.cache/gemma-model')  # 本地生成带续写模板的入口。
    dest.mkdir(parents=True)  # 每个复现目录首次准备一次。
    for src in model.iterdir():  # 不复制模型权重。
        if src.name not in ('tokenizer_config.json','chat_template.jinja') and src.is_file(): (dest/src.name).symlink_to(src)  # 复用本地文件。
    config=json.loads((model/'tokenizer_config.json').read_text())  # 仅改副本的模板。
    config['chat_template']=Path(__file__).with_name('chat_template.jinja').read_text()  # 训练与评测一致。
    (dest/'tokenizer_config.json').write_text(json.dumps(config))  # 由分词器自动加载。
    engine=Path('.cache/engine-gemma')  # 隔离两种模型的适配。
    shutil.copytree('engine',engine,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))  # 使用已准备的公共后端。
    worker=engine/'verl/workers/fsdp_workers.py'  # 实际模型加载入口。
    source=Path('engine/verl/workers/fsdp_workers.py').read_text()  # 重跑仍从原代码生成。
    point='            # Apply Liger kernel to the model if use_liger is set to True'  # 只有 actor 需要适配。
    assert source.count(point)==1  # 离线检查插入点。
    text=source.replace(point,'            from gemma_attention import align  # 仅当前训练进程。\n            align(actor_module)  # 不改权重和配置。\n'+point)  # 保留其余调用。
    compile(text,str(worker),'exec');worker.write_text(text)  # 上线前编译。
    rollout=Path('verl/workers/rollout/vllm_rollout/vllm_rollout_spmd.py')  # 本轮 vLLM 训练入口，裸模评测不启用休眠。
    code=(Path('engine')/rollout).read_text()  # 不接触原版。
    marker='        cache = getattr(getattr(self.inference_engine,'  # 在引擎已加载、首次休眠前注册。
    assert code.count(marker)==1  # 离线核验。
    code=code.replace(marker,'        from gemma_attention import keep_allocator  # 生命周期修复。\n        keep_allocator()  # 仅在退出时生效。\n'+marker)  # 训练时不触碰张量。
    compile(code,str(rollout),'exec');(engine/rollout).write_text(code)  # 复用同一引擎副本。
