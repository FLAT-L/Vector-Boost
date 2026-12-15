"""准备本地依赖，不训练模型。"""
import ast, hashlib, json, shutil, subprocess, sys, warnings  # 只提取上游所需定义。
from pathlib import Path  # 实验内缓存。
root = Path(__file__).resolve().parents[2] / ".cache"  # 与 Git 跟踪文件隔离。
sources = json.loads(Path(__file__).with_name("sources.json").read_text())  # 固定来源。

def extract(source, target):  # 从 GDPO 的原始源码构造适配模块。
    target.mkdir(parents=True,exist_ok=True)  # 不修改上游工作树。
    for rel in ("utils/reward_score/rlla.py","trainer/ppo/core_algos.py","utils/torch_functional.py"):  # 原文件逐字保留。
        shutil.copyfile(source/rel,target/Path(rel).name)  # 训练使用固定版本。
    def select(file, names, imports, dest):  # 提取类与函数，保留原始实现。
        text=(source/file).read_text()  # 不导入训练库。
        nodes=[n for n in ast.parse(text).body if getattr(n,"name",None) in names]  # 按名称选择顶层定义。
        prefix=text[:text.index("import ",text.index("License"))].rsplit("\n",1)[0]  # 原文件的许可说明。
        header="\n".join(x for x in prefix.splitlines() if x.startswith("#"))  # 只保留注释。
        (target/dest).write_text(header+"\n# 仅调整导入，保留上游函数体。\n"+imports+"\n"+"\n\n".join(ast.get_source_segment(text,n) for n in nodes)+"\n")  # 写入自有缓存。
    select("trainer/main_ppo.py",{"_select_rm_score_fn","RewardManager"},"import torch\nfrom verl import DataProto\nfrom . import rlla","reward.py")  # 仅使用 RLLA 数据。
    select("trainer/ppo/ray_trainer.py",{"compute_advantage"},"from verl import DataProto\nfrom . import core_algos\nfrom .torch_functional import masked_whiten","advantage.py")  # 保留分支。
    (target/"__init__.py").touch()  # 上游模块相对导入。

def prepare():  # 只在用户主动准备时访问网络。
    root.mkdir(exist_ok=True)  # 缓存仅属于此任务。
    for name in ("verl","GDPO","ToolRL","gorilla"):  # 单独准备四个来源。
        repo,sha,_=sources[name]  # 原始提交。
        path=root/name  # 分项目缓存。
        if not (path/".git").exists():subprocess.run(["git","init",str(path)],check=True)  # 初始化独立缓存。
        def git(*args):return subprocess.run(["git","-C",str(path),*args],check=True)  # 不使用强制覆盖。
        if name=="gorilla": git("sparse-checkout","set","berkeley-function-call-leaderboard")  # 仅展开 BFCL。
        git("fetch","--depth=1","https://github.com/"+repo+".git",sha)  # 仅取固定提交。
        git("checkout","--detach",sha)  # 复现原始代码。
    extract(root/"GDPO/verl-GDPO/verl",root/"official")  # 复用算法函数。
    for file,digest in sources["sha256"].items():  # 独立记录训练数据与评分器指纹。
        if hashlib.sha256((root/file).read_bytes()).hexdigest()!=digest:warnings.warn("指纹不一致，请核对 "+file)  # 提醒检查 Git LFS。
    if "--no-model" not in sys.argv:  # 可使用已有权重。
        from huggingface_hub import snapshot_download  # 只在需要时加载。
        repo,sha,_=sources["model"]  # 固定基模。
        snapshot_download(repo,revision=sha,local_dir=root/"model")  # 使用标准缓存机制。

if __name__=="__main__":prepare()  # 导入不触发下载。
