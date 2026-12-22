"""下载固定版本的训练后端和优势函数，核对评测输入。"""
import hashlib,json,shutil,subprocess,warnings  # 标准库完成环境准备。
from pathlib import Path  # 从当前目录运行。
sources=json.loads(Path("sources.json").read_text())  # 使用记录的上游版本。
cache=Path(".cache")  # 各运行目录独立缓存。
for name in ("verl","GDPO"):  # 只提取算法所需的两个上游。
    repo,revision,_=sources[name]  # 固定提交。
    dest=cache/name  # 将依赖与公开代码分开。
    if not dest.exists():  # 复用已有目录。
        subprocess.run(["git","init",str(dest)],check=True)  # 创建依赖缓存。
        subprocess.run(["git","-C",str(dest),"fetch","--depth=1","https://github.com/"+repo+".git",revision],check=True)  # 下载固定版本。
        subprocess.run(["git","-C",str(dest),"checkout","--detach",revision],check=True)  # 使用指定快照。
    assert subprocess.check_output(["git","-C",str(dest),"rev-parse","HEAD"],text=True).strip()==revision  # 校验依赖。
official=cache/"official";official.mkdir(exist_ok=True)  # 保留本地模块名。
(official/"__init__.py").touch()  # Python 包入口。
for rel in ["trainer/ppo/core_algos.py","utils/torch_functional.py"]:  # 保留上游函数实现和许可证。
    shutil.copyfile(cache/"GDPO/verl-GDPO/verl"/rel,official/Path(rel).name)  # 与 BFCL 一致的导入方式。
for filename,digest in sources["sha256"].items():  # 数据与判据指纹。
    p=Path(filename)  # 从 reproduce 目录查找。
    if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest()!=digest:warnings.warn("请核对 "+filename)  # 列出版本差异。
