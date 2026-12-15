"""复用发布版同一 CLI 对本地生成记录独立计分。"""
import sys,os,subprocess  # 不启动推理服务。
from pathlib import Path  # 指定已有输出。
from evaluate import root,here,alias,summarize  # 共享指标。
source,dest=map(lambda name:Path(name).resolve(),sys.argv[1:3])  # 评测阶段目录与全新输出目录。
dest.mkdir(parents=True,exist_ok=False)  # 不覆盖原评分。
(dest/"result").symlink_to(source/"result",target_is_directory=True)  # 仅复用模型回答。
env=dict(os.environ,PYTHONPATH=str(root/"gorilla/berkeley-function-call-leaderboard"))  # 评测依赖隔离。
subprocess.run([str(root/"bfcl-env/bin/python"),str(here/"official_cli.py"),"evaluate","--model",alias,"--test-category","all","--result-dir",str(dest/"result"),"--score-dir",str(dest/"score")],env=env,check=True)  # 采用相同评分器。
summarize(dest,alias,dest/"summary.json",allow_all_failed=True)  # 记录原有推理失败。
