"""从复跑目录提取无题面、无回复的评分与组信号 CSV，输出至标准输出。"""
import csv,json,sys  # 解析本地采样与官方结果。
from collections import defaultdict  # 同题合并。
from pathlib import Path  # 明确实验目录。
import numpy as np  # 单精度重建。

def activity(method,group):  # 只传入可还原的四回答组。
    if method in ("bvb","gdpohd"):  # 同题真实位宽。
        points=np.array([[(int(r["bit_mask"])>>j)&1 for j in range(int(r["n_bits"]))] for r in group],dtype=np.float32)  # 拆解位掩码。
    else:points=np.array([[r["format"],r["correctness"]] for r in group],dtype=np.float32)  # 官方连续评分。
    if method=="grpo":scores=points.sum(axis=1)  # 只计原始奖励差异。
    elif method in ("gdpo","gdpohd"):scores=((points-points.mean(0))/(points.std(0,ddof=1)+np.float32(1e-6))).sum(1)  # 批内白化前。
    else:  # 两种 VB 在存在支配关系时有信号。
        a,b=points[:,None,:],points[None,:,:]  # 同题两两对照。
        return bool(((a>=b).all(-1)&(a>b).any(-1)).any())  # 严格支配。
    return bool(np.ptp(scores)>1e-6)  # 忽略浮点残差。

def collect(path):  # 接收 runs/方法/种子 目录。
    method=path.parent.name  # 与原始标识一致。
    writer=csv.writer(sys.stdout)  # 仅写聚合记录。
    writer.writerow(["method","seed","split","step","n","format","correctness","score","groups","signal"])  # 主要曲线。
    for part in ("rollouts","validation"):  # 仅训练按组恢复。
        for file in sorted((path/part).glob("*.jsonl"),key=lambda f:int(f.stem)):  # 步号顺序。
            rows=[json.loads(line) for line in file.read_text().splitlines() if line.strip()]  # 每次只读一步。
            groups=defaultdict(list)  # 输入文本不写入公开记录。
            if part=="rollouts":  # 验证每题只抽一次。
                for r in rows:groups[r["input"]].append(r)  # 原 UID 未单独保存。
            valid=[g for g in groups.values() if len(g)==4]  # 丢弃无法区分的重复题面。
            fmt,corr=np.mean([[r["format"],r["correctness"]]for r in rows],axis=0,dtype=np.float64)  # 统一观察分。
            writer.writerow([method,path.name,part,int(file.stem),len(rows),fmt,corr,fmt+corr,len(valid),sum(activity(method,g) for g in valid)])  # 无输入与回复。
if __name__=="__main__":collect(Path(sys.argv[1]).resolve())  # 本地路径。
