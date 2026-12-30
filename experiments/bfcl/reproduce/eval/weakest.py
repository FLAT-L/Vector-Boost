"""按方法传入各个种子的第 100 步验证文件，复算五个维度。"""
import json,os,sys,statistics  # 只输出各项汇总。
from pathlib import Path  # 读取本地验证快照。
from rewards import gold_calls,vector,original_score,redirect_stdout,sink  # 复用高维判据与原始匹配。

def dimensions(answer,gold):  # 每个判据返回适用的各次结果。
    with redirect_stdout(sink): _,fmt,_,_=original_score(answer,gold)  # 与训练格式位一致。
    bits=vector(answer,gold,fmt)  # 无论训练方法，统一按高维向量重评。
    yield "输出格式",bits[0]  # 每题一次。
    goals=gold_calls(gold)  # 只统计题目要求的工具和实参。
    if not goals:  # 无工具题只检查直接应答。
        yield "有效直接应答",bits[1]  # 无需调用时的回答。
        return  # 无额外动作判据仅适用于调用题。
    pos=1  # 跳过格式位。
    for goal in goals:  # 目标调用逐次计数。
        yield "目标工具命中",bits[pos]  # 每次目标工具一位。
        pos+=1  # 接下来是实参。
        for _ in goal["parameters"]:  # 每个实参一位。
            yield "实参键值匹配",bits[pos]  # 按原向量顺序取值。
            pos+=1  # 移向下一位。
    yield "无额外动作",bits[pos]  # 整题只计一次。

def measure(path,golds):  # 题序可能随验证批次改变。
    results={}  # 各维的逐次通过记录。
    rows=[json.loads(line) for line in Path(path).read_text().split("\n") if line.strip()]  # 不按回答中的段落符切行。
    if len(rows)!=len(golds) or {r["input"] for r in rows}!=golds.keys():raise ValueError("验证题目与留出集不一致")  # 离线核对分母。
    for row in rows:  # 按解码后的提示匹配。
        for key,value in dimensions(row["output"],golds[row["input"]]):results.setdefault(key,[]).append(value)  # 排除不适用项。
    return {k:(sum(v),len(v)) for k,v in results.items()}  # 保留整数计数。

if __name__=="__main__":  # 每次调用只传入一种方法。
    import pyarrow.parquet as pq,yaml  # 读取与训练相同的数据和长度。
    from transformers import AutoTokenizer  # 还原验证文件的提示。
    tok=AutoTokenizer.from_pretrained(os.getenv("VB_MODEL",".cache/model"),local_files_only=True)  # 使用本地基模。
    args=yaml.safe_load(Path("reproduce/train/common.yaml").read_text())["overrides"]  # 沿用左截断长度。
    limit=int(next(a.split("=")[1] for a in args if a.startswith("data.max_prompt_length=")))  # 不另设固定窗口。
    golds={}  # 用提示索引标准答案。
    for row in pq.read_table(".cache/ToolRL/dataset/rlla_4k/test.parquet").to_pylist():  # 只读留出集。
        ids=tok.apply_chat_template(row["prompt"],add_generation_prompt=True)  # 与训练时一致。
        key=tok.decode(ids[-limit:],skip_special_tokens=True)  # 与验证输出的解码方式一致。
        if key in golds:raise ValueError("解码后的提示不唯一")  # 避免离线聚合错配。
        golds[key]=row["reward_model"]["ground_truth"]  # 不导出题目。
    runs=[measure(path,golds) for path in sys.argv[1:]]  # 各次运行等权。
    for k in sorted(runs[0],key=lambda k:statistics.mean(r[k][0]/r[k][1] for r in runs)):  # 最弱维度排在首位。
        rates=[100*r[k][0]/r[k][1] for r in runs]  # 按各次运行的实际分母计算。
        print(k,statistics.mean(rates),statistics.stdev(rates) if len(rates)>1 else None,[r[k] for r in runs])  # 均值、样本标准差和计数。
