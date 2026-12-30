import json,os  # 读出逐题判据和训练方法。
from langdetect import DetectorFactory  # 固定语言检查器随机性。
from constraint_registry import INSTRUCTION_DICT  # 直接调用 MathIF 严格判据。
from prime_math import compute_score  # 直接沿用官方数学验收。
DetectorFactory.seed=42  # 固定重复判分结果。
def prompt(row,plain=False):  # 与作者 vllm_core.py 拼接相同。
    content=row['question']+r"Let's think step by step and output the final answer within \boxed{}."+('' if plain else ' '.join(row['constraint_desc']))  # 保留题目附加要求。
    return [dict(role='user',content=content)]  # 使用原生聊天模板。
def vector(text,row,strict=True,plain=False):  # 训练要求结束思考，终测按标准提取答案。
    names=[] if plain else row['constraint_name']  # 缺失维度不参与。
    answer=text.split('<think>')[1] if '<think>' in text else text  # 官方提取顺序。
    if '</think>' in answer:answer=answer.split('</think>')[1]  # 只判最终回答。
    elif strict:return [0]*(len(names)+1)  # 未完成思考不产生部分奖励。
    if '<answer>' in answer:answer=answer.split('<answer>')[1]  # 支持显式回答。
    answer=answer.split('</answer>')[0]  # 移除尾部标记。
    if not answer.strip():return [0]*(len(names)+1)  # 空回答不让禁词检查误过。
    bits=[int(compute_score(answer,row['answer'])[0])]  # 只认数学正确性。
    for name,args in zip(names,row['constraint_args']):  # 复用严格逐条判分。
        ch=INSTRUCTION_DICT[name](name)  # 每次使用新实例。
        ch.build_description(**{k:v for k,v in (args or {}).items() if v})  # 过滤空参数，与官方一致。
        if 'prompt' in (ch.get_constraint_args() or {}):ch.build_description(prompt=row['question'])  # 遵循作者处理顺序。
        bits.append(int(bool(ch.check_following(answer))))  # 逐位保留。
    return bits  # 不覆写答案位或指令位。
def metrics(bits):  # 逐题计算，聚合时每题等权。
    return dict(math=bits[0],joint=int(all(bits)),hacc=int(all(bits[1:])),sacc=sum(bits[1:])/(len(bits)-1))  # 联合、平均与全过。
def score_batch(data_sources,solution_strs,ground_truths,extra_infos,**kwargs):  # 接入 veRL 原批量检查器。
    out=[]  # 对齐 rollout 行序。
    for text,raw,info in zip(solution_strs,ground_truths,extra_infos):  # 一条完整回答只评一次。
        row=json.loads(raw);bits=vector(text,row)  # 仅返回真实维度。
        score=bits[0] if os.getenv('MATH_METHOD')=='mathonly' else sum(bits)/len(bits)  # 单目标只取数学位。
        out.append(dict(score=score,bit_mask=sum(b<<i for i,b in enumerate(bits)),n_bits=len(bits),sample_id=int(info['index']),unclosed=int('</think>' not in text),**metrics(bits)))  # 全部方法仍记录各项能力。
    return out  # 保留原始优势输入。
