import sys,json,statistics,time  # 记录逐题结果和均值。
from pathlib import Path  # 分模型保存测试快照。
from scoring import prompt,vector,metrics  # 共享数学及指令检查器。
from vllm import LLM,SamplingParams  # 复用官方推理方案。
from transformers import AutoTokenizer  # 显式指定 Qwen3 思考模式。
folder=Path(sys.argv[1]);model=sys.argv[2]  # 同一脚本接受裸模或终点权重。
folder.mkdir(exist_ok=True,parents=True)  # 各轮结果隔离。
rows=[json.loads(s) for s in Path('test.jsonl').read_text().splitlines()]  # 420 题固定顺序。
tok=AutoTokenizer.from_pretrained(model)  # 保留同一聊天模板。
llm=LLM(model=model,dtype='bfloat16',tensor_parallel_size=1,max_model_len=18432,max_num_seqs=64,gpu_memory_utilization=.83,seed=42,enforce_eager=True)  # 单卡执行含思考的 16K 终测。
params=SamplingParams(temperature=1.,top_p=.95,top_k=-1,max_tokens=16384,seed=42,n=1)  # 不选优。
summary={}  # 带指令保留旧字段，另报两种数学正确率。
for plain,name in [(False,'test'),(True,'plain')]:  # 共用模型与题序。
    path=folder/(name+'.jsonl')  # 逐行保存判分。
    done=[json.loads(x) for x in path.open()] if path.exists() else []  # 按已完成题数继续。
    assert [x['key'] for x in done]==[x['key'] for x in rows[:len(done)]]  # 校对题序。
    for start in range(len(done),len(rows),64):  # 固定评测批次。
        part=rows[start:start+64]  # 末批保留余数。
        inputs=[tok.apply_chat_template(prompt(r,plain),add_generation_prompt=True,enable_thinking=True,tokenize=False) for r in part]  # 统一聊天模板。
        outputs=llm.generate(inputs,params,use_tqdm=False)  # 每题一次。
        with path.open('a') as f:  # 写入本地判分。
            for row,out in zip(part,outputs):  # 与题目对应。
                bits=vector(out.outputs[0].text,row,strict=False,plain=plain)  # 无指令只判数学。
                scores=dict(math=bits[0]) if plain else metrics(bits)  # 终测使用标准提取。
                entry=dict(key=row['key'],**scores)  # 仅保留汇总所需字段。
                print(json.dumps(entry),file=f);done.append(entry)  # 按行保存。
    assert len(done)==len(rows)==420  # 核对题数。
    for key in (('math',) if plain else ('joint','sacc','hacc','math')):  # 分口径统计。
        if all(key in r for r in done):summary['plain_math' if plain else key]=statistics.mean(r[key] for r in done)  # 旧文件缺少数学位时不猜测。
(folder/'summary.json').write_text(json.dumps(summary,indent=2))  # 报告文件使用百分数，此处保留比例。
