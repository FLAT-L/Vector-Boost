import os,sys,json,statistics,time  # 记录逐题结果和均值。
from pathlib import Path  # 分模型保存测试快照。
from scoring import prompt,vector,metrics  # 共享数学及指令检查器。
from vllm import LLM,SamplingParams  # 复用官方推理方案。
from transformers import AutoTokenizer  # 使用训练同款分词器。
folder=Path(sys.argv[1]);model=sys.argv[2]  # 同一脚本接受裸模或终点权重。
folder.mkdir(exist_ok=True,parents=True)  # 各轮结果隔离。
os.environ.setdefault("MATHIF_JUDGE_RECORD",str(folder/"judge_pause.json"))  # 隔离单条数学判分。
rows=[json.loads(s) for s in Path('test.jsonl').read_text().splitlines()]  # 420 题固定顺序。
tok=AutoTokenizer.from_pretrained(os.environ['MODEL'])  # 训练和终测都只加一次起始标记。
seed=int(os.getenv('MATHIF_EVAL_SEED','42'))  # 终测沿用 42，裸模分别用 42、43、44。
llm=LLM(model=model,dtype='bfloat16',tensor_parallel_size=1,max_model_len=18432,max_num_seqs=64,gpu_memory_utilization=.68,seed=seed,enforce_eager=False,disable_async_output_proc=True,max_seq_len_to_capture=18432,compilation_config={"cudagraph_capture_sizes":list(range(1,65))})  # 复用 CUDA 图，覆盖所有评测批量和原上下文上限。
params=SamplingParams(temperature=1.,top_p=.95,top_k=-1,max_tokens=16384,seed=seed,n=1)  # 不选优。
escapes={0x85:r'\u0085',0x2028:r'\u2028',0x2029:r'\u2029'}  # 按 JSON 规范转义三种易被误认为记录边界的正文字符。
summary={}  # 分开记录有无指令的表现。
for plain,name in [(False,'test'),(True,'plain')]:  # 同题双口径。
    path=folder/(name+'.jsonl');done=[json.loads(s) for s in path.open() if s.strip()] if path.exists() else []  # 只按照文件换行续测，忽略正文内的 Unicode 段落分隔符。
    for start in range(len(done),len(rows),64):  # 分批落盘，避免丢整次结果。
        part=rows[start:start+64]  # 使用统一的题序和样本数。
        inputs=[dict(prompt_token_ids=tok.apply_chat_template(prompt(r,plain),add_generation_prompt=True)) for r in part]  # 显式传 ID，避免 vLLM 再次添加 BOS。
        outputs=llm.generate(inputs,params,use_tqdm=False)  # 顺序与请求对齐。
        tmp=folder/(name+'.writing')  # 分批提交，掉电或让卡时只需重采尚未提交的批次。
        with tmp.open('w') as log:  # 完整输出使用独立文件做原子替换。
            for entry in done:log.write(json.dumps(entry,ensure_ascii=False).translate(escapes)+'\n')  # 前面已完成的批次原样保留。
            for r,out in zip(part,outputs):  # 一题一条。
                v=out.outputs[0];text=v.text;bits=vector(text,r,False,plain)  # 按官方提取计分。
                m={'math':bits[0]} if plain else metrics(bits)  # 无指令只算数学。
                entry=dict(key=r['key'],bits=bits,length=len(v.token_ids),truncated=int(v.finish_reason=='length'),strict_joint=int(all(bits)),**m)  # 直接判完整续写的联合通过率。
                log.write(json.dumps(entry,ensure_ascii=False).translate(escapes)+'\n');done.append(entry)  # 仅保存判分字段。
        tmp.replace(path)  # 仅当整批评分完成才发布。
        print(time.strftime('%F %T'),name,len(done),len(rows),'math',statistics.mean(x['math'] for x in done),'mean_length',statistics.mean(x['length'] for x in done),flush=True)  # 汇报进展。
    summary[name]={k:statistics.mean(x[k] for x in done) for k in done[0] if k!='key' and isinstance(done[0][k],(float,int))}  # 同题等权。
    summary[name]['n']=len(done)  # 明确分母。
print(summary);tmp=folder/'summary.writing'  # 两套逐题文件写完才发布结果。
tmp.write_text(json.dumps(summary,indent=2));tmp.replace(folder/'summary.json')  # 整批完成后发布。
