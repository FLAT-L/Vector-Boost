import json,random,re,itertools,difflib,collections,os  # 固定数据生成与文本去重。
from pathlib import Path  # 路径相对本次实验目录。
import pyarrow.parquet as pq,pyarrow as pa  # 生成训练后端所需文件。
from constraint_registry import INSTRUCTION_DICT,INSTRUCTION_CONFLICTS  # 引用作者的模板和冲突表。
from constraint_util import count_words  # 与词数检查器一致。
from prime_math import _last_boxed_only_string  # 提取最后一个完整框内答案。
from transformers import AutoTokenizer  # 核验聊天模板与实际提示长度。
from scoring import prompt  # 训练和评测共用提示拼接。
random.seed(42)  # 固定划分与指令，训练种子另定。
tok=AutoTokenizer.from_pretrained(os.environ.get('MATHIF_MODEL') or '../models/Qwen3-4B',local_files_only=True)  # 用目标模型的实际分词器核验输入长度。
test=[dict(json.loads(line),key=f'{f.stem}:{i}') for f in sorted(Path('data').glob('[a-z]*.jsonl')) for i,line in enumerate(f.open(),1) if line.strip()]  # 只读取公开语料，排除系统元数据。
def norm(q):return ' '.join(q.lower().split())  # 统一空白与大小写。
def grams(s):  # 十词连续片段。
    t=s.split()  # 以空白切分。
    return set(zip(*(t[i:] for i in range(10))))  # 短题仍由全文精确比对覆盖。
bank={norm(t['question']) for t in test}|{norm(json.loads(l)['problem']) for l in open('math500.jsonl')}  # 全量排除终测题。
index=collections.defaultdict(set)  # 加速近似查重。
for q in bank:  # 只需与评测题比对。
    for g in grams(q):index[g].add(q)  # 建立倒排索引。
seen=set();buckets=collections.defaultdict(list)  # 依学科和难度分层。
for i,t in enumerate(pq.read_table('train.parquet').to_pylist()):  # 保留原始行号。
    q=t['problem'];s=norm(q);a=_last_boxed_only_string(t['solution'])  # 框内文本为判分依据。
    if not a or s in bank or s in seen or len(q)>3000:continue  # 舍弃不可判题及重复题。
    if any(difflib.SequenceMatcher(None,s,b).ratio()>=.9 for b in set().union(*(index.get(g,()) for g in grams(s)))):continue  # 排除十词重合且高度相似的测题。
    seen.add(s);buckets[t['type'],t['level']].append(dict(key=f'math-{i}',question=q,answer=a,level=t['level'],subject=t['type']))  # 每个题干只入池一次。
ranked=[]  # 按各层内部百分位交错抽样。
for group in buckets.values():  # 保持原始层权重。
    random.shuffle(group);ranked.extend(((j+random.random())/len(group),r) for j,r in enumerate(group))  # 打散层内顺序。
chosen=[r for _,r in sorted(ranked,key=lambda x:x[0])[:1152]]  # 本轮只建训练和验证两份。
valid=chosen[::9];train=[r for i,r in enumerate(chosen) if i%9]  # 128题固定验证，1024题训练。
repeat='combination:repeat_prompt'  # 沿用 POLPO 对复述指令的兼容规则。
conflicts={k:set(v) for k,v in INSTRUCTION_CONFLICTS.items()}  # 不修改上游原表。
conflicts[repeat]={'startend:quotation','change_case:english_capital','change_case:english_lowercase','detectable_format:multiple_sections','language:response_language'}  # 仅供训练与验证。
types=[k for k in INSTRUCTION_DICT if k!='language:response_language']  # 语言保留至官方终测。
def augment(row,k):  # 构造兼容的指令与参数。
    q=row['question'];a=row['answer']  # 固定同一数学目标。
    while True:  # 重抽互相冲突的要求。
        names=random.sample(types,k)  # 先采样指令顺序。
        if any(y in conflicts[x] for x,y in itertools.permutations(names,2)):continue  # 双向检查。
        if 'punctuation:no_comma' in names and (',' in a or repeat in names and ',' in q):continue  # 排除逗号冲突。
        args=[];desc=[];words=[]  # 持久化全部判分参数。
        for name in names:  # 使用作者生成函数。
            ch=INSTRUCTION_DICT[name](name)  # 每条独立实例。
            desc.append(ch.build_description(**({'prompt_to_repeat':q} if name==repeat else {})))  # 复述的对象是原题。
            p=ch.get_constraint_args() or {};args.append(p)  # 固定参数供统一复算。
            words+=p.get('keywords',[])+p.get('forbidden_words',[])+([p['keyword']] if 'keyword' in p else [])  # 检查关键词交集。
            fixed=(q if repeat in names else '')+' '+a  # 必须出现的题干与答案。
            if name=='keywords:forbidden_words' and not ch.check_following(fixed):break  # 过滤不可避免的禁词。
            if p.get('relation')=='less than' and not ch.check_following(fixed):break  # 不强制超过次数或词数上限。
        else:  # 全部判据生成成功。
            if len(set(words))!=len(words):continue  # 不让关键词互相重叠。
            return dict(row,constraint_name=names,constraint_args=args,constraint_desc=desc)  # 真实维数由列表长度决定。
def pack(r,i):  # 保留完整检查器输入，避免嵌套稀疏字段被补空值。
    return dict(data_source='mathif',prompt=prompt(r),reward_model=dict(style='rule',ground_truth=json.dumps(r)),extra_info=dict(index=i))  # 各版本拥有独立序号。
def export(rows,split):  # 离线构建与核验。
    records=[pack(r,i) for i,r in enumerate(rows)]  # 共享数据快照。
    sizes=[len(tok.apply_chat_template(r['prompt'],add_generation_prompt=True,enable_thinking=True)) for r in records]  # 禁止悄悄截掉指令。
    print(split,len(records),max(sizes),collections.Counter(c for r in rows for c in r['constraint_name']))  # 留下分布。
    assert max(sizes)<=2048 and len(set(prompt(r)[0]['content'] for r in rows))==len(rows)  # 仅用于离线验收。
    pq.write_table(pa.Table.from_pylist(records),split+'.parquet')  # 保留原始 train.parquet 不覆盖。
versions=[]  # 各题三版本放到三个不同区段。
for r in train:  # 每个数学题配三种独立提示。
    group=[augment(r,k) for k in (1,2,3)];random.shuffle(group);versions.append(group)  # 避免按难度顺序形成课程。
order=random.Random(int(os.environ["MATHIF_ORDER"]));rows=[]  # 按运行参数设置题序，训练器关闭二次洗牌。
for phase in zip(*versions):  # 原题的三个版本不会进入同一步。
    part=list(phase);order.shuffle(part);rows.extend(part)  # 所有方法使用相同题序。
if os.getenv('MATHIF_REORDER'):  # 可选的阶段内二次洗牌。
    rng=random.Random(int(os.environ['MATHIF_REORDER']))  # 对照组复用相同参数。
    for start in range(0,len(rows),1024):  # 三个区段独立打乱。
        part=rows[start:start+1024];rng.shuffle(part);rows[start:start+1024]=part  # 保留各段样本。
validation=[]  # 验证采用逐条增加约束的同题设计。
for r in valid:  # 同一原题各用三次。
    full=augment(r,3)  # 随机排列三个相容约束。
    for k in (1,2,3):validation.append(dict(r,**{f:full[f][:k] for f in ('constraint_name','constraint_args','constraint_desc')}))  # 采用嵌套前缀。
assert (len(rows),len(validation),len(test))==(3072,384,420)  # 离线核验分母。
export(rows,'fit');export(validation,'dev')  # 两份共享输入。
Path('test.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in test))  # 按固定行序测试。
print(tok.apply_chat_template(prompt(rows[0]),add_generation_prompt=True,tokenize=False)[-60:])  # 核验默认思考模板。
