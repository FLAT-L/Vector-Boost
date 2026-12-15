"""只读公开 CSV，复算七个种子的终测、分项、配对与训练信号。"""
from pathlib import Path  # 按脚本位置查找数据。
import csv, statistics as st, math, itertools  # 仅使用标准库。
from statistics import mean,variance,stdev,median  # 样本统计。
root = Path(__file__).resolve().parents[1]  # 结果目录。
def read(name):  # 统一处理数字和文本字段。
    with (root/(name+'.csv')).open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))  # 原样读取列名。
ms=['bvb','bvb2d','grpo','gdpohd','gdpo','baseline']  # 复用存档标识。
seeds=range(7)  # 配对编号。
runs=read('measurements/runs')  # 官方计分。
keys=list(runs[0])[3:19]  # 从平均准确率到推理错误。
db={}  # 每次评测单独建索引。
for record in runs:  # 读取每项摘要。
    m,s=record['method'],int(record['seed'])  # 同编号配对。
    metrics={k:float(record[k]) for k in keys}  # 原始百分数。
    metrics['推理错误题数']=int(record['推理错误题数'])  # 保持整数计数。
    db[m,s]=dict(m=m,s=s,host=record['host'][0],metrics=metrics,val=metrics['Avg Acc'],sha=record['summary_sha256'],cats={},coverage={},err=metrics['推理错误题数'])  # 汇总。
def by(m):return [db[m,i] for i in seeds]  # 按编号读取。
rows=list(db.values())  # 覆盖裸模和五组训练。
for r in read('measurements/categories'):  # 分项原始计数。
    run=db[r['method'],int(r['seed'])]  # 定位一次评测。
    c,n,ok=r['category'],int(r['总题数']),int(r['正确'])  # 分母和正确数。
    run['cats'][c]=dict(accuracy=ok/n,total_count=n,correct_count=ok)  # 未舍入分项。
    run['coverage']['BFCL_v3_'+c]=dict(inference_errors=int(r['推理错误']),format=dict(attempts=int(r['助手回复数'])))  # 结构率分母。
R={}  # 每步记录。
for part in ('train','validation'):  # 区分留出集和训练。
    for row in read('measurements/'+part):  # 按种子和步号整理。
        m,s,i=row['method'],int(row['seed']),int(row['step'])  # 训练键。
        rec={k:(int(v) if v.isdecimal() else float(v)) for k,v in row.items() if k not in ('method','host') and v}  # 缺测保留为空。
        R[m,s,part,i]=rec  # 保存组计数。
        if part=='train':db[m,s].setdefault('steps',{})[str(i)]=rec  # 额外日志字段。
def roll(r,i,sub='train'):return R[r['m'],r['s'],sub,i]  # 按原步号访问。
overlap={(r['左'],r['右']):[int(r[k]) for k in ('同对','仅左对','仅右对','同错')] for r in read('measurements/overlap')}  # 单轮配对。
def pair(a,b):return overlap[a,b]  # 不发布题号。
def fmt(r):return r['metrics']['回复结构']  # 实际生成的结构率。
def rate(r,k):return r['metrics']['延迟均值 s' if 'Mean' in k else '延迟 P95 s']  # 推理延迟。
def agg(m,key='Avg Acc'):return [r['metrics'][key]for r in by(m)]  # 跨种子汇总。
nm=dict(zip(ms,['VB 高维','VB 二维','GRPO','GDPO 高维','GDPO 二维','裸模'])) # 展示用名称
colors=dict(zip(ms,['#00796c','#315dcc','#986010','#b04371','#7743b0','#677680'])) # 统一配色
train=ms[:-1];allrows=[r for m in ms for r in by(m)];ts=range(1,101);vs=range(0,101,10) # 固定排序
cats='live_simple live_multiple live_parallel live_parallel_multiple live_relevance live_irrelevance simple java javascript multiple parallel parallel_multiple irrelevance multi_turn_base multi_turn_miss_func multi_turn_miss_param multi_turn_long_context'.split() # 实际分类
cn='Live·简单 Live·多工具选择 Live·并行 Live·并行多工具 Live·该调用 Live·应拒调 Python·简单 Java·简单 JS·简单 离线·多工具选择 离线·并行 离线·并行多工具 离线·应拒调 多轮·基本 多轮·缺工具 多轮·缺参数 多轮·长上下文'.split() # 分类中文名
sizes={c:rows[0]['cats'][c]['total_count']for c in cats} # 每次同样的题量
w={c:(sizes[c]/2251 if c.startswith('live')else .25 if c.startswith('multi_turn')else 1/15 if c in ('java','simple','javascript')else .2)/3 for c in cats} # 复刻官方聚合
rejs=['live_irrelevance','irrelevance'];groups=[rejs,cats[0:4],['live_relevance'],cats[6:12],cats[13:]] # 不相交的贡献
def fc(r,sel):return sum(r['cats'][c]['accuracy']*w[c]*100 for c in sel) # 精确贡献
def hit(r,cs):return 100*sum(r['cats'][c]['correct_count']for c in cs)/sum(sizes[c] for c in cs) # 按题加权
def diff(a,b,key='Avg Acc'):return [i-j for i,j in zip(agg(a,key),agg(b,key))] # 成对差值
def info(x):return [mean(x),variance(x),stdev(x),median(x),min(x),max(x)] # 描述统计
def ci(x): # 七种子的推断
 u=mean(x);h=2.446911851*stdev(x)/math.sqrt(7);loo=[(sum(x)-v)/6 for v in x] # t 区间及逐次留一
 p=sum(abs(sum(k*v for k,v in zip(signs,x)))>=abs(sum(x))-1e-9 for signs in itertools.product((-1,1),repeat=7))/128 # 双侧全部枚举
 return [u,u-h,u+h,sum(v>0 for v in x),sum(v==0 for v in x),sum(v<0 for v in x),p,min(loo),max(loo),mean(x[:6])] # 原始双侧值
comps=[('bvb','gdpohd'),('bvb2d','gdpo'),('bvb','bvb2d'),('gdpohd','gdpo'),('bvb','grpo'),('bvb2d','grpo'),('grpo','gdpo'),('grpo','gdpohd'),('bvb','gdpo'),('bvb2d','gdpohd')] # 全部十对
def step(r,i,k):return r['steps'][str(i)].get(k,0.) # 无验证或保存的步计零
def timing(r,k='step'):return sum(step(r,i,'timing_s/'+k) for i in ts) # 100步
def hours(r):return timing(r)/3600 # 训练时间
def series(r,k): # 逐步时间序列
 if k.startswith('val_'):return [roll(r,i,'validation')[k[4:]] for i in vs] # 留出验证
 if '/' in k:return [step(r,i,k)for i in ts] # 日志
 if k in ['signal','diff','deep','vary','comparable']:return [100*roll(r,i)[k]/roll(r,i)['groups']for i in ts] # 组比例
 return [roll(r,i)[k]for i in ts] # 训练
def avg(r,k,win=slice(None)):return mean(series(r,k)[win]) # 窗口平均
def across(m,k,win=slice(None)):return [avg(r,k,win)for r in by(m)] # 种子均值
last=slice(90,100);early=slice(0,10) # 两个窗口
def total(m,k):return sum(roll(r,i)[k]for r in by(m)for i in ts) # 按组汇总
def perf(r):return [hours(r),timing(r,'testing')/60,timing(r,'save_checkpoint')/60,(timing(r)-timing(r,'testing')-timing(r,'save_checkpoint'))/100,timing(r,'gen')/100,timing(r,'update_actor')/100,max(series(r,'perf/max_memory_allocated_gb'))] # 性能表
labels='reply noop bare marker recovered broken unclear called'.split()  # 互斥现象。
counts={(r['method'],int(r['seed']),r['category']):{k:int(r[k]) for k in labels} for r in read('refusal/counts')}  # 按题型计数。
controls=read('refusal/controls')  # 纯 None 正负对照。
def summary(m,reject):  # 对两类请求分别汇总。
    data=[r for r in controls if r['method']==m and r['task']==('reject' if reject else 'call')]  # 对照子集。
    return {'n':sum(int(r['items']) for r in data),'none':sum(int(r['only_None']) for r in data)}  # 按题次累加。
old={k:r['val'] for k,r in db.items()}  # 原始总分。
methods=['baseline','bvb','bvb2d','grpo','gdpohd','gdpo']  # 拒调表排序。
cs=['live_irrelevance','irrelevance']  # 两类拒调题。
def one(m,s,c): # 各项明细
 q=counts[m,s,c];total=sum(q.values()) # 完整
 z=[q[k]for k in labels];a,b,d,e,f,g,h,j=z # 计数
 return [total-j,a+b,d+e,f+g,h,total-j-f-g,total-j-f,a+b+d+e,d,f,g,a,b,e,j] # 各口径
def vals(m,s,c=None): # 官方等权
 if c:return [v*100/sizes[c] for v in one(m,s,c)] # 按题
 return [st.mean(x)for x in zip(*(vals(m,s,c)for c in cs))] # 两类均值
def means(m,c=None):return list(map(st.mean,zip(*(vals(m,s,c) for s in seeds)))) # 跨种子
def pooled(m):return list(map(sum,zip(*(one(m,s,c) for s in seeds for c in cs)))) # 合并题数
def penalty(m,s,k):return sum((vals(m,s,c)[0]-vals(m,s,c)[k])*w for c,w in zip(cs,[882/2251/3,1/15])) # 对总分影响
def result(m,s,k):return old[m,s]-penalty(m,s,k) # 仅修改拒调题的反事实计算

if __name__=='__main__':  # 直接打印均值、样本标准差与方差。
    for k in keys:  # 所有公开指标。
        print(k)  # 表名。
        for method in ms:print(nm[method],info(agg(method,k))[:3])  # 各组等权。
    for left,right in comps:print(left,right,ci(diff(left,right)))  # 配对差值与区间。
