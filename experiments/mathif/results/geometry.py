"""离线复算 MathIF 的奖励相关性和拼接优势余弦。仅依赖 NumPy。"""
import sys, json  # 可选地从私有数值记录生成公开统计。
from pathlib import Path  # 相对脚本定位数据。
from collections import Counter  # 合并同批的重复奖励模式。
import numpy as np  # 双精度离线统计。
root = Path(__file__).resolve().parent  # 统计目录。
sys.path.insert(0, str(root.parents[2]))  # 使用仓库已有前沿算法。
from vector_boost import frontier_advantage  # 第一前沿减组均值。
names = ['GRPO-VB','GRPO-Rate','GDPO','分层 Pareto','GRPO-Sum','GRPO-All']  # 最后两项仅回放。
sources = ['vb','rate','gdpo','layer']  # 每个来源均回放六种算法。
def z(x):  # 同题八条回答按样本标准差归一。
    return (x-x.mean(1,keepdims=True))/(x.std(1,ddof=1,keepdims=True)+1e-6)  # 沿用稳定项。
def replay(width, mask, weights=None, stats=None):  # 每行一个题组，缺失位在整组恒为零。
    bits = (mask[:,:,None] >> np.arange(4)) & 1  # 低位为数学，后面依次是各条指令。
    score = bits.sum(2)  # 通过的真实判据数。
    total = z(bits).sum(2)  # GDPO 等权逐维标准化。
    if stats is None:  # 导出时按该步实际有效 token 数计算白化参数。
        mean = np.average(total,weights=weights)  # 每个有效 token 计一次。
        sd = np.sqrt((((total-mean)**2)*weights).sum()/(weights.sum()-1)+1e-8)  # 样本方差修正。
        stats = mean,sd  # 公开两个批统计量即可复算。
    gdpo = (total-stats[0])/stats[1]  # 保留批内平移。
    n,g = mask.shape  # 题组数、每组回答数。
    vb = frontier_advantage(bits.reshape(-1,4),np.repeat(np.arange(n),g)).reshape(n,g)  # 原版 VB。
    a,b = mask[:,:,None],mask[:,None,:]  # 比较组内通过项集合。
    dom = ((a&b)==a)&(a!=b)  # 后者严格支配前者。
    left = np.ones_like(mask,bool)  # 未分层的回答。
    layer = np.zeros_like(mask,float)  # 记录层间净胜率。
    while left.any():  # 逐层剥离前沿。
        front = left & ~(dom & left[:,None,:]).any(2)  # 本层候选。
        higher = g-left.sum(1,keepdims=True)  # 高层回答数。
        left &= ~front  # 同时移除本层。
        layer += front*(left.sum(1,keepdims=True)-higher)/g  # 低层人数减高层人数再除组大小。
    adv = np.stack([vb,z(score/width),gdpo,layer,z(score),z((score==width).astype(float))],2)  # 回答一一配对。
    rate = (score/width).astype(np.float32)  # 单精度通过率。
    tied = np.ptp(rate,axis=1)==0  # 单独复现存档里的同分组舍入残差。
    delta = rate[tied,0]-rate[tied].cumsum(1)[:,-1]/g  # 八次单精度累加再取平均。
    adv[tied,:,1] = (delta/(np.sqrt(g*delta**2/(g-1))+1e-6))[:,None]  # 同组共享该微小偏移。
    return bits,adv,stats  # 返回同序结果。
data = root/'patterns.tsv'  # 匿名批次统计。
if __name__=='__main__' and sys.argv[1:]:  # 仅在显式提供数值记录时重新导出。
    lines = []  # 每批合并相同题组。
    errors = {k:0 for k in sources}  # 与训练存档交叉验证。
    for file in sys.argv[1:]:  # 私有文件每行是运行路径和按组排列的数值数组。
        for line in Path(file).read_text().splitlines():  # 全部训练步。
            path,groups = json.loads(line)  # 每条记录依次为宽度、位掩码、未闭合标记、有效长度和优势。
            key = path.split('/')[0].split('_')[0]  # 仅保留算法。
            w,m,u,l,saved = np.array(groups).transpose(2,0,1)  # 拆出五个字段。
            bits,adv,(mu,sd) = replay(w[:,:1],m.astype(int),l)  # 按真实批次回放。
            errors[key] = max(errors[key],abs(adv[:,:,sources.index(key)]-saved).max())  # 报告最大误差。
            patterns = Counter(f'{int(i[0])}{int(j.sum())}'+''.join(format(int(v),'x') for v in sorted(k)) for i,j,k in zip(w,u,m))  # 未闭合均为全零。
            lines.append('\t'.join([key,str(mu),str(sd),' '.join(f'{p}:{count}' for p,count in sorted(patterns.items()))]))  # 去掉题序。
    data.write_text('\n'.join(sorted(lines))+'\n')  # 不公开运行顺序。
    print(errors)  # 展示回放精度。
rows = []  # 聚合后的匿名组。
for line in data.read_text().splitlines():  # 每行一批，保留 GDPO 白化边界。
    key,mu,sd,hist = line.split('\t')  # 来源、均值、分母和模式直方图。
    for item in hist.split():  # 逐个还原组的出现次数。
        p,count = item.split(':')  # 首位是宽度，次位是未闭合数量，其余八位为排序后的十六进制掩码。
        rows.extend([[sources.index(key),float(mu),float(sd),int(p[0]),int(p[1]),*[int(v,16) for v in p[2:]]]]*int(count))  # 保留重复样本。
r = np.array(rows)  # 每组一行。
width = r[:,3:4].astype(int)  # 实际维数。
bits,A,_ = replay(width,r[:,5:].astype(int),stats=(r[:,1:2],r[:,2:3]))  # 在相同样本上计算所有方法。
raw = np.where(np.arange(4)<width[:,:,None],bits,np.nan)  # 缺失位不进入任一配对。
closed = np.where((np.arange(8)>=r[:,4:5])[:,:,None],raw,np.nan)  # 排序后前几个零可代表未闭合回答。
within = raw-raw.mean(1,keepdims=True)  # 去除同题均值。
def corr(x):  # 对每一对真实存在的维度计算 Pearson。
    out = np.empty((4,4))  # 对称相关矩阵。
    for i,j in np.ndindex(4,4):  # 各对分母可不同。
        pair = x[:,:,[i,j]].reshape(-1,2)  # 只取当前两个位置。
        out[i,j] = np.corrcoef(pair[np.isfinite(pair).all(1)].T)[0,1]  # 仅用共同观测。
    return out  # 各对相关系数。
def cosine(a):  # 直接拼接，保留所有零优势。
    flat = a.reshape(-1,len(names))  # 一条回答一个数，算法按列。
    gram = flat.T@flat  # 全部回答的内积。
    norm = np.sqrt(gram.diagonal())  # 各列的欧氏长度。
    denom = np.outer(norm,norm)  # 两列长度的乘积。
    return np.divide(gram,denom,out=np.full_like(gram,np.nan),where=denom>0)  # 零向量的余弦无定义。
clean = A.copy()  # 敏感性分析。
clean[np.ptp(A[:,:,1],axis=1)==0,:,1] = 0  # 通过率完全相同的组归零。
full = (bits.sum(2)==width).any(1)  # 是否至少有一条全过。
active = np.ptp(A[:,:,0],axis=1)>0  # VB 是否提供组内区分。
if __name__=='__main__':  # 直接执行时打印结果。
    for x in [raw,within,closed]: print(corr(x).round(4))  # 三种相关性。
    print(cosine(A).round(6),cosine(clean)[0,1])  # 主结果及去残差复核。
    print(len(A),np.isfinite(raw).sum((0,1)),full.sum(),active.sum(),(active&~full).sum(),r[:,4].sum())  # 核对分母。
def table(title,labels,cols,matrix,scale=1):  # 热力图同时显示精确数值。
    head = ''.join(f'<th>{c}</th>' for c in cols)  # 列名。
    html = f'<section><h3>{title}</h3><div><table><tr><th></th>{head}</tr>'  # 窄屏可横滑。
    for label,row in zip(labels,matrix):  # 一行一个维度或来源。
        html += f'<tr><th>{label}</th>'  # 行名。
        for v in row:  # 正负两色。
            color = '0,111,101' if v>=0 else '193,76,23'  # 正绿负橙。
            alpha = min(1,abs(v)/scale)**(3 if scale==1 else 1)*.92  # 余弦用三次方增强高值区分。
            ink = 'white' if alpha>.62 else '#132f39'  # 明暗对比。
            html += f'<td style="background:rgba({color},{alpha:.3f});color:{ink}">{v:.4f}</td>' if np.isfinite(v) else '<td>—</td>'  # 零向量留空。
        html += '</tr>'  # 行结束。
    return html+'</table></div></section>'  # 独立热图。
if __name__=='__main__':  # 同步生成独立网页。
    slots = ['数学','指令 1','指令 2','指令 3']  # 指令为题内位置。
    page = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>MathIF · 奖励相关性与优势余弦</title>
<style>body{font:16px/1.75 system-ui;color:#173443;background:#f3f7f6;margin:4vw auto;padding:0 4%;max-width:990px}section{background:white;border:1px solid #dae5e4;border-radius:16px;padding:2%;margin:18px 0}h3{margin:0 0 12px}h2{margin-top:2em}a,b,small{color:#006f65}div{overflow:auto}table{border-spacing:3px;width:100%;font-variant-numeric:tabular-nums;white-space:nowrap}td,th{text-align:center;padding:9px;border-radius:5px}th:first-child{text-align:left}small{letter-spacing:2px;font-weight:bold}p{max-width:56em}</style>
<main><small>VECTOR BOOST　 /　 MATHIF　 /　 QWEN3-4B</small><h1>奖励相关性与优势余弦</h1>
<p>四种训练方法各跑三次，每次 48 步，每步 64 题，每题 8 条回答。共 36,864 个同题组、294,912 条训练回答。重复采样按出现次数计入。<a href="https://github.com/FLAT-L/Vector-Boost/tree/main/experiments/mathif/results">下载匿名统计和复算代码 ↗</a></p>
<h2>01　哪些判据会同时通过？</h2><p>每题有一个数学判据和一至三条指令。指令编号表示题内顺序，具体要求随题变化。每对只使用两位都存在的回答，涉及指令 3 的配对有 98,304 条，其余涉及指令 2 的有 196,608 条，其余有 294,912 条。绿色表示正相关，橙色表示负相关，绝对值达到 0.30 时颜色饱和。</p>"""  # 数据与图例。
    for title,x in [('全部回答 · Pearson 相关系数',raw),('同题组内 · 各位先减去本题八条回答的均值',within),('仅保留已闭合思考的回答 · Pearson 相关系数',closed)]:  # 三种诊断。
        page += table(title,slots,slots,corr(x),.30)  # 缺位按对排除。
    page += f"""<p>有 {int(r[:,4].sum()):,} 条回答缺少思考结束标记，检查器将全部判据同时置零。排除这些回答后，数学与指令呈微弱负相关。共同失败能解释相当一部分正相关，但筛选也改变了样本构成。位置相关性无法证明具体能力相互独立。</p>
<h2>02　同一批回答，训练信号有多像？</h2><p>每种算法在每个原始批次上重算优势，每条回答保留一个数。按相同顺序拼成长度 294,912 的向量，直接求内积再除以两向量长度之积。保留零组，不逐组归一，也不平均各组余弦。颜色越深，优势方向越相似。</p>"""  # 区分指标。
    page += table('全量拼接 · 余弦相似度',names,names,cosine(A))  # 主表。
    subsets = [(names[i]+' 采样',r[:,0]==i) for i in range(4)]+[(f'{i} 条指令',width[:,0]==i+1) for i in range(1,4)]+[('有全过回答',full),('无全过回答',~full)]  # 来源与结构。
    page += table('GRPO-VB 与其他方法 · 每行独立拼接',[k for k,s in subsets],names[1:],[cosine(A[s])[0,1:] for k,s in subsets])  # 来源敏感性。
    page += f"""<p>一条指令增加到三条时，VB 与 Rate、GDPO、分层 Pareto 的余弦都下降。有全过回答时，第一前沿恰好是全过集合，VB 和 All 的组间缩放仍有差异。没有全过回答的 {(~full).sum():,} 组中，VB 仍能区分 {(active&~full).sum():,} 组（{active[~full].mean():.2%}）。此时 All 全为零，余弦无定义。以上衡量回答级优势，实际参数梯度还取决于模型与损失。</p>
<h2>03　复算口径</h2><p>VB 对第一前沿指示值减组均值。分层 Pareto 逐层移除前沿，用低层人数减高层人数后除以 8。Rate、Sum、All 分别以通过比例、通过项数、全过标志为奖励，减去组均值再除以样本标准差加百万分之一。Sum 和 All 仅做离线回放。</p>
<p>GDPO 逐位组内标准化再求和，按原批次有效输出 token 数加权白化，保留平移和缩放。Rate 训练记录中有 554 个同分组因单精度舍入产生共同偏移。复算保留这一效应。把同分组归零后，VB 与 Rate 的余弦从 {cosine(A)[0,1]:.6f} 变为 {cosine(clean)[0,1]:.6f}。</p></main></html>"""  # 实测误差与对照。
    (root.parent/'geometry.html').write_text(page,encoding='utf8')  # 无外部依赖。
