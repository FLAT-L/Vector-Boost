"""从汇总 CSV 重建离线报告。只依赖 Python 标准库。"""
import csv, html, math  # 读取统计、转义并取整坐标刻度。
from pathlib import Path  # 从文件位置定位审阅包。
root=Path(__file__).resolve().parent  # 结果目录。
methods={'vb':'GRPO-VB','rate':'GRPO-Rate','gdpo':'GDPO','layer':'分层 Pareto','baseline':'Qwen3-4B 裸模'}  # 方法固定顺序。
colors={'vb':'#006f66','gdpo':'#7253a5','rate':'#c65b21','layer':'#3067ae','baseline':'#737985'}  # 全文统一颜色。
metrics=['joint','sacc','hacc']  # 公开统计口径。
labels=['Joint Acc','SAcc','HAcc']  # 表头。
def read(name):  # 读取分类或逐步记录。
    with (root/(name+'.csv')).open(encoding='utf8') as f:return list(csv.DictReader(f))  # 按列名解析。
test,dev,steps=map(read,['test','dev','steps'])  # 三套分母各自处理。
def table(head,body):  # 统一表格。
    def cell(t,tag):  # 仅为取得最高均值的 VB 得分着色。
        value,top=t if isinstance(t,tuple) else (t,False)  # 普通文字沿用原样。
        attr=' class="best"' if top else ''  # 标记最高分。
        return f'<{tag}{attr}>{html.escape(str(value))}</{tag}>'  # 对显示内容转义。
    def row(cols,tag):return '<tr>'+''.join(cell(t,tag) for t in cols)+'</tr>'  # 表格行。
    return '<div class="scroll"><table><thead>'+row(head,'th')+'</thead><tbody>'+''.join(row(x,'td') for x in body)+'</tbody></table></div>'  # 窄屏可滑动。
def detail(title,body):return '<details><summary>'+title+'</summary>'+body+'</details>'  # 点击打开。
def item(rows,m,key):  # 按方法和统计范围取汇总行。
    return next(r for r in rows if r['method']==m and r['group']==str(key))  # 表格只读取汇总值。
def score(row,c):  # 格式化均值和离散度。
    value=f"{float(row[c]):.2f}"  # 均值。
    return value+(f" ± {float(row[c+'_sd']):.2f}" if row[c+'_sd'] else '')  # 单次初测仅列得分。
def ranked(rows,r,c):  # 同一张表内按类别或步号比较原始均值。
    values=[float(v[c]) for v in rows if v['group']==r['group']]  # 只比较同一指标。
    top=r['method']=='vb' and float(r[c])==max(values)>min(values)  # 并列最高也标示，全员相同则不标。
    return score(r,c),top  # 均值和标准差一起显示。
def series(rows,col):  # 同步长跨运行平均。
    return {m:sorted((int(r['group']),float(r[col])) for r in rows if r['method']==m) for m in list(methods)[:4]}  # 按步数排序。
def plot(rows,col):  # 使用离线 SVG，取值为实际步数。
    curves=series(rows,col);train=rows is steps  # 不插补初始训练点。
    x=lambda i:52+680*(i-int(train))/(48-int(train))  # 坐标按步数排列。
    band=[(float(r[col]),float(r[col+'_sd'])) for r in rows if r['method'] in curves]  # 只统计当前图绘制的四组数据。
    low=min(v-sd for v,sd in band)  # 包含所有曲线的阴影下缘。
    high=max(v+sd for v,sd in band)  # 包含所有曲线的阴影上缘。
    pad=max(1,(high-low)*.04)  # 两端各留数据跨度的 4%，至少一个百分点。
    bottom,top=max(0,math.floor(low-pad)),min(100,math.ceil(high+pad))  # 每张图独立缩放到有效百分比范围。
    tick=10 if top-bottom>35 else 5 if top-bottom>15 else 1  # 在可见范围内使用整齐的百分比刻度。
    y=lambda v:250-225*(v-bottom)/(top-bottom)  # 折线、阴影、数据点和网格共享同一映射。
    buf=['<svg viewBox="0 0 760 290" role="img" aria-label="'+col+'">']  # 可伸缩图。
    for v in range(math.ceil(bottom/tick)*tick,top+1,tick):buf.append(f'<path d="M52 {y(v)}H732" stroke="#d9e2e7"/><text x="43" y="{y(v)+5}" text-anchor="end">{v}%</text>')  # 从图内第一个整刻度起画横向网格。
    for i in (int(train),12,24,36,48):buf.append(f'<text x="{x(i)}" y="278" text-anchor="middle">{i}</text>')  # 横轴。
    for m in ['layer','gdpo','rate','vb']:  # 四条独立系列。
        a=curves[m];color=colors[m]  # 统一色标。
        bounds=[]  # 误差带按步显示跨运行的离散程度。
        for sign,part in [(1,a),(-1,a[::-1])]:  # 顺序绘制上下边界。
            for i,v in part:  # 每个步号对应一个样本标准差。
                sd=float(item(rows,m,i)[col+'_sd'])  # 百分点。
                bounds.append(f'{x(i)},{y(max(0,min(100,v+sign*sd)))}')  # 限制在有效显示范围。
        buf.append(f'<polygon points="{" ".join(bounds)}" fill="{color}" opacity=".10"/>')  # 半透明区间。
        coords=' '.join(f'{x(i)},{y(v)}' for i,v in a)  # 主线。
        buf.append(f'<g fill="{color}"><polyline points="{coords}" fill="none" stroke="{color}" stroke-width="3"/>')  # 绘制。
        for i,v in a:buf.append(f'<circle cx="{x(i)}" cy="{y(v)}" r="{2 if train else 5}"><title>{methods[m]} · Step {i} · {score(item(rows,m,i),col)}%</title></circle>')  # 悬浮读数。
        buf.append('</g>')  # 结束曲线。
    return ''.join(buf)+'</svg>'  # 图表。
def summary(key):  # 来源与主表共用读数。
    return table(['方法','次数']+labels,[[methods[m],r['n']]+[ranked(test,r,c) for c in metrics] for m in methods for r in [item(test,m,key)]])  # 统一单位。
main=summary('overall')  # 全集主表。
n=sum(int(item(test,m,'overall')['n']) for m in methods if m!='baseline')  # 完整终测次数。
def breakdown(names):  # 每个指标分开列示。
    return ''.join('<h3>'+label+'（%）</h3>'+table(['类别']+list(methods.values()),[[title]+[ranked(test,item(test,m,key),c) for m in methods] for key,title in names.items()]) for label,c in zip(labels,metrics))  # 各类别的均值和标准差。
sources=breakdown(dict(gsm8k='GSM8K',math500='MATH-500',minerva='Minerva',olympiad='Olympiad',aime='AIME'))  # 来源。
legend=''.join(f'<span style="color:{colors[m]}">● {methods[m]}</span>' for m in list(methods)[:4])  # 图例。
def charts(c):return '<div class="grid"><div><h3>训练 · 各步均值</h3>'+plot(steps,c)+'</div><div><h3>开发集 · 每 12 步</h3>'+plot(dev,c)+'</div></div>'  # 双面板。
def devtable(c):return table(['方法','0','12','24','36','48'],[[methods[m]]+[ranked(dev,item(dev,m,i),c) for i in range(0,49,12)] for m in list(methods)[:4]])  # 开发集完整统计。
page=f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>MathIF · Vector Boost 实验报告</title>
<style>body{{margin:0;color:#172c3a;background:#f6f8f8;font:16px/1.7 system-ui,sans-serif}}main{{max-width:1090px;margin:auto;padding:40px 4%}}header{{border-top:5px solid #00736a;padding-top:20px}}small,b,summary{{color:#006f66}}h1{{font-size:clamp(28px,4vw,43px);line-height:1.24;margin:14px 0}}h2{{margin:34px 0 12px;font-size:24px}}h3{{font-size:16px;margin:12px 0 0}}section,details{{background:white;padding:16px 20px;border:1px solid #dbe4e5;border-radius:12px;margin:12px 0}}summary{{cursor:pointer;font-weight:650}}.scroll{{overflow:auto}}table{{width:100%;border-collapse:collapse;white-space:nowrap;font-variant-numeric:tabular-nums}}th,td{{padding:10px 12px;text-align:right;border-bottom:1px solid #e1e7e9}}th{{font-size:14px;background:#eaf0f1}}td:first-child,th:first-child{{text-align:left}}td.best,.key{{background:#ccf3e5;color:#005448;font-weight:700;print-color-adjust:exact;-webkit-print-color-adjust:exact}}.key{{padding:1px 7px;border-radius:4px;margin-right:6px}}.grid{{display:grid;grid-template-columns:1fr 1fr;gap:20px}}span{{display:inline-block;margin-right:18px;font-weight:600}}svg{{display:block;width:100%;font:17px system-ui;fill:#516778}}a{{color:#006f66}}@media(max-width:760px){{.grid{{grid-template-columns:1fr}}main{{padding:24px 3%}}section,details{{padding:12px}}}}@media print{{details>*,details::details-content{{display:block!important;content-visibility:visible}}section,table{{break-inside:avoid}}}}</style>
<main><header><small>VECTOR BOOST　 /　 MATHIF　 ·　 QWEN3-4B　 /　 2026.12.22</small><h1>数学推理与指令遵从的联合优化</h1><p>四种奖励与优势算法，共 12 次训练。每次训练 48 步，终测已完成 {n}/12。每个模型在 420 道 MathIF 题上各生成一次回答。</p><a href="https://flat-l.github.io/Vector-Boost/mathif/geometry.html">奖励相关性与优势余弦热力图 ↗</a></header>
<h2>01　终测结果</h2><section>{main}<p><span class="key">浅绿底</span>表示 GRPO-VB 在本组对照中均值最高，含并列。各方法同分时不标色。</p><p>单位为 %，各次运行等权。± 后为样本标准差，单位为百分点。裸模只测一次。{'分层 Pareto 已完成两次终测，第三次待补。' if n<12 else '四组均已完成三次终测。'}</p>
<p><b>GRPO-VB 的联合通过率为 47.94%。</b>相对 GRPO-Rate 平均高 0.32 个百分点，相对 GDPO 平均高 1.67 个百分点。现有样本不足以确定三种方法的总体排名。</p>
<p>Joint Acc 要求数学答案正确且每项指令都满足。SAcc 先计算每道题满足的指令比例，再对题目求平均。HAcc 统计满足全部指令的题目比例。</p></section>
<h2>02　训练和开发集</h2><section>{legend}{charts('joint')}{devtable('joint')}<p>横轴为训练步，纵轴为 Joint Acc。实线表示均值，阴影表示上下一个样本标准差。悬停在圆点上查看数值。开发集包含 128 道原题的 384 个提示，每次用全部提示评测。上方曲线均覆盖三次训练。</p><p>第 48 步，GRPO-VB 在开发集领先 GRPO-Rate 2.34 个百分点，在终测中领先 0.32 个百分点。开发集使用同一来源的题目与嵌套指令，终测涉及五类来源。</p></section>
{detail('SAcc · 训练与开发集',legend+charts('sacc')+devtable('sacc'))}{detail('HAcc · 训练与开发集',legend+charts('hacc')+devtable('hacc'))}
<h2>03　哪些题目拉开了差距？</h2><section><h3>按题目来源</h3><p>AIME 每次 60 题，其余来源各 90 题。GRPO-VB 在 AIME 上比 GRPO-Rate 高 7.22 个百分点，在 GSM8K 上低 3.33 个百分点。</p>{sources}</section>
<h2>04　实验设计与复核</h2><section><p>基模为 Qwen3-4B，启用思考。MATH 训练库按学科和难度抽取 1,024 道训练题、128 道开发题。按标准化题干及相似文本排查与测试库的重叠。每道训练题生成三种指令组合。每步 64 个提示，每提示 8 个回答，同一轮对照使用相同的训练题序。共核对 576 步、294,912 条训练回答。</p><p>每个回答的首位判定答案是否正确，其余每位检查一条指令。训练与开发阶段未闭合思考的回答全记零。终测沿用 MathIF 答案提取与逐条指令检查。训练最大输出 8,192 token，评测 16,384 token，温度均为 1，训练 top-p 为 1，评测为 0.95。终测采用固定采样设置。</p></section>
{detail('四种算法如何使用同一组判据','<p>GRPO-VB 对每道题的八个回答做支配比较。当一个回答在全部判据上至少持平且至少一项更好时，它支配另一回答。给所有未被支配者 1，其余 0，再减组均值。</p><p>分层 Pareto 逐层移除未被支配者，各回答的优势等于更低层人数减更高层人数，再除以八。同层重复回答分别计数。这是本研究的自定义分层对照。</p><p>GRPO-Rate 使用通过项比例，随后做组内标准化。GDPO 对每个判据分别做组内标准化，等权相加，再按有效输出 token 在批内白化。</p><p>共享训练后端使用 token 平均，每次参数更新使用 16 个提示，每步四次更新。学习率 0.000001，裁剪范围 0.2，KL 和熵正则系数为零。复现时需考虑各方法的优势尺度差异。</p>')}
<p><a href="https://aclanthology.org/2026.acl-long.1878/">MathIF 论文</a>　·　<a href="https://github.com/TingchenFu/MathIF">评测工具</a>　·　报告内图表与统计均可离线阅读。</p></main></html>"""
(root.parent/'report.html').write_text(page,encoding='utf8')  # 离线报告。
