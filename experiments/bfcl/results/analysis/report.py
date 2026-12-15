"""从公开汇总重建固定七种子报告，实验解读与核验文字针对本批次。"""
from summarize import *  # 复用所有计算及字段。
import html,base64,io,sys  # 生成静态网页和离线下载。
def download(rows,filename,text):  # 仅嵌入已公开列。
    f=io.StringIO()  # CSV 在内存完成。
    w=csv.writer(f)  # 兼容表格工具。
    w.writerows(rows)  # 逐行输出。
    value=base64.b64encode(f.getvalue().encode('utf-8-sig')).decode()  # 单文件下载地址。
    return p(f'<a href="data:text/csv;charset=utf-8;base64,{value}" download="{filename}">{text} ↓</a>')  # 离线可读。
def esc(x):return html.escape(str(x)) # 字符转义
def f(v):return f'{v:.2f}' if isinstance(v,float)else str(v) # 对齐表格
def delta(v):return f'{v:+.2f}' # 显式符号
def tag(m):return f'<span class="tag" style="--c:{colors[m]}">{nm[m]}</span>' # 图例
def tab(head,t,cl=''): # 横向容器
 return f'<div class="scroll"><table class="{cl}"><thead><tr>'+''.join('<th>'+a+'</th>' for a in head)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+f(x)+'</td>'for x in row)+'</tr>'for row in t)+'</tbody></table></div>' # 表格
def det(name,body):return '<details><summary>'+name+'</summary>'+body+'</details>' # 原生展开
def p(t):return '<p>'+t+'</p>' # 段落
def h(t):return '<h3>'+t+'</h3>' # 子标题
def note(t):return '<aside>'+t+'</aside>' # 重点
def sec(i,name):return f'<h2 id="s{i}"><small>{i:02}</small>{name}</h2>' # 锚点
def cards(items):return '<div class="cards">'+''.join(f'<div><span>{x}</span><strong>{y}</strong><span>{z}</span></div>'for x,y,z in items)+'</div>' # 概览
def bar(v,scale=60):return f'<b class="bar" style="--w:{max(0,v/scale*100):.1f}%">{f(v)}</b>' # 强调总分
def dots(m,x,lo,hi,unit='%'): # 同指标固定刻度
 label=' · '.join(f'种子 {i}　{v:.2f}{unit}' for i,v in enumerate(x)) # 精确值
 pts=''.join(f'<circle cx="{4+108*(v-lo)/(hi-lo):.3f}" cy="{4+i*4}" r="2.35" fill="{colors[m]}"><title>种子 {i} · {v:.2f}{unit}</title></circle>' for i,v in enumerate(x)) # 一行一个种子
 return f'<svg class="seed" role="img" aria-label="{label}" viewBox="0 0 116 32"><title>{label}</title><path d="M4 12v8M4 16H112M58 13v6M112 12v8" stroke="#c1cfd1" fill="none"/>{pts}</svg>' # 轴线与中点
def cell(m,x,lo,hi): # 数值和分布放在同一格
 return f'<span class="stat"><b>{mean(x):.2f}</b> <span>± {stdev(x):.2f}</span></span>'+dots(m,x,lo,hi) # 样本标准差
css="""
*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;background:#f4f6f5;color:#162f39;font:16px/1.72 -apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums} /* 正文 */
main,header>div,nav>div{max-width:1152px;margin:auto;padding:0 32px}header{background:#102e38;color:#fff;border-top:5px solid #45d6b7}header>div{padding-top:39px;padding-bottom:34px}header span{font:600 13px/1.6 ui-monospace,monospace;letter-spacing:2px;color:#79e1ce}h1{font-size:clamp(27px,4.3vw,43px);line-height:1.32;margin:12px 0 8px;letter-spacing:-1px}header p{color:#d2e2e5;margin:0} /* 标题 */
nav{background:white;border-bottom:1px solid #d8e1e0;position:sticky;top:0;z-index:4}nav>div{display:flex;gap:23px;overflow-x:auto}a{text-decoration:none;color:#006c62}nav a{white-space:nowrap;font-size:14px;font-weight:600;padding:12px 0}a:hover{color:#bb4c24;text-decoration:underline} /* 导航 */
main{padding-bottom:72px}h2{scroll-margin-top:70px;font-size:25px;margin:42px 0 16px;line-height:1.4}h2 small{font:600 15px ui-monospace,monospace;margin-right:12px;color:#097567}h3{font-size:18px;margin:22px 0 8px}p{margin:10px 0 14px}aside{background:#e1f3eb;border-left:4px solid #078473;border-radius:0 9px 9px 0;padding:15px 18px;margin:16px 0}b{font-weight:650} /* 阅读层级 */
.cards,.pair{display:grid;gap:14px;grid-template-columns:repeat(3,1fr);margin:22px 0}.pair{grid-template-columns:repeat(2,minmax(0,1fr))}.cards div,.plot{border-radius:13px;background:white;border:1px solid #dde6e5;padding:16px 20px}.cards span,.sub,figcaption{font-size:14px;color:#536a72}.cards strong{display:block;font-size:30px;line-height:1.5;color:#006a5d}.plot svg{width:100%;display:block;margin:7px 0}.plot b{font-size:16px}.legend{display:flex;gap:16px;flex-wrap:wrap;font-size:14px}.tag{color:var(--c);font-weight:650;white-space:nowrap}.tag:before{content:"";background:currentColor;display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:6px} /* 图形 */
.scroll{overflow:auto;border:1px solid #d8e2e0;border-radius:10px;margin:13px 0;background:#fff}table{width:100%;border-spacing:0;border-collapse:separate;font-size:14px;white-space:nowrap;line-height:1.6}td,th{padding:10px 13px;text-align:right;border-bottom:1px solid #e4ebea}th{background:#e7eeef;color:#455d65;font-size:13px}td:first-child,th:first-child{text-align:left;position:sticky;left:0;z-index:1;background:white}th:first-child{background:#e7eeef}tr:last-child td{border:none}tr:hover td{background:#f1f9f7}.main td{font-size:15px}.main td:nth-child(2){font-weight:bold;color:#006a5d}.bar{display:inline-block;min-width:69px;background:linear-gradient(to right,#d3efe5 var(--w),transparent var(--w));padding:1px 6px;border-radius:3px}.txt{white-space:normal;min-width:580px}.txt td{text-align:left;vertical-align:top;position:static;overflow-wrap:anywhere}.txt td:first-child{width:25%;font-weight:600}.path{font:13px/1.6 ui-monospace,monospace}.path td:nth-child(2){text-align:left} /* 表格 */
details{background:#fff;border:1px solid #d9e3e2;margin:10px 0;border-radius:11px;padding:0 18px}summary{cursor:pointer;padding:13px 0;color:#16525b;font-weight:610}details[open]{padding-bottom:12px}details[open]>summary{border-bottom:1px solid #e2e9e9;margin-bottom:12px}details details{background:#f7f9f9}code{font-size:.9em;overflow-wrap:anywhere}footer{border-top:1px solid #d7e0de;margin-top:40px;padding-top:14px;font-size:13px;color:#52696f} /* 展开式附录 */
@media(max-width:800px){main,header>div,nav>div{padding-left:15px;padding-right:15px}.cards,.pair{grid-template-columns:1fr;gap:9px}.cards div{padding:11px 16px}.cards strong{font-size:25px}h2{font-size:21px}td,th{padding:8px 9px}details{padding:0 11px}.plot{padding:12px}}@media print{nav{display:none}body{font-size:11pt;background:#fff}.scroll{overflow:visible}table,td,th,.main td{font-size:8pt;padding:3px;white-space:normal}h2,h3,summary{break-after:avoid}tr,.plot{break-inside:avoid}header,header span,header p{background:#fff;color:#123}} /* 移动端 */
"""
def page(title,subline,nav,body,extra='RESEARCH   /   BFCL V3'): # 离线单页
 return '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>'+title+'</title><style>'+css+'</style><header id="top"><div><span>VECTOR BOOST　 /　 '+extra+'　 /　 2026.12.15</span><h1>'+title+'</h1>'+p(subline)+'</div></header><nav><div>'+''.join(f'<a href="#s{i}">{k}</a>' for i,k in enumerate(nav,1))+'</div></nav><main>'+body+'<footer>Vector Boost　·　BFCL-v3 实验报告　 /　 2026-12-15　 ·　 <a href="#top">返回顶部 ↑</a></footer></main></html>' # 独立无脚本
def legend():return '<div class="legend">'+''.join(map(tag,train))+'</div>' # 颜色不随图变化
def plot(k,title,window=5,fac=1): # 绘制均值或七个验证均值序列
 xpts=list(vs if k.startswith('val_') else ts);xy={} # 以真实步号作横轴
 for m in train: # 对每个 seed 等权
  a=list(map(mean,zip(*(series(r,k)for r in by(m)))));xy[m]=[(xpts[i],mean(a[i+1-window:i+1])*fac)for i in range(window-1,len(a))] # 只保留完整窗口
 ys=[v for pts in xy.values()for i,v in pts];lo=min(0,min(ys));hi=max(ys);scale=10**math.floor(math.log10((hi-lo)/4)) # 数值标尺
 unit=next(u*scale for u in (1,1.5,2,2.5,3,4,5,6,8,10) if u*scale>=(hi-lo)/5);lo=math.floor(lo/unit)*unit;hi=math.ceil(hi/unit)*unit # 取整
 X=lambda v:48+(v-(window if window>1 else 0))*410/(100-(window if window>1 else 0));Y=lambda v:184-(v-lo)/(hi-lo)*160 # 坐标变换
 z=[f'<svg viewBox="0 0 478 214" role="img" aria-label="{title}"><g font-size="12" fill="#506978" font-family="system-ui">'] # 图片
 for j in range(round((hi-lo)/unit)+1): # 纵轴标线
  v=lo+unit*j;z.append(f'<path d="M48 {Y(v):.2f}H458" stroke="#dce6e4"/><text x="41" y="{Y(v)+4:.2f}" text-anchor="end">{v:.4g}</text>') # 刻度
 for i in [window if window>1 else 0,20,40,60,80,100]:z.append(f'<text x="{X(i):.1f}" y="205" text-anchor="middle">{i}</text>') # 横轴
 for m in reversed(train): # 每条曲线一个标题
  pts=xy[m];z.append(f'<polyline stroke="{colors[m]}" fill="none" stroke-linejoin="round" stroke-width="2.3" points="'+' '.join(f'{X(i):.2f},{Y(v):.2f}' for i,v in pts)+f'"><title>{nm[m]}</title></polyline>') # 曲线
  for i,v in pts:z.append(f'<circle fill="{colors[m]}" fill-opacity="{1 if window==1 or i==100 else 0}" cx="{X(i):.1f}" cy="{Y(v):.2f}" r="{3 if window==1 else 2.8}"><title>{nm[m]} · Step {i} · {v:.4f}</title></circle>') # 悬停数值
 return '<div class="plot"><b>'+title+'</b>'+''.join(z)+'</g></svg><figcaption>横轴为训练步数　·　'+('每 10 步一次，含初测' if window==1 else f'近 {window} 步均值')+'</figcaption></div>' # 说明
def two(*args):return '<div class="pair">'+''.join(args)+'</div>' # 双图
def label(a,b):return nm[a]+' − '+nm[b] # 差分方向
css+="""
.seed{display:block;width:100%;min-width:88px;max-width:136px;margin:3px auto 0}.stat{display:block;text-align:center;font-size:14px;color:#1b343f}.stat span{font-size:12px;color:#506771;font-weight:500}.main td:nth-child(2) b{color:#007265}.main td,.main th,.cat td,.cat th{padding:8px 6px;text-align:center}.main :first-child:is(td,th),.cat :first-child:is(td,th){text-align:left;padding-left:10px}.main th small{display:block;font-weight:400;font-size:11px;color:#506771}.main td:not(:first-child){width:17%}.cards strong{font-size:clamp(21px,2.4vw,29px)} /* 每个指标独立标注范围，所有方法共用 */
""" # 在窄屏保留方法名
bounds=[(20,52),(30,80),(0,6),(20,90),(0,100)] # 指标刻度，自动扩展至样本全范围
bounds=[(min(lo,math.floor(min(min(agg(m,k)) for m in ms))),max(hi,math.ceil(max(max(agg(m,k)) for m in ms)))) for k,(lo,hi) in zip(keys,bounds)] # 避免截断
summaryhead=['方法']+[f'{k}<small>{lo}–{hi}%</small>'for k,(lo,hi)in zip(keys,bounds)] # 列名
def mainrow(m):return [tag(m)]+[cell(m,agg(m,k),lo,hi)for k,(lo,hi)in zip(keys,bounds)] # 终测
body=cards([('最高平均准确率','45.38%','VB 高维 · 7 个种子 · 标准差 4.10'),('同一二维奖励，VB 对 GDPO','+4.84 个百分点','7 组配对中 5 胜 2 负'),('同一高维奖励，VB 对 GDPO','+2.25 个百分点','7 组配对中 5 胜 2 负')]) # 首屏
body+=sec(1,'终测成绩')+tab(summaryhead,[mainrow(m)for m in ms],'main') # 主表
body+=p('每格显示七种子的<b>均值 ± 样本标准差</b>，均值用 %，标准差用百分点。每列刻度见表头。七个点从上到下为种子 0–6，越靠右成绩越高，悬停可看数值。裸模只做初测。VB 两行均使用 GRPO 后端，沿用历史文件中的 BVB 算法。') # 说明
body+=note('<b>VB 的总分差距主要来自拒调两类，扣除格式误奖后仍有优势。</b> 在同一二维奖励下，拒调两类为 VB 带来 5.11 个百分点，其他 15 类合计抵消 0.27 个百分点。高维对照中，两部分分别贡献 +2.28 和 −0.03 个百分点。') # 核心结论
body+=p('<b>高维 VB 的领先幅度仍有不确定性。</b> 相对二维 VB，它平均高 0.76 个百分点，逐种子 4 胜 3 负。GRPO 的七次结果最集中。五种方法的多轮均值都低于 3%，多轮仍是共同短板。') # 摘要
body+=det('怎么看这些指标',tab(['指标','定义与解读'],[('Avg Acc','直接读取 BFCL 的 Overall Acc。Live、Multi-Turn、Non-Live 三个分数等权平均。每题平均的分数另列。'),('Live','2,251 条真实用户来源的单轮请求。按题数加权，含 882 条应拒调请求，不表示联网测评。'),('Multi-Turn','800 道多轮题，考察环境状态、缺工具、缺参数、长上下文等完整交互。四类各 200 道，等权。'),('Non-Live','1,390 条离线构造的单轮题。简单、选择、并行、并行多工具、拒调各占五分之一。简单类三种语言等权。'),('AST','静态解析函数调用，核对工具名、参数与取值。离线 AST 不含拒调，四类工具调用等权。'),('拒调与该调用','拒调取 Live 和 Non-Live 拒调准确率的算术平均。该项包含格式误奖，详见第二节。该调用只来自 Live 的 18 条相关性测试，单种子一题就占 5.56 个百分点。'),('回复结构','按实际生成的助手回复逐次检查工具调用或答复外壳，排除推理异常。与参考工具、参数正确性分开统计。')],'txt')) # 指标
body+=det('各指标均值与样本方差 · 共 7 个种子',''.join(h(k)+tab(['方法','均值','样本方差','标准差','中位数','最小','最大','种子分布 0–'+str(cap)],[[tag(m),*info(agg(m,k)),dots(m,agg(m,k),0,cap,'秒' if ' s' in k else '题' if '题数' in k else '个百分点' if '贡献' in k else '%')] for m in ms]) for k in keys for cap in [max(1,math.ceil(max(max(agg(m,k))for m in ms)))])+p('样本方差由七个值与均值之差的平方和除以 6 得到。百分比指标的方差单位为百分点²，延迟和错误数的方差分别为秒²和题数²。延迟按每次原始评测记录汇总，受并发与负载影响。')) # 全量
body+=det('逐种子终测 · 35 次训练与 7 次裸模评测',''.join(h(nm[m])+tab(['种子','硬件',*keys[:10],'错误数'],[[r['s'],r['host']+'100',*[r['metrics'][k]for k in keys[:10]],r['err']]for r in by(m)])for m in ms)) # 原始记录
body+=det('按种子横看 · 最优方法与去掉单个种子后的均值',tab(['种子',*map(nm.get,train),'最高'],[[s,*[db[m,s]['val']for m in train],nm[max(train,key=lambda m:db[m,s]['val'])]] for s in seeds])+tab(['不计入',*map(nm.get,train)],[[s,*[mean(r['val'] for r in by(m) if r['s']!=s) for m in train]] for s in seeds])+p('主结果使用全部种子。第 4 号训练都在 H100，第 6 号只有 VB 二维和 GDPO 二维在 H100。单独去掉第 5 号或第 6 号，高维 VB 与二维 VB 的均值顺序都会变化。')) # 稳健性


body+=sec(2,'差距从哪里来')+p('把总分分成两块。第一块只计 882 道 Live 拒调题与 240 道离线拒调题，两类合计最高贡献 19.73 个百分点。第二块保留其余类别的原始权重。两块相加恢复官方总分。下方的拒调审计另行统计。') # 分解
body+=tab(['方法','Live 拒调 %','离线拒调 %','拒调贡献','其他 15 类贡献','合计 %'],[[tag(m),*[mean(hit(r,[c])for r in by(m))for c in rejs],mean(agg(m,'拒调贡献')),mean(agg(m,'其余贡献')),mean(agg(m))]for m in ms]) # 双维
def txt(m,k): # 分布单元格
 x=[vals(m,s)[k]for s in seeds];return f'<span class="stat"><b>{st.mean(x):.2f}</b> <span>± {st.stdev(x):.2f}</span></span>'+dots(m,x,0,100) # 保留种子级别方差
names_cn=['官方获分','有证据拒调','仅 None 标记','格式伪拒调','待定','仅扣伪拒调后','仅扣完整调用后','有证据或标记','纯 None','完整漏判','残缺具名动作','直接答复','明确空操作','带上下文的标记','原本判调用'] # 统计字典
q=h('拒调审计 · 模型真的没调用工具吗？')+note('<b>裸模有 1,643 次把工具调用写出来，仍拿到了拒调分。</b> 其中 1,534 次可以直接恢复完整的调用对象，另 109 次存在残缺的具名动作。还发现 4,143 次只生成了文本 <code>None</code>。这类简短输出需要单独解释。') # 引入
q+=p('复核全部 47,124 个拒调题次。下表把官方获分拆成互斥的四类。每类占全部应拒调题的百分比，先分别计算 Live 与离线比例，再各占一半。数值为七个种子的均值 ± 样本标准差，点图刻度统一为 0–100%。') # 定义
q+=tab(['方法',*names_cn[:5]],[[tag(m),*[txt(m,k) for k in range(5)]]for m in methods],'main') # 主结果
q+=p('<b>有证据拒调</b> 指给出了非空直接答复、澄清或显式空操作，且没有发现具名工具调用。<b>仅 None 标记</b> 包括全篇仅 None，或去掉思考后只有 None 的回复。<b>格式伪拒调</b> 包括可恢复的完整调用和残缺的具名动作。空白、只剩思考、模板占位或证据不足归为<b>待定</b>。这里判断是否尝试调用工具，未评判答复事实正确性，也无法从原文直接识别内部意图。') # 解释
q+=h('只扣除伪拒调，算法排名会变吗？')+tab(['方法','官方拒调 %','仅扣完整调用','再扣残缺动作','原 Avg Acc','扣伪后 Avg Acc','另排除标记和待定¹'],[[tag(m),*[means(m)[k] for k in (0,6,5)],*[st.mean(result(m,s,k)for s in seeds)for k in (0,5,1)]]for m in methods]) # 调整总分
q+=p('¹ 最后一列按最严格的情形计算 Avg Acc，只给有证据拒调记分。所有敏感性分析都保持原始题数和三大类权重，其他 15 类得分固定。原报告主表沿用存档成绩。') # 解释
q+=note('<b>去掉格式误奖后，VB 仍领先同维度 GDPO。</b> 二维的拒调差距为 27.21 个百分点，高维为 11.33 个百分点。若连仅输出 None 的标记和待定回答也不计分，差距仍为 15.81 和 9.26 个百分点。高维 VB 与二维 VB 的顺序则会随标记处理方式改变。') # 重点
def nonerate(m,f): # 分母按题次
 z=summary(m,f);return z['none']*100/z['n'] # 仅原文恰为 None
q+=det('裸模的 None 是默认兜底，还是有选择地不调用？',p('裸模在 7,854 个应拒调题次里有 4,143 次完整输出仅为 None，生成日志均记录了 2 个 token。在需要调用的 17,633 个单轮题次里只出现 577 次。两组任务分布不同，差距支持模型有选择地使用 None，不能直接认定每次都理解了请求。')+tab(['方法','应拒调题次数','仅 None 次数','占比 %','需调用题次数','仅 None 次数','占比 %'],[[tag(m),*[v for b in (True,False)for v in (summary(m,b)['n'],summary(m,b)['none'],nonerate(m,b))]]for m in methods])+p('本表按所有单轮题次直接合并，只数整条输出去空白后恰为 None 的回复。上方主表还包含包裹在标签里的标记，并对 Live 与离线等权，因此两表数值不同。')) # 对照
q+='<details><summary>为什么完整调用会漏判？查看实例和判定规则</summary><p>部署中的 ToolRL 适配器只检查最后一个 &lt;tool_call&gt; 起始标签之后的块，并要求每一行都能独立解码为 JSON。没有起始标签就返回空列表，坏行被跳过，工具名为 None 时也跳过。BFCL 对无关题把没有解码到调用视为通过。原样重放与 47,124 条存档判分逐题一致。</p><p>裸模漏判的 1,534 条完整调用中，1,203 条在最终输出区缺少指定起始标签，331 条出现了多个起始标签。以下为脱敏后的判定示意。</p><div class="scroll"><table class="txt"><thead><tr><th>类型</th><th>观察到的动作</th><th>归类</th></tr></thead><tbody><tr><td>示例</td><td>代码块里给出 工具 A，含完整 parameters，未放在指定调用标签中。</td><td>完整漏判</td></tr><tr><td>示例</td><td>先给出 工具 B 与参数，随后再开一个调用块。前一块被忽略。</td><td>完整漏判</td></tr><tr><td>示例</td><td>输出工具名 None 和空参数，模板允许以此表示不用工具。</td><td>明确空操作</td></tr><tr><td>示例</td><td>整条回复只有 None。</td><td>仅标记</td></tr></tbody></table></div><p>审计只在最后一个闭合思考标签之后搜索，若无此标签则使用原文。优先恢复非空、非 None 工具名及字典型 parameters 的 JSON 对象，再找具名残缺动作和其他调用写法。只解析文本，未执行任何工具。第二步和自然语言答复识别是规则近似，可能误判工具示例或漏掉隐含意图。</p><p>作为正对照，评分器已判发生调用的 26,002 条回答均被宽松解析器找回。它能验证已知调用的覆盖率，不能验证所有新识别调用的精度。</p></details>'  # 保留审核通过的匿名示意。
q+=det('合并题次 · 各种输出的原始计数',tab(['方法',*[names_cn[k] for k in (0,11,12,8,13,9,10,4,14)]],[[tag(m),*[pooled(m)[k]for k in (0,11,12,8,13,9,10,4,14)]]for m in methods])+p('每组共 7,854 次，含 6,174 次 Live 和 1,680 次离线。直接按个数相除得到题次占比，和官方两个类别等权的结果不同。')) # 数量
q+=det('按 Live、离线和种子展开', ''.join(h(title)+tab(['方法',*names_cn[:6]],[[tag(m),*means(m,c)[:6]]for m in methods])for title,c in [('Live · 882 题','live_irrelevance'),('离线 · 240 题','irrelevance')])+tab(['方法','种子',*names_cn[:6]],[[tag(m),s,*vals(m,s)[:6]]for m in methods for s in seeds])) # 逐种子

body+=q+download([['method','seed','category',*names_cn]]+[[m,s,c or 'macro',*vals(m,s,c)] for m in methods for s in seeds for c in [None,*cs]],'bfcl-refusal.csv','下载拒调审计 CSV · 分类别及两类等权结果')  # 拒调统计。
def pairrow(a,b): # 成对均值
 x=diff(a,b);u,lo,hi,l,e,g,pv,l1,l2,ns=ci(x);return [label(a,b),delta(u),f'{l} / {e} / {g}',f'[{lo:.2f}, {hi:.2f}]',f'{pv:.3f}',f'{l1:.2f} 至 {l2:.2f}',delta(ns)] # 区间
ph=['左减右','均差','胜 / 平 / 负','95% 配对区间','双侧概率','逐次留一均差','去种子 6'] # 列名
body+=h('同种子配对比较 · 单位为百分点')+tab(ph,[pairrow(a,b) for a,b in comps[:5]])+p('二维与高维的两组 VB 对 GDPO，均差为正，但两个 95% 区间都跨过零。七次实验能说明这批运行的平均表现，尚不足以确定换一批种子仍会稳定领先。') # 对照
body+=det('全部十对比较、逐种子差值及计算方法',tab(ph,[pairrow(*c)for c in comps])+tab(['左减右',*[f'S{i}'for i in seeds]],[[label(a,b),*map(delta,diff(a,b))]for a,b in comps])+p('同一编号相减，每个种子权重相同。区间按七个差值的均值，加减 2.4469 倍的均值标准误计算。这里用自由度 6 的 t 分布，标准误取差值样本标准差除以 7 的平方根，要求独立的种子差值且近似正态。')+p('双侧概率来自精确符号翻转。在零假设下，每对差值可独立交换符号。枚举全部 128 种组合，计入均值绝对值不小于当前观测的组合。未做多重比较校正，仅供探索。逐次留一给出分别去掉一个种子后七个均差的范围。')) # 推断
body+=det('二维与高维的交叉对照 · 维度变化与算法变化分开看',tab(['对照','Avg Acc','Live','多轮','离线','拒调','离线 AST'],[[label(a,b),*[delta(mean(diff(a,b,k)))for k in keys[:5]+['离线 AST']]] for a,b in comps[:4]])+p('高维相对二维的增益，VB 为 0.76 个百分点，GDPO 为 3.35 个百分点。两个增益相差 −2.59 个百分点。高维既改变了判据，也涉及调用匹配方式与评分入口，不能把这一变化完全归给维数。')+tab(['相对裸模提升',*keys[:7]],[[tag(m),*[delta(mean(diff(m,'baseline',k)))for k in keys[:7]]]for m in train])) # 因子
body+=det('分项如何进入总分 · 各组贡献可相加',tab(['左减右','两类拒调','Live 调用','Live 相关性','离线调用','多轮','合计'],[[label(a,b),*[delta(mean(fc(x,g)-fc(y,g)for x,y in zip(by(a),by(b))))for g in groups],delta(mean(diff(a,b)))]for a,b in comps])+p('分项从正确题数和官方权重重算。仅在最后四舍五入，合计直接使用已保留两位小数的原始总分，两者可能相差 0.01 个百分点。')) # 分项
body+=det('逐题对照 · 同一道题上双方谁对谁错',p('按种子、类别和题号配对。单轮每轮有 3,641 题，其中 Live 相关性有两条同号记录。只在本表排除这两条，每对方法比较 25,473 个题次。多轮错误明细不能逐一还原全部错题，故不混入。')+tab(['左对右','双方对','仅左对','仅右对','双方错','净多答对'],[[label(a,b),*pair(a,b),pair(a,b)[1]-pair(a,b)[2]]for a,b in comps])+p('同一道题跨七次重复，题次数不能当作相互独立的实验。该表按题计数，排序与三项宏平均不必相同。')) # 逐题
def catscores(m,c):return [hit(r,[c]) for r in by(m)] # 分类准确率
body+=sec(3,'17 类能力与推理错误')+p('各格为均值 ± 样本标准差，七个点从上到下为种子 0–6，所有题型统一为 0–100% 刻度。每题权重随类别而变。右侧权重是该类全部答对时对总分的最大贡献。') # 类别
body+=tab(['题型','题数',*map(nm.get,ms),'权重 %'],[[name,sizes[c],*[cell(m,catscores(m,c),0,100)for m in ms],w[c]*100]for c,name in zip(cats,cn)],"cat") # 主表
body+=det('逐类样本方差与逐种子正确题数',tab(['题型',*map(nm.get,ms)],[[name,*[variance(catscores(m,c))for m in ms]]for c,name in zip(cats,cn)])+''.join(det(nm[m]+' · 每个种子答对多少题',tab(['题型','总数',*[f'S{i}'for i in seeds]],[[name,sizes[c],*[r['cats'][c]['correct_count'] for r in by(m)]]for c,name in zip(cats,cn)]))for m in ms)) # 细节
def errcnt(r,c):return r['coverage']['BFCL_v3_'+c]['inference_errors'] # 类别错误
errn=sum(r['err']for r in rows);context=sum(int(r['context_errors'])for r in runs) # 复核
body+=h('多轮评测中的上下文问题')+p(f'42 次评测共 {42*4441:,} 个题次，模型服务对其中 {errn:,} 个返回推理错误，均发生在多轮。按错误原文，{context:,} 次涉及最大上下文长度，另外 2 次涉及 max_tokens 下限。所有错误均在原分母中保留。') # 口径
body+=tab(['方法','基础','缺工具','缺参数','长上下文','合计 / 5,600','错误率 %','总分最多增加'],[[tag(m),*[sum(errcnt(r,c) for r in by(m)) for c in cats[13:]],sum(r['err']for r in by(m)),mean(agg(m,'推理错误题数'))/8,mean(agg(m,'推理错误题数'))/24]for m in ms]) # 条件界
body+=note('<b>如何理解最后一列</b>　假设只把所有报错题改判正确，其他题保持原样，单次总分最多增加错误题数除以 24 个百分点。GRPO 的上界为 7.71，超过它与高维 VB 的差距。上界不代表重跑后能拿到的分数。VB 与 GDPO 在拒调上的差距来自单轮，不受这些报错题直接影响。') # 解释
body+=det('每次错误与延迟 · 逐种子',tab(['方法','种子','基础','缺工具','缺参数','长上下文','错误数','回复数','结构通过 %','延迟均值 s','P95 s'],[[tag(r['m']),r['s'],*[errcnt(r,c)for c in cats[13:]],r['err'],sum(v['format']['attempts'] for v in r['coverage'].values()),fmt(r),rate(r,'Latency Mean (s)'),rate(r,'Latency 95th Percentile (s)')]for r in allrows])+p('多轮后续历史会随模型输出改变。上下文溢出可能包含策略行为与服务限制两方面影响。要区分两者，需要在同一上下文设置下重测。这里没有剔除报错题或替换成绩。')) # 明细
def panel(key,title,ticks,percent=False):  # 两张分项图展示四分位带，组比例图显示原值与均线。
    active = key == "signal"  # 有效组图使用宽版。
    width = 760 if active else 478  # 左右图与原报告等宽。
    bottom = 225 if active else 184  # 给宽版图更多纵向空间。
    def x(i): return 46+(width-66)*(i-1)/99  # 训练从第 1 步开始。
    def y(v): return bottom-(bottom-16)*(v-ticks[0])/(ticks[-1]-ticks[0])  # 映射原量纲。
    def coords(points): return " ".join(f"{x(i):.2f},{y(v):.2f}" for i,v in points)  # SVG 坐标。
    unit = "%" if percent else ""  # 正确性保持原始奖励单位。
    svg = [f'<div class="plot"><b>{title}</b><svg viewBox="0 0 {width} {bottom+30}" role="img" aria-label="{title}"><g font-family="system-ui" font-size="12" fill="#506978">']  # 延用报告配色。
    for v in ticks:  # 纵轴网格。
        svg.append(f'<path d="M46 {y(v):.2f}H{width-20}" stroke="#dce6e4"/><text x="39" y="{y(v)+4:.2f}" text-anchor="end">{v}{unit}</text>')  # 轴标签。
    for i in [1,20,40,60,80,100]:  # 标明首尾步号。
        svg.append(f'<text x="{x(i):.2f}" y="{bottom+20}" text-anchor="middle">{i}</text>')  # 横轴。
    curves, tips = [], {i: [f"第 {i} 步"] for i in ts}  # 悬停时横向对照所有方法。
    for m in train:  # 每个算法独立统计七种子。
        rows = list(zip(*(series(r,key) for r in by(m))))  # 同一步的七个数值。
        scale = 100 if key=="format" else 1  # signal 已是百分数。
        color = colors[m]  # 固定图例。
        if active:  # 先逐种子计算比例再等权。
            raw = [mean(row) for row in rows]  # 每步均值。
            pts = [(i,mean(raw[i-5:i])) for i in range(5,101)]  # 完整后向窗口。
            svg.append(f'<polyline points="{coords(enumerate(raw,1))}" fill="none" stroke="{color}" stroke-opacity=".27" stroke-width="1.2"/>')  # 原始曲线。
            for i,v in enumerate(raw,1):  # 同时显示平滑前后值。
                tips[i].append(f"{nm[m]}　{v:.2f}%" + (f"　近 5 步 {pts[i-5][1]:.2f}%" if i>=5 else ""))  # 前四步无均线。
        else:  # 对七个结果做线性插值，取得上下四分位数。
            q = [st.quantiles([v*scale for v in row],n=4,method="inclusive") for row in rows]  # 同一步上下界。
            edge = [(i,v[0]) for i,v in enumerate(q,1)] + [(i,v[2]) for i,v in reversed(list(enumerate(q,1)))]  # 闭合区间。
            svg.append(f'<polygon points="{coords(edge)}" fill="{color}" opacity=".105"/>')  # 降低重叠区域饱和度。
            pts = [(i,v[1]) for i,v in enumerate(q,1)]  # 原始步号的中位数。
            for i,(lo,mid,hi) in enumerate(q,1): tips[i].append(f"{nm[m]}　{mid:.3f}{unit}　[{lo:.3f}, {hi:.3f}]{unit}")  # 显示区间。
        curves.append(f'<polyline points="{coords(pts)}" stroke="{color}" fill="none" stroke-linejoin="round" stroke-width="2.1"/>')  # 折线置于阴影之上。
    svg.extend(curves)  # 全部实线最后绘制。
    for i in ts:  # 用透明竖条覆盖每个步号，重叠时也能读数。
        hint = "&#10;".join(tips[i])  # 多行标题。
        svg.append(f'<rect x="{x(i-.5):.2f}" y="10" width="{x(2)-x(1)+.01:.2f}" height="{bottom-8}" fill="transparent"><title>{hint}</title></rect>')  # 原生悬停。
    caption = "淡线为逐步均值，实线为近 5 步均值" if active else "实线为中位数，色带为第 25 至 75 百分位"  # 两种口径分开标注。
    return "".join(svg)+f"</g></svg><figcaption>横轴为训练步数　·　{caption}</figcaption></div>"  # 单文件图表。
intro = h('格式与正确性分别学得怎样？')+p('沿用 <a href="https://arxiv.org/html/2601.05242#S4">GDPO 论文图 4</a> 的两个训练指标。论文统计 5 次运行，这里使用本组每种方法的 7 个种子。每一步先对每个种子的 2,048 条回答取平均，再画出七个均值的中位数与四分位区间，不做时间平滑。悬停任一步可对照五种方法。')  # 明确样本与统计方式。
intro += legend()+two(panel("format","格式奖励 · 通过率",[0,25,50,75,100],True),panel("correctness","正确性奖励 · 平均分",[-3,-2,-1,0,1,2,3]))  # 两个训练目标。
intro += h('每一步，有多少组回答能提供学习信号？')+p('<b>有效组比例</b>用能区分同题回答的组数除以当步能还原的组数。每题采样 4 条回答。以 VB 为例，若只有 1 条位于第一前沿，四条优势分别为 +0.75、−0.25、−0.25、−0.25，这组有效。若 4 条都在前沿，优势全为 0，这组无效。')  # 数字例子。
intro += legend()+panel("signal","有效组比例 · 七种子均值",[0,20,40,60,80,100],True)  # 五组逐步轨迹。
intro += p('每步先在各个种子内计算比例，再等权平均。每种方法的 358,400 组中有 234 组因题面重复无法唯一还原，已从分子和分母同时排除。GDPO 取批内白化前的合并优势，GRPO 取加入 KL 前的奖励，两者都要求组内最大值与最小值之差超过百万分之一。这个指标反映组内可区分性，不能直接判定模型梯度大小。<a href="#s5">查看重建细节 ↓</a>')  # 说明分母。
intro += h('共同观察分怎么算？')+p('五种方法更新模型的方式不同。为了共用一把尺子，我们读取每条回答在同一套 ToolRL 评分规则下的两项记录，直接相加。<b>共同观察分 = 格式分 + 正确性分</b>。这里不加入 KL、长度奖励、前沿标记或标准化操作。')  # 定义观察量。
intro += p('<b>格式分</b>按参考答案检查思考、工具调用和回复标签的排列，符合要求得 1 分，否则得 0 分。<b>正确性分</b>检查工具名、参数名及参数值。需要调用时，完全匹配得 3 分，缺失或解析失败得 −3 分，部分匹配按命中程度给分。参考答案无需调用时，这一项固定为 0。')  # 无工具题的例外。
intro += note('例如题目要求查询北京天气，只有一个城市参数。回答格式正确，工具名和参数名都对，城市却填成上海。三项命中两项，正确性得 1 分，加格式 1 分，观察分为 2 分。城市也填对则为 4 分。无需调用的题即使回答完全合规，最高也只有 1 分。')  # 同一规则的三个分数。
intro += p('训练时每个种子每步平均 512 题 × 4 条回答，再对七个种子等权平均，最后取最近 5 步均值。留出验证每 10 步对 80 题各生成一次，取七种子平均，不做平滑。两图记录训练任务表现，BFCL-v3 全集准确率另见<a href="#s1">终测成绩</a>。')  # 区分训练与终测。
body+=sec(4,'训练速度与留出验证')+intro+legend()  # 训练曲线。
body+=two(plot('score','共同观察分 · 训练'),plot('val_score','共同观察分 · 80 题留出验证',1)) # 曲线
body+=p('分项图取中位数，合计图取均值。不能直接把上方两条中位数曲线相加。')  # 口径说明。
body+=tab(['方法','第 1–10 步','11–20','21–30','41–50','91–100','全程均分','末次留出','终测 %'],[[tag(m),*[mean(across(m,'score',slice(i-10,i)))for i in [10,20,30,50,100]],mean(across(m,'score')),mean(across(m,'val_score',slice(-1,None))),mean(agg(m))]for m in train]) # 窗口
body+=note('<b>训练分和终测排序发生了反转。</b> 二维 GDPO 在第 11–20 步和最后十步的共同观察分均领先，终测均值却排在五种方法最后。用本实验的训练分无法支持 VB 普遍收敛更快的结论。') # 核心发现
body+=det('补充曲线 · 七种子均值、满分率和输出长度',legend()+two(plot('format','训练格式通过率 %',5,100),plot('correctness','训练正确性分'))+two(plot('full','格式与正确性合计达到 4 分的比例 %',5,100),plot('response_length/mean','平均输出长度 · token'))+p('4 分率只统计达到最高数值的回答。部分任务的最高可得分不同，不能将这个比例当成整题准确率。')) # 分项
body+=det('完整验证轨迹 · 初始及每 10 步验证',legend()+two(plot('val_format','留出格式通过率 %',1,100),plot('val_correctness','留出正确性分',1))+tab(['训练步',*map(nm.get,train)],[[i,*[mean(roll(r,i,'validation')['score']for r in by(m))for m in train]]for i in vs])+p('共 385 次留出验证，按 80 道题单次贪心解码。BFCL 全集只对裸模和第 100 步模型计分，中间点没有 BFCL 测试成绩。')) # 验证
body+=det('每 10 步一段 · 共同观察分的均值和样本方差',tab(['训练步',*map(nm.get,train)],[[f'{i-9}–{i}',*[f"{mean(x):.3f} / {variance(x):.4f}" for x in [across(m,'score',slice(i-10,i))for m in train]]]for i in range(10,101,10)])) # 均值方差
body+=h('四次训练的末段格式通过率低于 12%') # 异常
def late(r):return [tag(r['m']),r['s'],avg(r,'format',last)*100,avg(r,'correctness',last),avg(r,'score',last),100*avg(r,'full',last),fmt(r),r['val']] # 末段
latehead=['方法','种子','末段格式 %','正确性','观察分','4 分率 %','终测回复结构 %','Avg Acc %'] # 字段
body+=tab(latehead,[late(r) for r in allrows if 'steps'in r and avg(r,'format',last)<.12])+p('末段指第 91–100 步。四组的正确性分仍然较高。二维 VB 种子 2 的终测达到 48.95%。训练格式会对照标准回答，终测回复结构按可解析外壳统计，二者分母和判据不同。')+det('全部 35 次训练的末段对照',tab(latehead,[late(r) for r in allrows if 'steps'in r])) # 未挑选
body+=sec(5,'组内学习信号与更新稳定性')+p('每种方法合计采样 358,400 个四回答组。按同一步里的输入文本重建出 358,166 个可唯一分组的样本组，其余 234 个组因文本重合无法还原。下表分母仅含可辨认的组。') # 组
body+=tab(['方法','向量不同 %','组内有差异信号 %','存在支配 %','前沿与最高分分歧 %','三层以上 %'],[[tag(m),*[100*total(m,k)/total(m,'groups')for k in ('vary','signal','comparable','diff','deep')]]for m in train]) # 额外诊断
body+=p('高维 VB 的前沿集合与按等权总分取全部冠军，仅在约 1.01% 的组上不同。二维 VB 为 0.22%。这一数据表明，在当前任务上还需要区分前沿选择、二值化与优势缩放各自的作用。') # 限制
body+=det('重建口径与训练中随时间变化的信号',p('向量不同指四个回答的原始向量不全相同。存在支配指至少一对回答满足所有维度不差且至少一维更好。对 VB，存在支配等价于中心化后的前沿优势不全为零。三层以上指反复去掉第一前沿时至少需要三轮。')+p('GDPO 用逐维减均值、除以样本标准差加十万分之一的十分之一后求和，在批内白化前比较组内极差。GRPO 用原始格式与正确性之和，未加入 KL。两者按极差大于百万分之一统计。这些是离线重建的奖励差异，不能等同于真实梯度非零。')+p('冠军用同一组的原始等权总分判定，高维直接数通过的位。只要所有冠军组成的集合与全部前沿回答的集合不同，该组计一次。各方法按自己的采样轨迹重建。')+legend()+two(plot('signal','有差异信号的组 %'),plot('diff','前沿与最高分分歧组 %'))+two(plot('deep','至少三层的组 %'),plot('comparable','至少有一对满足支配的组 %'))) # 信号
body+=det('熵、梯度、裁剪、长度和异常峰值',legend()+two(plot('actor/entropy','策略熵 · 日志均值'),plot('actor/pg_clipfrac','策略更新裁剪比 %',5,100))+tab(['方法','前十步熵','末十步熵','梯度范数中位','梯度范数峰值','响应长度','触及上限 %','策略裁剪 %'],[[tag(m),*[f'{mean(across(m,"actor/entropy",win)):.4f}' for win in [early,last]],median(v for r in by(m)for v in series(r,'actor/grad_norm')),max(v for r in by(m)for v in series(r,'actor/grad_norm')),mean(across(m,'response_length/mean')),f"{100*mean(across(m,'response_length/clip_ratio')):.3f}",f"{100*mean(across(m,'actor/pg_clipfrac')):.3f}"]for m in train])+p('原始训练日志中两次梯度范数超过 50。GDPO 高维种子 1 的第 100 步为 1,269.225，GRPO 种子 6 的第 75 步为 5,286.286。两次均完成终测。该字段不能直接当作优化器实际参数改变量。')) # 稳定性


body+=sec(6,'计算成本与实验配置')+p('按完整训练日志的 100 个 step 耗时相加，28 次 A100 运行共 244.36 卡时，7 次 H100 运行共 38.92 卡时。包含步内验证与保存。启动、裸模评测、完整 BFCL 终测和失败重试的耗时另计，因此这些数字是成功训练步的成本。') # 训练开销
heads=['卡时','验证 min','保存 min','净步时 s','生成 s/步','更新 s/步','峰值 GB'] # 各项
body+=tab(['方法','卡型','次数',*heads],[[tag(m),h0+'100',len(rr),*map(mean,zip(*(perf(r)for r in rr)))] for m in train for h0 in 'AH' for rr in [[r for r in by(m)if r['host']==h0]]])+p('各行取该卡型单次平均。净步时从总步时扣除验证与保存，再除以 100。显存为训练日志 max_memory_allocated_gb 的逐次峰值均值，未覆盖同卡其他进程。两类设备承担的种子组合不同。') # 硬件
body+=det('每次运行的耗时与显存',tab(['方法','种子','卡型',*heads],[[tag(r['m']),r['s'],r['host']+'100',*perf(r)] for r in allrows if 'steps'in r])) # 逐轮
body+=det('可复现参数 · 数据、训练与评测',tab(['环节','本轮配置'],[('基模与任务','Qwen2.5-1.5B-Instruct，ToolRL / RLLA-4K 训练，80 题留出验证。BFCL-v3 为外部终测。统一采用单卡 veRL 0.4.1 后端。'),('训练批次','100 步。每步 512 题，每题采样 4 次，共 2,048 条回答。每 128 题更新一次，每步 4 次优化器更新。提示上限 2,048，左截断，输出上限 1,024 token。'),('采样','训练温度 1.0，top-p 为 1，top-k 关闭。留出验证为单次贪心生成，训练前及每十步各一次。'),('更新','AdamW 学习率 0.000001，权重衰减 0.01，单轮 PPO，裁剪 0.2，熵系数 0.001。动态微批上限 8,192 token，按有效回复 token 平均。'),('KL 与优势','所有方法关闭 actor 端 KL 损失。仅 GRPO 在奖励中使用系数 0.001 的 KL，沿用其参考配方，故与 GRPO 的差额包含此项差异。'),('种子','实验号 0–6，数据洗牌为实验号加一，采样种子为实验号。0 号沿用原始默认配置，1–6 号显式传递评测种子。相同编号的不同方法共享相同题目批次，采样输出随策略演化。'),('保存','第 0 号每 5 步滚动保存含优化器的存档。复测改为第 100 步导出供终测的模型。'),('全集终测','vLLM 使用 bfloat16，评测温度 0.001，最大上下文 32,768。采用本地 BFCL-v3 计分代码的三项宏平均，未用论文数据填补或替换结果。'),('版本','BFCLv3 快照 56d7a7c172ddbce25c1b9a6bd64acca7ed75063e。NVIDIA 参考实现 4ad86b4fbfc5db594f3a2750ff9c39fdc8ee6115。')],'txt')) # 参数
body+=det('五种优势构造 · 高维向量到底有多长',tab(['方法','如何从同题的四个回答产生信号'],[('GRPO','先合并格式与正确性，加入奖励 KL 后按同题进行中心化与标准化。'),('GDPO 二维','格式和正确性两通道分别做同题标准化，权重均为 1，求和后对批次有效 token 白化。'),('VB 二维','保留相同的连续通道与负分。若不存在另一个回答在所有维度不低且至少一维更高，则标记为 1，其余为 0。同题减均值，不除标准差。'),('VB 高维','使用逐题二值判据，同样只标记第一前沿，再减组均值。全组均在前沿则优势全零，不补采。'),('GDPO 高维','与 VB 高维复用二值判据。每个真实维度单位权重，按维标准化后求和，再做批次有效 token 白化。补齐的恒零位不贡献信号。')],'txt')+p('高维版本按题展开。无需工具时有格式与正确拒调两位。需要调用时有格式位、每个目标调用的工具命中位、目标实参的逐键值命中位，以及无多余动作位。同名工具通过一对一匹配分配，避免重复记分。')+p('两套高维实验平均每个回答 6.15 维。抽查高维 VB 种子 0 的全部 204,800 条训练回答，范围为 2–50 维。平均维度相同不意味着每题固定为六维。两个二维分支用官方评分入口，高维分支复用旧版逐回答解码和匹配流程。')) # 奖励
body+=sec(7,'完整性与原始记录')+tab(['检查项','实际核对结果'],[('覆盖','五种方法各七个种子，七次裸模初测。两机共享的第 4、6 号初测摘要按同一内容只计一次。每次均覆盖 17 类 4,441 题。'),('训练内容','3,500 个训练步，7,168,000 条训练回答。每个步号按题面与出现次数核对，700 个同种子同步号组合的五方摘要全部一致。'),('留出验证','385 份验证快照，30,800 条回答。各轮题面集合及其出现次数一致。'),('终测回算','从每类正确数与题数重新聚合，42 个总分与存档差异均小于 0.005 个百分点。错误按存档保留。'),('中断与恢复','H100 的 VB 二维种子 6 采用恢复后的全类结果。GDPO 高维种子 5 以最后一次 A100 完整运行为准，Avg Acc 为 40.01%。OOM 及短暂启动目录不拼入曲线。'),('证据边界','下方指纹用于核对评测摘要，不能用于确认模型权重。所有统计均来自本组实验。没有重新加载权重或生成回答。')],'txt') # 证据
body+=det('42 个原始摘要的指纹与来源',p('每个指纹对应一份原始 summary.json。下表列出各次评测的 SHA-256。')+tab(['方法','种子','GPU 型号','摘要 SHA-256'],[[tag(r['m']),r['s'],r['host']+'100','<code>'+r['sha']+'</code>']for r in allrows])) # 指纹

body+=download([list(runs[0])]+[list(r.values())for r in runs],'bfcl-runs.csv','下载 42 次评测结果 CSV')  # 原始摘要。
out=Path(sys.argv[1]) if len(sys.argv)>1 else Path('bfcl-report.html')  # 默认不覆盖发行版。
body=body.replace('十万分之一的十分之一','百万分之一').replace('逐维减均值、除以样本标准差加百万分之一后求和','每维先减组均值，再除以「样本标准差加百万分之一」，各维结果相加') # 清楚说明
out.write_text(page('BFCL-v3 七种子实验报告','Qwen2.5-1.5B-Instruct　·　RLLA-4K　·　5 种训练配置 × 7 个种子　·　7 次裸模初测',['终测总览','配对分析','分项与错误','训练曲线','学习信号','成本与配置','核验与下载'],body)) # 输出
