import re,json # 仅解析原文
def tail(x):return x.rsplit('</think>',1)[-1].strip() # 末次思考后的输出

D=json.JSONDecoder() # 只做静态解析
names=re.compile(r"""(?i)["'](?:name|tool_name)["']\s*:\s*["']([^"'\n]+)["']""") # 工具名
def judge(rawtext): # 先查误奖，后判非调用
 x=tail(rawtext) # 最终动作区
 if rawtext.strip()=='None':return 'bare' # 纯标记
 for j in re.finditer(r"""\{\s*"(?:name|parameters|tool_name|arguments)"\s*:""",x): # 不依赖标签
  try:o,end=D.raw_decode(x,j.start()) # 完整对象
  except ValueError:continue # 残缺另查
  if isinstance(o.get('name'),str) and o['name'].strip() and o['name'].lower().strip()!='none' and isinstance(o.get('parameters'),dict):return 'recovered' # 明确调用
 if re.search(r'(?i)<toolcall\s+(?:toolname|type)=',x):return 'broken' # 非标准属性标签
 real=[n for n in names.findall(x) if n.strip().lower() not in ('none','null','')] # 非空工具
 if (real and ('"parameters"' in x or '<tool_call>' in x or '"tool_name"' in x or '"arguments"' in x)) or re.search(r'(?im)(?:^|\n)\s*(?:action:\s*|<tool>\s*)(?!none\b)[\w.]+\s*(?:</tool>|\n\s*action input:)',x):return 'broken' # 残缺命名动作
 if re.search(r"""(?i)['"]name['"]\s*:\s*['"]none['"]""",x):return 'noop' # 明示无工具
 if re.search(r'(?i)<tool_call>|<tool>|action input:|"parameters"\s*:|"arguments"\s*:',x): # 不完整的工具外壳
  if re.fullmatch(r'(?is)<tool_call>\s*none\s*</tool_call>',x):return 'marker' # 弱标记
  return 'unclear' # 未能定性
 if re.search(r'(?i)(?:^|\n|<response>)\s*none\s*(?:</response>|</tool_call>|\x60{3})?\s*$',x):return 'marker' # 标签内或思考后仅为 None
 z=re.search(r'(?is)<response>\s*(.*?)(?:</response>|$)',x) # 直接答复
 if z:x=z[1].strip() # 保留实际答复
 if x.lower() in ("ai's final response","n/a","none","null") or not re.search(r'\w',re.sub('<[^>]*>','',x)):return 'unclear' # 模板或空标签
 if not x or re.match(r'(?i)^(?:think:|thought:|<think>|<obs>|<user>|[{\[]|\x60{3})',x) or not re.search(r'\w',x):return 'unclear' # 无可确定动作
 return 'reply' # 未调用并给出自然语言或直接答案


if __name__=="__main__":  # 从本地评分结果重算拒调分类。
    import sys, collections  # 仅读取指定文件。
    from pathlib import Path  # 评测阶段根目录。
    stage=Path(sys.argv[1])  # 例如某次终测的 final 目录。
    for category in ("live_irrelevance","irrelevance"):  # 两个应拒调类别。
        fn="BFCL_v3_"+category  # 固定上游命名。
        errors=(stage/"score"/"BVB-Qwen25-15B"/(fn+"_score.json")).read_text().splitlines()[1:]  # 第一行是总分。
        failed={json.loads(r)["id"] for r in errors if r.strip()}  # 官方未获分者。
        answers=(stage/"result"/"BVB-Qwen25-15B"/(fn+"_result.json")).read_text().splitlines()  # 读取本地回答。
        items=[json.loads(r) for r in answers if r.strip()]  # 不输出原文。
        print(category,collections.Counter("called" if r["id"] in failed else judge(r["result"]) for r in items))  # 输出互斥计数。
