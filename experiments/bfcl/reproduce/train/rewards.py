"""在同题组内根据格式、目标工具、实参及多余动作构造 BVB 奖励。"""
from vb.advantage import frontier_masks  # 复用前沿判定。
import json, os, re  # 按工具调用的 JSON 语法评分。
from collections import defaultdict  # 将相同工具名的不同调用分开匹配。
from contextlib import redirect_stdout  # 原评分器会打印每段回答，只保存其数值。
from functools import lru_cache  # 同一条标准答案只解析一次。
from scipy.optimize import linear_sum_assignment  # 使用成熟的一对一匹配实现。
from official.rlla import compute_score as original_score  # GDPO 官方的格式和正确性评分。
sink = open(os.devnull, "w")  # 丢弃上游重复打印的题干和答案。
def decode(text):  # 仅解析最终工具指令区域，保留有效的部分调用。
    tail = text.rsplit("</think>", 1)[-1] if "</think>" in text else ("" if "<think>" in text else text)  # 排除思考草稿。
    blocks = re.findall(r"<tool_call>(.*?)</tool_call>", tail, re.S)  # 提取完整工具块。
    clean = len(blocks) == tail.count("<tool_call>") == tail.count("</tool_call>")  # 检查未配对的标签。
    calls = []  # 使用列表保留相同工具的重复调用。
    for block in blocks:  # 与 ToolRL 一致，每行一个 JSON 对象。
        if not block.strip(): clean = False  # 空工具块不是有效调用。
        for line in block.strip().splitlines():  # 逐条判定，错误不能抹掉其他正确调用。
            try:  # 仅接受训练数据使用的工具结构。
                obj = json.loads(line)  # 解析字符、数值及嵌套对象。
                if not isinstance(obj, dict) or not isinstance(obj.get("name"), str) or not isinstance(obj.get("parameters"), dict): raise ValueError()  # 校验结构。
                calls.append(obj)  # 记录合法调用供一对一分配。
            except (ValueError, TypeError):  # 区分解析失败和正确拒绝调用。
                clean = False  # 畸形调用失去无额外动作位。
    return calls, clean, tail  # 同时保留无工具题的应答区域。
@lru_cache(maxsize=8192)  # 训练和验证中的标准答案固定。
def gold_calls(text):  # 返回该题目标调用序列。
    return decode(text)[0]  # 题库结构在部署前已逐条核验。
def vector(text, gold, fmt):  # 各位在同一道题的所有回答中含义相同。
    goals = gold_calls(gold)  # 目标工具按标准答案顺序展开。
    calls, clean, tail = decode(text)  # 所有待匹配的实际调用。
    if not goals:  # 无需工具的题单独判定不调用动作。
        reply = re.search(r"<response>(.*?)</response>", tail, re.S)  # 允许模型询问缺参或直接答复。
        return [int(fmt), int(bool(reply and reply[1].strip() and clean and not calls and "<tool_call>" not in tail))]  # 空回答不获得正确拒调位。
    by_goal, by_pred = defaultdict(list), defaultdict(list)  # 区分多个同名工具。
    for i, goal in enumerate(goals): by_goal[goal["name"]].append(i)  # 对照中每次调用单独占位。
    for i, call in enumerate(calls): by_pred[call["name"]].append(i)  # 预测也各自只能使用一次。
    matches = {}  # 按目标索引记录最合适的预测索引。
    for name, indices in by_goal.items():  # 异名工具不能贡献实参命中。
        candidates = by_pred[name]  # 此工具的所有预测。
        if not candidates: continue  # 不存在匹配时保留全零目标。
        base = 1 + sum(len(goals[i]["parameters"]) for i in indices)  # 一个完全正确调用优先于所有零散实参。
        weights = []  # 建立局部匹配收益矩阵。
        for i in indices:  # 每行一个目标调用。
            expected = goals[i]["parameters"]  # 使用该调用自己的实参。
            row = []  # 对应各预测候选。
            for j in candidates:  # 每列一个实际调用。
                actual = calls[j]["parameters"]  # 该候选的实参。
                row.append(base * (expected == actual) + sum(k in actual and v == actual[k] for k, v in expected.items()))  # 完全匹配优先，随后尽量保留实参信息。
            weights.append(row)  # 一行完成。
        rr, cc = linear_sum_assignment(weights, maximize=True)  # 求全局一对一最优配对。
        matches.update((indices[r], candidates[c]) for r, c in zip(rr, cc))  # 映射回整条回答中的位置。
    bits = [int(fmt)]  # 第一位复用 GDPO 官方格式判定。
    no_extra = clean and bool(matches) and len(matches) == len(calls)  # 多报、重复或畸形调用不能得本位。
    for i, goal in enumerate(goals):  # 同题按固定顺序逐目标展开。
        hit = i in matches  # 是否命中该次所需工具。
        bits.append(int(hit))  # 为该目标工具分配一位。
        expected = goal["parameters"]  # 固定该目标的实参名称和取值。
        actual = calls[matches[i]]["parameters"] if hit else {}  # 未配对则没有实参。
        bits.extend(int(k in actual and expected[k] == actual[k]) for k in sorted(expected))  # 每个指定键值对一位。
        no_extra = no_extra and actual.keys() <= expected.keys()  # 多报实参也失去无额外动作位。
    return bits + [int(no_extra)]  # 最后一位单独反映额外动作。
if os.environ.get("BFCL_NOISE_METHOD"):  # 仅扩展实验需要训练批次标记。
    from robust import add_bit  # 在长度重排之前生成配对随机位。

def compute_score(data_sources, solution_strs, ground_truths, extra_infos, **kwargs):  # veRL 原生 batch reward 接口。
    records, groups, masks = [], defaultdict(list), []  # 同一题的四份答案可以在批中重排。
    for i, (answer, gold, extra) in enumerate(zip(solution_strs, ground_truths, extra_infos)):  # 顺序与原 rollout 保持一致。
        with redirect_stdout(sink): _, fmt, corr, _ = original_score(answer, gold)  # 使用 NVIDIA 同一份格式与正确性评分器。
        bits = vector(answer, gold, fmt)  # 只在训练优势入口将反馈拆成二值判据。
        masks.append(sum(v << j for j,v in enumerate(bits)))  # 同题维数一致，支配关系可用整数精确判断。
        groups[(extra["split"], int(extra["index"]))].append(i)  # 使用题号，避免不同题同答案混组。
        records.append(dict(score=0., acc=int(all(bits)), format=float(fmt), correctness=float(corr), bit_fraction=sum(bits)/len(bits), bit_mask=masks[-1], n_bits=len(bits)))  # 一并保留官方标量用于实测对照。
        if "rb_slot" in extra:  # 验证集保留原评分。
            add_bit(extra,records[-1])  # 求和对照同时写入原始总分。
            masks[-1]=records[-1]["bit_mask"]  # 前沿判定使用追加后的向量。
    for (split, _), ids in groups.items():  # 为每组生成无父标记。
        if split=="train" and os.environ.get("BFCL_NOISE_METHOD")=="grpo": continue  # 使用各位之和。
        patterns = set(masks[i] for i in ids)  # 相同向量的所有回答同奖同罚。
        maxima = frontier_masks(patterns)  # 严格 Pareto 第一层。
        for i in ids: records[i]["score"] = float(masks[i] in maxima) if split == "train" else float(records[i]["acc"])  # 验证单次采样用全判据成功率，训练由 veRL 做组内减均值。
    return records  # 保留格式、正确性及完整位掩码供离线复查。
