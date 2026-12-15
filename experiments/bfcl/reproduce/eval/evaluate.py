"""在独立推理进程上运行 BFCL-v3 全集，完成后保存覆盖情况和官方成绩。"""
import csv, json, os, signal, socket, subprocess, sys, time  # 管理本次服务及评测输出。
from collections import Counter  # 按出现次数核对重复题号。
from pathlib import Path  # 每个阶段单独存档。
from urllib.request import urlopen  # 查询本机推理服务是否已加载指定模型。
here = Path(__file__).resolve().parent  # 评测入口。
root = here.parents[1]/".cache"  # 由同一套入口运行基线或终测。
alias = "BVB-Qwen25-15B"  # 与官方注册项一致。
def format_counts(rows):  # 单独报告可以用公开代码重算的逐次回复格式率。
    from rewards import sink, redirect_stdout  # 复用同一份 GDPO 格式判定。
    from official.rlla import customize_format_reward_func  # 只判格式，无需 BFCL 正确工具作训练标签。
    passed = count = 0  # 分母是实际生成的助手回复数。
    for row in rows:  # 官方单轮返回文本，多轮返回每轮各步的列表。
        data = row["result"]  # 此处仅取真实生成文字。
        if isinstance(data, str) and data.startswith("Error during inference:"): continue  # 推理服务错误另列，不当作助手回复。
        replies = [data] if isinstance(data, str) else [text for turn in data for text in turn]  # 多轮的每次输出各计一次。
        for text in replies:  # 对三种合法外壳调用原判定规则。
            if not isinstance(text,str): continue  # 元数据不进入统计。
            count += 1  # 每次真实输出进入分母。
            with redirect_stdout(sink):  # 上游评分器默认打印原始回答。
                value = any(customize_format_reward_func([[{"content":text.strip()}]],[ref],0,1,0)[0] for ref in ("<tool_call>","<response>","<tool_call><response>"))  # 无参考答案的结构指标。
            passed += int(value)  # 保留分子，便于跨类汇总。
    return {"valid":passed,"attempts":count}  # 和按题计算的 BFCL 准确率分开。
def run(stage, model):  # 完整评测使用独立 GPU 进程，结束后释放显存。
    dest = Path(os.environ["VB_RUN"])/"bfcl"/stage  # 初始和最终结果永不混放。
    dest.mkdir(parents=True, exist_ok=True)  # 首次评测时建目录。
    summary = dest/"summary.json"  # 只在官方计分和题号核对完成后写入。
    if summary.is_file(): return  # 断点恢复时已经完成的固定阶段可直接复用。
    if (dest/"score/data_overall.csv").is_file():  # 生成和官方计分已完成时，仅重建这次评测的汇总。
        summarize(dest, model, summary)  # 从正式输出按原始样本出现次数复核。
        return  # 避免重复运行基模推理。
    with socket.socket() as s:  # 获取当前空闲的本机端口。
        s.bind(("127.0.0.1",0)); port = str(s.getsockname()[1])  # 避免碰到其他人的服务。
    env = dict(os.environ, VLLM_PORT=port, VLLM_ENDPOINT="127.0.0.1")  # 仅走本机环回地址。
    client_env = dict(env, PYTHONPATH=str(root/"gorilla/berkeley-function-call-leaderboard"))  # 官方评测依赖独立于训练。
    official = [str(root/"bfcl-env/bin/python"), str(here/"official_cli.py")]  # 复用公开 BFCL v3 命令。
    common = ["--model",alias,"--test-category","all","--result-dir",str(dest/"result")]  # 同一注册项、全部官方类别。
    with (dest/"engine.log").open("a") as log:  # 独立记录模型加载和解码故障。
        cmd = [sys.executable,"-m","vllm.entrypoints.openai.api_server","--model",model,"--host","127.0.0.1","--port",port,"--dtype","bfloat16","--gpu-memory-utilization","0.75","--max-num-seqs","64","--enforce-eager","--generation-config","vllm","--disable-log-requests"]  # 保留模型完整上下文。
        if os.environ.get("BFCL_EVAL_SEED"):cmd += ["--seed",os.environ["BFCL_EVAL_SEED"]]  # 对应种子的评测引擎。
        proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=log, start_new_session=True)  # 只管理自己创建的服务。
        try:  # 确认服务加载成功再向其发题。
            while proc.poll() is None:  # 进程退出时显式返回失败。
                try:  # 核对实际提供的模型目录。
                    with urlopen(f"http://127.0.0.1:{port}/v1/models",timeout=2) as r: models = json.load(r)["data"]  # 本地模型清单。
                    if any(m["id"] == model for m in models): break  # 接受本次加载的模型。
                except OSError: pass  # 初始加载还没有打开端口。
                time.sleep(2)  # 等模型就绪。
            if proc.poll() is not None: raise RuntimeError(f"vLLM exited {proc.returncode}, see {log.name}")  # 防止把失败服务记成基线。
            subprocess.run(official+["generate",*common,"--local-model-path",model,"--skip-server-setup","--temperature","0.001"],env=client_env,check=True)  # 官方默认评测温度和实际多轮交互。
        finally:  # 评分无需显卡，先释放自己的服务。
            if proc.poll() is None: os.killpg(proc.pid,signal.SIGTERM)  # 只停止本次服务组。
            try: proc.wait(timeout=60)  # 给 worker 正常释放显存的时间。
            except subprocess.TimeoutExpired: os.killpg(proc.pid,signal.SIGKILL);proc.wait()  # 清理本次服务内残留子进程。
    subprocess.run(official+["evaluate",*common,"--score-dir",str(dest/"score")],env=client_env,check=True)  # 官方 AST、拒调、多轮状态及最终排名。
    summarize(dest, model, summary)  # 使用与已计分恢复相同的统计路径。
def summarize(dest, model, summary, allow_all_failed=False):  # 独立汇总已生成并计分的官方输出。
    coverage = {}  # 保存每类的真实题数和基础设施错误量。
    for data in sorted((root/"gorilla/berkeley-function-call-leaderboard/data").glob("BFCL_v3_*.json")):  # 该固定快照含 17 个正式类。
        ids = Counter(json.loads(x)["id"] for x in data.read_text().splitlines() if x.strip())  # 官方逐条样本中同一题号可能出现两次。
        file = dest/"result"/alias/(data.stem+"_result.json")  # 原始模型回答。
        rows = [json.loads(x) for x in file.read_text().splitlines() if x.strip()]  # 逐条核对完整性。
        if Counter(x["id"] for x in rows)!=ids: raise RuntimeError(f"Incomplete BFCL category {data.stem}")  # 未跑完不记成全量初测。
        failed = sum(str(x["result"]).startswith("Error during inference:") for x in rows)  # 单列请求故障。
        if failed == len(rows) and not allow_all_failed: raise RuntimeError(f"Every inference failed in {data.stem}")  # 系统性推理失败不算完成本类评测。
        coverage[data.stem] = {"items":len(rows),"inference_errors":failed,"format":format_counts(rows)}  # 保留不影响继续训练的个别错误。
    with (dest/"score/data_overall.csv").open() as f: overall = list(csv.DictReader(f))  # 保留官方聚合与每类列名。
    if not overall: raise RuntimeError("BFCL produced no official score")  # 初测须有真实官方成绩。
    parts = {}  # GDPO 表一比较的是三个子榜的 Overall 列。
    for filename, key in (("data_live.csv","Live Overall Acc"),("data_multi_turn.csv","Multi Turn Overall Acc"),("data_non_live.csv","Non_Live Overall Acc")):  # Non-Live 含拒绝无关工具。
        with (dest/"score"/filename).open() as f: parts[key] = next(csv.DictReader(f))[key]  # 不误取只含 AST 的列。
    valid = sum(v["format"]["valid"] for v in coverage.values()); attempts = sum(v["format"]["attempts"] for v in coverage.values())  # 按实际回复数合并。
    parts["response_structure_rate"] = valid/attempts if attempts else None  # 单独命名无参考结构率。
    tmp = summary.with_suffix(".partial");tmp.write_text(json.dumps(dict(model=model,coverage=coverage,overall=overall,table1_parts=parts),ensure_ascii=False));tmp.replace(summary)  # 原子发布完成记录。
if __name__ == "__main__": run(sys.argv[1],sys.argv[2])  # 入口只接受阶段及对应权重。
