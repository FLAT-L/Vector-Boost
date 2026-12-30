import json,os  # 读出逐题判据和训练方法。
import random,signal,socket,subprocess,sys,time  # 单独的 CPU 进程执行原判据。
from pathlib import Path  # 仅在异常时记录原题和回答。
from langdetect import DetectorFactory  # 固定语言检查器随机性。
from constraint_registry import INSTRUCTION_DICT  # 直接调用 MathIF 严格判据。
from prime_math import compute_score  # 直接沿用官方数学验收。
DetectorFactory.seed=42  # 固定重复判分结果。
def prompt(row,plain=False):  # 与作者 vllm_core.py 拼接相同。
    content=row['question']+r"Let's think step by step and output the final answer within \boxed{}."+('' if plain else ' '.join(row['constraint_desc']))  # 无指令评测仅移除附加要求。
    return [dict(role='user',content=content)]  # 交给原始续写模板，保留全部题文。
_math_started=None  # 只在数学检查器执行期间记录单调时钟。
_limit=60  # 沿用原单条回答等待上限，单位为秒。
def _original(text,row,strict=True,plain=False,skip_math=False):  # 仅已确认的数学异常跳过数学重算。
    global _math_started  # 判分进程顺序处理单条回答。
    names=[] if plain else row['constraint_name']  # 缺失维度不参与。
    answer=text  # PT 没有独立的思考通道，整段生成文本送入原数学和指令检查器。
    if not answer.strip():return [0]*(len(names)+1)  # 空回答不让禁词检查误过。
    _math_started=None if skip_math else time.monotonic()  # 排除初始化、传输和指令检查时间。
    try:correct=0 if skip_math else int(compute_score(answer,row['answer'])[0])  # 两种受控数学异常只置零数学位。
    finally:_math_started=None  # 指令检查和结果传输异常仍暂停。
    bits=[correct]  # 指令位仍对完整原文逐项计算。
    for name,args in zip(names,row['constraint_args']):  # 复用严格逐条判分。
        ch=INSTRUCTION_DICT[name](name)  # 每次使用新实例。
        ch.build_description(**{k:v for k,v in (args or {}).items() if v})  # 过滤空参数，与官方一致。
        if 'prompt' in (ch.get_constraint_args() or {}):ch.build_description(prompt=row['question'])  # 遵循作者处理顺序。
        bits.append(int(bool(ch.check_following(answer))))  # 逐位保留。
    return bits  # 不覆写答案位或指令位。
def _judge(fd):  # 子进程只负责判分，不加载训练引擎。
    import faulthandler,resource  # 仅子进程设置资源边界。
    faulthandler.register(signal.SIGUSR1,all_threads=False)  # 超时时在原日志留下判分位置。
    base=int(Path('/proc/self/statm').read_text().split()[0])*os.sysconf('SC_PAGE_SIZE')  # 不计入导入依赖预留的地址空间。
    hard=resource.getrlimit(resource.RLIMIT_AS)[1]  # 不放宽系统原限制。
    cap=base+(4<<30)  # 在导入后的基础上再给 4 GiB 地址空间。
    if hard!=resource.RLIM_INFINITY:cap=min(cap,hard)  # 不超过主机硬上限。
    resource.setrlimit(resource.RLIMIT_AS,(cap,cap))  # 单条异常表达式不能再挤占整机内存。
    def on_raise(code,offset,exc):  # 原判据会捕获部分异常，直接标明内存耗尽时执行的阶段。
        if isinstance(exc,MemoryError):os._exit(87 if _math_started is not None else 86)  # 只有数学检查器内的内存异常才返回 87。
    def confirm_timeout(signum,frame):  # 父进程等待超时后，由实际执行判分的子进程确认。
        if _math_started is not None and time.monotonic()-_math_started>=_limit:os._exit(88)  # 只认数学检查本身已满 60 秒。
    signal.signal(signal.SIGUSR2,confirm_timeout)  # 不占用原检查器使用的 SIGALRM。
    mon=sys.monitoring  # 本轮部署使用 Python 3.12。
    mon.use_tool_id(3,'mathif-judge')  # 独立解释器专用。
    mon.register_callback(3,mon.events.RAISE,on_raise)  # 监听内存异常，其他异常沿用原逻辑。
    mon.set_events(3,mon.events.RAISE)  # 不修改原检查器和它的闹钟。
    with socket.socket(fileno=fd) as sock,sock.makefile('rb') as incoming:  # 使用专用通道，不受第三方输出干扰。
        sock.sendall(b'ready\n')  # 就绪后才计算单条耗时。
        for line in incoming:  # 顺序评分，不打乱同组位置。
            text,row,strict,plain,state,*retry=json.loads(line)  # 兼容旧版正常请求，第六项只用于数学异常后的指令复核。
            random.setstate((state[0],tuple(state[1]),state[2]))  # 保留原指令检查器可能使用的随机状态。
            before=random.getstate()  # 只有消耗随机数时才回传新状态。
            bits=_original(text,row,strict,plain,*retry)  # 正常回答与异常回答使用同一套指令检查器。
            after=random.getstate()  # 保持下条回答的状态。
            sock.sendall((json.dumps([bits,after if after!=before else None])+'\n').encode())  # 只返回原始判分结果。
_worker=None  # 每个训练或评测主进程复用一个判分进程。
def vector(text,row,strict=True,plain=False,_skip_math=False):  # 训练、验证和终测共用；最后一项仅用于内部重试。
    global _worker  # 顺序调用，避免每次重新加载第三方依赖。
    target=os.getenv('MATHIF_JUDGE_RECORD')  # 调度器按种子、尝试和阶段指定路径。
    if not target:return _original(text,row,strict,plain)  # 未经过调度器的离线原版对照。
    if _worker is False:raise RuntimeError('MATHIF_JUDGE_PAUSED')  # veRL 捕获异常重调时不能覆盖第一条证据。
    proc=None  # 只处理本次创建的判分子进程。
    try:  # 保留完整输入直至正常返回。
        if _worker is None:  # 只在首次调用时加载检查器。
            sock,peer=socket.socketpair()  # 子进程独立于 Ray 和 CUDA。
            with peer:  # 不保留子端描述符，退出时父端可看到 EOF。
                proc=subprocess.Popen([sys.executable,'-Bu',str(Path(__file__).resolve()),str(peer.fileno())],pass_fds=(peer.fileno(),),env=dict(os.environ,CUDA_VISIBLE_DEVICES=''))  # 只用 CPU。
            sock.settimeout(90);stream=sock.makefile('rb')  # 给首次导入单独的时间。
            if stream.readline()!=b'ready\n':raise RuntimeError('判分进程初始化失败')  # 不作零分处理。
            sock.settimeout(_limit);_worker=(proc,sock,stream)  # 每条回答独立计时，正常样本不等待。
        proc,sock,stream=_worker  # 复用已就绪的通道。
        sock.sendall((json.dumps([text,row,strict,plain,random.getstate(),_skip_math])+'\n').encode())  # 复核时保留完整原文和同一随机状态。
        try:reply=stream.readline()  # 收到完整结果后按原值评分。
        except TimeoutError:  # 不能单凭父进程超时就给数学零分。
            if _skip_math or proc.poll() is not None:raise  # 复核指令阶段和意外退出仍暂停。
            time.sleep(.05);proc.send_signal(signal.SIGUSR2)  # 给解码输入留出时间，子进程仍独立核对完整时长。
            try:proc.wait(timeout=1)  # 只有子进程明确回报才继续。
            except subprocess.TimeoutExpired:raise TimeoutError('无法确认数学检查超时') from None  # 未确认则沿用暂停路径。
            reply=b''  # 和数学内存异常共用退出码处理。
        if not reply:  # 区分受控的数学内存异常和其他进程退出。
            code=proc.wait(timeout=2)  # 只看本次判分子进程的退出码。
            if code not in (87,88) or _skip_math:raise RuntimeError(f'判分进程退出 {code}')  # 其他故障仍走原暂停路径。
            reason='math_oom' if code==87 else 'math_timeout'  # 两类原因分别统计。
            stream.close();sock.close();_worker=None  # 释放异常子进程的通道，下一次使用全新进程。
            path=Path(target);audit=path.with_name(path.stem.replace('judge_pause',reason)+'.jsonl')  # 留证与暂停标记分离。
            with audit.open('a') as f:  # 按尝试和阶段记录原文，便于核对影响。
                f.write(json.dumps(dict(time=time.time(),error=reason,math=0,text=text,row=row,strict=strict,plain=plain))+'\n')  # 不改原回答。
                f.flush();os.fsync(f.fileno())  # 异常样本先落盘。
            print('MATHIF_'+reason.upper(),row.get('key'),audit,flush=True)  # 训练日志可追溯。
            return vector(text,row,strict,plain,_skip_math=True)  # 仅再判一次指令，后续回答恢复常规判分。
        bits,state=json.loads(reply)  # 仅完整返回时交给优势计算。
        if state is not None:random.setstate((state[0],tuple(state[1]),state[2]))  # 与进程内顺序判分一致。
        return bits  # 保留原结果。
    except Exception as exc:  # 超时、非数学内存错误和其他故障仍只暂停当前种子。
        if _worker is False:raise  # 复核指令时已记录的异常不要被外层覆盖。
        ready=bool(_worker);_worker=False  # 防止框架二次调用判据。
        if proc and proc.poll() is None:  # 终止当前异常判分进程，其他作业不受影响。
            if ready and isinstance(exc,TimeoutError):proc.send_signal(signal.SIGUSR1);time.sleep(.1)  # 先输出栈。
            proc.kill();proc.wait()  # 回收异常子进程。
        path=Path(target);tmp=path.with_suffix('.writing')  # 与终测的原子保存方式一致。
        with tmp.open('w') as f:  # 保存原文而非哈希。
            json.dump(dict(time=time.time(),error=repr(exc),text=text,row=row,strict=strict,plain=plain),f)  # 存储可回放输入。
            f.flush();os.fsync(f.fileno())  # 退出前落盘。
        tmp.replace(path)  # 调度器据此区分判分暂停和显存错误。
        raise RuntimeError(f'MATHIF_JUDGE_PAUSED {path}') from exc  # 当前批次不更新。
if __name__=='__main__':_judge(int(sys.argv[1]))  # 子进程从专用套接字读取待评分回答。
def metrics(bits):  # 逐题计算，聚合时每题等权。
    return dict(acc=int(all(bits)),math=bits[0],hacc=int(all(bits[1:])),sacc=sum(bits[1:])/(len(bits)-1))  # 联合、数学、全过、平均四项。
def score_batch(data_sources,solution_strs,ground_truths,extra_infos,**kwargs):  # 接入 veRL 原批量检查器。
    out=[]  # 对齐 rollout 行序。
    mathonly=os.environ.get('MATH_METHOD')=='mathonly'  # 仅单目标对照使用数学位作标量奖励。
    for text,raw,info in zip(solution_strs,ground_truths,extra_infos):  # 一条完整回答只评一次。
        row=json.loads(raw);bits=vector(text,row)  # 仅返回真实维度。
        score=bits[0] if mathonly else sum(bits)/len(bits)  # 指令位不影响 MathOnly 的得分。
        out.append(dict(score=score,bit_mask=sum(b<<i for i,b in enumerate(bits)),n_bits=len(bits),sample_id=int(info['index']),**metrics(bits)))  # 全部方法仍记录各项能力。
    return out  # 保留原始优势输入。
