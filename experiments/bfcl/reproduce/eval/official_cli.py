"""复用官方 BFCL 命令、评分和 ToolRL 模板，将本地模型注册到提示模式。"""
import ast  # 解析本地模拟器的工具调用，仅向模拟工具传递字面量参数。
from contextvars import ContextVar  # 并发评测中各题保留自己的轮次类型。
from dataclasses import replace  # 复用已有 Qwen 模型配置项。
from pathlib import Path  # 查找固定 ToolRL 仓库。
import sys, os  # 导入上游模型适配器。
sys.path.insert(0, str(Path(__file__).resolve().parents[2]/".cache/ToolRL/benchmarks/BFCL"))  # 使用作者原始生成模板和解码方法。
from rlla_qwen import RLLAHandler  # 复用 ToolRL 的格式与解码语义。
from bfcl.constants.model_config import MODEL_CONFIG_MAPPING  # 官方生成和判分共用的注册表。
from bfcl.eval_checker.multi_turn_eval import multi_turn_utils as simulator  # 复用官方模拟状态和工具实现。
from bfcl.__main__ import cli  # 整套分类及计分由官方入口完成。
from overrides import override  # 与上游强制覆盖约定一致。
kind = ContextVar("turn_type", default="single_turn")  # 保持多线程之间的题型隔离。
class ToolRLHandler(RLLAHandler):  # 将 BFCL v3 的题型交给作者已提供的两个模板分支。
    @override  # 官方在每道题的第一次请求前调用此方法。
    def _pre_query_processing_prompting(self, test_entry: dict) -> dict:  # 为线程选定本题模板。
        kind.set("multi_turn" if test_entry["id"].startswith("multi_turn_") else "single_turn")  # 每道新题均覆盖上次的模式。
        return super()._pre_query_processing_prompting(test_entry)  # 沿用函数文档和消息处理。
    @override  # 历史消息由上游负责组装。
    def _format_prompt(self, messages, function, turn_type="single_turn"):  # 仅传递工具集、对话及当前题型。
        return super()._format_prompt(messages, function, kind.get())  # 调用作者原始模板。
def call_simulator(expression):  # 官方上游把工具名改写为本题模拟器实例再调用，此处仅解释该子集。
    def value(node):  # 官方多轮标准答案也可包含嵌套工具调用。
        if not isinstance(node, ast.Call): return ast.literal_eval(node)  # 普通参数保留 JSON/Python 字面值。
        fn = node.func  # 已经由官方完成函数名到模拟器的映射。
        if isinstance(fn, ast.Name): raise NameError(f"name '{fn.id}' is not defined")  # 未提供的工具交回原生执行错误分支。
        if not isinstance(fn, ast.Attribute) or not isinstance(fn.value, ast.Name) or not fn.value.id.endswith("_instance") or fn.attr.startswith("_"): raise ValueError("Unknown simulator tool")  # 只调已实例化工具。
        instance = vars(simulator)[fn.value.id]  # 读取本题的官方状态实例。
        return getattr(instance, fn.attr)(*(value(x) for x in node.args), **{k.arg:value(k.value) for k in node.keywords})  # 原工具本身处理参数和状态。
    return value(ast.parse(expression, mode="eval").body)  # 不把模型字符串当通用 Python 执行。
simulator.eval = call_simulator  # 只替换模拟工具的调用方式，仍使用官方状态与答案检查器。
alias = "BVB-Qwen25-15B"  # 合法无路径字符，供状态实例与结果目录复用。
MODEL_CONFIG_MAPPING[alias] = replace(MODEL_CONFIG_MAPPING["Qwen/Qwen2.5-3B-Instruct"], model_name=alias, display_name=alias, model_handler=ToolRLHandler, url="https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct")  # 实际权重由本地路径指定。
if os.environ.get("BFCL_EVAL_SEED"):  # 首个种子沿用默认设置。
    from openai.resources.completions import Completions  # 复用上游实际使用的文本补全客户端。
    original_create = Completions.create  # 保留原请求与返回语义。
    def seeded_create(self, *args, **kwargs):  # 不修改提示、采样温度或输出预算。
        kwargs.setdefault("seed", int(os.environ["BFCL_EVAL_SEED"]))  # 将固定种子明确传到每个生成请求。
        return original_create(self, *args, **kwargs)  # 调用原SDK，不新增重试或门控。
    Completions.create = seeded_create  # 仅影响这个隔离评测子进程。
if __name__ == "__main__": cli()  # 所有类别、生成记录、逐项判分和总表均经原生 CLI。
