"""脱敏构造样例检验记录和伪拒调分类。"""
import sys,unittest  # 不加载 GPU。
from pathlib import Path  # 复用审计实现。
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"eval"))  # 固定模块。
from audit_refusal import judge  # 仅用于已获拒调分的样本。
from evaluate import summarize  # 官方评分后核对题号与错误。
import evaluate,tempfile,json  # 构造本地题号集合。

class Audit(unittest.TestCase):  # 纯 CPU。
    def test_call(self):  # 完整漏判与残缺指令区分。
        self.assertEqual(judge('{"name":"f","parameters":{}}'),"recovered")  # 标签缺失。
        self.assertEqual(judge('<tool_call>{"name":"f","parameters":'),"broken")  # 只有部分动作。
        self.assertEqual(judge("None"),"bare")  # 整条仅空标记。
        self.assertEqual(judge("Please specify a city."),"reply")  # 自然语言追问。
    def test_duplicate(self):  # 覆盖检查必须保留重复出现次数。
        with tempfile.TemporaryDirectory() as d:  # 测试隔离。
            dest=Path(d)  # 临时测试目录。
            data=dest/"gorilla/berkeley-function-call-leaderboard/data"  # 模拟快照。
            data.mkdir(parents=True)  # 不接触真实数据。
            row=json.dumps(dict(id="dup",result="Error during inference: mock"))+"\n"  # 模拟服务异常。
            (data/"BFCL_v3_test.json").write_text(row*2)  # 同号两个题次。
            results=dest/"result"/evaluate.alias  # 同一模型。
            results.mkdir(parents=True)  # 仅本次测试。
            target=results/"BFCL_v3_test_result.json"  # 模拟结果。
            from unittest.mock import patch  # 临时替换快照目录。
            with patch.object(evaluate,"root",dest):  # 测试后复原。
                target.write_text(row)  # 缺一次重复题。
                with self.assertRaisesRegex(RuntimeError,"Incomplete"):summarize(dest,"mock",dest/"summary.json")  # 重号不能只检查集合。
                target.write_text(row*2)  # 恢复重复题。
                with self.assertRaisesRegex(RuntimeError,"Every inference"):summarize(dest,"mock",dest/"summary.json")  # 全类异常。

if __name__=="__main__":unittest.main()  # 独立测试。
