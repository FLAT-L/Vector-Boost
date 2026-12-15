"""从公开计数和训练步骤核验七种子结果。"""
import sys,unittest  # 只依赖标准库。
from pathlib import Path  # 找到同一实验。
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"results/analysis"))  # 不需要安装包。
import summarize as s  # 读取本地结果。

class Results(unittest.TestCase):  # 不调用模型。
    def test_totals(self):  # 回算官方总分和三大类。
        self.assertEqual(len(s.rows),42)  # 全部种子与裸模。
        self.assertEqual(sum(s.sizes.values()),4441)  # 题数。
        for row in s.rows:  # 逐次核验。
            self.assertEqual({k:v['total_count'] for k,v in row['cats'].items()},s.sizes)  # 17 类完整。
            self.assertLess(abs(s.fc(row,s.cats)-row['val']),.005)  # 只允许原表舍入。
            for key,sel in [('Live',s.cats[:6]),('Non-Live',s.cats[6:13]),('Multi-Turn',s.cats[13:])]:  # 官方分类。
                self.assertLessEqual(abs(3*s.fc(row,sel)-row['metrics'][key]),.005001)  # 分项取整。
            self.assertEqual(sum(v['inference_errors'] for v in row['coverage'].values()),row['err'])  # 错误不删。
    def test_series(self):  # 采样与留出。
        self.assertEqual(len(s.R),3885)  # 3500 训练与 385 验证。
        for m in s.train:  # 五种方法。
            self.assertEqual(s.total(m,"groups"),358166)  # 排除同题文本碰撞。
            for r in s.by(m):  # 七个重复。
                for part,steps,n in [('train',s.ts,2048),('validation',s.vs,80)]:  # 每步回答数。
                    for i in steps:  # 逐条核验。
                        x=s.roll(r,i,part)  # 同种子同步。
                        self.assertEqual(x['n'],n)  # 不缺回答。
                        self.assertAlmostEqual(x['format']+x['correctness'],x['score'])  # 共同观察分。
                        if part=='train':self.assertTrue(0<=x['signal']<=x['groups']<=512)  # 有效组上界。
    def test_refusal(self):  # 覆盖两类拒调题。
        self.assertEqual(len(s.counts),84)  # 两类分开。
        for (m,seed,c),v in s.counts.items():  # 每次汇总。
            self.assertEqual(sum(v.values()),s.sizes[c])  # 互斥计数。
            self.assertEqual(s.one(m,seed,c)[0],s.db[m,seed]['cats'][c]['correct_count'])  # 复核拒调分子。
        for a,b in s.comps:self.assertEqual(sum(s.pair(a,b)),25473)  # 排除重号后核对配对总数。

if __name__=="__main__":unittest.main()  # 本地执行。
