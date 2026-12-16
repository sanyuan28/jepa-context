import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jepa_ctx import JepaContextManager, embed
from jepa_ctx.linalg import effective_rank


class TestLinalg(unittest.TestCase):
    def test_effective_rank_bounds(self):
        a = embed("数据库慢查询导致支付超时 orders 索引缺失", 64)
        b = embed("支付网关回调签名SHA256withRSA参数排序校验失败", 64)
        c = embed("灰度回滚payment-gateway监控指标支付成功率", 64)
        self.assertLessEqual(effective_rank([a], 64), 1.0001)
        self.assertLessEqual(effective_rank([a, b], 64), 2.0001)
        self.assertLessEqual(effective_rank([a, b, c], 64), 3.0001)
        self.assertGreater(effective_rank([a, b, c], 64), 2.0)

    def test_collapse_rank_one(self):
        a = embed("同一段完全相同的上下文内容", 64)
        self.assertLess(effective_rank([a] * 10, 64), 1.001)


class TestManager(unittest.TestCase):
    def setUp(self):
        self.mgr = JepaContextManager()
        self.mgr.set_goal("确认慢查询导致超时；核对签名校验逻辑；给出回滚步骤与监控指标")
        boiler = "微服务架构订单服务通过消息队列与支付服务解耦日志集中采集K8s部署"
        self.mgr.add_many([boiler] * 12)
        self.mgr.add("orders表缺少(status,created_at)联合索引导致P99 4.7s超过支付超时阈值")
        self.mgr.add("支付回调验签前未按字典序排序导致SIGN_INVALID订单停留PAYING")
        self.mgr.add("回滚payment-gateway至v2.8.1关闭strict_sign观察支付成功率与积压")

    def test_diagnose_detects_collapse(self):
        g = self.mgr.diagnose()
        self.assertTrue(g.collapsed)
        self.assertLess(g.sigma, 0)

    def test_pack_restores_supply(self):
        res = self.mgr.pack(budget=6)
        self.assertLessEqual(len(res.selected), 6)
        self.assertGreater(res.after.erank_H, res.before.erank_H)
        self.assertGreater(res.after.sigma, res.before.sigma)
        self.assertGreaterEqual(res.after.mean_coverage, res.before.mean_coverage - 1e-6)
        self.assertEqual(len(res.selected) + len(res.dropped), len(self.mgr.items))
        self.assertEqual(len(res.selected), len({i.text for i in res.selected}))

    def test_pinned_never_dropped(self):
        cid = self.mgr.add("系统指令：始终保留本条", role="system", pinned=True)
        res = self.mgr.pack(budget=3)
        self.assertIn(cid, [i.id for i in res.selected])

    def test_compact_only_when_collapsed(self):
        n0 = len(self.mgr.items)
        self.assertGreater(self.mgr.compact(keep=6), 0)
        self.assertLessEqual(len(self.mgr.items), n0)
        healthy = JepaContextManager()
        healthy.set_goal("任意目标")
        healthy.add("独立信息甲")
        healthy.add("独立信息乙")
        self.assertEqual(healthy.compact(keep=10), 0)

    def test_snapshot_restore(self):
        snap = self.mgr.snapshot()
        n0 = len(self.mgr.items)
        self.mgr.compact(keep=4)
        self.mgr.restore(snap)
        self.assertEqual(len(self.mgr.items), n0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
