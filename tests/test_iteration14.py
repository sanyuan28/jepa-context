"""迭代 14：增量诊断——item 集合指纹缓存，未变跳过几何计算。"""

import os
import sys
import time
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from jepa_ctx import JepaContextManager


class TestIncrementalDiagnose(unittest.TestCase):
    def _mgr(self, **kw):
        m = JepaContextManager(d=64, **kw)
        m.set_goal("确认慢查询；核对签名校验；给出回滚步骤")
        for i in range(20):
            m.add(f"item {i} " + "x" * 40)
        return m

    def test_hot_diagnose_skips_computation(self):
        m = self._mgr()
        g1 = m.diagnose()  # 冷缓存
        self.assertIsNotNone(g1)
        self.assertNotEqual(m._diag_fp, "")  # 指纹已写入缓存
        g2 = m.diagnose()  # 热缓存：集合未变
        self.assertIs(g1, g2)  # 同一对象，不重算

    def test_add_invalidates_cache(self):
        m = self._mgr()
        g1 = m.diagnose()
        m.add("全新条目 unique-text-abc")
        g2 = m.diagnose()
        self.assertIsNot(g1, g2)  # 集合变了，重算

    def test_remove_invalidates_cache(self):
        m = self._mgr()
        g1 = m.diagnose()
        m.remove(m.items[0].id)
        g2 = m.diagnose()
        self.assertIsNot(g1, g2)

    def test_set_goal_invalidates_cache(self):
        m = self._mgr()
        g1 = m.diagnose()
        m.set_goal("新目标：新需求面A；新需求面B")
        g2 = m.diagnose()
        self.assertIsNot(g1, g2)

    def test_clear_invalidates_cache(self):
        m = self._mgr()
        g1 = m.diagnose()
        m.clear()
        g2 = m.diagnose()
        self.assertIsNot(g1, g2)

    def test_clear_vec_cache_invalidates_diag(self):
        m = self._mgr()
        m.diagnose()
        m.clear_vec_cache()
        g = m.diagnose()
        self.assertIsNotNone(g)
        self.assertGreater(len(m._vec_cache), 0)  # 向量缓存重建

    def test_correctness_same_result(self):
        # 缓存不改变结果：同一状态两次 diagnose 一致
        m = self._mgr()
        g1 = m.diagnose()
        g2 = m.diagnose()
        self.assertEqual(g1.collapsed, g2.collapsed)
        self.assertAlmostEqual(g1.q, g2.q, places=4)
        self.assertAlmostEqual(g1.k, g2.k, places=4)

    def test_performance_hot_faster(self):
        m = self._mgr()
        t0 = time.perf_counter()
        m.diagnose()
        cold = time.perf_counter() - t0
        t1 = time.perf_counter()
        m.diagnose()
        hot = time.perf_counter() - t1
        self.assertLess(hot, cold * 0.1)  # 热缓存至少快 10 倍


if __name__ == "__main__":
    unittest.main()
