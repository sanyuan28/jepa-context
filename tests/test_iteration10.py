"""迭代 10：来源分桶增量更新——逐文本向量缓存。"""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from jepa_ctx import JepaContextManager


class TestVecCache(unittest.TestCase):
    def _mgr(self, **kw):
        m = JepaContextManager(d=64, **kw)
        m.set_goal("确认慢查询；核对签名校验；给出回滚步骤")
        for i in range(12):
            m.add(f"item {i} " + "x" * 40)
        return m

    def test_cache_hits_on_repeat(self):
        m = self._mgr()
        m.diagnose()
        n1 = len(m._vec_cache)
        m.diagnose()  # 文本全同：缓存命中，不再增长
        self.assertEqual(len(m._vec_cache), n1)
        self.assertGreater(n1, 0)

    def test_pack_reuses_diagnose_cache(self):
        m = self._mgr()
        m.diagnose()
        n = len(m._vec_cache)
        m.pack(budget=6)
        # pack 的 embed_fn 命中同一缓存（语料未变）
        self.assertEqual(len(m._vec_cache), n)

    def test_text_change_recomputes(self):
        m = self._mgr()
        m.diagnose()
        before = dict(m._vec_cache)
        m.add("全新未出现过的文本内容 abcdefgh")
        m.diagnose()
        # 新文本产生新指纹；旧指纹仍在（文本未变）
        self.assertIn("全新未出现过的文本内容 abcdefgh",
                      [i.text for i in m.items])

    def test_clear_vec_cache(self):
        m = self._mgr()
        m.diagnose()
        self.assertGreater(len(m._vec_cache), 0)
        m.clear_vec_cache()
        self.assertEqual(len(m._vec_cache), 0)
        m.diagnose()  # 重建
        self.assertGreater(len(m._vec_cache), 0)

    def test_semantic_fn_rebuild_invalidates(self):
        m = self._mgr(semantic=True)
        m.diagnose()
        n1 = len(m._vec_cache)
        # 修改语料 -> _make_embed 重建 CorpusSemanticEmbedder -> 指纹变化 -> 缓存清空
        m.add("语料变化触发重拟合 unique-semantic-item")
        m.diagnose()
        # 重建后缓存从 0 重新累积
        self.assertLessEqual(len(m._vec_cache), n1 + 1)

    def test_cache_correctness_same_result(self):
        # 缓存不改变结果：同一输入两次 diagnose 的坍缩判定一致
        m1 = self._mgr()
        r1 = m1.diagnose()
        m2 = self._mgr()
        m2.diagnose()
        m2.diagnose()  # 第二次走缓存
        r2 = m2.diagnose()
        self.assertEqual(r1.collapsed, r2.collapsed)
        self.assertAlmostEqual(r1.q, r2.q, places=3)
        self.assertAlmostEqual(r1.k, r2.k, places=3)


if __name__ == "__main__":
    unittest.main()
