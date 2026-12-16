import unittest

from jepa_ctx import (
    ContextGuard,
    JepaContextManager,
    aspects_from_messages,
    cache_size,
    clear_cache,
    embed,
    extract_aspects,
    merge_cluster_texts,
    set_embedder,
)
from jepa_ctx.linalg import (
    covariance_matrix,
    effective_rank,
    effective_rank_from_eigvals,
    eigen_symmetric,
)


class TestPerfAndEmbedding(unittest.TestCase):
    def test_gram_fast_path_matches_covariance(self):
        texts = [
            "支付网关回调验签失败",
            "orders 表缺少联合索引",
            "灰度回滚到 v2.8.1",
            "监控支付成功率与积压",
        ]
        vecs = [embed(t, 64) for t in texts]
        direct = effective_rank_from_eigvals(eigen_symmetric(covariance_matrix(vecs, 64))[0])
        fast = effective_rank(vecs, 64)
        self.assertAlmostEqual(direct, fast, places=6)

    def test_embedding_cache(self):
        clear_cache()
        a = embed("缓存测试文本 alpha", 32)
        b = embed("缓存测试文本 alpha", 32)
        self.assertIs(a, b)
        self.assertEqual(cache_size(), 1)
        embed("另一段文本", 32)
        self.assertEqual(cache_size(), 2)
        clear_cache()

    def test_custom_embedder(self):
        try:
            set_embedder(lambda text, d: [1.0] * d)
            v = embed("anything", 8)
            self.assertAlmostEqual(sum(x * x for x in v), 1.0, places=6)
        finally:
            set_embedder(None)
            clear_cache()


class TestAspects(unittest.TestCase):
    def test_extract_aspects_splits_colon_and_connectives(self):
        aspects = extract_aspects("排查支付失败：先确认慢查询；再核对签名校验；最后给出回滚步骤")
        self.assertGreaterEqual(len(aspects), 3)
        for a in aspects:
            self.assertFalse(a.startswith(("先", "再", "最后")))

    def test_aspects_from_messages(self):
        msgs = [
            {"role": "system", "content": "回答要简洁"},
            {"role": "user", "content": "确认慢查询导致超时；核对签名校验逻辑"},
            {"role": "assistant", "content": "好的，我先看索引"},
            {"role": "user", "content": "给出回滚步骤与监控指标"},
        ]
        all_aspects = aspects_from_messages(msgs, last_n=None)
        joined = " ".join(all_aspects)
        self.assertIn("慢查询", joined)
        self.assertIn("回滚", joined)
        self.assertNotIn("我先看索引", joined)
        self.assertNotIn("简洁", joined)
        # 默认只取最近一条 user 消息作为需求来源
        recent = aspects_from_messages(msgs)
        self.assertTrue(any("回滚" in a for a in recent))
        self.assertFalse(any("慢查询" in a for a in recent))

    def test_manager_explicit_aspects(self):
        mgr = JepaContextManager()
        mgr.set_goal("任意目标", aspects=["慢查询", "签名校验", "回滚步骤"])
        self.assertEqual(mgr.diagnose().n_aspects, 3)


class TestMergeCompact(unittest.TestCase):
    def test_merge_cluster_texts_keeps_unique_sentences(self):
        texts = [
            "订单表缺少联合索引导致慢查询。支付回调验签未排序。",
            "订单表缺少联合索引导致慢查询。灰度回滚到 v2.8.1。",
        ]
        merged = merge_cluster_texts(texts, 64, 0.92)
        self.assertIn("联合索引", merged)
        self.assertIn("验签", merged)
        self.assertIn("灰度回滚", merged)

    def test_compact_merge(self):
        mgr = JepaContextManager()
        mgr.set_goal("确认慢查询；核对签名校验；给出回滚步骤")
        boiler = "微服务架构订单服务通过消息队列与支付服务解耦日志集中采集K8s部署"
        mgr.add_many([boiler] * 10)
        mgr.add("订单表缺少联合索引导致慢查询。P99 达到 4.7s。")
        mgr.add("支付回调验签未排序导致 SIGN_INVALID。")
        mgr.add("灰度回滚到 v2.8.1 并观察支付成功率。")
        removed = mgr.compact(keep=8, merge=True)
        self.assertGreater(removed, 0)
        merged_items = [i for i in mgr.items if i.meta.get("merged_from", 1) > 1]
        self.assertGreaterEqual(len(merged_items), 1)


class TestContextGuard(unittest.TestCase):
    def test_healthy_messages_untouched(self):
        guard = ContextGuard(budget=6, auto_aspects=False)
        msgs = [
            {"role": "system", "content": "用中文回答"},
            {"role": "user", "content": "订单表缺少联合索引导致慢查询"},
            {"role": "user", "content": "支付回调验签未排序导致 SIGN_INVALID"},
        ]
        out, report = guard.prepare(msgs, goal="确认慢查询；核对签名校验")
        self.assertFalse(report.intervened)
        self.assertEqual(out, msgs)

    def test_collapsed_messages_intervened(self):
        guard = ContextGuard(budget=4)
        boiler = "微服务架构订单服务通过消息队列与支付服务解耦日志集中采集K8s部署"
        msgs = [{"role": "system", "content": "系统指令：保留本条"}] + [
            {"role": "user", "content": boiler} for _ in range(8)
        ] + [
            {"role": "user", "content": "orders表缺少联合索引导致P99 4.7s超过支付超时阈值"},
            {"role": "user", "content": "支付回调验签前未按字典序排序导致SIGN_INVALID"},
            {"role": "user", "content": "灰度回滚payment-gateway至v2.8.1并观察监控指标"},
            {"role": "user", "content": "确认慢查询导致超时；核对签名校验逻辑；给出回滚步骤；补充监控指标"},
        ]
        out, report = guard.prepare(msgs)
        self.assertTrue(report.intervened)
        self.assertTrue(report.collapsed)
        self.assertLess(len(out), len(msgs))
        self.assertTrue(any(m["role"] == "system" for m in out))
        self.assertGreater(report.after["sigma"], report.before["sigma"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
