"""第 5 轮迭代测试：语义嵌入层 + 摘要层。"""

import os
import tempfile
import unittest
from pathlib import Path

from jepa_ctx import (
    ContextGuard,
    CorpusSemanticEmbedder,
    JepaContextManager,
    OpenAICompatEmbedder,
    OpenAICompatSummarizer,
    embed,
    env_summarizer,
    extractive_summary,
    normalize_synonyms,
    resolve_embedder,
    set_summarizer,
    summarize_texts,
)
from jepa_ctx.linalg import cosine


def _semantic_pair_cosines(texts, corpus=None):
    emb = CorpusSemanticEmbedder(corpus or texts, d=64)
    pairs = [(0, 1), (2, 3), (4, 5)]
    sem = [cosine(emb(texts[i]), emb(texts[j])) for i, j in pairs]
    hsh = [cosine(embed(texts[i], 64), embed(texts[j], 64)) for i, j in pairs]
    return sem, hsh


class TestSynonymsAndEmbedder(unittest.TestCase):
    def test_normalize_synonyms_canonical(self):
        self.assertIn("支付", normalize_synonyms("付款接口 timeouts 回退"))
        self.assertIn("超时", normalize_synonyms("付款接口 timeouts 回退"))
        self.assertIn("回滚", normalize_synonyms("付款接口 timeouts 回退"))
        # 长词优先：orders 应归一到「订单」而非被 order 截断
        self.assertIn("订单", normalize_synonyms("orders 表"))
        self.assertEqual(normalize_synonyms("hello world"), "hello world")

    def test_corpus_semantic_lifts_paraphrase_cosine(self):
        texts = [
            "支付接口超时导致订单状态卡在待付款",
            "付款接口延迟造成订单状态停留在待支付",
            "数据库连接池耗尽引发查询报错",
            "mysql连接池打满导致select异常",
            "灰度发布后需要回滚到上一个版本",
            "canary发布失败后必须回退至上一版本",
        ]
        sem, hsh = _semantic_pair_cosines(texts)
        for s, h in zip(sem, hsh):
            self.assertGreater(s, h)
            self.assertGreater(s, 0.35)

    def test_corpus_embedder_oov_falls_back_to_hash(self):
        emb = CorpusSemanticEmbedder(["支付接口超时", "订单状态异常"], d=32)
        v = emb("完全无关的 zzqqxx 内容", 32)
        self.assertEqual(len(v), 32)
        self.assertAlmostEqual(sum(x * x for x in v), 1.0, places=6)

    def test_resolve_embedder_modes(self):
        self.assertIs(resolve_embedder("hash"), embed)
        sem = resolve_embedder("semantic", corpus=["支付超时", "订单异常"], d=32)
        self.assertIsInstance(sem, CorpusSemanticEmbedder)
        self.assertIs(resolve_embedder("semantic", corpus=None), embed)
        old = {k: os.environ.pop(k, None) for k in
               ("JEPA_EMBED_API_BASE", "JEPA_EMBED_API_KEY", "JEPA_EMBED_MODEL")}
        try:
            auto = resolve_embedder("env", corpus=["支付超时"], d=32)
            self.assertIsInstance(auto, CorpusSemanticEmbedder)
            os.environ["JEPA_EMBED_API_BASE"] = "http://127.0.0.1:9/v1"
            ext = resolve_embedder("env", corpus=["支付超时"], d=32)
            self.assertIsInstance(ext, OpenAICompatEmbedder)
        finally:
            for k in ("JEPA_EMBED_API_BASE", "JEPA_EMBED_API_KEY", "JEPA_EMBED_MODEL"):
                os.environ.pop(k, None)
                if old[k] is not None:
                    os.environ[k] = old[k]


class TestSemanticManager(unittest.TestCase):
    def test_semantic_manager_dedups_paraphrases(self):
        mgr = JepaContextManager(semantic=True)
        mgr.set_goal("定位支付接口超时；核对数据库查询报错；给出回滚步骤")
        mgr.add("支付接口超时导致订单卡在待付款，需排查数据库查询报错")
        mgr.add("付款接口延迟造成订单停留在待支付，请定位mysql select异常")
        mgr.add("canary发布失败后需要回退到上一个版本")
        geo = mgr.diagnose()
        self.assertEqual(len(mgr.items), 3)
        self.assertGreater(geo.redundancy, 0.0)  # 语义近重复被识别

        res = mgr.pack(budget=3, guarded=False)
        texts = [i.text for i in res.selected]
        self.assertLessEqual(len(texts), 3)
        # 两条同义改写不应同时入选
        has_first = any("待付款" in t for t in texts)
        has_second = any("待支付" in t for t in texts)
        self.assertFalse(has_first and has_second)

    def test_semantic_guard_runs(self):
        guard = ContextGuard(budget=4, semantic=True)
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
        self.assertTrue(any(m["role"] == "system" for m in out))
        self.assertLess(len(out), len(msgs))


class TestSummarize(unittest.TestCase):
    def test_extractive_summary_keeps_goal_sentences(self):
        texts = [
            "好的，我们开始排查。另外注意团队协作与代码规范。",
            "orders 表缺少 (status, created_at) 联合索引，导致慢查询 P99 达到 4.7 秒。",
            "支付回调验签前未按字典序排序，导致 SIGN_INVALID 且订单停留 PAYING。",
            "回滚 payment-gateway 至 v2.8.1，关闭 strict_sign 并观察支付成功率。",
            "部署环境使用 Kubernetes 与消息队列解耦，日志集中采集。",
        ]
        goal = "确认慢查询导致超时；核对签名校验逻辑；给出回滚步骤"
        summary, sents = extractive_summary(texts, goal, max_tokens=120)
        self.assertTrue(summary)
        self.assertGreaterEqual(len(sents), 2)
        joined = " ".join(sents)
        self.assertIn("联合索引", joined)
        self.assertIn("SIGN_INVALID", joined)
        self.assertIn("v2.8.1", joined)

    def test_manager_summarize_preserves_pinned(self):
        mgr = JepaContextManager()
        mgr.set_goal("确认慢查询；核对签名校验；给出回滚步骤")
        mgr.add("系统硬约束：不得重启生产数据库", role="system", pinned=True)
        mgr.add_many([
            "好的，我们开始排查。",
            "orders 表缺少联合索引导致慢查询 P99 4.7 秒。",
            "支付回调验签前未排序导致 SIGN_INVALID。",
            "回滚 payment-gateway 至 v2.8.1 并观察成功率。",
            "部署使用 Kubernetes 与消息队列解耦。",
        ])
        res = mgr.summarize(max_tokens=80)
        self.assertEqual(res["mode"], "extractive")
        self.assertTrue(res["summary"])
        self.assertEqual(len(mgr.items), 2)
        self.assertEqual(mgr.items[0].role, "system")
        self.assertTrue(mgr.items[0].pinned)
        self.assertEqual(mgr.items[1].role, "summary")
        self.assertLess(res["tokens_after"], res["tokens_before"])

    def test_manager_summarize_empty_is_noop(self):
        mgr = JepaContextManager()
        mgr.set_goal("任意")
        mgr.add("固定约束", role="system", pinned=True)
        res = mgr.summarize()
        self.assertEqual(res["mode"], "noop")
        self.assertEqual(len(mgr.items), 1)

    def test_custom_summarizer_injection(self):
        def fake(texts, goal, max_tokens):
            return f"LLM摘要({len(texts)}条): {goal[:6]}"

        try:
            set_summarizer(fake)
            res = summarize_texts(["a b c", "d e f"], "测试目标", max_tokens=50)
            self.assertEqual(res["mode"], "llm")
            self.assertTrue(res["summary"].startswith("LLM摘要(2条)"))
            mgr = JepaContextManager()
            mgr.set_goal("测试目标")
            mgr.add("第一条上下文。第二条上下文。")
            out = mgr.summarize()
            self.assertEqual(out["mode"], "llm")
        finally:
            set_summarizer(None)

    def test_env_summarizer_fallback_on_unreachable(self):
        old = {k: os.environ.get(k) for k in
               ("JEPA_LLM_API_BASE", "JEPA_LLM_API_KEY", "JEPA_LLM_MODEL")}
        try:
            os.environ["JEPA_LLM_API_BASE"] = "http://127.0.0.1:9/v1"
            os.environ["JEPA_LLM_API_KEY"] = "test-key"
            os.environ["JEPA_LLM_MODEL"] = "test-model"
            fn = env_summarizer()
            self.assertIsInstance(fn, OpenAICompatSummarizer)
            res = summarize_texts(
                ["orders 表缺少联合索引导致慢查询 P99 4.7 秒。"],
                "确认慢查询", max_tokens=60,
            )
            self.assertEqual(res["mode"], "extractive")
            self.assertTrue(res["summary"])
        finally:
            for k in ("JEPA_LLM_API_BASE", "JEPA_LLM_API_KEY", "JEPA_LLM_MODEL"):
                os.environ.pop(k, None)
                if old[k] is not None:
                    os.environ[k] = old[k]


class TestSemanticCLI(unittest.TestCase):
    def test_cli_summarize_and_semantic_flags(self):
        from jepa_ctx.cli import main as cli_main
        import io
        from contextlib import redirect_stdout

        with tempfile.TemporaryDirectory() as td:
            items = Path(td) / "items.txt"
            items.write_text(
                "好的，我们开始排查。\n"
                "orders 表缺少联合索引导致慢查询 P99 4.7 秒。\n"
                "支付回调验签前未排序导致 SIGN_INVALID。\n"
                "回滚 payment-gateway 至 v2.8.1 并观察成功率。\n"
                "部署使用 Kubernetes 与消息队列解耦。\n",
                encoding="utf-8",
            )
            buf = io.StringIO()
            with redirect_stdout(buf):
                code = cli_main([
                    "summarize", "--goal", "确认慢查询；核对签名校验；给出回滚步骤",
                    "--items", str(items), "--max-tokens", "80", "--json",
                ])
            self.assertEqual(code, 0)
            self.assertIn('"mode": "extractive"', buf.getvalue())

            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                code2 = cli_main([
                    "pack", "--goal", "确认慢查询；核对签名校验；给出回滚步骤",
                    "--items", str(items), "--budget", "3", "--semantic", "--json",
                ])
            self.assertEqual(code2, 0)
            self.assertIn("selected_ids", buf2.getvalue())


if __name__ == "__main__":
    unittest.main(verbosity=2)
