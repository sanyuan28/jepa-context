"""迭代 16：FoldGuard —— 压前保护 + 压后回滚，把"该不该压"变成一次裁决。

billion-context 的 compress 由模型驱动：模型说压哪段，代理照做，压缩前没有任何
东西拦住"这块一压就丢硬约束"。本迭代补三段：plan（留一测试找不可压块）、
verify（模拟折叠后视图审计）、decide（allow/protect/rollback/reject）。
"""

import io
import json
import os
import sys
import unittest
import urllib.error
import urllib.request
from contextlib import redirect_stdout

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from jepa_ctx import AuditServer, FoldGuard, plan_fold, verify_fold
from jepa_ctx.cli import main as cli_main
from jepa_ctx.mcp_server import call_tool

REQUIREMENTS = [
    "必须包含市场分析、产品规划、团队配置、实施计划",
    "验收标准：响应时间不超过200ms，并发不少于1000",
    "必须提供ISO9001证书与近三年同类业绩",
]

BLOCKS = [
    {"id": "m1", "text": "市场分析：本省制造业信息化渗透率约 34%，近三年复合增速 11%。"},
    {"id": "m2", "text": "产品规划：一期做数据接入，二期做指标中台，三期做智能预警。"},
    {"id": "m3", "text": "团队配置：项目经理 1 名（PMP），架构师 2 名，实施工程师 5 名。"},
    {"id": "m4", "text": "实施计划：总工期 180 天，分四阶段交付，每阶段 45 天。"},
    {"id": "m5", "text": "性能指标：响应时间不超过200ms，并发不少于1000。"},
    {"id": "m6", "text": "资质材料：持有ISO9001质量管理体系认证，近三年同类业绩 12 项。"},
    {"id": "m7", "text": "报价说明：含税总价 386 万元，含三年运维。"},
    {"id": "m8", "text": "风险预案：关键人离职、数据迁移失败、验收延期三类风险各有应对。"},
]

LOSSY = "已折叠人员与工期相关讨论：按项目规模安排人力，约半年，分阶段推进。"
FAITHFUL = "已折叠：团队配置（项目经理1名、架构师2名、实施工程师5名）与实施计划（180天四阶段）。"


def _post(url, payload):
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


class TestPlanFold(unittest.TestCase):
    def test_must_blocks_protected(self):
        p = plan_fold(REQUIREMENTS, BLOCKS, ["m3", "m4", "m7", "m8"], summary_text=LOSSY)
        self.assertEqual({x.block_id for x in p.protected}, {"m3", "m4"})
        self.assertEqual(p.risk, "reject")
        self.assertFalse(p.allowed)

    def test_protected_records_the_points(self):
        p = plan_fold(REQUIREMENTS, BLOCKS, ["m3", "m4"], summary_text=LOSSY)
        by_id = {x.block_id: x.points for x in p.protected}
        self.assertIn("团队配置", by_id["m3"])
        self.assertIn("实施计划", by_id["m4"])

    def test_protected_block_carries_tokens(self):
        p = plan_fold(REQUIREMENTS, BLOCKS, ["m3"], summary_text="")
        self.assertTrue(all(x.tokens > 0 for x in p.protected))

    def test_compressible_is_the_rest(self):
        p = plan_fold(REQUIREMENTS, BLOCKS, ["m3", "m4", "m7", "m8"], summary_text=LOSSY)
        self.assertEqual(p.compressible, ["m7", "m8"])
        self.assertNotIn("m3", p.compressible)

    def test_safe_when_fold_holds_no_evidence(self):
        p = plan_fold(REQUIREMENTS, BLOCKS, ["m7", "m8"], summary_text="已折叠报价与风险讨论。")
        self.assertEqual(p.risk, "safe")
        self.assertTrue(p.allowed)
        self.assertEqual(p.protected, [])
        self.assertEqual(p.at_risk_points, [])

    def test_risky_when_only_non_must_lost(self):
        reqs = ["系统应覆盖市场分析、产品规划、团队配置"]
        p = plan_fold(reqs, BLOCKS, ["m3"], summary_text=LOSSY)
        self.assertEqual(p.risk, "risky")
        self.assertTrue(p.allowed)
        self.assertIn("团队配置", p.at_risk_points)
        self.assertEqual(p.protected, [])

    def test_tokens_saved_accounts_for_summary(self):
        p = plan_fold(REQUIREMENTS, BLOCKS, ["m7", "m8"], summary_text="已折叠报价与风险讨论。")
        self.assertGreater(p.tokens_saved, 0)
        self.assertEqual(p.tokens_after, p.tokens_before - p.tokens_saved)
        self.assertLess(p.tokens_after, p.tokens_before)

    def test_empty_summary_counts_as_zero_cost(self):
        p = plan_fold(REQUIREMENTS, BLOCKS, ["m7", "m8"], summary_text="")
        self.assertGreater(p.tokens_saved, 0)

    def test_points_total_reported(self):
        p = plan_fold(REQUIREMENTS, BLOCKS, ["m7"])
        self.assertEqual(p.points_total, 9)
        self.assertEqual(p.points_covered, 9)

    def test_unknown_fold_ids_ignored(self):
        p = plan_fold(REQUIREMENTS, BLOCKS, ["nope"])
        self.assertEqual(p.compressible, [])
        self.assertEqual(p.risk, "safe")

    def test_advice_mentions_protection(self):
        p = plan_fold(REQUIREMENTS, BLOCKS, ["m3"], summary_text=LOSSY)
        self.assertIn("must", p.advice)


class TestVerifyFold(unittest.TestCase):
    def test_faithful_summary_stays_healthy(self):
        v = verify_fold(REQUIREMENTS, BLOCKS, ["m3", "m4"], FAITHFUL)
        self.assertEqual(v["verdict"], "healthy")
        self.assertTrue(v["passed"])
        self.assertEqual(v["restore"], [])
        self.assertIsNone(v["next"])

    def test_lossy_summary_degrades(self):
        v = verify_fold(REQUIREMENTS, BLOCKS, ["m3", "m4"], LOSSY)
        self.assertNotEqual(v["verdict"], "healthy")
        self.assertFalse(v["passed"])

    def test_restore_points_to_folded_blocks(self):
        v = verify_fold(REQUIREMENTS, BLOCKS, ["m3", "m4"], LOSSY)
        self.assertIn("m3", v["restore"])
        self.assertIn("m4", v["restore"])
        self.assertEqual(v["next"]["tool"], "decompress")
        self.assertEqual(set(v["next"]["blocks"]), {"m3", "m4"})

    def test_delta_points_negative(self):
        v = verify_fold(REQUIREMENTS, BLOCKS, ["m3", "m4"], LOSSY)
        self.assertLess(v["delta_points"], 0)

    def test_tokens_after_shrinks(self):
        v = verify_fold(REQUIREMENTS, BLOCKS, ["m3", "m4"], LOSSY)
        self.assertLess(v["tokens_after"], v["tokens_before"])
        self.assertGreater(v["tokens_saved"], 0)

    def test_no_restore_falls_back_to_search(self):
        v = verify_fold(["系统应覆盖市场分析、产品规划、团队配置"], BLOCKS, ["m3"], LOSSY)
        self.assertEqual(v["next"]["tool"], "decompress")


class TestFoldGuardDecide(unittest.TestCase):
    def test_decide_allow(self):
        g = FoldGuard(REQUIREMENTS)
        d = g.decide(BLOCKS, ["m7", "m8"], "已折叠报价与风险讨论。")
        self.assertEqual(d["decision"], "allow")
        self.assertGreater(d["tokens_saved"], 0)

    def test_decide_protect(self):
        g = FoldGuard(REQUIREMENTS)
        d = g.decide(BLOCKS, ["m3", "m4", "m7", "m8"], LOSSY)
        self.assertEqual(d["decision"], "protect")
        self.assertEqual(d["compressible"], ["m7", "m8"])
        self.assertEqual({p["block_id"] for p in d["protected"]}, {"m3", "m4"})

    def test_decide_reject_when_everything_protected(self):
        g = FoldGuard(REQUIREMENTS)
        d = g.decide(BLOCKS, ["m3", "m4"], LOSSY)
        self.assertEqual(d["decision"], "reject")
        self.assertNotIn("compressible", d)

    def test_decide_rollback(self):
        g = FoldGuard(["系统应覆盖市场分析、产品规划、团队配置"])
        d = g.decide(BLOCKS, ["m3"], LOSSY)
        self.assertEqual(d["decision"], "rollback")
        self.assertIn("m3", d["restore"])
        self.assertEqual(d["next"]["tool"], "decompress")

    def test_stats_accumulate(self):
        g = FoldGuard(REQUIREMENTS)
        g.plan(BLOCKS, ["m3", "m4"], LOSSY)
        g.decide(BLOCKS, ["m3", "m4"], LOSSY)
        s = g.stats()
        self.assertEqual(s["calls"], 2)
        self.assertEqual(s["protected_blocks"], 4)
        self.assertEqual(s["rollbacks"], 0)

    def test_rollback_counted(self):
        g = FoldGuard(["系统应覆盖市场分析、产品规划、团队配置"])
        g.decide(BLOCKS, ["m3"], LOSSY)
        self.assertEqual(g.stats()["rollbacks"], 1)


class TestFoldHttp(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = AuditServer(port=0).serve()
        cls.base = cls.srv.base_url

    @classmethod
    def tearDownClass(cls):
        cls.srv.stop()

    def _payload(self, **kw):
        base = {
            "requirements": REQUIREMENTS,
            "blocks": BLOCKS,
            "fold_ids": ["m3", "m4", "m7", "m8"],
            "summary_text": LOSSY,
        }
        base.update(kw)
        return base

    def test_plan_endpoint(self):
        code, body = _post(self.base + "/plan", self._payload())
        self.assertEqual(code, 200)
        self.assertTrue(body["ok"])
        self.assertEqual(body["risk"], "reject")
        self.assertEqual({p["block_id"] for p in body["protected"]}, {"m3", "m4"})
        self.assertIn("elapsed_ms", body)

    def test_verify_endpoint(self):
        code, body = _post(self.base + "/verify", self._payload())
        self.assertEqual(code, 200)
        self.assertNotEqual(body["verdict"], "healthy")
        self.assertIn("m3", body["restore"])

    def test_plan_400_missing_fold_ids(self):
        code, body = _post(self.base + "/plan", self._payload(fold_ids=[]))
        self.assertEqual(code, 400)
        self.assertIn("fold_ids", body["error"])

    def test_plan_400_empty_blocks(self):
        code, body = _post(self.base + "/plan", self._payload(blocks=[]))
        self.assertEqual(code, 400)
        self.assertIn("blocks", body["error"])

    def test_plan_400_empty_requirements(self):
        code, body = _post(self.base + "/plan", self._payload(requirements=[]))
        self.assertEqual(code, 400)

    def test_plan_404_unknown(self):
        code, _ = _post(self.base + "/nope", self._payload())
        self.assertEqual(code, 404)


class TestFoldMcpAndCli(unittest.TestCase):
    def test_mcp_plan(self):
        r = call_tool("jepa_context_fold", {
            "action": "plan", "requirements": REQUIREMENTS,
            "blocks": BLOCKS, "fold_ids": ["m3", "m4"], "summary_text": LOSSY,
        })
        self.assertFalse(r["isError"])
        out = json.loads(r["content"][0]["text"])
        self.assertEqual(out["risk"], "reject")

    def test_mcp_decide(self):
        r = call_tool("jepa_context_fold", {
            "action": "decide", "requirements": REQUIREMENTS,
            "blocks": BLOCKS, "fold_ids": ["m3", "m4", "m7", "m8"], "summary_text": LOSSY,
        })
        self.assertFalse(r["isError"])
        out = json.loads(r["content"][0]["text"])
        self.assertEqual(out["decision"], "protect")

    def test_mcp_unknown_action(self):
        r = call_tool("jepa_context_fold", {
            "action": "nope", "requirements": REQUIREMENTS, "blocks": BLOCKS, "fold_ids": ["m3"],
        })
        self.assertTrue(r["isError"])

    def test_cli_fold_plan(self):
        import tempfile
        payload = {
            "requirements": REQUIREMENTS, "blocks": BLOCKS,
            "fold_ids": ["m3", "m4"], "summary_text": LOSSY,
        }
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False)
            path = fh.name
        buf = io.StringIO()
        try:
            with redirect_stdout(buf):
                rc = cli_main(["fold", "--action", "plan", "--payload", path])
        finally:
            os.unlink(path)
        self.assertEqual(rc, 0)
        out = json.loads(buf.getvalue())
        self.assertTrue(out["ok"])
        self.assertEqual(out["risk"], "reject")


if __name__ == "__main__":
    unittest.main()
