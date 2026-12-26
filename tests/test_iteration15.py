"""迭代 15：ACPAudit —— 把覆盖几何暴露为压缩代理可调用的审计服务。

对应 billion-context 一类"传输层压缩代理"的缺口：它们衡量压得省不省
（前缀缓存命中率、净 token 收益），不衡量压得对不对。本迭代提供一个
无状态 HTTP 审计接口，压缩前后各调一次即可拿到检点级覆盖与回滚定位。
"""

import io
import json
import os
import sys
import threading
import unittest
import urllib.error
import urllib.request
from contextlib import redirect_stdout

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from jepa_ctx import AuditServer, audit_context, split_requirement
from jepa_ctx.audit_api import clear_embed_cache
from jepa_ctx.cli import main as cli_main


def _post(url, payload, raw=False):
    data = payload if raw else json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def _get(url):
    try:
        with urllib.request.urlopen(url) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def _healthy_payload():
    return {
        "requirements": ["必须包含市场分析、产品规划、团队配置"],
        "items": [
            {"id": "m1", "text": "方案含市场分析、产品规划与团队配置三章。"},
        ],
        "archived": [],
    }


class TestAuditContext(unittest.TestCase):
    def test_healthy_when_all_points_covered(self):
        out = audit_context(_healthy_payload())
        self.assertEqual(out["verdict"], "healthy")
        self.assertTrue(out["passed"])
        self.assertEqual(out["gaps"], [])
        self.assertGreater(out["points_total"], 0)
        self.assertEqual(out["points_covered"], out["points_total"])
        self.assertAlmostEqual(out["points_coverage"], 1.0, places=3)

    def test_critical_when_must_missing(self):
        out = audit_context({
            "requirements": ["必须包含市场分析、产品规划、团队配置"],
            "items": [{"id": "m1", "text": "与要求完全无关的一段闲聊内容。"}],
        })
        self.assertEqual(out["verdict"], "critical")
        self.assertFalse(out["passed"])
        self.assertTrue(out["must_missing"])
        self.assertIn("decompress", out["advice"])

    def test_degraded_when_coverage_drops(self):
        out = audit_context({
            "requirements": ["系统应覆盖市场分析、产品规划、团队配置"],
            "items": [{"id": "m1", "text": "系统含市场分析与产品规划两章。"}],
        })
        self.assertEqual(out["verdict"], "degraded")
        self.assertFalse(out["passed"])
        self.assertLess(out["points_coverage"], 0.8)
        self.assertTrue(any("团队配置" in p for g in out["gaps"] for p in g["missing_points"]))

    def test_restore_points_to_archived_block(self):
        out = audit_context({
            "requirements": ["系统应覆盖市场分析、产品规划、团队配置"],
            "items": [{"id": "m1", "text": "系统含市场分析与产品规划两章。"}],
            "archived": [
                {"id": "b1", "text": "关于办公环境的补充说明，与主题无关。"},
                {"id": "b2", "text": "团队配置章节：项目经理一名，实施工程师三名。"},
            ],
        })
        ids = [r["archived_id"] for r in out["restore"]]
        self.assertIn("b2", ids)
        self.assertNotIn("b1", ids)
        self.assertEqual(out["restore"][0]["archived_id"], "b2")

    def test_restore_empty_without_archived(self):
        out = audit_context({
            "requirements": ["系统应覆盖市场分析、产品规划、团队配置"],
            "items": [{"id": "m1", "text": "只有市场分析。"}],
        })
        self.assertEqual(out["restore"], [])

    def test_requirements_as_text_autosplit(self):
        out = audit_context({
            "requirements": "必须包含市场分析、产品规划、团队配置。",
            "items": [{"id": "m1", "text": "方案含市场分析、产品规划与团队配置。"}],
        })
        self.assertEqual(out["verdict"], "healthy")
        self.assertEqual(len(out["requirements"]), 1)

    def test_baseline_delta(self):
        base = audit_context(_healthy_payload())
        degraded = audit_context({
            "requirements": ["必须包含市场分析、产品规划、团队配置"],
            "items": [{"id": "m1", "text": "方案含市场分析、产品规划。"}],
            "baseline": {"points_total": base["points_total"],
                         "points_covered": base["points_covered"]},
        })
        self.assertEqual(degraded["delta_points"], -1)

    def test_compressed_flag_counted(self):
        out = audit_context({
            "requirements": ["必须包含市场分析、产品规划、团队配置"],
            "items": [
                {"id": "m1", "text": "方案含市场分析、产品规划与团队配置。", "compressed": True},
            ],
        })
        self.assertEqual(out["blocks"]["compressed"], 1)
        self.assertEqual(out["blocks"]["visible"], 1)

    def test_semantic_mode_matches_hash_mode(self):
        clear_embed_cache()
        out = audit_context({**_healthy_payload(), "semantic": True})
        self.assertEqual(out["verdict"], "healthy")

    def test_empty_requirements_rejected(self):
        with self.assertRaises(ValueError):
            audit_context({"requirements": [], "items": []})
        with self.assertRaises(ValueError):
            audit_context({"items": []})

    def test_blank_requirements_rejected(self):
        with self.assertRaises(ValueError):
            audit_context({"requirements": "   \n\t ", "items": []})

    def test_items_as_plain_strings(self):
        out = audit_context({
            "requirements": ["必须包含市场分析"],
            "items": ["方案含市场分析。"],
        })
        self.assertEqual(out["verdict"], "healthy")
        self.assertEqual(out["blocks"]["visible"], 1)

    def test_elapsed_ms_present(self):
        out = audit_context(_healthy_payload())
        self.assertGreaterEqual(out["elapsed_ms"], 0.0)


class TestAuditServer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = AuditServer(port=0).serve()
        cls.base = cls.srv.base_url

    @classmethod
    def tearDownClass(cls):
        cls.srv.stop()

    def test_health(self):
        code, body = _get(self.base + "/health")
        self.assertEqual(code, 200)
        self.assertTrue(body["ok"])
        self.assertEqual(body["service"], "jepa-context-audit")

    def test_audit_roundtrip(self):
        code, body = _post(self.base + "/audit", _healthy_payload())
        self.assertEqual(code, 200)
        self.assertTrue(body["ok"])
        self.assertEqual(body["verdict"], "healthy")

    def test_audit_degraded_roundtrip(self):
        code, body = _post(self.base + "/audit", {
            "requirements": ["系统应覆盖市场分析、产品规划、团队配置"],
            "items": [{"id": "m1", "text": "系统含市场分析与产品规划。"}],
            "archived": [{"id": "b2", "text": "团队配置：项目经理一名。"}],
        })
        self.assertEqual(code, 200)
        self.assertEqual(body["verdict"], "degraded")
        self.assertEqual(body["restore"][0]["archived_id"], "b2")

    def test_400_on_empty_requirements(self):
        code, body = _post(self.base + "/audit", {"requirements": [], "items": []})
        self.assertEqual(code, 400)
        self.assertFalse(body["ok"])
        self.assertIn("requirements", body["error"])

    def test_400_on_bad_json(self):
        code, body = _post(self.base + "/audit", b"{not json", raw=True)
        self.assertEqual(code, 400)
        self.assertIn("JSON", body["error"])

    def test_404_on_unknown_path(self):
        code, body = _post(self.base + "/nope", _healthy_payload())
        self.assertEqual(code, 404)
        code, body = _get(self.base + "/nope")
        self.assertEqual(code, 404)

    def test_concurrent_requests(self):
        results = []

        def worker():
            code, body = _post(self.base + "/audit", _healthy_payload())
            results.append((code, body.get("verdict")))

        threads = [threading.Thread(target=worker) for _ in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(len(results), 6)
        self.assertTrue(all(c == 200 and v == "healthy" for c, v in results))


class TestEnumQuantifier(unittest.TestCase):
    def test_chinese_quantifier_stripped(self):
        keys = [c.key for c in split_requirement("方案须覆盖市场、产品、团队三个方面", "r1")]
        self.assertEqual(keys, ["市场", "产品", "团队"])

    def test_arabic_quantifier_stripped(self):
        keys = [c.key for c in split_requirement("内容包含资质、业绩、人员3个部分", "r1")]
        self.assertEqual(keys, ["资质", "业绩", "人员"])

    def test_plain_enum_unchanged(self):
        keys = [c.key for c in split_requirement("包含市场分析、产品规划、团队配置", "r1")]
        self.assertEqual(keys, ["市场分析", "产品规划", "团队配置"])


class TestAuditCli(unittest.TestCase):
    def test_cli_audit_from_file(self):
        import tempfile
        payload = _healthy_payload()
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False)
            path = fh.name
        buf = io.StringIO()
        try:
            with redirect_stdout(buf):
                rc = cli_main(["audit", "--payload", path])
        finally:
            os.unlink(path)
        self.assertEqual(rc, 0)
        out = json.loads(buf.getvalue())
        self.assertTrue(out["ok"])
        self.assertEqual(out["verdict"], "healthy")


if __name__ == "__main__":
    unittest.main()
