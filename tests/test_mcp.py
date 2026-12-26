"""MCP 协议会话测试：真实拉起 stdio server，跑完整 JSON-RPC 握手与工具调用。"""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class MCPSession:
    def __init__(self):
        self.proc = subprocess.Popen(
            [sys.executable, str(ROOT / "run_mcp.py")],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=str(ROOT),
            text=True,
            encoding="utf-8",
        )
        self._id = 0

    def send(self, method, params=None, notify=False):
        self._id += 1
        msg = {"jsonrpc": "2.0", "method": method}
        if not notify:
            msg["id"] = self._id
        if params is not None:
            msg["params"] = params
        self.proc.stdin.write(json.dumps(msg, ensure_ascii=False) + "\n")
        self.proc.stdin.flush()
        if notify:
            return None
        line = self.proc.stdout.readline()
        return json.loads(line)

    def call_tool(self, name, arguments):
        resp = self.send("tools/call", {"name": name, "arguments": arguments})
        return resp["result"], resp

    def close(self):
        try:
            self.proc.stdin.close()
        except Exception:
            pass
        self.proc.terminate()
        self.proc.wait(timeout=5)


GOAL = "确认慢查询导致超时；核对签名校验逻辑；给出回滚步骤与监控指标"
BOILER = "微服务架构订单服务通过消息队列与支付服务解耦日志集中采集K8s部署"
ITEMS = [BOILER] * 12 + [
    "orders表缺少(status,created_at)联合索引导致P99 4.7s超过支付超时阈值",
    "支付回调验签前未按字典序排序导致SIGN_INVALID订单停留PAYING",
    "回滚payment-gateway至v2.8.1关闭strict_sign并观察支付成功率",
]


class TestMCPServer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = MCPSession()

    @classmethod
    def tearDownClass(cls):
        cls.s.close()

    def test_01_initialize(self):
        resp = self.s.send("initialize", {
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": {"name": "test-client", "version": "0.0.1"},
        })
        self.assertEqual(resp["result"]["serverInfo"]["name"], "jepa-context")
        self.assertIn("tools", resp["result"]["capabilities"])

    def test_02_initialized_notification_no_response(self):
        self.s.send("notifications/initialized", notify=True)
        self.assertIsNotNone(self.s.send("ping")["result"])

    def test_03_tools_list(self):
        resp = self.s.send("tools/list")
        names = [t["name"] for t in resp["result"]["tools"]]
        self.assertIn("jepa_context_diagnose", names)
        self.assertIn("jepa_context_pack", names)
        self.assertIn("jepa_context_compact", names)
        self.assertIn("jepa_context_guard", names)
        self.assertIn("jepa_context_summarize", names)
        self.assertIn("jepa_context_task", names)
        self.assertIn("jepa_context_requirement", names)
        self.assertIn("jepa_context_outline", names)
        self.assertIn("jepa_context_section_pack", names)
        self.assertIn("jepa_context_expand", names)
        self.assertIn("jepa_context_fact", names)
        self.assertIn("jepa_context_review", names)
        self.assertIn("jepa_context_kb", names)
        self.assertIn("jepa_context_agent", names)
        self.assertIn("jepa_context_audit", names)
        self.assertIn("jepa_context_fold", names)
        self.assertEqual(len(names), 19)
        for t in resp["result"]["tools"]:
            self.assertEqual(t["inputSchema"]["type"], "object")

    def test_04_stateless_diagnose_detects_collapse(self):
        res, _ = self.s.call_tool("jepa_context_diagnose", {"goal": GOAL, "items": ITEMS})
        self.assertFalse(res["isError"])
        geo = json.loads(res["content"][0]["text"])
        self.assertTrue(geo["collapsed"])
        self.assertLess(geo["sigma"], 0)

    def test_05_stateless_pack_restores_supply(self):
        res, _ = self.s.call_tool("jepa_context_pack", {"goal": GOAL, "items": ITEMS, "budget": 6})
        self.assertFalse(res["isError"])
        out = json.loads(res["content"][0]["text"])
        self.assertGreater(len(out["selected"]), 0)
        self.assertLessEqual(len(out["selected"]), 6)
        self.assertGreater(out["after"]["sigma"], out["before"]["sigma"])
        self.assertIn("PACKED CONTEXT", out["rendered"])
        texts = [s["text"] for s in out["selected"]]
        self.assertEqual(len(texts), len(set(texts)))

    def test_06_session_flow(self):
        self.s.call_tool("jepa_context_reset", {"session_id": "t1"})
        self.s.call_tool("jepa_context_set_goal", {"session_id": "t1", "goal": GOAL})
        add = self.s.call_tool("jepa_context_add", {
            "session_id": "t1", "items": ITEMS, "role": "retrieved"})[0]
        self.assertEqual(json.loads(add["content"][0]["text"])["total"], len(ITEMS))
        diag = self.s.call_tool("jepa_context_diagnose", {"session_id": "t1"})[0]
        self.assertTrue(json.loads(diag["content"][0]["text"])["collapsed"])
        pack = self.s.call_tool("jepa_context_pack", {"session_id": "t1", "budget": 6})[0]
        out = json.loads(pack["content"][0]["text"])
        self.assertGreater(out["after"]["sigma"], out["before"]["sigma"])

    def test_07_unknown_tool_is_error(self):
        res, _ = self.s.call_tool("no_such_tool", {})
        self.assertTrue(res["isError"])

    def test_08_guard_tool(self):
        msgs = [{"role": "system", "content": "系统指令：保留本条"}] + [
            {"role": "user", "content": BOILER} for _ in range(8)
        ] + [
            {"role": "user", "content": "orders表缺少联合索引导致P99 4.7s超过支付超时阈值"},
            {"role": "user", "content": "支付回调验签前未按字典序排序导致SIGN_INVALID"},
            {"role": "user", "content": "灰度回滚payment-gateway至v2.8.1并观察监控指标"},
            {"role": "user", "content": "确认慢查询导致超时；核对签名校验逻辑；给出回滚步骤；补充监控指标"},
        ]
        res, _ = self.s.call_tool("jepa_context_guard", {"messages": msgs, "budget": 4})
        self.assertFalse(res["isError"])
        out = json.loads(res["content"][0]["text"])
        self.assertTrue(out["report"]["intervened"])
        self.assertLess(len(out["messages"]), len(msgs))
        self.assertTrue(any(m["role"] == "system" for m in out["messages"]))

    def test_09_summarize_tool(self):
        items = ITEMS + ["支付失败排查：先确认慢查询，再核对签名校验，最后给出回滚步骤。"]
        res, _ = self.s.call_tool("jepa_context_summarize", {
            "goal": GOAL, "items": items, "max_tokens": 120})
        self.assertFalse(res["isError"])
        out = json.loads(res["content"][0]["text"])
        self.assertEqual(out["mode"], "extractive")
        self.assertTrue(out["summary"])
        self.assertLessEqual(out["tokens_after"], out["tokens_before"])
        self.assertTrue(out["sentences"])

    def test_10_semantic_pack_tool(self):
        res, _ = self.s.call_tool("jepa_context_pack", {
            "goal": GOAL, "items": ITEMS, "budget": 6, "semantic": True})
        self.assertFalse(res["isError"])
        out = json.loads(res["content"][0]["text"])
        self.assertGreater(len(out["selected"]), 0)
        self.assertLessEqual(len(out["selected"]), 6)

    def test_11_longtask_flow(self):
        def call(name, args):
            res, _ = self.s.call_tool(name, args)
            self.assertFalse(res["isError"], res)
            return json.loads(res["content"][0]["text"])

        with tempfile.TemporaryDirectory() as td:
            base = {"task_id": "mcp-bid", "root": td}
            st = call("jepa_context_task", {**base, "action": "open", "goal": "编写技术方案"})
            self.assertEqual(st["task_id"], "mcp-bid")

            reqs = call("jepa_context_requirement", {
                **base, "action": "from_text",
                "text": "1. 投标文件必须密封递交，否则按废标处理。\n"
                        "2. 技术方案评分：总体架构设计合理得 10 分。\n"
                        "3. 投标人具备 ISO9001 认证证书。",
            })
            self.assertEqual(reqs["added"], 3)
            req_list = call("jepa_context_requirement", {**base, "action": "list"})
            scoring = next(r for r in req_list["requirements"] if r["type"] == "criterion")
            mandatory = next(r for r in req_list["requirements"] if r["type"] == "must")

            outline = call("jepa_context_outline", {
                **base, "action": "set_markdown",
                "markdown": "# 技术方案\n## 总体架构\n# 商务响应",
            })
            sec_ids = [s["id"] for s in outline["sections"]]
            assign = call("jepa_context_outline", {
                **base, "action": "assign", "section_id": sec_ids[1],
                "req_ids": [scoring["id"]],
            })
            self.assertTrue(assign["ok"])
            alloc = call("jepa_context_outline", {**base, "action": "allocate", "total_tokens": 30000})
            self.assertEqual(len(alloc["allocation"]), 3)

            call("jepa_context_task", {
                **base, "action": "add_items",
                "items": ["ISO9001 认证证书（编号 12345）"], "role": "qualification", "shared": True,
            })
            call("jepa_context_task", {
                **base, "action": "add_items",
                "items": ["技术方案：总体架构设计合理，得 10 分，采用微服务分层架构"],
                "section": sec_ids[1],
            })
            call("jepa_context_task", {
                **base, "action": "add_items",
                "items": ["商务响应：投标文件密封递交，正本一份副本四份"],
                "section": sec_ids[2],
            })

            pack = call("jepa_context_section_pack", {
                **base, "section_id": sec_ids[1], "budget": 6,
            })
            sel_ids = {s["id"] for s in pack["selected"]}
            self.assertIn(f"req-{mandatory['id']}", sel_ids)
            self.assertIn("ISO9001 认证证书（编号 12345）", [s["text"] for s in pack["selected"]])
            self.assertIn("PACKED CONTEXT", pack["rendered"])

            summ = call("jepa_context_task", {
                **base, "action": "summarize", "section": sec_ids[1], "max_tokens": 60,
            })
            self.assertEqual(summ["mode"], "extractive")
            exp = call("jepa_context_expand", {**base, "summary_id": summ["summary_id"]})
            self.assertTrue(exp["ok"])
            self.assertEqual(len(exp["restored_ids"]), len(summ["source_ids"]))

            call("jepa_context_fact", {**base, "action": "add", "entity": "项目",
                                       "attribute": "工期", "value": "90天"})
            call("jepa_context_fact", {**base, "action": "add", "entity": "项目",
                                       "attribute": "工期", "value": "120天"})
            conf = call("jepa_context_fact", {**base, "action": "conflicts"})
            self.assertEqual(len(conf["conflicts"]), 1)
            resolved = call("jepa_context_fact", {
                **base, "action": "resolve", "entity": "项目", "attribute": "工期",
                "fact_id": conf["conflicts"][0]["variants"][1]["fact_id"],
            })
            self.assertTrue(resolved["ok"])

            kb = call("jepa_context_kb", {
                **base, "action": "ingest", "namespace": "qualification",
                "source": "cert.md", "text": "# 资质\n公司具备 ISO9001 认证证书。",
            })
            self.assertGreaterEqual(len(kb["ids"]), 1)
            hits = call("jepa_context_kb", {
                **base, "action": "search", "namespace": "qualification",
                "query": "ISO9001 认证", "top_k": 3,
            })
            self.assertTrue(hits["hits"])

            rev = call("jepa_context_review", {**base, "scoring_threshold": 0.8})
            self.assertIn("passed", rev)
            self.assertIn("gaps", rev)
            ck = call("jepa_context_task", {**base, "action": "checkpoint", "name": "cp1"})
            self.assertEqual(ck["name"], "cp1")
            tasks = call("jepa_context_task", {"root": td, "action": "list"})
            self.assertTrue(any(t["task_id"] == "mcp-bid" for t in tasks["tasks"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
