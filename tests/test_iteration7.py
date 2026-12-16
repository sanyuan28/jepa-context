"""迭代 7：AutoGuard / AgentLoop 自动守卫接入 + 知识库缓存失效与文档解析。"""

import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from jepa_ctx.autoguard import AutoGuard, AgentLoop, default_parse_tool_call
from jepa_ctx.kb import KnowledgeBase, parse_document
from jepa_ctx.longtask import LongTaskContext
from jepa_ctx.guard import ContextGuard


BOILER = "微服务架构订单服务通过消息队列与支付服务解耦日志集中采集K8s部署"


def collapsed_msgs():
    return [{"role": "system", "content": "系统指令：保留本条"}] + [
        {"role": "user", "content": BOILER} for _ in range(8)
    ] + [
        {"role": "user", "content": "orders表缺少联合索引导致P99 4.7s超过支付超时阈值"},
        {"role": "user", "content": "支付回调验签前未按字典序排序导致SIGN_INVALID"},
        {"role": "user", "content": "灰度回滚payment-gateway至v2.8.1并观察监控指标"},
        {"role": "user", "content": "确认慢查询导致超时；核对签名校验逻辑；给出回滚步骤；补充监控指标"},
    ]


def fake_llm(responses):
    """构造按调用次数依次返回响应的 LLM 函数。"""
    it = iter(responses)

    def _llm(messages):
        try:
            return next(it)
        except StopIteration:
            return "done"
    return _llm


class TestAutoGuard(unittest.TestCase):
    def test_healthy_untouched(self):
        ag = AutoGuard(budget=6)
        msgs = [
            {"role": "system", "content": "用中文回答"},
            {"role": "user", "content": "订单表缺少联合索引导致慢查询"},
            {"role": "user", "content": "支付回调验签未排序导致SIGN_INVALID"},
        ]
        proj, rep = ag.prepare(msgs, goal="确认慢查询；核对签名校验")
        self.assertFalse(rep.intervened)
        self.assertEqual(proj, msgs)

    def test_single_message_no_false_positive(self):
        # 消息数不高于预算：即便几何判定坍缩也不做破坏性裁剪
        ag = AutoGuard(budget=8)
        msgs = [{"role": "user", "content": "hello"}]
        proj, rep = ag.prepare(msgs)
        self.assertFalse(rep.intervened)
        self.assertEqual(proj, msgs)

    def test_collapse_intervened_and_projection_non_destructive(self):
        ag = AutoGuard(budget=4)
        msgs = collapsed_msgs()
        original = list(msgs)
        proj, rep = ag.prepare(msgs)
        self.assertTrue(rep.intervened)
        self.assertTrue(rep.collapsed)
        self.assertLess(len(proj), len(msgs))
        self.assertTrue(any(m["role"] == "system" for m in proj))
        # 无损投影：原列表不被修改
        self.assertEqual(msgs, original)
        # 干预历史
        self.assertEqual(ag.stats()["intervened"], 1)

    def test_wrap_same_signature(self):
        ag = AutoGuard(budget=4)
        wrapped = ag.wrap(lambda msgs, x=0: f"n={len(msgs)}:{x}")
        out = wrapped(collapsed_msgs(), x=7)
        self.assertTrue(out.startswith("n="))
        self.assertIn(":7", out)

    def test_call_returns_triple(self):
        ag = AutoGuard(budget=4)
        proj, rep, resp = ag.call(fake_llm(["resp"]), collapsed_msgs())
        self.assertEqual(resp, "resp")
        self.assertTrue(rep.intervened)

    def test_bind_long_task_pins_mandatory(self):
        task = LongTaskContext(task_id="it7_bind", root=os.path.join(tempfile.gettempdir(), "jepa-it7"))
        task.set_goal("编写年度总结")
        task.add_requirements_from_text("必须包含全年营收数据; 必须包含下一年度计划; 篇幅不少于3000字")
        ag = AutoGuard().bind_long_task(task)
        proj, rep = ag.prepare([{"role": "user", "content": "开头"}])
        pinned = [m for m in proj if m["role"] == "system"]
        self.assertGreaterEqual(len(pinned), 2)
        self.assertTrue(all("【硬性约束】" in m["content"] for m in pinned))
        self.assertIn("年度总结", ag._bound_goal)


class TestAgentLoop(unittest.TestCase):
    def test_multi_step_tool_call_nested_json(self):
        calls = {
            "add": lambda a, b: {"sum": a + b},
        }
        ag = AutoGuard(budget=4)

        def llm(msgs):
            last = msgs[-1]["content"]
            if "sum" in last:
                return "result computed"
            return '先分析，再调用 {"tool": "add", "args": {"a": 2, "b": 3}}'

        loop = AgentLoop(llm_fn=llm, autoguard=ag, tools=calls, max_steps=5)
        res = loop.run([{"role": "user", "content": "compute"}])
        self.assertEqual(res["stopped"], "no_tool_call")
        self.assertEqual(len(res["trace"]), 2)
        self.assertEqual(res["trace"][0]["tool_call"]["tool"], "add")
        self.assertEqual(res["trace"][0]["tool_result"]["result"]["sum"], 5)
        self.assertIn("result computed", res["final_response"])

    def test_code_block_tool_call(self):
        calls = {"echo": lambda x: {"v": x}}

        def llm(msgs):
            return '调用如下：\n```json\n{"tool": "echo", "args": {"x": "hi"}}\n```'

        loop = AgentLoop(llm_fn=llm, autoguard=AutoGuard(), tools=calls, max_steps=3)
        res = loop.run([{"role": "user", "content": "go"}])
        self.assertEqual(res["trace"][0]["tool_result"]["result"]["v"], "hi")

    def test_unknown_tool_reports_error(self):
        def llm(msgs):
            return '{"tool": "nope", "args": {}}'

        loop = AgentLoop(llm_fn=llm, autoguard=AutoGuard(), tools={}, max_steps=3)
        res = loop.run([{"role": "user", "content": "go"}])
        self.assertFalse(res["trace"][0]["tool_result"]["ok"])
        self.assertIn("unknown tool", res["trace"][0]["tool_result"]["error"])

    def test_tool_exception_does_not_break_loop(self):
        def boom():
            raise ValueError("bad arg")
        def llm(msgs):
            last = msgs[-1]["content"]
            if "error" in last:
                return "recovered"
            return '{"tool": "boom", "args": {}}'
        loop = AgentLoop(llm_fn=llm, autoguard=AutoGuard(),
                         tools={"boom": boom}, max_steps=3)
        res = loop.run([{"role": "user", "content": "go"}])
        self.assertEqual(len(res["trace"]), 2)
        self.assertFalse(res["trace"][0]["tool_result"]["ok"])

    def test_parse_tool_call_nested(self):
        self.assertIsNone(default_parse_tool_call("plain text no tool"))
        got = default_parse_tool_call('先说明 {"tool": "a", "args": {"x": {"y": 1}}} 后文')
        self.assertEqual(got["tool"], "a")
        self.assertEqual(got["args"]["x"]["y"], 1)


class TestKbEnhance(unittest.TestCase):
    def test_embed_switch_invalidates_cache(self):
        kb = KnowledgeBase()
        kb.add_document("数据库设计需要规范化与索引优化", source="a.txt")

        def e1(t, d):
            return [1.0] * d

        def e2(t, d):
            return [0.0, 1.0] + [0.0] * (d - 2)

        kb.set_embed_fn(e1)
        self.assertTrue(kb.search("数据库", top_k=1))
        self.assertGreater(len(kb._vec_cache), 0)
        kb.set_embed_fn(e2)  # 切换后端应失效缓存
        self.assertEqual(len(kb._vec_cache), 0)
        self.assertTrue(kb.search("数据库", top_k=1))
        kb.clear_vec_cache()
        self.assertEqual(len(kb._vec_cache), 0)

    def test_parse_document_txt_md_csv_jsonl(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            txt = p / "a.txt"
            txt.write_text("项目背景\n项目目标：降本增效", encoding="utf-8")
            self.assertIn("项目目标", parse_document(txt))

            md = p / "b.md"
            md.write_text("# 第一章\n正文内容", encoding="utf-8")
            self.assertIn("正文内容", parse_document(md))

            csvp = p / "c.csv"
            csvp.write_text("name,value\n订单,3", encoding="utf-8")
            self.assertIn("订单", parse_document(csvp))

            jl = p / "d.jsonl"
            jl.write_text('{"text": "第一条"}\n{"content": "第二条"}\n', encoding="utf-8")
            txt_out = parse_document(jl)
            self.assertIn("第一条", txt_out)
            self.assertIn("第二条", txt_out)

            # 缺失文件
            with self.assertRaises(FileNotFoundError):
                parse_document(p / "missing.pdf")
            # 不支持的格式
            x = p / "e.xyz"
            x.write_text("x", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                parse_document(x)

    def test_ingest_file_roundtrip(self):
        task = LongTaskContext(task_id="it7_file", root=os.path.join(tempfile.gettempdir(), "jepa-it7"))
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "brief.md"
            p.write_text("# 背景\n这是项目背景材料，讲技术架构。\n# 目标\n这是目标章节，讲性能优化。", encoding="utf-8")
            ids = task.ingest_file(str(p), namespace="reference")
            self.assertTrue(ids)
            hits = task.search_kb("性能优化", namespace="reference", top_k=2)
            self.assertTrue(hits)
        self.assertGreaterEqual(task.kb.stats()["chunks"], 2)


if __name__ == "__main__":
    unittest.main()
