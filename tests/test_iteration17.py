"""迭代 17：流式（SSE）LLM 通道 + 前缀缓存友好的稳定前缀守卫。

覆盖：
- OpenAICompatLLM.stream：增量产出、请求带 stream 标志、tool_calls 增量归一、
  首块前失败可重试、已输出后失败不重试
- AgentLoop 流式：on_delta 回调、结果 streamed 标志、工具调用照旧执行
- AutoGuard.wrap 的 .stream 透传
- prefix_stable：头部字节一致（前缀缓存可命中）、显式 stable_head、token 收益
- MCP guard 的 prefix_stable 参数
"""

import json
import os
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from jepa_ctx.autoguard import AgentLoop, AutoGuard
from jepa_ctx.llm_client import LLMError, OpenAICompatLLM, env_llm
from jepa_ctx.mcp_server import call_tool


class _SSEHandler(BaseHTTPRequestHandler):
    """按 mode 返回 SSE 流；记录请求体。"""

    calls = []
    mode = "text"
    fail_first = 0

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length) or b"{}")
        _SSEHandler.calls.append((self.path, dict(self.headers), body))

        if len(_SSEHandler.calls) <= _SSEHandler.fail_first:
            self.send_response(500)
            self.end_headers()
            self.wfile.write(b'{"error": "boom"}')
            return

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()

        mode = _SSEHandler.mode
        if mode == "tools":
            frames = [
                {"choices": [{"delta": {"tool_calls": [
                    {"index": 0, "function": {"name": "search", "arguments": ""}}]}}]},
                {"choices": [{"delta": {"tool_calls": [
                    {"index": 0, "function": {"arguments": '{"query": '}}]}}]},
                {"choices": [{"delta": {"tool_calls": [
                    {"index": 0, "function": {"arguments": '"慢查询"}'}}]}}]},
            ]
        elif mode == "interrupt":
            frames = []  # 见 _TruncatedHandler：中断场景单独一个 handler
        else:
            frames = [
                {"choices": [{"delta": {"content": "你"}}]},
                {"choices": [{"delta": {"content": "好，"}}]},
                {"choices": [{"delta": {"content": "世界"}}]},
            ]
        for f in frames:
            try:
                self.wfile.write(("data: " + json.dumps(f) + "\n\n").encode("utf-8"))
                self.wfile.flush()
            except (ConnectionResetError, BrokenPipeError):
                return
        try:
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except (ConnectionResetError, BrokenPipeError):
            pass

    def log_message(self, *args):
        pass


def _start(handler):
    srv = HTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


BOILER = "微服务架构订单服务通过消息队列与支付服务解耦日志集中采集K8s部署"


def _collapsed_messages():
    return (
        [{"role": "system", "content": "系统指令：保留本条"}]
        + [{"role": "user", "content": BOILER} for _ in range(8)]
        + [
            {"role": "user", "content": "orders表缺少联合索引导致P99 4.7s超过支付超时阈值"},
            {"role": "user", "content": "支付回调验签前未按字典序排序导致SIGN_INVALID"},
            {"role": "user", "content": "灰度回滚payment-gateway至v2.8.1并观察监控指标"},
            {"role": "user", "content": "确认慢查询导致超时；核对签名校验逻辑；给出回滚步骤；补充监控指标"},
        ]
    )


class TestStreamingLLM(unittest.TestCase):
    def setUp(self):
        _SSEHandler.calls = []
        _SSEHandler.mode = "text"
        _SSEHandler.fail_first = 0

    def test_stream_yields_deltas(self):
        srv, base = _start(_SSEHandler)
        try:
            llm = OpenAICompatLLM(base_url=base, retries=0)
            pieces = list(llm.stream([{"role": "user", "content": "hi"}]))
            self.assertEqual(pieces, ["你", "好，", "世界"])
            self.assertEqual("".join(pieces), "你好，世界")
        finally:
            srv.shutdown()
            srv.server_close()

    def test_stream_request_flags(self):
        srv, base = _start(_SSEHandler)
        try:
            llm = OpenAICompatLLM(base_url=base, api_key="k", model="m", retries=0)
            list(llm.stream([{"role": "user", "content": "hi"}]))
            path, headers, body = _SSEHandler.calls[0]
            self.assertEqual(path, "/chat/completions")
            self.assertTrue(body["stream"])
            self.assertEqual(headers["Accept"], "text/event-stream")
        finally:
            srv.shutdown()
            srv.server_close()

    def test_stream_tool_calls_normalized(self):
        _SSEHandler.mode = "tools"
        srv, base = _start(_SSEHandler)
        try:
            llm = OpenAICompatLLM(base_url=base, retries=0)
            pieces = list(llm.stream([{"role": "user", "content": "hi"}]))
            self.assertEqual(len(pieces), 1)
            obj = json.loads(pieces[0])
            self.assertEqual(obj["tool"], "search")
            self.assertEqual(obj["args"], {"query": "慢查询"})
        finally:
            srv.shutdown()
            srv.server_close()

    def test_call_uses_stream_when_enabled(self):
        srv, base = _start(_SSEHandler)
        try:
            llm = OpenAICompatLLM(base_url=base, retries=0, stream=True)
            self.assertEqual(llm([{"role": "user", "content": "hi"}]), "你好，世界")
            self.assertTrue(_SSEHandler.calls[0][2]["stream"])
        finally:
            srv.shutdown()
            srv.server_close()

    def test_stream_retry_before_output(self):
        _SSEHandler.fail_first = 1
        srv, base = _start(_SSEHandler)
        try:
            llm = OpenAICompatLLM(base_url=base, retries=1)
            self.assertEqual("".join(llm.stream([{"role": "user", "content": "hi"}])), "你好，世界")
            self.assertEqual(len(_SSEHandler.calls), 2)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_stream_no_retry_after_output(self):
        """已吐出增量后连接中断：不重试、不重放，直接抛 LLMError。"""
        import urllib.error
        from unittest import mock

        seen = {"n": 0}

        def fake_chunks(resp):
            seen["n"] += 1
            yield {"choices": [{"delta": {"content": "前半段"}}]}
            raise urllib.error.URLError("connection reset")

        srv, base = _start(_SSEHandler)
        try:
            with mock.patch("jepa_ctx.llm_client._sse_chunks", fake_chunks):
                llm = OpenAICompatLLM(base_url=base, retries=3)
                got = []
                with self.assertRaises(LLMError):
                    for piece in llm.stream([{"role": "user", "content": "hi"}]):
                        got.append(piece)
            self.assertEqual(got, ["前半段"])          # 已吐出的不重放
            self.assertEqual(seen["n"], 1)             # 没有重试
            self.assertTrue(llm.last_error)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_env_llm_stream_flag(self):
        os.environ["JEPA_LLM_API_BASE"] = "http://127.0.0.1:1"
        os.environ["JEPA_LLM_STREAM"] = "1"
        try:
            llm = env_llm()
            self.assertTrue(llm.stream_enabled)
        finally:
            os.environ.pop("JEPA_LLM_API_BASE", None)
            os.environ.pop("JEPA_LLM_STREAM", None)


class _FakeStreamLLM:
    """有 .stream 的假模型：按脚本回复，逐 4 字符切块。"""

    def __init__(self, replies):
        self.replies = list(replies)

    def __call__(self, messages):
        return "".join(self.stream(messages))

    def stream(self, messages):
        text = self.replies.pop(0) if self.replies else "done"
        for i in range(0, len(text), 4):
            yield text[i:i + 4]


class TestAgentLoopStreaming(unittest.TestCase):
    def test_loop_streams_and_executes_tool(self):
        llm = _FakeStreamLLM([
            json.dumps({"tool": "echo", "args": {"x": 1}}),
            "完成",
        ])
        seen = []
        loop = AgentLoop(
            llm_fn=llm, autoguard=AutoGuard(budget=64),
            tools={"echo": lambda x: {"echo": x}},
            stream=True, on_delta=seen.append,
        )
        out = loop.run([{"role": "user", "content": "开始"}])
        self.assertTrue(out["streamed"])
        self.assertEqual(out["final_response"], "完成")
        self.assertEqual(out["trace"][0]["tool_result"], {"ok": True, "result": {"echo": 1}})
        self.assertGreater(len(seen), 1)                      # 增量多次到达
        self.assertEqual("".join(seen), out["trace"][0]["response"] + "完成")

    def test_loop_without_stream_flag_is_plain_call(self):
        llm = _FakeStreamLLM(["完成"])
        loop = AgentLoop(llm_fn=llm, autoguard=AutoGuard(budget=64))
        out = loop.run([{"role": "user", "content": "开始"}])
        self.assertFalse(out["streamed"])
        self.assertEqual(out["final_response"], "完成")

    def test_wrap_preserves_stream(self):
        ag = AutoGuard(budget=64)
        wrapped = ag.wrap(_FakeStreamLLM(["abc"]))
        self.assertTrue(hasattr(wrapped, "stream"))
        pieces = list(wrapped.stream([{"role": "user", "content": "hi"}]))
        self.assertEqual("".join(pieces), "abc")
        self.assertEqual(ag.stats()["calls"], 1)


class TestPrefixStable(unittest.TestCase):
    def test_head_is_byte_identical(self):
        msgs = _collapsed_messages()
        out, report = AutoGuard(budget=4, prefix_stable=True).prepare(msgs)
        self.assertTrue(report.intervened)
        self.assertGreaterEqual(report.prefix_kept, 1)
        self.assertEqual(out[:report.prefix_kept], msgs[:report.prefix_kept])
        self.assertLess(len(out), len(msgs))

    def test_explicit_stable_head(self):
        msgs = _collapsed_messages()
        out, report = AutoGuard(budget=8, prefix_stable=True, stable_head=3).prepare(msgs)
        self.assertEqual(report.prefix_kept, 3)
        self.assertEqual(out[:3], msgs[:3])

    def test_differs_from_default_projection(self):
        msgs = _collapsed_messages()
        stable, _ = AutoGuard(budget=4, prefix_stable=True).prepare(msgs)
        plain, _ = AutoGuard(budget=4).prepare(msgs)
        self.assertNotEqual(stable, plain)
        # 默认模式仍保留 system，但不保证连续头部
        self.assertEqual(plain[0]["role"], "system")

    def test_tokens_reduced_and_stable_across_turns(self):
        msgs = _collapsed_messages()
        ag = AutoGuard(budget=4, prefix_stable=True)
        out1, rep1 = ag.prepare(msgs)
        self.assertLess(rep1.tokens_after, rep1.tokens_before)
        # 下一轮：在原消息后追加一轮问答，头部切点不变 → 前缀仍一致
        msgs2 = msgs + [
            {"role": "assistant", "content": "已定位慢查询"},
            {"role": "user", "content": "继续补充监控指标"},
        ]
        out2, rep2 = ag.prepare(msgs2)
        self.assertEqual(out1[:rep1.prefix_kept], out2[:rep1.prefix_kept])

    def test_no_prefix_kept_when_disabled(self):
        out, report = AutoGuard(budget=4).prepare(_collapsed_messages())
        self.assertEqual(report.prefix_kept, 0)

    def test_report_exposes_prefix_kept(self):
        _, report = AutoGuard(budget=4, prefix_stable=True).prepare(_collapsed_messages())
        self.assertIn("prefix_kept", report.as_dict())


class TestMcpPrefixStable(unittest.TestCase):
    def test_mcp_guard_prefix_stable(self):
        msgs = _collapsed_messages()
        r = call_tool("jepa_context_guard", {
            "messages": msgs, "budget": 4, "prefix_stable": True,
        })
        self.assertFalse(r["isError"])
        out = json.loads(r["content"][0]["text"])
        self.assertTrue(out["report"]["intervened"])
        self.assertGreaterEqual(out["report"]["prefix_kept"], 1)
        self.assertEqual(out["messages"][:out["report"]["prefix_kept"]],
                         msgs[:out["report"]["prefix_kept"]])


if __name__ == "__main__":
    unittest.main()
