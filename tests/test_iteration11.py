"""迭代 11：原生 function-calling 协议（服务端 tool_calls）+ 批量工具调用。"""

import json
import os
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from jepa_ctx.autoguard import AgentLoop, default_parse_tool_call
from jepa_ctx.llm_client import OpenAICompatLLM


class _FakeHandler(BaseHTTPRequestHandler):
    calls = []
    responses = []

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        self.rfile.read(length)
        _FakeHandler.calls.append(1)
        payload = _FakeHandler.responses.pop(0) if _FakeHandler.responses else {
            "choices": [{"message": {"content": "ok"}}]}
        data = json.dumps(payload).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


def _start_server():
    srv = HTTPServer(("127.0.0.1", 0), _FakeHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


class TestBatchToolCalls(unittest.TestCase):
    def test_array_convention(self):
        text = '批量：\n```json\n[{"tool": "a", "args": {"x": 1}}, {"tool": "b", "args": {"y": 2}}]\n```'
        # default_parse_tool_call 仍是单对象；AgentLoop.parse_tool_calls 支持数组
        loop = AgentLoop(llm_fn=lambda m: "done", tools={})
        calls = loop.parse_tool_calls(text)
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0]["tool"], "a")
        self.assertEqual(calls[1]["args"]["y"], 2)

    def test_loop_batch_execution(self):
        def tool_a(x):
            return {"x": x}

        def tool_b(y):
            return {"y": y}

        def llm(msgs):
            last = msgs[-1]["content"]
            if "x" in last and "y" in last:
                return "全部完成"
            batch = json.dumps([
                {"tool": "a", "args": {"x": 1}},
                {"tool": "b", "args": {"y": 2}},
            ], ensure_ascii=False)
            return f"并行调用：{batch}"

        loop = AgentLoop(llm_fn=llm, tools={"a": tool_a, "b": tool_b}, max_steps=3)
        res = loop.run([{"role": "user", "content": "go"}])
        self.assertEqual(res["stopped"], "no_tool_call")
        tr = res["trace"][0]["tool_result"]
        # 批量结果以列表返回
        self.assertIsInstance(tr, list)
        self.assertEqual(tr[0]["result"]["x"], 1)
        self.assertEqual(tr[1]["result"]["y"], 2)


class TestNativeToolCalls(unittest.TestCase):
    def setUp(self):
        _FakeHandler.calls = []
        _FakeHandler.responses = []

    def test_native_tool_calls_single(self):
        srv, base = _start_server()
        _FakeHandler.responses = [{
            "choices": [{
                "message": {
                    "content": "",
                    "tool_calls": [{
                        "id": "call_1",
                        "function": {"name": "echo", "arguments": json.dumps({"v": "hi"})},
                    }],
                },
            }],
        }]
        try:
            llm = OpenAICompatLLM(base_url=base, retries=0)
            out = llm([{"role": "user", "content": "x"}])
            obj = json.loads(out)
            self.assertEqual(obj["tool"], "echo")
            self.assertEqual(obj["args"]["v"], "hi")
        finally:
            srv.shutdown()
            srv.server_close()

    def test_native_tool_calls_batch(self):
        srv, base = _start_server()
        _FakeHandler.responses = [{
            "choices": [{
                "message": {
                    "content": "",
                    "tool_calls": [
                        {"function": {"name": "a", "arguments": json.dumps({"x": 1})}},
                        {"function": {"name": "b", "arguments": json.dumps({"y": 2})}},
                    ],
                },
            }],
        }]
        try:
            llm = OpenAICompatLLM(base_url=base, retries=0)
            out = llm([{"role": "user", "content": "x"}])
            arr = json.loads(out)
            self.assertIsInstance(arr, list)
            self.assertEqual(len(arr), 2)
            self.assertEqual(arr[0]["tool"], "a")
            self.assertEqual(arr[1]["args"]["y"], 2)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_end_to_end_native(self):
        srv, base = _start_server()
        _FakeHandler.responses = [
            {"choices": [{"message": {
                "content": "",
                "tool_calls": [{
                    "function": {"name": "add", "arguments": json.dumps({"a": 2, "b": 3})},
                }],
            }}]},
            {"choices": [{"message": {"content": "完成：和为 5"}}]},
        ]
        os.environ["JEPA_LLM_API_BASE"] = base
        os.environ["JEPA_LLM_API_KEY"] = "k"
        os.environ["JEPA_LLM_MODEL"] = "fake"
        try:
            loop = AgentLoop(tools={"add": lambda a, b: {"sum": a + b}}, max_steps=3)
            res = loop.run([{"role": "user", "content": "compute"}])
            self.assertEqual(res["stopped"], "no_tool_call")
            self.assertEqual(res["trace"][0]["tool_result"]["result"]["sum"], 5)
            self.assertIn("完成", res["final_response"])
        finally:
            srv.shutdown()
            srv.server_close()
            for k in ("JEPA_LLM_API_BASE", "JEPA_LLM_API_KEY", "JEPA_LLM_MODEL"):
                os.environ.pop(k, None)


if __name__ == "__main__":
    unittest.main()
