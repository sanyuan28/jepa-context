"""迭代 9：LLM 后端适配器（OpenAI 兼容）+ AgentLoop 直驱真实模型。"""

import json
import os
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from jepa_ctx.llm_client import OpenAICompatLLM, env_llm, scripted_llm, LLMError
from jepa_ctx.autoguard import AgentLoop


class _FakeHandler(BaseHTTPRequestHandler):
    """记录请求、按脚本返回响应；mode=fail 前 N 次返回 500。"""

    calls = []          # class 级：[(path, headers, body)]
    responses = []      # 依次返回的响应体
    fail_first = 0

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length) or b"{}")
        _FakeHandler.calls.append((self.path, dict(self.headers), body))
        if len(_FakeHandler.calls) <= _FakeHandler.fail_first:
            self.send_response(500)
            self.end_headers()
            self.wfile.write(b'{"error": "boom"}')
            return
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


class TestOpenAICompatLLM(unittest.TestCase):
    def setUp(self):
        _FakeHandler.calls = []
        _FakeHandler.responses = []
        _FakeHandler.fail_first = 0

    def test_request_format_and_response(self):
        srv, base = _start_server()
        _FakeHandler.calls = []
        _FakeHandler.responses = [{"choices": [{"message": {"content": "模型回复"}}]}]
        try:
            llm = OpenAICompatLLM(base_url=base, api_key="k1", model="m1", retries=0)
            out = llm([{"role": "user", "content": "hello"}])
            self.assertEqual(out, "模型回复")
            path, headers, body = _FakeHandler.calls[0]
            self.assertEqual(path, "/chat/completions")
            self.assertEqual(headers["Authorization"], "Bearer k1")
            self.assertEqual(body["model"], "m1")
            self.assertEqual(body["messages"], [{"role": "user", "content": "hello"}])
            self.assertEqual(body["max_tokens"], 1024)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_system_prompt_injection(self):
        srv, base = _start_server()
        _FakeHandler.calls = []
        _FakeHandler.responses = [{"choices": [{"message": {"content": "r"}}]}]
        try:
            llm = OpenAICompatLLM(base_url=base, system_prompt="你是助手", retries=0)
            llm([{"role": "user", "content": "hi"}])
            body = _FakeHandler.calls[0][2]
            self.assertEqual(body["messages"][0], {"role": "system", "content": "你是助手"})
            self.assertEqual(body["messages"][1]["role"], "user")
        finally:
            srv.shutdown()
            srv.server_close()

    def test_retry_then_success(self):
        srv, base = _start_server()
        _FakeHandler.calls = []
        _FakeHandler.fail_first = 1
        _FakeHandler.responses = [{"choices": [{"message": {"content": "重试后成功"}}]}]
        try:
            llm = OpenAICompatLLM(base_url=base, retries=3)
            out = llm([{"role": "user", "content": "x"}])
            self.assertEqual(out, "重试后成功")
            self.assertEqual(len(_FakeHandler.calls), 2)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_error_after_retries(self):
        srv, base = _start_server()
        _FakeHandler.calls = []
        _FakeHandler.fail_first = 99
        try:
            llm = OpenAICompatLLM(base_url=base, retries=1, timeout=1.0)
            with self.assertRaises(LLMError):
                llm([{"role": "user", "content": "x"}])
            self.assertEqual(len(_FakeHandler.calls), 2)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_force_json(self):
        srv, base = _start_server()
        _FakeHandler.calls = []
        _FakeHandler.responses = [{"choices": [{"message": {"content": "{}"}}]}]
        try:
            llm = OpenAICompatLLM(base_url=base, force_json=True, retries=0)
            llm([{"role": "user", "content": "x"}])
            self.assertEqual(_FakeHandler.calls[0][2]["response_format"],
                             {"type": "json_object"})
        finally:
            srv.shutdown()
            srv.server_close()


class TestEnvLLM(unittest.TestCase):
    def test_env_configured(self):
        os.environ["JEPA_LLM_API_BASE"] = "http://example/v1"
        os.environ["JEPA_LLM_API_KEY"] = "envkey"
        os.environ["JEPA_LLM_MODEL"] = "env-model"
        try:
            llm = env_llm()
            self.assertIsNotNone(llm)
            self.assertEqual(llm.base_url, "http://example/v1")
            self.assertEqual(llm.api_key, "envkey")
            self.assertEqual(llm.model, "env-model")
        finally:
            for k in ("JEPA_LLM_API_BASE", "JEPA_LLM_API_KEY", "JEPA_LLM_MODEL"):
                os.environ.pop(k, None)

    def test_env_unset_returns_none(self):
        for k in ("JEPA_LLM_API_BASE", "JEPA_LLM_API_KEY", "JEPA_LLM_MODEL"):
            os.environ.pop(k, None)
        self.assertIsNone(env_llm())


class TestAgentLoopWithLLM(unittest.TestCase):
    def setUp(self):
        _FakeHandler.calls = []
        _FakeHandler.responses = []
        _FakeHandler.fail_first = 0

    def test_loop_with_scripted_llm(self):
        def tool_echo(x):
            return {"v": x}

        def llm(msgs):
            last = msgs[-1]["content"]
            if "v" in last:
                return "完成"
            return '{"tool": "echo", "args": {"x": "hi"}}'

        loop = AgentLoop(llm_fn=llm, autoguard=None, tools={"echo": tool_echo}, max_steps=3)
        res = loop.run([{"role": "user", "content": "go"}])
        self.assertEqual(res["stopped"], "no_tool_call")
        self.assertEqual(res["trace"][0]["tool_result"]["result"]["v"], "hi")

    def test_loop_without_llm_raises(self):
        for k in ("JEPA_LLM_API_BASE", "JEPA_LLM_API_KEY", "JEPA_LLM_MODEL"):
            os.environ.pop(k, None)
        with self.assertRaises(ValueError):
            AgentLoop(tools={})

    def test_loop_env_llm_end_to_end(self):
        srv, base = _start_server()
        _FakeHandler.calls = []
        _FakeHandler.responses = [
            {"choices": [{"message": {"content": '{"tool": "echo", "args": {"x": "real"}}'}}]},
            {"choices": [{"message": {"content": "收尾"}}]},
        ]
        os.environ["JEPA_LLM_API_BASE"] = base
        os.environ["JEPA_LLM_API_KEY"] = "k"
        os.environ["JEPA_LLM_MODEL"] = "fake"
        try:
            loop = AgentLoop(tools={"echo": lambda x: {"v": x}}, max_steps=3)
            res = loop.run([{"role": "user", "content": "go"}])
            self.assertEqual(res["stopped"], "no_tool_call")
            self.assertEqual(res["trace"][0]["tool_result"]["result"]["v"], "real")
            self.assertIn("收尾", res["final_response"])
        finally:
            srv.shutdown()
            srv.server_close()
            for k in ("JEPA_LLM_API_BASE", "JEPA_LLM_API_KEY", "JEPA_LLM_MODEL"):
                os.environ.pop(k, None)


if __name__ == "__main__":
    unittest.main()
