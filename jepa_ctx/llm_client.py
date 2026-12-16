"""LLM 后端适配器：让 AgentLoop / AutoGuard 直接驱动真实模型。

约定：llm_fn(messages) -> str —— 与 AgentLoop 的循环约定一致，
模型回复按 JSON 工具调用约定（{"tool":..., "args":...}）被解析执行。

    from jepa_ctx import AgentLoop, env_llm
    loop = AgentLoop(llm_fn=env_llm(), autoguard=AutoGuard(), tools={"kb": kb_tool})
    result = loop.run(messages, goal="编写年度总结")

环境变量（OpenAI 兼容端点）：
    JEPA_LLM_API_BASE   如 https://api.openai.com/v1
    JEPA_LLM_API_KEY    密钥
    JEPA_LLM_MODEL      模型名（默认 gpt-4o-mini）
    JEPA_LLM_TIMEOUT    秒（默认 60）
    JEPA_LLM_MAX_TOKENS 单次回复上限（默认 1024）
    JEPA_LLM_RETRIES    失败重试次数（默认 2）
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, List, Optional, Sequence

EnvLLM = Callable[[List[Dict[str, str]]], str]


class LLMError(RuntimeError):
    """LLM 调用失败（网络/HTTP/解析），重试耗尽后抛出。"""


class OpenAICompatLLM:
    """OpenAI 兼容 /chat/completions 适配为 llm_fn(messages) -> str。

    - messages 原样透传（AutoGuard 的投影在此生效）
    - 失败按指数退避重试；重试耗尽抛 LLMError（调用方可捕获回退）
    - 支持 response_format={"type":"json_object"} 环境开关（服务端支持时更稳）
    """

    def __init__(
        self,
        base_url: str,
        api_key: str = "",
        model: str = "gpt-4o-mini",
        timeout: float = 60.0,
        max_tokens: int = 1024,
        retries: int = 2,
        temperature: float = 0.3,
        force_json: bool = False,
        system_prompt: str = "",
    ):
        self.base_url = (base_url or "").rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.max_tokens = max_tokens
        self.retries = max(0, int(retries))
        self.temperature = temperature
        self.force_json = force_json
        self.system_prompt = system_prompt
        self.calls = 0
        self.last_error: Optional[str] = None

    def __call__(self, messages: Sequence[Dict[str, str]]) -> str:
        if not self.base_url:
            raise LLMError("LLM base_url 未配置（JEPA_LLM_API_BASE）")
        msgs = list(messages or [])
        if self.system_prompt and not (msgs and msgs[0].get("role") == "system"):
            msgs = [{"role": "system", "content": self.system_prompt}] + msgs
        body: Dict[str, Any] = {
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "messages": msgs,
        }
        if self.force_json:
            body["response_format"] = {"type": "json_object"}

        last_err = ""
        for attempt in range(self.retries + 1):
            self.calls += 1
            req = urllib.request.Request(
                f"{self.base_url}/chat/completions",
                data=json.dumps(body).encode("utf-8"),
                method="POST",
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.api_key}",
                },
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                msg = (data.get("choices") or [{}])[0].get("message", {})
                text = str(msg.get("content") or "").strip()
                # 原生 function-calling：服务端 tool_calls 归一成 JSON 文本约定
                # （{"tool": name, "args": {...}}），AgentLoop 无需改动即可执行
                tcs = msg.get("tool_calls") or []
                if tcs and not text:
                    merged: Dict[str, Any] = {}
                    for tc in tcs:
                        fn = (tc.get("function") or {})
                        name = str(fn.get("name", "")).strip()
                        if not name:
                            continue
                        try:
                            args = json.loads(fn.get("arguments") or "{}")
                        except ValueError:
                            args = {}
                        if not isinstance(args, dict):
                            args = {}
                        if name in merged and isinstance(merged[name], list):
                            merged[name].append(args)
                        else:
                            merged[name] = args
                    if merged:
                        # 单工具直接扁平；多工具用批量约定 {"tool": "...", "args": {...}} 逐条
                        if len(merged) == 1:
                            name, args = next(iter(merged.items()))
                            text = json.dumps({"tool": name, "args": args},
                                              ensure_ascii=False)
                        else:
                            text = json.dumps(
                                [{"tool": k, "args": v} for k, v in merged.items()],
                                ensure_ascii=False)
                if not text:
                    raise LLMError("响应缺少 choices[0].message.content/tool_calls")
                self.last_error = None
                return text
            except (urllib.error.URLError, TimeoutError, ValueError, KeyError) as exc:
                last_err = f"{type(exc).__name__}: {exc}"
                if attempt < self.retries:
                    time.sleep(min(2 ** attempt, 4))
        self.last_error = last_err
        raise LLMError(f"LLM 调用失败（重试 {self.retries} 次后放弃）：{last_err}")


def env_llm(system_prompt: str = "") -> Optional[EnvLLM]:
    """读 JEPA_LLM_* 环境变量构造 LLM；未配置返回 None。"""
    base = os.environ.get("JEPA_LLM_API_BASE", "").strip()
    if not base:
        return None
    key = os.environ.get("JEPA_LLM_API_KEY", "").strip()
    model = os.environ.get("JEPA_LLM_MODEL", "gpt-4o-mini").strip()
    timeout = float(os.environ.get("JEPA_LLM_TIMEOUT", "60"))
    max_tokens = int(os.environ.get("JEPA_LLM_MAX_TOKENS", "1024"))
    retries = int(os.environ.get("JEPA_LLM_RETRIES", "2"))
    force_json = os.environ.get("JEPA_LLM_FORCE_JSON", "").strip() in ("1", "true", "yes")
    llm = OpenAICompatLLM(
        base_url=base, api_key=key, model=model, timeout=timeout,
        max_tokens=max_tokens, retries=retries, force_json=force_json,
        system_prompt=system_prompt,
    )
    return llm


def scripted_llm(responses: Sequence[str]) -> EnvLLM:
    """按调用次数依次返回预设响应（测试/离线演示用）。"""
    it = iter(responses)

    def _llm(messages: List[Dict[str, str]]) -> str:
        try:
            return next(it)
        except StopIteration:
            return "done"
    return _llm
