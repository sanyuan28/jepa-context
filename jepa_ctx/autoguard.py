"""AutoGuard / AgentLoop：把 ContextGuard 挂进真实 Agent 的每轮 LLM 调用链。

让 JEPA 坍缩干预从"一次性诊断"变成"每轮自动发生"的工具：

    from jepa_ctx import AutoGuard, AgentLoop

    # 1) 包装任意 LLM 函数：同签名，但每轮调用前先做坍缩干预
    ag = AutoGuard(budget=8, semantic=False)
    llm = ag.wrap(my_llm)                 # my_llm(messages) -> str
    reply = llm(messages)                 # 自动干预，ag.last_report 记录本轮

    # 2) 结合长任务：把硬性约束与目标注入为 pinned，永不丢
    ag.bind_long_task(task)               # task: LongTaskContext
    reply = ag.call(my_llm, messages)     # (proj, report, response)

    # 3) 最小可运行 Agent 循环（JSON 工具调用约定，可插拔解析器）
    loop = AgentLoop(llm_fn=my_llm, autoguard=ag, tools={"kb": kb_tool})
    result = loop.run(messages, goal="...")

关键语义——无损投影：
    guard.prepare() 返回的是 messages 的"投影"（坍缩时重排后的视图），
    只用于这一轮喂给 LLM；调用方持有的真实 messages 列表不做破坏性修改，
    LLM 的回复与工具结果追加到真实轨迹上。因此 guard 不改变 Agent 历史，
    只改变"每轮模型实际看到什么"，这是把坍缩干预挂进循环的可靠方式。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .guard import ContextGuard, GuardReport, _normalize
from .tokens import estimate_items_tokens

# 工具调用约定的默认解析：```json {...}``` 代码块，或裸 {"tool":...,"args":...} 对象
_JSON_BLOCK = re.compile(r"```json\s*(.*?)```", re.S)


def _balanced_json_objects(text: str) -> List[str]:
    """括号配平提取文本中的 JSON 对象候选子串（支持嵌套）。"""
    out: List[str] = []
    depth = 0
    start = -1
    in_str = False
    esc = False
    for i, ch in enumerate(text):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            if depth > 0:
                depth -= 1
                if depth == 0 and start >= 0:
                    out.append(text[start:i + 1])
                    start = -1
    return out


def _balanced_json_arrays(text: str) -> List[str]:
    """括号配平提取文本中的 JSON 数组候选子串（支持嵌套对象）。"""
    out: List[str] = []
    depth = 0
    start = -1
    in_str = False
    esc = False
    for i, ch in enumerate(text):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "[":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "]":
            if depth > 0:
                depth -= 1
                if depth == 0 and start >= 0:
                    out.append(text[start:i + 1])
                    start = -1
    return out


def default_parse_tool_call(text: str) -> Optional[Dict[str, Any]]:
    """从 LLM 文本回复中提取一次工具调用。

    约定：```json {"tool": "name", "args": {...}} ``` 代码块，或行内 JSON 对象
    （可嵌套）。找不到返回 None（视为普通文本回复，循环据此终止）。
    """
    if not text:
        return None
    m = _JSON_BLOCK.search(text)
    if m:
        try:
            obj = json.loads(m.group(1))
            if isinstance(obj, dict) and "tool" in obj:
                return obj
        except (ValueError, TypeError):
            pass
    for cand in _balanced_json_objects(text):
        try:
            obj = json.loads(cand)
        except (ValueError, TypeError):
            continue
        if isinstance(obj, dict) and "tool" in obj:
            return obj
    return None


@dataclass
class LoopStep:
    """AgentLoop 中一轮的记录。"""
    step: int
    messages_before: int
    tokens_before: int
    intervened: bool
    response: str
    tool_call: Optional[Dict[str, Any]] = None
    tool_result: Optional[Dict[str, Any]] = None

    def as_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "step": self.step,
            "messages_before": self.messages_before,
            "tokens_before": self.tokens_before,
            "intervened": self.intervened,
            "response": self.response,
        }
        if self.tool_call is not None:
            d["tool_call"] = self.tool_call
        if self.tool_result is not None:
            d["tool_result"] = self.tool_result
        return d


class AutoGuard:
    """把 ContextGuard 包装成可挂进调用链的守卫。

    wrap(llm_fn) 返回一个同签名函数 (messages, **kw) -> str：
        每轮调用前先 prepare，健康放行、坍缩干预，并记录 last_report。
    call(llm_fn, messages, **kw) -> (proj_messages, report, response)：
        显式一步版本，便于在自定义循环里手动取投影。
    """

    def __init__(
        self,
        budget: int = 8,
        max_tokens: Optional[int] = None,
        d: int = 64,
        dup_threshold: float = 0.92,
        auto_aspects: bool = True,
        semantic: bool = False,
        guard: Optional[ContextGuard] = None,
        prefix_stable: bool = False,
        stable_head: Optional[int] = None,
    ):
        self.guard = guard or ContextGuard(
            budget=budget,
            max_tokens=max_tokens,
            d=d,
            dup_threshold=dup_threshold,
            auto_aspects=auto_aspects,
            semantic=semantic,
            prefix_stable=prefix_stable,
            stable_head=stable_head,
        )
        self.budget = budget
        self.max_tokens = max_tokens
        self.semantic = semantic
        self.prefix_stable = prefix_stable
        # 长任务桥接状态
        self._task = None
        self._bound_goal: str = ""
        self._bound_pinned: List[Dict[str, str]] = []
        # 干预历史：每轮调用一次，保留最近 200 条
        self.history: List[Dict[str, Any]] = []
        self.last_report: Optional[GuardReport] = None

    # ------------------------------------------------------------------ #
    # 长任务桥接
    # ------------------------------------------------------------------ #
    def bind_long_task(self, task, goal: str = "") -> "AutoGuard":
        """绑定 LongTaskContext：硬性约束与目标自动成为 pinned。

        - 所有 mandatory（must）要求文本以 role=system 前缀注入，打包永不丢；
        - goal 取显式传入、task 的 goal、或要求台账的文本摘要。
        """
        self._task = task
        goal = goal or getattr(getattr(task, "mgr", None), "goal", "") or ""
        if not goal:
            ledger_texts = []
            try:
                ledger_texts = [r.text for r in task.ledger.requirements]
            except Exception:
                ledger_texts = []
            goal = "；".join(ledger_texts[:5]) if ledger_texts else "长任务"
        self._bound_goal = goal
        self._bound_pinned = []
        try:
            for r in task.ledger.mandatory():
                self._bound_pinned.append({
                    "role": "system",
                    "content": f"【硬性约束】{r.text}",
                })
        except Exception:
            self._bound_pinned = []
        return self

    # ------------------------------------------------------------------ #
    # 核心：prepare 投影
    # ------------------------------------------------------------------ #
    def prepare(
        self,
        messages: Sequence,
        goal: Optional[str] = None,
        budget: Optional[int] = None,
        max_tokens: Optional[int] = None,
    ) -> Tuple[List[Dict[str, str]], GuardReport]:
        """对 messages 做一轮坍缩检查；返回 (投影列表, 报告)。

        投影 = [bound pinned 前缀] + guard.prepare(messages) 的结果。
        前缀只在投影里出现，不写回调用方列表。
        """
        msgs = _normalize(messages)
        if self._bound_pinned:
            # 前缀 + 原列表；若原列表首条已是对应硬性约束，跳过重复
            existing = {m.get("content") for m in msgs if m.get("role") == "system"}
            prefixed = [m for m in self._bound_pinned if m["content"] not in existing]
            msgs = prefixed + msgs
        eff_goal = goal if goal is not None else (self._bound_goal or None)
        proj, report = self.guard.prepare(
            msgs, goal=eff_goal,
            budget=budget if budget is not None else self.budget,
            max_tokens=max_tokens if max_tokens is not None else self.max_tokens,
        )
        self.last_report = report
        self.history.append({
            "intervened": report.intervened,
            "collapsed": report.collapsed,
            "tokens_before": report.tokens_before,
            "tokens_after": report.tokens_after,
            "selected_count": report.selected_count,
            "dropped_count": report.dropped_count,
        })
        if len(self.history) > 200:
            self.history = self.history[-200:]
        return proj, report

    # ------------------------------------------------------------------ #
    # 一步式 call
    # ------------------------------------------------------------------ #
    def call(
        self,
        llm_fn: Callable[[List[Dict[str, str]]], str],
        messages: Sequence,
        goal: Optional[str] = None,
        budget: Optional[int] = None,
        max_tokens: Optional[int] = None,
    ) -> Tuple[List[Dict[str, str]], GuardReport, str]:
        proj, report = self.prepare(
            messages, goal=goal, budget=budget, max_tokens=max_tokens)
        response = llm_fn(proj)
        return proj, report, response

    # ------------------------------------------------------------------ #
    # 包装器
    # ------------------------------------------------------------------ #
    def wrap(self, llm_fn: Callable[[List[Dict[str, str]], Any], Any]):
        """返回同签名函数：每轮先做坍缩干预，再调用原 LLM。

        包装后的函数签名与 llm_fn 相同：f(messages, *args, **kw)。
        若调用方以关键字传入 goal/budget/max_tokens，会被守卫消费。
        """
        def _wrapped(messages, *args, **kw):
            goal = kw.pop("goal", None)
            budget = kw.pop("budget", None)
            max_tokens = kw.pop("max_tokens", None)
            proj, _ = self.prepare(
                messages, goal=goal, budget=budget, max_tokens=max_tokens)
            return llm_fn(proj, *args, **kw)
        _wrapped.__name__ = getattr(llm_fn, "__name__", "wrapped_llm")
        _wrapped.__doc__ = getattr(llm_fn, "__doc__", None)

        # 流式透传：底层有 .stream 时，包装后的函数同样可流式消费
        if hasattr(llm_fn, "stream"):
            def _wrapped_stream(messages, *args, **kw):
                goal = kw.pop("goal", None)
                budget = kw.pop("budget", None)
                max_tokens = kw.pop("max_tokens", None)
                proj, _ = self.prepare(
                    messages, goal=goal, budget=budget, max_tokens=max_tokens)
                return llm_fn.stream(proj, *args, **kw)
            _wrapped.stream = _wrapped_stream
        return _wrapped

    def stats(self) -> Dict[str, Any]:
        """干预统计。"""
        n = len(self.history)
        intervened = sum(1 for h in self.history if h["intervened"])
        return {
            "calls": n,
            "intervened": intervened,
            "rate": round(intervened / n, 4) if n else 0.0,
            "tokens_saved": sum(
                max(0, h["tokens_before"] - h["tokens_after"]) for h in self.history),
            "dropped": sum(h["dropped_count"] for h in self.history),
        }


class AgentLoop:
    """最小可运行 Agent 循环，每轮模型调用前自动触发 JEPA 守卫。

    llm_fn 可省略：省略时读 JEPA_LLM_API_BASE/KEY/MODEL 环境变量
    （OpenAI 兼容端点，jepa_ctx.llm_client.OpenAICompatLLM）。

    约定：
        llm_fn(messages) -> str            # 纯文本回复
        parse_tool_call(text) -> Optional[{"tool","args"}]   # 可插拔
        tools = {"name": callable(**args) -> dict}           # 工具注册表

    循环体：
        1) autoguard.prepare(messages) -> 投影
        2) response = llm_fn(投影)
        3) 追加 response；若 parse_tool_call 命中 -> 执行工具 -> 结果作为
           user 消息追加；否则终止。
    """

    def __init__(
        self,
        llm_fn: Optional[Callable[[List[Dict[str, str]]], str]] = None,
        autoguard: Optional[AutoGuard] = None,
        tools: Optional[Dict[str, Callable[..., Any]]] = None,
        parse_tool_call: Optional[Callable[[str], Optional[Dict[str, Any]]]] = None,
        max_steps: int = 10,
        stop_when_no_tool: bool = True,
        stream: bool = False,
        on_delta: Optional[Callable[[str], None]] = None,
    ):
        # llm_fn=None 时读 JEPA_LLM_* 环境变量（OpenAI 兼容端点）
        if llm_fn is None:
            from .llm_client import env_llm
            llm_fn = env_llm()
        if llm_fn is None:
            raise ValueError(
                "AgentLoop 需要 llm_fn：传入模型函数，或配置 "
                "JEPA_LLM_API_BASE / JEPA_LLM_API_KEY / JEPA_LLM_MODEL")
        self.llm_fn = llm_fn
        self.autoguard = autoguard or AutoGuard()
        self.tools: Dict[str, Callable[..., Any]] = dict(tools or {})
        self.parse_tool_call = parse_tool_call or default_parse_tool_call
        self.max_steps = max_steps
        self.stop_when_no_tool = stop_when_no_tool
        # 流式：llm_fn 暴露 .stream 时逐块消费，on_delta 收到每个文本增量
        self.stream = stream
        self.on_delta = on_delta
        self.trace: List[LoopStep] = []
        self.messages: List[Dict[str, str]] = []

    def _call_llm(self, proj: List[Dict[str, str]]) -> Tuple[str, bool]:
        """调用模型；返回 (完整回复, 是否走了流式)。"""
        if self.stream and hasattr(self.llm_fn, "stream"):
            chunks: List[str] = []
            for piece in self.llm_fn.stream(proj):
                if not piece:
                    continue
                chunks.append(piece)
                if self.on_delta is not None:
                    self.on_delta(piece)
            return "".join(chunks), True
        return self.llm_fn(proj), False

    def parse_tool_calls(self, text: str) -> List[Dict[str, Any]]:
        """解析 LLM 回复中的工具调用；返回列表（0/1/N 条）。

        - 默认解析器：JSON 代码块或行内对象；数组约定 [{"tool","args"}, ...] 也支持
        - 可插拔 parse_tool_call：单对象解析器；本方法自动包装成列表
        """
        if self.parse_tool_call is not default_parse_tool_call:
            obj = self.parse_tool_call(text)
            return [obj] if obj is not None else []
        # 数组约定：批量工具调用（代码块或行内）
        for cand in _balanced_json_arrays(text or ""):
            try:
                arr = json.loads(cand)
            except (ValueError, TypeError):
                continue
            if isinstance(arr, list) and arr and all(
                    isinstance(x, dict) and "tool" in x for x in arr):
                return arr
        obj = default_parse_tool_call(text)
        return [obj] if obj is not None else []

    # ------------------------------------------------------------------ #
    def run(
        self,
        messages: Sequence,
        goal: Optional[str] = None,
        max_steps: Optional[int] = None,
    ) -> Dict[str, Any]:
        """运行循环；返回 {messages, trace, interventions, final_response, stopped}。"""
        self.messages = _normalize(messages)
        self.trace = []
        steps = max_steps or self.max_steps
        final_response = ""
        stopped = "max_steps"
        streamed = False

        for step in range(steps):
            toks = estimate_items_tokens([m["content"] for m in self.messages])
            proj, report = self.autoguard.prepare(
                self.messages, goal=goal)
            response, used_stream = self._call_llm(proj)
            streamed = streamed or used_stream
            final_response = response
            # 追加到真实轨迹（保留 LLM 原始回复）
            self.messages.append({"role": "assistant", "content": response})

            calls = self.parse_tool_calls(response)
            step_rec = LoopStep(
                step=step + 1,
                messages_before=len(self.messages) - 1,
                tokens_before=toks,
                intervened=report.intervened,
                response=response,
                tool_call=calls[0] if calls else None,
            )
            if not calls:
                self.trace.append(step_rec)
                stopped = "no_tool_call"
                break

            results: List[Dict[str, Any]] = []
            for call in calls:
                name = str(call.get("tool", ""))
                args = call.get("args", {})
                if not isinstance(args, dict):
                    args = {}
                fn = self.tools.get(name)
                result: Dict[str, Any]
                if fn is None:
                    result = {"ok": False, "error": f"unknown tool: {name}"}
                else:
                    try:
                        raw = fn(**args)
                        result = {"ok": True, "result": raw}
                    except Exception as exc:  # 工具异常回传给模型，不中断循环
                        result = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
                results.append(result)
            step_rec.tool_result = results[0] if len(results) == 1 else results
            self.trace.append(step_rec)
            self.messages.append({
                "role": "user",
                "content": json.dumps(
                    results[0] if len(results) == 1 else results,
                    ensure_ascii=False),
            })

        return {
            "messages": self.messages,
            "trace": [s.as_dict() for s in self.trace],
            "interventions": sum(1 for s in self.trace if s.intervened),
            "final_response": final_response,
            "stopped": stopped,
            "streamed": streamed,
        }
