"""ContextGuard：挂在 Agent 每轮调用模型之前的自动上下文守卫。

用法：
    guard = ContextGuard(budget=8)
    messages, report = guard.prepare(messages)   # messages: [{"role","content"}]
    resp = llm(messages)
    if report.intervened:
        ...  # 本轮发生了坍缩干预

行为：
1. system 消息视为 pinned（永不被裁剪）
2. goal 可由多轮 user 消息自动抽取需求面（aspects_from_messages）
3. diagnose：k>=q 健康 -> 原样放行，不做任何改动
4. k<q 坍缩 -> pack 重排上下文，返回新的 messages 与报告
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Sequence, Tuple

from .embed import aspects_from_messages
from .manager import JepaContextManager
from .tokens import estimate_items_tokens


@dataclass
class GuardReport:
    intervened: bool
    collapsed: bool
    before: Dict
    after: Dict
    selected_count: int
    dropped_count: int
    tokens_before: int
    tokens_after: int
    goal: str
    # 稳定前缀模式下，投影开头与原始 messages 逐条一致的长度（前缀缓存可命中）
    prefix_kept: int = 0

    def as_dict(self) -> Dict:
        return asdict(self)


def _normalize(messages: Sequence) -> List[Dict[str, str]]:
    out = []
    for m in messages:
        if isinstance(m, dict):
            out.append({"role": m.get("role", "user"), "content": str(m.get("content", ""))})
        elif isinstance(m, (tuple, list)) and len(m) == 2:
            out.append({"role": str(m[0]), "content": str(m[1])})
        else:
            out.append({"role": "user", "content": str(m)})
    return out


class ContextGuard:
    def __init__(
        self,
        budget: int = 8,
        max_tokens: Optional[int] = None,
        d: int = 64,
        dup_threshold: float = 0.92,
        auto_aspects: bool = True,
        semantic: bool = False,
        prefix_stable: bool = False,
        stable_head: Optional[int] = None,
    ):
        self.budget = budget
        self.max_tokens = max_tokens
        self.d = d
        self.dup_threshold = dup_threshold
        self.auto_aspects = auto_aspects
        self.semantic = semantic
        # 稳定前缀：坍缩干预时强制保留原始开头（字节级一致），只压尾部，
        # 使下一轮请求的前缀缓存仍能命中；stable_head=None 时按 token 占比自动取
        self.prefix_stable = prefix_stable
        self.stable_head = stable_head
        self.last_report: Optional[GuardReport] = None

    def _stable_cut(self, msgs: List[Dict[str, str]], eff_budget: Optional[int]) -> int:
        """稳定前缀的切点：前 cut 条原样保留，cut 之后才允许压缩。

        - stable_head 显式给出时按它取
        - 否则自动：保留开头累计 token 不超过总量 40% 的那一段，且不超过预算的一半
          （给相关性选择留出尾部名额，避免投影退化成只剩头部）
        - 至少 1 条（通常是 system），至多 n-1 条（总要留可压的尾部）
        """
        n = len(msgs)
        if n <= 1:
            return n
        auto = self.stable_head is None
        if self.stable_head is not None:
            cut = int(self.stable_head)
        else:
            total = estimate_items_tokens([m["content"] for m in msgs]) or 1
            acc = 0
            cut = 0
            for m in msgs:
                acc += estimate_items_tokens([m["content"]])
                cut += 1
                if acc >= 0.4 * total:
                    break
        cut = max(1, cut)
        cut = min(cut, n - 1)
        if eff_budget:
            half = max(1, int(eff_budget) // 2)
            cut = min(cut, half if auto else max(1, int(eff_budget)))
        return max(0, cut)

    def prepare(
        self,
        messages: Sequence,
        goal: Optional[str] = None,
        budget: Optional[int] = None,
        max_tokens: Optional[int] = None,
    ) -> Tuple[List[Dict[str, str]], GuardReport]:
        msgs = _normalize(messages)
        aspects = None
        if goal is None:
            if self.auto_aspects:
                aspects = aspects_from_messages(msgs)
                goal = "；".join(aspects) if aspects else "context"
            else:
                goal = "context"

        mgr = JepaContextManager(d=self.d, dup_threshold=self.dup_threshold,
                                 semantic=self.semantic)
        mgr.set_goal(goal, aspects=aspects)
        for idx, m in enumerate(msgs):
            if m["role"] == "system":
                mgr.add(m["content"], role="system", pinned=True, idx=idx)
            else:
                mgr.add(m["content"], role=m["role"], idx=idx)

        before = mgr.diagnose()
        toks = estimate_items_tokens([m["content"] for m in msgs])
        eff_budget = budget if budget is not None else self.budget
        # 消息数已不多于预算：没有可压缩余量，几何坍缩也不做破坏性裁剪
        if eff_budget and len(msgs) <= eff_budget:
            report = GuardReport(
                intervened=False, collapsed=False,
                before=before.as_dict(), after=before.as_dict(),
                selected_count=len(msgs), dropped_count=0,
                tokens_before=toks, tokens_after=toks, goal=goal,
            )
            self.last_report = report
            return msgs, report
        if not before.collapsed:
            report = GuardReport(
                intervened=False, collapsed=False,
                before=before.as_dict(), after=before.as_dict(),
                selected_count=len(msgs), dropped_count=0,
                tokens_before=toks, tokens_after=toks, goal=goal,
            )
            self.last_report = report
            return msgs, report

        res = mgr.pack(
            budget=budget if budget is not None else self.budget,
            max_tokens=max_tokens if max_tokens is not None else self.max_tokens,
        )
        # 重建 messages：system 在前，其余按原始顺序
        ordered = sorted(res.selected, key=lambda i: i.meta.get("idx", 0))
        prefix_kept = 0
        if self.prefix_stable:
            # 稳定前缀：前 cut 条原样保留（与上一轮逐字节一致 → 前缀缓存命中），
            # 压缩只发生在 cut 之后；尾部按选择优先级取，再还原原始顺序
            cut = self._stable_cut(msgs, eff_budget)
            head = [dict(m) for m in msgs[:cut]]
            priority = [i for i in ordered if int(i.meta.get("idx", 0)) >= cut]
            if eff_budget:
                room = max(0, eff_budget - cut)
                priority = priority[:room]
            tail = sorted(priority, key=lambda i: int(i.meta.get("idx", 0)))
            new_msgs = head + [{"role": i.role, "content": i.text} for i in tail]
            prefix_kept = cut
        else:
            new_msgs = [{"role": i.role, "content": i.text} for i in ordered]
        report = GuardReport(
            intervened=True, collapsed=True,
            before=res.before.as_dict(), after=res.after.as_dict(),
            selected_count=len(res.selected), dropped_count=len(res.dropped),
            tokens_before=res.tokens_before, tokens_after=res.tokens_after,
            goal=goal, prefix_kept=prefix_kept,
        )
        self.last_report = report
        return new_msgs, report
