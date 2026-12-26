"""foldguard —— 压前保护 + 压后回滚：把"该不该压、压哪块、压坏了怎么回"合成一次裁决。

billion-context 的 compress 是模型驱动的：模型说压哪段，代理照做。问题在于压缩前
没有任何东西拦住"这块一压就丢硬约束"——只有压缩完之后，token 报表依然漂亮，
而"必须 PDF / 必须包含团队配置"已经退化成摘要里的一句转述。

FoldGuard 补三段：

    plan()   —— 事前。对折叠块逐块做留一测试，找出"承载 must 检点唯一证据"的块，
                标为不可压；同时把 token 收益与覆盖代价放在同一张表里，给出
                safe / risky / reject 裁决。
    verify() —— 事后。把"折叠后的视图"喂给覆盖审计，退化则给出该回滚哪几块。
    decide() —— 一次调用拿到最终建议：allow / protect / rollback / reject。

与 audit_api 的分工：audit 回答"现在对不对"，foldguard 回答"这样压行不行"。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from .audit_api import _coerce_rows, audit_context
from .tokens import estimate_tokens

RISK_SAFE = "safe"
RISK_RISKY = "risky"
RISK_REJECT = "reject"


@dataclass
class ProtectedBlock:
    """不可压的块：它是某些 must 检点的唯一证据。"""

    block_id: str
    tokens: int
    points: List[str] = field(default_factory=list)
    reason: str = "must-evidence"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "block_id": self.block_id,
            "tokens": self.tokens,
            "points": list(self.points),
            "reason": self.reason,
        }


@dataclass
class FoldPlan:
    """一次压缩计划的事前裁决。"""

    risk: str
    allowed: bool
    protected: List[ProtectedBlock] = field(default_factory=list)
    compressible: List[str] = field(default_factory=list)
    at_risk_points: List[str] = field(default_factory=list)
    tokens_before: int = 0
    tokens_saved: int = 0
    tokens_after: int = 0
    points_total: int = 0
    points_covered: int = 0
    advice: str = ""

    def as_dict(self) -> Dict[str, Any]:
        return {
            "risk": self.risk,
            "allowed": self.allowed,
            "protected": [p.to_dict() for p in self.protected],
            "compressible": list(self.compressible),
            "at_risk_points": list(self.at_risk_points),
            "tokens_before": self.tokens_before,
            "tokens_saved": self.tokens_saved,
            "tokens_after": self.tokens_after,
            "points_total": self.points_total,
            "points_covered": self.points_covered,
            "advice": self.advice,
        }


# ---------------------------------------------------------------------- #
# 事前：留一测试
# ---------------------------------------------------------------------- #
def plan_fold(
    requirements: Any,
    blocks: Any,
    fold_ids: Sequence[str],
    *,
    summary_text: str = "",
    summary_tokens: Optional[int] = None,
    threshold: float = 0.8,
    semantic: bool = False,
    d: int = 64,
) -> FoldPlan:
    """对"折叠 fold_ids 这些块"给出事前裁决。

    只对**最佳证据落在折叠块里**的检点做留一测试：把该块拿掉重算一次覆盖，
    若该检点从 covered 掉下来，说明这块是它的唯一证据 —— must 检点则保护，
    非 must 检点则计入 at_risk（压了会掉覆盖，但不违硬约束）。
    """
    rows = _coerce_rows(blocks, "m")
    by_id = {r["id"]: r for r in rows}
    fold_list = [str(x) for x in fold_ids if str(x) in by_id]

    base = audit_context({
        "requirements": requirements,
        "items": rows,
        "threshold": threshold,
        "semantic": semantic,
        "d": d,
    })

    must_ids = {r["id"] for r in base["requirements"] if r.get("type") == "must"}

    # 1) 哪些检点的最佳证据落在折叠块里
    suspect: Dict[str, List[Dict[str, Any]]] = {}
    for row in base["requirements"]:
        for chk in row.get("checklist", []):
            if chk.get("status") != "covered":
                continue
            eid = chk.get("evidence_id")
            if eid and eid in fold_list:
                suspect.setdefault(eid, []).append({
                    "req_id": row["id"],
                    "text": chk.get("text", ""),
                    "must": row["id"] in must_ids,
                })

    # 2) 逐块留一：拿掉这块后该检点还在不在
    protected: List[ProtectedBlock] = []
    at_risk: List[str] = []
    for bid in fold_list:
        checks = suspect.get(bid)
        if not checks:
            continue
        subset = [r for r in rows if r["id"] != bid]
        wo = audit_context({
            "requirements": requirements,
            "items": subset,
            "threshold": threshold,
            "semantic": semantic,
            "d": d,
        })
        wo_rows = {r["id"]: r for r in wo["requirements"]}
        lost_must: List[str] = []
        lost_other: List[str] = []
        for chk in checks:
            after_row = wo_rows.get(chk["req_id"])
            if after_row is None:
                continue
            still = any(
                c.get("status") == "covered" and c.get("text") == chk["text"]
                for c in after_row.get("checklist", [])
            )
            if still:
                continue
            (lost_must if chk["must"] else lost_other).append(chk["text"])
        if lost_must:
            protected.append(ProtectedBlock(
                block_id=bid,
                tokens=estimate_tokens(by_id[bid]["text"]),
                points=lost_must,
                reason="must-evidence",
            ))
        at_risk.extend(lost_other)

    protected_ids = {p.block_id for p in protected}
    compressible = [b for b in fold_list if b not in protected_ids]

    tokens_before = sum(estimate_tokens(r["text"]) for r in rows)
    saved_raw = sum(estimate_tokens(by_id[b]["text"]) for b in compressible)
    summary_cost = (
        int(summary_tokens) if summary_tokens is not None else estimate_tokens(summary_text)
    )
    tokens_saved = saved_raw - summary_cost

    if protected:
        risk, allowed = RISK_REJECT, False
    elif at_risk:
        risk, allowed = RISK_RISKY, True
    else:
        risk, allowed = RISK_SAFE, True

    if risk == RISK_REJECT:
        advice = (
            f"{len(protected)} 个块承载 must 检点的唯一证据，压了就必丢："
            f"先保护（从折叠范围剔除）再压，可压块 {len(compressible)} 个。"
        )
    elif risk == RISK_RISKY:
        advice = (
            f"不违硬约束，但会丢 {len(at_risk)} 个检点的覆盖："
            f"能接受降覆盖就压，否则把对应块也剔除。"
        )
    else:
        advice = f"安全：可压 {len(compressible)} 块，预计省 {tokens_saved} token，不丢任何检点。"

    return FoldPlan(
        risk=risk,
        allowed=allowed,
        protected=protected,
        compressible=compressible,
        at_risk_points=at_risk,
        tokens_before=tokens_before,
        tokens_saved=tokens_saved,
        tokens_after=tokens_before - tokens_saved,
        points_total=base["points_total"],
        points_covered=base["points_covered"],
        advice=advice,
    )


# ---------------------------------------------------------------------- #
# 事后：折叠后视图审计
# ---------------------------------------------------------------------- #
def verify_fold(
    requirements: Any,
    blocks: Any,
    fold_ids: Sequence[str],
    summary_text: str = "",
    *,
    summary_id: str = "sum-fold",
    threshold: float = 0.8,
    semantic: bool = False,
    d: int = 64,
) -> Dict[str, Any]:
    """模拟"这些块已被折叠成 summary_text"，审计压缩后的视图。

    返回 verdict、检点前后对比、回滚集（该 decompress 哪些块）与 token 变化。
    """
    rows = _coerce_rows(blocks, "m")
    fold_set = {str(x) for x in fold_ids}
    visible = [r for r in rows if r["id"] not in fold_set]
    archived = [{"id": r["id"], "text": r["text"]} for r in rows if r["id"] in fold_set]
    if summary_text:
        visible.append({"id": summary_id, "text": summary_text, "compressed": True})

    before = audit_context({
        "requirements": requirements,
        "items": rows,
        "threshold": threshold,
        "semantic": semantic,
        "d": d,
    })
    after = audit_context({
        "requirements": requirements,
        "items": visible,
        "archived": archived,
        "threshold": threshold,
        "semantic": semantic,
        "d": d,
        "baseline": {
            "points_total": before["points_total"],
            "points_covered": before["points_covered"],
        },
    })

    tokens_before = sum(estimate_tokens(r["text"]) for r in rows)
    tokens_after = sum(estimate_tokens(r["text"]) for r in visible)
    restore = [r["archived_id"] for r in after.get("restore", [])]

    if after["verdict"] == "healthy":
        next_action = None
    elif restore:
        next_action = {"tool": "decompress", "blocks": restore}
    else:
        probe = next(
            (p for g in after.get("gaps", []) for p in g.get("missing_points", []) if p),
            "",
        )
        next_action = {"tool": "search_context", "query": probe} if probe else None

    return {
        "verdict": after["verdict"],
        "passed": after["passed"],
        "before": {
            "points_total": before["points_total"],
            "points_covered": before["points_covered"],
            "points_coverage": before["points_coverage"],
        },
        "after": {
            "points_total": after["points_total"],
            "points_covered": after["points_covered"],
            "points_coverage": after["points_coverage"],
        },
        "delta_points": after["points_covered"] - before["points_covered"],
        "gaps": after.get("gaps", []),
        "restore": restore,
        "next": next_action,
        "tokens_before": tokens_before,
        "tokens_after": tokens_after,
        "tokens_saved": tokens_before - tokens_after,
        "advice": after["advice"],
    }


# ---------------------------------------------------------------------- #
# 一站式
# ---------------------------------------------------------------------- #
class FoldGuard:
    """把 plan / verify / decide 合成一个可复用的闸门。"""

    def __init__(
        self,
        requirements: Any,
        *,
        threshold: float = 0.8,
        semantic: bool = False,
        d: int = 64,
    ):
        self.requirements = requirements
        self.threshold = float(threshold)
        self.semantic = bool(semantic)
        self.d = int(d)
        self.calls = 0
        self.protected_blocks = 0
        self.rollbacks = 0

    def plan(self, blocks: Any, fold_ids: Sequence[str], summary_text: str = "") -> FoldPlan:
        self.calls += 1
        p = plan_fold(
            self.requirements, blocks, fold_ids,
            summary_text=summary_text,
            threshold=self.threshold, semantic=self.semantic, d=self.d,
        )
        self.protected_blocks += len(p.protected)
        return p

    def verify(self, blocks: Any, fold_ids: Sequence[str], summary_text: str = "") -> Dict[str, Any]:
        self.calls += 1
        return verify_fold(
            self.requirements, blocks, fold_ids, summary_text,
            threshold=self.threshold, semantic=self.semantic, d=self.d,
        )

    def decide(self, blocks: Any, fold_ids: Sequence[str], summary_text: str = "") -> Dict[str, Any]:
        """一次调用拿到最终建议。

        allow    —— 压这些块，不丢检点
        protect  —— 剔除受保护块后再压（compressible 即安全子集）
        rollback —— 压完审计退化，按 restore 回滚
        reject   —— 全部候选都受保护，没有可压的
        """
        plan = self.plan(blocks, fold_ids, summary_text)
        if plan.protected:
            if not plan.compressible:
                return {
                    "decision": "reject",
                    "reason": plan.advice,
                    "plan": plan.as_dict(),
                }
            return {
                "decision": "protect",
                "reason": plan.advice,
                "compressible": list(plan.compressible),
                "protected": [p.to_dict() for p in plan.protected],
                "plan": plan.as_dict(),
            }

        v = self.verify(blocks, fold_ids, summary_text)
        if v["verdict"] != "healthy":
            self.rollbacks += 1
            return {
                "decision": "rollback",
                "reason": v["advice"],
                "restore": list(v["restore"]),
                "next": v["next"],
                "verify": v,
                "plan": plan.as_dict(),
            }
        return {
            "decision": "allow",
            "reason": plan.advice,
            "tokens_saved": v["tokens_saved"],
            "verify": v,
            "plan": plan.as_dict(),
        }

    def stats(self) -> Dict[str, Any]:
        return {
            "calls": self.calls,
            "protected_blocks": self.protected_blocks,
            "rollbacks": self.rollbacks,
        }
