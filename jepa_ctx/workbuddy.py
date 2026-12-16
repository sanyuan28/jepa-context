"""WorkBuddy 上下文管理适配层。

把 WorkBuddy 的三层记忆 / 工作空间日志接入 jepa-context 的供需几何：

- 工作空间记忆目录：`{workspace}/.workbuddy-ai/memory/`
  - `MEMORY.md`          项目长期约定（role=memory.project）
  - `YYYY-MM-DD.md`      每日 append-only 日志（role=memory.daily）
  - `CHECKPOINT.md`      压缩前任务检查点（role=checkpoint, pinned）
- 另兼容旧路径 `{workspace}/.workbuddy/memory/`

提供：
- collect_workspace_memory(workspace)  读取记忆条目
- build_manager(workspace, goal)       构建已装载记忆的管理器
- compression_risk(goal, items, budget) 模拟 /compact 的有损风险，给出丢失的需求面
- make_checkpoint(...) / write_checkpoint(...)  压缩前任务检查点（官方推荐做法）
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from .embed import embed, hybrid_similarity, split_aspects
from .linalg import cosine
from .manager import JepaContextManager

MEMORY_DIR_CANDIDATES = (".workbuddy-ai/memory", ".workbuddy/memory")
_ENTRY_PREFIX = re.compile(r"^(#{1,6}\s+|[-*]\s+|\d+[.)]\s+)")
_DATE_FILE = re.compile(r"^\d{4}-\d{2}-\d{2}\.md$")


def find_memory_dir(workspace: str | Path) -> Optional[Path]:
    for rel in MEMORY_DIR_CANDIDATES:
        p = Path(workspace) / rel
        if p.is_dir():
            return p
    return None


def split_entries(markdown_text: str, min_len: int = 4) -> List[str]:
    """把 markdown 记忆文件按标题 / 列表项切成条目。"""
    entries: List[str] = []
    cur: List[str] = []

    def flush():
        if cur:
            s = " ".join(cur).strip()
            if len(s) >= min_len:
                entries.append(s)
            cur.clear()

    for line in markdown_text.splitlines():
        s = line.strip()
        if not s:
            flush()
            continue
        if _ENTRY_PREFIX.match(s):
            flush()
            cur.append(_ENTRY_PREFIX.sub("", s).strip())
        else:
            cur.append(s)
    flush()
    return entries


def collect_workspace_memory(workspace: str | Path) -> List[Dict]:
    """读取工作空间记忆条目，返回 [{text, role, source, pinned}]。"""
    mem = find_memory_dir(workspace)
    if mem is None:
        return []
    out: List[Dict] = []
    for f in sorted(mem.glob("*.md")):
        if f.name == "CHECKPOINT.md":
            role, pinned = "checkpoint", True
        elif f.name == "MEMORY.md":
            role, pinned = "memory.project", False
        elif _DATE_FILE.match(f.name):
            role, pinned = "memory.daily", False
        else:
            continue
        try:
            text = f.read_text(encoding="utf-8")
        except OSError:
            continue
        for e in split_entries(text):
            out.append({"text": e, "role": role, "source": f.name, "pinned": pinned})
    return out


def build_manager(
    workspace: str | Path, goal: str, d: int = 64
) -> JepaContextManager:
    mgr = JepaContextManager(d=d)
    mgr.set_goal(goal)
    for it in collect_workspace_memory(workspace):
        mgr.add(it["text"], role=it["role"], pinned=it["pinned"], source=it["source"])
    return mgr


def compression_risk(
    goal: str, items: Sequence[str], budget: int, d: int = 64, cover_floor: float = 0.25
) -> Dict:
    """模拟一次 /compact（保留 budget 条），看哪些需求面会被摘要/选择丢掉。"""
    mgr = JepaContextManager(d=d)
    mgr.set_goal(goal)
    mgr.add_many(list(items))
    before = mgr.diagnose()
    res = mgr.pack(budget=budget)
    after = res.after

    aspects = split_aspects(goal)
    H = [embed(t, d) for t in items]
    S = [embed(t, d) for t in [i.text for i in res.selected]]

    detail = []
    lost = []
    for a in aspects:
        g = embed(a, d)
        cov_b = max((hybrid_similarity(cosine(g, h), a, t) for h, t in zip(H, items)), default=0.0)
        cov_a = max(
            (hybrid_similarity(cosine(g, h), a, t)
             for h, t in zip(S, [i.text for i in res.selected])),
            default=0.0,
        )
        is_lost = cov_b >= cover_floor and cov_a < cover_floor
        if is_lost:
            lost.append(a)
        detail.append({
            "aspect": a,
            "coverage_before": round(cov_b, 3),
            "coverage_after": round(cov_a, 3),
            "lost": is_lost,
        })

    return {
        "safe_to_compact": len(lost) == 0 and not after.collapsed,
        "lost_aspects": lost,
        "budget": budget,
        "before": before.as_dict(),
        "after": after.as_dict(),
        "tokens_before": res.tokens_before,
        "tokens_after": res.tokens_after,
        "aspects": detail,
    }


def make_checkpoint(goal: str, items: Sequence[str], budget: int = 8, d: int = 64) -> str:
    """生成压缩前任务检查点 markdown（对应官方建议：先落盘检查点，再 /compact）。"""
    mgr = JepaContextManager(d=d)
    mgr.set_goal(goal)
    mgr.add_many(list(items))
    res = mgr.pack(budget=budget)
    risk = compression_risk(goal, items, budget, d=d)

    lines = ["# Context Checkpoint", "", f"- 目标：{goal}", ""]
    lines.append("## 已选关键上下文")
    for it in res.selected:
        lines.append(f"- {it.text}")
    lines.append("")
    lines.append("## 压缩风险")
    if risk["lost_aspects"]:
        lines.append("- 以下需求面在压缩后会失去覆盖，需优先保留或补充：")
        for a in risk["lost_aspects"]:
            lines.append(f"  - {a}")
    else:
        lines.append("- 未检测到需求面丢失；压缩安全。")
    lines.append("")
    lines.append(f"- 供需：q={res.after.q:.2f} k={res.after.k:.2f} σ={res.after.sigma:+.2f}")
    lines.append(f"- token 估算：{res.tokens_before} -> {res.tokens_after}")
    lines.append("")
    return "\n".join(lines)


def write_checkpoint(
    workspace: str | Path, goal: str, items: Sequence[str], budget: int = 8, d: int = 64
) -> Path:
    mem = find_memory_dir(workspace)
    if mem is None:
        mem = Path(workspace) / MEMORY_DIR_CANDIDATES[0]
        mem.mkdir(parents=True, exist_ok=True)
    path = mem / "CHECKPOINT.md"
    path.write_text(make_checkpoint(goal, items, budget=budget, d=d), encoding="utf-8")
    return path
