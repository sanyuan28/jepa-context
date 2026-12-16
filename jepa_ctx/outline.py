"""文档结构：大纲 → 章节/小节节点 + 要求归属 + token 预算分配。"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Sequence

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_CN_CHAPTER_RE = re.compile(r"^第[一二三四五六七八九十百零\d]+[章节篇部分]\s*[：:、.\-]?\s*(.+)$")
_NUM_HEADING_RE = re.compile(r"^(\d+(?:\.\d+)*)[、.\s]\s*(.+)$")


@dataclass
class Section:
    id: str
    title: str
    level: int = 1
    parent: Optional[str] = None
    requirement_ids: List[str] = field(default_factory=list)
    target_tokens: int = 0
    status: str = "pending"          # pending | drafting | done | reviewed
    deps: List[str] = field(default_factory=list)
    order: int = 0
    meta: Dict = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict) -> "Section":
        return cls(
            id=str(d.get("id", "")),
            title=str(d.get("title", "")),
            level=int(d.get("level", 1)),
            parent=d.get("parent"),
            requirement_ids=list(d.get("requirement_ids") or []),
            target_tokens=int(d.get("target_tokens", 0)),
            status=str(d.get("status", "pending")),
            deps=list(d.get("deps") or []),
            order=int(d.get("order", 0)),
            meta=dict(d.get("meta") or {}),
        )


class OutlinePlan:
    def __init__(self, sections: Optional[Sequence[Section]] = None):
        self.sections: List[Section] = list(sections or [])
        self._seq = len(self.sections)
        for s in self.sections:
            if s.id.startswith("s") and s.id[1:].isdigit():
                self._seq = max(self._seq, int(s.id[1:]))

    # ------------------------------------------------------------------ #
    # 构建
    # ------------------------------------------------------------------ #
    def add_section(
        self,
        title: str,
        level: int = 1,
        parent: Optional[str] = None,
        requirement_ids: Optional[Sequence[str]] = None,
        target_tokens: int = 0,
        id: Optional[str] = None,
        deps: Optional[Sequence[str]] = None,
    ) -> Section:
        self._seq += 1
        sid = id or f"s{self._seq:03d}"
        sec = Section(
            id=sid,
            title=title.strip(),
            level=max(1, int(level)),
            parent=parent,
            requirement_ids=list(requirement_ids or []),
            target_tokens=int(target_tokens or 0),
            deps=list(deps or []),
            order=len(self.sections),
        )
        self.sections.append(sec)
        return sec

    def from_markdown(self, text: str) -> List[Section]:
        """支持 `#` 标题、`第X章`、`1.1 标题` 三种大纲写法。"""
        stack: Dict[int, str] = {}
        added: List[Section] = []
        for raw in (text or "").splitlines():
            line = raw.strip()
            if not line:
                continue
            level, title = 0, ""
            m = _HEADING_RE.match(line)
            if m:
                level, title = len(m.group(1)), m.group(2).strip()
            elif _CN_CHAPTER_RE.match(line):
                level, title = 1, line
            else:
                m2 = _NUM_HEADING_RE.match(line)
                if m2:
                    level = m2.group(1).count(".") + 1
                    title = line
            if not title:
                continue
            parent = None
            for lv in range(level - 1, 0, -1):
                if lv in stack:
                    parent = stack[lv]
                    break
            sec = self.add_section(title, level=level, parent=parent)
            stack[level] = sec.id
            for lv in list(stack):
                if lv > level:
                    stack.pop(lv, None)
            added.append(sec)
        return added

    # ------------------------------------------------------------------ #
    # 查询
    # ------------------------------------------------------------------ #
    def get(self, section_id: str) -> Optional[Section]:
        for s in self.sections:
            if s.id == section_id:
                return s
        return None

    def list(self) -> List[Section]:
        return list(self.sections)

    def children(self, section_id: Optional[str]) -> List[Section]:
        return [s for s in self.sections if s.parent == section_id]

    def subtree(self, section_id: str) -> List[Section]:
        out: List[Section] = []
        target = self.get(section_id)
        if not target:
            return out
        out.append(target)
        for child in self.children(section_id):
            out.extend(self.subtree(child.id))
        return out

    def path(self, section_id: str) -> List[Section]:
        chain: List[Section] = []
        cur = self.get(section_id)
        while cur is not None:
            chain.append(cur)
            cur = self.get(cur.parent) if cur.parent else None
        return list(reversed(chain))

    def assign(self, section_id: str, requirement_ids: Sequence[str]) -> bool:
        sec = self.get(section_id)
        if not sec:
            return False
        for rid in requirement_ids:
            if rid not in sec.requirement_ids:
                sec.requirement_ids.append(rid)
        return True

    def sections_for_requirement(self, req_id: str) -> List[Section]:
        return [s for s in self.sections if req_id in s.requirement_ids]

    def tree(self) -> List[Dict]:
        def build(parent_id: Optional[str]) -> List[Dict]:
            out = []
            for s in self.sections:
                if s.parent != parent_id:
                    continue
                node = s.to_dict()
                node["children"] = build(s.id)
                out.append(node)
            return out
        return build(None)

    # ------------------------------------------------------------------ #
    # 预算分配
    # ------------------------------------------------------------------ #
    def allocate(self, total_tokens: int, ledger=None, min_tokens: int = 200) -> Dict[str, int]:
        """按章节需求权重分配 token 预算；未归属需求时按章节等权。"""
        weights: Dict[str, float] = {}
        for s in self.sections:
            if ledger is not None and s.requirement_ids:
                w = 0.0
                for rid in s.requirement_ids:
                    req = ledger.get(rid)
                    if req is not None:
                        w += req.effective_weight
                weights[s.id] = w if w > 0 else 1.0
            else:
                weights[s.id] = 1.0
        total_w = sum(weights.values()) or 1.0
        alloc: Dict[str, int] = {}
        for s in self.sections:
            share = int(total_tokens * weights[s.id] / total_w)
            s.target_tokens = max(min_tokens, share)
            alloc[s.id] = s.target_tokens
        return alloc

    def section_goal(self, section_id: str, ledger=None) -> Dict:
        """返回章节写作目标：title + 归属需求原文（作为需求面）。"""
        sec = self.get(section_id)
        if not sec:
            raise KeyError(f"unknown section: {section_id}")
        aspects: List[str] = []
        if ledger is not None:
            for rid in sec.requirement_ids:
                req = ledger.get(rid)
                if req is not None and req.text.strip():
                    aspects.append(req.text.strip())
        if not aspects:
            aspects = [sec.title]
        goal = f"撰写章节《{sec.title}》" + ("；" + "；".join(aspects) if aspects else "")
        return {"section": sec.to_dict(), "goal": goal, "aspects": aspects}

    # ------------------------------------------------------------------ #
    # 序列化
    # ------------------------------------------------------------------ #
    def to_dict(self) -> Dict:
        return {
            "sections": [s.to_dict() for s in self.sections],
            "seq": self._seq,
        }

    @classmethod
    def from_dict(cls, data: Dict) -> "OutlinePlan":
        plan = cls([Section.from_dict(r) for r in (data or {}).get("sections", [])])
        plan._seq = max(plan._seq, int((data or {}).get("seq", 0)))
        return plan
