"""事实台账：抽取、归一、冲突检测与跨章节一致性修正。

长文档里最容易出错的是同一事实前后不一致：
    工期 90 天 vs 120 天；报价 120 万元 vs 1200000 元；日期/金额/人数前后不同。
本模块把 (entity, attribute, value, source) 记成台账，支持：
    - extract_facts(text, source_id) 规则抽取金额/工期/日期/键值对
    - conflicts() 检测同 (entity, attribute) 下的不同归一值
    - propagate(text) 把非规范值替换为规范值
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Sequence, Tuple

_DATE_RE = re.compile(r"^(20\d{2})\s*[-年/.]\s*(\d{1,2})\s*[-月/.]\s*(\d{1,2})\s*日?$")
_AMOUNT_RE = re.compile(r"^(\d+(?:\.\d+)?)\s*(亿元|亿|万元|万|元|rmb|人民币)?$", re.I)
_DURATION_RE = re.compile(r"^(\d+(?:\.\d+)?)\s*(天|日|个月|月|年)$")
_AMOUNT_ATTR_KW = ("报价", "总价", "金额", "预算", "价格", "费用", "单价", "合同额", "注册资金", "营收")
_DURATION_ATTR_KW = ("工期", "质保", "服务期", "有效期", "保修", "交付期", "实施周期")

_P1 = re.compile(r"([\u4e00-\u9fffA-Za-z0-9]{2,12})的([\u4e00-\u9fffA-Za-z0-9]{1,8})(?:为|是|：|:)\s*([^，。；;\n]{1,24})")
_P_AMOUNT = re.compile(r"(投标报价|报价|总价|合同金额|预算金额|项目预算|注册资金)[^\d]{0,8}(\d+(?:\.\d+)?\s*(?:亿元|万元|万|元))")
_P_DURATION = re.compile(r"(工期|质保期|服务期|有效期|保修期|交付期)[^\d]{0,8}(\d+\s*(?:天|日|个月|年))")
_P_DATE = re.compile(r"(投标截止时间|截止时间|开标时间|递交截止时间)[^\d]{0,8}(20\d{2}\s*[-年/.]\s*\d{1,2}\s*[-月/.]\s*\d{1,2}\s*日?)")
_P_KV = re.compile(r"([\u4e00-\u9fffA-Za-z0-9_]{2,12})\s*=\s*([^，。；;\n]{1,24})")


def _clean_value(v: str) -> str:
    return v.strip().strip("，。；;,、\"'“”")


def normalize_value(value: str, attribute: str = "") -> Tuple[str, object]:
    """把值归一成可比较的 (kind, canonical)。"""
    v = _clean_value(str(value)).lower().replace(" ", "").replace(",", "")
    if not v:
        return ("str", "")
    m = _DATE_RE.match(v)
    if m:
        return ("date", f"{int(m.group(1)):04d}-{int(m.group(2)):02d}-{int(m.group(3)):02d}")
    m = _DURATION_RE.match(v)
    if m:
        n = float(m.group(1))
        unit = m.group(2)
        if unit in ("天", "日"):
            days = n
        elif unit in ("个月", "月"):
            days = n * 30.0
        else:
            days = n * 365.0
        return ("duration", round(days, 4))
    if any(k in attribute for k in _AMOUNT_ATTR_KW):
        m = _AMOUNT_RE.match(v)
        if m:
            n = float(m.group(1))
            unit = (m.group(2) or "元").lower()
            if unit in ("亿元", "亿"):
                n *= 1e8
            elif unit in ("万元", "万"):
                n *= 1e4
            return ("amount", round(n, 2))
    return ("str", v)


@dataclass
class Fact:
    id: str
    entity: str
    attribute: str
    value: str
    unit: str = ""
    source_id: str = ""
    chapter: str = ""
    canonical: bool = True
    meta: Dict = field(default_factory=dict)

    def key(self) -> Tuple[str, str]:
        return (self.entity.strip().lower(), self.attribute.strip().lower())

    def to_dict(self) -> Dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict) -> "Fact":
        return cls(
            id=str(d.get("id", "")),
            entity=str(d.get("entity", "")),
            attribute=str(d.get("attribute", "")),
            value=str(d.get("value", "")),
            unit=str(d.get("unit", "")),
            source_id=str(d.get("source_id", "")),
            chapter=str(d.get("chapter", "")),
            canonical=bool(d.get("canonical", True)),
            meta=dict(d.get("meta") or {}),
        )


class FactLedger:
    def __init__(self, facts: Optional[Sequence[Fact]] = None):
        self.facts: List[Fact] = list(facts or [])
        self._seq = len(self.facts)
        for f in self.facts:
            if f.id.startswith("f") and f.id[1:].isdigit():
                self._seq = max(self._seq, int(f.id[1:]))

    # ------------------------------------------------------------------ #
    # 增查
    # ------------------------------------------------------------------ #
    def add(
        self,
        entity: str,
        attribute: str,
        value: str,
        unit: str = "",
        source_id: str = "",
        chapter: str = "",
        id: Optional[str] = None,
        canonical: bool = True,
    ) -> Fact:
        self._seq += 1
        fid = id or f"f{self._seq:04d}"
        fact = Fact(
            id=fid,
            entity=entity.strip(),
            attribute=attribute.strip(),
            value=_clean_value(str(value)),
            unit=unit,
            source_id=source_id,
            chapter=chapter,
            canonical=canonical,
        )
        self.facts.append(fact)
        return fact

    def extract(self, text: str, source_id: str = "", chapter: str = "") -> List[Fact]:
        """规则抽取事实；同一段内重复的 (entity, attribute, value) 只记一次。"""
        found: List[Tuple[str, str, str]] = []
        for m in _P_AMOUNT.finditer(text or ""):
            found.append(("项目", m.group(1), m.group(2)))
        for m in _P_DURATION.finditer(text or ""):
            found.append(("项目", m.group(1), m.group(2)))
        for m in _P_DATE.finditer(text or ""):
            found.append(("项目", m.group(1), m.group(2)))
        for m in _P1.finditer(text or ""):
            ent, attr, val = m.group(1).strip(), m.group(2).strip(), _clean_value(m.group(3))
            if len(val) >= 1 and ent not in ("我们", "本项", "该项"):
                found.append((ent, attr, val))
        for m in _P_KV.finditer(text or ""):
            found.append(("项目", m.group(1), _clean_value(m.group(2))))

        seen = set()
        added: List[Fact] = []
        for ent, attr, val in found:
            if not val or len(val) > 30:
                continue
            k = (ent.lower(), attr.lower(), str(normalize_value(val, attr)))
            if k in seen:
                continue
            seen.add(k)
            added.append(self.add(ent, attr, val, source_id=source_id, chapter=chapter))
        return added

    def list(self) -> List[Fact]:
        return list(self.facts)

    def get(self, fact_id: str) -> Optional[Fact]:
        for f in self.facts:
            if f.id == fact_id:
                return f
        return None

    def __len__(self) -> int:
        return len(self.facts)

    # ------------------------------------------------------------------ #
    # 冲突检测
    # ------------------------------------------------------------------ #
    def _groups(self) -> Dict[Tuple[str, str], List[Fact]]:
        groups: Dict[Tuple[str, str], List[Fact]] = {}
        for f in self.facts:
            groups.setdefault(f.key(), []).append(f)
        return groups

    def conflicts(self) -> List[Dict]:
        out: List[Dict] = []
        for (ent, attr), items in self._groups().items():
            norms: Dict[str, List[Fact]] = {}
            for f in items:
                nv = normalize_value(f.value, f.attribute)
                norms.setdefault(str(nv), []).append(f)
            if len(norms) <= 1:
                continue
            # 人工裁定后只保留一个 canonical 值 -> 冲突视为已解决
            canon_norms = {
                str(normalize_value(f.value, f.attribute)) for f in items if f.canonical
            }
            if len(canon_norms) <= 1 and any(f.canonical for f in items):
                continue
            canonical_fact = next((f for f in items if f.canonical), items[0])
            out.append({
                "entity": items[0].entity,
                "attribute": items[0].attribute,
                "canonical_value": canonical_fact.value,
                "canonical_fact_id": canonical_fact.id,
                "variants": [
                    {"fact_id": f.id, "value": f.value, "source_id": f.source_id,
                     "chapter": f.chapter, "canonical": f is canonical_fact}
                    for f in items
                ],
            })
        return out

    def check(self) -> List[Dict]:
        return self.conflicts()

    def resolve_conflict(self, entity: str, attribute: str, fact_id: str) -> bool:
        target = None
        for f in self.facts:
            if f.entity.strip().lower() == entity.strip().lower() and \
                    f.attribute.strip().lower() == attribute.strip().lower():
                f.canonical = (f.id == fact_id)
                if f.id == fact_id:
                    target = f
        return target is not None

    def canonical_map(self) -> Dict[str, str]:
        """key = 'entity.attribute'，value = 规范值（冲突时取 canonical 项，否则首项）。"""
        out: Dict[str, str] = {}
        for (ent, attr), items in self._groups().items():
            canon = next((f for f in items if f.canonical), items[0])
            out[f"{items[0].entity}.{items[0].attribute}"] = canon.value
        return out

    def propagate(self, text: str) -> Tuple[str, int]:
        """把文本里同 key 的非规范值替换成规范值，返回 (新文本, 替换次数)。"""
        replacements: List[Tuple[str, str]] = []
        for c in self.conflicts():
            canon = c["canonical_value"]
            for v in c["variants"]:
                if v["fact_id"] != c["canonical_fact_id"] and v["value"] and v["value"] != canon:
                    replacements.append((v["value"], canon))
        replacements.sort(key=lambda kv: -len(kv[0]))
        count = 0
        for old, new in replacements:
            if old in text:
                count += text.count(old)
                text = text.replace(old, new)
        return text, count

    # ------------------------------------------------------------------ #
    # 序列化
    # ------------------------------------------------------------------ #
    def to_list(self) -> List[Dict]:
        return [f.to_dict() for f in self.facts]

    @classmethod
    def from_list(cls, rows: Sequence[Dict]) -> "FactLedger":
        return cls([Fact.from_dict(r) for r in rows or []])
