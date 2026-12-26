"""要求台账：把任意任务说明（招标文件、办公通知、领导要求、项目 brief）拆成可审计的结构化条目。

通用办公类型：
    must       硬性约束 / 必须 / 不得 / 禁止 / 截止（自动 pinned，必须 100% 满足）
    input      依据资料（数据、证书、业绩、引用来源、附件）
    criterion  评分 / 验收标准 / 指标 / 权重
    format     格式 / 模板 / 字数 / 命名 / 提交方式
    content    内容 / 交付物 / 方案 / 报告 / 成果

兼容旧类型名别名：mandatory→must、qualification→input、scoring→criterion、deliverable→content。

每条要求记录：id、类型、原文、权重、来源、归属章节、覆盖状态、证据项 id。
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from .embed import embed as default_embed, hybrid_similarity
from .linalg import cosine

REQ_TYPES = ("must", "input", "criterion", "format", "content")
TYPE_ALIASES = {
    "must": "must", "mandatory": "must", "硬性": "must", "约束": "must",
    "input": "input", "qualification": "input", "reference": "input", "依据": "input",
    "criterion": "criterion", "scoring": "criterion", "acceptance": "criterion", "标准": "criterion",
    "format": "format", "格式": "format",
    "content": "content", "deliverable": "content", "deliverable_item": "content", "内容": "content",
}
DEFAULT_WEIGHTS = {
    "must": 5.0,
    "input": 3.0,
    "criterion": 2.0,
    "format": 1.0,
    "content": 2.0,
}

_MUST_KW = ("必须", "不得", "禁止", "严禁", "务必", "否则", "无效", "废标", "否决",
            "实质性响应", "不接受", "截止", "合规", "强制", "★", "▲")
_CRITERION_KW = ("评分", "得分", "分值", "加分", "扣分", "验收标准", "考核", "指标",
                 "权重", "KPI", "评审因素", "评标", "评价标准")
_FORMAT_KW = ("格式", "模板", "排版", "字数", "页数", "命名", "装订", "签字", "签章",
              "盖章", "密封", "份数", "正本", "副本", "页边距", "字体", "目录",
              "递交", "提交", "投标文件组成", "封装", "标记")
_CONTENT_KW = ("内容", "方案", "报告", "总结", "计划", "清单", "交付", "成果", "实施",
               "服务", "功能", "性能", "架构", "安全", "培训", "售后", "验收", "说明", "阐述")
_INPUT_KW = ("依据", "资料", "数据", "附件", "资质", "资格", "证书", "认证", "营业执照",
             "许可证", "业绩", "财务", "社保", "纳税", "注册资金", "信誉", "信用",
             "参考", "来源", "证明", "提供")

_ITEM_PREFIX = re.compile(r"^\s*(?:[（(]?\d+[)）\.、]|[一二三四五六七八九十]+[、.]|[-*•·★▲]\s*)\s*")
_SCORE_RE = re.compile(r"(\d+(?:\.\d+)?)\s*分")
_SENT_SPLIT = re.compile(r"[；;\n\r]+")

# --- 细粒度拆点：把一条要求拆成可独立举证的原子检点 ---
# 枚举型：覆盖/包含 A、B、C 三方面 -> A / B / C 各一检点
_ENUM_RE = re.compile(
    r"(?:覆盖|包含|包括|涵盖|涉及|分为|围绕)\s*"
    r"([^，；。：:]{1,60}?(?:[、,，/]|以及|和|与|及)[^，；。：:]{1,60})"
    r"\s*(?:等|三?方面|三?部分|三?类|三?项|两?项|两?方面)?")
_ENUM_SPLIT = re.compile(r"[、,，/]|以及|和|与|及")
# 数值型：不少于5000字 / 至少3张图表 / 准确率100% / A4 / 3个月
_NUM_RE = re.compile(
    r"(不少于|不低于|不小于|至少|大于等于|≥|超过|不超过|至多|不高于|≤|准确率|比例|占比|误差)"
    r"\s*(\d+(?:\.\d+)?)\s*(%|％|字|张|页|分|个|人|万元|亿元|天|个月|小时|项|类)?")
_NUM_PLAIN = re.compile(r"\b(\d+(?:\.\d+)?)\s*(%|％|字|张|页|分|个|万元|亿元|月|天)\b")
# 并列强制：不得X / 禁止X / 严禁X / 必须X
_CLAUSE_SPLIT = re.compile(r"[；;，,＋+]|(?<=[^A-Za-z])(?:同时|并且|此外|另外)(?=[^A-Za-z])")
_NUM_WORDS = {
    "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5,
    "六": 6, "七": 7, "八": 8, "九": 9, "十": 10,
}
_STOP_CHARS = set("的了和与及或在为是对于并且以把被将按从到其对包含包括覆盖涵盖满足要求必须需要应当")


def canonical_type(rtype: Optional[str], default: str = "content") -> str:
    if not rtype:
        return default
    return TYPE_ALIASES.get(str(rtype).strip().lower(), default)


def classify_requirement(text: str) -> str:
    t = text.strip()
    if any(k in t for k in _MUST_KW):
        return "must"
    if any(k in t for k in _CRITERION_KW) or _SCORE_RE.search(t):
        return "criterion"
    if any(k in t for k in _FORMAT_KW):
        return "format"
    if any(k in t for k in _CONTENT_KW):
        return "content"
    if any(k in t for k in _INPUT_KW):
        return "input"
    return "content"


def _extract_weight(text: str, rtype: str) -> float:
    m = _SCORE_RE.search(text)
    if m:
        try:
            w = float(m.group(1))
            if w > 0:
                return w
        except ValueError:
            pass
    return DEFAULT_WEIGHTS.get(rtype, 1.0)


def parse_requirements(text: str, chapter: str = "") -> List["Requirement"]:
    """从招标文件文本启发式拆出需求条目（无需模型）。"""
    out: List[Requirement] = []
    for raw in _SENT_SPLIT.split(text or ""):
        line = raw.strip()
        if not line:
            continue
        line = _ITEM_PREFIX.sub("", line).strip()
        if len(line) < 4:
            continue
        rtype = classify_requirement(line)
        out.append(Requirement(
            id="",
            type=rtype,
            text=line,
            weight=_extract_weight(line, rtype),
            source=line[:80],
            chapter=chapter,
        ))
    return out


@dataclass
class CheckItem:
    """原子检点：一条要求拆出的、可独立举证的最小单元。"""
    id: str
    text: str               # 检点描述（可直接作为补写提示）
    kind: str = "keyword"   # enum | numeric | clause | keyword
    key: str = ""           # 举证锚点：枚举词 / 数值表达式 / 关键短语
    status: str = "missing"  # covered | missing
    score: float = 0.0
    evidence_ids: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return asdict(self)


def _clean_point(s: str) -> str:
    return re.sub(r"^[的是有并和及与，,。\s]+|[，,。\s]+$", "", s or "").strip()


def _clean_enum_part(p: str) -> str:
    """清洗枚举项：去掉修饰前缀/数量后缀，保留可举证的核心词。"""
    p = _clean_point(p)
    # 数量后缀：三方面/三个方面/两部分/三类/两项/等
    p = re.sub(
        r"(?:等|[两三四五六七八九十0-9]+个?(?:方面|部分|类|项|大块|板块|章节|模块|维度))$", "", p
    ).strip()
    p = re.sub(r"(?:等|三?方面|三?部分|三?类|三?项|两?项|两?方面|方面|部分|类|项)$", "", p).strip()
    # 前缀动词：覆盖/包含/包括/必须是/需提供 等 anchoring 残留
    p = re.sub(r"^(?:覆盖|包含|包括|涵盖|涉及|分为|围绕|提供|提交|具备|具有)\s*", "", p).strip()
    return _clean_point(p)


def split_requirement(text: str, req_id: str = "r") -> List[CheckItem]:
    """把一条要求拆成原子检点（零依赖启发式）。

    优先级：枚举列表 / 数值约束 / 并列分句；每项可独立举证。
    "验收标准：准确率100%，标注来源" 这类要求会拆成
    [准确率100%][标注来源] 多个检点，审阅据此逐点判定并给补写建议。
    """
    t = (text or "").strip()
    points: List[CheckItem] = []
    seen_keys: set = set()
    seq = 0

    def add(ptype: str, ptext: str, key: str = "") -> None:
        nonlocal seq
        ptext = _clean_point(ptext)
        k = _clean_point(key or ptext)
        if len(ptext) < 2 or not k or k in seen_keys:
            return
        seen_keys.add(k)
        seq += 1
        points.append(CheckItem(
            id=f"{req_id}-c{seq:02d}", text=ptext, kind=ptype, key=k))

    # 1) 枚举列表：取"覆盖/包含..."后紧跟的短语，按顿号/斜杠/和/与切，清洗后成点
    enum_found = False
    for m in _ENUM_RE.finditer(t):
        seg = m.group(1)
        parts = [_clean_enum_part(p) for p in _ENUM_SPLIT.split(seg)]
        parts = [p for p in parts if len(p) >= 2]
        if 2 <= len(parts) <= 8:
            enum_found = True
            for p in parts:
                add("enum", p, p)
    # 2) 数值约束：不少于5000字 / 准确率100% / 至少3张 / A4
    for nm in _NUM_RE.finditer(t):
        expr = f"{nm.group(1)}{nm.group(2)}{nm.group(3) or ''}"
        add("numeric", expr, expr)
    for nm in _NUM_PLAIN.finditer(t):
        expr = f"{nm.group(1)}{nm.group(2)}"
        add("numeric", expr, expr)
    # "A4 / PDF / Word / ISO9001 / K8s" 这类独立规格词也是可举证检点
    for spec in re.findall(r"[A-Z][A-Za-z0-9]{0,7}\d?", t):
        if len(spec) >= 2:
            add("numeric", spec, spec)
    # 3) 并列分句：逗号/分号/加号/同时切，去掉与本条同义的整体，避免整句充数。
    #    "全部数字标注来源与统计口径" -> [标注来源][统计口径] 这样的复合要点继续细拆。
    clauses = [c.strip() for c in _CLAUSE_SPLIT.split(t) if len(c.strip()) >= 4]
    # 罚则/后果分句不是"要写进正文的要点"，不计入举证
    penalty = ("否则", "违者", "一经发现", "一经查实", "逾期", "不予", "视为放弃", "责任自负")
    clauses = [c for c in clauses if c != t and not any(c.startswith(p) for p in penalty)]
    for c in clauses:
        if len(c) > 40:
            continue
        # 分句里若含"与/和/及"连接的两个短语（如 标注来源与统计口径），各成一点
        sub = [x.strip() for x in re.split(r"(?:与|和|及|以及)", c) if len(x.strip()) >= 2]
        if len(sub) >= 2:
            for s in sub:
                add("clause", s, s)
        else:
            add("clause", c, c)
    # 兜底：整句作为 keyword 检点
    if not points:
        add("keyword", t, t)
    return points


@dataclass
class Requirement:
    id: str
    text: str
    type: str = "content"
    weight: float = 2.0
    source: str = ""
    chapter: str = ""
    status: str = "missing"          # covered | partial | missing
    evidence_ids: List[str] = field(default_factory=list)
    score: float = 0.0
    meta: Dict = field(default_factory=dict)

    @property
    def mandatory(self) -> bool:
        return self.type == "must"

    @property
    def effective_weight(self) -> float:
        return float(self.weight) if self.weight and self.weight > 0 else DEFAULT_WEIGHTS.get(self.type, 1.0)

    def to_dict(self) -> Dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict) -> "Requirement":
        return cls(
            id=str(d.get("id", "")),
            text=str(d.get("text", "")),
            type=canonical_type(d.get("type"), "content"),
            weight=float(d.get("weight", 2.0)),
            source=str(d.get("source", "")),
            chapter=str(d.get("chapter", "")),
            status=str(d.get("status", "missing")),
            evidence_ids=list(d.get("evidence_ids") or []),
            score=float(d.get("score", 0.0)),
            meta=dict(d.get("meta") or {}),
        )


class RequirementLedger:
    def __init__(self, requirements: Optional[Sequence[Requirement]] = None):
        self.requirements: List[Requirement] = list(requirements or [])
        self._seq = len(self.requirements)
        for r in self.requirements:
            if r.id.startswith("r") and r.id[1:].isdigit():
                self._seq = max(self._seq, int(r.id[1:]))

    # ------------------------------------------------------------------ #
    # 增删查改
    # ------------------------------------------------------------------ #
    def add(
        self,
        text: str,
        type: Optional[str] = None,
        weight: Optional[float] = None,
        source: str = "",
        chapter: str = "",
        id: Optional[str] = None,
    ) -> Requirement:
        rtype = canonical_type(type or classify_requirement(text), "content")
        self._seq += 1
        rid = id or f"r{self._seq:04d}"
        req = Requirement(
            id=rid,
            text=text.strip(),
            type=rtype,
            weight=float(weight) if weight is not None else _extract_weight(text, rtype),
            source=source or text.strip()[:80],
            chapter=chapter,
        )
        self.requirements.append(req)
        return req

    def from_text(self, text: str, chapter: str = "") -> List[Requirement]:
        added = []
        for r in parse_requirements(text, chapter=chapter):
            added.append(self.add(
                r.text, type=r.type, weight=r.weight, source=r.source, chapter=r.chapter,
            ))
        return added

    def get(self, req_id: str) -> Optional[Requirement]:
        for r in self.requirements:
            if r.id == req_id:
                return r
        return None

    def list(self) -> List[Requirement]:
        return list(self.requirements)

    def by_type(self, rtype: str) -> List[Requirement]:
        return [r for r in self.requirements if r.type == rtype]

    def mandatory(self) -> List[Requirement]:
        return [r for r in self.requirements if r.mandatory]

    def assign_chapter(self, req_id: str, chapter: str) -> bool:
        r = self.get(req_id)
        if not r:
            return False
        r.chapter = chapter
        return True

    def aspects(self) -> List[str]:
        return [r.text for r in self.requirements if r.text.strip()]

    def weights(self) -> Dict[str, float]:
        return {r.id: r.effective_weight for r in self.requirements}

    def __len__(self) -> int:
        return len(self.requirements)

    # ------------------------------------------------------------------ #
    # 覆盖检查
    # ------------------------------------------------------------------ #
    def coverage(
        self,
        item_texts: Sequence[str],
        item_ids: Optional[Sequence[str]] = None,
        embed_fn=None,
        d: int = 64,
        threshold: float = 0.32,
        partial_ratio: float = 0.62,
        only_ids: Optional[Sequence[str]] = None,
    ) -> List[Dict]:
        """逐条需求找最匹配的上下文项，更新状态并返回覆盖明细。"""
        emb = embed_fn or default_embed
        ids = list(item_ids) if item_ids is not None else [f"i{k}" for k in range(len(item_texts))]
        H = [emb(t, d) for t in item_texts]
        only = set(only_ids) if only_ids is not None else None
        rows: List[Dict] = []
        for r in self.requirements:
            if only is not None and r.id not in only:
                continue
            g = emb(r.text, d)
            best_score, best_idx = 0.0, -1
            for k, (h, t) in enumerate(zip(H, item_texts)):
                s = hybrid_similarity(cosine(g, h), r.text, t)
                if s > best_score:
                    best_score, best_idx = s, k
            if best_score >= threshold:
                r.status = "covered"
            elif best_score >= threshold * partial_ratio:
                r.status = "partial"
            else:
                r.status = "missing"
            r.score = round(best_score, 4)
            r.evidence_ids = [ids[best_idx]] if best_idx >= 0 and r.status != "missing" else []
            rows.append({
                "id": r.id,
                "type": r.type,
                "text": r.text,
                "weight": r.effective_weight,
                "status": r.status,
                "score": r.score,
                "evidence_ids": r.evidence_ids,
                "chapter": r.chapter,
            })
        return rows

    # ------------------------------------------------------------------ #
    # 细粒度覆盖：要求拆点 + 逐点举证
    # ------------------------------------------------------------------ #
    def _point_evidence(
        self,
        point: CheckItem,
        texts: Sequence[str],
        ids: Sequence[str],
        emb,
        vecs: Sequence,
        d: int,
        threshold: float,
    ) -> Dict:
        """为单个检点独立找证据。字面锚点优先，语义兜底。"""
        key = point.key
        best_idx, best_score = -1, 0.0

        if point.kind == "numeric":
            # 数值约束必须字面出现（含归一：1.2亿 vs 120000000）
            from .facts import normalize_value
            key_norm = normalize_value(key)
            for k, t in enumerate(texts):
                tn = normalize_value(t)
                if key in t or (key_norm and key_norm in tn and key_norm != key):
                    best_idx, best_score = k, 1.0
                    break
                s = hybrid_similarity(cosine(emb(key, d), vecs[k]), key, t)
                if s > best_score:
                    best_score, best_idx = s, k
        else:
            # 字面锚点：检点核心词是否出现在证据里
            core = _clean_point(key)
            literal_hit = -1
            for k, t in enumerate(texts):
                if core and core in t:
                    literal_hit = k
                    break
            if literal_hit >= 0:
                best_idx, best_score = literal_hit, 1.0
            else:
                g = emb(key, d)
                for k, (v, t) in enumerate(zip(vecs, texts)):
                    s = hybrid_similarity(cosine(g, v), key, t)
                    if s > best_score:
                        best_score, best_idx = s, k

        covered = best_score >= threshold or (
            point.kind == "numeric" and best_idx >= 0 and best_score >= 0.99)
        return {
            "id": point.id,
            "text": point.text,
            "kind": point.kind,
            "key": key,
            "status": "covered" if covered else "missing",
            "score": round(best_score, 4),
            "evidence_id": ids[best_idx] if best_idx >= 0 and covered else "",
            "evidence_text": texts[best_idx][:60] if best_idx >= 0 and covered else "",
        }

    def coverage_detailed(
        self,
        item_texts: Sequence[str],
        item_ids: Optional[Sequence[str]] = None,
        embed_fn=None,
        d: int = 64,
        threshold: float = 0.32,
        only_ids: Optional[Sequence[str]] = None,
    ) -> List[Dict]:
        """细粒度覆盖：每条要求拆成原子检点，逐点举证后聚合状态。

        返回每行含 `checklist`（逐点状态/证据）、`points_total/covered`、
        `suggest`（缺点的补写建议）。同时更新 Requirement.status/score。
        """
        emb = embed_fn or default_embed
        ids = list(item_ids) if item_ids is not None else [f"i{k}" for k in range(len(item_texts))]
        vecs = [emb(t, d) for t in item_texts]
        only = set(only_ids) if only_ids is not None else None
        rows: List[Dict] = []
        for r in self.requirements:
            if only is not None and r.id not in only:
                continue
            points = split_requirement(r.text, req_id=r.id)
            checks = [
                self._point_evidence(p, item_texts, ids, emb, vecs, d, threshold)
                for p in points
            ]
            total = len(checks)
            covered_n = sum(1 for c in checks if c["status"] == "covered")
            ratio = covered_n / max(1, total)
            if ratio >= 0.999:
                status = "covered"
            elif ratio > 0:
                status = "partial"
            else:
                status = "missing"
            r.status = status
            r.score = round(ratio, 4)
            r.evidence_ids = [c["evidence_id"] for c in checks if c["evidence_id"]]
            r.meta["checks"] = checks
            missing = [c for c in checks if c["status"] != "covered"]
            suggest = ""
            if missing:
                misses = "、".join(c["text"] for c in missing[:4])
                suggest = f"补写要点：{misses}"
            rows.append({
                "id": r.id, "type": r.type, "text": r.text,
                "weight": r.effective_weight, "status": status,
                "score": r.score, "evidence_ids": r.evidence_ids,
                "chapter": r.chapter,
                "checklist": checks,
                "points_total": total, "points_covered": covered_n,
                "suggest": suggest,
            })
        return rows

    def coverage_summary(self) -> Dict:
        by_type: Dict[str, Dict[str, int]] = {}
        for r in self.requirements:
            bucket = by_type.setdefault(r.type, {"total": 0, "covered": 0, "partial": 0, "missing": 0})
            bucket["total"] += 1
            bucket[r.status] = bucket.get(r.status, 0) + 1
        total = len(self.requirements)
        covered = sum(1 for r in self.requirements if r.status == "covered")
        mandatory_missing = [r.id for r in self.mandatory() if r.status != "covered"]
        return {
            "total": total,
            "covered": covered,
            "partial": sum(1 for r in self.requirements if r.status == "partial"),
            "missing": sum(1 for r in self.requirements if r.status == "missing"),
            "must_total": len(self.mandatory()),
            "must_missing": mandatory_missing,
            "mandatory_total": len(self.mandatory()),
            "mandatory_missing": mandatory_missing,
            "by_type": by_type,
        }

    def gaps(self) -> List[Dict]:
        return [
            {"id": r.id, "type": r.type, "text": r.text, "status": r.status,
             "score": r.score, "chapter": r.chapter}
            for r in self.requirements if r.status != "covered"
        ]

    # ------------------------------------------------------------------ #
    # 导出：响应矩阵 / 偏离表
    # ------------------------------------------------------------------ #
    def matrix_rows(self) -> List[Dict]:
        return [{
            "id": r.id,
            "type": r.type,
            "requirement": r.text,
            "weight": r.effective_weight,
            "status": r.status,
            "score": r.score,
            "evidence": ",".join(r.evidence_ids),
            "chapter": r.chapter,
        } for r in self.requirements]

    def to_markdown(self) -> str:
        lines = [
            "| 需求ID | 类型 | 需求原文 | 权重 | 状态 | 证据 | 章节 |",
            "|---|---|---|---|---|---|---|",
        ]
        for row in self.matrix_rows():
            text = row["requirement"].replace("|", "\\|")
            lines.append(
                f"| {row['id']} | {row['type']} | {text} | {row['weight']:.1f} | "
                f"{row['status']} | {row['evidence']} | {row['chapter']} |"
            )
        return "\n".join(lines)

    def export_csv(self, path: str) -> str:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8-sig", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=[
                "id", "type", "requirement", "weight", "status", "score", "evidence", "chapter",
            ])
            w.writeheader()
            for row in self.matrix_rows():
                w.writerow(row)
        return str(p)

    # ------------------------------------------------------------------ #
    # 序列化
    # ------------------------------------------------------------------ #
    def to_list(self) -> List[Dict]:
        return [r.to_dict() for r in self.requirements]

    @classmethod
    def from_list(cls, rows: Sequence[Dict]) -> "RequirementLedger":
        return cls([Requirement.from_dict(r) for r in rows or []])
