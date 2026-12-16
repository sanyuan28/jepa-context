"""LongTaskContext：通用长任务（办公文档/报告/方案/标书等）的任务级上下文管理器。

把已有能力（JEPA 供需几何 / pack / 摘要 / guard）与长任务需要的结构组合：
    - TaskStore          跨天持久化、检查点、决策日志
    - RequirementLedger  结构化要求台账（硬性约束 pinned、标准权重、覆盖矩阵）
    - OutlinePlan        章节/文档结构 + 要求归属 + token 预算
    - FactLedger         事实抽取、冲突检测、跨章一致性修正
    - KnowledgeBase      标题感知分块 + BM25/语义混合检索
    - 可逆分层摘要       summary 记录 source_ids，expand() 还原原文
    - review()           终稿前覆盖闸门（硬性约束 100% / 验收标准覆盖 / 事实冲突）
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .embed import embed as default_embed
from .facts import FactLedger
from .kb import KnowledgeBase
from .ledger import RequirementLedger
from .manager import ContextItem, JepaContextManager
from .outline import OutlinePlan
from .summarize import summarize_texts
from .taskstore import TaskStore
from .tokens import estimate_items_tokens, estimate_tokens

_SHARED_ROLES = {"system", "requirement", "company", "qualification", "input", "reference",
                 "shared", "memory", "checkpoint"}


def _item_to_dict(it: ContextItem, archived: bool = False) -> Dict:
    meta = dict(it.meta)
    if archived:
        meta["archived"] = True
    return {
        "id": it.id,
        "text": it.text,
        "role": it.role,
        "created": it.created,
        "pinned": it.pinned,
        "meta": meta,
    }


class LongTaskContext:
    def __init__(
        self,
        task_id: str = "default",
        root: str = ".jepa-ctx",
        goal: str = "",
        semantic: bool = False,
        d: int = 64,
        dup_threshold: float = 0.92,
    ):
        self.task_id = task_id
        self.root = str(root)
        self.store = TaskStore(task_id, root=root).ensure()
        self.mgr = JepaContextManager(d=d, dup_threshold=dup_threshold, semantic=semantic)
        self.ledger = RequirementLedger()
        self.outline = OutlinePlan()
        self.facts = FactLedger()
        self.kb = KnowledgeBase(d=d)
        self.created = time.time()
        self._archive: Dict[str, Dict] = {}
        if goal:
            self.mgr.set_goal(goal)

    # ------------------------------------------------------------------ #
    # 生命周期：打开 / 保存 / 恢复
    # ------------------------------------------------------------------ #
    @classmethod
    def open(cls, task_id: str = "default", root: str = ".jepa-ctx", **kwargs) -> "LongTaskContext":
        store = TaskStore(task_id, root=root)
        meta = store.load_meta()
        ctx = cls(
            task_id=task_id,
            root=root,
            goal=str(meta.get("goal", "")),
            semantic=bool(meta.get("semantic", kwargs.get("semantic", False))),
            d=int(meta.get("d", kwargs.get("d", 64))),
            dup_threshold=float(meta.get("dup_threshold", kwargs.get("dup_threshold", 0.92))),
        )
        ctx.created = float(meta.get("created", ctx.created))
        for row in store.load_items():
            meta_i = dict(row.get("meta") or {})
            it = ContextItem(
                id=row.get("id") or "",
                text=row.get("text", ""),
                role=row.get("role", "context"),
                created=float(row.get("created", time.time())),
                pinned=bool(row.get("pinned", False)),
                meta=meta_i,
            )
            if meta_i.get("archived"):
                ctx._archive[it.id] = _item_to_dict(it, archived=True)
            else:
                ctx.mgr.items.append(it)
        ctx.ledger = RequirementLedger.from_list(store.load_requirements())
        ctx.outline = OutlinePlan.from_dict(store.load_outline())
        ctx.facts = FactLedger.from_list(store.load_facts())
        ctx.kb = KnowledgeBase.from_list(store.load_kb(), d=ctx.mgr.d)
        ctx._seq_sync()
        return ctx

    def _seq_sync(self) -> None:
        """把 manager 的序号推进到已有 id 之后，避免 id 冲突。"""
        max_n = 0
        for it in list(self.mgr.items) + [ContextItem(**{k: v for k, v in r.items() if k in
                                                          ("id", "text", "role", "created", "pinned", "meta")})
                                          for r in self._archive.values()]:
            if it.id.startswith("c") and it.id[1:].isdigit():
                max_n = max(max_n, int(it.id[1:]))
        self.mgr._seq = max(self.mgr._seq, max_n)

    def _all_item_dicts(self) -> List[Dict]:
        rows = [_item_to_dict(it) for it in self.mgr.items]
        rows.extend(dict(r) for r in self._archive.values())
        return rows

    def save(self) -> None:
        self.store.save_meta({
            "goal": self.mgr.goal,
            "semantic": self.mgr.semantic,
            "d": self.mgr.d,
            "dup_threshold": self.mgr.dup_threshold,
            "created": self.created,
        })
        self.store.save_items(self._all_item_dicts())
        self.store.save_requirements(self.ledger.to_list())
        self.store.save_outline(self.outline.to_dict())
        self.store.save_facts(self.facts.to_list())
        self.store.save_kb(self.kb.to_list())

    def status(self) -> Dict:
        active = self.mgr.items
        evidence = [i for i in active if i.role != "requirement"]
        return {
            "task_id": self.task_id,
            "root": self.root,
            "goal": self.mgr.goal,
            "semantic": self.mgr.semantic,
            "items": len(active),
            "archived": len(self._archive),
            "tokens": estimate_items_tokens([i.text for i in active]),
            "evidence_tokens": estimate_items_tokens([i.text for i in evidence]),
            "requirements": self.ledger.coverage_summary(),
            "sections": len(self.outline.sections),
            "facts": len(self.facts.facts),
            "fact_conflicts": len(self.facts.conflicts()),
            "kb_chunks": len(self.kb.chunks),
            "checkpoints": len(self.store.list_checkpoints()),
        }

    # ------------------------------------------------------------------ #
    # 上下文项
    # ------------------------------------------------------------------ #
    def add_item(
        self,
        text: str,
        role: str = "context",
        section: str = "",
        pinned: bool = False,
        source: str = "",
        shared: bool = False,
        id: Optional[str] = None,
    ) -> str:
        cid = self.mgr.add(
            text, role=role, id=id, pinned=pinned,
            section=section, source=source, shared=shared,
        )
        self.save()
        return cid

    def add_items(
        self,
        texts: Sequence[str],
        role: str = "context",
        section: str = "",
        pinned: bool = False,
        source: str = "",
        shared: bool = False,
    ) -> List[str]:
        ids = []
        for t in texts:
            ids.append(self.mgr.add(
                t, role=role, pinned=pinned, section=section, source=source, shared=shared,
            ))
        self.save()
        return ids

    def set_goal(self, goal: str) -> None:
        self.mgr.set_goal(goal)
        self.save()

    def evidence_items(self, include_requirement: bool = False) -> List[ContextItem]:
        if include_requirement:
            return list(self.mgr.items)
        return [i for i in self.mgr.items if i.role != "requirement"]

    def _embed_for(self, texts: Sequence[str]):
        if self.mgr.semantic:
            return self.mgr._make_embed(list(texts))
        return default_embed

    # ------------------------------------------------------------------ #
    # 需求台账
    # ------------------------------------------------------------------ #
    def add_requirement(
        self,
        text: str,
        type: Optional[str] = None,
        weight: Optional[float] = None,
        source: str = "",
        chapter: str = "",
    ):
        req = self.ledger.add(text, type=type, weight=weight, source=source, chapter=chapter)
        self._pin_requirement(req)
        self.save()
        return req

    def add_requirements_from_text(self, text: str, chapter: str = "") -> List:
        reqs = self.ledger.from_text(text, chapter=chapter)
        for r in reqs:
            self._pin_requirement(r)
        self.save()
        return reqs

    def _pin_requirement(self, req) -> None:
        """硬性约束自动作为 pinned 上下文项常驻，任何打包都不会丢。"""
        if not req.mandatory:
            return
        pid = f"req-{req.id}"
        if any(i.id == pid for i in self.mgr.items):
            return
        self.mgr.add(
            req.text, role="requirement", id=pid, pinned=True,
            requirement_id=req.id, shared=True, source=req.source or "tender",
        )

    def assign_requirements(self, section_id: str, req_ids: Sequence[str]) -> bool:
        ok = self.outline.assign(section_id, req_ids)
        sec = self.outline.get(section_id)
        for rid in req_ids:
            req = self.ledger.get(rid)
            if req is not None and sec is not None:
                req.chapter = section_id
        self.save()
        return ok

    def coverage(self, only_ids: Optional[Sequence[str]] = None, detailed: bool = True) -> Dict:
        """覆盖检查；detailed=True 走逐检点举证（带 checklist/suggest）。"""
        evidence = self.evidence_items()
        texts = [i.text for i in evidence]
        ids = [i.id for i in evidence]
        fn = self._embed_for(texts + [r.text for r in self.ledger.requirements])
        cov_fn = self.ledger.coverage_detailed if detailed else self.ledger.coverage
        rows = cov_fn(texts, ids, embed_fn=fn, d=self.mgr.d, only_ids=only_ids)
        self.save()
        return {"rows": rows, "summary": self.ledger.coverage_summary(), "detailed": detailed}

    def export_coverage(self, path: str) -> str:
        return self.ledger.export_csv(path)

    # ------------------------------------------------------------------ #
    # 章节树
    # ------------------------------------------------------------------ #
    def set_outline_from_markdown(self, text: str) -> List:
        self.outline = OutlinePlan()
        secs = self.outline.from_markdown(text)
        self.save()
        return secs

    def add_section(self, title: str, level: int = 1, parent: Optional[str] = None,
                    requirement_ids: Optional[Sequence[str]] = None):
        sec = self.outline.add_section(title, level=level, parent=parent,
                                       requirement_ids=requirement_ids)
        self.save()
        return sec

    def allocate_budget(self, total_tokens: int, min_tokens: int = 200) -> Dict[str, int]:
        alloc = self.outline.allocate(total_tokens, ledger=self.ledger, min_tokens=min_tokens)
        self.save()
        return alloc

    # ------------------------------------------------------------------ #
    # 章节工作集打包
    # ------------------------------------------------------------------ #
    def _section_candidates(self, section_id: str) -> List[ContextItem]:
        path_ids = {s.id for s in self.outline.path(section_id)}
        out = []
        for it in self.mgr.items:
            sec = it.meta.get("section") or ""
            if it.pinned or it.meta.get("shared") or it.role in _SHARED_ROLES:
                out.append(it)
            elif sec in path_ids:
                out.append(it)
            elif not sec and it.role != "summary":
                out.append(it)
            elif it.role == "summary" and (not sec or sec in path_ids):
                out.append(it)
        return out

    def pack_section(
        self,
        section_id: str,
        budget: int = 8,
        max_tokens: Optional[int] = None,
        guarded: bool = True,
    ) -> Dict:
        sec = self.outline.get(section_id)
        if sec is None:
            raise KeyError(f"unknown section: {section_id}")
        goal_info = self.outline.section_goal(section_id, ledger=self.ledger)
        candidates = self._section_candidates(section_id)

        temp = JepaContextManager(
            d=self.mgr.d, dup_threshold=self.mgr.dup_threshold, semantic=self.mgr.semantic,
        )
        temp.set_goal(goal_info["goal"], aspects=goal_info["aspects"])
        for it in candidates:
            temp.add(it.text, role=it.role, id=it.id, pinned=it.pinned, **it.meta)
        res = temp.pack(budget=budget, guarded=guarded, max_tokens=max_tokens)

        # 章节需求覆盖
        req_ids = sec.requirement_ids
        cov_rows: List[Dict] = []
        cov_summary = None
        if req_ids:
            evidence = [i for i in res.selected if i.role != "requirement"]
            texts = [i.text for i in evidence]
            ids = [i.id for i in evidence]
            req_texts = [self.ledger.get(r).text for r in req_ids if self.ledger.get(r)]
            fn = temp._make_embed(texts + req_texts + goal_info["aspects"])
            cov_rows = self.ledger.coverage(
                texts, ids, embed_fn=fn, d=self.mgr.d, only_ids=req_ids,
            )
            cov_summary = {
                "total": len(req_ids),
                "covered": sum(1 for r in cov_rows if r["status"] == "covered"),
                "partial": sum(1 for r in cov_rows if r["status"] == "partial"),
                "missing": sum(1 for r in cov_rows if r["status"] == "missing"),
            }
        sec.status = "drafting"
        out = {
            "section": sec.to_dict(),
            "goal": goal_info["goal"],
            "aspects": goal_info["aspects"],
            "selected": [{
                "id": i.id, "role": i.role, "text": i.text, "pinned": i.pinned,
                "section": i.meta.get("section", ""), "shared": bool(i.meta.get("shared", False)),
            } for i in res.selected],
            "dropped": len(res.dropped),
            "rendered": res.render(),
            "before": res.before.as_dict(),
            "after": res.after.as_dict(),
            "tokens_before": res.tokens_before,
            "tokens_after": res.tokens_after,
            "guarded_swaps": res.guarded_swaps,
            "coverage": cov_rows,
            "coverage_summary": cov_summary,
        }
        self.store.log_decision({
            "type": "section_pack", "section": section_id,
            "selected": [i.id for i in res.selected],
            "dropped": len(res.dropped),
            "tokens": [res.tokens_before, res.tokens_after],
            "sigma": [res.before.sigma, res.after.sigma],
        })
        self.save()
        return out

    # ------------------------------------------------------------------ #
    # 可逆分层摘要
    # ------------------------------------------------------------------ #
    def summarize(
        self,
        max_tokens: int = 200,
        goal: Optional[str] = None,
        section: Optional[str] = None,
    ) -> Dict:
        before = self.mgr.diagnose()
        targets = [
            i for i in self.mgr.items
            if not i.pinned and i.role != "requirement"
            and (section is None or i.meta.get("section") == section)
        ]
        if not targets:
            return {"mode": "noop", "summary": "", "summary_id": None, "source_ids": [],
                    "before": before.as_dict(), "after": before.as_dict(),
                    "tokens_before": estimate_items_tokens([i.text for i in self.mgr.items]),
                    "tokens_after": estimate_items_tokens([i.text for i in self.mgr.items])}

        # 有损操作前自动落检查点
        ckpt = f"auto-pre-summarize-{int(time.time() * 1000)}"
        self.checkpoint(ckpt)

        texts = [i.text for i in targets]
        aspects = [r.text for r in self.ledger.requirements] or self.mgr._aspects()
        fn = self.mgr._make_embed(texts + aspects)
        res = summarize_texts(
            texts, goal or self.mgr.goal or "context",
            max_tokens=max_tokens, d=self.mgr.d, embed_fn=fn,
        )
        source_ids = [i.id for i in targets]
        self.mgr._seq += 1
        summary_item = ContextItem(
            id=f"sum{self.mgr._seq:04d}",
            text=res["summary"],
            role="summary",
            meta={
                "section": section or "",
                "source_ids": source_ids,
                "mode": res["mode"],
                "from": len(targets),
                "shared": section is None,
            },
        )
        tokens_before = estimate_items_tokens([i.text for i in self.mgr.items])
        for it in targets:
            self._archive[it.id] = _item_to_dict(it, archived=True)
            self._archive[it.id]["meta"]["archived_by"] = summary_item.id
            if it in self.mgr.items:
                self.mgr.items.remove(it)
        self.mgr.items.append(summary_item)
        after = self.mgr.diagnose()
        self.store.log_decision({
            "type": "summarize", "section": section or "", "summary_id": summary_item.id,
            "source_ids": source_ids, "mode": res["mode"],
            "tokens": [tokens_before, estimate_items_tokens([i.text for i in self.mgr.items])],
        })
        self.save()
        return {
            "mode": res["mode"],
            "summary": res["summary"],
            "sentences": res.get("sentences", []),
            "summary_id": summary_item.id,
            "source_ids": source_ids,
            "before": before.as_dict(),
            "after": after.as_dict(),
            "tokens_before": tokens_before,
            "tokens_after": estimate_items_tokens([i.text for i in self.mgr.items]),
        }

    def expand(self, summary_id: str) -> Dict:
        """把 summary 还原为原始条目（可逆压缩）。"""
        target = next((i for i in self.mgr.items if i.id == summary_id), None)
        if target is None or target.role != "summary":
            return {"ok": False, "restored_ids": [], "error": "summary not found"}
        source_ids = list(target.meta.get("source_ids") or [])
        restored: List[str] = []
        pos = self.mgr.items.index(target)
        for sid in source_ids:
            row = self._archive.pop(sid, None)
            if row is None:
                continue
            meta = dict(row.get("meta") or {})
            meta.pop("archived", None)
            meta.pop("archived_by", None)
            it = ContextItem(
                id=row["id"], text=row["text"], role=row.get("role", "context"),
                created=float(row.get("created", time.time())),
                pinned=bool(row.get("pinned", False)), meta=meta,
            )
            self.mgr.items.insert(pos, it)
            pos += 1
            restored.append(sid)
        self.mgr.items.remove(target)
        self.store.log_decision({"type": "expand", "summary_id": summary_id, "restored": restored})
        self.save()
        return {"ok": True, "restored_ids": restored, "restored": len(restored)}

    # ------------------------------------------------------------------ #
    # 事实台账
    # ------------------------------------------------------------------ #
    def add_fact(self, entity: str, attribute: str, value: str, unit: str = "",
                 source_id: str = "", chapter: str = ""):
        f = self.facts.add(entity, attribute, value, unit=unit,
                           source_id=source_id, chapter=chapter)
        self.save()
        return f

    def extract_facts(self, text: str, source_id: str = "", chapter: str = "") -> List:
        added = self.facts.extract(text, source_id=source_id, chapter=chapter)
        self.save()
        return added

    def fact_conflicts(self) -> List[Dict]:
        return self.facts.conflicts()

    def fact_check(self, texts: Optional[Sequence[str]] = None) -> Dict:
        conflicts = self.facts.conflicts()
        out: Dict[str, Any] = {
            "ok": not conflicts,
            "conflicts": conflicts,
            "canonical": self.facts.canonical_map(),
        }
        if texts is not None:
            fixed, total = [], 0
            for t in texts:
                nt, n = self.facts.propagate(t)
                fixed.append(nt)
                total += n
            out["texts"] = fixed
            out["replacements"] = total
        return out

    # ------------------------------------------------------------------ #
    # 素材知识库
    # ------------------------------------------------------------------ #
    def ingest(self, text: str, source: str = "", namespace: str = "general",
               max_chars: int = 400) -> List[str]:
        ids = self.kb.add_document(text, source=source, namespace=namespace, max_chars=max_chars)
        self.save()
        return ids

    def ingest_file(self, path: str, source: str = "", namespace: str = "general",
                    max_chars: int = 400) -> List[str]:
        """直接读文件（txt/md/csv/jsonl/pdf/docx）分块入库。"""
        ids = self.kb.ingest_file(path, source=source, namespace=namespace, max_chars=max_chars)
        self.save()
        return ids

    def search_kb(self, query: str, namespace: Optional[str] = None, top_k: int = 5) -> List[Dict]:
        return self.kb.search(query, namespace=namespace, top_k=top_k)

    def set_embed_fn(self, embed_fn) -> None:
        """切换知识库嵌入后端（自动失效向量缓存）。"""
        self.kb.set_embed_fn(embed_fn)

    # ------------------------------------------------------------------ #
    # 覆盖闸门 / 审阅
    # ------------------------------------------------------------------ #
    def review(self, scoring_threshold: float = 0.8, detailed: bool = True) -> Dict:
        """终稿覆盖闸门。

        detailed=True（默认）走细粒度举证：每条要求拆成原子检点逐点核对，
        缺口带出具体补写建议（checklist/suggest）；False 退回整体相似度判定。
        """
        evidence = self.evidence_items()
        texts = [i.text for i in evidence]
        ids = [i.id for i in evidence]
        req_texts = [r.text for r in self.ledger.requirements]
        fn = self._embed_for(texts + req_texts)
        if detailed:
            rows = self.ledger.coverage_detailed(texts, ids, embed_fn=fn, d=self.mgr.d)
        else:
            rows = self.ledger.coverage(texts, ids, embed_fn=fn, d=self.mgr.d)
        summary = self.ledger.coverage_summary()

        criteria = self.ledger.by_type("criterion")
        criterion_covered = sum(1 for r in criteria if r.status == "covered")
        criterion_cov = (criterion_covered / len(criteria)) if criteria else 1.0

        gaps: List[Dict] = []
        row_by_id = {r["id"]: r for r in rows}
        for r in self.ledger.requirements:
            if r.status == "covered":
                continue
            hint = {
                "must": "硬性约束未满足：必须明确响应并保留在上下文中",
                "input": "缺少依据/资料：补充对应数据、证书、业绩或引用材料",
                "criterion": "验收/评分标准未覆盖：按标准要点补充内容",
                "format": "格式/提交要求未确认：核对模板、字数、命名、签章与截止时间",
                "content": "交付内容未覆盖：补充对应方案、报告或成果说明",
            }.get(r.type, "补充对应内容")
            gap = {
                "id": r.id, "type": r.type, "text": r.text, "status": r.status,
                "score": r.score, "chapter": r.chapter, "hint": hint,
            }
            dr = row_by_id.get(r.id, {})
            if detailed and dr:
                gap["suggest"] = dr.get("suggest", "")
                gap["checklist"] = dr.get("checklist", [])
                gap["points_total"] = dr.get("points_total", 0)
                gap["points_covered"] = dr.get("points_covered", 0)
            gaps.append(gap)

        conflicts = self.facts.conflicts()
        must_missing = summary.get("must_missing", summary.get("mandatory_missing", []))
        must_ok = len(must_missing) == 0
        criterion_ok = criterion_cov >= scoring_threshold
        passed = must_ok and criterion_ok and not conflicts
        total_points = sum(r.get("points_total", 0) for r in rows)
        covered_points = sum(r.get("points_covered", 0) for r in rows)
        out = {
            "passed": passed,
            "must_ok": must_ok,
            "mandatory_ok": must_ok,
            "criterion_ok": criterion_ok,
            "scoring_ok": criterion_ok,
            "criterion_coverage": round(criterion_cov, 3),
            "scoring_coverage": round(criterion_cov, 3),
            "criterion_threshold": scoring_threshold,
            "scoring_threshold": scoring_threshold,
            "detailed": detailed,
            "points_total": total_points,
            "points_covered": covered_points,
            "points_coverage": round(covered_points / max(1, total_points), 3),
            "summary": summary,
            "gaps": gaps,
            "conflicts": conflicts,
            "rows": rows,
        }
        self.store.log_decision({
            "type": "review", "passed": passed,
            "gaps": len(gaps), "conflicts": len(conflicts),
            "criterion_coverage": out["criterion_coverage"],
        })
        self.save()
        return out

    # ------------------------------------------------------------------ #
    # 检查点
    # ------------------------------------------------------------------ #
    def _snapshot(self) -> Dict:
        return {
            "meta": {"goal": self.mgr.goal, "semantic": self.mgr.semantic,
                     "d": self.mgr.d, "dup_threshold": self.mgr.dup_threshold,
                     "created": self.created},
            "items": self._all_item_dicts(),
            "requirements": self.ledger.to_list(),
            "outline": self.outline.to_dict(),
            "facts": self.facts.to_list(),
            "kb": self.kb.to_list(),
        }

    def checkpoint(self, name: Optional[str] = None) -> Dict:
        name = name or f"ckpt-{int(time.time() * 1000)}"
        path = self.store.save_checkpoint(name, self._snapshot())
        self.store.log_decision({"type": "checkpoint", "name": name})
        return {"name": name, "path": path}

    def restore_checkpoint(self, name: str) -> bool:
        snap = self.store.load_checkpoint(name)
        if not snap:
            return False
        meta = snap.get("meta") or {}
        self.mgr = JepaContextManager(
            d=int(meta.get("d", 64)),
            dup_threshold=float(meta.get("dup_threshold", 0.92)),
            semantic=bool(meta.get("semantic", False)),
        )
        self.mgr.set_goal(str(meta.get("goal", "")))
        self.created = float(meta.get("created", self.created))
        self._archive = {}
        for row in snap.get("items", []):
            meta_i = dict(row.get("meta") or {})
            it = ContextItem(
                id=row.get("id") or "", text=row.get("text", ""),
                role=row.get("role", "context"),
                created=float(row.get("created", time.time())),
                pinned=bool(row.get("pinned", False)), meta=meta_i,
            )
            if meta_i.get("archived"):
                self._archive[it.id] = _item_to_dict(it, archived=True)
            else:
                self.mgr.items.append(it)
        self.ledger = RequirementLedger.from_list(snap.get("requirements", []))
        self.outline = OutlinePlan.from_dict(snap.get("outline", {}))
        self.facts = FactLedger.from_list(snap.get("facts", []))
        self.kb = KnowledgeBase.from_list(snap.get("kb", []), d=self.mgr.d)
        self._seq_sync()
        self.store.log_decision({"type": "restore", "name": name})
        self.save()
        return True

    def list_checkpoints(self) -> List[Dict]:
        return self.store.list_checkpoints()
