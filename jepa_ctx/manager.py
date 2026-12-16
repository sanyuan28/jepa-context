"""JepaContextManager —— 供 Agent 直接调用的上下文管理器。

核心算子
--------
diagnose()  供需几何诊断：k < q 即上下文相对任务坍缩
pack()      INTACT 风格「意图直达上下文」算子：不枚举子集，直接按目标选择
compact()   SADL 风格按需干预：仅当供给不足时对原始上下文 H 动刀（去重/保多样）
"""

from __future__ import annotations

import hashlib
import re
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

from .embed import embed, split_aspects, hybrid_similarity
from .geometry import Geometry, diagnose
from .linalg import cosine, effective_rank
from .tokens import estimate_tokens, estimate_items_tokens
from .embedders import CorpusSemanticEmbedder
from .summarize import summarize_texts

_SENT_SPLIT = re.compile(r"[。！？;；\n\r]+|(?<=[.!?])\s+")


def merge_cluster_texts(
    texts: Sequence[str], d: int = 64, dup: float = 0.92, max_len: int = 400
) -> str:
    """对近重复簇做抽取式合并：保留各文本中互不重复的句子，拼成一条更完整的新条目。

    不调用模型，但比「只留一个代表」保留更多细节（近似 abstractive 合并）。
    """
    sentences: List[str] = []
    for t in texts:
        for s in _SENT_SPLIT.split(t):
            s = s.strip(" ，,、")
            if len(s) >= 4:
                sentences.append(s)
    kept: List[str] = []
    kept_vecs: List[List[float]] = []
    for s in sentences:
        vs = embed(s, d)
        if any(cosine(vs, kv) >= dup for kv in kept_vecs):
            continue
        kept.append(s)
        kept_vecs.append(vs)
    out = "；".join(kept) if kept else texts[0]
    if len(out) > max_len:
        out = out[:max_len] + "…"
    return out


@dataclass
class ContextItem:
    id: str
    text: str
    role: str = "user"
    created: float = field(default_factory=time.time)
    pinned: bool = False          # 常驻项（系统指令/硬约束），永不被裁剪
    meta: Dict = field(default_factory=dict)


@dataclass
class PackResult:
    selected: List[ContextItem]
    dropped: List[ContextItem]
    before: Geometry
    after: Geometry
    intent_scores: Dict[str, float]
    guarded_swaps: int
    tokens_before: int = 0
    tokens_after: int = 0

    def render(self, header: bool = True) -> str:
        lines = []
        if header:
            lines.append("[PACKED CONTEXT · jepa-context]")
        for it in self.selected:
            lines.append(f"[{it.role}] {it.text}")
        return "\n".join(lines)

    def as_dict(self) -> dict:
        return {
            "selected_ids": [i.id for i in self.selected],
            "dropped_ids": [i.id for i in self.dropped],
            "before": self.before.as_dict(),
            "after": self.after.as_dict(),
            "intent_scores": self.intent_scores,
            "guarded_swaps": self.guarded_swaps,
            "tokens_before": self.tokens_before,
            "tokens_after": self.tokens_after,
        }


class JepaContextManager:
    def __init__(
        self,
        d: int = 64,
        dup_threshold: float = 0.92,
        w_relevance: float = 1.0,
        w_diversity: float = 0.8,
        semantic: bool = False,
    ):
        self.d = d
        self.dup_threshold = dup_threshold
        self.w_relevance = w_relevance
        self.w_diversity = w_diversity
        self.semantic = semantic
        self.items: List[ContextItem] = []
        self.goal: str = ""
        self.aspects: Optional[List[str]] = None
        self._seq = 0
        self._sem_cache_key: Optional[str] = None
        self._sem_cache_fn = None
        # 逐文本向量缓存：text 指纹未变则复用（多轮对话里 system/重复消息零重算）
        self._vec_cache: Dict[str, List[float]] = {}
        self._embed_fp: str = ""
        # 诊断指纹：item 集合 + goal + aspects 的指纹，未变则跳过整个几何计算
        self._diag_fp: str = ""
        self._diag_cache: Optional[Geometry] = None

    def _make_embed(self, fit_texts: Sequence[str]):
        """语义模式下在当前语料上拟合共现嵌入；否则用默认特征哈希。

        同一语料（长任务里 diagnose/pack/coverage 反复调用）只拟合一次，
        避免每次重算共现矩阵。
        """
        if self.semantic:
            h = hashlib.md5(("\x00".join(fit_texts)).encode("utf-8")).hexdigest()
            key = f"{self.d}:{len(fit_texts)}:{h}"
            if key == self._sem_cache_key and self._sem_cache_fn is not None:
                return self._sem_cache_fn
            fn = CorpusSemanticEmbedder(fit_texts, d=self.d)
            self._sem_cache_key = key
            self._sem_cache_fn = fn
            return fn
        return embed

    def _fit_texts(self) -> List[str]:
        return [i.text for i in self.items] + self._aspects()

    def _make_cached_embed(self, fn):
        """返回带文本级缓存的 embed_fn(text, d)。

        - 缓存键：text 的 md5 指纹（同一文本跨轮次零重算）
        - fn 身份变化（semantic 语料拟合重建）时整体失效，避免旧向量混算
        """
        fp = f"{id(fn)}:{self.d}"
        if fp != self._embed_fp:
            self._vec_cache = {}
            self._embed_fp = fp

        def cached(text: str, d: int) -> List[float]:
            key = hashlib.md5(text.encode("utf-8")).hexdigest()[:16]
            vec = self._vec_cache.get(key)
            if vec is None:
                vec = fn(text, d)
                self._vec_cache[key] = vec
            return vec

        return cached

    def clear_vec_cache(self) -> None:
        """清空向量缓存（语料大时释放内存 / 强制重算）。"""
        self._vec_cache = {}
        self._embed_fp = ""
        self._diag_fp = ""  # 诊断指纹也失效，强制重算

    # ------------------------------------------------------------------ #
    # 基础操作
    # ------------------------------------------------------------------ #
    def add(
        self,
        text: str,
        role: str = "user",
        id: Optional[str] = None,
        pinned: bool = False,
        **meta,
    ) -> str:
        self._seq += 1
        cid = id or f"c{self._seq:04d}"
        self.items.append(ContextItem(id=cid, text=text, role=role, pinned=pinned, meta=meta))
        self._diag_fp = ""  # 诊断缓存失效
        return cid

    def add_many(self, texts: Sequence[str], role: str = "user") -> List[str]:
        return [self.add(t, role=role) for t in texts]

    def set_goal(self, goal: str, aspects: Optional[Sequence[str]] = None) -> None:
        self.goal = goal
        self.aspects = list(aspects) if aspects is not None else None
        self._diag_fp = ""

    def set_aspects(self, aspects: Optional[Sequence[str]]) -> None:
        self.aspects = list(aspects) if aspects else None
        self._diag_fp = ""

    def _aspects(self) -> List[str]:
        if self.aspects:
            return list(self.aspects)
        return split_aspects(self.goal or "context")

    def remove(self, id: str) -> bool:
        before = len(self.items)
        self.items = [i for i in self.items if i.id != id]
        if len(self.items) < before:
            self._diag_fp = ""
        return len(self.items) < before

    def clear(self, keep_pinned: bool = True) -> None:
        self.items = [i for i in self.items if i.pinned] if keep_pinned else []
        self._diag_fp = ""

    def snapshot(self) -> List[ContextItem]:
        return [ContextItem(**vars(i)) for i in self.items]

    def restore(self, snap: Sequence[ContextItem]) -> None:
        self.items = [ContextItem(**vars(i)) for i in snap]
        self._diag_fp = ""

    # ------------------------------------------------------------------ #
    # 诊断
    # ------------------------------------------------------------------ #
    def diagnose(self) -> Geometry:
        # 诊断指纹：item 文本集合 + goal + aspects 的组合哈希
        item_hashes = hashlib.md5(
            "\x00".join(hashlib.md5(i.text.encode("utf-8")).hexdigest()[:8]
                       for i in self.items).encode("utf-8")
        ).hexdigest()[:16]
        goal_hash = hashlib.md5(
            (self.goal or "").encode("utf-8")
        ).hexdigest()[:8]
        asp_hash = hashlib.md5(
            "\x00".join(self._aspects()).encode("utf-8")
        ).hexdigest()[:8]
        fp = f"{item_hashes}:{goal_hash}:{asp_hash}:{self.d}:{self.dup_threshold}"
        if fp == self._diag_fp and self._diag_cache is not None:
            return self._diag_cache  # 集合未变，跳过整个几何计算
        self._diag_fp = fp
        fn = self._make_embed(self._fit_texts())
        geo = diagnose(
            [i.text for i in self.items],
            self.goal or " maintain context diversity ",
            d=self.d,
            dup_threshold=self.dup_threshold,
            aspects=self.aspects,
            embed_fn=self._make_cached_embed(fn),
        )
        self._diag_cache = geo
        return geo

    # ------------------------------------------------------------------ #
    # 意图直达算子：goal → context（无子集搜索）
    # ------------------------------------------------------------------ #
    def pack(
        self,
        budget: int = 8,
        guarded: bool = True,
        max_swaps: int = 4,
        max_chars: Optional[int] = None,
        max_tokens: Optional[int] = None,
    ) -> PackResult:
        if budget <= 0:
            raise ValueError("budget 必须为正整数")
        before = self.diagnose()
        aspects = self._aspects()
        fn = self._make_embed([i.text for i in self.items] + aspects)
        cached = self._make_cached_embed(fn)
        H = [cached(i.text, self.d) for i in self.items]
        G = [cached(a, self.d) for a in aspects]

        pinned_idx = [k for k, i in enumerate(self.items) if i.pinned]
        pool_idx = [k for k in range(len(self.items)) if k not in pinned_idx]

        relevance = [
            max(
                (hybrid_similarity(cosine(g, H[k]), a, self.items[k].text)
                 for g, a in zip(G, aspects)),
                default=0.0,
            )
            for k in range(len(self.items))
        ]
        scores: Dict[str, float] = {self.items[k].id: relevance[k] for k in range(len(self.items))}

        selected_idx: List[int] = list(pinned_idx)
        remaining = max(0, budget - len(selected_idx))

        # 贪心直达选择：相关度 + 边际新意（避免枚举 C(n,k) 个子集）
        while remaining > 0 and pool_idx:
            fresh = [
                k for k in pool_idx
                if not any(cosine(H[k], H[j]) >= self.dup_threshold for j in selected_idx)
            ]
            if not fresh:
                break  # 剩余全是近重复项，不再用套话灌满预算
            best_k = max(
                fresh,
                key=lambda k: self.w_relevance * relevance[k]
                + self.w_diversity * (1.0 - max((cosine(H[k], H[j]) for j in selected_idx), default=0.0)),
            )
            # 意图直达：相关度 + 相对已选集合的边际新意，不枚举子集
            selected_idx.append(best_k)
            pool_idx.remove(best_k)
            remaining -= 1

        # 目标覆盖保障：若某需求面无项覆盖，用未选项中最贴合的补上
        for g, a in zip(G, aspects):
            if remaining <= 0 or not pool_idx:
                break
            best_cov = max(
                (hybrid_similarity(cosine(g, H[j]), a, self.items[j].text) for j in selected_idx),
                default=0.0,
            )
            if best_cov >= 0.25:
                continue
            cand = max(
                pool_idx,
                key=lambda k: hybrid_similarity(cosine(g, H[k]), a, self.items[k].text),
            )
            if hybrid_similarity(cosine(g, H[cand]), a, self.items[cand].text) > best_cov:
                selected_idx.append(cand)
                pool_idx.remove(cand)
                remaining -= 1

        # 字符预算裁剪（从贡献最低的未固定项开始丢）
        if max_chars is not None:
            total = sum(len(self.items[j].text) for j in selected_idx)
            while total > max_chars:
                droppable = [j for j in selected_idx if not self.items[j].pinned]
                if len(droppable) <= 1:
                    break
                worst = min(droppable, key=lambda j: relevance[j])
                total -= len(self.items[worst].text)
                selected_idx.remove(worst)
                pool_idx.append(worst)

        # token 预算裁剪（与 WorkBuddy 上下文用量口径对齐）
        if max_tokens is not None:
            total = sum(estimate_tokens(self.items[j].text) for j in selected_idx)
            while total > max_tokens:
                droppable = [j for j in selected_idx if not self.items[j].pinned]
                if len(droppable) <= 1:
                    break
                worst = min(droppable, key=lambda j: relevance[j])
                total -= estimate_tokens(self.items[worst].text)
                selected_idx.remove(worst)
                pool_idx.append(worst)

        # Guarded A：小幅局部修复，若打包后仍 k<q 则换入更能提升供给的项
        swaps = 0
        if guarded:
            for _ in range(max_swaps):
                cur_texts = [self.items[j].text for j in selected_idx]
                g_now = diagnose(cur_texts, self.goal or "context", d=self.d,
                                 aspects=self.aspects, embed_fn=fn)
                if not g_now.collapsed or not pool_idx:
                    break
                droppable = [j for j in selected_idx if not self.items[j].pinned]
                if not droppable:
                    break
                worst = min(droppable, key=lambda j: relevance[j])
                base_er = effective_rank([H[j] for j in selected_idx], self.d)
                best_gain, best_k = -1e9, None
                for k in pool_idx:
                    trial = [H[j] for j in selected_idx if j != worst] + [H[k]]
                    gain = effective_rank(trial, self.d) - base_er
                    if gain > best_gain:
                        best_gain, best_k = gain, k
                if best_k is None or best_gain <= 1e-6:
                    break
                selected_idx.remove(worst)
                pool_idx.append(worst)
                selected_idx.append(best_k)
                pool_idx.remove(best_k)
                swaps += 1

        after = diagnose(
            [self.items[j].text for j in selected_idx],
            self.goal or "context",
            d=self.d,
            dup_threshold=self.dup_threshold,
            aspects=self.aspects,
            embed_fn=fn,
        )
        selected = [self.items[j] for j in selected_idx]
        dropped = [i for i in self.items if i.id not in {s.id for s in selected}]
        return PackResult(
            selected=selected,
            dropped=dropped,
            before=before,
            after=after,
            intent_scores=scores,
            guarded_swaps=swaps,
            tokens_before=estimate_items_tokens([i.text for i in self.items]),
            tokens_after=estimate_items_tokens([i.text for i in selected]),
        )

    # ------------------------------------------------------------------ #
    # 来源 / 角色维度的供给明细（对照 WorkBuddy 上下文用量明细）
    # ------------------------------------------------------------------ #
    def role_report(self) -> List[Dict]:
        """按 role 分组：条目数、token、近重复率、对有效秩的贡献。

        回答「哪一类上下文在吃窗口却不供给方向」——例如技能/连接器占位多但重复度高。
        """
        fn = self._make_embed(self._fit_texts())
        H = [fn(i.text, self.d) for i in self.items]
        roles: Dict[str, List[int]] = {}
        for k, it in enumerate(self.items):
            roles.setdefault(it.role, []).append(k)

        rows = []
        for role, idxs in roles.items():
            toks = sum(estimate_tokens(self.items[k].text) for k in idxs)
            pairs = near = 0
            for a in range(len(idxs)):
                for b in range(a + 1, len(idxs)):
                    pairs += 1
                    if cosine(H[idxs[a]], H[idxs[b]]) >= self.dup_threshold:
                        near += 1
            vecs = [H[k] for k in idxs]
            rows.append({
                "role": role,
                "items": len(idxs),
                "tokens": toks,
                "redundancy": round(near / pairs, 3) if pairs else 0.0,
                "erank": round(effective_rank(vecs, self.d), 3),
            })
        rows.sort(key=lambda r: r["tokens"], reverse=True)
        return rows

    # ------------------------------------------------------------------ #
    # 按需干预：仅在供给不足时压缩原始上下文
    # ------------------------------------------------------------------ #
    def compact(self, keep: int = 12, merge: bool = False) -> int:
        """SADL 式供给修复：聚类去重，每簇保留对目标最相关的代表。

        只在 k<q 时动手；返回被移除的条数。k>=q 时不改上下文。
        merge=True 时对簇做抽取式合并，保留更多细节而不是只留一个代表。
        """
        geo = self.diagnose()
        if not geo.collapsed or len(self.items) <= keep:
            return 0

        aspects = self._aspects()
        fn = self._make_embed([i.text for i in self.items] + aspects)
        H = [fn(i.text, self.d) for i in self.items]
        G = [fn(a, self.d) for a in aspects]

        def relevance(k: int) -> float:
            return max(
                (hybrid_similarity(cosine(g, H[k]), a, self.items[k].text)
                 for g, a in zip(G, aspects)),
                default=0.0,
            )

        clusters: List[List[int]] = []
        for k, h in enumerate(H):
            placed = False
            for c in clusters:
                if max(cosine(h, H[j]) for j in c) >= self.dup_threshold:
                    c.append(k)
                    placed = True
                    break
            if not placed:
                clusters.append([k])

        reps = []
        for c in clusters:
            rep = max(c, key=relevance)
            pinned = any(self.items[k].pinned for k in c)
            if merge and len(c) > 1:
                text = merge_cluster_texts(
                    [self.items[k].text for k in c], self.d, self.dup_threshold
                )
            else:
                text = self.items[rep].text
            reps.append((rep, text, pinned, len(c)))

        # 若簇数仍超过 keep，固定项优先，其次按相关度保留前 keep
        if len(reps) > keep:
            reps.sort(key=lambda r: (r[2], relevance(r[0])), reverse=True)
            reps = reps[:keep]

        new_items = []
        for rep, text, pinned, cnt in sorted(reps, key=lambda r: r[0]):
            it = self.items[rep]
            new_items.append(ContextItem(
                id=it.id, text=text, role=it.role, pinned=pinned,
                meta={**it.meta, "merged_from": cnt},
            ))

        removed = len(self.items) - len(new_items)
        self.items = new_items
        self._diag_fp = ""
        return removed

    # ------------------------------------------------------------------ #
    # 摘要：抽取式（零依赖）或注入的 LLM 摘要器
    # ------------------------------------------------------------------ #
    def summarize(self, max_tokens: int = 200, goal: Optional[str] = None) -> Dict:
        """把非 pinned 上下文压成一条摘要条目，pinned 原样保留。

        - 若通过 set_summarizer(fn) 注入了 LLM 摘要器则走 LLM（abstractive）
        - 否则走 TextRank + MMR 抽取式摘要
        """
        from .summarize import summarize_texts

        before = self.diagnose()
        aspects = self._aspects()
        fn = self._make_embed([i.text for i in self.items] + aspects)
        texts = [i.text for i in self.items if not i.pinned]
        if not texts:
            return {"mode": "noop", "summary": "", "before": before.as_dict(),
                    "after": before.as_dict(), "tokens_before": estimate_items_tokens([]),
                    "tokens_after": 0}

        res = summarize_texts(
            texts, goal or self.goal or "context",
            max_tokens=max_tokens, d=self.d, embed_fn=fn,
        )
        pinned_items = [i for i in self.items if i.pinned]
        summary_item = ContextItem(
            id=f"s{self._seq + 1:04d}",
            text=res["summary"],
            role="summary",
            meta={"mode": res["mode"], "sentences": len(res["sentences"]), "from": len(texts)},
        )
        self._seq += 1
        tokens_before = estimate_items_tokens([i.text for i in self.items])
        self.items = pinned_items + [summary_item]
        self._diag_fp = ""
        after = self.diagnose()
        return {
            "mode": res["mode"],
            "summary": res["summary"],
            "sentences": res["sentences"],
            "before": before.as_dict(),
            "after": after.as_dict(),
            "tokens_before": tokens_before,
            "tokens_after": estimate_items_tokens([i.text for i in self.items]),
        }
