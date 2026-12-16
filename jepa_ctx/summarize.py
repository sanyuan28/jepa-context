"""摘要层：抽取式（零依赖 TextRank + MMR）与可插拔 LLM 摘要。

- extractive_summary：把多条上下文切成句子，按「目标相关度 + 图中心性」打分，
  再用 MMR 去冗余选句，拼成不超过 max_tokens 的摘要。
- set_summarizer(fn)：注入任意 LLM 摘要函数 fn(texts, goal, max_tokens) -> str，
  设为 None 恢复抽取式。
- 环境变量 JEPA_LLM_API_BASE / JEPA_LLM_API_KEY / JEPA_LLM_MODEL 存在时，
  自动启用 OpenAI 兼容 /chat/completions 抽象式摘要；调用失败自动回退抽取式。
"""

from __future__ import annotations

import json
import os
import re
import urllib.request
from typing import Callable, List, Optional, Sequence, Tuple

from .embed import embed as default_embed, hybrid_similarity, split_aspects
from .linalg import cosine, normalize
from .tokens import estimate_tokens

_SENT_SPLIT = re.compile(r"[。！？;；\n\r]+|(?<=[.!?])\s+")
_SUMMARIZER: Optional[Callable[[Sequence[str], str, int], str]] = None
_ENV_CACHE: dict = {}


def set_summarizer(fn: Optional[Callable[[Sequence[str], str, int], str]]) -> None:
    global _SUMMARIZER
    _SUMMARIZER = fn


def get_summarizer():
    return _SUMMARIZER


class OpenAICompatSummarizer:
    """OpenAI 兼容 /chat/completions 摘要器（零依赖 urllib）。"""

    def __init__(
        self,
        base_url: str,
        api_key: str = "",
        model: str = "gpt-4o-mini",
        timeout: float = 30.0,
    ):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout

    def __call__(self, texts: Sequence[str], goal: str, max_tokens: int) -> str:
        joined = "\n".join(f"- {t}" for t in texts)
        body = {
            "model": self.model,
            "temperature": 0.2,
            "max_tokens": max(32, int(max_tokens)),
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "你是上下文摘要器。把给定上下文压缩成一段要点式摘要，"
                        "保留与任务目标相关的关键事实、约束、数字与结论，"
                        "删除寒暄、重复与无关内容。只输出摘要正文。"
                    ),
                },
                {
                    "role": "user",
                    "content": f"任务目标：{goal}\n\n待压缩上下文：\n{joined}\n\n请输出不超过 {max_tokens} token 的摘要。",
                },
            ],
        }
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return str(data["choices"][0]["message"]["content"]).strip()


def env_summarizer() -> Optional[Callable[[Sequence[str], str, int], str]]:
    """按 JEPA_LLM_* 环境变量构造摘要器；未配置返回 None。"""
    base = os.environ.get("JEPA_LLM_API_BASE")
    if not base:
        return None
    key = os.environ.get("JEPA_LLM_API_KEY", "")
    model = os.environ.get("JEPA_LLM_MODEL", "gpt-4o-mini")
    cache_key = (base, key, model)
    fn = _ENV_CACHE.get(cache_key)
    if fn is None:
        fn = OpenAICompatSummarizer(base, key, model)
        _ENV_CACHE[cache_key] = fn
    return fn


def split_sentences(text: str, min_len: int = 4) -> List[str]:
    out = []
    for s in _SENT_SPLIT.split(text):
        s = s.strip(" ，,、")
        if len(s) >= min_len:
            out.append(s)
    return out


def _textrank(sent_vecs: List[List[float]], damping: float = 0.85, iters: int = 20) -> List[float]:
    n = len(sent_vecs)
    if n <= 1:
        return [1.0] * n
    sim = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            c = max(0.0, cosine(sent_vecs[i], sent_vecs[j]))
            sim[i][j] = sim[j][i] = c
    out_deg = [sum(row) for row in sim]
    scores = [1.0] * n
    for _ in range(iters):
        new = []
        for i in range(n):
            s = 0.0
            for j in range(n):
                if i != j and out_deg[j] > 1e-12:
                    s += sim[j][i] / out_deg[j] * scores[j]
            new.append((1.0 - damping) + damping * s)
        scores = new
    return scores


def _norm_list(xs: List[float]) -> List[float]:
    lo, hi = min(xs), max(xs)
    if hi - lo < 1e-12:
        return [1.0 if hi > 0 else 0.0 for _ in xs]
    return [(x - lo) / (hi - lo) for x in xs]


def extractive_summary(
    texts: Sequence[str],
    goal: str,
    max_tokens: int = 200,
    d: int = 64,
    embed_fn: Optional[Callable[[str, int], List[float]]] = None,
    lam: float = 0.7,
) -> Tuple[str, List[str]]:
    """返回 (摘要文本, 被选中的句子列表)。"""
    emb = embed_fn or default_embed
    sentences: List[str] = []
    for t in texts:
        sentences.extend(split_sentences(t))
    if not sentences:
        return "", []

    vecs = [emb(s, d) for s in sentences]
    g = emb(goal or "context", d)

    # 句子去重（近重复只留先出现者）
    keep: List[int] = []
    for i, v in enumerate(vecs):
        if any(cosine(v, vecs[j]) >= 0.93 for j in keep):
            continue
        keep.append(i)
    sentences = [sentences[i] for i in keep]
    vecs = [vecs[i] for i in keep]

    centrality = _norm_list(_textrank(vecs))
    aspects = split_aspects(goal or "context")
    aspect_vecs = [emb(a, d) for a in aspects]
    goal_raw = []
    for i, s in enumerate(sentences):
        sim = max(
            hybrid_similarity(cosine(vecs[i], av), s, a)
            for av, a in zip(aspect_vecs, aspects)
        )
        goal_raw.append(sim)
    goal_sim = _norm_list(goal_raw)
    base = [0.2 * centrality[i] + 0.8 * goal_sim[i] for i in range(len(sentences))]

    selected: List[int] = []
    remaining = set(range(len(sentences)))
    used_tokens = 0
    while remaining:
        best_i, best_score = None, -1e9
        for i in remaining:
            if selected:
                sim_sel = max(cosine(vecs[i], vecs[j]) for j in selected)
            else:
                sim_sel = 0.0
            score = base[i] - lam * sim_sel
            if score > best_score:
                best_score, best_i = score, i
        if best_i is None:
            break
        cost = estimate_tokens(sentences[best_i])
        if used_tokens + cost > max_tokens and selected:
            break
        selected.append(best_i)
        remaining.discard(best_i)
        used_tokens += cost

    selected_sorted = sorted(selected)
    chosen = [sentences[i] for i in selected_sorted]
    return "；".join(chosen), chosen


def summarize_texts(
    texts: Sequence[str],
    goal: str,
    max_tokens: int = 200,
    d: int = 64,
    embed_fn: Optional[Callable[[str, int], List[float]]] = None,
) -> dict:
    """统一入口：优先显式注入的摘要器，其次 JEPA_LLM_* 环境变量，否则抽取式。"""
    fn = get_summarizer() or env_summarizer()
    if fn is not None:
        try:
            summary = fn(list(texts), goal, max_tokens)
            if summary:
                return {"mode": "llm", "summary": summary, "sentences": [],
                        "tokens": estimate_tokens(summary)}
        except Exception:  # noqa: BLE001
            pass  # 外部模型不可用 -> 回退抽取式
    summary, sentences = extractive_summary(texts, goal, max_tokens=max_tokens, d=d, embed_fn=embed_fn)
    return {"mode": "extractive", "summary": summary, "sentences": sentences,
            "tokens": estimate_tokens(summary)}
