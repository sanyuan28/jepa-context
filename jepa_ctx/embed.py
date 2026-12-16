"""文本 → 向量：确定性特征哈希（feature hashing），支持中英混排。

- 英文/数字：按词切分（unigram + 相邻 bigram）
- 中文：按字 unigram + 字 bigram
- 每个 token 通过 FNV-1a 哈希到 [0, d)，哈希符号避免碰撞叠加偏差
- sublinear tf + L2 归一化

确定性、零依赖、无需模型下载 —— 适合嵌进 Agent 侧做实时上下文几何诊断。
"""

from __future__ import annotations

import math
import re
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from .linalg import normalize

_WORD_RE = re.compile(r"[a-z0-9]+")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")

# 嵌入缓存：同一段文本在多轮 diagnose / pack 里只算一次
_CACHE: Dict[Tuple[int, str], List[float]] = {}
_CACHE_LIMIT = 4096
_EMBEDDER: Optional[Callable[[str, int], List[float]]] = None


def clear_cache() -> None:
    _CACHE.clear()


def cache_size() -> int:
    return len(_CACHE)


def set_embedder(fn: Optional[Callable[[str, int], List[float]]]) -> None:
    """注入语义嵌入后端（如 sentence-transformers）；传 None 恢复特征哈希。

    要求 fn(text, d) -> 长度 d 的向量（内部会再做 L2 归一化）。
    """
    global _EMBEDDER
    _EMBEDDER = fn
    _CACHE.clear()


def _fnv1a(s: str) -> int:
    h = 0x811C9DC5
    for ch in s:
        h ^= ord(ch)
        h = (h * 0x01000193) & 0xFFFFFFFF
    return h


def tokenize(text: str) -> List[str]:
    low = text.lower()
    tokens: List[str] = []

    words = _WORD_RE.findall(low)
    tokens.extend(words)
    tokens.extend(f"{a}_{b}" for a, b in zip(words, words[1:]))

    cjk = _CJK_RE.findall(text)
    tokens.extend(cjk)
    tokens.extend(f"{a}{b}" for a, b in zip(cjk, cjk[1:]))

    return tokens


def _hash_embed(text: str, d: int) -> List[float]:
    vec = [0.0] * d
    counts: dict[str, int] = {}
    for tok in tokenize(text):
        counts[tok] = counts.get(tok, 0) + 1

    for tok, cnt in counts.items():
        h = _fnv1a(tok)
        idx = h % d
        sign = 1.0 if (h >> 16) & 1 else -1.0
        vec[idx] += sign * (1.0 + math.log(cnt))

    return normalize(vec)


def embed(text: str, d: int = 64) -> List[float]:
    key = (d, text)
    cached = _CACHE.get(key)
    if cached is not None:
        return cached

    if _EMBEDDER is not None:
        raw = _EMBEDDER(text, d)
        vec = normalize(list(raw)[:d] + [0.0] * max(0, d - len(raw)))
    else:
        vec = _hash_embed(text, d)

    if len(_CACHE) >= _CACHE_LIMIT:
        _CACHE.clear()
    _CACHE[key] = vec
    return vec


def lexical_containment(a: str, b: str) -> float:
    """较短文本的词有多少被较长文本覆盖 ∈ [0,1]。

    纯哈希向量对长中文句会把特异词稀释；用字面包含度补足，
    让「支付网关签名校验」这类关键项不会被通用套话压过。
    """
    ta, tb = set(tokenize(a)), set(tokenize(b))
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / min(len(ta), len(tb))


def hybrid_similarity(cos: float, a: str, b: str) -> float:
    """0.6 语义余弦 + 0.4 字面包含度。"""
    return 0.6 * max(0.0, cos) + 0.4 * lexical_containment(a, b)


def split_aspects(text: str, max_len: int = 120) -> List[str]:
    """把目标文本切成「需求面」：按句/分号/换行切，再对过长句按长度切片。

    对应 INTACT 里一条轨迹提供的多种意图 —— goal 不是单一向量，
    而是一组需要被上下文覆盖的方向。
    """
    parts = re.split(r"[。！？;；\n\r]+|(?<=[.!?])\s+", text)
    aspects: List[str] = []
    for p in parts:
        p = p.strip()
        if not p:
            continue
        while len(p) > max_len:
            aspects.append(p[:max_len])
            p = p[max_len:]
        if p:
            aspects.append(p)
    return aspects or [text.strip()]


_CONNECTIVE = re.compile(r"^(?:首先|然后|接着|最后|其次|此外|另外|同时|再|先)\s*")


def extract_aspects(text: str, max_len: int = 120) -> List[str]:
    """更细的需求面抽取：在 split_aspects 基础上再按冒号、长句逗号、序列连接词切。

    用于把「排查失败：先确认 A；再核对 B；最后给出 C」拆成多个独立需求方向。
    """
    raw = re.split(r"[。！？;；\n\r]+|(?<=[.!?])\s+", text)
    out: List[str] = []
    for seg in raw:
        seg = seg.strip()
        if not seg:
            continue
        pieces = [seg]
        # 冒号两侧都足够长时拆开（"排查失败：先确认..."）
        if re.search(r"[：:]", seg):
            sub = [s.strip() for s in re.split(r"[：:]", seg) if s.strip()]
            if len(sub) >= 2 and all(len(s) >= 4 for s in sub):
                pieces = sub
        for p in pieces:
            p = _CONNECTIVE.sub("", p).strip(" ，,、")
            if not p:
                continue
            # 长句里用逗号拆成并列子需求
            if len(p) > 28 and re.search(r"[，,]", p):
                parts = [s.strip() for s in re.split(r"[，,]", p) if len(s.strip()) >= 6]
                if len(parts) >= 2:
                    for q in parts:
                        out.append(_CONNECTIVE.sub("", q).strip(" ，,、"))
                    continue
            while len(p) > max_len:
                out.append(p[:max_len])
                p = p[max_len:]
            if p:
                out.append(p)
    return [a for a in out if a] or [text.strip()]


def aspects_from_messages(messages: Sequence, last_n: Optional[int] = 1) -> List[str]:
    """从多轮对话自动抽取需求面。

    messages 支持：
      - str 列表：每条都当作需求文本
      - dict 列表：取 role == "user" 的 content（OpenAI 风格）
    last_n：只取最近 last_n 条 user 消息作为需求来源（默认 1，即当前指令）；
            传 None 表示取全部 user 消息。
    system 提示与 assistant 回复不参与需求面抽取。
    """
    user_texts: List[str] = []
    for m in messages:
        if isinstance(m, str):
            content = m
        elif isinstance(m, dict):
            role = (m.get("role") or "user").lower()
            if role != "user":
                continue
            content = m.get("content") or m.get("text") or ""
        else:
            continue
        if isinstance(content, list):  # 多段 content
            content = " ".join(
                c.get("text", "") if isinstance(c, dict) else str(c) for c in content
            )
        user_texts.append(str(content))

    if last_n is not None and last_n > 0:
        user_texts = user_texts[-last_n:]

    aspects: List[str] = []
    seen = set()
    for content in user_texts:
        for a in extract_aspects(content):
            if a not in seen:
                seen.add(a)
                aspects.append(a)
    return aspects
