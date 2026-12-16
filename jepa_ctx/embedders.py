"""语义嵌入层：在零依赖前提下做「语料内语义」，并可接外部语义模型。

三层能力：
1. normalize_synonyms  同义归一（中英运维/技术常用词，字面改写 -> 同一规范词）
2. CorpusSemanticEmbedder  语料内 LSA-lite：词-词共现扩散 + 哈希投影
   - 在同一批上下文里，语义相关但用词不同的项会共享共现邻居，余弦被拉近
   - 不下载模型、不联网、确定性
3. OpenAICompatEmbedder  接任意 OpenAI 兼容 /embeddings 端点（urllib，零依赖）
   通过 set_embedder() 注入；不可用时自动回退到特征哈希
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import urllib.request
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from .embed import _fnv1a, embed as hash_embed, tokenize
from .linalg import normalize

_SEG_SPLIT = re.compile(r"[。！？;；\n\r]+")
# 字符 n-gram：超短文本词级命中少时回退（2-4 字滑窗，跳过空白与标点）
_NGRAM_RE = re.compile(r"[\u4e00-\u9fffA-Za-z0-9]+")


def _char_ngrams(text: str, n_min: int = 2, n_max: int = 4) -> List[str]:
    """字符 n-gram 滑窗（中文按字、英文/数字连续段按字符）。"""
    out: List[str] = []
    for run in _NGRAM_RE.findall(text or ""):
        L = len(run)
        for n in range(n_min, n_max + 1):
            if n > L:
                break
            for i in range(L - n + 1):
                out.append(run[i:i + n])
    return out


def _semantic_docs(text: str) -> List[List[str]]:
    """按句子/分句切分后再做共现，避免同一段里多个需求面互相污染语义。"""
    segs = [s.strip() for s in _SEG_SPLIT.split(text) if s.strip()]
    if not segs:
        segs = [text]
    out = [_semantic_tokens(s) for s in segs]
    return [toks for toks in out if toks]

# --------------------------------------------------------------------------- #
# 1. 同义归一（长词优先替换，处理中英混排）
# --------------------------------------------------------------------------- #
_SYNONYM_GROUPS: List[Tuple[str, ...]] = [
    ("支付", "付款", "付费", "结算", "payment", "pay"),
    ("超时", "延时", "延迟", "timeout"),
    ("回滚", "回退", "rollback", "revert"),
    ("签名", "验签", "signature", "sign"),
    ("索引", "index"),
    ("监控", "指标", "告警", "metric", "monitor"),
    ("错误", "报错", "异常", "失败", "error", "failure", "fail"),
    ("数据库", "db", "mysql", "表", "table"),
    ("订单", "orders", "order"),
    ("查询", "select", "检索", "query"),
    ("日志", "log"),
    ("配置", "config", "configuration"),
    ("缓存", "cache"),
    ("重试", "retry"),
    ("降级", "fallback", "degrade"),
    ("灰度", "canary", "gray"),
    ("回调", "callback"),
    ("网关", "gateway"),
    ("接口", "api", "endpoint"),
    ("服务", "service"),
    ("根因", "原因", "cause", "rootcause"),
    ("排查", "定位", "诊断", "diagnose", "troubleshoot"),
    ("压缩", "精简", "摘要", "summarize", "compact"),
]

_REPLACE_MAP: List[Tuple[str, str]] = []
for _group in _SYNONYM_GROUPS:
    _canon = _group[0]
    for _w in _group[1:]:
        _REPLACE_MAP.append((_w.lower(), _canon))
_REPLACE_MAP.sort(key=lambda kv: -len(kv[0]))


def normalize_synonyms(text: str) -> str:
    low = text.lower()
    for src, canon in _REPLACE_MAP:
        if src in low:
            low = low.replace(src, canon)
    return low


# --------------------------------------------------------------------------- #
# 2. 语料内语义嵌入：词共现扩散（LSA-lite）
# --------------------------------------------------------------------------- #
def _semantic_tokens(text: str) -> List[str]:
    return tokenize(normalize_synonyms(text))


class CorpusSemanticEmbedder:
    """在一批文本上拟合的词共现语义嵌入器。

    - 词表：按文档频次取 top max_vocab
    - 共现矩阵 C[t][s] = Σ_doc tf(t)·tf(s)（同一文档内共现，含自身）
    - 词向量 = 归一化 C 的行；文档向量 = Σ_t w_t·C[t] 再哈希投影到 d 维
    - 同义改写共享共现邻居 -> 余弦升高，从而能识别「语义近重复」
    """

    def __init__(self, corpus: Sequence[str], d: int = 64, max_vocab: int = 400):
        self.d = d
        docs: List[List[str]] = []
        for t in corpus:
            docs.extend(_semantic_docs(t))
        df: Dict[str, int] = {}
        for toks in docs:
            for t in set(toks):
                df[t] = df.get(t, 0) + 1
        vocab = sorted(df.items(), key=lambda kv: (-kv[1], kv[0]))[:max_vocab]
        self.vocab: Dict[str, int] = {t: i for i, (t, _) in enumerate(vocab)}
        self.idx_to_term: List[str] = [t for t, _ in vocab]
        V = len(self.vocab)
        self.df = {t: df[t] for t in self.vocab}
        self.n_docs = max(1, len(docs))

        C = [[0.0] * V for _ in range(V)]
        for toks in docs:
            counts: Dict[int, float] = {}
            for t in toks:
                idx = self.vocab.get(t)
                if idx is not None:
                    counts[idx] = counts.get(idx, 0.0) + 1.0
            for i, wi in counts.items():
                for j, wj in counts.items():
                    C[i][j] += wi * wj
        self.term_vecs = [normalize(row) for row in C] if V else []

        # 字符 n-gram 层：超短文本词级命中少时回退（限制词表控内存）
        ngram_docs: List[List[str]] = []
        for t in corpus:
            ngram_docs.extend(_char_ngrams(t))
        ndf: Dict[str, int] = {}
        for toks in ngram_docs:
            for t in set(toks):
                ndf[t] = ndf.get(t, 0) + 1
        nv = sorted(ndf.items(), key=lambda kv: (-kv[1], kv[0]))[:600]
        self.ngram_vocab: Dict[str, int] = {t: i for i, (t, _) in enumerate(nv)}
        self.ngram_terms: List[str] = [t for t, _ in nv]
        NV = len(self.ngram_vocab)
        self.ngram_df = {t: ndf[t] for t in self.ngram_vocab}
        self.ngram_n_docs = max(1, len(ngram_docs))
        N = self.ngram_n_docs
        NC = [[0.0] * NV for _ in range(NV)] if NV else []
        for toks in ngram_docs:
            cnts: Dict[int, float] = {}
            for t in toks:
                idx = self.ngram_vocab.get(t)
                if idx is not None:
                    cnts[idx] = cnts.get(idx, 0.0) + 1.0
            for i, wi in cnts.items():
                for j, wj in cnts.items():
                    NC[i][j] += wi * wj
        self.ngram_vecs = [normalize(row) for row in NC] if NV else []

    def _idf(self, term: str) -> float:
        return math.log((1.0 + self.n_docs) / (1.0 + self.df.get(term, 0))) + 1.0

    def transform(self, text: str, d: Optional[int] = None) -> List[float]:
        dim = d or self.d
        V = len(self.vocab)
        if V == 0:
            return hash_embed(text, dim)
        counts: Dict[int, float] = {}
        for t in _semantic_tokens(text):
            idx = self.vocab.get(t)
            if idx is not None:
                counts[idx] = counts.get(idx, 0.0) + 1.0
        hit = len(counts)

        # 词级命中不足（超短/OOV 文本）：回退字符 n-gram 层，仍优于纯哈希
        if hit < 2 and self.ngram_vecs:
            ncounts: Dict[int, float] = {}
            for t in _char_ngrams(text):
                idx = self.ngram_vocab.get(t)
                if idx is not None:
                    ncounts[idx] = ncounts.get(idx, 0.0) + 1.0
            if ncounts:
                NV = len(self.ngram_vecs)
                diff = [0.0] * NV
                for idx, tf in ncounts.items():
                    term = self.ngram_terms[idx]
                    w = (1.0 + math.log(tf)) * (
                    math.log((1.0 + self.ngram_n_docs) / (1.0 + self.ngram_df.get(term, 0))) + 1.0)
                    row = self.ngram_vecs[idx]
                    for j in range(NV):
                        diff[j] += w * row[j]
                out = [0.0] * dim
                for j, val in enumerate(diff):
                    if val == 0.0:
                        continue
                    h = _fnv1a(self.ngram_terms[j])
                    out[h % dim] += val if ((h >> 16) & 1) else -val
                return normalize(out)
            return hash_embed(text, dim)

        if not counts:
            return hash_embed(text, dim)

        # 词空间扩散向量
        diff = [0.0] * V
        for idx, tf in counts.items():
            term = self.idx_to_term[idx]
            w = (1.0 + math.log(tf)) * self._idf(term)
            row = self.term_vecs[idx]
            for j in range(V):
                diff[j] += w * row[j]

        # 哈希投影到 dim
        out = [0.0] * dim
        for j, val in enumerate(diff):
            if val == 0.0:
                continue
            h = _fnv1a(self.idx_to_term[j])
            out[h % dim] += val if ((h >> 16) & 1) else -val
        return normalize(out)

    def __call__(self, text: str, d: int = 64) -> List[float]:
        return self.transform(text, d)


# --------------------------------------------------------------------------- #
# 3. OpenAI 兼容 /embeddings 适配器（零依赖，urllib）
# --------------------------------------------------------------------------- #
class OpenAICompatEmbedder:
    """POST {base_url}/embeddings，body={"model": model, "input": [texts]}。

    只做最小实现：超时、错误抛 RuntimeError，由调用方决定回退。
    """

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str = "text-embedding-3-small",
        timeout: float = 20.0,
    ):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self._cache: Dict[str, List[float]] = {}

    def _post(self, texts: List[str]) -> List[List[float]]:
        url = f"{self.base_url}/embeddings"
        body = json.dumps({"model": self.model, "input": texts}).encode("utf-8")
        req = urllib.request.Request(
            url, data=body, method="POST",
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        items = sorted(data["data"], key=lambda x: x.get("index", 0))
        return [list(map(float, it["embedding"])) for it in items]

    def __call__(self, text: str, d: int = 64) -> List[float]:
        if text in self._cache:
            vec = self._cache[text]
        else:
            vec = self._post([text])[0]
            self._cache[text] = vec
        if len(vec) >= d:
            return normalize(vec[:d])
        return normalize(vec + [0.0] * (d - len(vec)))


# --------------------------------------------------------------------------- #
# 工厂
# --------------------------------------------------------------------------- #
def resolve_embedder(mode: str = "hash", corpus: Optional[Sequence[str]] = None,
                     d: int = 64) -> Callable[[str, int], List[float]]:
    """mode: hash | semantic | env（env 下按 JEPA_EMBED_* 环境变量决定）。"""
    if mode == "env":
        import os
        base = os.environ.get("JEPA_EMBED_API_BASE")
        key = os.environ.get("JEPA_EMBED_API_KEY", "")
        model = os.environ.get("JEPA_EMBED_MODEL", "text-embedding-3-small")
        if base:
            return OpenAICompatEmbedder(base, key, model)
        mode = "semantic"
    if mode == "semantic":
        if corpus:
            return CorpusSemanticEmbedder(corpus, d=d)
        return hash_embed
    return hash_embed
