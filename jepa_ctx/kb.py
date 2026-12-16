"""素材知识库：标题感知分块 + BM25/语义混合检索 + 近重复折叠。

用于长任务里管理输入材料、参考资料、历史文档、产品资料等素材：
    kb = KnowledgeBase()
    kb.add_document(text, source="brief.md", namespace="reference")
    kb.ingest_file("material.pdf", namespace="reference")   # 直接读文件入库
    hits = kb.search("项目背景与目标", namespace="reference", top_k=5)

两种嵌入后端说明：
    - set_embed_fn(fn) 切换到另一套后端（如 OpenAI 兼容嵌入）。不同后端的向量
      彼此不可比，切换时自动失效已有 _vec_cache，避免新旧向量混算相似度。
    - clear_vec_cache() 手动清空；语料大、切后端频繁时用它省内存。
"""

from __future__ import annotations

import csv
import math
import re
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

from .embed import embed as default_embed, hybrid_similarity, tokenize
from .linalg import cosine

_HEADING = re.compile(
    r"^(?:#{1,6}\s+.+|第[一二三四五六七八九十百零\d]+[章节篇部分].*|"
    r"\d+(?:\.\d+)+[、.\s].*|\d+[、.]\s*\S.*)$"
)
_SENT_SPLIT = re.compile(r"[。！？；;\n\r]+")


def parse_document(path: str | Path) -> str:
    """把本地文档解析为纯文本（知识库入库前）。

    内置：.txt/.md/.markdown/.csv/.jsonl/.json。
    可选依赖：.pdf 需 `pypdf` 或 `PyPDF2`；.docx 需 `python-docx`。
    解析失败抛出 RuntimeError 并说明缺失依赖/格式。
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"document not found: {p}")
    ext = p.suffix.lower()
    if ext in (".txt", ".md", ".markdown"):
        raw = p.read_bytes()
        for enc in ("utf-8", "gbk", "latin-1"):
            try:
                return raw.decode(enc)
            except UnicodeDecodeError:
                continue
        return raw.decode("utf-8", errors="replace")
    if ext == ".csv":
        out: List[str] = []
        with p.open("r", encoding="utf-8", errors="replace", newline="") as fh:
            for row in csv.reader(fh):
                if row:
                    out.append("\t".join(cell.strip() for cell in row))
        return "\n".join(out)
    if ext == ".jsonl":
        out = []
        with p.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    import json as _json
                    obj = _json.loads(line)
                except ValueError:
                    out.append(line)
                    continue
                if isinstance(obj, dict):
                    val = (obj.get("text") or obj.get("content")
                           or obj.get("body") or "")
                    if val:
                        out.append(str(val))
                elif isinstance(obj, str):
                    out.append(obj)
        return "\n".join(out)
    if ext == ".json":
        import json as _json
        with p.open("r", encoding="utf-8", errors="replace") as fh:
            obj = _json.load(fh)
        return _json.dumps(obj, ensure_ascii=False, indent=1)
    if ext == ".pdf":
        try:
            from pypdf import PdfReader
        except Exception:
            try:
                from PyPDF2 import PdfReader
            except Exception:
                raise RuntimeError(
                    "pdf parsing needs optional dep: pip install pypdf")
        reader = PdfReader(str(p))
        return "\n".join((page.extract_text() or "") for page in reader.pages)
    if ext == ".docx":
        try:
            import docx  # python-docx
        except Exception:
            raise RuntimeError(
                "docx parsing needs optional dep: pip install python-docx")
        d = docx.Document(str(p))
        parts: List[str] = [para.text for para in d.paragraphs if para.text.strip()]
        for tbl in d.tables:
            for row in tbl.rows:
                cells = [c.text.strip() for c in row.cells]
                if any(cells):
                    parts.append("\t".join(cells))
        return "\n".join(parts)
    raise RuntimeError(f"unsupported document format: {ext}")


def chunk_document(
    text: str,
    source: str = "",
    namespace: str = "general",
    max_chars: int = 400,
    overlap: int = 40,
) -> List[Dict]:
    """按标题/段落分块，单块不超过 max_chars；超长段落滑动切分。"""
    chunks: List[Dict] = []
    section = ""
    buf: List[str] = []
    buf_len = 0

    def flush() -> None:
        nonlocal buf, buf_len
        body = "\n".join(buf).strip()
        if body:
            chunks.append({
                "text": body,
                "source": source,
                "namespace": namespace,
                "section": section,
            })
        buf = []
        buf_len = 0

    for raw in (text or "").splitlines():
        line = raw.strip()
        if not line:
            continue
        if _HEADING.match(line) and len(line) <= 60:
            flush()
            section = line.lstrip("#").strip()
            buf.append(line)
            buf_len += len(line)
            continue
        if len(line) > max_chars:
            flush()
            step = max(1, max_chars - overlap)
            for start in range(0, len(line), step):
                piece = line[start:start + max_chars].strip()
                if piece:
                    chunks.append({
                        "text": piece, "source": source,
                        "namespace": namespace, "section": section,
                    })
                if start + max_chars >= len(line):
                    break
            continue
        if buf_len + len(line) > max_chars:
            flush()
        buf.append(line)
        buf_len += len(line) + 1
    flush()
    return chunks


class KnowledgeBase:
    def __init__(self, chunks: Optional[Sequence[Dict]] = None, d: int = 64):
        self.d = d
        self.chunks: List[Dict] = []
        self._seq = 0
        self._vec_cache: Dict[str, List[float]] = {}
        self._tok_cache: Dict[str, List[str]] = {}
        self.embed_fn: Optional[Callable] = None
        self._embed_fp: str = ""  # 当前嵌入后端指纹，切换时失效缓存
        for c in chunks or []:
            self._append(dict(c))

    def _append(self, c: Dict) -> Dict:
        self._seq += 1
        cid = c.get("id") or f"k{self._seq:05d}"
        c["id"] = cid
        c.setdefault("source", "")
        c.setdefault("namespace", "general")
        c.setdefault("section", "")
        c.setdefault("created", time.time())
        self.chunks.append(c)
        return c

    # ------------------------------------------------------------------ #
    # 入库
    # ------------------------------------------------------------------ #
    def add_document(
        self,
        text: str,
        source: str = "",
        namespace: str = "general",
        max_chars: int = 400,
    ) -> List[str]:
        ids = []
        for c in chunk_document(text, source=source, namespace=namespace, max_chars=max_chars):
            ids.append(self._append(c)["id"])
        return ids

    def add_chunk(self, text: str, source: str = "", namespace: str = "general", section: str = "") -> str:
        return self._append({"text": text, "source": source, "namespace": namespace, "section": section})["id"]

    def get(self, chunk_id: str) -> Optional[Dict]:
        for c in self.chunks:
            if c["id"] == chunk_id:
                return c
        return None

    def list(self) -> List[Dict]:
        return list(self.chunks)

    def __len__(self) -> int:
        return len(self.chunks)

    def namespaces(self) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for c in self.chunks:
            out[c["namespace"]] = out.get(c["namespace"], 0) + 1
        return out

    # ------------------------------------------------------------------ #
    # 检索
    # ------------------------------------------------------------------ #
    def _tokens(self, c: Dict) -> List[str]:
        cid = c["id"]
        toks = self._tok_cache.get(cid)
        if toks is None:
            toks = tokenize(c["text"])
            self._tok_cache[cid] = toks
        return toks

    def _fingerprint(self, embed_fn) -> str:
        """嵌入后端指纹：模块+限定名；对象则加类型名。"""
        mod = getattr(embed_fn, "__module__", "")
        name = getattr(embed_fn, "__name__", "")
        if not name and hasattr(embed_fn, "__class__"):
            name = embed_fn.__class__.__name__
        return f"{mod}.{name}"

    def _sync_embed(self, embed_fn) -> None:
        """检测到嵌入后端切换（指纹不同）时，向量缓存整体失效。"""
        fp = self._fingerprint(embed_fn)
        if self._embed_fp and self._embed_fp != fp:
            self._vec_cache.clear()
        self._embed_fp = fp

    def set_embed_fn(self, embed_fn) -> None:
        """设置默认嵌入后端；与当前不同则自动失效向量缓存。"""
        self.embed_fn = embed_fn
        self._sync_embed(embed_fn)

    def clear_vec_cache(self) -> None:
        """清空向量缓存（语料大时释放内存）。"""
        self._vec_cache.clear()

    def _vec(self, cid: str, text: str, embed_fn) -> List[float]:
        vec = self._vec_cache.get(cid)
        if vec is None:
            vec = embed_fn(text, self.d)
            self._vec_cache[cid] = vec
        return vec

    def search(
        self,
        query: str,
        namespace: Optional[str] = None,
        top_k: int = 5,
        embed_fn=None,
        dup_threshold: float = 0.92,
    ) -> List[Dict]:
        emb = embed_fn or self.embed_fn or default_embed
        self._sync_embed(emb)
        cands = [c for c in self.chunks if namespace is None or c["namespace"] == namespace]
        if not cands:
            return []
        q_toks = tokenize(query)
        q_set = set(q_toks)
        N = len(cands)
        df: Dict[str, int] = {}
        doc_toks: List[List[str]] = []
        for c in cands:
            toks = self._tokens(c)
            doc_toks.append(toks)
            for t in set(toks):
                df[t] = df.get(t, 0) + 1
        avgdl = sum(len(t) for t in doc_toks) / max(1, N)
        k1, b = 1.5, 0.75
        q_vec = emb(query, self.d)

        scored: List[Dict] = []
        for c, toks in zip(cands, doc_toks):
            tf: Dict[str, int] = {}
            for t in toks:
                if t in q_set:
                    tf[t] = tf.get(t, 0) + 1
            bm25 = 0.0
            dl = len(toks)
            for t, f in tf.items():
                idf = math.log(1.0 + (N - df.get(t, 0) + 0.5) / (df.get(t, 0) + 0.5))
                bm25 += idf * (f * (k1 + 1)) / (f + k1 * (1 - b + b * dl / max(1.0, avgdl)))
            vec = self._vec(c["id"], c["text"], emb)
            cos = max(0.0, cosine(q_vec, vec))
            sem = hybrid_similarity(cos, query, c["text"])
            scored.append({
                "id": c["id"],
                "text": c["text"],
                "source": c["source"],
                "namespace": c["namespace"],
                "section": c["section"],
                "bm25": round(bm25, 4),
                "semantic": round(sem, 4),
                "_bm25": bm25,
                "_cos": cos,
            })

        max_bm25 = max((s["_bm25"] for s in scored), default=0.0) or 1.0
        for s in scored:
            s["score"] = round(0.5 * (s["_bm25"] / max_bm25) + 0.5 * s["semantic"], 4)
        scored.sort(key=lambda s: s["score"], reverse=True)

        # 近重复折叠：已选结果附近重复的素材不再重复占用返回名额
        picked: List[Dict] = []
        picked_vecs: List[List[float]] = []
        for s in scored:
            vec = self._vec_cache.get(s["id"])
            if vec is None:
                vec = emb(s["text"], self.d)
            if any(cosine(vec, pv) >= dup_threshold for pv in picked_vecs):
                continue
            picked.append(s)
            picked_vecs.append(vec)
            if len(picked) >= top_k:
                break
        for s in picked:
            s.pop("_bm25", None)
            s.pop("_cos", None)
        return picked

    # ------------------------------------------------------------------ #
    # 文件入库
    # ------------------------------------------------------------------ #
    def ingest_file(
        self,
        path: str,
        source: str = "",
        namespace: str = "general",
        max_chars: int = 400,
    ) -> List[str]:
        """直接读文件、解析文本、标题感知分块入库。

        支持 .txt/.md/.markdown/.csv/.jsonl/.json（内置），
        .pdf（需 pypdf 或 PyPDF2）、.docx（需 python-docx，可选依赖）。
        返回新分块 id 列表。
        """
        p = Path(path)
        text = parse_document(p)
        return self.add_document(
            text, source=source or p.name, namespace=namespace, max_chars=max_chars)

    # ------------------------------------------------------------------ #
    # 序列化
    # ------------------------------------------------------------------ #
    def stats(self) -> Dict:
        return {
            "chunks": len(self.chunks),
            "namespaces": self.namespaces(),
            "sources": len({c["source"] for c in self.chunks if c["source"]}),
        }

    def to_list(self) -> List[Dict]:
        return [dict(c) for c in self.chunks]

    @classmethod
    def from_list(cls, rows: Sequence[Dict], d: int = 64) -> "KnowledgeBase":
        return cls([dict(r) for r in rows or []], d=d)
