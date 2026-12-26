"""audit_api —— 把 jepa-context 的覆盖几何暴露成压缩代理可调用的审计服务。

背景
----
billion-context 一类的"传输层压缩代理"把上下文管理当成 token 预算问题：它的
健康度指标是前缀缓存命中率与净 token 收益，衡量的是**压得省不省**，不衡量
**压得对不对**。压缩一旦把含硬性约束的证据折进分层摘要，模型下一轮读到的是
一段自然语言转述，"必须 A4 / PDF / 不少于 5000 字"这类约束会静默失效。

本模块把"压缩前后覆盖是否退化"变成一次 HTTP 调用：

    POST /audit   压缩前后各调一次，拿到检点级覆盖、缺口与回滚建议
    POST /plan    压前裁决：哪些块一压就丢 must 检点（不可压），能省多少 token
    POST /verify  压后复核：模拟折叠后的视图，退化则给出该回滚哪几块
    GET  /health  健康检查

设计约束
--------
- 纯标准库，零依赖，与 jepa-context 主体一致。
- 无状态：压缩代理持有会话状态，审计只做一次无副作用的判定。
- 可解释：每条判定都能落到具体检点、具体证据块，而不是一个总分。
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional, Sequence

from .embed import embed as default_embed
from .embed import hybrid_similarity
from .embedders import CorpusSemanticEmbedder
from .ledger import RequirementLedger
from .linalg import cosine

SERVICE = "jepa-context-audit"

_MAX_BODY = 8 * 1024 * 1024
_RESTORE_MIN_SCORE = 0.45
_RESTORE_TOP = 5
_EMBED_CACHE_MAX = 8
_EMBED_CACHE: Dict[str, Any] = {}
_EMBED_CACHE_LOCK = threading.Lock()


# ---------------------------------------------------------------------- #
# 入参归一
# ---------------------------------------------------------------------- #
def _coerce_rows(value: Any, prefix: str) -> List[Dict[str, Any]]:
    """把 items/archived 归一成 [{id, text, compressed}]。

    支持三种写法：字符串数组、对象数组、单个字符串。压缩代理通常把折叠后的
    块以 `compressed=True` 送进来，其 text 是摘要文本 —— 摘要本身仍可能覆盖
    检点，所以照常参与举证，只是会额外记一个 compressed 标记。
    """
    rows: List[Dict[str, Any]] = []
    if value is None:
        return rows
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"{prefix}: 必须是数组或字符串")
    for k, row in enumerate(value):
        if isinstance(row, str):
            rows.append({"id": f"{prefix}{k}", "text": row, "compressed": False})
        elif isinstance(row, dict):
            text = row.get("text") or row.get("content") or row.get("summary") or ""
            rows.append({
                "id": str(row.get("id") or f"{prefix}{k}"),
                "text": str(text),
                "compressed": bool(row.get("compressed", False)),
                "tokens": row.get("tokens"),
            })
        else:
            raise ValueError(f"{prefix}: 第 {k} 项必须是字符串或对象")
    return rows


def _resolve_embedder(semantic: bool, corpus: Sequence[str], d: int):
    """语义模式在给定语料上拟合共现嵌入并缓存；否则用特征哈希。"""
    if not semantic:
        return default_embed
    corpus = [c for c in corpus if c]
    key = hashlib.md5(("\x00".join(corpus)).encode("utf-8")).hexdigest()[:16] + f":{d}"
    with _EMBED_CACHE_LOCK:
        hit = _EMBED_CACHE.get(key)
        if hit is not None:
            return hit
    fn = CorpusSemanticEmbedder(corpus, d=d)
    with _EMBED_CACHE_LOCK:
        if len(_EMBED_CACHE) >= _EMBED_CACHE_MAX:
            _EMBED_CACHE.pop(next(iter(_EMBED_CACHE)))
        _EMBED_CACHE[key] = fn
    return fn


def clear_embed_cache() -> None:
    with _EMBED_CACHE_LOCK:
        _EMBED_CACHE.clear()


# ---------------------------------------------------------------------- #
# 回滚定位
# ---------------------------------------------------------------------- #
def _restore_candidates(
    missing_points: Sequence[Dict[str, Any]],
    archived: Sequence[Dict[str, Any]],
    emb,
    d: int,
    min_score: float = _RESTORE_MIN_SCORE,
    top: int = _RESTORE_TOP,
) -> List[Dict[str, Any]]:
    """为缺失检点在归档块里找最可能的原文出处。

    这是审计服务里最"代理"的一步：不只说"你丢了东西"，而是说"丢在 b3 里，
    解压它"。同一归档块被多个检点命中时只保留最高分，避免回滚建议膨胀。
    """
    if not archived or not missing_points:
        return []
    vecs = [emb(a["text"], d) for a in archived]
    best: Dict[str, Dict[str, Any]] = {}
    for pt in missing_points:
        probe = str(pt.get("key") or pt.get("text") or "")
        if not probe:
            continue
        g = emb(probe, d)
        for k, row in enumerate(archived):
            s = hybrid_similarity(cosine(g, vecs[k]), probe, row["text"])
            if s < min_score:
                continue
            cur = best.get(row["id"])
            if cur is None or s > cur["score"]:
                best[row["id"]] = {
                    "archived_id": row["id"],
                    "score": round(s, 4),
                    "for_point": pt.get("text", ""),
                }
    return sorted(best.values(), key=lambda x: -x["score"])[:top]


# ---------------------------------------------------------------------- #
# 核心：一次审计
# ---------------------------------------------------------------------- #
def audit_context(payload: Dict[str, Any]) -> Dict[str, Any]:
    """对一次"当前可见上下文"做覆盖审计。

    payload 字段：
        requirements   必填。要求数组，或整段要求文本（自动切分）
        items          必填。当前可见的上下文块 [{id, text, compressed}]
        archived       可选。已被折叠的原文块，用于回滚定位
        threshold      可选。要求级覆盖率闸门，默认 0.8
        point_threshold 可选。检点级证据相似度下限，默认 0.32
        semantic       可选。true 时用语料共现嵌入
        baseline       可选。{points_total, points_covered} 压缩前基线，用于算退化
        d              可选。嵌入维度，默认 64
    """
    started = time.perf_counter()
    if not isinstance(payload, dict):
        raise ValueError("请求体必须是 JSON 对象")

    reqs = payload.get("requirements")
    if reqs in (None, "", []):
        raise ValueError("requirements 不能为空：至少给一条要求")

    items = _coerce_rows(payload.get("items"), "m")
    archived = _coerce_rows(payload.get("archived"), "a")
    d = int(payload.get("d") or 64)
    threshold = float(payload.get("threshold", 0.8))
    point_threshold = float(payload.get("point_threshold", 0.32))
    semantic = bool(payload.get("semantic", False))
    detailed = bool(payload.get("detailed", True))
    chapter = str(payload.get("chapter", ""))

    ledger = RequirementLedger()
    if isinstance(reqs, str):
        ledger.from_text(reqs, chapter=chapter)
    elif isinstance(reqs, (list, tuple)):
        for row in reqs:
            if isinstance(row, str):
                ledger.add(row, chapter=chapter)
            elif isinstance(row, dict):
                text = str(row.get("text") or "")
                if not text.strip():
                    continue
                ledger.add(
                    text,
                    type=row.get("type"),
                    weight=row.get("weight"),
                    chapter=str(row.get("chapter") or chapter),
                    id=row.get("id"),
                )
            else:
                raise ValueError("requirements 的每一项必须是字符串或对象")
    else:
        raise ValueError("requirements 必须是字符串或数组")
    if not ledger.requirements:
        raise ValueError("requirements 解析后为空：检查是否只含空白或纯符号")

    texts = [r["text"] for r in items]
    ids = [r["id"] for r in items]
    emb = _resolve_embedder(semantic, texts + [r["text"] for r in archived], d)

    if detailed:
        rows = ledger.coverage_detailed(
            texts, ids, embed_fn=emb, d=d, threshold=point_threshold)
    else:
        rows = ledger.coverage(texts, ids, embed_fn=emb, d=d)
    summary = ledger.coverage_summary()

    total_points = sum(r.get("points_total", 0) for r in rows)
    covered_points = sum(r.get("points_covered", 0) for r in rows)
    coverage = covered_points / max(1, total_points)

    gaps: List[Dict[str, Any]] = []
    missing_points: List[Dict[str, Any]] = []
    for row in rows:
        if row["status"] == "covered":
            continue
        miss = [c for c in row.get("checklist", []) if c.get("status") != "covered"]
        missing_points.extend(miss)
        gap = {
            "id": row["id"],
            "type": row.get("type", ""),
            "text": row["text"],
            "status": row["status"],
            "score": row.get("score", 0.0),
            "points_total": row.get("points_total", 0),
            "points_covered": row.get("points_covered", 0),
            "suggest": row.get("suggest", ""),
            "missing_points": [c.get("text", "") for c in miss][:6],
            "evidence_ids": row.get("evidence_ids", []),
        }
        gaps.append(gap)

    restore = _restore_candidates(missing_points, archived, emb, d)

    must_missing = list(summary.get("must_missing", []))
    if must_missing:
        verdict = "critical"
    elif coverage < threshold:
        verdict = "degraded"
    else:
        verdict = "healthy"

    baseline = payload.get("baseline") or {}
    delta: Optional[int] = None
    if isinstance(baseline, dict) and baseline.get("points_covered") is not None:
        try:
            delta = int(covered_points) - int(baseline["points_covered"])
        except (TypeError, ValueError):
            delta = None

    if verdict == "critical":
        advice = (
            "硬性约束未被满足：这是压缩后最危险的退化。"
            f"先 decompress {len(restore)} 个归档块，再重新 fold。"
        )
    elif verdict == "degraded":
        advice = (
            f"检点覆盖率 {coverage:.0%} 低于闸门 {threshold:.0%}："
            f"建议回滚 {len(restore)} 个归档块后再压缩。"
        )
    else:
        advice = "覆盖达标：本次压缩没有丢失可举证的检点。"

    return {
        "verdict": verdict,
        "passed": verdict == "healthy",
        "advice": advice,
        "points_total": total_points,
        "points_covered": covered_points,
        "points_coverage": round(coverage, 4),
        "delta_points": delta,
        "threshold": threshold,
        "detailed": detailed,
        "must_missing": must_missing,
        "must_total": summary.get("must_total", 0),
        "requirements": rows,
        "gaps": gaps,
        "restore": restore,
        "summary": summary,
        "blocks": {
            "visible": len(items),
            "compressed": sum(1 for r in items if r["compressed"]),
            "archived": len(archived),
        },
        "elapsed_ms": round((time.perf_counter() - started) * 1000, 2),
    }


# ---------------------------------------------------------------------- #
# HTTP 层
# ---------------------------------------------------------------------- #
def _fold_call(kind: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    """把 /plan、/verify 请求转给 foldguard（延迟导入，避免模块环）。"""
    from .foldguard import plan_fold, verify_fold

    if not isinstance(payload, dict):
        raise ValueError("请求体必须是 JSON 对象")
    requirements = payload.get("requirements")
    if requirements in (None, "", []):
        raise ValueError("requirements 不能为空：至少给一条要求")
    blocks = payload.get("blocks")
    if blocks in (None, [], ""):
        raise ValueError("blocks 不能为空：至少给一个上下文块")
    fold_ids = payload.get("fold_ids")
    if not isinstance(fold_ids, (list, tuple)) or not fold_ids:
        raise ValueError("fold_ids 不能为空：至少给一个要折叠的块 id")

    common = {
        "summary_text": str(payload.get("summary_text") or ""),
        "threshold": float(payload.get("threshold", 0.8)),
        "semantic": bool(payload.get("semantic", False)),
        "d": int(payload.get("d") or 64),
    }
    started = time.perf_counter()
    if kind == "plan":
        out = plan_fold(requirements, blocks, list(fold_ids), **common).as_dict()
    else:
        out = verify_fold(requirements, blocks, list(fold_ids), **common)
    out["elapsed_ms"] = round((time.perf_counter() - started) * 1000, 2)
    return out


class _Handler(BaseHTTPRequestHandler):
    server_version = f"{SERVICE}"
    protocol_version = "HTTP/1.1"

    _PATHS = {
        "/audit": "audit", "/__audit/audit": "audit",
        "/plan": "plan", "/__audit/plan": "plan",
        "/verify": "verify", "/__audit/verify": "verify",
    }

    def _send(self, code: int, obj: Dict[str, Any]) -> None:
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path in ("/health", "/__audit/health", "/"):
            self._send(200, {"ok": True, "service": SERVICE, "version": _version()})
        else:
            self._send(404, {"ok": False, "error": f"未知路径 {path}"})

    def do_POST(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        kind = self._PATHS.get(path)
        if kind is None:
            self._send(404, {"ok": False, "error": f"未知路径 {path}"})
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            self._send(400, {"ok": False, "error": "Content-Length 非法"})
            return
        if length <= 0:
            self._send(400, {"ok": False, "error": "空请求体"})
            return
        if length > _MAX_BODY:
            self._send(413, {"ok": False, "error": "请求体过大"})
            return
        raw = self.rfile.read(length)
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            self._send(400, {"ok": False, "error": f"JSON 解析失败：{exc}"})
            return
        try:
            if kind == "audit":
                result = audit_context(payload)
            else:
                result = _fold_call(kind, payload)
        except ValueError as exc:
            self._send(400, {"ok": False, "error": str(exc)})
            return
        except Exception as exc:  # noqa: BLE001 - 服务端不能因单次请求崩溃
            self._send(500, {"ok": False, "error": f"审计失败：{type(exc).__name__}: {exc}"})
            return
        self._send(200, {"ok": True, **result})

    def log_message(self, fmt: str, *args: Any) -> None:  # noqa: A003
        if getattr(self.server, "verbose", False):
            super().log_message(fmt, *args)


def _version() -> str:
    try:
        from . import __version__
        return __version__
    except Exception:  # noqa: BLE001
        return "unknown"


class AuditServer:
    """可嵌入的审计服务；`serve()` 后台起线程，`stop()` 收尾。"""

    def __init__(self, host: str = "127.0.0.1", port: int = 8791, verbose: bool = False):
        self.host = host
        self.port = int(port)
        self.httpd = ThreadingHTTPServer((self.host, self.port), _Handler)
        self.httpd.verbose = verbose  # type: ignore[attr-defined]
        self.httpd.daemon_threads = True
        self.port = self.httpd.server_address[1]
        self._thread: Optional[threading.Thread] = None

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def serve(self) -> "AuditServer":
        self._thread = threading.Thread(
            target=self.httpd.serve_forever, kwargs={"poll_interval": 0.2},
            name="jepa-audit", daemon=True,
        )
        self._thread.start()
        return self

    def stop(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def __enter__(self) -> "AuditServer":
        return self.serve()

    def __exit__(self, *exc: Any) -> None:
        self.stop()


def serve(host: str = "127.0.0.1", port: int = 8791, verbose: bool = False) -> None:
    """前台阻塞运行（CLI 用）。"""
    srv = AuditServer(host=host, port=port, verbose=verbose)
    print(f"[{SERVICE}] listening on {srv.base_url}  (POST /audit /plan /verify, GET /health)")
    try:
        srv.httpd.serve_forever(poll_interval=0.3)
    except KeyboardInterrupt:
        pass
    finally:
        srv.httpd.server_close()
        print(f"[{SERVICE}] stopped")
