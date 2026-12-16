"""长任务持久化：把上下文项、需求台账、章节树、事实台账、知识库与检查点落盘。

目录结构（默认 `<root>/<task_id>/`）：
    task.json            任务元信息（goal、created、updated、config）
    items.jsonl          上下文项（含 role/section/pinned/meta/archived）
    requirements.jsonl   需求台账
    outline.json         章节树
    facts.jsonl          事实台账
    kb.jsonl             知识库分块
    decisions.jsonl      决策日志（append-only）
    checkpoints/*.json   检查点快照（items/requirements/outline/facts/kb/meta）

所有写操作走「临时文件 + os.replace」原子替换；jsonl 追加写。
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional


def _now() -> float:
    return time.time()


class TaskStore:
    def __init__(self, task_id: str, root: str = ".jepa-ctx"):
        self.task_id = task_id
        self.root = Path(root)
        self.dir = self.root / task_id
        self.ckpt_dir = self.dir / "checkpoints"

    # ------------------------------------------------------------------ #
    # 初始化 / 原子写
    # ------------------------------------------------------------------ #
    def ensure(self) -> "TaskStore":
        self.dir.mkdir(parents=True, exist_ok=True)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        return self

    def exists(self) -> bool:
        return self.dir.is_dir()

    @staticmethod
    def _atomic_write(path: Path, text: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + f".tmp{os.getpid()}")
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)

    @staticmethod
    def _read_json(path: Path, default: Any) -> Any:
        if not path.exists():
            return default
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return default

    def _write_jsonl(self, path: Path, rows: List[Dict]) -> None:
        text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        self._atomic_write(path, text)

    def _read_jsonl(self, path: Path) -> List[Dict]:
        if not path.exists():
            return []
        rows = []
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except Exception:
                continue
        return rows

    # ------------------------------------------------------------------ #
    # meta
    # ------------------------------------------------------------------ #
    def save_meta(self, meta: Dict) -> None:
        self.ensure()
        meta = {**meta, "task_id": self.task_id, "updated": _now()}
        self._atomic_write(self.dir / "task.json", json.dumps(meta, ensure_ascii=False, indent=2))

    def load_meta(self) -> Dict:
        meta = self._read_json(self.dir / "task.json", {})
        return meta if isinstance(meta, dict) else {}

    # ------------------------------------------------------------------ #
    # 各实体
    # ------------------------------------------------------------------ #
    def save_items(self, items: List[Dict]) -> None:
        self.ensure()
        self._write_jsonl(self.dir / "items.jsonl", items)

    def load_items(self) -> List[Dict]:
        return self._read_jsonl(self.dir / "items.jsonl")

    def save_requirements(self, reqs: List[Dict]) -> None:
        self.ensure()
        self._write_jsonl(self.dir / "requirements.jsonl", reqs)

    def load_requirements(self) -> List[Dict]:
        return self._read_jsonl(self.dir / "requirements.jsonl")

    def save_outline(self, outline: Dict) -> None:
        self.ensure()
        self._atomic_write(self.dir / "outline.json", json.dumps(outline, ensure_ascii=False, indent=2))

    def load_outline(self) -> Dict:
        data = self._read_json(self.dir / "outline.json", {})
        return data if isinstance(data, dict) else {}

    def save_facts(self, facts: List[Dict]) -> None:
        self.ensure()
        self._write_jsonl(self.dir / "facts.jsonl", facts)

    def load_facts(self) -> List[Dict]:
        return self._read_jsonl(self.dir / "facts.jsonl")

    def save_kb(self, chunks: List[Dict]) -> None:
        self.ensure()
        self._write_jsonl(self.dir / "kb.jsonl", chunks)

    def load_kb(self) -> List[Dict]:
        return self._read_jsonl(self.dir / "kb.jsonl")

    # ------------------------------------------------------------------ #
    # 决策日志（append-only）
    # ------------------------------------------------------------------ #
    def log_decision(self, entry: Dict) -> None:
        self.ensure()
        entry = {"ts": _now(), **entry}
        path = self.dir / "decisions.jsonl"
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def load_decisions(self, limit: Optional[int] = None) -> List[Dict]:
        rows = self._read_jsonl(self.dir / "decisions.jsonl")
        return rows[-limit:] if limit else rows

    # ------------------------------------------------------------------ #
    # 检查点
    # ------------------------------------------------------------------ #
    def _ckpt_path(self, name: str) -> Path:
        safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in name)
        return self.ckpt_dir / f"{safe}.json"

    def save_checkpoint(self, name: str, snapshot: Dict) -> str:
        self.ensure()
        payload = {"name": name, "ts": _now(), "task_id": self.task_id, "snapshot": snapshot}
        path = self._ckpt_path(name)
        self._atomic_write(path, json.dumps(payload, ensure_ascii=False))
        return str(path)

    def load_checkpoint(self, name: str) -> Optional[Dict]:
        path = self._ckpt_path(name)
        if not path.exists():
            return None
        data = self._read_json(path, None)
        if not isinstance(data, dict):
            return None
        return data.get("snapshot")

    def list_checkpoints(self) -> List[Dict]:
        if not self.ckpt_dir.is_dir():
            return []
        out = []
        for p in sorted(self.ckpt_dir.glob("*.json")):
            data = self._read_json(p, {})
            out.append({"name": data.get("name", p.stem), "ts": data.get("ts", 0.0), "path": str(p)})
        out.sort(key=lambda r: r["ts"])
        return out

    def latest_checkpoint(self) -> Optional[Dict]:
        ckpts = self.list_checkpoints()
        if not ckpts:
            return None
        return self.load_checkpoint(ckpts[-1]["name"])

    # ------------------------------------------------------------------ #
    # 任务列表
    # ------------------------------------------------------------------ #
    @classmethod
    def list_tasks(cls, root: str = ".jepa-ctx") -> List[Dict]:
        base = Path(root)
        if not base.is_dir():
            return []
        out = []
        for d in sorted(base.iterdir()):
            if not d.is_dir():
                continue
            meta_path = d / "task.json"
            if meta_path.exists():
                meta = cls._read_json(meta_path, {})
            else:
                meta = {}
            out.append({
                "task_id": d.name,
                "goal": meta.get("goal", ""),
                "updated": meta.get("updated", 0.0),
                "has_checkpoints": (d / "checkpoints").is_dir() and any((d / "checkpoints").glob("*.json")),
            })
        out.sort(key=lambda r: r.get("updated", 0.0), reverse=True)
        return out
