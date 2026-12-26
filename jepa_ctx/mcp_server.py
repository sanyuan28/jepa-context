"""jepa-context 的 MCP Server（stdio，JSON-RPC 2.0，零依赖）。

把供需几何诊断 / 意图直达打包 / 按需压缩暴露成 MCP 工具，
任何支持 MCP 的 Agent 都能直接调用。

启动：
    python -m jepa_ctx.mcp_server
或（无需 PYTHONPATH）：
    python run_mcp.py

协议要点：
- stdio 上按行分隔 JSON-RPC 消息（MCP stdio transport）
- stdout 只输出协议消息，日志走 stderr
- 支持 initialize / notifications/initialized / ping / tools/list / tools/call
"""

from __future__ import annotations

import json
import sys
import traceback
from typing import Any, Dict, List, Optional

from . import __version__
from .embed import split_aspects
from .longtask import LongTaskContext
from .manager import JepaContextManager
from .taskstore import TaskStore

DEFAULT_PROTOCOL = "2024-11-05"
SUPPORTED_PROTOCOLS = {"2024-11-05", "2025-03-26", "2025-06-18"}

# 进程内会话表：session_id -> {"mgr": JepaContextManager}
_SESSIONS: Dict[str, JepaContextManager] = {}
# 长任务会话表：root::task_id -> LongTaskContext
_TASKS: Dict[str, LongTaskContext] = {}
# Agent 守卫会话表：session_id -> AutoGuard（进程内保留干预历史）
_AGENTS: Dict[str, Any] = {}


def _get_task(args: Dict[str, Any]) -> LongTaskContext:
    tid = args.get("task_id") or "default"
    root = args.get("root") or ".jepa-ctx"
    key = f"{root}::{tid}"
    if key not in _TASKS:
        store = TaskStore(tid, root=root)
        if store.exists() and store.load_meta():
            _TASKS[key] = LongTaskContext.open(tid, root=root)
        else:
            _TASKS[key] = LongTaskContext(
                tid, root=root, goal=args.get("goal") or "",
                semantic=bool(args.get("semantic", False)),
            )
    return _TASKS[key]


def _session(sid: str = "default") -> JepaContextManager:
    if sid not in _SESSIONS:
        _SESSIONS[sid] = JepaContextManager()
    return _SESSIONS[sid]


def _build_manager(args: Dict[str, Any]) -> JepaContextManager:
    """优先用显式 goal+items 构建临时管理器；否则取/建会话。"""
    semantic = bool(args.get("semantic", False))
    if "items" in args and args["items"] is not None:
        mgr = JepaContextManager(semantic=semantic)
        mgr.set_goal(args.get("goal") or "context")
        for it in args["items"]:
            if isinstance(it, str):
                mgr.add(it, role=args.get("role") or "context")
            elif isinstance(it, dict):
                mgr.add(
                    it.get("text", ""),
                    role=it.get("role") or args.get("role") or "context",
                    pinned=bool(it.get("pinned", False)),
                    id=it.get("id"),
                )
        return mgr
    mgr = _session(args.get("session_id") or "default")
    if args.get("goal"):
        mgr.set_goal(args["goal"])
    if semantic and not mgr.semantic:
        mgr.semantic = True
    return mgr


# --------------------------------------------------------------------------- #
# 工具定义
# --------------------------------------------------------------------------- #
TOOLS: List[Dict[str, Any]] = [
    {
        "name": "jepa_context_diagnose",
        "description": (
            "用 SADL 供需几何诊断 Agent 上下文是否坍缩。返回需求 q、供给 k、"
            "σ=k-q（<0 即坍缩）、有效秩、近重复率、SIGReg 各向同性度。"
            "可传 goal+items 做无状态诊断，或只传 session_id 诊断会话状态。"
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "goal": {"type": "string", "description": "当前任务目标（按分号/句号切成需求面）"},
                "items": {"type": "array", "items": {"type": "string"}, "description": "候选上下文项"},
                "session_id": {"type": "string", "description": "会话 id，默认 default"},
                "semantic": {"type": "boolean", "default": False,
                             "description": "启用语料内语义嵌入（同义归一+共现扩散），识别同义改写"},
            },
        },
    },
    {
        "name": "jepa_context_pack",
        "description": (
            "INTACT 风格意图直达打包：按目标相关性 + 边际新意贪心选出预算内的上下文，"
            "跳过近重复项；返回可直接拼进 prompt 的上下文与打包前后供需报告。"
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "goal": {"type": "string"},
                "items": {"type": "array", "items": {"type": "string"}},
                "budget": {"type": "integer", "default": 8, "description": "最多保留多少条上下文"},
                "guarded": {"type": "boolean", "default": True, "description": "是否做局部换入修复"},
                "max_chars": {"type": "integer", "description": "可选字符预算"},
                "max_tokens": {"type": "integer", "description": "可选 token 预算（与 WorkBuddy 用量口径对齐）"},
                "semantic": {"type": "boolean", "default": False, "description": "启用语义嵌入"},
                "session_id": {"type": "string"},
            },
        },
    },
    {
        "name": "jepa_context_compact",
        "description": "SADL 式按需压缩：仅当 k<q（坍缩）时聚类去重，每簇保留最贴目标的代表；健康时不动。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "goal": {"type": "string"},
                "items": {"type": "array", "items": {"type": "string"}},
                "keep": {"type": "integer", "default": 12},
                "semantic": {"type": "boolean", "default": False, "description": "启用语义嵌入"},
                "session_id": {"type": "string"},
            },
        },
    },
    {
        "name": "jepa_context_summarize",
        "description": (
            "摘要式上下文压缩：把非 pinned 上下文压成一条摘要条目（pinned 原样保留）。"
            "默认用 TextRank+MMR 抽取式摘要（零依赖）；若配置了 JEPA_LLM_* 环境变量或"
            "set_summarizer 注入，则走 LLM 抽象式摘要。返回摘要文本、模式与前后供需/ token 报告。"
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "goal": {"type": "string"},
                "items": {"type": "array", "items": {"type": "string"}},
                "max_tokens": {"type": "integer", "default": 200, "description": "摘要 token 上限"},
                "semantic": {"type": "boolean", "default": False, "description": "启用语义嵌入"},
                "session_id": {"type": "string"},
            },
        },
    },
    {
        "name": "jepa_context_add",
        "description": "向会话追加上下文项。pinned=true 的项（系统指令/硬约束）永不被裁剪。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "session_id": {"type": "string", "default": "default"},
                "goal": {"type": "string"},
                "items": {"type": "array", "items": {"type": "string"}},
                "role": {"type": "string", "default": "context"},
                "pinned": {"type": "boolean", "default": False},
            },
            "required": ["items"],
        },
    },
    {
        "name": "jepa_context_set_goal",
        "description": "设置会话的当前任务目标（需求 q 由它计算）。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "session_id": {"type": "string", "default": "default"},
                "goal": {"type": "string"},
            },
            "required": ["goal"],
        },
    },
    {
        "name": "jepa_context_guard",
        "description": (
            "Agent 每轮调用模型前的自动守卫：传入 messages（[{role,content}]），"
            "健康时原样返回；坍缩时自动 pack 重排并保留 system 硬约束，返回新 messages 与报告。"
            "传 task_id 时走长任务桥接：该任务的硬性约束（must）自动作为 pinned 前缀注入。"
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "messages": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {"role": {"type": "string"}, "content": {"type": "string"}},
                    },
                },
                "goal": {"type": "string", "description": "可选；不传则从最近一条 user 消息自动抽取需求面"},
                "budget": {"type": "integer", "default": 8},
                "max_tokens": {"type": "integer"},
                "semantic": {"type": "boolean", "default": False, "description": "启用语义嵌入"},
                "prefix_stable": {
                    "type": "boolean",
                    "default": False,
                    "description": "稳定前缀模式：坍缩时只从尾部裁剪，保留原始开头，避免重排打破前缀缓存",
                },
                "task_id": {"type": "string", "description": "可选；长任务桥接，硬性约束自动 pinned"},
                "root": {"type": "string", "default": ".jepa-ctx"},
            },
            "required": ["messages"],
        },
    },
    {
        "name": "jepa_context_agent",
        "description": (
            "把守卫挂进 Agent 每轮调用链：按调用次数记录干预历史，返回当前 messages 的"
            "守卫投影、本轮报告与累计干预统计（调用数/干预数/省 token/丢弃项数）。"
            "同一个 session_id 的记忆在进程内保留，可在多轮对话里持续累积。"
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "session_id": {"type": "string", "default": "default"},
                "messages": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {"role": {"type": "string"}, "content": {"type": "string"}},
                    },
                },
                "goal": {"type": "string"},
                "budget": {"type": "integer", "default": 8},
                "max_tokens": {"type": "integer"},
                "semantic": {"type": "boolean", "default": False},
                "prefix_stable": {"type": "boolean", "default": False},
                "task_id": {"type": "string", "description": "可选；长任务桥接，硬性约束自动 pinned"},
                "root": {"type": "string", "default": ".jepa-ctx"},
            },
            "required": ["messages"],
        },
    },
    {
        "name": "jepa_context_reset",
        "description": "清空会话上下文（默认保留 pinned 项）。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "session_id": {"type": "string", "default": "default"},
                "keep_pinned": {"type": "boolean", "default": True},
            },
        },
    },
    {
        "name": "jepa_context_task",
        "description": (
            "长任务持久化：打开/保存/列出/查看任务状态/创建检查点/恢复检查点。"
            "任务数据落盘到 <root>/<task_id>/（items、需求台账、章节树、事实台账、知识库、决策日志）。"
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["open", "save", "status", "list", "checkpoint", "restore", "checkpoints", "add_items", "summarize"]},
                "task_id": {"type": "string", "default": "default"},
                "root": {"type": "string", "default": ".jepa-ctx"},
                "goal": {"type": "string"},
                "semantic": {"type": "boolean", "default": False},
                "name": {"type": "string", "description": "检查点名称"},
                "items": {"type": "array", "items": {"type": "string"}},
                "role": {"type": "string", "default": "context"},
                "section": {"type": "string", "default": ""},
                "shared": {"type": "boolean", "default": False},
                "pinned": {"type": "boolean", "default": False},
                "source": {"type": "string", "default": ""},
                "max_tokens": {"type": "integer", "default": 200},
            },
            "required": ["action"],
        },
    },
    {
        "name": "jepa_context_requirement",
        "description": (
            "要求台账：把任务说明/通知/招标文件拆成结构化条目（硬性约束 must/依据资料 input/"
            "验收标准 criterion/格式 format/交付内容 content），硬性约束自动 pinned；"
            "支持 add / from_text / list / coverage / export。"
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["add", "from_text", "list", "coverage", "export"]},
                "task_id": {"type": "string", "default": "default"},
                "root": {"type": "string", "default": ".jepa-ctx"},
                "text": {"type": "string"},
                "type": {"type": "string"},
                "weight": {"type": "number"},
                "chapter": {"type": "string"},
                "source": {"type": "string"},
                "path": {"type": "string", "description": "export 的 CSV 输出路径"},
                "detailed": {"type": "boolean", "default": True,
                             "description": "coverage 时逐点举证：每条要求拆成原子检点，输出 checklist/suggest"},
            },
            "required": ["action"],
        },
    },
    {
        "name": "jepa_context_outline",
        "description": "文档结构：set_markdown 解析大纲 / add 加章节 / assign 绑定要求 / allocate 分配 token 预算 / get 查看树。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["set_markdown", "add", "assign", "allocate", "get"]},
                "task_id": {"type": "string", "default": "default"},
                "root": {"type": "string", "default": ".jepa-ctx"},
                "markdown": {"type": "string"},
                "title": {"type": "string"},
                "level": {"type": "integer", "default": 1},
                "parent": {"type": "string"},
                "section_id": {"type": "string"},
                "req_ids": {"type": "array", "items": {"type": "string"}},
                "total_tokens": {"type": "integer", "default": 40000},
            },
            "required": ["action"],
        },
    },
    {
        "name": "jepa_context_section_pack",
        "description": (
            "按章节打包上下文：取本章要求相关项 + 全局共享事实（硬性约束/依据资料/公司信息）+ 邻章摘要，"
            "返回可直接拼进 prompt 的 rendered、选中项、章节要求覆盖与 token 报告。"
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "task_id": {"type": "string", "default": "default"},
                "root": {"type": "string", "default": ".jepa-ctx"},
                "section_id": {"type": "string"},
                "budget": {"type": "integer", "default": 8},
                "max_tokens": {"type": "integer"},
                "guarded": {"type": "boolean", "default": True},
            },
            "required": ["section_id"],
        },
    },
    {
        "name": "jepa_context_expand",
        "description": "可逆摘要：把 summary 条目还原为原始上下文项（返回被还原的 id 列表）。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "task_id": {"type": "string", "default": "default"},
                "root": {"type": "string", "default": ".jepa-ctx"},
                "summary_id": {"type": "string"},
            },
            "required": ["summary_id"],
        },
    },
    {
        "name": "jepa_context_fact",
        "description": "事实台账：add / extract 抽取金额、工期、日期、键值对；conflicts 检测跨章冲突；check 校验并可回填规范值。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["add", "extract", "conflicts", "check", "resolve"]},
                "task_id": {"type": "string", "default": "default"},
                "root": {"type": "string", "default": ".jepa-ctx"},
                "entity": {"type": "string"},
                "attribute": {"type": "string"},
                "value": {"type": "string"},
                "unit": {"type": "string"},
                "text": {"type": "string"},
                "texts": {"type": "array", "items": {"type": "string"}},
                "source_id": {"type": "string"},
                "chapter": {"type": "string"},
                "fact_id": {"type": "string"},
            },
            "required": ["action"],
        },
    },
    {
        "name": "jepa_context_review",
        "description": (
            "终稿覆盖闸门：检查硬性约束 100% 覆盖、验收/评分标准覆盖率、事实冲突，"
            "输出可执行缺口清单（逐点 checklist + 补写建议 suggest）。"
            "默认逐点举证：每条要求拆成原子检点（枚举/数值/分句）独立核对，"
            "不再只看整体相似度。"
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "task_id": {"type": "string", "default": "default"},
                "root": {"type": "string", "default": ".jepa-ctx"},
                "scoring_threshold": {"type": "number", "default": 0.8},
                "detailed": {"type": "boolean", "default": True,
                             "description": "逐点举证（默认开启）；false 退回整体相似度"},
            },
        },
    },
    {
        "name": "jepa_context_kb",
        "description": "素材知识库：ingest 标题感知分块入库；search 做 BM25+语义混合检索并折叠近重复；stats 查看分块统计。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["ingest", "search", "stats"]},
                "task_id": {"type": "string", "default": "default"},
                "root": {"type": "string", "default": ".jepa-ctx"},
                "text": {"type": "string"},
                "source": {"type": "string"},
                "namespace": {"type": "string", "default": "general"},
                "query": {"type": "string"},
                "top_k": {"type": "integer", "default": 5},
                "max_chars": {"type": "integer", "default": 400},
            },
            "required": ["action"],
        },
    },
    {
        "name": "jepa_context_audit",
        "description": (
            "覆盖审计（给压缩代理用）：传入要求 + 当前可见的上下文块（含已折叠的摘要块），"
            "返回检点级覆盖、缺口清单与「该解压哪一块」的回滚建议。"
            "上下文压缩前后各调一次即可判断压缩有没有把硬性约束压丢。"
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "requirements": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "要求列表；也可传整段要求文本由服务端自动切分",
                },
                "items": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "id": {"type": "string"},
                            "text": {"type": "string"},
                            "compressed": {"type": "boolean", "default": False},
                        },
                        "required": ["text"],
                    },
                    "description": "当前可见的上下文块；摘要块标 compressed=true",
                },
                "archived": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "id": {"type": "string"},
                            "text": {"type": "string"},
                        },
                        "required": ["text"],
                    },
                    "description": "已被折叠的原文块，用于定位回滚目标",
                },
                "threshold": {"type": "number", "default": 0.8},
                "semantic": {"type": "boolean", "default": False},
                "baseline": {
                    "type": "object",
                    "description": "压缩前基线 {points_total, points_covered}，用于算退化量",
                },
            },
            "required": ["requirements", "items"],
        },
    },
    {
        "name": "jepa_context_fold",
        "description": (
            "压缩闸门（给压缩代理用）：action=plan 做压前裁决——留一测试找出"
            "「承载 must 检点唯一证据」的块标为不可压，并把 token 收益与覆盖代价同表；"
            "action=verify 做压后复核——模拟折叠后的视图审计并给出回滚集；"
            "action=decide 一次拿到最终建议 allow/protect/rollback/reject。"
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["plan", "verify", "decide"]},
                "requirements": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "要求列表；也可传整段要求文本自动切分",
                },
                "blocks": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "id": {"type": "string"},
                            "text": {"type": "string"},
                        },
                        "required": ["id", "text"],
                    },
                    "description": "完整上下文块（含将要被折叠的块）",
                },
                "fold_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "计划折叠的块 id 列表",
                },
                "summary_text": {
                    "type": "string",
                    "description": "折叠后摘要文本（verify/decide 用；plan 只用于算收益）",
                },
                "threshold": {"type": "number", "default": 0.8},
                "semantic": {"type": "boolean", "default": False},
            },
            "required": ["action", "requirements", "blocks", "fold_ids"],
        },
    },
]


def _tool_result(payload: Any, is_error: bool = False) -> Dict[str, Any]:
    text = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False, indent=2)
    return {"content": [{"type": "text", "text": text}], "isError": is_error}


# --------------------------------------------------------------------------- #
# tools/call 分发
# --------------------------------------------------------------------------- #
def call_tool(name: str, args: Dict[str, Any]) -> Dict[str, Any]:
    try:
        if name == "jepa_context_set_goal":
            mgr = _session(args.get("session_id") or "default")
            mgr.set_goal(args.get("goal", ""))
            return _tool_result({"ok": True, "session_id": args.get("session_id") or "default",
                                 "aspects": split_aspects(mgr.goal)})

        if name == "jepa_context_add":
            mgr = _session(args.get("session_id") or "default")
            if args.get("goal"):
                mgr.set_goal(args["goal"])
            ids = []
            for it in args.get("items", []):
                if isinstance(it, str):
                    ids.append(mgr.add(it, role=args.get("role") or "context",
                                       pinned=bool(args.get("pinned", False))))
                else:
                    ids.append(mgr.add(it.get("text", ""), role=it.get("role") or "context",
                                       pinned=bool(it.get("pinned", False))))
            return _tool_result({"ok": True, "added": ids, "total": len(mgr.items)})

        if name == "jepa_context_diagnose":
            mgr = _build_manager(args)
            return _tool_result(mgr.diagnose().as_dict())

        if name == "jepa_context_pack":
            mgr = _build_manager(args)
            res = mgr.pack(
                budget=int(args.get("budget", 8)),
                guarded=bool(args.get("guarded", True)),
                max_chars=args.get("max_chars"),
                max_tokens=args.get("max_tokens"),
            )
            out = res.as_dict()
            out["rendered"] = res.render()
            out["selected"] = [{"id": i.id, "role": i.role, "pinned": i.pinned, "text": i.text}
                               for i in res.selected]
            return _tool_result(out)

        if name == "jepa_context_compact":
            mgr = _build_manager(args)
            removed = mgr.compact(keep=int(args.get("keep", 12)))
            return _tool_result({
                "removed": removed,
                "remaining": len(mgr.items),
                "items": [i.text for i in mgr.items],
            })

        if name == "jepa_context_summarize":
            mgr = _build_manager(args)
            res = mgr.summarize(
                max_tokens=int(args.get("max_tokens", 200)),
                goal=args.get("goal"),
            )
            return _tool_result(res)

        if name == "jepa_context_guard":
            from .autoguard import AutoGuard
            ag = AutoGuard(
                budget=int(args.get("budget", 8)),
                max_tokens=args.get("max_tokens"),
                semantic=bool(args.get("semantic", False)),
                prefix_stable=bool(args.get("prefix_stable", False)),
            )
            if args.get("task_id"):
                ag.bind_long_task(_get_task(args), goal=args.get("goal") or "")
            out_msgs, report = ag.prepare(
                args.get("messages") or [],
                goal=args.get("goal") if not args.get("task_id") else None,
                budget=int(args.get("budget", 8)),
                max_tokens=args.get("max_tokens"),
            )
            return _tool_result({"messages": out_msgs, "report": report.as_dict()})

        if name == "jepa_context_agent":
            from .autoguard import AutoGuard
            sid = args.get("session_id") or "default"
            if sid not in _AGENTS:
                ag = AutoGuard(
                    budget=int(args.get("budget", 8)),
                    max_tokens=args.get("max_tokens"),
                    semantic=bool(args.get("semantic", False)),
                    prefix_stable=bool(args.get("prefix_stable", False)),
                )
                if args.get("task_id"):
                    ag.bind_long_task(_get_task(args), goal=args.get("goal") or "")
                _AGENTS[sid] = ag
            ag = _AGENTS[sid]
            out_msgs, report = ag.prepare(
                args.get("messages") or [],
                goal=args.get("goal") if not (ag._task and args.get("goal") is None) else None,
                budget=int(args.get("budget", 8)),
                max_tokens=args.get("max_tokens"),
            )
            return _tool_result({
                "session_id": sid,
                "messages": out_msgs,
                "report": report.as_dict(),
                "stats": ag.stats(),
            })

        if name == "jepa_context_reset":
            sid = args.get("session_id") or "default"
            mgr = _session(sid)
            mgr.clear(keep_pinned=bool(args.get("keep_pinned", True)))
            return _tool_result({"ok": True, "session_id": sid, "remaining": len(mgr.items)})

        if name == "jepa_context_task":
            action = args.get("action", "status")
            if action == "list":
                return _tool_result({"tasks": TaskStore.list_tasks(args.get("root") or ".jepa-ctx")})
            ctx = _get_task(args)
            if action == "open":
                if args.get("goal"):
                    ctx.set_goal(args["goal"])
                return _tool_result(ctx.status())
            if action == "save":
                ctx.save()
                return _tool_result({"ok": True, **ctx.status()})
            if action == "status":
                return _tool_result(ctx.status())
            if action == "checkpoint":
                return _tool_result(ctx.checkpoint(args.get("name")))
            if action == "restore":
                ok = ctx.restore_checkpoint(args.get("name") or "")
                return _tool_result({"ok": ok, **ctx.status()})
            if action == "checkpoints":
                return _tool_result({"checkpoints": ctx.list_checkpoints()})
            if action == "add_items":
                ids = ctx.add_items(
                    args.get("items") or [], role=args.get("role") or "context",
                    section=args.get("section") or "", pinned=bool(args.get("pinned", False)),
                    shared=bool(args.get("shared", False)), source=args.get("source", ""),
                )
                return _tool_result({"ok": True, "ids": ids, "total": len(ctx.mgr.items)})
            if action == "summarize":
                out = ctx.summarize(
                    max_tokens=int(args.get("max_tokens", 200)),
                    section=args.get("section") or None,
                )
                return _tool_result(out)
            return _tool_result({"error": f"unknown action: {action}"}, is_error=True)

        if name == "jepa_context_requirement":
            action = args.get("action", "list")
            ctx = _get_task(args)
            if action == "add":
                req = ctx.add_requirement(
                    args.get("text", ""), type=args.get("type"), weight=args.get("weight"),
                    source=args.get("source", ""), chapter=args.get("chapter", ""),
                )
                return _tool_result({"ok": True, "requirement": req.to_dict()})
            if action == "from_text":
                reqs = ctx.add_requirements_from_text(args.get("text", ""), chapter=args.get("chapter", ""))
                return _tool_result({
                    "ok": True, "added": len(reqs),
                    "requirements": [r.to_dict() for r in reqs],
                    "summary": ctx.ledger.coverage_summary(),
                })
            if action == "coverage":
                return _tool_result(ctx.coverage(detailed=bool(args.get("detailed", True))))
            if action == "export":
                path = args.get("path") or f".jepa-ctx/{ctx.task_id}/coverage.csv"
                return _tool_result({"ok": True, "path": ctx.export_coverage(path)})
            return _tool_result({
                "requirements": [r.to_dict() for r in ctx.ledger.list()],
                "summary": ctx.ledger.coverage_summary(),
            })

        if name == "jepa_context_outline":
            action = args.get("action", "get")
            ctx = _get_task(args)
            if action == "set_markdown":
                secs = ctx.set_outline_from_markdown(args.get("markdown", ""))
                return _tool_result({"ok": True, "sections": [s.to_dict() for s in secs]})
            if action == "add":
                sec = ctx.add_section(
                    args.get("title", "未命名章节"), level=int(args.get("level", 1)),
                    parent=args.get("parent"), requirement_ids=args.get("req_ids"),
                )
                return _tool_result({"ok": True, "section": sec.to_dict()})
            if action == "assign":
                ok = ctx.assign_requirements(args.get("section_id", ""), args.get("req_ids") or [])
                return _tool_result({"ok": ok, "section": ctx.outline.get(args.get("section_id", "")).to_dict()
                                     if ctx.outline.get(args.get("section_id", "")) else None})
            if action == "allocate":
                alloc = ctx.allocate_budget(int(args.get("total_tokens", 40000)))
                return _tool_result({"ok": True, "allocation": alloc})
            return _tool_result({"tree": ctx.outline.tree(),
                                 "sections": [s.to_dict() for s in ctx.outline.list()]})

        if name == "jepa_context_section_pack":
            ctx = _get_task(args)
            out = ctx.pack_section(
                args.get("section_id", ""), budget=int(args.get("budget", 8)),
                max_tokens=args.get("max_tokens"), guarded=bool(args.get("guarded", True)),
            )
            return _tool_result(out)

        if name == "jepa_context_expand":
            ctx = _get_task(args)
            return _tool_result(ctx.expand(args.get("summary_id", "")))

        if name == "jepa_context_fact":
            action = args.get("action", "conflicts")
            ctx = _get_task(args)
            if action == "add":
                f = ctx.add_fact(args.get("entity", ""), args.get("attribute", ""),
                                 args.get("value", ""), unit=args.get("unit", ""),
                                 source_id=args.get("source_id", ""), chapter=args.get("chapter", ""))
                return _tool_result({"ok": True, "fact": f.to_dict()})
            if action == "extract":
                fs = ctx.extract_facts(args.get("text", ""), source_id=args.get("source_id", ""),
                                       chapter=args.get("chapter", ""))
                return _tool_result({"ok": True, "facts": [f.to_dict() for f in fs]})
            if action == "check":
                return _tool_result(ctx.fact_check(args.get("texts")))
            if action == "resolve":
                ok = ctx.facts.resolve_conflict(args.get("entity", ""), args.get("attribute", ""),
                                                args.get("fact_id", ""))
                if ok:
                    ctx.save()
                return _tool_result({"ok": ok})
            return _tool_result({"conflicts": ctx.fact_conflicts(),
                                 "canonical": ctx.facts.canonical_map()})

        if name == "jepa_context_review":
            ctx = _get_task(args)
            return _tool_result(ctx.review(
                scoring_threshold=float(args.get("scoring_threshold", 0.8)),
                detailed=bool(args.get("detailed", True)),
            ))

        if name == "jepa_context_kb":
            action = args.get("action", "stats")
            ctx = _get_task(args)
            if action == "ingest":
                ids = ctx.ingest(args.get("text", ""), source=args.get("source", ""),
                                 namespace=args.get("namespace", "general"),
                                 max_chars=int(args.get("max_chars", 400)))
                return _tool_result({"ok": True, "ids": ids, "stats": ctx.kb.stats()})
            if action == "search":
                return _tool_result({"hits": ctx.search_kb(
                    args.get("query", ""), namespace=args.get("namespace"),
                    top_k=int(args.get("top_k", 5)))})
            return _tool_result(ctx.kb.stats())

        if name == "jepa_context_audit":
            from .audit_api import audit_context
            return _tool_result(audit_context({
                "requirements": args.get("requirements"),
                "items": args.get("items"),
                "archived": args.get("archived") or [],
                "threshold": args.get("threshold", 0.8),
                "semantic": bool(args.get("semantic", False)),
                "baseline": args.get("baseline"),
            }))

        if name == "jepa_context_fold":
            from .foldguard import FoldGuard
            action = args.get("action", "plan")
            guard = FoldGuard(
                args.get("requirements"),
                threshold=float(args.get("threshold", 0.8)),
                semantic=bool(args.get("semantic", False)),
            )
            blocks = args.get("blocks")
            fold_ids = args.get("fold_ids")
            summary = str(args.get("summary_text") or "")
            if action == "plan":
                return _tool_result(guard.plan(blocks, fold_ids, summary).as_dict())
            if action == "verify":
                return _tool_result(guard.verify(blocks, fold_ids, summary))
            if action == "decide":
                return _tool_result(guard.decide(blocks, fold_ids, summary))
            return _tool_result({"error": f"unknown action: {action}"}, is_error=True)

        return _tool_result({"error": f"unknown tool: {name}"}, is_error=True)
    except Exception as exc:  # noqa: BLE001
        return _tool_result({"error": str(exc), "trace": traceback.format_exc(limit=3)}, is_error=True)


# --------------------------------------------------------------------------- #
# JSON-RPC 分发
# --------------------------------------------------------------------------- #
def handle_message(msg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    method = msg.get("method")
    mid = msg.get("id")
    is_notification = "id" not in msg

    if method == "initialize":
        client_pv = (msg.get("params") or {}).get("protocolVersion")
        pv = client_pv if client_pv in SUPPORTED_PROTOCOLS else DEFAULT_PROTOCOL
        return {
            "jsonrpc": "2.0",
            "id": mid,
            "result": {
                "protocolVersion": pv,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "jepa-context", "version": __version__},
            },
        }

    if method in ("notifications/initialized", "initialized"):
        return None  # 通知无响应

    if method == "ping":
        return {"jsonrpc": "2.0", "id": mid, "result": {}}

    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": mid, "result": {"tools": TOOLS}}

    if method == "tools/call":
        params = msg.get("params") or {}
        result = call_tool(params.get("name", ""), params.get("arguments") or {})
        return {"jsonrpc": "2.0", "id": mid, "result": result}

    if is_notification:
        return None

    return {
        "jsonrpc": "2.0",
        "id": mid,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def serve(stdin=None, stdout=None) -> int:
    stdin = stdin or sys.stdin
    stdout = stdout or sys.stdout
    for line in stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError as exc:
            resp = {"jsonrpc": "2.0", "id": None,
                    "error": {"code": -32700, "message": f"Parse error: {exc}"}}
            stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
            stdout.flush()
            continue
        try:
            resp = handle_message(msg)
        except Exception as exc:  # noqa: BLE001
            resp = {"jsonrpc": "2.0", "id": msg.get("id"),
                    "error": {"code": -32603, "message": str(exc)}}
        if resp is not None:
            stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
            stdout.flush()
    return 0


def main() -> int:
    return serve()


if __name__ == "__main__":
    raise SystemExit(main())
