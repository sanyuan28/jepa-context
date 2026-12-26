"""命令行入口：doctor / pack / compact / demo。

既可直接被 Agent 用 subprocess 调，也可 import 后调用 manager API。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List

from .manager import JepaContextManager


def _load_lines(path: str) -> List[str]:
    """每行一项。path 为 '-' 时从标准输入读，供子进程管道式调用（如宿主内核的上下文守卫）。"""
    if path == "-":
        return [ln.strip() for ln in sys.stdin.read().splitlines() if ln.strip()]
    p = Path(path)
    return [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _print_geo(g) -> None:
    print(f"  需求 q = {g.q:.3f}  (q_exc={g.q_exc:.3f}, q_reg={g.q_reg:.3f})")
    print(f"  供给 k = {g.k:.3f}  (k_exc={g.k_exc:.3f}, k_tr={g.k_tr:.3f})")
    print(f"  余量 σ = k-q = {g.sigma:+.3f}  ->  {'坍缩：需干预' if g.collapsed else '健康'}")
    print(f"  有效秩 erank(H)={g.erank_H:.3f}  erank(Z)={g.erank_Z:.3f}  dim={g.dim}")
    print(f"  SIGReg 各向同性={g.iso_score:.3f}  近重复率={g.redundancy:.1%}  目标覆盖={g.mean_coverage:.1%}")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="jepa-ctx", description="JEPA 供需几何上下文管理器")
    sub = ap.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("doctor", help="诊断上下文坍缩")
    d.add_argument("--goal", required=True)
    d.add_argument("--items", help="上下文文件，每行一项；不填则从 stdin 读")
    d.add_argument("--semantic", action="store_true", help="启用语料内语义嵌入")

    p = sub.add_parser("pack", help="意图直达打包上下文")
    p.add_argument("--goal", required=True)
    p.add_argument("--items", required=True)
    p.add_argument("--budget", type=int, default=8)
    p.add_argument("--max-tokens", type=int, default=None)
    p.add_argument("--no-guarded", action="store_true")
    p.add_argument("--semantic", action="store_true", help="启用语料内语义嵌入")
    p.add_argument("--json", action="store_true", help="输出 JSON（供 Agent 解析）")

    c = sub.add_parser("compact", help="按需去重压缩，原地保存")
    c.add_argument("--goal", required=True)
    c.add_argument("--items", required=True)
    c.add_argument("--keep", type=int, default=12)
    c.add_argument("--semantic", action="store_true", help="启用语料内语义嵌入")

    s = sub.add_parser("summarize", help="摘要式压缩：抽取式(默认)或 LLM 摘要器")
    s.add_argument("--goal", required=True)
    s.add_argument("--items", required=True)
    s.add_argument("--max-tokens", type=int, default=200)
    s.add_argument("--semantic", action="store_true", help="启用语料内语义嵌入")
    s.add_argument("--json", action="store_true")

    t = sub.add_parser("task", help="长任务：要求台账/文档结构/覆盖审阅/检查点/事实/知识库")
    t.add_argument("action", choices=[
        "status", "add-req", "req-from-text", "outline", "assign", "allocate",
        "coverage", "review", "checkpoint", "restore", "checkpoints",
        "section-pack", "expand", "fact-add", "fact-extract", "fact-conflicts",
        "fact-check", "kb-ingest", "kb-ingest-file", "kb-search", "kb-stats",
    ])
    t.add_argument("--task-id", default="default")
    t.add_argument("--root", default=".jepa-ctx")
    t.add_argument("--goal", default=None)
    t.add_argument("--text", default=None)
    t.add_argument("--file", default=None)
    t.add_argument("--section", default=None)
    t.add_argument("--req-ids", default=None, help="逗号分隔的需求 id")
    t.add_argument("--req-type", default=None)
    t.add_argument("--weight", type=float, default=None)
    t.add_argument("--budget", type=int, default=8)
    t.add_argument("--max-tokens", type=int, default=None)
    t.add_argument("--total-tokens", type=int, default=40000)
    t.add_argument("--name", default=None)
    t.add_argument("--namespace", default="general")
    t.add_argument("--query", default=None)
    t.add_argument("--entity", default=None)
    t.add_argument("--attribute", default=None)
    t.add_argument("--value", default=None)
    t.add_argument("--semantic", action="store_true")
    t.add_argument("--no-detailed", action="store_true", help="coverage/review 退回整体相似度判定（默认逐点举证）")
    t.add_argument("--json", action="store_true")

    a = sub.add_parser("agent", help="Agent 每轮调用前的自动守卫：传入 messages JSON，演示坍缩干预")
    a.add_argument("--messages", required=True, help="messages JSON 数组 [{role,content}] 或含该数组的文件路径")
    a.add_argument("--goal", default=None)
    a.add_argument("--budget", type=int, default=8)
    a.add_argument("--semantic", action="store_true")
    a.add_argument("--prefix-stable", action="store_true",
                   help="稳定前缀模式：坍缩时只从尾部裁剪，保留原始开头（前缀缓存友好）")
    a.add_argument("--task-id", default=None, help="可选长任务桥接：硬性约束自动 pinned")
    a.add_argument("--root", default=".jepa-ctx")
    a.add_argument("--json", action="store_true")

    m = sub.add_parser("memory", help="诊断 WorkBuddy 工作空间记忆并可选写检查点")
    m.add_argument("--workspace", required=True)
    m.add_argument("--goal", required=True)
    m.add_argument("--budget", type=int, default=8)
    m.add_argument("--checkpoint", action="store_true", help="生成 CHECKPOINT.md")
    m.add_argument("--risk", action="store_true", help="输出压缩风险 JSON")
    m.add_argument("--semantic", action="store_true", help="启用语料内语义嵌入")
    m.add_argument("--json", action="store_true")

    au = sub.add_parser("audit-serve", help="覆盖审计 HTTP 服务：供上下文压缩代理压缩前后调用")
    au.add_argument("--host", default="127.0.0.1")
    au.add_argument("--port", type=int, default=8791)
    au.add_argument("--verbose", action="store_true", help="打印每个请求的访问日志")

    ao = sub.add_parser("audit", help="一次性覆盖审计：读 JSON 请求体，输出检点级覆盖与回滚建议")
    ao.add_argument("--payload", default=None, help="JSON 请求体文件；不填则从 stdin 读")

    fo = sub.add_parser("fold", help="压缩闸门：压前裁决(plan) / 压后复核(verify) / 一站式(decide)")
    fo.add_argument("--action", choices=["plan", "verify", "decide"], default="plan")
    fo.add_argument("--payload", default=None, help="JSON 请求体文件；不填则从 stdin 读")

    demo = sub.add_parser("demo", help="运行内置坍缩演示")
    demo.add_argument("--json", action="store_true")
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)

    if args.cmd == "demo":
        from examples.demo import run_demo
        run_demo(as_json=args.json)
        return 0

    if args.cmd == "audit-serve":
        from .audit_api import serve as serve_audit
        serve_audit(host=args.host, port=args.port, verbose=args.verbose)
        return 0

    if args.cmd == "fold":
        from .foldguard import FoldGuard
        if args.payload:
            raw = Path(args.payload).read_text(encoding="utf-8")
        else:
            raw = sys.stdin.read()
        try:
            payload = json.loads(raw)
        except (ValueError, TypeError):
            print("请求体不是合法 JSON", file=sys.stderr)
            return 1
        try:
            guard = FoldGuard(
                payload.get("requirements"),
                threshold=float(payload.get("threshold", 0.8)),
                semantic=bool(payload.get("semantic", False)),
            )
            if args.action == "plan":
                out = guard.plan(payload.get("blocks"), payload.get("fold_ids"),
                                 str(payload.get("summary_text") or "")).as_dict()
            elif args.action == "verify":
                out = guard.verify(payload.get("blocks"), payload.get("fold_ids"),
                                   str(payload.get("summary_text") or ""))
            else:
                out = guard.decide(payload.get("blocks"), payload.get("fold_ids"),
                                   str(payload.get("summary_text") or ""))
        except ValueError as exc:
            print(f"裁决失败：{exc}", file=sys.stderr)
            return 1
        print(json.dumps({"ok": True, **out}, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "audit":
        from .audit_api import audit_context
        if args.payload:
            raw = Path(args.payload).read_text(encoding="utf-8")
        else:
            raw = sys.stdin.read()
        try:
            payload = json.loads(raw)
        except (ValueError, TypeError):
            print("请求体不是合法 JSON", file=sys.stderr)
            return 1
        try:
            out = audit_context(payload)
        except ValueError as exc:
            print(f"审计失败：{exc}", file=sys.stderr)
            return 1
        print(json.dumps({"ok": True, **out}, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "doctor":
        lines = _load_lines(args.items) if args.items else [l.strip() for l in sys.stdin if l.strip()]
        mgr = JepaContextManager(semantic=args.semantic)
        mgr.set_goal(args.goal)
        mgr.add_many(lines)
        print("上下文坍缩诊断：")
        _print_geo(mgr.diagnose())
        return 0

    if args.cmd == "pack":
        mgr = JepaContextManager(semantic=args.semantic)
        mgr.set_goal(args.goal)
        mgr.add_many(_load_lines(args.items))
        res = mgr.pack(budget=args.budget, guarded=not args.no_guarded, max_tokens=args.max_tokens)
        if args.json:
            print(json.dumps(res.as_dict(), ensure_ascii=False, indent=2))
        else:
            print("=== 打包前 ==="); _print_geo(res.before)
            print("=== 打包后 ==="); _print_geo(res.after)
            print(f"\n选中 {len(res.selected)}/{len(res.selected)+len(res.dropped)} 项，"
                  f"guarded 换入 {res.guarded_swaps} 次，"
                  f"token 估算 {res.tokens_before} -> {res.tokens_after}")
            print(res.render())
        return 0

    if args.cmd == "agent":
        from .autoguard import AutoGuard
        raw = args.messages
        p = Path(raw)
        if p.exists():
            raw = p.read_text(encoding="utf-8")
        try:
            messages = json.loads(raw)
        except (ValueError, TypeError):
            print("messages 不是合法 JSON 数组", file=sys.stderr)
            return 1
        ag = AutoGuard(budget=args.budget, semantic=args.semantic,
                       prefix_stable=getattr(args, "prefix_stable", False))
        if args.task_id:
            from .longtask import LongTaskContext
            ag.bind_long_task(LongTaskContext.open(args.task_id, root=args.root),
                              goal=args.goal or "")
        out_msgs, report = ag.prepare(
            messages, goal=args.goal if not args.task_id else None)
        payload = {
            "messages": out_msgs,
            "report": report.as_dict(),
            "stats": ag.stats(),
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "summarize":
        mgr = JepaContextManager(semantic=args.semantic)
        mgr.set_goal(args.goal)
        mgr.add_many(_load_lines(args.items))
        res = mgr.summarize(max_tokens=args.max_tokens)
        if args.json:
            print(json.dumps(res, ensure_ascii=False, indent=2))
        else:
            print(f"模式：{res['mode']}  token 估算 {res['tokens_before']} -> {res['tokens_after']}")
            print("=== 摘要 ===")
            print(res["summary"])
        return 0

    if args.cmd == "memory":
        from .workbuddy import build_manager, compression_risk, write_checkpoint
        mgr = build_manager(args.workspace, args.goal)
        if args.semantic:
            mgr.semantic = True
        if not mgr.items:
            print(f"未找到工作空间记忆：{args.workspace}/.workbuddy-ai/memory")
            return 0
        geo = mgr.diagnose()
        if args.risk:
            print(json.dumps(compression_risk(args.goal, [i.text for i in mgr.items], args.budget),
                             ensure_ascii=False, indent=2))
            return 0
        if args.json:
            print(json.dumps({"geometry": geo.as_dict(), "roles": mgr.role_report()},
                             ensure_ascii=False, indent=2))
        else:
            print(f"工作空间记忆诊断（{len(mgr.items)} 条）：")
            _print_geo(geo)
            print("\n来源明细：")
            for r in mgr.role_report():
                print(f"  {r['role']:<16} items={r['items']:<3} tokens={r['tokens']:<5} "
                      f"近重复={r['redundancy']:.0%} erank={r['erank']}")
        if args.checkpoint:
            path = write_checkpoint(args.workspace, args.goal,
                                    [i.text for i in mgr.items], budget=args.budget)
            print(f"\n检查点已写入：{path}")
        return 0

    if args.cmd == "task":
        from .longtask import LongTaskContext
        ctx = LongTaskContext.open(args.task_id, root=args.root)
        if args.goal:
            ctx.set_goal(args.goal)
        text = args.text
        # kb-ingest-file 需要原始路径交给文档解析器，不当纯文本读
        if args.file and args.action != "kb-ingest-file":
            text = Path(args.file).read_text(encoding="utf-8")
        action = args.action
        result = None
        if action == "status":
            result = ctx.status()
        elif action == "add-req":
            result = ctx.add_requirement(
                text or "", type=args.req_type, weight=args.weight, chapter=args.section or "",
            ).to_dict()
        elif action == "req-from-text":
            result = [r.to_dict() for r in ctx.add_requirements_from_text(text or "", chapter=args.section or "")]
        elif action == "outline":
            result = [s.to_dict() for s in ctx.set_outline_from_markdown(text or "")]
        elif action == "assign":
            ids = [x.strip() for x in (args.req_ids or "").split(",") if x.strip()]
            result = {"ok": ctx.assign_requirements(args.section or "", ids)}
        elif action == "allocate":
            result = ctx.allocate_budget(args.total_tokens)
        elif action == "coverage":
            result = ctx.coverage(detailed=not args.no_detailed)
        elif action == "review":
            result = ctx.review(detailed=not args.no_detailed)
        elif action == "checkpoint":
            result = ctx.checkpoint(args.name)
        elif action == "restore":
            result = {"ok": ctx.restore_checkpoint(args.name or "")}
        elif action == "checkpoints":
            result = ctx.list_checkpoints()
        elif action == "section-pack":
            result = ctx.pack_section(args.section or "", budget=args.budget, max_tokens=args.max_tokens)
        elif action == "expand":
            result = ctx.expand(args.section or args.name or "")
        elif action == "fact-add":
            result = ctx.add_fact(args.entity or "", args.attribute or "", args.value or "",
                                  chapter=args.section or "").to_dict()
        elif action == "fact-extract":
            result = [f.to_dict() for f in ctx.extract_facts(text or "", chapter=args.section or "")]
        elif action == "fact-conflicts":
            result = ctx.fact_conflicts()
        elif action == "fact-check":
            result = ctx.fact_check([text] if text else None)
        elif action == "kb-ingest":
            result = {"ids": ctx.ingest(text or "", source=args.name or "", namespace=args.namespace)}
        elif action == "kb-ingest-file":
            # --file 指向文档路径；支持 txt/md/csv/jsonl/pdf/docx
            result = {"ids": ctx.ingest_file(
                args.file or "", source=args.name or "", namespace=args.namespace)}
        elif action == "kb-search":
            result = ctx.search_kb(args.query or "", namespace=args.namespace, top_k=args.budget)
        elif action == "kb-stats":
            result = ctx.kb.stats()
        if args.json:
            print(json.dumps(result, ensure_ascii=False, indent=2))
        else:
            print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "compact":
        mgr = JepaContextManager(semantic=args.semantic)
        mgr.set_goal(args.goal)
        mgr.add_many(_load_lines(args.items))
        removed = mgr.compact(keep=args.keep)
        Path(args.items).write_text(
            "\n".join(i.text for i in mgr.items) + "\n", encoding="utf-8"
        )
        print(f"移除 {removed} 条冗余上下文，保留 {len(mgr.items)} 条 -> {args.items}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
