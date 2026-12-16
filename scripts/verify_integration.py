"""接入实测：以 WorkBuddy 宿主的方式读取 ~/.workbuddy-ai/mcp.json，
按配置的 command/args/cwd/env 拉起 jepa-context MCP Server，跑完整会话并逐项校验。

用法：python scripts/verify_integration.py
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

MCP_JSON = Path.home() / ".workbuddy-ai" / "mcp.json"
SERVER_KEY = "jepa-context"

BOILER = "微服务架构订单服务通过消息队列与支付服务解耦日志集中采集K8s部署ConfigMap"
GOAL = "确认慢查询导致超时；核对签名校验逻辑；给出回滚步骤与监控指标"
ITEMS = [BOILER] * 12 + [
    "orders表缺少(status,created_at)联合索引导致P99 4.7s超过支付超时阈值",
    "支付回调验签前未按字典序排序导致SIGN_INVALID订单停留PAYING",
    "回滚payment-gateway至v2.8.1关闭strict_sign并观察支付成功率",
]


class HostClient:
    """模拟 WorkBuddy 宿主：按 mcp.json 条目启动并做 JSON-RPC 通信。"""

    def __init__(self, entry: dict):
        env = {**os.environ, **{k: str(v) for k, v in (entry.get("env") or {}).items()}}
        self.proc = subprocess.Popen(
            [entry["command"], *entry.get("args", [])],
            cwd=entry.get("cwd") or None,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
        )
        self._id = 0

    def rpc(self, method: str, params: dict | None = None, notify: bool = False, timeout: float = 20.0):
        self._id += 1
        msg = {"jsonrpc": "2.0", "method": method}
        if not notify:
            msg["id"] = self._id
        if params is not None:
            msg["params"] = params
        self.proc.stdin.write(json.dumps(msg, ensure_ascii=False) + "\n")
        self.proc.stdin.flush()
        if notify:
            return None
        line = self.proc.stdout.readline()
        if not line:
            err = self.proc.stderr.read()
            raise RuntimeError(f"server closed stdout. stderr={err[:500]}")
        return json.loads(line)

    def tool(self, name: str, arguments: dict):
        t0 = time.perf_counter()
        resp = self.rpc("tools/call", {"name": name, "arguments": arguments})
        dt = (time.perf_counter() - t0) * 1000
        res = resp.get("result", {})
        text = res.get("content", [{}])[0].get("text", "")
        try:
            payload = json.loads(text)
        except Exception:
            payload = text
        return payload, bool(res.get("isError")), dt

    def close(self):
        try:
            self.proc.stdin.close()
        except Exception:
            pass
        self.proc.terminate()
        try:
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()


def main() -> int:
    print("=" * 66)
    print("jepa-context 接入实测（模拟 WorkBuddy 宿主）")
    print("=" * 66)

    # 1. 读取并校验 mcp.json 配置
    if not MCP_JSON.exists():
        print(f"[FAIL] 未找到 {MCP_JSON}")
        return 1
    cfg = json.loads(MCP_JSON.read_text(encoding="utf-8"))
    entry = cfg.get("mcpServers", {}).get(SERVER_KEY)
    if not entry:
        print(f"[FAIL] mcp.json 中没有 {SERVER_KEY} 条目")
        return 1
    cmd_path = Path(entry["command"])
    args_paths = [Path(a) for a in entry.get("args", []) if a.endswith(".py")]
    checks = [
        ("command 存在", cmd_path.exists(), str(cmd_path)),
        ("启动脚本存在", all(p.exists() for p in args_paths), str(args_paths[0]) if args_paths else ""),
        ("cwd 存在", Path(entry.get("cwd", "")).is_dir(), entry.get("cwd", "")),
        ("transport=stdio", entry.get("transport", "stdio") == "stdio", entry.get("transport", "stdio")),
    ]
    for label, ok, detail in checks:
        print(f"[{'PASS' if ok else 'FAIL'}] 配置: {label}  ({detail})")

    client = HostClient(entry)
    results = []

    def check(name: str, cond: bool, detail: str = ""):
        results.append((name, cond))
        print(f"[{'PASS' if cond else 'FAIL'}] {name}  {detail}")

    try:
        # 2. 握手
        init = client.rpc("initialize", {
            "protocolVersion": "2024-11-05", "capabilities": {},
            "clientInfo": {"name": "workbuddy-host-sim", "version": "1.0"},
        })
        info = init["result"]["serverInfo"]
        check("initialize", info.get("name") == "jepa-context",
              f"serverInfo={info} protocol={init['result']['protocolVersion']}")
        client.rpc("notifications/initialized", notify=True)
        pong = client.rpc("ping")
        check("ping", pong.get("result") == {}, str(pong.get("result")))

        # 3. tools/list
        tl = client.rpc("tools/list")
        names = [t["name"] for t in tl["result"]["tools"]]
        check("tools/list", len(names) == 17, f"{len(names)} 个: {names}")

        # 4. 有状态会话流
        p, err, dt = client.tool("jepa_context_reset", {"session_id": "live"})
        check("reset(session=live)", not err and p.get("ok"), f"{dt:.1f}ms")
        p, err, dt = client.tool("jepa_context_set_goal", {"session_id": "live", "goal": GOAL})
        check("set_goal", not err and p.get("ok"), f"aspects={p.get('aspects')} {dt:.1f}ms")
        p, err, dt = client.tool("jepa_context_add", {
            "session_id": "live", "items": ITEMS, "role": "retrieved"})
        check("add 15 项", not err and p.get("total") == len(ITEMS), f"total={p.get('total')} {dt:.1f}ms")

        p, err, dt = client.tool("jepa_context_diagnose", {"session_id": "live"})
        check("diagnose 检测坍缩", not err and p.get("collapsed") is True,
              f"q={p.get('q'):.2f} k={p.get('k'):.2f} σ={p.get('sigma'):+.2f} "
              f"erank={p.get('erank_H'):.2f} 近重复={p.get('redundancy'):.0%} {dt:.1f}ms")

        p, err, dt = client.tool("jepa_context_pack", {"session_id": "live", "budget": 6})
        sel = p.get("selected", [])
        check("pack 恢复供给", not err and p["after"]["sigma"] > p["before"]["sigma"] and len(sel) > 0,
              f"selected={len(sel)} σ {p['before']['sigma']:+.2f}->{p['after']['sigma']:+.2f} "
              f"token {p.get('tokens_before')}->{p.get('tokens_after')} {dt:.1f}ms")
        check("pack 无近重复", len({s['text'] for s in sel}) == len(sel), f"{len(sel)} 条互不重复")

        p, err, dt = client.tool("jepa_context_compact", {"session_id": "live", "keep": 8})
        check("compact 按需压缩", not err and p.get("removed", 0) > 0,
              f"removed={p.get('removed')} remaining={p.get('remaining')} {dt:.1f}ms")

        # 4b. 语义模式 + 摘要
        p, err, dt = client.tool("jepa_context_pack", {
            "goal": GOAL, "items": ITEMS, "budget": 6, "semantic": True})
        check("semantic pack", not err and len(p.get("selected", [])) > 0,
              f"selected={len(p.get('selected', []))} σ {p['before']['sigma']:+.2f}->"
              f"{p['after']['sigma']:+.2f} {dt:.1f}ms")
        p, err, dt = client.tool("jepa_context_summarize", {
            "goal": GOAL, "items": ITEMS, "max_tokens": 120})
        check("summarize 抽取式摘要", not err and p.get("mode") == "extractive"
              and bool(p.get("summary")) and p["tokens_after"] <= p["tokens_before"],
              f"tokens {p.get('tokens_before')}->{p.get('tokens_after')} {dt:.1f}ms")

        # 5. guard 多轮 Agent 循环
        msgs = [{"role": "system", "content": "系统指令：用中文简洁回答，保留硬约束。"}]
        msgs += [{"role": "user", "content": BOILER} for _ in range(10)]
        msgs += [{"role": "user", "content": t} for t in ITEMS[-3:]]
        msgs += [{"role": "user", "content": "确认慢查询导致超时；核对签名校验逻辑；给出回滚步骤；补充监控指标"}]
        p, err, dt = client.tool("jepa_context_guard", {"messages": msgs, "budget": 5})
        rep = p.get("report", {})
        out_msgs = p.get("messages", [])
        check("guard 坍缩干预", not err and rep.get("intervened") is True,
              f"σ {rep['before']['sigma']:+.2f}->{rep['after']['sigma']:+.2f} "
              f"消息 {len(msgs)}->{len(out_msgs)} token {rep.get('tokens_before')}->{rep.get('tokens_after')} {dt:.1f}ms")
        check("guard 保留 system", any(m["role"] == "system" for m in out_msgs), f"out roles={[m['role'] for m in out_msgs]}")

        # 第二轮：把回答追加后应判定健康/不干预（这里健康判定取决于需求面数）
        msgs2 = out_msgs + [{"role": "assistant", "content": "已定位慢查询、签名校验与回滚步骤。"}]
        p2, err2, dt2 = client.tool("jepa_context_guard", {"messages": msgs2, "budget": 5})
        rep2 = p2.get("report", {})
        check("guard 第二轮不误伤", not err2, f"intervened={rep2.get('intervened')} {dt2:.1f}ms")

        # 5b. agent 工具：进程内会话保留干预历史 + 累计统计
        p, err, dt = client.tool("jepa_context_agent", {
            "session_id": "live-agent", "messages": msgs, "budget": 5})
        check("agent 会话守卫", not err and p.get("stats", {}).get("calls") == 1
              and p.get("report", {}).get("intervened") is True,
              f"stats={p.get('stats')} {dt:.1f}ms")
        p, err, dt = client.tool("jepa_context_agent", {
            "session_id": "live-agent", "messages": msgs2, "budget": 5})
        check("agent 统计累积跨轮", not err and p.get("stats", {}).get("calls") == 2,
              f"stats={p.get('stats')} {dt:.1f}ms")

        # 6. 长任务：需求台账 / 章节树 / 章节打包 / 审阅
        with tempfile.TemporaryDirectory() as td:
            base = {"task_id": "live-bid", "root": td}
            p, err, dt = client.tool("jepa_context_task", {
                **base, "action": "open", "goal": "编写投标技术方案"})
            check("task open", not err and p.get("task_id") == "live-bid", f"{dt:.1f}ms")
            p, err, dt = client.tool("jepa_context_requirement", {
                **base, "action": "from_text",
                "text": "1. 投标文件必须密封递交，否则按废标处理。\n"
                        "2. 技术方案评分：总体架构设计合理得 10 分。\n"
                        "3. 投标人具备 ISO9001 认证证书。",
            })
            check("requirement from_text", not err and p.get("added") == 3,
                  f"added={p.get('added')} {dt:.1f}ms")
            reqs = p.get("requirements", [])
            scoring = next(r for r in reqs if r["type"] == "criterion")
            mandatory = next(r for r in reqs if r["type"] == "must")
            p, err, dt = client.tool("jepa_context_outline", {
                **base, "action": "set_markdown",
                "markdown": "# 技术方案\n## 总体架构\n# 商务响应"})
            secs = p.get("sections", [])
            check("outline set_markdown", not err and len(secs) == 3, f"sections={len(secs)} {dt:.1f}ms")
            sec_ids = [s["id"] for s in secs]
            client.tool("jepa_context_outline", {
                **base, "action": "assign", "section_id": sec_ids[1], "req_ids": [scoring["id"]]})
            client.tool("jepa_context_task", {
                **base, "action": "add_items",
                "items": ["ISO9001 认证证书（编号 12345）"], "role": "qualification", "shared": True})
            client.tool("jepa_context_task", {
                **base, "action": "add_items",
                "items": ["技术方案：总体架构设计合理，得 10 分，采用微服务分层架构"],
                "section": sec_ids[1]})
            p, err, dt = client.tool("jepa_context_section_pack", {
                **base, "section_id": sec_ids[1], "budget": 6})
            sel_ids = {s["id"] for s in p.get("selected", [])}
            check("section_pack 保留废标项+共享事实",
                  not err and f"req-{mandatory['id']}" in sel_ids
                  and "ISO9001 认证证书（编号 12345）" in [s["text"] for s in p.get("selected", [])],
                  f"selected={len(sel_ids)} σ {p.get('before', {}).get('sigma', 0):+.2f}->"
                  f"{p.get('after', {}).get('sigma', 0):+.2f} {dt:.1f}ms")
            p, err, dt = client.tool("jepa_context_review", {**base, "scoring_threshold": 0.8})
            check("review 覆盖闸门", not err and "passed" in p and "gaps" in p
                  and "points_total" in p and "points_covered" in p,
                  f"passed={p.get('passed')} gaps={len(p.get('gaps', []))} "
                  f"检点 {p.get('points_covered')}/{p.get('points_total')} {dt:.1f}ms")

        # 7. 会话隔离
        client.tool("jepa_context_reset", {"session_id": "iso-a"})
        client.tool("jepa_context_set_goal", {"session_id": "iso-a", "goal": "确认慢查询"})
        client.tool("jepa_context_add", {"session_id": "iso-a", "items": ["orders表缺少联合索引"]})
        pa, _, _ = client.tool("jepa_context_diagnose", {"session_id": "iso-a"})
        pb, _, _ = client.tool("jepa_context_diagnose", {"session_id": "live"})
        check("会话隔离", pa.get("n_items") == 1 and pb.get("n_items") != 1,
              f"iso-a n={pa.get('n_items')} live n={pb.get('n_items')}")

        # 8. 无状态工具 + 错误路径
        p, err, dt = client.tool("jepa_context_diagnose", {"goal": GOAL, "items": ITEMS})
        check("无状态 diagnose", not err and p.get("collapsed") is True, f"σ={p.get('sigma'):+.2f} {dt:.1f}ms")
        p, err, dt = client.tool("no_such_tool", {})
        check("未知工具返回 isError", err is True, f"isError={err} {dt:.1f}ms")

    finally:
        client.close()

    passed = sum(1 for _, ok in results if ok)
    total = len(results)
    print("-" * 66)
    print(f"结果: {passed}/{total} 项通过")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
