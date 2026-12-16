"""真实方案编制演示：通过挂载的 MCP Server 完成一份"信息化建设方案"。

场景：某制造企业编制下一年度信息化建设方案，素材来自需求调研纪要、
现状分析报告、上年度总结。走完整链路：
    立项 → 要求台账（从调研纪要抽取 must/criterion/format/content）
    → 大纲 → 素材入库+检索 → 逐章打包 → 事实一致性 → 每轮守卫
    → 审阅闸门（逐点举证）→ 输出可执行缺口清单

用法：python examples/proposal_task_run.py
"""

import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.verify_integration import HostClient, MCP_JSON, SERVER_KEY


def show(title, obj, excerpt=None):
    print(f"\n{'=' * 70}\n{title}\n{'-' * 70}")
    print(excerpt(obj) if excerpt else json.dumps(obj, ensure_ascii=False, indent=2)[:1600])


def main():
    entry = json.loads(MCP_JSON.read_text(encoding="utf-8"))["mcpServers"][SERVER_KEY]
    cli = HostClient(entry)
    cli.rpc("initialize", {"protocolVersion": "2024-11-05", "capabilities": {},
                           "clientInfo": {"name": "proposal-demo", "version": "1.0"}})
    cli.rpc("notifications/initialized", notify=True)
    with tempfile.TemporaryDirectory() as td:
        base = {"task_id": "it-infra-2027", "root": td}
        T = lambda n, a: cli.tool(f"jepa_context_{n}", {**base, **a})

        # ---------- 1. 立项 ----------
        goal = ("编制某制造企业2027年度信息化建设方案：梳理现状、明确建设目标、"
                "规划技术架构与实施路径、测算投资与收益")
        p, _, _ = T("task", {"action": "open", "goal": goal})
        print(f"[1] 立项: {p.get('task_id')}")

        # ---------- 2. 需求调研纪要 → 结构化要求台账 ----------
        brief = (
            "1. 方案必须包含现状分析（IT资产、系统清单、痛点），不得遗漏任何在用系统。\n"
            "2. 方案必须包含建设目标与量化指标（如系统可用性≥99.5%、报表T+1）。\n"
            "3. 验收标准：建设内容覆盖率100%，投资测算误差不超过10%。\n"
            "4. 格式要求：正文不少于8000字，含架构图与数据流图，A4排版，"
            "章节编号连续。\n"
            "5. 交付内容：方案正文PDF版 + 投资测算Excel版 + 实施甘特图。"
        )
        p, _, _ = T("requirement", {"action": "from_text", "text": brief})
        reqs = p.get("requirements", [])
        print(f"[2] 要求抽取: {len(reqs)} 条")
        for r in reqs:
            print(f"    [{r['type']:<9}] {r['text'][:44]}")

        # ---------- 3. 大纲 ----------
        p, _, _ = T("outline", {"action": "set_markdown", "markdown":
            "# 2027年度信息化建设方案\n## 一、现状分析\n## 二、建设目标\n"
            "## 三、技术架构\n## 四、实施路径\n## 五、投资与收益测算\n## 六、附录"})
        secs = p.get("sections", [])
        sec_title = {s["id"]: s.get("title", "") for s in secs}
        must_ids = [r["id"] for r in reqs if r["type"] == "must"]
        # 现状分析章绑 must[0]；建设目标章绑 must[1]
        cur = next(s["id"] for s in secs if "现状" in sec_title.get(s["id"], ""))
        tgt = next(s["id"] for s in secs if "目标" in sec_title.get(s["id"], ""))
        T("outline", {"action": "assign", "section_id": cur, "req_ids": must_ids[:1]})
        T("outline", {"action": "assign", "section_id": tgt, "req_ids": must_ids[1:]})
        print(f"[3] 大纲: {len(secs)} 章 -> " + " | ".join(sec_title.values()))

        # ---------- 4. 素材入库（现状报告 + 上年度总结，含重复块） ----------
        material = (
            "# 现状分析\n现有ERP系统（用友U8）、MES系统（自研）、OA系统（钉钉），"
            "共3套在用系统。IT资产120台服务器，年运维成本380万元。\n"
            "# 痛点\n数据孤岛严重，销售与生产数据手工对账，报表T+3。\n"
            "# 建设目标\n系统可用性≥99.5%，报表T+1，消除数据孤岛。\n"
            "# 技术架构\n采用微服务架构，消息队列解耦，容器化部署K8s。\n"
        )
        T("kb", {"action": "ingest", "text": material, "source": "现状分析报告.md",
                "namespace": "reference"})
        # 掺入重复块模拟检索污染
        T("kb", {"action": "ingest",
                 "text": "现有ERP系统（用友U8）、MES系统（自研）、OA系统（钉钉），"
                          "共3套在用系统。" * 5,
                 "source": "旧版纪要.md", "namespace": "reference"})
        hits, _, _ = T("kb", {"action": "search", "query": "在用系统与数据孤岛痛点",
                              "top_k": 4, "namespace": "reference"})
        show("[4] 知识库检索 '在用系统与数据孤岛痛点'",
             hits.get("hits", []),
             lambda h: "\n".join(f"    {x['score']:.3f} [{x['source']}] {x['text'][:52]}"
                                 for x in h))

        # ---------- 5. 逐章打包（真实喂给模型的上下文） ----------
        T("task", {"action": "add_items", "items": [
            "现状：ERP（用友U8）+MES（自研）+OA（钉钉）共3套在用系统，"
            "数据孤岛严重，报表T+3", "年运维成本380万元，IT资产120台服务器",
        ], "role": "reference", "shared": True})
        T("task", {"action": "add_items", "items": [
            "建设目标：系统可用性≥99.5%，报表T+1，消除数据孤岛",
            "技术架构：微服务+消息队列+K8s容器化",
        ], "section": tgt})
        pack, _, _ = T("section_pack", {"section_id": tgt, "budget": 8})
        show("[5] 章节打包 '建设目标' → 供模型写作的 prompt", pack,
             lambda x: x.get("rendered", "")[:600]
             + f"\n    [覆盖={len(x.get('coverage', []))}条 选中={len(x.get('selected', []))}项 "
             + f"token {x.get('tokens_before')}→{x.get('tokens_after')}]")

        # ---------- 6. 事实一致性（同一指标两处数字不一致） ----------
        T("fact", {"action": "add", "entity": "公司", "attribute": "年运维成本",
                   "value": "380万元", "chapter": "现状分析"})
        T("fact", {"action": "add", "entity": "公司", "attribute": "年运维成本",
                   "value": "420万元", "chapter": "投资与收益测算"})
        conflicts, _, _ = T("fact", {"action": "conflicts"})
        show("[6] 事实冲突检测", conflicts,
             lambda c: "\n".join(
                 f"    · {x['entity']}.{x['attribute']}: "
                 f"规范值={x['canonical_value']} | 冲突值={[v['value'] for v in x['variants']]}"
                 for x in c.get("conflicts", [])))

        # ---------- 7. 每轮调用前守卫（agent 会话累积） ----------
        boiler = "微服务架构订单服务通过消息队列与支付服务解耦日志集中采集K8s部署"
        msgs = [{"role": "system", "content": "你是方案编制助手，必须保留全部硬性约束。"
                 + goal}]
        msgs += [{"role": "user", "content": boiler} for _ in range(10)]
        msgs += [{"role": "user", "content": x} for x in [
            "现状：3套在用系统，数据孤岛，报表T+3",
            "建设目标：可用性≥99.5%，报表T+1，消除孤岛",
            "技术架构：微服务+消息队列+K8s",
            "确认现状；核对目标；给技术架构与实施路径",
        ]]
        g1, _, _ = cli.tool("jepa_context_agent", {
            "session_id": "proposal-writer", "messages": msgs, "budget": 6})
        g2, _, _ = cli.tool("jepa_context_agent", {
            "session_id": "proposal-writer", "messages": msgs[:4], "budget": 6})
        show("[7] 每轮调用前守卫（同一会话跨轮）", {
            "round1": {"intervened": g1["report"]["intervened"],
                       "消息": f"{len(msgs)}→{len(g1['messages'])}",
                       "σ": f"{g1['report']['before']['sigma']:+.2f}"
                             f"→{g1['report']['after']['sigma']:+.2f}",
                       "stats": g1["stats"]},
            "round2": {"intervened": g2["report"]["intervened"], "stats": g2["stats"]},
        })

        # ---------- 8. 终稿审阅闸门（逐点举证） ----------
        T("task", {"action": "add_items", "items": [
            "现状分析覆盖ERP/MES/OA三套在用系统，痛点数据孤岛与报表T+3",
            "建设目标含可用性≥99.5%、报表T+1、消除数据孤岛",
        ], "role": "draft"})
        review, _, _ = T("review", {})
        show("[8] 终稿覆盖审阅闸门（逐点举证）", review,
             lambda x: f"    通过={x.get('passed')} | must={x.get('must_ok')} "
             + f"| criterion覆盖={x.get('criterion_coverage')} | 冲突={len(x.get('conflicts', []))}"
             + f" | 检点 {x.get('points_covered')}/{x.get('points_total')}\n"
             + "\n".join(
                 f"    · {g['type']} [{g['status']}] {g['text'][:30]}"
                 + (f"\n        补写: {g.get('suggest', '')[:64]}" if g.get('suggest') else "")
                 for g in x.get("gaps", [])[:5]))

    cli.close()
    print(f"\n{'=' * 70}\n方案编制真实链路执行完毕（MCP 进程已关闭）")


if __name__ == "__main__":
    main()
