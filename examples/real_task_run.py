"""真实任务演示：通过挂载的 MCP Server（按 ~/.workbuddy-ai/mcp.json 拉起进程），
让 Agent 从零完成一份"2026 年度经营分析报告"。

完整链路：
    1. 任务立项 + 目标
    2. 从需求简报抽取结构化要求台账（硬性约束自动 pinned）
    3. 建立文档大纲并绑定要求
    4. 素材入库知识库（含重复块），做混合检索
    5. 逐章打包上下文（供模型写作的真实 prompt）
    6. 事实一致性检查（同一指标两处数字不一致 → 冲突）
    7. 每轮调用前的自动守卫（agent 工具，会话累积统计）
    8. 终稿覆盖审阅闸门（硬性约束 100% / 缺口清单）

用法：python examples/real_task_run.py
"""

import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.verify_integration import HostClient, MCP_JSON, SERVER_KEY


def show(title, obj, excerpt=None):
    print(f"\n{'=' * 66}\n{title}\n{'-' * 66}")
    if excerpt:
        print(excerpt(obj))
    else:
        print(json.dumps(obj, ensure_ascii=False, indent=2)[:1800])


def main():
    entry = json.loads(MCP_JSON.read_text(encoding="utf-8"))["mcpServers"][SERVER_KEY]
    cli = HostClient(entry)
    cli.rpc("initialize", {"protocolVersion": "2024-11-05", "capabilities": {},
                           "clientInfo": {"name": "real-task-demo", "version": "1.0"}})
    cli.rpc("notifications/initialized", notify=True)
    with tempfile.TemporaryDirectory() as td:
        base = {"task_id": "annual-report-2026", "root": td}
        T = lambda n, a: cli.tool(f"jepa_context_{n}", {**base, **a})

        # 1. 立项
        goal = "编写2026年度经营分析报告：回顾全年业绩、说明关键举措、制定下一年计划"
        p, err, _ = T("task", {"action": "open", "goal": goal})
        print(f"[1] 立项: {p.get('task_id')} | 目标: {goal}")

        # 2. 需求简报 → 结构化台账
        brief = (
            "1. 报告必须包含全年营收与利润数据，使用财务系统最终口径，不得使用预估数。\n"
            "2. 报告必须包含下一年度经营计划，覆盖市场、产品、团队三方面。\n"
            "3. 验收标准：数据准确率100%，全部数字标注来源与统计口径。\n"
            "4. 格式要求：正文不少于5000字，含至少3张图表，A4排版。\n"
            "5. 交付内容：PDF正式版 + Word可编辑版。"
        )
        p, err, _ = T("requirement", {"action": "from_text", "text": brief})
        reqs = p.get("requirements", [])
        print(f"[2] 要求抽取: 共 {len(reqs)} 条")
        for r in reqs:
            print(f"    - [{r['type']:<9}] {r['text'][:46]}")

        # 3. 大纲 + 绑定要求
        p, _, _ = T("outline", {"action": "set_markdown", "markdown":
            "# 2026年度经营分析报告\n## 全年业绩回顾\n## 关键举措\n## 下一年度计划\n## 附录与口径说明"})
        secs = p.get("sections", [])
        sec_title = {s["id"]: s.get("title", "") for s in secs}
        must_ids = [r["id"] for r in reqs if r["type"] == "must"]
        plan_sec = next(s["id"] for s in secs if "计划" in sec_title.get(s["id"], ""))
        perf_sec = next(s["id"] for s in secs if "业绩" in sec_title.get(s["id"], ""))
        T("outline", {"action": "assign", "section_id": perf_sec, "req_ids": must_ids[:1]})
        T("outline", {"action": "assign", "section_id": plan_sec, "req_ids": must_ids[1:]})
        print(f"[3] 大纲: {len(secs)} 章 -> " + " | ".join(sec_title.values()))

        # 4. 素材入库 + 检索（含重复块）
        material = (
            "# 业绩数据\n2026年公司全年营收1.2亿元，同比增长18%，净利润2400万元。\n"
            "# 关键举措\n产品线上新3个版本，客户续约率提升至87%，团队扩编至120人。\n"
            "# 下一年计划\n市场方面拓展华东区域，产品方面推进智能化，团队方面补充数据岗位。\n"
        )
        kb_ids, _, _ = T("kb", {"action": "ingest", "text": material, "source": "经营简报.md",
                                "namespace": "reference"})
        # 掺入重复块模拟检索污染
        T("kb", {"action": "ingest", "text": "2026年公司全年营收1.2亿元，同比增长18%，净利润2400万元。\n" * 6,
                 "source": "旧版草稿.md", "namespace": "reference"})
        st, _, _ = T("kb", {"action": "stats"})
        sr, _, _ = T("kb", {"action": "search", "query": "全年营收与利润数据", "top_k": 4,
                             "namespace": "reference"})
        hits = sr.get("hits", [])
        show("[4] 知识库检索 '全年营收与利润数据'", hits,
             lambda h: "\n".join(f"    {x['score']:.3f} [{x['source']}] {x['text'][:50]}" for x in h)
             + f"\n    分块总数={st['chunks']}（含重复文档），近重复已折叠")

        # 5. 逐章打包（真实喂给模型的上下文）
        T("task", {"action": "add_items", "items": [
            "2026年公司全年营收1.2亿元，净利润2400万元（来源：财务系统最终口径）",
            "客户续约率提升至87%，团队扩编至120人",
        ], "role": "reference", "shared": True})
        T("task", {"action": "add_items", "items": [
            "市场方面拓展华东区域，产品方面推进智能化",
        ], "section": plan_sec})
        pack, _, _ = T("section_pack", {"section_id": plan_sec, "budget": 8})
        show("[5] 章节打包 '下一年度计划' → 供模型写作的 prompt", pack,
             lambda x: x.get("rendered", "")[:700]
             + f"\n    [覆盖={x.get('coverage')} 选中={len(x.get('selected', []))}项 "
             + f"token {x.get('tokens_before')}→{x.get('tokens_after')}]")

        # 6. 事实一致性：同一指标两处数字不一致
        T("fact", {"action": "add", "entity": "公司", "attribute": "全年营收", "value": "1.2亿元",
                   "chapter": "全年业绩回顾"})
        T("fact", {"action": "add", "entity": "公司", "attribute": "全年营收", "value": "1.25亿元",
                   "chapter": "附录与口径说明"})
        conflicts, _, _ = T("fact", {"action": "conflicts"})
        show("[6] 事实冲突检测", conflicts)

        # 7. 每轮调用前守卫（agent 会话累积）
        boiler = "微服务架构订单服务通过消息队列与支付服务解耦日志集中采集K8s部署"
        msgs = [{"role": "system", "content": "你是报告撰写助手，必须保留全部硬性约束。"}]
        msgs += [{"role": "user", "content": boiler} for _ in range(10)]
        msgs += [{"role": "user", "content": x} for x in [
            "2026年公司全年营收1.2亿元，净利润2400万元",
            "验收标准：数据准确率100%，全部数字标注来源",
            "下一年计划覆盖市场、产品、团队三方面",
            "确认全年数据；核对计划覆盖；给出口径说明",
        ]]
        g1, _, _ = cli.tool("jepa_context_agent", {
            "session_id": "annual-report-writer", "messages": msgs, "budget": 6})
        g2, _, _ = cli.tool("jepa_context_agent", {
            "session_id": "annual-report-writer", "messages": msgs[:4], "budget": 6})
        show("[7] 每轮调用前守卫（同一会话跨轮）", {
            "round1": {"intervened": g1["report"]["intervened"],
                       "消息": f"{len(msgs)}→{len(g1['messages'])}",
                       "σ": f"{g1['report']['before']['sigma']:+.2f}→{g1['report']['after']['sigma']:+.2f}",
                       "stats": g1["stats"]},
            "round2": {"intervened": g2["report"]["intervened"], "stats": g2["stats"]},
        })

        # 8. 终稿审阅闸门
        # 补一条证据项让硬性约束覆盖
        T("task", {"action": "add_items", "items": [
            "全年营收1.2亿元、净利润2400万元，下一年度计划覆盖市场产品团队三方面",
        ], "role": "draft"})
        review, _, _ = T("review", {})
        show("[8] 终稿覆盖审阅闸门", review,
             lambda x: f"    通过={x.get('passed')} | must={x.get('must_ok')} "
             + f"| criterion覆盖={x.get('criterion_coverage')} | 冲突={len(x.get('conflicts', []))}\n"
             + "\n".join(f"    · {g}" for g in x.get("gaps", [])[:6]))

    cli.close()
    print(f"\n{'=' * 66}\n真实任务链路执行完毕（MCP 进程已关闭）")


if __name__ == "__main__":
    main()
