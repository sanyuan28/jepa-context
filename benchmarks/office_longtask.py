"""通用办公长任务基准：年度总结/工作计划类任务，量化长任务能力。

场景不绑定标书：任意办公文档（总结、方案、报告、通知落实）都走同一套
要求台账 / 文档结构 / 章节打包 / 事实一致性 / 可逆摘要 / 覆盖审阅。

用法：
    python benchmarks/office_longtask.py
    python benchmarks/office_longtask.py --json
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from jepa_ctx import JepaContextManager, LongTaskContext  # noqa: E402

TOPICS = [
    "年度经营数据", "重点项目进展", "客户满意度", "成本费用控制", "团队建设与培训",
    "流程优化与提效", "风险与合规", "数字化转型", "跨部门协作", "下一年度计划",
]

MUST_TEMPLATES = [
    "所有数据必须注明来源与统计口径，不得使用未脱敏客户信息。",
    "总结必须包含问题分析与改进措施，否则视为不合格。",
    "报告必须在 12 月 20 日前提交部门负责人审核，逾期无效。",
    "涉及金额的表述必须与财务台账一致，不得自行估算。",
]
CRITERION_TEMPLATES = [
    "评价标准：{topic}分析完整、有量化对比，占 {w} 分。",
    "考核指标：{topic}需给出达成率与同比变化，权重 {w}。",
]
INPUT_TEMPLATES = [
    "依据资料：{topic}需引用财务台账、项目台账或系统导出数据。",
    "需提供{topic}相关附件、数据表或会议纪要作为依据。",
]
FORMAT_TEMPLATES = [
    "格式要求：{topic}部分按公司模板排版，正文不超过 3000 字。",
    "提交要求：文件命名为“部门-2026年度总结-姓名”，提交 PDF 与 Word 各一份。",
]
CONTENT_TEMPLATES = [
    "内容要求：{topic}需写明亮点、不足与下一步计划。",
    "交付内容：给出{topic}的成果清单、责任人与时间节点。",
]


def build_brief() -> tuple[str, dict]:
    lines = []
    for i in range(10):
        lines.append(f"{i + 1}. " + MUST_TEMPLATES[i % len(MUST_TEMPLATES)])
    for i in range(30):
        topic = TOPICS[i % len(TOPICS)]
        w = 2 + (i % 5)
        lines.append(f"{i + 1}. " + CRITERION_TEMPLATES[i % 2].format(topic=topic, w=w))
    for i in range(20):
        topic = TOPICS[i % len(TOPICS)]
        lines.append(f"{i + 1}. " + INPUT_TEMPLATES[i % 2].format(topic=topic))
    for i in range(10):
        topic = TOPICS[i % len(TOPICS)]
        lines.append(f"{i + 1}. " + FORMAT_TEMPLATES[i % 2].format(topic=topic))
    for i in range(10):
        topic = TOPICS[i % len(TOPICS)]
        lines.append(f"{i + 1}. " + CONTENT_TEMPLATES[i % 2].format(topic=topic))
    return "\n".join(lines), {"total": 80, "must": 10, "criterion": 30,
                              "input": 20, "format": 10, "content": 10}


def run_benchmark() -> dict:
    brief_text, expected = build_brief()
    with tempfile.TemporaryDirectory() as td:
        ctx = LongTaskContext("bench-office", root=td, goal="撰写 2026 年度部门工作总结与 2027 年工作计划")
        reqs = ctx.add_requirements_from_text(brief_text)
        type_counts = {}
        for r in reqs:
            type_counts[r.type] = type_counts.get(r.type, 0) + 1

        ctx.set_outline_from_markdown(
            "# 年度工作总结\n## 经营数据回顾\n## 重点项目与亮点\n## 问题与改进\n"
            "# 下一年度工作计划\n## 目标与指标\n## 资源需求"
        )
        sections = ctx.outline.list()
        target_sections = [s for s in sections if s.level == 2] or sections

        for i, r in enumerate(reqs):
            sec = target_sections[i % len(target_sections)]
            ctx.assign_requirements(sec.id, [r.id])
            ctx.add_item(
                r.text + " 响应：已按口径整理数据并附说明材料。",
                role="context", section=sec.id, source="draft",
            )
        for i in range(5):
            ctx.add_item(
                f"部门共享信息：2026 年部门在编 {120 + i} 人，负责核心业务系统运维与数据治理。",
                role="shared", shared=True, source="hr",
            )
        for i in range(50):
            ctx.add_item(
                f"通用噪声{i}：公司成立于 2005 年，办公面积 3000 平方米，员工 500 人，服务网络覆盖全国。",
                role="retrieved", source="noise",
            )
        boiler = "微服务架构订单服务通过消息队列与支付服务解耦日志集中采集K8s部署ConfigMap管理"
        ctx.add_items([boiler] * 100, role="retrieved", source="noise-dup")

        sec0 = target_sections[0]
        pack = ctx.pack_section(sec0.id, budget=14, max_tokens=1500)
        sel_ids = {s["id"] for s in pack["selected"]}
        must_ids = [r.id for r in reqs if r.mandatory]
        retained = sum(1 for rid in must_ids if f"req-{rid}" in sel_ids)
        must_retention = retained / max(1, len(must_ids))

        cov = ctx.coverage()
        requirement_recall = cov["summary"]["covered"] / max(1, len(reqs))
        token_ratio = pack["tokens_after"] / max(1, pack["tokens_before"])

        ctx.add_fact("部门", "年度营收", "1.2亿元", source_id="finance")
        ctx.add_fact("部门", "年度营收", "1.5亿元", source_id="draft")
        ctx.add_fact("部门", "员工人数", "120人", source_id="hr")
        ctx.add_fact("部门", "员工人数", "150人", source_id="draft")
        ctx.add_fact("项目", "提交截止时间", "2026年12月20日", source_id="notice")
        ctx.add_fact("项目", "提交截止时间", "2026年12月25日", source_id="draft")
        conflicts = ctx.fact_conflicts()
        conflict_recall = min(1.0, len(conflicts) / 3.0)

        summary = ctx.summarize(max_tokens=200)
        expand = ctx.expand(summary["summary_id"])
        expand_restore = (
            len(expand["restored_ids"]) / max(1, len(summary["source_ids"]))
            if summary.get("summary_id") else 0.0
        )

        ctx.restore_checkpoint(ctx.list_checkpoints()[-1]["name"])
        for c in conflicts:
            ctx.facts.resolve_conflict(c["entity"], c["attribute"], c["canonical_fact_id"])
        review = ctx.review()

        metrics = {
            "requirements": {"total": len(reqs), "expected": expected, "type_counts": type_counts},
            "items": len(ctx.mgr.items),
            "must_retention": round(must_retention, 4),
            "requirement_recall": round(requirement_recall, 4),
            "token_ratio": round(token_ratio, 4),
            "token_reduction": round(1.0 - token_ratio, 4),
            "conflict_recall": round(conflict_recall, 4),
            "expand_restore": round(expand_restore, 4),
            "review_passed": bool(review["passed"]),
            "review_gaps": len(review["gaps"]),
        }

    texts = [f"订单服务模块{i} 支付回调验签 超时阈值 数据库索引 灰度回滚 监控指标 第{i}章" for i in range(2000)]
    for i in range(0, 400, 2):
        texts[i] = texts[i + 1]
    mgr = JepaContextManager()
    mgr.set_goal("确认慢查询；核对签名校验；给出回滚步骤")
    mgr.add_many(texts)
    t0 = time.perf_counter()
    geo = mgr.diagnose()
    diag_ms = (time.perf_counter() - t0) * 1000
    t0 = time.perf_counter()
    pack_res = mgr.pack(budget=8)
    pack_ms = (time.perf_counter() - t0) * 1000
    metrics["latency_ms"] = {
        "diagnose_2000": round(diag_ms, 1),
        "pack_2000": round(pack_ms, 1),
        "erank_2000": round(geo.erank_H, 2),
        "redundancy_2000": round(geo.redundancy, 3),
        "pack_selected": len(pack_res.selected),
    }

    passed = (
        must_retention >= 1.0
        and requirement_recall >= 0.9
        and token_ratio < 0.8
        and conflict_recall >= 0.9
        and expand_restore >= 1.0
        and diag_ms < 3000
        and pack_ms < 6000
    )
    metrics["passed"] = bool(passed)
    return metrics


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="通用办公长任务基准")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    res = run_benchmark()
    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        print("=" * 62)
        print("jepa-context 通用办公长任务基准（年度总结/工作计划）")
        print("=" * 62)
        print(f"要求 {res['requirements']['total']} 条: {res['requirements']['type_counts']}")
        print(f"上下文项 {res['items']} 条")
        print(f"硬性约束保留率    {res['must_retention']:.0%}")
        print(f"要求覆盖召回      {res['requirement_recall']:.0%}")
        print(f"token 压缩        {res['token_reduction']:.1%} (ratio {res['token_ratio']:.3f})")
        print(f"事实冲突检出      {res['conflict_recall']:.0%}")
        print(f"摘要还原率        {res['expand_restore']:.0%}")
        print(f"审阅闸门          passed={res['review_passed']} gaps={res['review_gaps']}")
        lat = res["latency_ms"]
        print(f"2000 项 diagnose  {lat['diagnose_2000']} ms  pack {lat['pack_2000']} ms")
        print("-" * 62)
        print(f"结果: {'PASS' if res['passed'] else 'FAIL'}")
    return 0 if res["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
