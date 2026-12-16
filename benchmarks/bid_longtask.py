"""标书长任务基准：合成招标文件 + 需求/噪声/冲突，量化长任务能力。

用法：
    python benchmarks/bid_longtask.py
    python benchmarks/bid_longtask.py --json

指标：
    mandatory_retention   废标项在章节打包中的保留率（目标 100%）
    requirement_recall    需求台账覆盖率（目标 >= 90%）
    token_reduction       打包前后 token 压缩比
    conflict_recall       事实冲突检出率（目标 100%）
    expand_restore        可逆摘要还原率（目标 100%）
    latency               2000 项规模下的 diagnose / pack 延迟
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
    "投标文件密封与递交", "投标报价与预算控制", "项目工期与进度计划", "质量管理体系认证",
    "类似项目业绩", "项目经理与团队配置", "售后服务与响应时效", "信息安全与保密措施",
    "技术架构与高可用设计", "实施培训与验收方案",
]

MANDATORY_TEMPLATES = [
    "{topic}必须满足招标要求，否则按废标处理。",
    "投标人{resp}不符合要求的，否决其投标。",
]
SCORING_TEMPLATES = [
    "评分项：{topic}方案完整合理得 {w} 分。",
    "评审因素：{topic}提供证明材料齐全得 {w} 分。",
]
QUAL_TEMPLATES = [
    "投标人具备{topic}相关资质证书。",
    "投标人提供{topic}业绩证明材料。",
]
FORMAT_TEMPLATES = [
    "投标文件格式要求：{topic}部分正本一份副本四份并装订成册。",
    "投标文件签章要求：{topic}部分需加盖公章并签字。",
]
DELIVER_TEMPLATES = [
    "技术方案需给出{topic}的详细实施与交付说明。",
    "交付物清单需包含{topic}相关成果与报告。",
]


def build_tender() -> tuple[str, dict]:
    lines = []
    for i in range(10):
        topic = TOPICS[i % len(TOPICS)]
        lines.append(f"{i + 1}. " + MANDATORY_TEMPLATES[i % 2].format(topic=topic, resp="资质"))
    for i in range(30):
        topic = TOPICS[i % len(TOPICS)]
        w = 2 + (i % 5)
        lines.append(f"{i + 1}. " + SCORING_TEMPLATES[i % 2].format(topic=topic, w=w))
    for i in range(20):
        topic = TOPICS[i % len(TOPICS)]
        lines.append(f"{i + 1}. " + QUAL_TEMPLATES[i % 2].format(topic=topic))
    for i in range(10):
        topic = TOPICS[i % len(TOPICS)]
        lines.append(f"{i + 1}. " + FORMAT_TEMPLATES[i % 2].format(topic=topic))
    for i in range(10):
        topic = TOPICS[i % len(TOPICS)]
        lines.append(f"{i + 1}. " + DELIVER_TEMPLATES[i % 2].format(topic=topic))
    return "\n".join(lines), {"total": 80, "must": 10, "criterion": 30,
                              "input": 20, "format": 10, "content": 10}


def run_benchmark() -> dict:
    tender_text, expected = build_tender()
    with tempfile.TemporaryDirectory() as td:
        ctx = LongTaskContext("bench-bid", root=td, goal="编写投标技术方案")
        reqs = ctx.add_requirements_from_text(tender_text)
        type_counts = {}
        for r in reqs:
            type_counts[r.type] = type_counts.get(r.type, 0) + 1

        ctx.set_outline_from_markdown(
            "# 技术方案\n## 总体架构\n## 实施计划\n## 质量保障\n# 商务响应"
        )
        sections = ctx.outline.list()
        target_sections = [s for s in sections if s.level == 2] or sections

        # 需求按章节轮转分配；每个需求配一条响应证据
        evidence_ids = []
        for i, r in enumerate(reqs):
            sec = target_sections[i % len(target_sections)]
            ctx.assign_requirements(sec.id, [r.id])
            rid = ctx.add_item(
                r.text + " 响应：已提供完整说明与证明材料。",
                role="context", section=sec.id, source="response",
            )
            evidence_ids.append(rid)
        # 共享资质事实
        for i in range(5):
            ctx.add_item(
                f"公司资质证书：ISO{9001 + i} 认证，证书编号 CERT-{1000 + i}",
                role="qualification", shared=True, source="company",
            )
        # 噪声：50 条不同噪声 + 100 条重复套话（模拟检索回灌）
        for i in range(50):
            ctx.add_item(
                f"通用说明{i}：公司成立于 2005 年，办公面积 3000 平方米，员工 500 人，服务网络覆盖全国。",
                role="retrieved", source="noise",
            )
        boiler = "微服务架构订单服务通过消息队列与支付服务解耦日志集中采集K8s部署ConfigMap管理"
        ctx.add_items([boiler] * 100, role="retrieved", source="noise-dup")

        # 1. 章节打包：废标项保留率
        sec0 = target_sections[0]
        pack = ctx.pack_section(sec0.id, budget=14, max_tokens=1500)
        sel_ids = {s["id"] for s in pack["selected"]}
        mandatory_ids = [r.id for r in reqs if r.mandatory]
        retained = sum(1 for rid in mandatory_ids if f"req-{rid}" in sel_ids)
        mandatory_retention = retained / max(1, len(mandatory_ids))

        # 2. 需求覆盖召回
        cov = ctx.coverage()
        requirement_recall = cov["summary"]["covered"] / max(1, len(reqs))

        # 3. token 压缩
        tokens_before = pack["tokens_before"]
        tokens_after = pack["tokens_after"]
        token_ratio = tokens_after / max(1, tokens_before)

        # 4. 事实冲突
        ctx.add_fact("项目", "工期", "90天", source_id="tender")
        ctx.add_fact("项目", "工期", "120天", source_id="draft")
        ctx.add_fact("项目", "投标报价", "120万元", source_id="tender")
        ctx.add_fact("项目", "投标报价", "130万元", source_id="draft")
        ctx.add_fact("项目", "质保期", "2年", source_id="tender")
        ctx.add_fact("项目", "质保期", "3年", source_id="draft")
        conflicts = ctx.fact_conflicts()
        conflict_recall = min(1.0, len(conflicts) / 3.0)

        # 5. 可逆摘要
        summary = ctx.summarize(max_tokens=200)
        expand = ctx.expand(summary["summary_id"])
        expand_restore = (
            len(expand["restored_ids"]) / max(1, len(summary["source_ids"]))
            if summary.get("summary_id") else 0.0
        )

        # 6. 审阅闸门（恢复检查点后跑，避免摘要改变覆盖；冲突人工裁定后应通过）
        ctx.restore_checkpoint(ctx.list_checkpoints()[-1]["name"])
        for c in conflicts:
            ctx.facts.resolve_conflict(c["entity"], c["attribute"], c["canonical_fact_id"])
        review = ctx.review()

        metrics = {
            "requirements": {
                "total": len(reqs),
                "expected": expected,
                "type_counts": type_counts,
            },
            "items": len(ctx.mgr.items),
            "mandatory_retention": round(mandatory_retention, 4),
            "requirement_recall": round(requirement_recall, 4),
            "token_ratio": round(token_ratio, 4),
            "token_reduction": round(1.0 - token_ratio, 4),
            "conflict_recall": round(conflict_recall, 4),
            "expand_restore": round(expand_restore, 4),
            "review_passed": bool(review["passed"]),
            "review_gaps": len(review["gaps"]),
        }

    # 7. 规模延迟：2000 项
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
        mandatory_retention >= 1.0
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
    ap = argparse.ArgumentParser(description="标书长任务基准")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    res = run_benchmark()
    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        print("=" * 62)
        print("jepa-context 标书长任务基准")
        print("=" * 62)
        print(f"需求 {res['requirements']['total']} 条: {res['requirements']['type_counts']}")
        print(f"上下文项 {res['items']} 条")
        print(f"废标项保留率      {res['mandatory_retention']:.0%}")
        print(f"需求覆盖召回      {res['requirement_recall']:.0%}")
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
