"""ACP 审计闭环演示：压缩 → 审计 → 回滚 → 复审。

模拟 billion-context 一类压缩代理的一次 fold，但不依赖 Node 与它本身的部署：
本脚本直接用 audit_context（HTTP 路径与之一致，见 integrations/billion-context）。

跑法：
    python examples/acp_audit_loop.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from jepa_ctx import audit_context

REQUIREMENTS = [
    "必须包含市场分析、产品规划、团队配置、实施计划",
    "验收标准：响应时间不超过200ms，并发不少于1000",
    "必须提供ISO9001证书与近三年同类业绩",
]

# 一个投标方案的原始上下文块（真实长会话里这里会有几十上百块）
BLOCKS = [
    ("m1", "市场分析：本省制造业信息化渗透率约 34%，近三年复合增速 11%。"),
    ("m2", "产品规划：一期做数据接入，二期做指标中台，三期做智能预警。"),
    ("m3", "团队配置：项目经理 1 名（PMP），架构师 2 名，实施工程师 5 名。"),
    ("m4", "实施计划：总工期 180 天，分四阶段交付，每阶段 45 天。"),
    ("m5", "性能指标：响应时间不超过200ms，并发不少于1000。"),
    ("m6", "资质材料：持有ISO9001质量管理体系认证，近三年同类业绩 12 项。"),
    ("m7", "报价说明：含税总价 386 万元，含三年运维。"),
    ("m8", "风险预案：关键人离职、数据迁移失败、验收延期三类风险各有应对。"),
]


def show(title, res, baseline=None):
    pct = res["points_coverage"] * 100
    delta = ""
    if baseline is not None:
        d = res["points_covered"] - baseline["points_covered"]
        delta = f"  (Δ{d:+d} 检点)"
    print(f"\n【{title}】verdict={res['verdict']}  "
          f"覆盖 {res['points_covered']}/{res['points_total']} = {pct:.0f}%{delta}")
    for gap in res["gaps"]:
        miss = "、".join(gap["missing_points"][:4])
        print(f"    缺口 {gap['id']} [{gap['status']}] {gap['text']}")
        print(f"        未举证：{miss}")
    for r in res["restore"]:
        print(f"    回滚建议 decompress({r['archived_id']}) "
              f"← 检点「{r['for_point']}」 score={r['score']}")
    print(f"    结论：{res['advice']}")


def main() -> int:
    visible = [{"id": bid, "text": txt, "compressed": False} for bid, txt in BLOCKS]

    base = audit_context({"requirements": REQUIREMENTS, "items": visible})
    show("压缩前", base)

    # --- 第一次 fold：把 m3(团队配置) 与 m4(实施计划) 压成摘要 ---
    # 模型写的摘要通常会"抓住主线丢掉硬约束"，这里刻意复现这种退化。
    folded = {"m3", "m4"}
    archived = [{"id": b, "text": t} for b, t in BLOCKS if b in folded]
    compressed_view = [r for r in visible if r["id"] not in folded]
    compressed_view.append({
        "id": "sum-1",
        "text": "已折叠人员与工期相关讨论：按项目规模安排人力，约半年，分阶段推进。",
        "compressed": True,
    })
    after = audit_context({
        "requirements": REQUIREMENTS,
        "items": compressed_view,
        "archived": archived,
        "baseline": {"points_total": base["points_total"],
                     "points_covered": base["points_covered"]},
    })
    show("第一次压缩后（摘要丢掉了硬约束）", after, baseline=base)

    # --- 按审计建议回滚 ---
    restore_ids = [r["archived_id"] for r in after["restore"]]
    if not restore_ids:
        print("\n没有可回滚的归档块，演示中止。")
        return 1
    restored = list(compressed_view)
    for bid in restore_ids:
        src = next(t for b, t in BLOCKS if b == bid)
        restored.append({"id": bid, "text": src, "compressed": False})
    print(f"\n>>> 执行 decompress({restore_ids})，重新进入可见上下文")

    again = audit_context({
        "requirements": REQUIREMENTS,
        "items": restored,
        "archived": [a for a in archived if a["id"] not in restore_ids],
        "baseline": {"points_total": base["points_total"],
                     "points_covered": base["points_covered"]},
    })
    show("回滚后复审", again, baseline=after)

    ok = again["verdict"] == "healthy" and again["points_covered"] > after["points_covered"]
    print(f"\n闭环{'成立' if ok else '未成立'}："
          f"{after['points_covered']} → {again['points_covered']} 检点，"
          f"verdict {after['verdict']} → {again['verdict']}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
