"""压缩闸门对比演示：无闸门（压了再回滚） vs 有闸门（压前保护）。

同一份上下文、同一组折叠候选，两种流程：
  A. 直接压 → 事后审计发现丢 must 检点 → 回滚 2 块 → 复审恢复
  B. 压前裁决 → 发现 m3/m4 是 must 检点的唯一证据 → 只压 m7/m8 → 复审直接达标

B 省掉的不是 token，是"压缩-审计-回滚-重压"这一整轮往返。

跑法：
    python examples/context_fold_loop.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from jepa_ctx import FoldGuard, plan_fold, verify_fold

REQUIREMENTS = [
    "必须包含市场分析、产品规划、团队配置、实施计划",
    "验收标准：响应时间不超过200ms，并发不少于1000",
    "必须提供ISO9001证书与近三年同类业绩",
]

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

# 模型写的摘要：抓住"人员+工期"的主线，但把两个硬约束词条丢了
LOSSY_SUMMARY = "已折叠人员与工期相关讨论：按项目规模安排人力，约半年，分阶段推进。"
CANDIDATES = ["m3", "m4", "m7", "m8"]


def line(ch="-"):
    print(ch * 72)


def main() -> int:
    blocks = [{"id": b, "text": t} for b, t in BLOCKS]
    guard = FoldGuard(REQUIREMENTS)

    line("=")
    print("方案 A：无闸门 —— 压完再说")
    line()
    a = verify_fold(REQUIREMENTS, blocks, CANDIDATES, LOSSY_SUMMARY)
    print(f"  压 {CANDIDATES} → verdict={a['verdict']}  "
          f"检点 {a['before']['points_covered']}/{a['before']['points_total']}"
          f" → {a['after']['points_covered']}/{a['after']['points_total']}"
          f"  (Δ{a['delta_points']:+d})")
    print(f"  token {a['tokens_before']} → {a['tokens_after']}（省 {a['tokens_saved']}）")
    print(f"  恢复：restore({a['restore']})，然后再压一次、再审计一次")
    rounds_a = 1 + 1 + 1          # 压 → 审计 → 回滚
    print(f"  代价：{rounds_a} 轮往返，净省 {a['tokens_saved']} token 但中途丢过 {abs(a['delta_points'])} 个检点")

    line("=")
    print("方案 B：有闸门 —— 压前先问")
    line()
    p = plan_fold(REQUIREMENTS, blocks, CANDIDATES, summary_text=LOSSY_SUMMARY)
    print(f"  裁决 risk={p.risk}  allowed={p.allowed}")
    for prot in p.protected:
        print(f"  不可压 {prot.block_id}（{prot.tokens} tok）：承载 must 检点 {prot.points}")
    print(f"  可压 {p.compressible}")
    d = guard.decide(blocks, CANDIDATES, LOSSY_SUMMARY)
    print(f"  decide → {d['decision']}：{d['reason']}")

    b = verify_fold(REQUIREMENTS, blocks, d["compressible"], LOSSY_SUMMARY)
    print(f"  按裁决只压 {d['compressible']} → verdict={b['verdict']}  "
          f"检点 {b['after']['points_covered']}/{b['after']['points_total']}"
          f"  token {b['tokens_before']} → {b['tokens_after']}（省 {b['tokens_saved']}）")
    rounds_b = 2                  # 裁决 → 压
    print(f"  代价：{rounds_b} 轮，零回滚")

    line("=")
    ok = d["decision"] == "protect" and b["verdict"] == "healthy" and a["verdict"] != "healthy"
    print(f"对比：A 丢 {abs(a['delta_points'])} 检点后回滚；B 直接避开，覆盖 100%")
    print(f"结论：{'闸门有效' if ok else '闸门未达预期'}  "
          f"（往返 {rounds_a} → {rounds_b} 轮）")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
