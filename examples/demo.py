"""坍缩上下文演示：检索回灌导致上下文被近重复块淹没。

场景：Agent 回答一个多面目标，检索器把同一段文档反复塞进上下文（坍缩），
关键事实反而被稀释。SADL 供需几何检测 k<q，pack 直达算子重建供给。
"""

from __future__ import annotations

import json
from typing import List

from jepa_ctx import JepaContextManager


GOAL = (
    "排查线上订单支付失败：先确认数据库慢查询是否导致超时；"
    "再核对支付网关回调签名校验逻辑；"
    "最后给出灰度回滚的具体步骤和监控指标。"
)


def build_collapsed_context() -> List[str]:
    # 检索器反复回灌的同一段通用文档（共享成分主导 H，正是 SADL 诊断的病因）
    boiler = (
        "本系统采用微服务架构，订单服务通过消息队列与支付服务解耦。"
        "服务之间使用 gRPC 通信，日志统一采集到集中式平台。"
        "部署在 Kubernetes 集群，配置通过 ConfigMap 管理，镜像由 CI 流水线构建。"
    )
    items = [boiler] * 14
    # 轻度改写版，仍是同一语义方向（近重复）
    items += [
        "订单服务与支付服务通过消息队列解耦，服务间 gRPC 通信，日志集中采集。",
        "系统部署在 Kubernetes，配置由 ConfigMap 管理，镜像为 CI 构建。",
        "微服务架构下订单与支付解耦，集中式日志平台收集各服务运行日志。",
    ]
    # 真正覆盖三个需求面的关键项
    items += [
        "根因定位：orders 表缺少 (status, created_at) 联合索引，"
        "高峰时段 SELECT 扫描 320 万行，P99 达 4.7s，超过支付 3s 超时阈值。",
        "支付网关回调签名校验使用 SHA256withRSA，但验签前未对参数按字典序排序，"
        "导致 8% 回调返回 SIGN_INVALID，订单停留在 PAYING。",
        "回滚步骤：将 payment-gateway 镜像切回 v2.8.1，关闭 config.pay.strict_sign 开关，"
        "观察 10 分钟；监控指标为支付成功率、P99 延迟、SIGN_INVALID 计数与 PAYING 积压量。",
    ]
    return items


def _fmt(g) -> str:
    return (
        f"q={g.q:.2f} k={g.k:.2f} σ={g.sigma:+.2f} "
        f"erank(H)={g.erank_H:.2f} 近重复={g.redundancy:.0%} "
        f"覆盖={g.mean_coverage:.0%} iso={g.iso_score:.2f} "
        f"{'坍缩' if g.collapsed else '健康'}"
    )


def run_demo(as_json: bool = False) -> dict:
    mgr = JepaContextManager()
    mgr.set_goal(GOAL)
    mgr.add_many(build_collapsed_context())

    before = mgr.diagnose()
    res = mgr.pack(budget=6)
    after = res.after

    report = {
        "items_total": before.n_items,
        "before": before.as_dict(),
        "after": after.as_dict(),
        "selected_ids": [i.id for i in res.selected],
        "dropped_count": len(res.dropped),
        "guarded_swaps": res.guarded_swaps,
        "erank_gain_x": round(after.erank_H / max(before.erank_H, 1e-9), 2),
        "coverage_gain": round(after.mean_coverage - before.mean_coverage, 3),
    }

    if as_json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return report

    print("=== JEPA 供需几何 · 上下文坍缩演示 ===\n")
    print(f"目标：{GOAL}\n")
    print(f"上下文项：{before.n_items} 条（{before.near_dup_pairs} 对近重复）\n")
    print(f"打包前  {_fmt(before)}")
    print(f"打包后  {_fmt(after)}")
    print(
        f"\n有效秩提升 {report['erank_gain_x']}×  "
        f"近重复率 {before.redundancy:.0%} -> {after.redundancy:.0%}  "
        f"各向同性 {before.iso_score:.2f} -> {after.iso_score:.2f}"
    )
    print(f"保留 {len(res.selected)} 条 / 丢弃 {len(res.dropped)} 条，guarded 局部换入 {res.guarded_swaps} 次\n")
    print("--- 送入 Agent 的上下文 ---")
    print(res.render())
    return report


if __name__ == "__main__":
    run_demo()
