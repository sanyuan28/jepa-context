"""Agent 接入示例：把 jepa-context 挂在「每次调用模型之前」。

模式与真实 Agent 一致：
    observe() -> diagnose() -> pack() -> 发给模型 -> observe(结果)

本例用 mock_llm 代替真实模型，直接运行即可看到每一轮的供需几何。
"""

from __future__ import annotations

from jepa_ctx import JepaContextManager


def mock_llm(packed_context: str, goal: str) -> str:
    """占位模型：真实接入时替换成任意 LLM 调用即可。"""
    has_db = "索引" in packed_context
    has_sign = "验签" in packed_context or "签名" in packed_context
    has_rollback = "回滚" in packed_context
    return (
        f"回答：慢查询={'已定位' if has_db else '未覆盖'}，"
        f"签名校验={'已定位' if has_sign else '未覆盖'}，"
        f"回滚方案={'已给出' if has_rollback else '未覆盖'}"
    )


def main():
    mgr = JepaContextManager()
    mgr.set_goal("确认慢查询导致超时；核对签名校验逻辑；给出回滚步骤与监控指标")
    mgr.add("系统指令：用中文简洁回答", role="system", pinned=True)

    # 第 1 轮：检索器灌入 12 条近似文档 —— 典型上下文坍缩
    boiler = "微服务架构订单服务通过消息队列与支付服务解耦日志集中采集K8s部署ConfigMap"
    mgr.add_many([boiler] * 12, role="retrieved")
    mgr.add("orders表缺少(status,created_at)联合索引导致P99 4.7s超过支付超时阈值", role="retrieved")
    mgr.add("支付回调验签前未按字典序排序导致SIGN_INVALID", role="retrieved")
    mgr.add("回滚payment-gateway至v2.8.1关闭strict_sign并观察支付成功率", role="retrieved")

    for turn in range(1, 3):
        geo = mgr.diagnose()
        print(f"[{turn}] 诊断: q={geo.q:.2f} k={geo.k:.2f} σ={geo.sigma:+.2f} "
              f"erank={geo.erank_H:.2f} 近重复={geo.redundancy:.0%} "
              f"{'坍缩→干预' if geo.collapsed else '健康'}")

        res = mgr.pack(budget=6)
        answer = mock_llm(res.render(), mgr.goal)
        print(f"[{turn}] 送入 {len(res.selected)} 条 -> {answer}")

        # 把模型输出写回上下文（真实 Agent 的 observe 步骤）
        mgr.add(answer, role="assistant")
        if turn == 1:
            mgr.add("用户追问：监控指标具体看哪几个？", role="user")

    print("\n接入要点：")
    print("  1. 每次调用模型前先 diagnose()，k<q 即为上下文坍缩")
    print("  2. 用 pack(budget=N) 得到可直接拼接进 prompt 的上下文")
    print("  3. pinned=True 的系统指令永不被裁剪")
    print("  4. JSON 输出：python -m jepa_ctx.cli pack --goal ... --items ... --json")


if __name__ == "__main__":
    main()
