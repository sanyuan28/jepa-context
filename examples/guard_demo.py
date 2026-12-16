"""ContextGuard 自动守卫示例：每轮调用模型前自动 diagnose，坍缩才干预。"""

from __future__ import annotations

from jepa_ctx import ContextGuard


def mock_llm(messages):
    text = " ".join(m["content"] for m in messages)
    return (
        f"已定位慢查询={'索引' in text}；"
        f"签名校验={'验签' in text or '签名' in text}；"
        f"回滚={'回滚' in text}"
    )


def main():
    guard = ContextGuard(budget=5)
    boiler = "微服务架构订单服务通过消息队列与支付服务解耦日志集中采集K8s部署ConfigMap"
    messages = [{"role": "system", "content": "系统指令：用中文简洁回答，保留硬约束。"}]
    messages += [{"role": "user", "content": boiler} for _ in range(10)]
    messages += [
        {"role": "user", "content": "orders表缺少(status,created_at)联合索引导致P99 4.7s超过支付超时阈值"},
        {"role": "user", "content": "支付回调验签前未按字典序排序导致SIGN_INVALID订单停留PAYING"},
        {"role": "user", "content": "回滚payment-gateway至v2.8.1关闭strict_sign并观察支付成功率"},
        {"role": "user", "content": "确认慢查询导致超时；核对签名校验逻辑；给出回滚步骤与监控指标"},
    ]

    for turn in range(1, 3):
        packed, report = guard.prepare(messages)
        print(f"[{turn}] 自动需求面: {report.goal}")
        print(f"[{turn}] 干预={report.intervened} 坍缩={report.collapsed} "
              f"σ {report.before['sigma']:+.2f} -> {report.after['sigma']:+.2f} "
              f"消息 {len(messages)} -> {len(packed)} token {report.tokens_before}->{report.tokens_after}")
        answer = mock_llm(packed)
        print(f"[{turn}] 模型回答: {answer}")
        # 模拟下一轮：把回答追加进对话；消息仍保持膨胀
        messages = messages + [{"role": "assistant", "content": answer}]

    print("\n要点：健康时不改动；坍缩时自动重排并保留 system 硬约束；无需手工调 /compact。")


if __name__ == "__main__":
    main()
