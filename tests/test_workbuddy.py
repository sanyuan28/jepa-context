import tempfile
import unittest
from pathlib import Path

from jepa_ctx import JepaContextManager
from jepa_ctx.tokens import estimate_tokens, estimate_items_tokens
from jepa_ctx.workbuddy import (
    build_manager,
    collect_workspace_memory,
    compression_risk,
    find_memory_dir,
    make_checkpoint,
    split_entries,
    write_checkpoint,
)

MEMORY_MD = """# 项目约定

- 所有接口错误码统一使用 5 位字符串，禁止裸数字。
- 支付模块禁止在日志中打印卡号，只允许打印后四位。
- 发布必须走灰度，先 5% 观察 10 分钟再放量。

## 历史决策

- 支付网关验签使用 SHA256withRSA，参数必须按字典序排序。
"""

DAILY_MD = """# 2026-12-15

- 修复支付回调验签排序问题，SIGN_INVALID 从 8% 降到 0.2%。
- 修复支付回调验签排序问题，SIGN_INVALID 从 8% 降到 0.2%。
- 修复支付回调验签排序问题，SIGN_INVALID 从 8% 降到 0.2%。
- 订单表新增 (status, created_at) 联合索引，P99 从 4.7s 降到 0.3s。
"""


class TestWorkBuddyAdapter(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.ws = Path(self.tmp.name)
        mem = self.ws / ".workbuddy-ai" / "memory"
        mem.mkdir(parents=True)
        (mem / "MEMORY.md").write_text(MEMORY_MD, encoding="utf-8")
        (mem / "2026-12-15.md").write_text(DAILY_MD, encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def test_find_memory_dir(self):
        self.assertIsNotNone(find_memory_dir(self.ws))
        self.assertEqual(find_memory_dir(self.ws).name, "memory")

    def test_split_entries(self):
        entries = split_entries(MEMORY_MD)
        self.assertGreaterEqual(len(entries), 4)
        self.assertTrue(any("错误码" in e for e in entries))

    def test_collect_roles(self):
        items = collect_workspace_memory(self.ws)
        roles = {i["role"] for i in items}
        self.assertIn("memory.project", roles)
        self.assertIn("memory.daily", roles)

    def test_build_manager_and_diagnose(self):
        mgr = build_manager(self.ws, "核对支付回调验签逻辑；确认联合索引优化；灰度发布步骤")
        self.assertGreater(len(mgr.items), 3)
        geo = mgr.diagnose()
        self.assertGreater(geo.erank_H, 0)

    def test_compression_risk_and_checkpoint(self):
        goal = "核对支付回调验签逻辑；确认联合索引优化；灰度发布步骤"
        items = [i["text"] for i in collect_workspace_memory(self.ws)]
        risk = compression_risk(goal, items, budget=4)
        self.assertIn("lost_aspects", risk)
        self.assertIn("safe_to_compact", risk)
        self.assertIn("aspects", risk)
        cp = make_checkpoint(goal, items, budget=4)
        self.assertIn("# Context Checkpoint", cp)
        self.assertIn("压缩风险", cp)

    def test_write_checkpoint(self):
        goal = "核对支付回调验签逻辑；确认联合索引优化"
        items = [i["text"] for i in collect_workspace_memory(self.ws)]
        p = write_checkpoint(self.ws, goal, items, budget=4)
        self.assertTrue(p.exists())
        self.assertEqual(p.name, "CHECKPOINT.md")

    def test_role_report(self):
        mgr = build_manager(self.ws, "支付")
        rows = mgr.role_report()
        self.assertTrue(any(r["role"] == "memory.project" for r in rows))
        for r in rows:
            self.assertIn("tokens", r)
            self.assertIn("redundancy", r)


class TestTokens(unittest.TestCase):
    def test_estimate_tokens(self):
        self.assertEqual(estimate_tokens(""), 0)
        self.assertLess(estimate_tokens("hello world"), estimate_tokens("这是一段中文测试文本"))
        self.assertGreater(estimate_tokens("支付"), 0)
        self.assertEqual(estimate_items_tokens(["a", "b"]), estimate_tokens("a") + estimate_tokens("b"))

    def test_pack_max_tokens(self):
        mgr = JepaContextManager()
        mgr.set_goal("核对签名校验；确认索引优化；回滚步骤")
        for i in range(8):
            mgr.add(f"独立上下文条目编号{i}：内容主题{i}，包含独立信息方向{i}。")
        res = mgr.pack(budget=8, max_tokens=40)
        self.assertLessEqual(res.tokens_after, 40 + estimate_tokens(res.selected[0].text) if res.selected else 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
