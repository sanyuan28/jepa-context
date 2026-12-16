"""迭代 8：要求拆点 + 逐点举证（细粒度覆盖）。"""

import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from jepa_ctx.ledger import RequirementLedger, split_requirement, CheckItem
from jepa_ctx.longtask import LongTaskContext


class TestSplitRequirement(unittest.TestCase):
    def test_enum_split(self):
        cs = split_requirement("报告必须包含下一年度经营计划，覆盖市场、产品、团队三方面。")
        keys = [c.key for c in cs]
        self.assertIn("市场", keys)
        self.assertIn("产品", keys)
        self.assertIn("团队", keys)
        self.assertTrue(all(c.kind == "enum" for c in cs if c.key in ("市场", "产品", "团队")))

    def test_numeric_split(self):
        cs = split_requirement("格式要求：正文不少于5000字，含至少3张图表，A4排版。")
        keys = [c.key for c in cs]
        self.assertIn("不少于5000字", keys)
        self.assertIn("至少3张", keys)
        self.assertIn("A4", keys)

    def test_clause_split(self):
        cs = split_requirement("验收标准：数据准确率100%，全部数字标注来源与统计口径。")
        keys = [c.key for c in cs]
        self.assertIn("准确率100%", keys)
        self.assertTrue(any("标注来源" in k for k in keys))
        self.assertTrue(any("统计口径" in k for k in keys))

    def test_penalty_clause_filtered(self):
        cs = split_requirement("投标文件必须密封递交，否则按废标处理。")
        keys = [c.key for c in cs]
        self.assertFalse(any("否则" in k for k in keys))

    def test_no_split_fallback(self):
        # 无枚举/数值/规格词时，整句作为 keyword 检点
        cs = split_requirement("交付内容：正式版报告一份。")
        self.assertTrue(cs)
        self.assertEqual(cs[0].kind, "keyword")

    def test_spec_word_split(self):
        # PDF / Word 等独立规格词是合法检点
        cs = split_requirement("交付内容：PDF正式版 + Word可编辑版。")
        keys = [c.key for c in cs]
        self.assertIn("PDF", keys)
        self.assertIn("Word", keys)


class TestCoverageDetailed(unittest.TestCase):
    def setUp(self):
        self.led = RequirementLedger()
        self.led.from_text(
            "格式要求：正文不少于5000字，含至少3张图表，A4排版。\n"
            "报告必须包含下一年度经营计划，覆盖市场、产品、团队三方面。"
        )
        self.texts = [
            "正文不少于5000字，含至少3张图表，A4排版，正文已达标",
            "报告包含下一年度经营计划，覆盖市场、产品两方面",
        ]

    def test_per_point_evidence(self):
        rows = self.led.coverage_detailed(self.texts)
        fmt = next(r for r in rows if r["type"] == "format")
        self.assertEqual(fmt["status"], "covered")
        self.assertGreaterEqual(fmt["points_covered"], fmt["points_total"])
        self.assertEqual(fmt["suggest"], "")

    def test_partial_points_reported(self):
        self.led2 = RequirementLedger()
        self.led2.from_text("报告必须包含下一年度经营计划，覆盖市场、产品、团队三方面。")
        rows = self.led2.coverage_detailed(["报告包含市场与产品两方面"])
        row = rows[0]
        self.assertEqual(row["status"], "partial")
        self.assertLess(row["points_covered"], row["points_total"])
        self.assertIn("团队", row["suggest"])

    def test_missing_points(self):
        self.led3 = RequirementLedger()
        self.led3.from_text("格式要求：正文不少于5000字，含至少3张图表，A4排版。")
        rows = self.led3.coverage_detailed(["与此无关的内容"])
        row = rows[0]
        self.assertEqual(row["status"], "missing")
        self.assertEqual(row["points_covered"], 0)
        self.assertEqual(row["points_total"], 6)
        self.assertIn("不少于5000字", row["suggest"])

    def test_enum_each_point_literal(self):
        self.led4 = RequirementLedger()
        self.led4.from_text("计划覆盖市场、产品、团队三方面。")
        rows = self.led4.coverage_detailed(["市场方面已覆盖，产品方面已覆盖，团队方面已覆盖"])
        self.assertEqual(rows[0]["status"], "covered")


class TestReviewDetailed(unittest.TestCase):
    def test_review_suggests_specific_points(self):
        with tempfile.TemporaryDirectory() as td:
            ctx = LongTaskContext("it8", root=td, goal="编写年度总结")
            ctx.add_requirements_from_text(
                "格式要求：正文不少于5000字，含至少3张图表，A4排版。\n"
                "验收标准：数据准确率100%，全部数字标注来源与统计口径。"
            )
            ctx.add_item("正文不少于5000字，含至少3张图表，A4排版")
            review = ctx.review()
            self.assertTrue(review["detailed"])
            self.assertGreaterEqual(review["points_total"], 1)
            self.assertLessEqual(review["points_covered"], review["points_total"])
            # 格式要求全覆盖 -> covered
            fmt_gap = next((g for g in review["gaps"]
                           if g["type"] == "format"), None)
            self.assertIsNone(fmt_gap)
            # 验收标准因缺证据 -> 缺口带 suggest
            crit_gap = next((g for g in review["gaps"]
                             if g["type"] == "criterion"), None)
            self.assertIsNotNone(crit_gap)
            self.assertIn("checklist", crit_gap)
            self.assertTrue(crit_gap.get("suggest"))
            self.assertIn("准确率100%", crit_gap["suggest"])

    def test_review_non_detailed_legacy(self):
        with tempfile.TemporaryDirectory() as td:
            ctx = LongTaskContext("it8b", root=td)
            ctx.add_requirements_from_text("格式要求：正文不少于5000字，含至少3张图表，A4排版。")
            ctx.add_item("正文不少于5000字，含至少3张图表，A4排版")
            review = ctx.review(detailed=False)
            self.assertFalse(review["detailed"])
            self.assertNotIn("checklist", review["gaps"][0] if review["gaps"] else {})


if __name__ == "__main__":
    unittest.main()
