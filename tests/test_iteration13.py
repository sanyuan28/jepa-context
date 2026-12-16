"""迭代 13：真实 PDF/Word 语料批量入库验证。"""

import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from jepa_ctx.kb import parse_document
from jepa_ctx.longtask import LongTaskContext


def _make_pdf(path: str) -> bool:
    try:
        from fpdf import FPDF
        pdf = FPDF()
        pdf.add_page()
        font = "C:/Windows/Fonts/msyh.ttc"
        if not os.path.exists(font):
            font = "C:/Windows/Fonts/simhei.ttf"
        pdf.add_font("CJK", "", font)
        pdf.set_font("CJK", size=12)
        for text in ["第一章 现状分析\n现有ERP系统、MES系统、OA系统，共3套在用系统。",
                      "第二章 建设目标\n系统可用性≥99.5%，报表T+1，消除数据孤岛。"]:
            pdf.add_page()
            pdf.multi_cell(0, 8, text)
        pdf.output(path)
        return True
    except Exception:
        return False


def _make_docx(path: str) -> bool:
    try:
        from docx import Document
        doc = Document()
        doc.add_heading("测试方案", level=0)
        doc.add_heading("第一章 现状分析", level=1)
        doc.add_paragraph("现有ERP系统、MES系统、OA系统，共3套在用系统。")
        doc.add_heading("第二章 建设目标", level=1)
        doc.add_paragraph("系统可用性≥99.5%，报表T+1，消除数据孤岛。")
        doc.save(path)
        return True
    except Exception:
        return False


class TestRealDocIngest(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.tmp = Path(self._td.name)
        self.pdf = str(self.tmp / "test.pdf")
        self.docx = str(self.tmp / "test.docx")
        self.pdf_ok = _make_pdf(self.pdf)
        self.docx_ok = _make_docx(self.docx)

    def tearDown(self):
        self._td.cleanup()

    def test_pdf_parse(self):
        if not self.pdf_ok:
            self.skipTest("fpdf2 或 CJK 字体不可用")
        text = parse_document(self.pdf)
        self.assertGreater(len(text), 50)
        self.assertIn("现状", text)
        self.assertIn("ERP", text)

    def test_docx_parse(self):
        if not self.docx_ok:
            self.skipTest("python-docx 不可用")
        text = parse_document(self.docx)
        self.assertGreater(len(text), 50)
        self.assertIn("现状", text)
        self.assertIn("ERP", text)

    def test_ingest_file_pdf(self):
        if not self.pdf_ok:
            self.skipTest("fpdf2 或 CJK 字体不可用")
        ctx = LongTaskContext("it13_pdf", root=self._td.name)
        ids = ctx.ingest_file(self.pdf, source="test.pdf", namespace="reference")
        self.assertGreater(len(ids), 0)
        hits = ctx.search_kb("现状分析 ERP系统", namespace="reference", top_k=2)
        self.assertTrue(hits)

    def test_ingest_file_docx(self):
        if not self.docx_ok:
            self.skipTest("python-docx 不可用")
        ctx = LongTaskContext("it13_docx", root=self._td.name)
        ids = ctx.ingest_file(self.docx, source="test.docx", namespace="reference")
        self.assertGreater(len(ids), 0)
        hits = ctx.search_kb("建设目标 消除数据孤岛", namespace="reference", top_k=2)
        self.assertTrue(hits)

    def test_review_with_doc_evidence(self):
        if not (self.pdf_ok or self.docx_ok):
            self.skipTest("PDF/DOCX 生成不可用")
        ctx = LongTaskContext("it13_rev", root=self._td.name, goal="测试方案")
        # 解析文本作为上下文项（审阅需要证据）
        for p in [self.pdf, self.docx]:
            if os.path.exists(p):
                ctx.add_items([parse_document(p)], role="reference", shared=True)
        ctx.add_requirements_from_text(
            "1. 方案必须包含现状分析，不得遗漏任何在用系统。\n"
            "2. 验收标准：建设内容覆盖率100%。"
        )
        review = ctx.review()
        self.assertIn("points_total", review)
        self.assertGreater(review["points_total"], 0)


if __name__ == "__main__":
    unittest.main()
