"""真实 PDF/Word 语料批量入库验证。

生成两份真实文档（PDF + DOCX，中文内容），走完整链路：
    生成 → parse_document → ingest_file(KB) + add_items(上下文) → KB 检索 → 审阅闸门 → 事实冲突

用法：python examples/real_doc_ingest.py
依赖：pip install pypdf python-docx fpdf2（可选，缺失时降级）
"""

import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from jepa_ctx.kb import parse_document
from jepa_ctx.longtask import LongTaskContext

CJK_FONT = "C:/Windows/Fonts/msyh.ttc"


def make_pdf(path: str) -> bool:
    """用 fpdf2 + 微软雅黑生成真实中文 PDF。"""
    try:
        from fpdf import FPDF
        pdf = FPDF()
        pdf.add_page()
        pdf.add_font("CJK", "", CJK_FONT, uni=True)
        pdf.set_font("CJK", size=12)
        pages = [
            "2027年度信息化建设方案",
            "第一章 现状分析\n"
            "现有ERP系统（用友U8）、MES系统（自研）、OA系统（钉钉），共3套在用系统。"
            "IT资产120台服务器，年运维成本380万元。数据孤岛严重，报表T+3。",
            "第二章 建设目标\n"
            "系统可用性≥99.5%，报表T+1，消除数据孤岛。"
            "建设内容覆盖率100%，投资测算误差不超过10%。",
            "第三章 技术架构\n"
            "采用微服务架构，消息队列解耦，容器化部署K8s。"
            "数据流：源系统→ETL→数据仓库→BI报表。",
            "第四章 实施路径\n"
            "一期（Q1-Q2）：数据仓库建设；二期（Q3-Q4）：BI报表与微服务改造。总工期12个月。",
            "第五章 投资与收益测算\n"
            "总投资850万元，年节约运维成本120万元，投资回收期7年。",
        ]
        for p in pages:
            pdf.add_page()
            pdf.multi_cell(0, 8, p)
        pdf.output(path)
        return True
    except Exception as exc:
        print(f"  PDF 生成失败: {exc}")
        return False


def make_docx(path: str) -> bool:
    from docx import Document
    doc = Document()
    doc.add_heading("2027年度信息化建设方案", level=0)
    doc.add_heading("第一章 现状分析", level=1)
    doc.add_paragraph(
        "现有ERP系统（用友U8）、MES系统（自研）、OA系统（钉钉），共3套在用系统。"
        "IT资产120台服务器，年运维成本380万元。数据孤岛严重，报表T+3。"
    )
    doc.add_heading("第二章 建设目标", level=1)
    doc.add_paragraph(
        "系统可用性≥99.5%，报表T+1，消除数据孤岛。"
        "建设内容覆盖率100%，投资测算误差不超过10%。"
    )
    doc.add_heading("第三章 技术架构", level=1)
    doc.add_paragraph(
        "采用微服务架构，消息队列解耦，容器化部署K8s。"
        "数据流：源系统→ETL→数据仓库→BI报表。"
    )
    doc.add_heading("第四章 实施路径", level=1)
    doc.add_paragraph(
        "一期（Q1-Q2）：数据仓库建设；二期（Q3-Q4）：BI报表与微服务改造。总工期12个月。"
    )
    doc.add_heading("第五章 投资与收益测算", level=1)
    doc.add_paragraph(
        "总投资850万元，年节约运维成本120万元，投资回收期7年。"
    )
    table = doc.add_table(rows=4, cols=3)
    table.style = "Table Grid"
    hdr = table.rows[0].cells
    hdr[0].text = "系统"; hdr[1].text = "类型"; hdr[2].text = "状态"
    for i, (a, b, c) in enumerate([("ERP", "用友U8", "在用"),
                                    ("MES", "自研", "在用"),
                                    ("OA", "钉钉", "在用")], 1):
        cells = table.rows[i].cells
        cells[0].text = a; cells[1].text = b; cells[2].text = c
    doc.save(path)
    return True


def main():
    with tempfile.TemporaryDirectory() as td:
        pdf_path = os.path.join(td, "proposal.pdf")
        docx_path = os.path.join(td, "proposal.docx")
        print(f"[1] 生成文档: {pdf_path}, {docx_path}")
        ok_pdf = make_pdf(pdf_path)
        ok_docx = make_docx(docx_path)
        print(f"  PDF: {'OK' if ok_pdf else 'FAIL'}, DOCX: {'OK' if ok_docx else 'FAIL'}")

        # 2) parse_document 解析
        print(f"\n[2] parse_document 解析:")
        pdf_text = parse_document(pdf_path)
        print(f"  PDF: {len(pdf_text)} 字符, 含'现状'={'现状' in pdf_text}, "
              f"含'微服务'={'微服务' in pdf_text}, 含'数据流'={'数据流' in pdf_text}")
        docx_text = parse_document(docx_path)
        print(f"  DOCX: {len(docx_text)} 字符, 含'现状'={'现状' in docx_text}, "
              f"含'微服务'={'微服务' in docx_text}, 含表格={'ERP' in docx_text}")

        # 3) ingest_file 入库 KB + add_items 入上下文（审阅需要证据项）
        print(f"\n[3] ingest_file 入库:")
        ctx = LongTaskContext(task_id="real-docs", root=td, goal="信息化建设方案")
        pdf_ids = ctx.ingest_file(pdf_path, source="proposal.pdf", namespace="reference")
        docx_ids = ctx.ingest_file(docx_path, source="proposal.docx", namespace="reference")
        print(f"  PDF: {len(pdf_ids)} 块, DOCX: {len(docx_ids)} 块")
        print(f"  KB 统计: {ctx.kb.stats()}")
        # 解析文本同时作为上下文项（审阅的 evidence_items 需要）
        ctx.add_items([pdf_text], role="reference", shared=True)
        ctx.add_items([docx_text], role="reference", shared=True)

        # 4) KB 检索
        print(f"\n[4] KB 检索 '数据孤岛与报表T+3':")
        for h in ctx.search_kb("数据孤岛与报表T+3", namespace="reference", top_k=4):
            print(f"    {h['score']:.3f} [{h['source']}] {h['text'][:50]}")
        print(f"\n[5] KB 检索 '微服务架构与数据流':")
        for h in ctx.search_kb("微服务架构与数据流", namespace="reference", top_k=3):
            print(f"    {h['score']:.3f} [{h['source']}] {h['text'][:50]}")

        # 6) 要求台账 + 审阅
        print(f"\n[6] 要求台账 + 审阅:")
        ctx.add_requirements_from_text(
            "1. 方案必须包含现状分析，不得遗漏任何在用系统。\n"
            "2. 方案必须包含建设目标与量化指标。\n"
            "3. 验收标准：建设内容覆盖率100%，投资测算误差不超过10%。\n"
            "4. 格式要求：正文不少于8000字，含架构图与数据流图。\n"
            "5. 交付内容：方案正文PDF版 + 投资测算Excel版。"
        )
        review = ctx.review()
        print(f"  通过={review['passed']} | must={review['must_ok']} | "
              f"criterion覆盖={review['criterion_coverage']} | 冲突={len(review['conflicts'])} | "
              f"检点 {review['points_covered']}/{review['points_total']}")
        for g in review.get("gaps", [])[:3]:
            print(f"    · {g['type']} [{g['status']}] {g['text'][:30]}"
                  + (f"\n        补写: {g.get('suggest', '')[:60]}" if g.get('suggest') else ""))

        # 7) 事实冲突
        ctx.add_fact("公司", "年运维成本", "380万元", chapter="现状分析")
        ctx.add_fact("公司", "年运维成本", "420万元", chapter="投资与收益测算")
        conflicts = ctx.fact_conflicts()
        print(f"\n[7] 事实冲突: {len(conflicts)} 处")
        for c in conflicts:
            print(f"    · {c['entity']}.{c['attribute']}: "
                  f"规范值={c['canonical_value']} | 冲突值={[v['value'] for v in c['variants']]}")

    print(f"\n{'=' * 60}\n真实 PDF/Word 语料批量入库验证完毕")


if __name__ == "__main__":
    main()
