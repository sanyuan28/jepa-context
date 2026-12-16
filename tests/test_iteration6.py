"""第 6 轮迭代测试：长任务能力（持久化/需求台账/章节树/事实一致性/知识库/可逆摘要/审阅）。"""

import tempfile
import unittest
from pathlib import Path

from jepa_ctx import (
    FactLedger,
    KnowledgeBase,
    LongTaskContext,
    OutlinePlan,
    RequirementLedger,
    TaskStore,
    chunk_document,
    classify_requirement,
    normalize_value,
    parse_requirements,
)
from jepa_ctx.cli import main as cli_main


TENDER = (
    "1. 投标报价超过预算 120 万元的，按废标处理。\n"
    "2. 投标人具备 ISO9001 质量管理体系认证证书。\n"
    "3. 技术方案评分：总体架构设计合理得 10 分。\n"
    "4. 投标文件必须密封并在截止时间前递交，正本一份副本四份。\n"
    "5. 提供类似项目业绩证明材料。"
)


class TestTaskStore(unittest.TestCase):
    def test_atomic_store_and_checkpoint(self):
        with tempfile.TemporaryDirectory() as td:
            st = TaskStore("t1", root=td).ensure()
            st.save_meta({"goal": "写标书"})
            st.save_items([{"id": "c1", "text": "a"}])
            st.save_requirements([{"id": "r1", "text": "需求"}])
            st.save_checkpoint("cp1", {"items": [{"id": "c1"}]})
            self.assertEqual(st.load_meta()["goal"], "写标书")
            self.assertEqual(len(st.load_items()), 1)
            self.assertEqual(st.load_checkpoint("cp1")["items"][0]["id"], "c1")
            self.assertEqual(len(st.list_checkpoints()), 1)
            # 原子写不残留临时文件
            self.assertFalse(list(st.dir.glob("*.tmp*")))
            tasks = TaskStore.list_tasks(td)
            self.assertEqual(tasks[0]["task_id"], "t1")
            self.assertEqual(tasks[0]["goal"], "写标书")

    def test_longtask_persist_and_reopen(self):
        with tempfile.TemporaryDirectory() as td:
            ctx = LongTaskContext("bid1", root=td, goal="编写技术方案")
            ctx.add_item("订单表缺少联合索引导致慢查询", section="s002")
            ctx.add_requirements_from_text(TENDER)
            ctx.set_outline_from_markdown("# 技术方案\n## 总体架构\n# 商务响应")
            ctx.add_fact("项目", "工期", "90天")
            ctx.ingest("# 资质\n公司具备 ISO9001 认证证书。", source="cert.md", namespace="qualification")
            ctx.save()

            reopened = LongTaskContext.open("bid1", root=td)
            self.assertEqual(reopened.mgr.goal, "编写技术方案")
            evidence = [i for i in reopened.mgr.items if i.role != "requirement"]
            self.assertEqual(len(evidence), 1)
            self.assertEqual(evidence[0].text, "订单表缺少联合索引导致慢查询")
            self.assertEqual(len(reopened.ledger), 5)
            self.assertEqual(len(reopened.outline.sections), 3)
            self.assertEqual(len(reopened.facts), 1)
            self.assertEqual(len(reopened.kb), 1)
            # 废标项在重开后仍为 pinned
            pinned = [i for i in reopened.mgr.items if i.pinned]
            self.assertGreaterEqual(len(pinned), 1)


class TestRequirementLedger(unittest.TestCase):
    def test_parse_and_classify(self):
        reqs = parse_requirements(TENDER)
        self.assertEqual(len(reqs), 5)
        types = [r.type for r in reqs]
        self.assertEqual(types[0], "must")
        self.assertEqual(types[1], "input")
        self.assertEqual(types[2], "criterion")
        self.assertEqual(reqs[2].weight, 10.0)
        self.assertEqual(types[3], "must")
        self.assertEqual(classify_requirement("投标文件正本一份副本四份"), "format")

    def test_mandatory_pinned_and_coverage(self):
        with tempfile.TemporaryDirectory() as td:
            ctx = LongTaskContext("bid2", root=td, goal="响应招标要求")
            reqs = ctx.add_requirements_from_text(TENDER)
            mandatory_ids = [r.id for r in reqs if r.mandatory]
            pinned_req_ids = {i.id for i in ctx.mgr.items if i.role == "requirement" and i.pinned}
            self.assertEqual(pinned_req_ids, {f"req-{rid}" for rid in mandatory_ids})

            ctx.add_item("响应：投标文件密封并在截止时间前递交，正本一份副本四份")
            ctx.add_item("ISO9001 质量管理体系认证证书（编号 12345）")
            ctx.add_item("技术方案：总体架构设计合理，得 10 分")
            cov = ctx.coverage()
            rows = {r["id"]: r for r in cov["rows"]}
            scoring_req = next(r for r in reqs if r.type == "criterion")
            self.assertEqual(rows[scoring_req.id]["status"], "covered")
            self.assertEqual(cov["summary"]["covered"], 3)

            # 打包预算很小时废标项仍全部保留
            ctx.set_outline_from_markdown("# 技术方案")
            sec = ctx.outline.list()[0]
            out = ctx.pack_section(sec.id, budget=2)
            selected_ids = {s["id"] for s in out["selected"]}
            for rid in mandatory_ids:
                self.assertIn(f"req-{rid}", selected_ids)

    def test_export_csv(self):
        with tempfile.TemporaryDirectory() as td:
            ctx = LongTaskContext("bid3", root=td)
            ctx.add_requirements_from_text(TENDER)
            path = ctx.export_coverage(str(Path(td) / "cov.csv"))
            text = Path(path).read_text(encoding="utf-8-sig")
            self.assertIn("requirement", text)
            self.assertIn("废标", text)


class TestOutlineAndSectionPack(unittest.TestCase):
    def test_outline_tree_and_allocation(self):
        plan = OutlinePlan()
        secs = plan.from_markdown("# 技术方案\n## 总体架构\n## 实施计划\n# 商务响应")
        self.assertEqual(len(secs), 4)
        self.assertEqual(secs[1].parent, secs[0].id)
        self.assertEqual(secs[3].parent, None)
        self.assertEqual([s.level for s in secs], [1, 2, 2, 1])

        ledger = RequirementLedger()
        r1 = ledger.add("总体架构设计需采用微服务架构", type="deliverable", weight=5)
        r2 = ledger.add("实施计划需给出里程碑", type="deliverable", weight=1)
        plan.assign(secs[1].id, [r1.id])
        plan.assign(secs[2].id, [r2.id])
        alloc = plan.allocate(60000, ledger=ledger)
        self.assertGreater(alloc[secs[1].id], alloc[secs[2].id])
        goal = plan.section_goal(secs[1].id, ledger=ledger)
        self.assertIn("总体架构设计需采用微服务架构", goal["aspects"])

    def test_section_pack_includes_shared_excludes_other_section(self):
        with tempfile.TemporaryDirectory() as td:
            ctx = LongTaskContext("bid4", root=td, goal="编写技术方案")
            ctx.set_outline_from_markdown("# 技术方案\n## 总体架构\n## 实施计划")
            s_arch, s_plan = ctx.outline.list()[1], ctx.outline.list()[2]
            r_arch = ctx.add_requirement("总体架构设计需采用微服务分层架构", type="deliverable")
            ctx.assign_requirements(s_arch.id, [r_arch.id])

            shared_id = ctx.add_item("公司具备 ISO9001 质量管理体系认证证书", role="qualification", shared=True)
            arch_id = ctx.add_item("总体架构采用微服务分层设计，网关统一鉴权", section=s_arch.id)
            plan_id = ctx.add_item("实施计划分为三个阶段，工期 90 天", section=s_plan.id)
            ctx.add_item("总体架构设计需采用微服务分层架构", role="context", section=s_arch.id)

            out = ctx.pack_section(s_arch.id, budget=8)
            ids = {s["id"] for s in out["selected"]}
            self.assertIn(shared_id, ids)
            self.assertIn(arch_id, ids)
            self.assertNotIn(plan_id, ids)
            self.assertTrue(out["rendered"].startswith("[PACKED CONTEXT"))
            self.assertEqual(out["coverage_summary"]["total"], 1)
            self.assertEqual(out["coverage_summary"]["covered"], 1)


class TestReversibleSummary(unittest.TestCase):
    def test_summarize_then_expand_restores(self):
        with tempfile.TemporaryDirectory() as td:
            ctx = LongTaskContext("bid5", root=td, goal="确认慢查询；核对签名校验；给出回滚步骤")
            ctx.set_outline_from_markdown("# 技术方案\n## 故障排查")
            sec = ctx.outline.list()[1]
            ids = ctx.add_items([
                "好的，我们开始排查。",
                "orders 表缺少联合索引导致慢查询 P99 4.7 秒。",
                "支付回调验签前未排序导致 SIGN_INVALID。",
                "回滚 payment-gateway 至 v2.8.1 并观察成功率。",
            ], section=sec.id)
            tokens_before = len(ctx.mgr.items)
            res = ctx.summarize(max_tokens=60, section=sec.id)
            self.assertEqual(res["mode"], "extractive")
            self.assertTrue(res["summary"])
            self.assertEqual(set(res["source_ids"]), set(ids))
            self.assertGreaterEqual(len(ctx.list_checkpoints()), 1)
            self.assertTrue(any(i.role == "summary" for i in ctx.mgr.items))

            expanded = ctx.expand(res["summary_id"])
            self.assertTrue(expanded["ok"])
            self.assertEqual(set(expanded["restored_ids"]), set(ids))
            self.assertEqual(len(ctx.mgr.items), tokens_before)
            self.assertFalse(any(i.role == "summary" for i in ctx.mgr.items))

    def test_restore_checkpoint(self):
        with tempfile.TemporaryDirectory() as td:
            ctx = LongTaskContext("bid6", root=td, goal="目标")
            ctx.add_item("第一条上下文")
            ctx.checkpoint("cp1")
            ctx.add_item("第二条上下文")
            self.assertEqual(len(ctx.mgr.items), 2)
            self.assertTrue(ctx.restore_checkpoint("cp1"))
            self.assertEqual(len(ctx.mgr.items), 1)
            self.assertEqual(ctx.mgr.items[0].text, "第一条上下文")


class TestFacts(unittest.TestCase):
    def test_extract_normalize_and_conflicts(self):
        fl = FactLedger()
        fs = fl.extract("项目工期为 90 天，投标报价为 120 万元，投标截止时间为 2026年3月1日。", "doc1")
        attrs = {f.attribute for f in fs}
        self.assertIn("工期", attrs)
        self.assertIn("投标报价", attrs)
        self.assertIn("投标截止时间", attrs)
        self.assertEqual(normalize_value("120万元", "投标报价"), normalize_value("1200000元", "投标报价"))
        self.assertEqual(normalize_value("90天", "工期"), normalize_value("3个月", "工期"))
        self.assertEqual(normalize_value("2026年3月1日", "投标截止时间"),
                         normalize_value("2026-03-01", "投标截止时间"))

        # 归一后相同不算冲突
        fl2 = FactLedger()
        fl2.add("项目", "投标报价", "120万元")
        fl2.add("项目", "投标报价", "1200000元")
        self.assertEqual(fl2.conflicts(), [])

        fl3 = FactLedger()
        f1 = fl3.add("项目", "工期", "90天")
        f2 = fl3.add("项目", "工期", "120天")
        conflicts = fl3.conflicts()
        self.assertEqual(len(conflicts), 1)
        self.assertEqual(conflicts[0]["canonical_fact_id"], f1.id)
        fixed, n = fl3.propagate("本项目建设工期为 120天。")
        self.assertEqual(n, 1)
        self.assertIn("90天", fixed)
        self.assertTrue(fl3.resolve_conflict("项目", "工期", f2.id))
        self.assertEqual(fl3.conflicts(), [])
        self.assertEqual(fl3.canonical_map()["项目.工期"], "120天")

    def test_longtask_fact_check(self):
        with tempfile.TemporaryDirectory() as td:
            ctx = LongTaskContext("bid7", root=td)
            ctx.add_fact("项目", "工期", "90天", source_id="tender")
            ctx.add_fact("项目", "工期", "120天", source_id="draft")
            check = ctx.fact_check(["本项目建设工期为 120天，质保期 2 年。"])
            self.assertFalse(check["ok"])
            self.assertEqual(check["replacements"], 1)
            self.assertIn("90天", check["texts"][0])


class TestKnowledgeBase(unittest.TestCase):
    def test_chunk_search_and_dedupe(self):
        doc = (
            "# 公司资质\n"
            "公司具备 ISO9001 质量管理体系认证证书与 ISO27001 信息安全认证。\n"
            "# 类似业绩\n"
            "2024 年完成某银行核心系统改造项目，合同金额 800 万元。\n"
            "# 项目团队\n"
            "项目经理拥有 10 年金融行业交付经验，团队 12 人。\n"
        )
        chunks = chunk_document(doc, source="company.md", namespace="company", max_chars=80)
        self.assertGreaterEqual(len(chunks), 2)
        kb = KnowledgeBase()
        kb.add_document(doc, source="company.md", namespace="company", max_chars=80)
        # 重复入库应被近重复折叠
        kb.add_document(doc, source="company_copy.md", namespace="company", max_chars=80)
        hits = kb.search("类似项目业绩 银行 合同金额", namespace="company", top_k=3)
        self.assertTrue(hits)
        self.assertIn("800", hits[0]["text"])
        # 同一内容不会重复占多个名额
        self.assertLessEqual(len(hits), len(chunks))
        self.assertEqual(kb.search("银行", namespace="other"), [])
        self.assertEqual(kb.stats()["namespaces"]["company"], len(kb.chunks))

    def test_longtask_ingest_and_search(self):
        with tempfile.TemporaryDirectory() as td:
            ctx = LongTaskContext("bid8", root=td)
            ctx.ingest("# 业绩\n某银行核心系统改造，合同金额 800 万元。", source="past.md", namespace="past_bid")
            hits = ctx.search_kb("银行 合同金额", namespace="past_bid", top_k=3)
            self.assertTrue(hits)
            self.assertIn("800", hits[0]["text"])


class TestReview(unittest.TestCase):
    def test_review_passes_then_flags_conflict(self):
        with tempfile.TemporaryDirectory() as td:
            ctx = LongTaskContext("bid9", root=td, goal="响应招标要求")
            reqs = ctx.add_requirements_from_text(
                "1. 投标文件必须密封递交，否则按废标处理。\n"
                "2. 技术方案评分：总体架构设计合理得 10 分。\n"
                "3. 投标人具备 ISO9001 认证证书。"
            )
            ctx.add_item("响应：投标文件密封递交，正本一份副本四份", role="context")
            ctx.add_item("技术方案：总体架构设计合理，得 10 分", role="context")
            ctx.add_item("ISO9001 认证证书（编号 12345）", role="context")
            review = ctx.review()
            self.assertTrue(review["mandatory_ok"])
            self.assertGreaterEqual(review["scoring_coverage"], 0.8)
            self.assertTrue(review["passed"])

            ctx.add_fact("项目", "工期", "90天")
            ctx.add_fact("项目", "工期", "120天")
            review2 = ctx.review()
            self.assertFalse(review2["passed"])
            self.assertEqual(len(review2["conflicts"]), 1)

    def test_review_reports_actionable_gaps(self):
        with tempfile.TemporaryDirectory() as td:
            ctx = LongTaskContext("bid10", root=td)
            ctx.add_requirements_from_text("1. 未按要求密封的投标文件按废标处理。\n2. 技术方案评分：架构合理得 10 分。")
            review = ctx.review()
            self.assertFalse(review["passed"])
            self.assertFalse(review["mandatory_ok"])
            self.assertTrue(any(g["type"] == "must" and g["hint"] for g in review["gaps"]))


class TestScaleAndCache(unittest.TestCase):
    def test_large_batch_diagnose_fast_and_cached(self):
        import time
        from jepa_ctx import JepaContextManager
        texts = [f"订单服务模块{i} 支付回调验签 超时阈值 数据库索引 灰度回滚 监控指标 第{i}章" for i in range(400)]
        for i in range(0, 100, 2):
            texts[i] = texts[i + 1]
        mgr = JepaContextManager()
        mgr.set_goal("确认慢查询；核对签名校验；给出回滚步骤")
        mgr.add_many(texts)
        t0 = time.perf_counter()
        geo = mgr.diagnose()
        elapsed = time.perf_counter() - t0
        self.assertLess(elapsed, 3.0)
        self.assertGreater(geo.redundancy, 0.1)
        self.assertLessEqual(geo.erank_H, 64.0)

    def test_semantic_embedder_fit_cache_reused(self):
        from jepa_ctx import JepaContextManager
        mgr = JepaContextManager(semantic=True)
        mgr.set_goal("支付接口超时；数据库查询报错；灰度回滚步骤")
        mgr.add_many([
            "支付接口超时导致订单卡在待付款，需排查数据库查询报错",
            "付款接口延迟造成订单停留在待支付，请定位mysql select异常",
            "canary发布失败后需要回退到上一个版本",
        ])
        mgr.diagnose()
        fn1 = mgr._sem_cache_fn
        mgr.diagnose()
        fn2 = mgr._sem_cache_fn
        self.assertIs(fn1, fn2)


class TestLongTaskCLI(unittest.TestCase):
    def test_cli_task_flow(self):
        import io
        from contextlib import redirect_stdout
        with tempfile.TemporaryDirectory() as td:
            buf = io.StringIO()
            with redirect_stdout(buf):
                code = cli_main([
                    "task", "add-req", "--task-id", "cli1", "--root", td,
                    "--text", "投标文件必须密封递交，否则按废标处理。", "--json",
                ])
            self.assertEqual(code, 0)
            self.assertIn('"must"', buf.getvalue())

            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                code2 = cli_main(["task", "status", "--task-id", "cli1", "--root", td, "--json"])
            self.assertEqual(code2, 0)
            self.assertIn('"task_id": "cli1"', buf2.getvalue())


if __name__ == "__main__":
    unittest.main(verbosity=2)
