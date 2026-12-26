/**
 * context-audit 的 Node 侧测试：直接打真实的 jepa-context 审计服务。
 *
 * 跑法（先起服务）：
 *   jepa-ctx audit-serve --port 8791
 *   node --experimental-strip-types integrations/context-proxy/context-audit.test.mjs
 */
import assert from "node:assert/strict";

const mod = await import("./context-audit.ts");
const {
  runJepaAudit,
  runJepaFoldPlan,
  suggestNext,
  renderAudit,
  JEPA_AUDIT_TOOL_NAME,
  JEPA_AUDIT_TOOL_OPENAI,
  JEPA_FOLD_TOOL_NAME,
  JEPA_FOLD_TOOL_OPENAI,
} = mod;

const ENDPOINT = process.env.JEPA_AUDIT_URL ?? "http://127.0.0.1:8791";

const BLOCKS = [
  { id: "m1", text: "方案含市场分析、产品规划与团队配置三章。", compressed: true },
];
const ARCHIVED = [
  { id: "b1", text: "办公环境补充说明，与主题无关。" },
  { id: "b2", text: "团队配置章节：项目经理一名，实施工程师三名。" },
];

const ALL_BLOCKS = [
  { id: "m1", text: "市场分析：本省制造业信息化渗透率约 34%。" },
  { id: "m2", text: "产品规划：一期数据接入，二期指标中台。" },
  { id: "m3", text: "团队配置：项目经理 1 名，实施工程师 5 名。" },
  { id: "m4", text: "实施计划：总工期 180 天，分四阶段交付。" },
  { id: "m7", text: "报价说明：含税总价 386 万元。" },
  { id: "m8", text: "风险预案：关键人离职、数据迁移失败各有应对。" },
];
const HARD = ["必须包含市场分析、产品规划、团队配置、实施计划"];
const LOSSY = "已折叠人员与工期相关讨论：按项目规模安排人力，约半年。";

let passed = 0;
function check(name, cond, detail = "") {
  if (cond) {
    passed += 1;
    console.log(`  ok   ${name}`);
  } else {
    console.error(`  FAIL ${name} ${detail}`);
    process.exitCode = 1;
  }
}

console.log(`jepa_audit / jepa_fold 协议测试 @ ${ENDPOINT}`);

// 1. 工具 schema 符合三协议
check("schema: openai function name", JEPA_AUDIT_TOOL_OPENAI.function.name === JEPA_AUDIT_TOOL_NAME);
check("schema: required has requirements", JEPA_AUDIT_TOOL_OPENAI.function.parameters.required.includes("requirements"));
check("schema: fold tool name", JEPA_FOLD_TOOL_OPENAI.function.name === JEPA_FOLD_TOOL_NAME);
check(
  "schema: fold required has fold_ids",
  JEPA_FOLD_TOOL_OPENAI.function.parameters.required.includes("fold_ids"),
);

// 2. 健康路径：压缩后检点仍被覆盖
const healthy = await runJepaAudit(
  { requirements: ["必须包含市场分析、产品规划、团队配置"] },
  BLOCKS,
  ARCHIVED,
  { endpoint: ENDPOINT },
);
check("healthy: verdict", healthy.verdict === "healthy", healthy.verdict);
check("healthy: passed", healthy.passed === true);
check("healthy: no next action", healthy.next === null);
check("healthy: coverage 1.0", healthy.points_coverage >= 0.99, String(healthy.points_coverage));
check("healthy: elapsed_ms present", typeof healthy.elapsed_ms === "number");

// 3. 退化路径：团队配置被压丢 → 定位到归档块 b2 → 建议 restore
const degraded = await runJepaAudit(
  { requirements: ["系统应覆盖市场分析、产品规划、团队配置"] },
  [{ id: "m1", text: "系统含市场分析与产品规划两章。", compressed: true }],
  ARCHIVED,
  { endpoint: ENDPOINT },
);
check("degraded: verdict", degraded.verdict === "degraded", degraded.verdict);
check("degraded: has gaps", degraded.gaps.length >= 1);
check("degraded: restore hits b2", degraded.restore.some((r) => r.archived_id === "b2"));
check("degraded: next action restore", degraded.next?.action === "restore", JSON.stringify(degraded.next));
check(
  "degraded: next args carry block ids",
  Array.isArray(degraded.next?.args?.block_ids) && degraded.next.args.block_ids.includes("b2"),
);

// 4. 渲染文本可读
const text = renderAudit(degraded);
check("render: mentions verdict", text.includes("verdict=degraded"));
check("render: mentions next action", text.includes("next: restore"));

// 5. 无归档可恢复时退化为 search
const noArchive = await runJepaAudit(
  { requirements: ["系统应覆盖市场分析、产品规划、团队配置"] },
  [{ id: "m1", text: "只有市场分析。" }],
  [],
  { endpoint: ENDPOINT },
);
check("no archive: next action search", noArchive.next?.action === "search", JSON.stringify(noArchive.next));

// 6. fail-open：服务不可达不阻断主链路
const down = await runJepaAudit(
  { requirements: ["必须包含市场分析"] },
  BLOCKS,
  ARCHIVED,
  { endpoint: "http://127.0.0.1:1", timeoutMs: 1500 },
);
check("fail-open: ok false", down.ok === false);
check("fail-open: verdict unavailable", down.verdict === "unavailable", down.verdict);
check("fail-open: passed stays true", down.passed === true);
check("fail-open: next null", down.next === null);

// 7. 压前裁决：m3/m4 是 must 检点的唯一证据 → 不可压
const plan = await runJepaFoldPlan(
  { requirements: HARD },
  ALL_BLOCKS,
  ["m3", "m4", "m7", "m8"],
  LOSSY,
  { endpoint: ENDPOINT },
);
check("plan: ok", plan.ok === true);
check("plan: risk reject", plan.risk === "reject", plan.risk);
check("plan: protected m3/m4", plan.protected.map((x) => x.block_id).sort().join(",") === "m3,m4");
check("plan: compressible m7/m8", plan.compressible.sort().join(",") === "m7,m8");
check("plan: records the points", plan.protected.some((x) => x.points.includes("团队配置")));
check("plan: tokens_saved > 0", plan.tokens_saved > 0);
check("plan: advice mentions must", plan.advice.includes("must"));

const safePlan = await runJepaFoldPlan(
  { requirements: HARD },
  ALL_BLOCKS,
  ["m7", "m8"],
  "已折叠报价与风险讨论。",
  { endpoint: ENDPOINT },
);
check("plan: safe fold allowed", safePlan.risk === "safe" && safePlan.allowed === true, safePlan.risk);
check("plan: safe has no protected", safePlan.protected.length === 0);

const downPlan = await runJepaFoldPlan(
  { requirements: HARD },
  ALL_BLOCKS,
  ["m7"],
  "",
  { endpoint: "http://127.0.0.1:1", timeoutMs: 1500 },
);
check("plan: fail-open on unavailable", downPlan.ok === false && downPlan.risk === "unavailable");
check("plan: fail-open allows fold", downPlan.allowed === true);

// 8. suggestNext 对 healthy 返回 null
check("suggestNext(healthy) null", suggestNext(healthy) === null);
check("suggestNext(null) null", suggestNext(null) === null);

console.log(`\n${passed} checks passed`);
