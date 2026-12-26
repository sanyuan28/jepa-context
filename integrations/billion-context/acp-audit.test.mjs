/**
 * acp-audit 的 Node 侧测试：直接打真实的 jepa-context 审计服务。
 *
 * 跑法（先起服务）：
 *   jepa-ctx audit-serve --port 8791
 *   node --experimental-strip-types integrations/billion-context/acp-audit.test.mjs
 */
import assert from "node:assert/strict";

const mod = await import("./acp-audit.ts");
const { runAcpAudit, suggestNext, renderAudit, ACP_AUDIT_TOOL_NAME, ACP_AUDIT_TOOL_OPENAI } = mod;

const ENDPOINT = process.env.JEPA_AUDIT_URL ?? "http://127.0.0.1:8791";

const BLOCKS = [
  { id: "m1", text: "方案含市场分析、产品规划与团队配置三章。", compressed: true },
];
const ARCHIVED = [
  { id: "b1", text: "办公环境补充说明，与主题无关。" },
  { id: "b2", text: "团队配置章节：项目经理一名，实施工程师三名。" },
];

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

console.log(`acp_audit 集成测试 @ ${ENDPOINT}`);

// 1. 工具 schema 符合三协议
check("schema: openai function name", ACP_AUDIT_TOOL_OPENAI.function.name === ACP_AUDIT_TOOL_NAME);
check("schema: required has requirements", ACP_AUDIT_TOOL_OPENAI.function.parameters.required.includes("requirements"));

// 2. 健康路径：压缩后检点仍被覆盖
const healthy = await runAcpAudit(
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

// 3. 退化路径：团队配置被压丢 → 定位到归档块 b2 → 建议 decompress
const degraded = await runAcpAudit(
  { requirements: ["系统应覆盖市场分析、产品规划、团队配置"] },
  [{ id: "m1", text: "系统含市场分析与产品规划两章。", compressed: true }],
  ARCHIVED,
  { endpoint: ENDPOINT },
);
check("degraded: verdict", degraded.verdict === "degraded", degraded.verdict);
check("degraded: has gaps", degraded.gaps.length >= 1);
check("degraded: restore hits b2", degraded.restore.some((r) => r.archived_id === "b2"));
check("degraded: next is decompress", degraded.next?.tool === "decompress");
check(
  "degraded: next args carry block ids",
  Array.isArray(degraded.next?.args?.blocks) && degraded.next.args.blocks.includes("b2"),
);

// 4. 渲染文本可读
const text = renderAudit(degraded);
check("render: mentions verdict", text.includes("verdict=degraded"));
check("render: mentions next action", text.includes("next: decompress"));

// 5. 无归档可回滚时退化为 search_context
const noArchive = await runAcpAudit(
  { requirements: ["系统应覆盖市场分析、产品规划、团队配置"] },
  [{ id: "m1", text: "只有市场分析。" }],
  [],
  { endpoint: ENDPOINT },
);
check("no archive: next is search_context", noArchive.next?.tool === "search_context", JSON.stringify(noArchive.next));

// 6. fail-open：服务不可达不阻断主链路
const down = await runAcpAudit(
  { requirements: ["必须包含市场分析"] },
  BLOCKS,
  ARCHIVED,
  { endpoint: "http://127.0.0.1:1", timeoutMs: 1500 },
);
check("fail-open: ok false", down.ok === false);
check("fail-open: verdict unavailable", down.verdict === "unavailable", down.verdict);
check("fail-open: passed stays true", down.passed === true);
check("fail-open: next null", down.next === null);

// 7. suggestNext 对 healthy 返回 null
check("suggestNext(healthy) null", suggestNext(healthy) === null);
check("suggestNext(null) null", suggestNext(null) === null);

console.log(`\n${passed} checks passed`);
