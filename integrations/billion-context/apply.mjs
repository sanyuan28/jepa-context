#!/usr/bin/env node
/**
 * apply.mjs —— 把 acp_audit 接进 billion-context 源码树。
 *
 *   node apply.mjs --src "C:/Users/.../billion-context-0.1.219" [--dry-run]
 *
 * 做四件事（幂等，重复跑不叠加）：
 *   1. 写入 src/acp-audit.ts（执行器，来自本目录 src/acp-audit.ts）
 *   2. kernel/src/compress-tools.ts：加 acp_audit 的 schema，注册进
 *      ACP_TOOLS_{OPENAI,ANTHROPIC,RESPONSES,GOOGLE}、ACP_READONLY_TOOLS_RESPONSES、
 *      ACP_TOOL_NAMES、ACP_READONLY_TOOLS，并把提示词里的 "four" 改成 "five"
 *   3. src/loop/core.ts：executeProxyToolAsync 里接异步执行器
 *   4. src/stream.ts：同步路径返回明确的降级回执
 *
 * 每处改动都有锚点校验；任一锚点找不到就整体中止，不做半截修改。
 * 改完用 node:module.stripTypeScriptTypes 做语法校验（不做类型检查——那需要 npm ci）。
 */

import { readFileSync, writeFileSync, existsSync, copyFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { stripTypeScriptTypes } from "node:module";

const HERE = dirname(fileURLToPath(import.meta.url));

function parseArgs(argv) {
    const out = { src: "", dryRun: false };
    for (let i = 0; i < argv.length; i += 1) {
        const a = argv[i];
        if (a === "--src") out.src = argv[++i] ?? "";
        else if (a === "--dry-run") out.dryRun = true;
    }
    return out;
}

const SCHEMA_BLOCK = `// ---------------------------------------------------------------------------
// acp_audit —— jepa-context 覆盖审计（旁路 HTTP，不进请求体，零前缀缓存影响）
// ---------------------------------------------------------------------------
export const ACP_AUDIT_TOOL_NAME = "acp_audit";

export const ACP_AUDIT_DESCRIPTION =
  "Audit whether the visible context still evidences every atomic point of the given hard " +
  "requirements. Returns per-point coverage, the exact gaps, and which folded block to " +
  "decompress. Call after every compress when the session carries hard constraints " +
  "(format, length, mandatory sections). Runs out-of-band: it never touches the model prefix.";

const ACP_AUDIT_PARAMETERS = {
  type: "object" as const,
  properties: {
    requirements: {
      type: "array",
      items: { type: "string" },
      description:
        "Hard requirements to keep evidenced, one per item (e.g. 'must submit PDF', " +
        "'at least 5000 words', 'must cover market, product, team').",
    },
    threshold: {
      type: "number",
      description: "Minimum point-coverage ratio to pass. Default 0.8.",
    },
  },
  required: ["requirements"],
};

export const ACP_AUDIT_TOOL_OPENAI = {
  type: "function" as const,
  function: {
    name: ACP_AUDIT_TOOL_NAME,
    description: ACP_AUDIT_DESCRIPTION,
    parameters: ACP_AUDIT_PARAMETERS,
  },
};

export const ACP_AUDIT_TOOL = {
  name: ACP_AUDIT_TOOL_NAME,
  description: ACP_AUDIT_DESCRIPTION,
  input_schema: ACP_AUDIT_PARAMETERS,
};

export const ACP_AUDIT_TOOL_RESPONSES = {
  type: "function" as const,
  name: ACP_AUDIT_TOOL_NAME,
  description: ACP_AUDIT_DESCRIPTION,
  parameters: ACP_AUDIT_PARAMETERS,
};

export const ACP_AUDIT_TOOL_GOOGLE = {
  name: ACP_AUDIT_TOOL_NAME,
  description: ACP_AUDIT_DESCRIPTION,
  parameters: ACP_AUDIT_PARAMETERS,
};

`;

/** 每个 edit: { file, anchor, insert?, replace?: [from,to], marker } */
function buildEdits() {
    return [
        {
            file: "kernel/src/compress-tools.ts",
            marker: "ACP_AUDIT_TOOL_NAME",
            anchor: "export const ACP_TOOLS_OPENAI = [",
            insert: SCHEMA_BLOCK,
            where: "before",
            label: "kernel: 插入 acp_audit schema 常量",
        },
        {
            file: "kernel/src/compress-tools.ts",
            anchor: "export const ACP_TOOLS_OPENAI = [\n  COMPRESS_TOOL_OPENAI,\n  DECOMPRESS_TOOL_OPENAI,\n  SEARCH_CONTEXT_TOOL_OPENAI,\n  ACP_STATUS_TOOL_OPENAI,\n  ACP_CACHE_TOOL_OPENAI,\n] as const;",
            replace: [
                "  ACP_CACHE_TOOL_OPENAI,\n] as const;",
                "  ACP_CACHE_TOOL_OPENAI,\n  ACP_AUDIT_TOOL_OPENAI,\n] as const;",
            ],
            label: "kernel: 注册进 ACP_TOOLS_OPENAI",
        },
        {
            file: "kernel/src/compress-tools.ts",
            anchor: "export const ACP_TOOLS_ANTHROPIC = [\n  COMPRESS_TOOL,\n  DECOMPRESS_TOOL,\n  SEARCH_CONTEXT_TOOL,\n  ACP_STATUS_TOOL,\n  ACP_CACHE_TOOL,\n] as const;",
            replace: [
                "  ACP_CACHE_TOOL,\n] as const;",
                "  ACP_CACHE_TOOL,\n  ACP_AUDIT_TOOL,\n] as const;",
            ],
            label: "kernel: 注册进 ACP_TOOLS_ANTHROPIC",
        },
        {
            file: "kernel/src/compress-tools.ts",
            anchor: "export const ACP_TOOLS_RESPONSES = [\n  COMPRESS_TOOL_RESPONSES,\n  DECOMPRESS_TOOL_RESPONSES,\n  SEARCH_CONTEXT_TOOL_RESPONSES,\n  ACP_STATUS_TOOL_RESPONSES,\n  ACP_CACHE_TOOL_RESPONSES,\n] as const;",
            replace: [
                "  ACP_CACHE_TOOL_RESPONSES,\n] as const;",
                "  ACP_CACHE_TOOL_RESPONSES,\n  ACP_AUDIT_TOOL_RESPONSES,\n] as const;",
            ],
            label: "kernel: 注册进 ACP_TOOLS_RESPONSES",
        },
        {
            file: "kernel/src/compress-tools.ts",
            anchor: "export const ACP_READONLY_TOOLS_RESPONSES = [\n  DECOMPRESS_TOOL_RESPONSES,\n  SEARCH_CONTEXT_TOOL_RESPONSES,\n  ACP_STATUS_TOOL_RESPONSES,\n  ACP_CACHE_TOOL_RESPONSES,\n] as const;",
            replace: [
                "  ACP_CACHE_TOOL_RESPONSES,\n] as const;",
                "  ACP_CACHE_TOOL_RESPONSES,\n  ACP_AUDIT_TOOL_RESPONSES,\n] as const;",
            ],
            label: "kernel: 注册进 ACP_READONLY_TOOLS_RESPONSES",
        },
        {
            file: "kernel/src/compress-tools.ts",
            anchor: "export const ACP_TOOLS_GOOGLE = [\n  COMPRESS_TOOL_GOOGLE,\n  DECOMPRESS_TOOL_GOOGLE,\n  SEARCH_CONTEXT_TOOL_GOOGLE,\n  ACP_STATUS_TOOL_GOOGLE,\n  ACP_CACHE_TOOL_GOOGLE,\n] as const;",
            replace: [
                "  ACP_CACHE_TOOL_GOOGLE,\n] as const;",
                "  ACP_CACHE_TOOL_GOOGLE,\n  ACP_AUDIT_TOOL_GOOGLE,\n] as const;",
            ],
            label: "kernel: 注册进 ACP_TOOLS_GOOGLE",
        },
        {
            file: "kernel/src/compress-tools.ts",
            anchor: "export const ACP_TOOL_NAMES: ReadonlySet<string> = new Set([\n  COMPRESS_TOOL_NAME,\n  DECOMPRESS_TOOL_NAME,\n  SEARCH_CONTEXT_TOOL_NAME,\n  ACP_STATUS_TOOL_NAME,\n  ACP_CACHE_TOOL_NAME,\n]);",
            replace: [
                "  ACP_CACHE_TOOL_NAME,\n]);",
                "  ACP_CACHE_TOOL_NAME,\n  ACP_AUDIT_TOOL_NAME,\n]);",
            ],
            label: "kernel: 加入 ACP_TOOL_NAMES（bili 自有工具识别）",
        },
        {
            file: "kernel/src/compress-tools.ts",
            anchor: "export const ACP_READONLY_TOOLS: ReadonlySet<string> = new Set([\n  SEARCH_CONTEXT_TOOL_NAME,\n  ACP_STATUS_TOOL_NAME,\n  ACP_CACHE_TOOL_NAME,\n]);",
            replace: [
                "  ACP_CACHE_TOOL_NAME,\n]);",
                "  ACP_CACHE_TOOL_NAME,\n  ACP_AUDIT_TOOL_NAME,\n]);",
            ],
            label: "kernel: 加入 ACP_READONLY_TOOLS（只读，不触发 compress 循环）",
        },
        {
            file: "kernel/src/compress-tools.ts",
            anchor: "You have four context-management tools:",
            replace: [
                "You have four context-management tools:",
                "You have five context-management tools:",
            ],
            label: "kernel: 提示词 four → five",
        },
        {
            file: "kernel/src/compress-tools.ts",
            anchor: "- acp_status — Context status with compressible ranges. No args = overview + ranges. Use to find what to compress next.",
            replace: [
                "- acp_status — Context status with compressible ranges. No args = overview + ranges. Use to find what to compress next.",
                "- acp_status — Context status with compressible ranges. No args = overview + ranges. Use to find what to compress next.\n" +
                "- acp_audit — Check whether the visible context still evidences the hard requirements you pass. Returns per-point coverage, the exact gaps, and which folded block to decompress. Call it after every compress when the session carries hard constraints (format, length, mandatory sections).",
            ],
            label: "kernel: 提示词补 acp_audit 条目",
        },
        {
            file: "src/loop/core.ts",
            marker: "executeAcpAudit",
            anchor: 'import { handleAcpStatus } from "../acp-status.js";',
            insert: 'import { ACP_AUDIT_TOOL_NAME, executeAcpAudit } from "../acp-audit.js";\n',
            where: "after",
            label: "core.ts: 导入执行器",
        },
        {
            file: "src/loop/core.ts",
            anchor: '    if (toolName !== "compress") return executeProxyTool(toolName, args, ctx, callId, rawArguments);',
            insert: '    if (toolName === ACP_AUDIT_TOOL_NAME) return await executeAcpAudit(args, ctx);\n',
            where: "before",
            label: "core.ts: executeProxyToolAsync 接 acp_audit",
        },
        {
            file: "src/loop/core.ts",
            anchor: '    if (toolName === "acp_cache") {\n        return handleAcpCache(ctx.session, args);\n    }',
            insert: '    if (toolName === ACP_AUDIT_TOOL_NAME) {\n        return toolFail("acp_audit is async-only — it runs on the streaming request path.");\n    }\n',
            where: "after",
            label: "core.ts: 同步路径给明确降级回执",
        },
        {
            file: "src/stream.ts",
            marker: "executeAcpAudit|ACP_AUDIT_TOOL_NAME",
            anchor: 'import { handleAcpCache, prefixTokensBeforeRef, recordCacheFoldsFromBlocks } from "./cache-ledger.js";',
            insert: 'import { ACP_AUDIT_TOOL_NAME } from "./acp-audit.js";\n',
            where: "after",
            label: "stream.ts: 导入工具名",
        },
        {
            file: "src/stream.ts",
            anchor: '    if (toolName === "acp_cache") {\n        return handleAcpCache(ctx.session, args);\n    }',
            insert: '    if (toolName === ACP_AUDIT_TOOL_NAME) {\n        return toolFail("acp_audit is async-only — it runs on the streaming request path.");\n    }\n',
            where: "after",
            label: "stream.ts: 同步重写路径给明确降级回执",
        },
    ];
}

function main() {
    const { src, dryRun } = parseArgs(process.argv.slice(2));
    if (!src) {
        console.error("用法: node apply.mjs --src <billion-context 根目录> [--dry-run]");
        process.exit(2);
    }
    const root = resolve(src);
    const files = ["kernel/src/compress-tools.ts", "src/loop/core.ts", "src/stream.ts"];
    for (const f of files) {
        if (!existsSync(join(root, f))) {
            console.error(`找不到 ${f} —— --src 指向的目录不对？`);
            process.exit(2);
        }
    }

    // 1. 写入执行器
    const impl = join(HERE, "src", "acp-audit.ts");
    const target = join(root, "src", "acp-audit.ts");
    if (!dryRun) copyFileSync(impl, target);
    console.log(`[${dryRun ? "dry" : "ok "}] 写入 src/acp-audit.ts`);

    // 2-4. 打补丁
    const buffers = new Map();
    for (const f of files) buffers.set(f, readFileSync(join(root, f), "utf8"));

    // 文件级幂等快照：必须在任何编辑之前取，否则本趟刚插入的标记会让后续编辑被误判为"已打过"
    const FILE_MARKERS = {
        "kernel/src/compress-tools.ts": "ACP_AUDIT_TOOL_NAME",
        "src/loop/core.ts": "executeAcpAudit",
        "src/stream.ts": "ACP_AUDIT_TOOL_NAME",
    };
    const alreadyPatched = new Map();
    for (const f of files) alreadyPatched.set(f, new RegExp(FILE_MARKERS[f]).test(buffers.get(f)));

    const edits = buildEdits();
    const skipped = [];
    const applied = [];

    for (const e of edits) {
        let text = buffers.get(e.file);
        if (alreadyPatched.get(e.file)) {
            skipped.push(`${e.file}: ${e.label}`);
            continue;
        }
        if (!text.includes(e.anchor)) {
            console.error(`锚点缺失 → 中止（未写入任何文件）\n  ${e.file}\n  ${JSON.stringify(e.anchor.slice(0, 80))}`);
            process.exit(1);
        }
        if (e.replace) {
            const [from, to] = e.replace;
            if (!e.anchor.includes(from)) {
                console.error(`replace 锚点不匹配 → 中止\n  ${e.file}`);
                process.exit(1);
            }
            text = text.replace(e.anchor, e.anchor.replace(from, to));
        } else {
            text = e.where === "before"
                ? text.replace(e.anchor, e.insert + e.anchor)
                : text.replace(e.anchor, e.anchor + "\n" + e.insert.trimEnd());
        }
        buffers.set(e.file, text);
        applied.push(`${e.file}: ${e.label}`);
    }

    // 5. 语法校验（strip 模式：只校验可擦除语法，不做类型检查）
    const problems = [];
    for (const [f, text] of buffers) {
        try {
            stripTypeScriptTypes(text, { mode: "strip" });
        } catch (err) {
            problems.push(`${f}: ${err instanceof Error ? err.message : String(err)}`);
        }
    }
    if (problems.length) {
        console.error("语法校验失败 → 中止（未写入任何文件）");
        for (const p of problems) console.error("  " + p);
        process.exit(1);
    }

    if (!dryRun) {
        for (const [f, text] of buffers) writeFileSync(join(root, f), text);
    }

    for (const a of applied) console.log(`[${dryRun ? "dry" : "ok "}] ${a}`);
    for (const s of skipped) console.log(`[skip] ${s}`);
    console.log(`\n完成：应用 ${applied.length} 处，跳过 ${skipped.length} 处（已打过），语法校验通过。`);
    if (dryRun) console.log("（dry-run：未写入任何文件）");
    else {
        console.log("下一步：");
        console.log("  1) npm ci && npm run build   （本机未验证类型检查/构建）");
        console.log("  2) 重新生成 golden: npm test -- --update 或按仓库约定刷新 tests/golden/wire-contract/kernel.json");
        console.log("  3) 起审计服务: jepa-ctx audit-serve --port 8791");
    }
}

main();
