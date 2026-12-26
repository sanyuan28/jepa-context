/**
 * acp_audit —— 给 billion-context 注入的第 5 个上下文工具（drop-in 实现）。
 *
 * 落位：src/acp-audit.ts
 *
 * 为什么
 * ------
 * 四件套（compress / decompress / search_context / acp_status）解决 token 预算：
 * 怎么在 100K 窗口里塞下十亿 token。健康度指标是前缀缓存命中率与 FOLD ECONOMICS
 * 净 token 收益——衡量**压得省不省**，不衡量**压得对不对**。
 *
 * 压缩把含硬性约束的证据折进分层摘要后，模型下一轮读到的是自然语言转述，
 * "必须 PDF / 必须包含团队配置"会静默失效，而 token 报表依然漂亮。
 *
 * acp_audit 把"要求拆成原子检点 → 逐点在当前可见块里找证据 → 缺口在折叠块里
 * 定位"交给旁路的 jepa-context 审计服务，返回 verdict / 覆盖率 / 该解压哪一块。
 *
 * 关键性质：审计走**旁路 HTTP**，不进入模型请求体 → 对前缀缓存零影响，
 * 不会打破 96–99% 的命中率。服务不可达时 fail-open，不阻断主链路。
 */

import { toolFail, toolOk, type ProxyToolResult } from "./proxy-tool-result.js";

export const ACP_AUDIT_TOOL_NAME = "acp_audit";

const DEFAULT_ENDPOINT = "http://127.0.0.1:8791";
const DEFAULT_TIMEOUT_MS = 8000;

export type AcpAuditBlock = { id: string; text: string; compressed?: boolean };

type AuditSessionLike = {
    session?: { state?: { blocks?: ReadonlyArray<Record<string, unknown>> } };
    log?: (msg: string) => void;
};

/**
 * 从会话状态取"当前可见块"与"折叠块"。
 *
 * 宿主若把块模型换成别的结构，只改这一个函数即可——执行器只依赖它的返回形状。
 * 折叠块用摘要文本参与审计（摘要本身可能覆盖检点），同时作为回滚线索：
 * 命中缺口的折叠块会被建议 decompress。
 */
export function collectBlocks(ctx: AuditSessionLike): {
    blocks: AcpAuditBlock[];
    archived: AcpAuditBlock[];
} {
    const raw = ctx?.session?.state?.blocks;
    const list = Array.isArray(raw) ? raw : [];
    const blocks: AcpAuditBlock[] = [];
    const archived: AcpAuditBlock[] = [];
    for (const b of list) {
        if (!b || b.active === false) continue;
        const summary = typeof b.summary === "string" ? b.summary : "";
        if (!summary) continue;
        const id = String(b.blockId ?? b.block_id ?? "");
        if (!id) continue;
        blocks.push({ id, text: summary, compressed: true });
        archived.push({ id, text: summary });
    }
    return { blocks, archived };
}

function endpointOf(): string {
    const base = (process.env.JEPA_AUDIT_URL ?? DEFAULT_ENDPOINT).replace(/\/+$/, "");
    return base.endsWith("/audit") ? base : `${base}/audit`;
}

function asStringArray(value: unknown): string[] {
    if (Array.isArray(value)) return value.map((v) => String(v)).filter(Boolean);
    if (typeof value === "string" && value.trim()) return [value.trim()];
    return [];
}

function renderAudit(r: Record<string, any>): string {
    const pct = Math.round(Number(r.points_coverage ?? 0) * 100);
    const lines = [
        `[acp_audit] verdict=${r.verdict} points=${r.points_covered}/${r.points_total} (${pct}%)`,
    ];
    if (r.delta_points !== null && r.delta_points !== undefined) {
        const d = Number(r.delta_points);
        lines.push(`delta=${d >= 0 ? "+" : ""}${d} points vs baseline`);
    }
    for (const gap of (r.gaps ?? []).slice(0, 5)) {
        const miss = (gap.missing_points ?? []).slice(0, 4).join(" / ");
        lines.push(`  gap ${gap.id} [${gap.status}] ${gap.text}`);
        if (miss) lines.push(`      missing: ${miss}`);
    }
    for (const x of (r.restore ?? []).slice(0, 3)) {
        lines.push(`  restore ${x.archived_id} <- 「${x.for_point}」 (${x.score})`);
    }
    lines.push(`  advice: ${r.advice}`);
    const restoreIds = (r.restore ?? []).map((x: any) => x.archived_id).filter(Boolean);
    if (r.verdict !== "healthy" && restoreIds.length > 0) {
        lines.push(`  next: decompress({ blockIds: ${JSON.stringify(restoreIds)} }) — 这些折叠块承载了缺口检点`);
    }
    return lines.join("\n");
}

/**
 * 执行一次覆盖审计。异步（fetch）—— 只在 async 分派路径上可用。
 *
 * 参数（模型侧）：
 *   requirements    必填，硬性要求列表
 *   threshold       可选，覆盖率闸门，默认 0.8
 *   blocks/archived 可选，显式覆盖（宿主块模型不同时用）
 */
export async function executeAcpAudit(
    args: Record<string, unknown>,
    ctx: AuditSessionLike,
): Promise<ProxyToolResult> {
    const requirements = asStringArray(args.requirements);
    if (requirements.length === 0) {
        return toolFail("acp_audit needs `requirements`: pass the hard requirements to keep evidenced.");
    }

    const derived = collectBlocks(ctx);
    const blocks = Array.isArray(args.blocks) && args.blocks.length > 0
        ? (args.blocks as AcpAuditBlock[])
        : derived.blocks;
    const archived = Array.isArray(args.archived) && args.archived.length > 0
        ? (args.archived as AcpAuditBlock[])
        : derived.archived;

    if (blocks.length === 0) {
        return toolFail("acp_audit found no visible blocks to audit — call acp_status first.");
    }

    const payload = {
        requirements,
        items: blocks.map((b) => ({
            id: String(b.id),
            text: String(b.text ?? ""),
            compressed: Boolean(b.compressed),
        })),
        archived: archived.map((b) => ({ id: String(b.id), text: String(b.text ?? "") })),
        threshold: typeof args.threshold === "number" ? args.threshold : 0.8,
    };

    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), DEFAULT_TIMEOUT_MS);
    try {
        const res = await fetch(endpointOf(), {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload),
            signal: controller.signal,
        });
        const body = (await res.json()) as Record<string, any>;
        if (!res.ok || body.ok === false) {
            return failOpen(String(body.error ?? `audit ${res.status}`));
        }
        return toolOk(renderAudit(body));
    } catch (err) {
        return failOpen(err instanceof Error ? err.message : String(err));
    } finally {
        clearTimeout(timer);
    }
}

/** 审计服务不可达时不阻断主链路——与 bili 自身的更新策略一致（fail-open）。 */
function failOpen(reason: string): ProxyToolResult {
    return toolFail(
        `[acp_audit unavailable: ${reason}] The audit service did not answer, so this fold was NOT audited. ` +
        `Keep the fold conservative (do not fold ranges holding hard constraints) or start it with ` +
        `\`jepa-ctx audit-serve --port 8791\`.`,
    );
}
