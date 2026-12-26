/**
 * jepa_audit / jepa_fold —— 压缩代理内的 drop-in 执行器（jepa-context 自有实现）。
 *
 * 落位：宿主 `src/context-audit.ts`
 *
 * 为什么
 * ------
 * 压缩代理解决 token 预算：健康度指标是前缀缓存命中率与净 token 收益——衡量
 * **压得省不省**，不衡量**压得对不对**。
 *
 * 压缩把含硬性约束的证据折进分层摘要后，模型下一轮读到的是自然语言转述，
 * "必须 PDF / 必须包含团队配置"会静默失效，而 token 报表依然漂亮。
 *
 * 本执行器把"要求拆成原子检点 → 逐点在当前可见块里找证据 → 缺口在折叠块里
 * 定位"交给旁路的 jepa-context 审计服务，返回 verdict / 覆盖率 / 该恢复哪一块。
 *
 * 关键性质：审计走**旁路 HTTP**，不进入模型请求体 → 对前缀缓存零影响。
 * 服务不可达时 fail-open，不阻断主链路。
 */

/** 工具回执形状：与宿主工具协议对齐（ok 文本 / fail 文本）。 */
export type JepaToolResult = {
  ok: boolean;
  text: string;
};

export function toolOk(text: string): JepaToolResult {
  return { ok: true, text };
}

export function toolFail(text: string): JepaToolResult {
  return { ok: false, text };
}

export const JEPA_AUDIT_TOOL_NAME = "jepa_audit";
export const JEPA_FOLD_TOOL_NAME = "jepa_fold";

const DEFAULT_ENDPOINT = "http://127.0.0.1:8791";
const DEFAULT_TIMEOUT_MS = 8000;

export type JepaAuditBlock = { id: string; text: string; compressed?: boolean };

type AuditSessionLike = {
    session?: { state?: { blocks?: ReadonlyArray<Record<string, unknown>> } };
    log?: (msg: string) => void;
};

/**
 * 从会话状态取"当前可见块"与"折叠块"。
 *
 * 宿主若把块模型换成别的结构，只改这一个函数即可——执行器只依赖它的返回形状。
 * 折叠块用摘要文本参与审计（摘要本身可能覆盖检点），同时作为恢复线索：
 * 命中缺口的折叠块会被建议 restore。
 */
export function collectBlocks(ctx: AuditSessionLike): {
    blocks: JepaAuditBlock[];
    archived: JepaAuditBlock[];
} {
    const raw = ctx?.session?.state?.blocks;
    const list = Array.isArray(raw) ? raw : [];
    const blocks: JepaAuditBlock[] = [];
    const archived: JepaAuditBlock[] = [];
    for (const b of list) {
        if (!b || b.active === false) continue;
        const summary = typeof b.summary === "string" ? b.summary : "";
        if (!summary) continue;
        const id = String(b.id ?? b.blockId ?? b.block_id ?? "");
        if (!id) continue;
        blocks.push({ id, text: summary, compressed: true });
        archived.push({ id, text: summary });
    }
    return { blocks, archived };
}

function endpointOf(path: string): string {
    const base = (process.env.JEPA_AUDIT_URL ?? DEFAULT_ENDPOINT).replace(/\/+$/, "");
    const clean = base.replace(/\/audit$/, "").replace(/\/plan$/, "");
    return `${clean}/${path}`;
}

function asStringArray(value: unknown): string[] {
    if (Array.isArray(value)) return value.map((v) => String(v)).filter(Boolean);
    if (typeof value === "string" && value.trim()) return [value.trim()];
    return [];
}

function renderAudit(r: Record<string, any>): string {
    const pct = Math.round(Number(r.points_coverage ?? 0) * 100);
    const lines = [
        `[${JEPA_AUDIT_TOOL_NAME}] verdict=${r.verdict} points=${r.points_covered}/${r.points_total} (${pct}%)`,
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
        lines.push(`  next: restore({ block_ids: ${JSON.stringify(restoreIds)} }) — 这些折叠块承载了缺口检点`);
    }
    return lines.join("\n");
}

async function postJson(url: string, payload: unknown): Promise<{ ok: boolean; status: number; body: any }> {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), DEFAULT_TIMEOUT_MS);
    try {
        const res = await fetch(url, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload),
            signal: controller.signal,
        });
        const body = (await res.json()) as Record<string, any>;
        return { ok: res.ok, status: res.status, body };
    } finally {
        clearTimeout(timer);
    }
}

function resolveBlocks(args: Record<string, unknown>, ctx: AuditSessionLike) {
    const derived = collectBlocks(ctx);
    const blocks = Array.isArray(args.blocks) && args.blocks.length > 0
        ? (args.blocks as JepaAuditBlock[])
        : derived.blocks;
    const archived = Array.isArray(args.archived) && args.archived.length > 0
        ? (args.archived as JepaAuditBlock[])
        : derived.archived;
    return { blocks, archived };
}

/**
 * 执行一次覆盖审计。异步（fetch）—— 只在 async 分派路径上可用。
 *
 * 参数（模型侧）：
 *   requirements    必填，硬性要求列表
 *   threshold       可选，覆盖率闸门，默认 0.8
 *   blocks/archived 可选，显式覆盖（宿主块模型不同时用）
 */
export async function executeJepaAudit(
    args: Record<string, unknown>,
    ctx: AuditSessionLike,
): Promise<JepaToolResult> {
    const requirements = asStringArray(args.requirements);
    if (requirements.length === 0) {
        return toolFail(`${JEPA_AUDIT_TOOL_NAME} needs \`requirements\`: pass the hard requirements to keep evidenced.`);
    }

    const { blocks, archived } = resolveBlocks(args, ctx);
    if (blocks.length === 0) {
        return toolFail(`${JEPA_AUDIT_TOOL_NAME} found no visible blocks to audit — expose the visible blocks first.`);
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

    try {
        const { ok, status, body } = await postJson(endpointOf("audit"), payload);
        if (!ok || body.ok === false) {
            return failOpen(String(body.error ?? `audit ${status}`));
        }
        return toolOk(renderAudit(body));
    } catch (err) {
        return failOpen(err instanceof Error ? err.message : String(err));
    }
}

/**
 * 压前裁决：这些块能不能压，能省多少 token。
 *
 * 参数（模型侧）：
 *   requirements  必填，硬性要求列表
 *   fold_ids      必填，打算折叠的块 id
 *   summary_text  可选，将替换这些块的摘要
 */
export async function executeJepaFold(
    args: Record<string, unknown>,
    ctx: AuditSessionLike,
): Promise<JepaToolResult> {
    const requirements = asStringArray(args.requirements);
    if (requirements.length === 0) {
        return toolFail(`${JEPA_FOLD_TOOL_NAME} needs \`requirements\`: pass the hard requirements that must survive.`);
    }
    const foldIds = asStringArray(args.fold_ids ?? args.foldIds);
    if (foldIds.length === 0) {
        return toolFail(`${JEPA_FOLD_TOOL_NAME} needs \`fold_ids\`: the block ids you intend to fold.`);
    }

    const { blocks } = resolveBlocks(args, ctx);
    const payload = {
        requirements,
        blocks: blocks.map((b) => ({ id: String(b.id), text: String(b.text ?? "") })),
        fold_ids: foldIds,
        summary_text: typeof args.summary_text === "string" ? args.summary_text : "",
        threshold: typeof args.threshold === "number" ? args.threshold : 0.8,
    };

    try {
        const { ok, status, body } = await postJson(endpointOf("plan"), payload);
        if (!ok || body.ok === false) {
            return foldOpen(String(body.error ?? `plan ${status}`));
        }
        const lines = [
            `[${JEPA_FOLD_TOOL_NAME}] risk=${body.risk} allowed=${body.allowed} ` +
                `saved=${body.tokens_saved} tokens`,
        ];
        for (const p of (body.protected ?? []).slice(0, 5)) {
            lines.push(`  protect ${p.block_id} — ${(p.points ?? []).join(" / ")}`);
        }
        if ((body.compressible ?? []).length > 0) {
            lines.push(`  foldable: ${(body.compressible ?? []).join(", ")}`);
        }
        lines.push(`  advice: ${body.advice}`);
        return toolOk(lines.join("\n"));
    } catch (err) {
        return foldOpen(err instanceof Error ? err.message : String(err));
    }
}

/** 审计服务不可达时不阻断主链路（fail-open）。 */
function failOpen(reason: string): JepaToolResult {
    return toolFail(
        `[${JEPA_AUDIT_TOOL_NAME} unavailable: ${reason}] The audit service did not answer, so this fold was NOT audited. ` +
        `Keep the fold conservative (do not fold ranges holding hard constraints) or start it with ` +
        `\`jepa-ctx audit-serve --port 8791\`.`,
    );
}

/** 裁决服务不可达时按未裁决放行，但明确告知（fail-open）。 */
function foldOpen(reason: string): JepaToolResult {
    return toolFail(
        `[${JEPA_FOLD_TOOL_NAME} unavailable: ${reason}] No pre-fold verdict was produced. ` +
        `Proceed conservatively and keep the blocks holding hard constraints out of the fold.`,
    );
}
