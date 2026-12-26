/**
 * acp_audit —— 给 billion-context 注入的第 5 个上下文工具。
 *
 * 为什么需要它
 * ------------
 * billion-context 的四件套（compress / decompress / search_context / acp_status）
 * 解决的是"token 预算"：怎么在 100K 窗口里塞下十亿 token。它的健康度指标是
 * 前缀缓存命中率与 FOLD ECONOMICS 净 token 收益 —— 衡量**压得省不省**，
 * 不衡量**压得对不对**。
 *
 * 压缩一旦把含硬性约束的证据折进分层摘要，模型下一轮读到的是自然语言转述，
 * "必须 A4 / PDF / 不少于 5000 字"这类约束会静默失效，而 token 报表依然漂亮。
 *
 * acp_audit 补的就是这个缺口：把"要求拆成原子检点 → 逐点在当前可见块里找证据
 * → 缺口在归档块里定位"交给一个几何审计服务（jepa-context），返回
 * verdict / 覆盖率 / 缺口 / 该解压哪一块。
 *
 * 接法（三步）
 * -----------
 * 1. 起审计服务：`jepa-ctx audit-serve --port 8791`（jepa-context 侧）
 * 2. 本模块的 schema 追加进 kernel 的 ACP_TOOLS_OPENAI / _ANTHROPIC / _RESPONSES
 * 3. 工具分派里把 acp_audit 路由到 runAcpAudit(args, {blocks, archived})
 *
 * 注意：本模块只做"块 → 审计请求 → 模型可读结论"的搬运，不持有会话状态；
 * 块的归属、折叠关系仍由 billion-context 自己管理。
 */

export const ACP_AUDIT_TOOL_NAME = "acp_audit";

export const ACP_AUDIT_DESCRIPTION =
  "Audit whether the currently visible context still evidences every atomic point of the " +
  "given requirements. Returns per-point coverage, the exact gaps, and which archived block " +
  "to decompress. Call it after every compress when the session carries hard constraints " +
  "(format, length, mandatory sections). Cheaper than decompressing blindly.";

export const ACP_AUDIT_PARAMETERS = {
  type: "object",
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
    include_archived: {
      type: "boolean",
      description: "Let the auditor locate gaps inside folded blocks. Default true.",
    },
  },
  required: ["requirements"],
} as const;

export const ACP_AUDIT_TOOL_OPENAI = {
  type: "function" as const,
  function: {
    name: ACP_AUDIT_TOOL_NAME,
    description: ACP_AUDIT_DESCRIPTION,
    parameters: ACP_AUDIT_PARAMETERS,
  },
};

export const ACP_AUDIT_TOOL_ANTHROPIC = {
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

export type AcpBlock = {
  id: string;
  text: string;
  compressed?: boolean;
};

export type AcpAuditArgs = {
  requirements: string[];
  threshold?: number;
  include_archived?: boolean;
};

export type AcpAuditGap = {
  id: string;
  type?: string;
  text: string;
  status: string;
  score: number;
  suggest?: string;
  missing_points?: string[];
};

export type AcpAuditRestore = {
  archived_id: string;
  score: number;
  for_point: string;
};

export type AcpAuditResult = {
  ok: boolean;
  verdict: "healthy" | "degraded" | "critical" | string;
  passed: boolean;
  advice: string;
  points_total: number;
  points_covered: number;
  points_coverage: number;
  delta_points?: number | null;
  must_missing?: string[];
  gaps: AcpAuditGap[];
  restore: AcpAuditRestore[];
  blocks?: { visible: number; compressed: number; archived: number };
  elapsed_ms?: number;
  next?: AcpAuditNext | null;
};

export type AcpAuditNext = {
  tool: "decompress" | "search_context";
  args: Record<string, unknown>;
  reason: string;
};

export type AcpAuditOptions = {
  endpoint?: string;
  timeoutMs?: number;
  fetchImpl?: typeof fetch;
};

const DEFAULT_ENDPOINT = "http://127.0.0.1:8791";
const DEFAULT_TIMEOUT_MS = 8000;

function auditUrl(endpoint: string): string {
  const base = endpoint.replace(/\/+$/, "");
  return base.endsWith("/audit") ? base : `${base}/audit`;
}

/**
 * 把审计结论翻译成"下一步该调哪个工具"。
 *
 * 这是整个集成里最关键的一步：模型不需要理解几何，只需要照做。
 * 有归档块命中缺口 → decompress；归档块也没救 → search_context 去摘要里翻。
 */
export function suggestNext(result: AcpAuditResult | null | undefined): AcpAuditNext | null {
  if (!result || result.verdict === "healthy") return null;
  const ids = (result.restore ?? []).map((r) => r.archived_id).filter(Boolean);
  if (ids.length > 0) {
    return {
      tool: "decompress",
      args: { blocks: ids },
      reason: `${ids.length} 个归档块命中缺口检点，解压它们比重新叙述更省 token`,
    };
  }
  const probe = (result.gaps ?? [])
    .flatMap((g) => g.missing_points ?? [])
    .map((s) => String(s).trim())
    .find((s) => s.length > 0);
  if (probe) {
    return {
      tool: "search_context",
      args: { query: probe },
      reason: "归档块没有直接命中，先在压缩摘要里搜这个检点",
    };
  }
  return null;
}

/** 渲染成模型可读的紧凑文本块（塞进 tool_result 用）。 */
export function renderAudit(result: AcpAuditResult): string {
  const pct = Math.round((result.points_coverage ?? 0) * 100);
  const lines: string[] = [
    `[${ACP_AUDIT_TOOL_NAME}] verdict=${result.verdict} ` +
      `points=${result.points_covered}/${result.points_total} (${pct}%)`,
  ];
  if (result.delta_points !== null && result.delta_points !== undefined) {
    lines.push(`delta=${result.delta_points >= 0 ? "+" : ""}${result.delta_points} points vs baseline`);
  }
  for (const gap of (result.gaps ?? []).slice(0, 5)) {
    const miss = (gap.missing_points ?? []).slice(0, 4).join(" / ");
    lines.push(`  gap ${gap.id} [${gap.status}] ${gap.text}`);
    if (miss) lines.push(`      missing: ${miss}`);
  }
  for (const r of (result.restore ?? []).slice(0, 3)) {
    lines.push(`  restore ${r.archived_id} <- 「${r.for_point}」 (${r.score})`);
  }
  lines.push(`  advice: ${result.advice}`);
  if (result.next) {
    lines.push(`  next: ${result.next.tool}(${JSON.stringify(result.next.args)}) — ${result.next.reason}`);
  }
  return lines.join("\n");
}

/**
 * 执行一次审计。
 *
 * 服务不可达时返回 verdict="unavailable" 而不是抛错 —— 压缩代理不能因为
 * 一个旁路服务挂掉就阻断主链路（fail-open，和 billion-context 的更新策略一致）。
 */
export async function runAcpAudit(
  args: AcpAuditArgs,
  blocks: AcpBlock[],
  archived: AcpBlock[] = [],
  opts: AcpAuditOptions = {},
): Promise<AcpAuditResult> {
  const endpoint = opts.endpoint ?? process.env.JEPA_AUDIT_URL ?? DEFAULT_ENDPOINT;
  const doFetch = opts.fetchImpl ?? fetch;
  const requirements = Array.isArray(args?.requirements) ? args.requirements : [];

  const payload = {
    requirements,
    items: (blocks ?? []).map((b) => ({
      id: String(b.id),
      text: String(b.text ?? ""),
      compressed: Boolean(b.compressed),
    })),
    archived:
      args?.include_archived === false
        ? []
        : (archived ?? []).map((b) => ({ id: String(b.id), text: String(b.text ?? "") })),
    threshold: typeof args?.threshold === "number" ? args.threshold : 0.8,
  };

  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), opts.timeoutMs ?? DEFAULT_TIMEOUT_MS);
  try {
    const res = await doFetch(auditUrl(endpoint), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal: controller.signal,
    });
    const body = (await res.json()) as AcpAuditResult & { error?: string };
    if (!res.ok || body.ok === false) {
      return unavailable(`audit ${res.status}: ${String(body.error ?? "unknown")}`);
    }
    const result: AcpAuditResult = { ...body, ok: true };
    result.next = suggestNext(result);
    return result;
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    return unavailable(msg);
  } finally {
    clearTimeout(timer);
  }
}

function unavailable(reason: string): AcpAuditResult {
  return {
    ok: false,
    verdict: "unavailable",
    passed: true,
    advice: `审计服务不可达（${reason}）：本次压缩按未审计放行，别把它当质量结论。`,
    points_total: 0,
    points_covered: 0,
    points_coverage: 0,
    gaps: [],
    restore: [],
    next: null,
  };
}

// ---------------------------------------------------------------------- //
// 压前裁决：POST /plan
// ---------------------------------------------------------------------- //
export type AcpFoldPlan = {
  ok: boolean;
  risk: "safe" | "risky" | "reject" | "unavailable" | string;
  allowed: boolean;
  protected: Array<{ block_id: string; tokens: number; points: string[]; reason: string }>;
  compressible: string[];
  at_risk_points: string[];
  tokens_before: number;
  tokens_saved: number;
  tokens_after: number;
  points_total: number;
  points_covered: number;
  advice: string;
  elapsed_ms?: number;
};

/**
 * 压前裁决：这些块里哪些一压就丢 must 检点（不可压），能省多少 token。
 *
 * 与 runAcpAudit 的分工：audit 回答"现在对不对"，plan 回答"这样压行不行"。
 * plan 是**事前**拦截——省掉的不是 token，是"压缩-审计-回滚-重压"整轮往返。
 */
export async function runAcpFoldPlan(
  args: AcpAuditArgs,
  blocks: AcpBlock[],
  foldIds: string[],
  summaryText = "",
  opts: AcpAuditOptions = {},
): Promise<AcpFoldPlan> {
  const endpoint = opts.endpoint ?? process.env.JEPA_AUDIT_URL ?? DEFAULT_ENDPOINT;
  const doFetch = opts.fetchImpl ?? fetch;
  const payload = {
    requirements: Array.isArray(args?.requirements) ? args.requirements : [],
    blocks: (blocks ?? []).map((b) => ({ id: String(b.id), text: String(b.text ?? "") })),
    fold_ids: foldIds,
    summary_text: summaryText,
    threshold: typeof args?.threshold === "number" ? args.threshold : 0.8,
  };

  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), opts.timeoutMs ?? DEFAULT_TIMEOUT_MS);
  try {
    const res = await doFetch(planUrl(endpoint), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal: controller.signal,
    });
    const body = (await res.json()) as AcpFoldPlan & { error?: string };
    if (!res.ok || body.ok === false) {
      return {
        ok: false,
        risk: "unavailable",
        allowed: true,
        protected: [],
        compressible: foldIds,
        at_risk_points: [],
        tokens_before: 0,
        tokens_saved: 0,
        tokens_after: 0,
        points_total: 0,
        points_covered: 0,
        advice: `裁决服务不可达（${String(body.error ?? res.status)}）：按未裁决放行，保守折叠。`,
      };
    }
    return { ...body, ok: true };
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    return {
      ok: false,
      risk: "unavailable",
      allowed: true,
      protected: [],
      compressible: foldIds,
      at_risk_points: [],
      tokens_before: 0,
      tokens_saved: 0,
      tokens_after: 0,
      points_total: 0,
      points_covered: 0,
      advice: `裁决服务不可达（${msg}）：按未裁决放行，保守折叠。`,
    };
  } finally {
    clearTimeout(timer);
  }
}

function planUrl(endpoint: string): string {
  const base = endpoint.replace(/\/+$/, "");
  if (base.endsWith("/audit")) return base.slice(0, -"/audit".length) + "/plan";
  return `${base}/plan`;
}
