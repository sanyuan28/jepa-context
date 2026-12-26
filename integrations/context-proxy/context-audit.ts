/**
 * jepa_audit / jepa_fold —— 上下文压缩代理的覆盖审计协议（jepa-context 自有协议）。
 *
 * 为什么需要它
 * ------------
 * 传输层压缩代理把上下文管理当成 token 预算问题：健康度指标是前缀缓存命中率与
 * 净 token 收益 —— 衡量**压得省不省**，不衡量**压得对不对**。
 *
 * 压缩一旦把含硬性约束的证据折进分层摘要，模型下一轮读到的是自然语言转述，
 * "必须 A4 / PDF / 不少于 5000 字"这类约束会静默失效，而 token 报表依然漂亮。
 *
 * 本协议补的就是这个缺口：把"要求拆成原子检点 → 逐点在当前可见块里找证据
 * → 缺口在归档块里定位"交给一个几何审计服务（jepa-context），返回
 * verdict / 覆盖率 / 缺口 / 该恢复哪一块。
 *
 * 协议面（两个工具）
 * ------------------
 * jepa_audit —— 压后审计：现在对不对，该恢复哪几块（POST /audit）
 * jepa_fold  —— 压前裁决：这样压行不行，能省多少 token（POST /plan）
 *
 * 接法（三步）
 * -----------
 * 1. 起审计服务：`jepa-ctx audit-serve --port 8791`
 * 2. 把本模块的 schema 挂到宿主的工具面（OpenAI / Anthropic / Responses 三种形状都有）
 * 3. 工具分派里把 jepa_audit / jepa_fold 路由到 runJepaAudit / runJepaFoldPlan
 *
 * 注意：本模块只做"块 → 审计请求 → 模型可读结论"的搬运，不持有会话状态；
 * 块的归属、折叠关系仍由宿主自己管理。
 */

export const JEPA_AUDIT_TOOL_NAME = "jepa_audit";
export const JEPA_FOLD_TOOL_NAME = "jepa_fold";

export const JEPA_AUDIT_DESCRIPTION =
  "Audit whether the currently visible context still evidences every atomic point of the " +
  "given requirements. Returns per-point coverage, the exact gaps, and which archived block " +
  "to restore. Call it after every fold when the session carries hard constraints " +
  "(format, length, mandatory sections). Cheaper than restoring blindly.";

export const JEPA_FOLD_DESCRIPTION =
  "Decide BEFORE folding whether the candidate blocks can be folded without losing any " +
  "mandatory point. Returns which blocks are protected (sole evidence of a must point), " +
  "which are safe to fold, and the net token saving.";

export const JEPA_AUDIT_PARAMETERS = {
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

export const JEPA_FOLD_PARAMETERS = {
  type: "object",
  properties: {
    requirements: {
      type: "array",
      items: { type: "string" },
      description: "Hard requirements that must stay evidenced after the fold.",
    },
    fold_ids: {
      type: "array",
      items: { type: "string" },
      description: "Ids of the blocks the caller intends to fold.",
    },
    summary_text: {
      type: "string",
      description: "The summary that will replace the folded blocks (optional).",
    },
    threshold: {
      type: "number",
      description: "Minimum point-coverage ratio to pass. Default 0.8.",
    },
  },
  required: ["requirements", "fold_ids"],
} as const;

export const JEPA_AUDIT_TOOL_OPENAI = {
  type: "function" as const,
  function: {
    name: JEPA_AUDIT_TOOL_NAME,
    description: JEPA_AUDIT_DESCRIPTION,
    parameters: JEPA_AUDIT_PARAMETERS,
  },
};

export const JEPA_AUDIT_TOOL_ANTHROPIC = {
  name: JEPA_AUDIT_TOOL_NAME,
  description: JEPA_AUDIT_DESCRIPTION,
  input_schema: JEPA_AUDIT_PARAMETERS,
};

export const JEPA_AUDIT_TOOL_RESPONSES = {
  type: "function" as const,
  name: JEPA_AUDIT_TOOL_NAME,
  description: JEPA_AUDIT_DESCRIPTION,
  parameters: JEPA_AUDIT_PARAMETERS,
};

export const JEPA_FOLD_TOOL_OPENAI = {
  type: "function" as const,
  function: {
    name: JEPA_FOLD_TOOL_NAME,
    description: JEPA_FOLD_DESCRIPTION,
    parameters: JEPA_FOLD_PARAMETERS,
  },
};

export const JEPA_FOLD_TOOL_ANTHROPIC = {
  name: JEPA_FOLD_TOOL_NAME,
  description: JEPA_FOLD_DESCRIPTION,
  input_schema: JEPA_FOLD_PARAMETERS,
};

export const JEPA_FOLD_TOOL_RESPONSES = {
  type: "function" as const,
  name: JEPA_FOLD_TOOL_NAME,
  description: JEPA_FOLD_DESCRIPTION,
  parameters: JEPA_FOLD_PARAMETERS,
};

export type JepaBlock = {
  id: string;
  text: string;
  compressed?: boolean;
};

export type JepaAuditArgs = {
  requirements: string[];
  threshold?: number;
  include_archived?: boolean;
};

export type JepaAuditGap = {
  id: string;
  type?: string;
  text: string;
  status: string;
  score: number;
  suggest?: string;
  missing_points?: string[];
};

export type JepaAuditRestore = {
  archived_id: string;
  score: number;
  for_point: string;
};

export type JepaAuditResult = {
  ok: boolean;
  verdict: "healthy" | "degraded" | "critical" | string;
  passed: boolean;
  advice: string;
  points_total: number;
  points_covered: number;
  points_coverage: number;
  delta_points?: number | null;
  must_missing?: string[];
  gaps: JepaAuditGap[];
  restore: JepaAuditRestore[];
  blocks?: { visible: number; compressed: number; archived: number };
  elapsed_ms?: number;
  next?: JepaAuditNext | null;
};

/** 下一步建议动作：restore 恢复归档块；search 在折叠摘要里检索。 */
export type JepaAuditNext = {
  action: "restore" | "search";
  args: Record<string, unknown>;
  reason: string;
};

export type JepaAuditOptions = {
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
 * 把审计结论翻译成"下一步该做什么"。
 *
 * 这是整个协议里最关键的一步：模型不需要理解几何，只需要照做。
 * 有归档块命中缺口 → restore；归档块也没救 → search 去摘要里翻。
 */
export function suggestNext(result: JepaAuditResult | null | undefined): JepaAuditNext | null {
  if (!result || result.verdict === "healthy") return null;
  const ids = (result.restore ?? []).map((r) => r.archived_id).filter(Boolean);
  if (ids.length > 0) {
    return {
      action: "restore",
      args: { block_ids: ids },
      reason: `${ids.length} 个归档块命中缺口检点，恢复它们比重新叙述更省 token`,
    };
  }
  const probe = (result.gaps ?? [])
    .flatMap((g) => g.missing_points ?? [])
    .map((s) => String(s).trim())
    .find((s) => s.length > 0);
  if (probe) {
    return {
      action: "search",
      args: { query: probe },
      reason: "归档块没有直接命中，先在折叠摘要里搜这个检点",
    };
  }
  return null;
}

/** 渲染成模型可读的紧凑文本块（塞进 tool_result 用）。 */
export function renderAudit(result: JepaAuditResult): string {
  const pct = Math.round((result.points_coverage ?? 0) * 100);
  const lines: string[] = [
    `[${JEPA_AUDIT_TOOL_NAME}] verdict=${result.verdict} ` +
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
    lines.push(`  next: ${result.next.action}(${JSON.stringify(result.next.args)}) — ${result.next.reason}`);
  }
  return lines.join("\n");
}

/**
 * 执行一次审计。
 *
 * 服务不可达时返回 verdict="unavailable" 而不是抛错 —— 压缩代理不能因为
 * 一个旁路服务挂掉就阻断主链路（fail-open）。
 */
export async function runJepaAudit(
  args: JepaAuditArgs,
  blocks: JepaBlock[],
  archived: JepaBlock[] = [],
  opts: JepaAuditOptions = {},
): Promise<JepaAuditResult> {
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
    const body = (await res.json()) as JepaAuditResult & { error?: string };
    if (!res.ok || body.ok === false) {
      return unavailable(`audit ${res.status}: ${String(body.error ?? "unknown")}`);
    }
    const result: JepaAuditResult = { ...body, ok: true };
    result.next = suggestNext(result);
    return result;
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    return unavailable(msg);
  } finally {
    clearTimeout(timer);
  }
}

function unavailable(reason: string): JepaAuditResult {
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
export type JepaFoldPlan = {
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
 * 与 runJepaAudit 的分工：audit 回答"现在对不对"，plan 回答"这样压行不行"。
 * plan 是**事前**拦截——省掉的不是 token，是"压缩-审计-回滚-重压"整轮往返。
 */
export async function runJepaFoldPlan(
  args: JepaAuditArgs,
  blocks: JepaBlock[],
  foldIds: string[],
  summaryText = "",
  opts: JepaAuditOptions = {},
): Promise<JepaFoldPlan> {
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
    const body = (await res.json()) as JepaFoldPlan & { error?: string };
    if (!res.ok || body.ok === false) {
      return foldUnavailable(
        `裁决服务不可达（${String(body.error ?? res.status)}）：按未裁决放行，保守折叠。`,
        foldIds,
      );
    }
    return { ...body, ok: true };
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    return foldUnavailable(`裁决服务不可达（${msg}）：按未裁决放行，保守折叠。`, foldIds);
  } finally {
    clearTimeout(timer);
  }
}

function foldUnavailable(advice: string, foldIds: string[]): JepaFoldPlan {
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
    advice,
  };
}

function planUrl(endpoint: string): string {
  const base = endpoint.replace(/\/+$/, "");
  if (base.endsWith("/audit")) return base.slice(0, -"/audit".length) + "/plan";
  return `${base}/plan`;
}
