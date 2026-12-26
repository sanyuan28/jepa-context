# acp_audit —— 给 billion-context 补上"压得对不对"的判据

## 为什么需要它

billion-context 的四件套（`compress` / `decompress` / `search_context` / `acp_status`）解决的是**token 预算**：怎么在 100K 窗口里塞下十亿 token。它的健康度指标是前缀缓存命中率（96–99%）与 FOLD ECONOMICS 净 token 收益——衡量的是**压得省不省**，不是**压得对不对**。

压缩一旦把含硬性约束的证据折进分层摘要，模型下一轮读到的是自然语言转述，"必须 PDF / 不少于 5000 字 / 必须包含团队配置"这类约束会静默失效，而 token 报表依然漂亮。

`acp_audit` 补的正是这一格：把"要求拆成原子检点 → 逐点在当前可见块里找证据 → 缺口在归档块里定位"交给 jepa-context 的几何审计服务，返回 `verdict` / 覆盖率 / 缺口 / **该解压哪一块**。

关键性质：**审计走旁路 HTTP，不进入模型请求体**——所以它对前缀缓存零影响。billion-context 辛辛苦苦维持的 96–99% 命中率不会被审计打破。

## 三步接法

### 1. 起审计服务（jepa-context 侧）

```bash
jepa-ctx audit-serve --port 8791
curl -s http://127.0.0.1:8791/health   # {"ok":true,"service":"jepa-context-audit",...}
```

### 2. 把 schema 追加进工具面

`kernel/src/compress-tools.ts` 里有三个工具数组，`acp_audit` 要同时进三个（缺一个，对应协议的客户端就"看得到提示、调不了工具"）：

```ts
import {
  ACP_AUDIT_TOOL_OPENAI,
  ACP_AUDIT_TOOL_ANTHROPIC,
  ACP_AUDIT_TOOL_RESPONSES,
  ACP_AUDIT_TOOL_NAME,
} from "./acp-audit.js";

export const ACP_TOOLS_OPENAI = [
  COMPRESS_TOOL_OPENAI,
  DECOMPRESS_TOOL_OPENAI,
  SEARCH_CONTEXT_TOOL_OPENAI,
  ACP_STATUS_TOOL_OPENAI,
  ACP_CACHE_TOOL_OPENAI,
  ACP_AUDIT_TOOL_OPENAI,        // +
] as const;

export const ACP_TOOLS_ANTHROPIC = [
  COMPRESS_TOOL,
  DECOMPRESS_TOOL,
  SEARCH_CONTEXT_TOOL,
  ACP_STATUS_TOOL,
  ACP_CACHE_TOOL,
  ACP_AUDIT_TOOL_ANTHROPIC,     // +
] as const;

export const ACP_TOOLS_RESPONSES = [
  COMPRESS_TOOL_RESPONSES,
  DECOMPRESS_TOOL_RESPONSES,
  SEARCH_CONTEXT_TOOL_RESPONSES,
  ACP_STATUS_TOOL_RESPONSES,
  ACP_CACHE_TOOL_RESPONSES,
  ACP_AUDIT_TOOL_RESPONSES,     // +
] as const;
```

### 3. 工具分派里路由到 `runAcpAudit`

在宿主执行 `compress` / `decompress` / `search_context` 的同一处，把块模型摊平成 `blocks` / `archived` 交给 `runAcpAudit`：

```ts
if (call.name === ACP_AUDIT_TOOL_NAME) {
  const args = JSON.parse(call.arguments);
  const result = await runAcpAudit(args, visibleBlocks, archivedBlocks, {
    endpoint: process.env.JEPA_AUDIT_URL ?? "http://127.0.0.1:8791",
  });
  return {
    text: renderAudit(result),          // 模型可读的紧凑结论
    isError: false,                     // 审计失败也走 fail-open
  };
}
```

`renderAudit` 的输出形如：

```
[acp_audit] verdict=degraded points=7/9 (78%)
delta=-2 points vs baseline
  gap r0001 [partial] 必须包含市场分析、产品规划、团队配置、实施计划
      missing: 团队配置 / 实施计划
  restore m4 <- 「实施计划」 (0.7358)
  restore m3 <- 「团队配置」 (0.636)
  advice: 检点覆盖率 78% 低于闸门 80%：建议回滚 2 个归档块后再压缩。
  next: decompress({"blocks":["m4","m3"]}) — 2 个归档块命中缺口检点，解压它们比重新叙述更省 token
```

模型不需要理解几何，只需要照做最后一行。

## fail-open

审计服务挂掉时 `runAcpAudit` **不抛错**，返回 `verdict="unavailable"`、`passed=true`。压缩代理不能因为一个旁路服务不可达就阻断主链路——这与 billion-context 自身的更新策略一致。

## 跑测试

```bash
# 终端 1
jepa-ctx audit-serve --port 8791

# 终端 2
node --experimental-strip-types integrations/billion-context/acp-audit.test.mjs
# -> 21 checks passed
```

## 局限（诚实说明）

- 本模块只做"块 → 审计请求 → 模型可读结论"的搬运，**不持有会话状态**；块的归属与折叠关系仍由 billion-context 自己管理。
- 尚未在真实 billion-context 构建里编译验证（该仓库 3040 个文件、依赖 `acp-kernel`），已验证的是协议层：Node 模块 → HTTP → Python 审计服务 → 结论，21 项断言。
- 检点是启发式切分，长句可能切得偏碎；`point_threshold` 可在 payload 里调。
