# acp_audit —— 给 billion-context 补上"压得对不对"的判据

对接版本：**billion-context 0.1.219**（源码结构已核对，非猜测）。

## 为什么需要它

billion-context 的四件套（`compress` / `decompress` / `search_context` / `acp_status`）解决的是**token 预算**：怎么在 100K 窗口里塞下十亿 token。健康度指标是前缀缓存命中率（96–99%）与 FOLD ECONOMICS 净 token 收益——衡量**压得省不省**，不是**压得对不对**。

压缩一旦把含硬性约束的证据折进分层摘要，模型下一轮读到的是自然语言转述，"必须 PDF / 必须包含团队配置"会静默失效，而 token 报表依然漂亮。

`acp_audit` 补的就是这一格，分两段：

| 阶段 | 调用 | 回答的问题 |
|---|---|---|
| 压前 | `POST /plan` | 这些块里哪些**一压就丢** must 检点？能省多少 token？ |
| 压后 | `POST /audit` | 压完还覆盖得住吗？该解压哪几块？ |

关键性质：**审计走旁路 HTTP，不进入模型请求体**——对前缀缓存零影响，不会打破 bili 辛苦维持的 96–99% 命中率。

## 快速接入

```bash
# 1. 起审计服务（jepa-context 侧）
jepa-ctx audit-serve --port 8791
curl -s http://127.0.0.1:8791/health    # {"ok":true,"service":"jepa-context-audit"}

# 2. 打补丁（幂等，带锚点校验与语法检查）
node apply.mjs --src /path/to/billion-context-0.1.219 --dry-run
node apply.mjs --src /path/to/billion-context-0.1.219

# 3. 构建 + 刷新 golden（本机未做，需要网络拉依赖）
npm ci && npm run build
# tests/golden/wire-contract/kernel.json 是工具面快照，加了第 5 个工具必须重生成
```

`apply.mjs` 会改四处（共 15 个编辑点）：

1. **新增** `src/acp-audit.ts` —— 执行器（`executeAcpAudit` + `collectBlocks` 适配层）
2. `kernel/src/compress-tools.ts` —— 加 `acp_audit` 的 schema，注册进
   `ACP_TOOLS_{OPENAI,ANTHROPIC,RESPONSES,GOOGLE}`、`ACP_READONLY_TOOLS_RESPONSES`、
   `ACP_TOOL_NAMES`、`ACP_READONLY_TOOLS`，并把提示词 `four → five` 加一条 bullet
3. `src/loop/core.ts` —— `executeProxyToolAsync` 里接异步执行器；同步分派给明确降级回执
4. `src/stream.ts` —— 同上（非流式 Anthropic 重写路径是同步的）

每处都有锚点校验：任一锚点找不到就**整体中止**，不写任何文件。重复执行全部跳过。

### 为什么 audit 只能走异步路径

`executeProxyTool`（`src/loop/core.ts:460`）是同步函数，`executeAnthropicProxyTool`（`src/stream.ts:45`）也是。审计要发 HTTP，只能挂在 `executeProxyToolAsync` 上——那是 Responses 循环、core 循环、Google 改写和 plugin 走的路径。同步路径上 `acp_audit` 返回一条明确的 fail-open 回执，不会静默失败。

## 已验证 / 未验证

**已验证**（可复现）：

- 15 处锚点在 0.1.219 真实源码上全部命中，改完 `stripTypeScriptTypes` 语法校验通过
- 幂等：连跑两次，第二次 15 处全部 skip
- diff 逐行核对：工具面 6 个数组 + 2 个 Set + 提示词，分派 3 处
- 协议层 32 项 Node 断言全过（`node --experimental-strip-types acp-audit.test.mjs`，打真实 Python 服务）

**未验证**（诚实说明）：

- **类型检查与构建**：需要 `npm ci`（依赖 `acp-kernel`），本机无网络。`tsc --noEmit` 没跑过。
- **`collectBlocks()` 的块模型适配**：按 `CompressionBlock` 的 `blockId/summary/active` 字段写的，防御式取值；若宿主块模型不同，只改这一个函数。折叠块的"原文"没有单独取（bili 的 covered originals 走 content store），所以回滚线索基于摘要文本——命中缺口即建议 decompress，属于保守策略。
- **`tests/golden/wire-contract/kernel.json`** 会因第 5 个工具而失配，需重生成。

## 跑测试

```bash
# 终端 1
jepa-ctx audit-serve --port 8791

# 终端 2
node --experimental-strip-types acp-audit.test.mjs
# -> 32 checks passed
```

覆盖：schema 形状、健康/退化路径、回滚定位、无归档退化为 `search_context`、fail-open、压前裁决（reject/safe/unavailable）。

## 三档演进

- **A（已做）** `acp_audit`：压后审计 + 回滚定位
- **C（已做，jepa 侧）** `FoldGuard.plan()`：压前留一测试，把"承载 must 检点唯一证据"的块标为不可压 —— 省掉的不是 token，是"压缩-审计-回滚-重压"整轮往返。见 `examples/acp_fold_loop.py`（往返 3 → 2 轮，零回滚）。
- **B（未做）** 几何自适应压缩阈值：用 `σ` 驱动 `nudgeGrowthTokens`

> `FoldGuard` 目前在 Python 侧（`jepa-ctx fold` / MCP `jepa_context_fold`）。要在 bili 里前置拦截，需把 `/plan` 挂到 `applyRanges` 之前——那要拿到"模型即将折哪几块"，属于 compress 入参解析阶段，尚未接入。
