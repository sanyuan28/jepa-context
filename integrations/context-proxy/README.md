# 压缩代理覆盖审计协议（jepa_audit / jepa_fold）

jepa-context 为「传输层上下文压缩代理」定义的一组旁路协议：代理负责压，jepa-context
负责回答**压得对不对**。协议只有两个工具、三个端点，宿主按自己的工具面挂载即可。

## 为什么要这一层

压缩代理把上下文管理当成 **token 预算**问题：健康度指标是前缀缓存命中率与净 token
收益 —— 衡量**压得省不省**，不衡量**压得对不对**。

压缩一旦把含硬性约束的证据折进分层摘要，模型下一轮读到的是自然语言转述，
"必须 PDF / 必须包含团队配置"会静默失效，而 token 报表依然漂亮。

本协议补的就是这一格，分两段：

| 阶段 | 工具 | 端点 | 回答的问题 |
|---|---|---|---|
| 压前 | `jepa_fold` | `POST /plan` | 这些块里哪些**一压就丢** must 检点？能省多少 token？ |
| 压后 | `jepa_audit` | `POST /audit` | 压完还覆盖得住吗？该恢复哪几块？ |

关键性质：**审计走旁路 HTTP，不进入模型请求体** —— 对前缀缓存零影响；服务不可达时
fail-open，不阻断主链路；服务端无状态，会话状态仍归宿主。

## 快速接入

```bash
# 1. 起审计服务（jepa-context 侧）
jepa-ctx audit-serve --port 8791
curl -s http://127.0.0.1:8791/health    # {"ok":true,"service":"jepa-context-audit"}

# 2. 挂工具面：从 context-audit.ts 取 schema（OpenAI / Anthropic / Responses 三种形状）
#    JEPA_AUDIT_TOOL_* 与 JEPA_FOLD_TOOL_*

# 3. 分派：把 jepa_audit 路由到 executeJepaAudit / runJepaAudit，
#    jepa_fold 路由到 executeJepaFold / runJepaFoldPlan
```

`src/context-audit.ts` 是一份 drop-in 执行器：它只依赖宿主的「会话 → 可见块」形状，
`collectBlocks()` 是唯一适配点，块模型不同只改这一个函数。

## 协议契约

### `POST /audit`

```json
{
  "requirements": ["必须包含团队配置"],
  "items":       [{"id": "m1", "text": "...", "compressed": true}],
  "archived":    [{"id": "b2", "text": "团队配置章节：项目经理 1 名 ..."}],
  "threshold":   0.8
}
```

返回 `verdict`（healthy / degraded / critical）、逐检点覆盖、`gaps`、`restore`
（缺口在归档块里的定位）、`advice`。客户端据此给出下一步动作：`restore`（恢复归档块）
或 `search`（在折叠摘要里检索）。

### `POST /plan`

同样的 requirements，加上 `blocks` / `fold_ids` / `summary_text`。返回 `risk`
（safe / risky / reject）、`protected`（承载 must 检点唯一证据、不可压的块）、
`compressible`、`tokens_saved` 与 `advice`。

### `POST /verify`

模拟"折叠后"的视图再审计一次，退化则给出该回滚哪几块。压前裁决与服务端
`FoldGuard.decide()` 共用同一套判定，四种结果：`allow` / `protect` / `rollback` / `reject`。

## 为什么建议只挂异步分派

审计要发 HTTP。宿主的同步分派路径上无法等待网络，只能返回一条明确的 fail-open
回执（`[jepa_audit unavailable: ...]`），不会静默失败。异步分派路径是正常路径。

## 与 Python 侧的关系

同一套判定有两个入口：

- HTTP（本目录）：给外部压缩代理调用，跨进程、无状态
- 进程内：`FoldGuard.plan()/verify()/decide()`、CLI `jepa-ctx fold`、MCP `jepa_context_fold`

两者共用 `jepa_ctx.audit_api` 的检点拆解与覆盖计算，结果一致。

## 跑测试

```bash
# 终端 1
jepa-ctx audit-serve --port 8791

# 终端 2
node --experimental-strip-types context-audit.test.mjs
# -> 34 checks passed
```

覆盖：三协议 schema 形状、健康/退化路径、恢复定位、无归档退化为 `search`、fail-open、
压前裁决（reject / safe / unavailable）、`suggestNext` 边界。

## 已验证 / 未验证

**已验证**（可复现）：协议层 34 项 Node 断言打真实 Python 服务全过；服务端 HTTP 契约、
并发、路由由 `tests/test_iteration15.py` / `test_iteration16.py` 覆盖（共 57 项）。

**未验证**：宿主侧完整类型检查与构建（本目录的 `src/` 执行器需要宿主的工具回执类型，
按 `JepaToolResult` 对齐；宿主若用别的回执形状，替换 `toolOk` / `toolFail` 两个函数即可）。
