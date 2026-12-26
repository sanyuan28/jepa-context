# jepa-context

用 JEPA 表征坍缩理论（LeJEPA / LeWM / SADL / INTACT）管理 Agent 上下文的零依赖工具。
覆盖单轮上下文选择/摘要，以及通用办公长任务（总结、方案、报告、通知落实、标书等）的持久化、要求台账、文档结构、事实一致性与覆盖审阅。

理论来源：https://github.com/hhxpoint/solved-jepa

## 核心映射

| JEPA 概念 | Agent 上下文对应 |
|---|---|
| 编码器输出 `H` | 候选上下文项的嵌入集合 |
| 投影器输出 `Z`（带 BN） | 打包后真正送入模型的上下文；摘要/选择会抹掉共享成分 |
| 表征坍缩 | 检索回灌的近似重复文本主导上下文，有效秩下降，关键信息被稀释 |
| 需求 `q = √(q_reg · q_exc)` | 任务目标要求的独立信息方向数；覆盖越差需求越高 |
| 供给 `k = min(k_exc, k_tr)` | 上下文实际能供给、且能传输到打包输出的方向数 |
| `k < q` | 坍缩判定 → 触发干预 |
| 有效秩 `erank = exp(H(p))` | 上下文/目标的独立方向数；1 = 完全坍缩 |
| SIGReg 各向同性高斯 | `iso_score`：打包分布的各向同性/正态度 |
| INTACT 共享 intent-to-action 算子 | `pack()`：目标直达上下文，贪心选择，不枚举子集、不跑 CEM |

关键诊断（来自 SADL）：只约束投影输出 `Z` 不够——共享成分在 `H` 里已经存在，投影器把它减掉后 `Z` 看起来健康，`H` 却已坍缩。因此 `doctor()` 直接看 `H` 的有效秩，`compact()` 也只在供给不足时才对 `H` 动刀。

## 安装

无第三方依赖，Python 3.9+：

```bash
cd jepa-context
python -m examples.demo
```

## Python API

```python
from jepa_ctx import JepaContextManager

mgr = JepaContextManager()
mgr.set_goal("确认慢查询导致超时；核对签名校验逻辑；给出回滚步骤与监控指标")

mgr.add("系统指令：用中文简洁回答", role="system", pinned=True)  # 永不裁剪
mgr.add_many(retrieved_chunks, role="retrieved")

geo = mgr.diagnose()
print(geo.collapsed, geo.q, geo.k, geo.erank_H, geo.iso_score, geo.redundancy)

result = mgr.pack(budget=8)          # 意图直达打包
prompt = result.render()             # 直接拼进模型 prompt
print(result.as_dict())              # 结构化诊断，Agent 可解析

mgr.compact(keep=12)                 # 按需去重（仅 k<q 时生效）
snap = mgr.snapshot(); mgr.restore(snap)  # 回滚
```

`Geometry` 字段：`q_exc, q_reg, q, k_exc, k_tr, k, sigma(=k-q), collapsed, erank_H, erank_Z, iso_score, redundancy, near_dup_pairs, mean_coverage`。

### 把守卫挂进 Agent 调用链

```python
from jepa_ctx import AutoGuard, AgentLoop, LongTaskContext

# 方式一：包装任意 LLM 函数（同签名，每轮调用前自动做坍缩干预）
ag = AutoGuard(budget=8)
llm = ag.wrap(my_llm)                 # my_llm(messages) -> str
reply = llm(messages)                 # 投影只作用于这一轮，原始 messages 不动
print(ag.stats())                     # 累计干预统计

# 方式二：绑定长任务，硬性约束与目标自动 pinned，永不丢
task = LongTaskContext.open("t1")
ag.bind_long_task(task)

# 方式三：最小 Agent 循环，每轮先守卫再调 LLM，工具调用自动解析执行
def tool_kb(query):                   # {"tool": "kb", "args": {"query": "..."}}
    return task.search_kb(query, top_k=3)

loop = AgentLoop(llm_fn=my_llm, autoguard=ag, tools={"kb": tool_kb}, max_steps=8)
result = loop.run(messages, goal="编写年度总结")
print(result["interventions"], result["trace"])

# 方式四：llm_fn 省略，直接读环境变量驱动真实模型（OpenAI 兼容端点）
#   export JEPA_LLM_API_BASE=https://api.openai.com/v1
#   export JEPA_LLM_API_KEY=sk-...
#   export JEPA_LLM_MODEL=gpt-4o-mini
loop = AgentLoop(tools={"kb": tool_kb}, max_steps=8)   # 自动 env_llm()
result = loop.run(messages, goal="编写年度总结")
```


## CLI（供 Agent 以 subprocess 调用）

```bash
# 诊断
python -m jepa_ctx.cli doctor --goal "目标；需求面A；需求面B" --items ctx.txt

# 打包（--json 输出结构化结果，便于 Agent 解析）
python -m jepa_ctx.cli pack --goal "..." --items ctx.txt --budget 8 --json

# 管道式调用：--items - 从 stdin 读（宿主内核的上下文守卫走这条路径，不落临时文件）
printf '块1\n块2\n' | python -m jepa_ctx.cli pack --goal "..." --items - --budget 4 --json

# 按需压缩，原地写回文件
python -m jepa_ctx.cli compact --goal "..." --items ctx.txt --keep 12

# 摘要式压缩（默认抽取式；配置 JEPA_LLM_* 后走 LLM 摘要）
python -m jepa_ctx.cli summarize --goal "..." --items ctx.txt --max-tokens 200 --json

# 语义模式（同义归一 + 语料内共现扩散），doctor/pack/compact/summarize/memory 均支持
python -m jepa_ctx.cli pack --goal "..." --items ctx.txt --budget 8 --semantic --json

# 长任务（通用办公：年度总结/方案/报告/标书等）：要求台账、文档结构、章节打包、审阅、事实、知识库
python -m jepa_ctx.cli task add-req --task-id t1 --text "所有数据必须注明来源，不得使用未脱敏客户信息" --json
python -m jepa_ctx.cli task req-from-text --task-id t1 --file brief.txt --json
python -m jepa_ctx.cli task outline --task-id t1 --file outline.md --json
python -m jepa_ctx.cli task assign --task-id t1 --section s002 --req-ids r0001,r0003 --json
python -m jepa_ctx.cli task section-pack --task-id t1 --section s002 --budget 8 --json
python -m jepa_ctx.cli task review --task-id t1 --json
python -m jepa_ctx.cli task checkpoint --task-id t1 --name cp1 --json
python -m jepa_ctx.cli task kb-ingest --task-id t1 --file refs.md --namespace reference --json
python -m jepa_ctx.cli task kb-ingest-file --task-id t1 --file refs.pdf --namespace reference --json  # pdf/docx 需可选依赖

# Agent 每轮调用前的自动守卫：messages 可为 JSON 字符串或 .json 文件路径
python -m jepa_ctx.cli agent --messages messages.json --budget 8 --json

# 内置演示
python -m examples.demo --json
```

`ctx.txt` 每行一条上下文项。任务数据默认落盘到 `.jepa-ctx/<task_id>/`。

## 实测结果（内置 demo）

20 条上下文，其中 91 对近重复：

| 指标 | 打包前 | 打包后 |
|---|---|---|
| 需求 q / 供给 k | 3.43 / 2.73 | 3.43 / 5.67 |
| σ = k − q | −0.69（坍缩） | +2.24（健康） |
| 有效秩 erank | 2.73 | 5.67（2.07×） |
| 近重复率 | 48% | 0% |
| SIGReg 各向同性 | 0.30 | 0.72 |

三个关键事实（慢查询索引、签名验签排序、灰度回滚步骤）全部进入打包结果。

## 接入 Agent（MCP Server）

`jepa_ctx/mcp_server.py` 把工具暴露成标准 MCP（stdio，JSON-RPC 2.0，零依赖）。已合并写入 `~/.workbuddy-ai/mcp.json`：

```json
"jepa-context": {
  "command": "C:\\Users\\sanyuan28\\.workbuddy-ai\\binaries\\python\\versions\\3.13.12\\python.exe",
  "args": ["C:\\Users\\sanyuan28\\WorkBuddy AI\\2026-12-16-10-04-43\\jepa-context\\run_mcp.py"],
  "cwd": "C:\\Users\\sanyuan28\\WorkBuddy AI\\2026-12-16-10-04-43\\jepa-context",
  "env": { "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8" },
  "transport": "stdio"
}
```

> 写入配置后不会自动生效：在 WorkBuddy 的「连接器/插件管理」右上角自定义连接器入口对 `jepa-context` 点 **Trust** 启用。

| MCP 工具 | 作用 |
|---|---|
| `jepa_context_diagnose` | 供需几何诊断（q/k/σ/erank/近重复/各向同性）；支持 `goal+items` 无状态或 `session_id` 有状态 |
| `jepa_context_pack` | 意图直达打包，返回 `selected`、`rendered`（可直接拼 prompt）、前后报告；支持 `semantic` |
| `jepa_context_compact` | 按需去重压缩，仅 `k<q` 时生效；支持 `semantic` |
| `jepa_context_summarize` | 摘要式压缩：非 pinned 项压成一条摘要，pinned 原样保留；默认抽取式，可走 LLM |
| `jepa_context_add` | 向会话追加上下文项，`pinned` 项永不裁剪 |
| `jepa_context_set_goal` | 设置会话目标 |
| `jepa_context_guard` | 每轮调用模型前的自动守卫：健康原样返回，坍缩自动重排并保留 system 约束；支持 `semantic`、`task_id`（硬性约束自动 pinned） |
| `jepa_context_agent` | 把守卫挂进 Agent 每轮调用链：按 `session_id` 进程内保留干预历史，返回投影 messages、本轮报告与累计统计（调用数/干预数/省 token/丢弃项数） |
| `jepa_context_reset` | 清空会话（默认保留 pinned） |
| `jepa_context_task` | 长任务持久化：open/save/status/list/checkpoint/restore/add_items/summarize |
| `jepa_context_requirement` | 要求台账：add/from_text/list/coverage/export；coverage 支持 `detailed` 逐点举证；硬性约束自动 pinned |
| `jepa_context_outline` | 文档结构：set_markdown/add/assign/allocate/get |
| `jepa_context_section_pack` | 按章节打包：本章要求相关项 + 共享事实 + 邻章摘要，返回覆盖与 token 报告 |
| `jepa_context_expand` | 可逆摘要：summary 还原为原始条目 |
| `jepa_context_fact` | 事实台账：add/extract/conflicts/check/resolve |
| `jepa_context_review` | 终稿覆盖闸门：硬性约束 100% / 验收标准覆盖率 / 事实冲突 / 逐点 checklist + 补写建议（`detailed` 默认开启） |
| `jepa_context_kb` | 素材知识库：ingest/search/stats（标题分块 + BM25/语义混合 + 近重复折叠）；切换 embedding 后端自动失效向量缓存 |

直接启动（不经 host）：

```bash
python run_mcp.py
```

协议会话实测（`tests/test_mcp.py` 真实拉起子进程）：

```
initialize -> {'name': 'jepa-context', 'version': '0.7.1'} 2024-11-05
tools/list -> 17 个工具：diagnose/pack/compact/summarize/add/set_goal/guard/agent/reset
              + task/requirement/outline/section_pack/expand/fact/review/kb
diagnose   -> collapsed=True q=3.56 k=2.02 sigma=-1.54 erank=2.02
pack       -> selected=4 before_sigma=-1.54 after_sigma=+0.27
summarize  -> mode=extractive tokens 528->76
agent      -> 会话保留干预历史，跨轮 calls 1->2 统计累积
```

### 接入实测（宿主视角）

`scripts/verify_integration.py` 读取 `~/.workbuddy-ai/mcp.json` 的 `jepa-context` 条目，按配置的 `command/args/cwd/env` 原样拉起进程，完成一轮真实宿主会话（握手、17 工具全量调用、多轮 guard、agent 会话统计、长任务链路、会话隔离、错误路径、耗时）：

```bash
python scripts/verify_integration.py
```

实测结果 **23/23 通过**：

| 检查 | 结果 |
|---|---|
| 配置校验（command / 脚本 / cwd / transport） | 4/4 PASS |
| initialize / ping / tools-list(16) | PASS |
| diagnose 检测坍缩 | q=3.56 k=2.02 σ=−1.54 erank=2.02 近重复 63% |
| pack 恢复供给 | selected=4，σ −1.54→+0.27，token 528→121 |
| compact 按需压缩 | removed=11，remaining=4 |
| semantic pack | selected=4，σ −1.50→+0.10 |
| summarize 抽取式摘要 | mode=extractive，token 528→76 |
| guard 坍缩干预 | σ −1.02→+0.73，消息 15→5，token 509→147，保留 system |
| guard 第二轮不误伤 | intervened=False |
| agent 会话守卫 | calls=1，intervened=True，token 509→147 |
| agent 统计累积跨轮 | calls=2，rate=0.5（第二轮健康不干预） |
| 长任务 task open / requirement from_text / outline set_markdown | PASS |
| section_pack 保留硬性约束 + 共享事实 | selected=3 |
| review 覆盖闸门 | 返回 passed 与 gaps |
| 会话隔离 / 无状态 diagnose / 未知工具 isError | PASS |

### 宿主挂载状态（实测）

宿主已对 `jepa-context` 完成信任与工具发现（`~/.workbuddy-ai/mcp-approvals.json` + `mcp-tool-list.json`）：

- 审批条目 `9c240809…::jepa-context` 的 configHash 与 `mcp.json` 条目按宿主 `computeTrustConfigHash` 算法重算结果一致。
- 早先宿主缓存的是当时的工具列表；本轮新增 `jepa_context_agent` / `jepa_context_audit` 后本机 `mcp_server.TOOLS` 为 18 个，宿主在新会话重新 `tools/list` 时会拿到完整 19 个（工具描述与本机逐字一致）。
- 宿主把 `mcp.json` 规范化（路径转 `/`、env 排序），用规范化后的配置重跑 `verify_integration.py` 仍 25/25 通过。

> 运行中的旧会话在启动时已固定工具集，不会热加载新 MCP；新开任务/会话即可直接调用这 19 个工具。

## 覆盖审计服务（给上下文压缩代理用）

传输层压缩代理把上下文管理当成 **token 预算**问题：代理夹在 Agent 与模型 API 之间，让模型自己决定何时压、压哪段。它的健康度指标是前缀缓存命中率与净 token 收益——衡量**压得省不省**，不衡量**压得对不对**。

压缩把含硬性约束的证据折进分层摘要后，模型下一轮读到的是自然语言转述，"必须 PDF / 不少于 5000 字 / 必须包含团队配置"会静默失效，而 token 报表依然漂亮。`jepa-ctx audit-serve` 补的就是这一格。

```bash
jepa-ctx audit-serve --port 8791        # 起服务
curl -s http://127.0.0.1:8791/health    # {"ok":true,"service":"jepa-context-audit"}

# 一次性审计（也可从 stdin 读）
jepa-ctx audit --payload req.json
```

请求体（压缩代理在 fold 前后各调一次）：

```json
{
  "requirements": ["必须包含市场分析、产品规划、团队配置、实施计划"],
  "items":    [{"id": "m1", "text": "市场分析：…", "compressed": false},
               {"id": "sum-1", "text": "已折叠人员与工期讨论…", "compressed": true}],
  "archived": [{"id": "m3", "text": "团队配置：项目经理 1 名…"}],
  "baseline": {"points_total": 9, "points_covered": 9}
}
```

返回 `verdict`（`healthy` / `degraded` / `critical`）、检点级覆盖、缺口清单，以及**该恢复哪一块**：

```
【第一次压缩后】verdict=critical  覆盖 7/9 = 78%  (Δ-2 检点)
    缺口 r0001 [partial] 必须包含市场分析、产品规划、团队配置、实施计划
        未举证：团队配置、实施计划
    恢复建议 restore(m4) ← 检点「实施计划」 score=0.7358
    恢复建议 restore(m3) ← 检点「团队配置」 score=0.636
```

设计要点：

- **旁路 HTTP，不进入模型请求体**——对前缀缓存零影响，不会打破代理辛苦维持的前缀缓存命中率。
- **无状态**：压缩代理持有会话状态，审计只做一次无副作用的判定。
- **fail-open**：服务不可达时客户端返回 `verdict="unavailable"` 而非抛错，不阻断主链路。
- 同时暴露为 MCP 工具 `jepa_context_audit`，MCP 原生宿主可直接调用。

跑闭环演示（压缩 → 审计 → 恢复 → 复审）：

```bash
python examples/context_audit_loop.py
# 压缩前 9/9 healthy → 压缩后 7/9 critical → 恢复 2 块 → 9/9 healthy
```

### 压前裁决：`FoldGuard`

审计是事后的——压完发现退化再回滚，已经付了一轮往返。`FoldGuard.plan()` 把闸门提前：

```bash
jepa-ctx fold --action plan --payload req.json     # 也可 verify / decide
```

对每个候选折叠块做**留一测试**：把它拿掉重算一次覆盖，若某 must 检点从 covered 掉下来，说明这块是它的唯一证据 → 标为不可压。同时把 token 收益与覆盖代价放在同一张表里，给出裁决：

```
裁决 risk=reject  allowed=False
不可压 m3（28 tok）：承载 must 检点 ['团队配置']
不可压 m4（26 tok）：承载 must 检点 ['实施计划']
可压 ['m7', 'm8']
decide → protect：先保护（从折叠范围剔除）再压
```

四种裁决：`allow`（压，不丢检点）/ `protect`（剔除受保护块后再压）/ `rollback`（压完退化，按 restore 回滚）/ `reject`（全部候选都受保护）。

实测对比（`examples/context_fold_loop.py`，同一份上下文、同一组候选）：

| | 无闸门 | 有闸门 |
|---|---|---|
| 过程 | 压 4 块 → 审计 critical → 回滚 2 块 → 重压 | 裁决 → 只压 2 块 |
| 往返 | 3 轮 | 2 轮 |
| 覆盖 | 中途丢 2 个检点 | 全程 9/9 |
| token | 省 73 | 省 19 |

省掉的不是 token，是整轮往返。

压缩代理侧的接入见 `integrations/context-proxy/`：一套自有的旁路协议（`jepa_audit` / `jepa_fold` 两个工具，`/audit` `/plan` `/verify` 三个端点），三协议 schema 齐备，drop-in 执行器只依赖宿主的「会话 → 可见块」形状；协议层 34 项 Node 断言打真实服务通过。

## 流式与稳定前缀（v0.10）

接入真实 Agent 时两处硬摩擦：**首 token 延迟**与**前缀缓存被打断**。这一版各补一处。

### 1. SSE 流式通道

`OpenAICompatLLM.stream(messages)` 逐块产出文本增量，与非流式共用同一套消息准备与
tool_calls 归一：

```python
from jepa_ctx import OpenAICompatLLM

llm = OpenAICompatLLM(base_url="https://api.deepseek.com/v1", api_key="...", model="deepseek-chat")
for piece in llm.stream([{"role": "user", "content": "写一段"}]):
    print(piece, end="", flush=True)      # 逐字到达
```

- 请求体带 `stream: true`，`Accept: text/event-stream`
- **首块到达前**失败可重试；**已经开始输出**后再失败直接抛 `LLMError`（不重放，避免重复内容），
  错误原文在 `llm.last_error`
- 服务端只给 `tool_calls` 不给 `content` 时，流结束后把增量拼好的 arguments 归一成
  `{"tool": ..., "args": {...}}` 文本块，`AgentLoop` 照旧解析执行
- `JEPA_LLM_STREAM=1` 或 `OpenAICompatLLM(stream=True)` 让 `__call__` 也走流式通道

`AgentLoop` 直接支持流式，边生成边消费：

```python
loop = AgentLoop(llm_fn=llm, autoguard=AutoGuard(budget=8),
                 stream=True, on_delta=lambda s: print(s, end="", flush=True))
out = loop.run(messages, goal="编写年度总结")
print(out["streamed"])       # True
```

`AutoGuard.wrap(llm)` 包装后的函数同样带 `.stream`，守卫照旧在每轮调用前生效。

### 2. 稳定前缀：只压尾部，不动头部

坍缩干预原本会按相关性重排整段上下文——几何上更健康，但每轮请求的前缀都变了，
**前缀缓存全部失效**，长会话要重算 prompt。

`prefix_stable=True` 改成「头部原样保留、只压尾部」：

```python
ag = AutoGuard(budget=4, prefix_stable=True)      # 也可 stable_head=3 显式指定
proj, report = ag.prepare(messages)
report.prefix_kept        # 投影开头与原始 messages 逐字节一致的条数
```

- 切点 `cut`：显式 `stable_head`，或自动取「开头累计 token ≤ 总量 40%」且「≤ 预算一半」
  （给相关性选择留尾部名额，避免投影退化成只剩头部）
- 投影 = `messages[:cut]` 原样 + `cut` 之后按选择优先级取出的条目（还原原始顺序）
- 于是下一轮请求的前缀至少前 `cut` 条命中缓存；未开启时 `prefix_kept` 恒为 0

同一份坍缩上下文（13 条，397 token）实测：

| 模式 | 投影 | prefix_kept | token |
|---|---|---|---|
| 默认 | 4 条（全按相关性挑） | 0 | 397 → 94 |
| `prefix_stable` | system + 1 条头部 + 2 条相关尾部 | 2 | 397 → 94 |

投影内容不同但压缩率相同，差别在于**头部是否还能命中前缀缓存**。

CLI：`jepa-ctx agent --prefix-stable --messages msgs.json`；MCP：`jepa_context_guard` /
`jepa_context_agent` 的 `prefix_stable` 参数。

## 与 WorkBuddy 内置上下文管理的关系

WorkBuddy 自带的是**容量/持久化**视角：右下角灰圈按 token 显示上下文用量明细（系统提示词 / 工具与子智能体 / 对话消息 / 连接器与技能）、`/compact` 模型摘要、Max 模式不压缩、三层记忆（云端画像 + 用户级 MEMORY.md + 工作空间日志）。jepa-context 补的是**信息几何**视角：不数 token，而是判断当前上下文还能不能覆盖任务需求。

| 维度 | WorkBuddy 内置 | jepa-context |
|---|---|---|
| 度量 | token 用量、占比、分项明细 | 有效秩 erank、需求 q、供给 k、σ=k−q、近重复率、各向同性 iso |
| 何时干预 | 窗口快满 / 用户发 `/compact` | `k < q`（供给不足以覆盖需求）时 |
| 压缩方式 | LLM 摘要，有损，可能弱化约束 | 选择式：目标相关 + 边际新意，跳过近重复；pinned 永不裁剪 |
| 健康上下文 | 仍可被压缩 | 不动（no-op） |
| 可解释性 | 用量数字 | 确定性数值 + 每项 intent score |
| 成本 | 摘要要一次模型调用 | 零模型调用、纯本地、确定性 |

**优势**
1. 早于 token 上限发现「上下文腐烂」：Agent 开始遗漏要求时，token 可能只用了 30%，但 erank 已塌、近重复率已高。
2. 区分「太多」和「不够」：`k<q` 且供给低 → 该加来源；`k<q` 但重复高 → 该去重；`k≥q` → 别乱压。
3. 压缩不丢约束：`pinned` 项和需求面覆盖保障在打包时显式保护，弥补 `/compact` 摘要弱化细节的问题。
4. 可审计、可回归：每次诊断是结构化 JSON，能写测试、能对比前后。

**本轮已迭代（对齐 WorkBuddy）**
- `tokens.py` + `pack(max_tokens=...)`：token 估算口径对齐用量灰圈，`PackResult` 增加 `tokens_before/after`。
- `role_report()`：按 role（memory.project / memory.daily / retrieved / system…）给出 token、近重复率、erank 贡献，对应灰圈的分项明细。
- `workbuddy.py`：读取 `{workspace}/.workbuddy-ai/memory/` 的 `MEMORY.md` 与 `YYYY-MM-DD.md`；`compression_risk()` 模拟 `/compact` 后哪些需求面会失覆盖；`make_checkpoint()` / `write_checkpoint()` 生成 `CHECKPOINT.md`（对应官方「压缩前先落盘检查点」建议）。
- CLI：`python -m jepa_ctx.cli memory --workspace <dir> --goal "..." [--checkpoint] [--risk]`。

**本轮已迭代（性能 + 自动化，iteration 4）**
- 低秩 Gram 快速路径：`n <= d` 时用 `X Xᵀ` 的 n×n 分解替代 d×d 协方差分解，`effective_rank` 实测 **24× 加速**（195ms → 8ms / 20 条）；整套测试 28.2s → 0.84s。
- 嵌入缓存 + 可插拔嵌入后端：`embed()` 按 `(d, text)` 缓存；`set_embedder(fn)` 可注入语义嵌入模型（不传则用确定性特征哈希）。
- 更细的需求面抽取：`extract_aspects()`（按冒号/长句逗号/序列连接词切）、`aspects_from_messages(messages, last_n=1)` 从多轮对话取最近 user 指令为需求面，system/assistant 不参与；`set_goal(goal, aspects=...)` 支持显式需求面。
- 抽取式合并：`merge_cluster_texts()` 把近重复簇里互不重复的句子拼成一条更完整的上下文，`compact(keep, merge=True)` 启用。
- `ContextGuard`：挂在每轮模型调用前的自动守卫（健康不动、坍缩才 pack、system 始终 pinned）；已作为 `jepa_context_guard` MCP 工具暴露；示例 `examples/guard_demo.py`。

**本轮已迭代（语义理解 + 摘要，iteration 5）**
- 语义嵌入层 `embedders.py`：
  - `normalize_synonyms()` 中英技术同义归一（支付/付款/结算、超时/延迟/timeout、回滚/回退/rollback、订单/orders…），长词优先避免 `orders` 被 `order` 截断。
  - `CorpusSemanticEmbedder`：语料内 LSA-lite——按句/分句建词-词共现矩阵 → 词向量扩散 → 哈希投影到 d 维；同义改写共享共现邻居，余弦从 hash 的 0.06/0.23/−0.29 提升到 0.48/0.85/0.78；OOV 文本回退特征哈希。
  - `OpenAICompatEmbedder` + `resolve_embedder("hash|semantic|env")`：`JEPA_EMBED_API_BASE/KEY/MODEL` 配置后接任意 OpenAI 兼容 `/embeddings` 端点（urllib，零依赖）。
  - `JepaContextManager(semantic=True)` / MCP `semantic: true` / CLI `--semantic` 启用；`ContextGuard(semantic=True)` 同样支持。
- 摘要层 `summarize.py`：
  - `extractive_summary()`：句子切分 → 近重复去重 → TextRank 中心性 + 需求面相关度打分 → MMR 去冗余选句 → token 上限裁剪；实测 528 token 压到 76 token 仍保留三条关键事实。
  - `set_summarizer(fn)` 注入任意 LLM 摘要器；`OpenAICompatSummarizer` + `JEPA_LLM_API_BASE/KEY/MODEL` 自动启用 `/chat/completions` 摘要，调用失败自动回退抽取式。
  - `JepaContextManager.summarize(max_tokens, goal)`：非 pinned 项压成一条 `role="summary"` 条目，pinned（system 硬约束）原样保留；MCP `jepa_context_summarize` + CLI `summarize` 子命令。
- 修复语义模式下的坍缩灵敏度：共现矩阵改为按句/分句切分统计，避免同一段目标文本里多个需求面互相污染导致 `q_exc` 被低估（semantic guard 从 σ=+1.81 不干预恢复为 σ=−0.71 正确干预）。

**本轮已迭代（长任务能力，通用办公，iteration 6）**
- `taskstore.py`：任务数据落盘 `.jepa-ctx/<task_id>/`（`task.json`、`items.jsonl`、`requirements.jsonl`、`outline.json`、`facts.jsonl`、`kb.jsonl`、`decisions.jsonl`、`checkpoints/*.json`），全部临时文件 + `os.replace` 原子写；`TaskStore` 支持任务列表、检查点保存/恢复/列举。
- `ledger.py`：通用要求台账 `RequirementLedger`，类型 `must / input / criterion / format / content`（兼容旧别名 mandatory/qualification/scoring/deliverable）；规则分类 + 分值权重抽取；`must` 自动 pinned；`coverage()` 逐条找证据项并输出覆盖明细、汇总、CSV 导出。
- `outline.py`：文档结构 `OutlinePlan`，支持 `#` 标题 / `第X章` / `1.1` 大纲解析、父子树、要求归属、按权重分配 token 预算、章节写作目标生成。
- `facts.py`：事实台账 `FactLedger`，规则抽取金额/工期/日期/键值对，数值归一（120万元 = 1200000元、3个月 = 90天、日期多格式），`conflicts()` 检测同实体同属性不同值，`resolve_conflict()` 人工裁定，`propagate()` 把非规范值替换为规范值。
- `kb.py`：素材知识库 `KnowledgeBase`，标题感知分块（修复 `2024 年` 被误判为编号标题的问题）、BM25 + 语义混合检索、命名空间隔离、近重复结果折叠。
- `longtask.py`：`LongTaskContext` 编排器——任务打开/保存/恢复、共享事实与章节隔离的 `pack_section()`、可逆摘要 `summarize()`/`expand()`（摘要项记录 `source_ids`，有损操作前自动检查点）、`review()` 覆盖闸门（硬性约束 100% + 验收标准覆盖率 + 事实冲突 + 可执行缺口提示）。
- MCP 新增 8 个工具：`task / requirement / outline / section_pack / expand / fact / review / kb`（共 16 个）；CLI 新增 `task` 子命令（20 个 action）。
- 规模优化：`_near_dup_stats` 小集合精确、大集合向量分组 + 确定性抽样估计；`diagnose` 复用 H/Z 特征分解；协方差改按列 C 级 `map-sum`；`dot` 用 `operator.mul`；语义嵌入器按语料哈希缓存拟合结果。2000 项 `diagnose` 约 0.9–1.3s、`pack` 约 2.3–3.7s（优化前 10.6s / 12.4s）。
- 基准：`benchmarks/office_longtask.py`（通用办公：年度总结/工作计划）与 `benchmarks/bid_longtask.py`（标书场景预设），合成 80 条要求 + 噪声/重复块 + 3 处事实冲突，实测硬性约束保留 100%、要求覆盖 100%、token 压缩 93%+、冲突检出 100%、摘要还原 100%、审阅通过。

**本轮已迭代（自动守卫接入调用链，iteration 7）**
- `autoguard.py`：`AutoGuard` 把 `ContextGuard` 包装成可挂进调用链的守卫——`wrap(llm_fn)` 返回同签名函数（每轮调用前自动 prepare）、`call()` 一步返回 `(投影, 报告, 响应)`、`bind_long_task()` 把 `must` 硬性约束与目标注入为 pinned、`stats()` 给累计干预统计（调用数/干预数/率/省 token/丢弃项）。
- **无损投影语义**：prepare 只把"这一轮模型实际看到的 messages"做重排，调用方持有的真实轨迹不做破坏性修改；system 硬约束始终保留；消息数不高于预算时即使几何坍缩也不裁剪（修复单条消息误干预）。
- `AgentLoop`：最小可运行 Agent 循环——每轮先守卫再调 LLM，工具调用支持嵌套 JSON（`{"tool","args"}` 代码块/行内，括号配平解析），工具异常回传模型不中断，可插拔 `parse_tool_call`；`trace` 逐轮记录干预与工具结果。
- `kb.py`：新增 `set_embed_fn()` / `clear_vec_cache()`（切换 embedding 后端自动失效向量缓存，避免新旧向量混算）；`parse_document()` / `ingest_file()` 支持 txt/md/csv/jsonl/json 内置解析，pdf 走 pypdf/PyPDF2、docx 走 python-docx（可选依赖，缺失时报明确错误）；`LongTaskContext.ingest_file()` / `set_embed_fn()` 透传。
- MCP `jepa_context_guard` 增加 `task_id` 长任务桥接；新增 `jepa_context_agent`（按 session_id 进程内保留干预历史，跨轮统计累积）；CLI 新增 `agent` 子命令与 task 的 `kb-ingest-file` action。
- 实测：单条消息无误干预、13→4 消息坍缩保 system、嵌套 JSON 工具调用两轮闭环、切后端缓存自动失效、agent 跨轮 calls 1→2 统计累积；集成验证 25/25 通过。

**本轮已迭代（要求拆点 + 逐点举证，iteration 8，v0.4.1）**
- `ledger.py` 新增 `CheckItem` 与 `split_requirement()`：把一条要求零依赖拆成原子检点——枚举列表（覆盖市场、产品、团队 → 三点）、数值约束（不少于5000字 / 准确率100% / 至少3张 / A4）、并列分句（含"与/和"复合要点再细拆）；罚则分句（否则/违者/逾期…）不计入举证。
- `RequirementLedger.coverage_detailed()`：每个检点独立举证——enum/numeric 用字面锚点（含数值归一：1.2亿 = 120000000），clause/keyword 用混合相似度；要求状态由检点覆盖比例聚合（全过 covered、部分 partial、全缺 missing）。
- `LongTaskContext.coverage(detailed=True)` / `review(detailed=True)`：缺口清单从"这条要求没覆盖"升级为"缺哪个检点、证据在哪、补写哪句话"（`checklist` + `suggest` + `points_total/covered`）；`detailed=False` 退回整体相似度判定。
- MCP `jepa_context_requirement.coverage` 与 `jepa_context_review` 透传 `detailed`；CLI `task coverage/review` 加 `--no-detailed` 开关。
- 真实任务实测（`examples/real_task_run.py`）：审阅闸门从笼统的"格式要求未确认"变成逐点报告——"利润数据"检点缺失并给出证据缺口、"准确率100%"检点缺失、"不少于5000字/至少3张/A4"逐点列出，`suggest` 直接给出补写要点。

**本轮已迭代（LLM 后端适配器，iteration 9，v0.5.0）**
- 新增 `llm_client.py`：`OpenAICompatLLM` 把 OpenAI 兼容 `/chat/completions` 适配成 `llm_fn(messages) -> str`——messages 原样透传（AutoGuard 投影在此生效）、system_prompt 自动前置、指数退避重试、`response_format=json_object` 开关、`LLMError` 明确错误；`env_llm()` 读 `JEPA_LLM_API_BASE/KEY/MODEL/TIMEOUT/MAX_TOKENS/RETRIES/FORCE_JSON`（未配置返回 None）；`scripted_llm()` 供离线测试。
- `AgentLoop(llm_fn=None)` 自动解析环境变量驱动真实模型；未配置且无 llm_fn 时报清晰错误。一行接入：`AgentLoop(tools={...}, max_steps=8)`。
- 测试用本地 HTTP 假服务器验证请求格式（路径/鉴权头/model/messages 透传/max_tokens）、system 注入、500 重试后成功、重试耗尽抛错、force_json、env 配置解析、AgentLoop 端到端（模型返回 JSON 工具调用 → 执行 → 收尾）。

**本轮已迭代（来源分桶增量更新，iteration 10，v0.5.1）**
- `manager.py` 新增逐文本向量缓存：`_make_cached_embed(fn)` 按 text 的 md5 指纹缓存向量，diagnose/pack 共享同一缓存——多轮对话里 system prompt、重复消息零重算；嵌入函数身份变化（semantic 语料拟合重建）时整体失效，避免新旧向量混算；`clear_vec_cache()` 手动清理。
- 实测：semantic 模式重复 diagnose 提速约 23%（130ms→101ms，30 项）；pack 直接命中 diagnose 已缓存的向量；缓存不改变坍缩判定结果（同一输入两次 diagnose 的 q/k/collapsed 一致）。
- 缓存正确性由测试固化：重复 diagnose 缓存不增长、pack 复用诊断缓存、清空后重建、semantic 重拟合失效、结果一致性。

**本轮已迭代（原生 function-calling 协议，iteration 11，v0.6.0）**
- `llm_client.py`：`OpenAICompatLLM` 把服务端结构化 `tool_calls` 归一成 JSON 文本约定——单工具扁平为 `{"tool": name, "args": {...}}`，多工具输出数组 `[{"tool":..., "args":...}, ...]`；AgentLoop 零改动即可执行。
- `autoguard.py`：`AgentLoop.parse_tool_calls()` 同时支持代码块与行内数组（`_balanced_json_arrays` 括号配平），批量工具调用一轮内逐条执行、结果以列表回喂；`parse_tool_call` 可插拔单对象解析器自动包装成列表。
- 实测：方案编制真实链路（`examples/proposal_task_run.py`）跑通——要求抽取 5 条、大纲 7 章、KB 检索近重复折叠、章节打包、事实冲突检出（380万 vs 420万）、守卫跨轮统计、审阅闸门逐点报告（criterion 0/4、format 部分、content 缺 PDF/Excel）。
- 踩坑：行内数组（`并行调用：[...]`）不在代码块内 → `_JSON_BLOCK` 正则漏检 → 新增 `_balanced_json_arrays` 括号配平扫描。

**本轮已迭代（超短文本字符 n-gram 回退，iteration 12，v0.6.1）**
- `embedders.py`：`CorpusSemanticEmbedder` 新增字符 n-gram 层——语料按 2-4 字滑窗（中文字符 + 英文/数字连续段）构建独立共现矩阵（词表限 600 控内存）；`transform()` 词级命中 < 2（超短/OOV 文本）时回退字符层，仍优于纯哈希；全 OOV 才回退纯哈希。
- 实测：超短文本（"索引"、"ETL"）不再退化为纯哈希向量，而是获得字符级结构信号；同主题句子余弦 0.962 vs 异主题 −0.054，区分度好；同义改写（"查询性能通过缓存提升" vs "检索速度依靠缓存加速"）余弦 > 0.3。
- `_char_ngrams()` 纯函数可独立测试：中文按字滑窗、英文数字连续段按字符、跳过空白标点。

**本轮已迭代（真实 PDF/Word 语料批量入库验证，iteration 13，v0.7.0）**
- 安装可选依赖 `pypdf` + `python-docx` + `fpdf2`，用 fpdf2 + 微软雅黑生成真实中文 PDF，用 python-docx 生成含表格的 DOCX。
- `parse_document()` 实测：PDF 解析 317 字符（含"现状"/"微服务"/"数据流"），DOCX 解析 355 字符（含表格 ERP/MES/OA）。
- `ingest_file()` 实测：PDF 6 块、DOCX 6 块入 KB，检索"数据孤岛与报表T+3"命中 0.765、"微服务架构与数据流"命中 0.837。
- 审阅闸门实测：文档作为证据项后，检点从 0/17 提升到 9/17，criterion 覆盖 1.0，缺口逐点报告（"不得遗漏任何在用系统""量化指标""不少于8000字"）。
- `examples/real_doc_ingest.py` 完整链路演示：生成→解析→入库→检索→审阅→事实冲突。

**本轮已迭代（增量诊断，iteration 14，v0.7.1）**
- `manager.py` 新增诊断指纹缓存：对 item 文本集合 + goal + aspects 的组合做 md5 指纹，集合未变则跳过整个几何计算（特征分解/覆盖度/近重复统计），直接返回缓存的 `Geometry` 对象。
- item 变更（add/remove/clear/restore/compact/set_goal/set_aspects）时指纹自动失效，强制重算；`clear_vec_cache()` 同时失效诊断指纹。
- 实测：热 diagnose 从 ~111ms 降到 **0.1ms**（600 倍提速，30 项语料）；semantic 模式同样获益；缓存不改变结果（同一状态两次 diagnose 的 q/k/collapsed 完全一致）。
- 正确性由测试固化：热缓存返回同一对象、变更后重算、set_goal/clear/clear_vec_cache 失效、结果一致性、热缓存至少快 10 倍。

**仍待迭代**
- 外部嵌入缓存持久化（跨进程复用语义嵌入拟合结果）；原生 function-calling 的多轮工具编排策略优化。

## 测试

```bash
python -m unittest discover -s tests -v
```

213 项测试：核心库 7 + MCP 11 + WorkBuddy 适配与 token 9 + 迭代 4 十项 + 迭代 5 十二项 + 迭代 6 十八项 + 迭代 7 十四项 + 迭代 8 十二项 + 迭代 9 十项 + 迭代 10 六项 + 迭代 11 五项 + 迭代 12 六项 + 迭代 13 五项 + 迭代 14 八项 + 迭代 15 二十四项（审计服务判定/回滚定位/HTTP 契约/并发/枚举量词清洗/CLI）+ 迭代 16 三十三项（压前留一测试/风险分级/收益代价/四种裁决/HTTP /plan /verify/MCP/CLI）+ 迭代 17 十七项（SSE 流式通道/增量 tool_calls 归一/首块前重试/流中断不重放/AgentLoop 流式与 on_delta/wrap 的 .stream 透传/稳定前缀 prefix_kept/显式 stable_head/跨轮前缀一致/MCP prefix_stable）+ 迭代 18 六项（CLI `--items -` 读 stdin/与文件模式结果一致/空 stdin 优雅返回）。覆盖要求拆点枚举/数值/分句、罚则过滤、逐点举证与聚合、审阅逐点建议、detailed 开关、LLM 适配器请求格式/重试/env 解析/原生工具调用、AgentLoop 端到端直驱与批量执行、AutoGuard 健康放行/坍缩干预/无损投影/长任务桥接、知识库缓存失效与文档解析、增量诊断、持久化/检查点、要求台账与覆盖、文档结构与预算、章节打包隔离、可逆摘要、事实归一与冲突、知识库分块检索折叠、审阅闸门、大集合性能与语义缓存、长任务 CLI、MCP 长任务全链路。

## 实现细节

- 嵌入：确定性 FNV-1a 特征哈希（中英混排，unigram + bigram），sublinear tf + L2 归一化，无模型下载。
- 特征分解：自实现循环 Jacobi（cyclic Jacobi），收敛判据为全体非对角元平方和 ≤ 1e-11。
- 有效秩：`erank = exp(−Σ p_i log p_i)`，`p_i = λ_i / Σλ_i`。数值上严格满足 `erank ≤ min(n, d)`。
- 相关度：`0.6 × 语义余弦 + 0.4 × 字面包含度`，避免长中文句的特异词被通用套话稀释。
- `pack()` 贪心选择时跳过与已选项余弦 ≥ 0.92 的近重复项，剩余全为近重复时停止，不用套话灌满预算。
- `guarded=True` 时做小幅局部换入修复（最多 4 次），对应 INTACT 的 Guarded 局部验证思路。
- 长任务持久化：`TaskStore` 原子写 + append-only 决策日志；检查点保存完整快照（items/要求/结构/事实/知识库/meta），恢复后 `_seq` 同步避免 id 冲突。
- 近重复统计：n ≤ 180 精确；n > 180 先按量化向量分组（同组内 C(c,2) 必为近重复），代表数 ≤ 400 精确，超过则确定性均匀抽样 400 个代表估计跨组比例，避免 2000 项 200 万次余弦。
- 可逆摘要：`LongTaskContext.summarize()` 把原条目移入归档（`meta.archived=True` 落盘），摘要项 `meta.source_ids` 指向原条目；`expand()` 按原顺序还原并移除摘要。
