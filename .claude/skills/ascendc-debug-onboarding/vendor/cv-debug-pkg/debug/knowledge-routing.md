# 知识读取路由矩阵

知识读取路由限制了每个策略可以读取的内容范围。持久知识库位于 `references/cv_fusion/knowledge/` 下。

本文件是上下文预算的控制面板。随着知识库不断增长，调试器不得因知识存在就无限加载，必须严格遵守本文件规定的读取上限。

## 知识层级

| 层级 | 位置 | 用途 | 运行时读取规则 |
| --- | --- | --- | --- |
| L0 | `references/cv_fusion/knowledge/playbooks/ascendc.md` | 稳定的高层决策与红线约束 | 每次调试读取一次；保持简洁。 |
| L1 | `references/cv_fusion/knowledge/index/ascendc_index.md` | error pattern cluster 与 AC pattern 路由元数据 | 每次调试读取一次；仅用作索引，不替代 pattern 正文。 |
| L2 | `references/cv_fusion/knowledge/patterns/ascendc/*.md` | 可复用的具体模式 | 默认最多读取 5 个文件；有记录原因时可扩展到 8 个。 |
| L3 | `references/cv_fusion/knowledge/reports/` 和 `events/` | 审计/归档证据 | 正常调试中不得读取，仅由知识库维护者使用。 |
| 策略层 | `references/cv_fusion/debug/*.md` | 调试动作规范 | 读取基础文档集和恰好一个所选策略文档。 |

若 L0 或 L1 变得过大，修复方式是压缩知识库，而不是让调试器以不确定方式少读内容。

## 必读基础集

每次调试会话必须读取：

1. `references/cv_fusion/knowledge/playbooks/ascendc.md`
2. `references/cv_fusion/knowledge/index/ascendc_index.md`
3. `references/cv_fusion/debug/failure-classifier.md`
4. `references/cv_fusion/debug/debug-state-schema.md`
5. `references/cv_fusion/debug/knowledge-routing.md`
6. `references/cv_fusion/debug/debug-target-contract.md`

分阶段约束：classifier stage 先按 `failure-classifier.md` 读取最小 failure evidence 并选 strategy；L0/L1 在 strategy 进入前读取，用于后续知识路由，不用于替代初始 failure classification。

将以上读取情况记录在 `knowledge_usage` 中：

```json
{
  "read_playbook": true,
  "read_index": true,
  "error_pattern_cluster": null,
  "candidate_patterns": [],
  "patterns_read": [],
  "used_patterns": [],
  "rejected_patterns": []
}
```

## 策略读取规范

| strategy | 必读 | 条件读取 |
| --- | --- | --- |
| `contract_fix` | `references/cv_fusion/debug/compile-build-debugger.md` | precheck 命令行为不明确时，读取 `references/dsl-to-ascendc/AscendCVerification.md` |
| `compile_build_debug` | `references/cv_fusion/debug/compile-build-debugger.md` | 从 `ascendc_index.md` 的编译/构建或运行错误章节匹配最多 5 个模式；有记录原因时可扩展到 8 个；API 签名不明确时使用 `ascendc-dev-knowledge` skill |
| `execution_debug` | `references/cv_fusion/debug/execution-debugger.md` | `execution_subtype=timeout_hang` 时先读本包内 `references/cv_fusion/debug/cases/timeout/README.md`，再读取最匹配的 1 个 case，证据不足时最多 2 个；有同步语义疑问时使用 `ascendc-sync` skill；最多 5 个匹配模式，可扩展到 8 个 |
| `precision_debug` | `references/cv_fusion/debug/precision-debugger.md` | 轻量检查后需要 DumpTensor 证据时，先用 `operator_topology_hint` 或已 refine 的 topology 读取本包内 `references/cv_fusion/debug/dump-tensor-workflow.md` 的对应章节；DumpTensor API 用法参考 `references/cv_fusion/debug/dumptensor-api.md`；最多 5 个精度模式，可扩展到 8 个 |

**说明（删除并入）**：原独立 skill `ascendc-cv-dumptensor` 和 `ascendc-cv-timeout-watchdog` 已删除，相关内容已下沉至本包内文件（见上表条件读取列）。`ascendc-sync` 和 `ascendc-dev-knowledge` 仍是独立通用 skill，按 skill 名正常调用。

## 知识路由矩阵

使用下表选择 `ascendc_index.md` 中的 error pattern cluster，再从 cluster 里选择 L2 模式文件。只选取与当前证据最高度匹配的行。

| failure_class | subtype/refined topology | 主要信号 | 优先 cluster | L2 最大读取数 |
| --- | --- | --- | --- | --- |
| `compile_build` | custom symbol/import | 未定义引用、import 失败、launch 符号缺失、自定义名称不匹配 | `compile_build / api_or_contract` | 5 |
| `compile_build` | API/type/template | 编译器指向 API、类型、模板或缺少 include | `compile_build / api_or_contract` | 5 |
| `execution` | `timeout_hang` / crosscore | TIMEOUT、无输出、死锁、507014，且命中 `CrossCoreSetFlag/CrossCoreWaitFlag`、MIX AIC/AIV、1C2V collective | `execution / timeout_hang / crosscore_collective` | 5，timeout/hang 案例另从本包 `cases/timeout/` 索引定点读取 |
| `execution` | `timeout_hang` / incore | TIMEOUT、无输出、死锁、507014，且命中 `SetFlag/WaitFlag/FetchEventID/AllocEventID` 密集或 HardEvent 不匹配 | `execution / timeout_hang / incore_sync_eventid` | 5 |
| `execution` | `runtime_error` / memory | AI Core Error、非法地址、illegal read/write、OOB、misaligned、multi-core overwrite、dirty data | `execution / runtime_error / memory_access` | 5 |
| `execution` | `runtime_error` / crash | coredump、`.dumpi`、`err_pc`、`pc_start`、plog/atrace 指向崩溃指令 | `execution / runtime_error / crash_coredump` | 5 |
| `execution` | `runtime_error` / other | 其他 507xxx、launch 后快速异常但缺少内存/coredump 证据 | 按 runtime signal 匹配 index；无明确 cluster 时不读取 L2 pattern，先收集直接证据 | 5 |
| `precision` | `type-A-vector` | 纯向量不一致，activation/quant/dequant 输出错误 | `precision / dtype_rounding_precision_wall`、`pipeline_stale_read`、`ub_layout_buffer_corruption` | 5 |
| `precision` | `type-B-cube-vector` | Cube 输出、Vector 后处理、尾块、dtype、workspace C→V | `precision / data_copy_alignment`、`cube_tiling_fractal_contract`、`pipeline_stale_read`、`dtype_rounding_precision_wall` | 5 |
| `precision` | `type-C-multistage` | 两段以上 C/V stage，V→C→V dynamic quant、C→V→C、C→V→C→V、workspace handoff loop，或动态 routing/scatter/gather/atomic add/collision writeback 等类似算子 | `precision / pipeline_stale_read`、`logical_boundary_tail_padding`、`atomic_or_dynamic_scatter`、`execution / timeout_hang / crosscore_collective` | 5 |

`precision` 路由可以先使用 `operator_topology_hint`。若 hint 为 `unknown`，或轻量检查/相关 kernel 证据推翻 hint，必须先 refine topology，再选择 cluster。

## 排序规则

当匹配的模式超过允许数量时，按以下优先级排序：

1. `failure_class` 精确匹配。
2. subtype/refined topology 精确匹配。
3. 与验证输出或 DumpTensor 观测的信号精确匹配。
4. 状态为 `已采纳` 的模式优先于 `候选`。
5. 更具体的模式优先于宽泛的 playbook 级建议。
6. 当前任务中已成功使用过的模式优先于新模式。

默认读取排序后前 5 个匹配模式。若前 5 个无法解释失败原因且问题仍未解决，本轮迭代内最多可扩展至 8 个模式文件，但**必须将扩展原因（缺失的证据信号）记录到 `debug_state.json` 的 `iterations[].knowledge_read_summary` 字段**。

单次迭代内不得读取超过 8 个模式文件。若 8 个模式仍无法解释失败原因，记录"索引无充分匹配"，继续转向直接证据收集。

## 模式读取上限流程

每次 FAIL/TIMEOUT 验证结果后：

1. 先写入本次验证事件。
2. 使用 `ascendc_index.md` 先选取 error pattern cluster，再选取候选模式路径。
3. 本轮迭代默认最多读取 5 个模式文件。
4. 若前 5 个不足以解释失败，仅在**将扩展原因写入 `debug_state.json`** 后，才可额外读取最多 3 个模式文件。
5. 若索引无匹配条目，不得扫描整个 `references/cv_fusion/knowledge/patterns/` 目录。

## 上下文预算

每次调试迭代：

- 基础读取：L0 + L1 + 分类器/schema/路由文档。
- 适配器读取：`debug-target-contract.md` 及主 agent 派发或 `debug_target.json` 中的当前目标字段。
- 策略读取：恰好一个所选策略文档。
- 模式读取：默认最多 5 个 L2 模式文件；记录扩展原因后最多 8 个。
- 包内资料读取（替代原独立 skill）：
  - `references/cv_fusion/debug/dump-tensor-workflow.md`：仅用于 `precision_debug` 且轻量检查需要 DumpTensor 证据时；按 topology 读取对应章节。
  - `references/cv_fusion/debug/dumptensor-api.md`：仅用于 `precision_debug` 且需要 DumpTensor API 具体调用方式时。
  - `references/cv_fusion/debug/cases/timeout/README.md`：仅用于 `execution_debug` 且 `execution_subtype=timeout_hang` 时。
  - `references/cv_fusion/debug/cases/timeout/*.md`：先读 timeout README 后，只读取最匹配的 1 个 case；证据不足时最多 2 个，并记录扩展原因。
  - `ascendc-sync` skill（独立通用 skill）：仅当所选策略存在具体同步证据时。
  - `ascendc-dev-knowledge` skill（独立通用 skill）：仅当需要 API 签名确认时。
  - `ascendc-debug-memcheck` / `ascendc-fault-injection` / coredump disassemble 类外部工具：仅在用户明确允许、且 execution/precision 策略已记录原因时作为 heavy evidence；默认不调用。
- 历史任务读取：默认零次。仅当所选策略明确需要可比实现时读取，并记录 `reference_read`。

读取任何模式后，将一两句摘要笔记写入 `debug_state.json` 的 `iterations[].knowledge_read_summary`。不得将完整模式文本粘贴进 `debug_state.json`。

## 知识库增长规则

当索引某一章节条目过多时，不得以突破 8 个模式硬上限来补偿。应由知识库维护者在未来拆分索引，按如下路由键归类：

- `compile_build/custom_symbol`
- `compile_build/api_type`
- `execution/timeout_hang`
- `execution/runtime_error/memory_access`
- `execution/runtime_error/crash_coredump`
- `execution/runtime_error/other`
- `precision/type_A_vector`
- `precision/type_B_cube_vector`
- `precision/type_C_multistage`
- `precision/ub_layout`

运行时调试器消费当前索引；知识库维护者负责压缩与索引重构。

## 拒绝记录

当某个模式已读取但未使用时，在下一个验证事件中记录原因：

```json
"knowledge_usage": {
  "read_playbook": true,
  "read_index": true,
  "patterns_read": ["AC-028"],
  "used_patterns": [],
  "rejected_patterns": ["AC-028: desc=300 and desc=400 matched, so MTE2_V stale-read pattern did not apply"]
}
```

## 禁止读取项

正常调试策略不得读取：

- `scripts/` 源文件
- `utils/` 源文件
- `references/cv_fusion/knowledge/events/`
- 整个 `references/cv_fusion/knowledge/patterns/` 目录（不得扫描，只能按索引定点读取）
- 整个 `references/cv_fusion/debug/cases/` 目录（不得扫描，只能按 README 索引定点读取）
- 无关的 `references/cv_fusion/history_tasks/` 文件
