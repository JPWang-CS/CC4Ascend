<!-- 生成物：由 scripts/apply_patches.py 从 vendor/ + patches/overlay/ 重建。
     直接改本文件会被下次重跑静默抹掉——build/ 每次都是 rmtree 后全量重建。
     要改就改 vendor/ 原文、patches/overlay/ 整文件替换，或 apply_patches.py 的变换规则。 -->
# AscendC Playbook

本文件是 L0 方法论和全局红线。它只回答“如何调试”和“什么不能做”，不承载具体 bug 知识索引。

具体 bug 知识的入口是 `knowledge/index/ascendc_index.md`；正文在 `knowledge/patterns/ascendc/*.md`。

## 使用协议

1. 启动 AscendC debug 时读取本文件和 `knowledge/index/ascendc_index.md`。
2. 禁止启动时全文读取 `knowledge/patterns/`。
3. 禁止读取 `knowledge/events/`。
4. 每次验证失败后，先按 `failure_class / subtype / topology / signals` 查询 index，再读取匹配的 pattern 正文。
5. pattern 读取上限由 `debug/knowledge-routing.md` 控制。
6. 必须把读取、采用、拒绝或不适用的知识记录到 `${TASK_ROOT}/validation_events.jsonl` 或 `${TASK_ROOT}/debug_state.json` 的 `knowledge_usage` / `knowledge_read_summary` 字段。

## 调试纪律

- 先分类，再形成 1-3 个假设；不要边猜边改。
- 每个假设必须写明 expected observation。
- 每次代码编辑前，先更新 `${TASK_ROOT}/debug_state.json.iterations[]`。
- 每次 validation 后，先记录结果和 interpretation，再决定是否继续读取知识或修改代码。
- 若验证反证假设，立即撤销、回到上一个稳定点，或把假设写入 `abandoned_hypotheses`；禁止在坏假设上继续叠补丁。
- 轻量检查不能解释 precision mismatch 时，才进入 DumpTensor 证据收集。
- 命令未能返回时禁止插 DumpTensor，先切到 execution timeout/hang 路径。
- full-suite/persistent timeout 先做 matched-factorial 隔离：分别固定 shape、tasks-per-core 与 K-panel/prefetch depth，只让一个因素跨过返回/挂起边界；单个大 shape 或单 task 结果不能直接归因于全局 CrossCore 死锁。

## Failure Redirect Guards

这些 guard 只用于防止走错 strategy，不是 bug pattern 索引：

| Signal | Route | Rule |
| --- | --- | --- |
| compile/build/link/import/custom symbol 失败 | `compile_build_debug` | 禁止 DumpTensor。 |
| TIMEOUT、507014、hang、长时间无输出 | `execution_debug` / `timeout_hang` | 先记录 `timeout_context.md`，查同步、queue、loop bound、早退分支和 workspace handoff。 |
| runtime/AI Core/invalid address 且命令返回 | `execution_debug` / `runtime_error` | 先查 launch contract、地址、tiling、workspace 和边界。 |
| case-level numerical mismatch | `precision_debug` | 先核 proto/validator，再按 index 选择 precision pattern。 |
| correctness PASS，仅 performance gate FAIL | `performance_out_of_scope` | 阶段四处理；不得把性能压力回灌成精度改动。 |
| 手写 debug PASS 但官方脚本 FAIL，且设备变量不同 | `validation/device_selection_drift` | 先按 AC-042 固定 `ASCEND_RT_VISIBLE_DEVICES` 复现，记录设备矩阵。 |

## Precision Shape Hints

这些是进入 `precision_debug` 后的高层现象提示，只用于帮助选择 `ascendc_index.md` 中的 error pattern cluster：

| Shape hint | Signals | First direction |
| --- | --- | --- |
| `broad_mismatch_or_row_pollution` | basic 大面积 mismatch、偶奇行污染、整块脏数据 | UB layout、DataCopy/DataCopyPad、row padding、stride、workspace 覆写。 |
| `basic_pass_all_fail` | basic PASS 但 general/all FAIL | tail、group 边界、动态 shape、非对齐 N/K/M、broadcast、dtype 分支、多 task 排空。 |
| `regression_after_edit` | 改动让 basic 回退 | 假设被反证，回退或弃用，不要继续叠补丁。 |
| `missing_epilogue_or_stale_input` | 输出像少加 bias/yRef/scale/activation，或消费旧值 | Vector 后处理输入、GM->UB 可见性、TBuf/TQue、pipeline dependency。 |
| `small_m_or_tail_pollution` | 小 M、tail 行/列污染，整齐 case 通过 | 逻辑边界 vs 物理块边界、guard padding、tail writeback、DataCopyPad 参数。 |
| `within_tolerance_or_validator_gap` | mismatch=0、max_abs 在 proto 容差内、near-zero max_rel 放大 | 先核 proto 和 validator，不为容差内 delta 改语义。 |
| `small_group_low_precision` | FP16 仅 `groupSize=1/2` 失败，上游一个 ULP 经近零方差被放大 | 对 exact failing group 逐 stage 找首个差异；区分独立统计语义与可观察 dtype 物化边界，证据不足时不加 shape 特化。 |

## Validator Guardrail

投入定位前先核 `${MECHANISM_DOC}` §2 五分钟摘要 的 `precision` / `threshold_rule`：

1. 找到失败输出对应的容差规则。
2. 手动按 proto 容差判断失败 case 是否真的超规格。
3. 若验证输出和 proto 明显矛盾，或疑似 validator 未支持某个 `threshold_rule`，记录疑点后停手上报。
4. 禁止为 validator bug 或 within-tolerance delta 改 kernel 语义。

调试器默认不得读取或 grep `utils/` 源码；若确需确认 validator 能力，必须由当前 strategy 明确允许。

## Validation Closure Guards

- 正式全量 receipt 若因 CPU golden 为 NaN/Inf 等 reference validity 问题给出 `INVALID_REFERENCE`，且 custom FAIL=0、runtime ERROR=0，则保留 ERROR 并 `stop_and_report`；不得修改 reference、case、阈值、evaluator 或 custom 数学语义来制造 PASS，也不得在正确性未接受时启动性能门。
- `WARNING_BASELINE_DIVERGENCE` 在 Custom-vs-Native NPU 通过、二者相对 CPU 同向偏离且验证器已接受时，保留 WARNING，不进入 precision debug；它不能覆盖同一全量动作中的 `INVALID_REFERENCE` 或其他 terminal ERROR。

## Measurement Guardrail

Stage4 性能优化前先证明测量对象可信：

1. 记录当前 custom `.so` 的 mtime 和 sha256。
2. 若正在调 tiling，保留临时 pybind debug hook 证明运行时常量等于源码。
3. profiler trace 必须按 filesystem mtime 选择最新 `*_ascend_pt` / `PROF_*` / `op_summary_*.csv`，不要按路径名排序。
4. full gate 只给总览；性能优化必须挑 2 到 4 个代表性慢 case 跑 targeted gate。
5. 若 gate 报告与 raw `op_summary_*.csv` 或 binary constants 矛盾，先查 AC-041，不要继续改 kernel。
6. 对预编译 reference kernel，可用 forwarding-only launch interceptor 观察 host argument payload，但只能作为诊断证据：必须原样转发调用、按目标安装包中的 schema 解码、记录 payload offset/length，并以标准 receipt 验证任何候选。
7. profiler/private payload 或按 case 捕获的 schedule 表不得成为生产实现合同。若公共 host tiler、cost model 或 cache API不能从公开 shape/dtype 合同稳定复现所选 key，禁止写 shape threshold/case table 或耦合私有 opaque ABI；候选未过 full correctness gate 时必须回滚，不能把 selected-key 命中沉淀为全局成功。

正确性复现也必须固定设备条件：

1. 官方脚本默认 device 与手写 debug 不一致时，先统一 `ASCEND_RT_VISIBLE_DEVICES`。
2. 若同一 case 只在某些设备 FAIL，按 AC-042 记录 0/1/2/3 设备矩阵。
3. kernel source 改动后必须 clean rebuild，或确认 custom `.so` 的 mtime/sha256 对应当前源码；`${VALIDATE_PRECHECK}` 直接导入已有 extension，不能证明已经重新编译。
4. device 条件未对齐前，不要调整 tolerance、reference 或 kernel 数学语义。

## Anti-Cheat Guardrail

禁止为通过验证而违反 CV fusion 约束：

- 不得把 matmul 移出 Cube，例如用 `at::matmul(torch_npu)` 代替 kernel 主计算。
- 不得把应使用 Cube 的 kernel 退化为纯 AIV。
- 不得在 `${INTERFACE_LAYER}`、pybind 或 kernel 中引入 torch/aclnn/host fallback 计算。
- 不得故意改变 `${TEST_SCRIPT}`、`${MECHANISM_DOC}` §2 或 reference 公式的数学语义。
- 被人工撤回或验证反证的策略不得沉淀为成功 pattern。

## Installed-source applicability guard

- 生成 object 中出现模板/符号只证明代码被链接或实例化，不证明当前 dtype、position、config 分支会执行。涉及同步资源、workspace 或架构差异时，必须核目标 CANN installed source 的编译期 guard。
- 替换同步后端前先核目标架构实现；例如 arch2201 的 AIC 侧 `IBSet/IBWait` 直接返回，不能承担 AIC↔AIV handshake。被 installed-source 反证的旧解释必须在 pattern/index 中显式撤回。

## Correctness vs Performance

正确性和性能是两条路径：

- correctness 必须由 accuracy validation 判定。
- performance 必须由阶段四和 profiler / performance gate 判定。
- correctness 未过时，不用性能理由改数学语义。
- correctness 已过但 performance fail 时，停止 precision debug，进入性能路径。
- 性能优化采用后必须回跑 correctness，防止退化。
- performance gate 的通用目标是 average duration-only speedup > 1.0；0.5x 只是 hard floor，不是合格目标。
