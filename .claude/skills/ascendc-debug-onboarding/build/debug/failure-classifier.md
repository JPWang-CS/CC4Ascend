<!-- 生成物：由 scripts/apply_patches.py 从 vendor/ + patches/overlay/ 重建。
     直接改本文件会被下次重跑静默抹掉——build/ 每次都是 rmtree 后全量重建。
     要改就改 vendor/ 原文、patches/overlay/ 整文件替换，或 apply_patches.py 的变换规则。 -->
# Failure Classifier

failure classifier 在读取 kernel code 前运行，负责选择第一个 debug strategy。它是入口分诊器，不是知识路由器，也不是修复器。

## 职责范围

classifier 只确定入口路由字段：

- `contract`
- `compile_build`
- `execution`
- `precision`
- `baseline_divergence_warning`
- `performance_out_of_scope`
- `unknown`

对于 `execution`，classifier 还需区分：

- `runtime_error`
- `timeout_hang`

对于 `precision`，classifier 可在不读取 kernel 的前提下写入 `operator_topology_hint`。该字段只是预估，用于选择第一轮轻量检查方向；`precision-debugger.md` 在读取 design/kernel 证据后可以 refine 为最终 topology。

classifier 不选择 `error_pattern_cluster`，不选择 AC pattern，不读取 pattern 正文。cluster 与候选 pattern 由所选 strategy 按 `knowledge-routing.md` 和 `ascendc_index.md` 决定。

## 多症状与歧义处理

同一次失败可能同时出现多个信号。classifier 只选择**第一入口策略**，不要同时展开多个 debug 方向。

优先级：

1. `MODEL_CONTRACT_ERROR` / precheck contract 失败。
2. 编译、构建、链接、import、custom symbol 失败。
3. timeout、hang、507014、watchdog 无进展。
4. AI Core Error、非法地址、coredump、运行时快速异常。
5. 验证器已给出 `WARNING_BASELINE_DIVERGENCE`（接受并停止，不进入 debug）。
6. 命令正常返回后的 `FAIL_CUSTOM` / `FAIL_CUSTOM_DIVERGENCE` 数值 mismatch。
7. correctness PASS 后的 performance-only 失败。

`NaN` / `Inf` 是歧义信号，不能单独决定策略：

- `NaN/Inf` + `bad_count/error_ratio/failed case list`：按 `precision`。
- `NaN/Inf` + `uninitialized/dirty data/memory/OOB/memcheck`：按 `execution/runtime_error`，进入内存路径。
- 只有 `NaN/Inf` 且没有返回码、case id 或 mismatch 指标：`confidence=low`，优先停下补充 failure source。

## 输入

只读取最小输入集：

1. 用户提供的 failure output、failing case、command 或 debug target（若有）。
2. 否则读取 `${TASK_ROOT}/validation_events.jsonl` 最新 FAIL/TIMEOUT 事件；WARNING 不是失败来源。
3. `${MECHANISM_DOC}` §2 五分钟摘要。
4. 相关 case CSV：`${BUG_CASES}`（③ 提供的 bug case 清单） 或 `${FULL_CASES}`（golden.py 的全量 case 集合）。
5. 仅当需要确认 reference semantics、output shape 或 case 构造时，才读取 `${TEST_SCRIPT}`（只读，已冻结）。

分类完成前不得读取 `${EDITABLE_ROOTS}/`。
分类完成前不得读取 `knowledge/patterns/` 正文。

## 输出

按 `debug-state-schema.md` 将 `classification` 对象写入 `${TASK_ROOT}/debug_state.json`。

最小输出模板：

```json
{
  "failure_class": "precision",
  "execution_subtype": "none",
  "strategy": "precision_debug",
  "confidence": "high",
  "signals": ["validation returned FAIL", "max_abs present"],
  "case_scope": "all",
  "selected_case_ids": ["general[7]"],
  "operator_topology_hint": "type-B-cube-vector",
  "error_pattern_cluster": null,
  "candidate_patterns": [],
  "forbidden_actions": [
    "do not read ${EDITABLE_ROOTS} before classification",
    "do not scan knowledge/patterns",
    "do not use DumpTensor for compile/build failures"
  ]
}
```

追加 hook：

```bash
echo "[$(date -Iseconds)] [CHECKPOINT] [SUBAGENT:ascendc-opdebug-agent] [STAGE:debug] [HOOK:debug-strategy-decision] [STATUS:triggered] [REASON:failure_class=<class>;strategy=<strategy>;confidence=<high|medium|low>;signals=<csv>]" >> ${TASK_ROOT}/subagent_chain.log
```

## Decision Table

| Signals | failure_class | strategy | Notes |
| --- | --- | --- | --- |
| aclnn / PTA 调用契约错：参数顺序不符、shape/dtype 不匹配、算子原型不一致（对应机制文档 §4b 接口层） | `contract` | `contract_fix` | 只改 `${INTERFACE_LAYER}`（aclnn / PTA 调用契约层，见机制文档 §4b），重跑 precheck，再回到原验证命令。 |
| 编译器诊断、模板/类型/API 错误、缺头文件、CMake/build 失败、undefined reference、算子库加载失败（如 ImportError: libhccl.so）、launch symbol 缺失、算子库符号缺失 | `compile_build` | `compile_build_debug` | 禁止 DumpTensor。 |
| AI Core Error、invalid address、illegal read/write、OOB、misaligned、coredump、`.dumpi`、`err_pc`、runtime launch error、build/import 成功后快速返回异常 | `execution` | `execution_debug` | `execution_subtype=runtime_error`。 |
| timeout、无输出、hang、deadlock、超过 `ASCENDC_EVAL_TIMEOUT`、进程卡住、`507014` 或 watchdog 捕获的长时间无进展 | `execution` | `execution_debug` | `execution_subtype=timeout_hang`；使用 `execution-debugger.md`，不调用独立 watchdog skill。 |
| 失败全部落在算子侧声明的已知 FAIL 清单内（fp16 溢出成 inf、bf16 超脚本阈值但未超 2^-7 等数值边界），或算子侧声明该 case golden 存疑 | `baseline_divergence_warning` | `accept_with_warning` | 非失败来源；禁止修改 kernel，记录 WARNING 后退出。 |
| 命令返回 `FAIL_CUSTOM` / `FAIL_CUSTOM_DIVERGENCE` 与 case-level `bad_count`、`error_ratio`、failed case list | `precision` | `precision_debug` | 进入 strategy 后再用 playbook shape hints 与 index cluster。 |
| 正确性 PASS，仅 performance gate 失败 | `performance_out_of_scope` | `stop_and_report` | 阶段四负责性能。**不触发 `design_infeasible`**：功能对、性能不足 ⇒ 该改的是上游设计（design.md），不是现场改。上报须附「零偏离」证据。 |
| 无 FAIL/TIMEOUT 来源且用户未提供失败信息 | `unknown` | `stop_and_report` | 不改代码。 |

## 失败签名稳定性护栏（强制）

上游 `design_infeasible` 分类在既有算子场景不适用（无 design.md 设计合同），
但其反滥用护栏中有一条对任何 debug 都成立，泛化保留：

> **签名不一致 ⇒ 一律判为实现 bug。** 动态失败的 error class 或位置**每次都不同**时，
> 说明是实现在试错，不是某个结论已经成立。

通用形式：**失败签名不稳定 ⇒ 别下结论，先稳定复现。**

- 判据由 `signal_extractor.signature_stable()` 机械执行：取「类别 + 错误码 +
  失败 case 集合」构成签名，不含具体数值（数值会抖动）。
- 与 P1 闸门「故障连续 3 次现象一致」是同一原则。
- 签名不稳定时**禁止**升级任何"已排除某类原因"的结论，按原 failure_class 继续
  收窄；先把复现条件确定下来，否则后面每一轮 debug 都是噪声。
- "我试了几次都不行"**不构成依据**。合格依据形如："该 API 在目标 SoC 上不存在"、
  "UB 需 197888 B > 上限 196352 B"——可复算、可被第三方验证。
## Precision Topology Hint

路由到 precision 时，可基于 `${MECHANISM_DOC}` §2 摘要、case 清单与 `${TEST_SCRIPT}` 语义写入 `operator_topology_hint`：

| topology | Signals |
| --- | --- |
| `type-A-vector` | 无 Cube/MMAD/matmul 路径，纯线性 Vector dataflow。 |
| `type-B-cube-vector` | Cube output 后接一段 Vector post-processing。 |
| `type-C-multistage` | 两段以上 C/V stage，V→C→V dynamic quant、C→V→C、C→V→C→V、workspace handoff loop，或动态 routing/scatter/gather/atomic add/collision writeback 等类似算子。 |
| `unknown` | 不读取 kernel 时无法可靠判断。 |

不要仅因为使用 workspace 就判为 `type-C-multistage`。必须存在两段以上 C/V stage、明确 workspace handoff loop，或动态 scatter/routing 类写回。

若 hint 为 `unknown`，仍进入 `precision_debug`，由 strategy 在轻量检查后读取相关 design/kernel 文件并确定最终 topology。

## Confidence Rules

- `high`：validation output 直接命中 decision table。
- `medium`：输出不完整，但 case/features 强烈指向某类。
- `low`：route 不安全；除非用户明确给出 debug target，否则选择 `stop_and_report`。
