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
2. 否则读取 `current_task/knowledge_inbox/ascendc.jsonl` 最新 FAIL/TIMEOUT 事件；WARNING 不是失败来源。
3. `current_task/proto.yaml`。
4. 相关 case CSV：`current_task/basic_case.csv` 或 `current_task/general_case.csv`。
5. 仅当需要确认 reference semantics、output shape 或 case 构造时，才读取 `current_task/model.py`。

分类完成前不得读取 `current_task/kernel/`。
分类完成前不得读取 `references/cv_fusion/knowledge/patterns/` 正文。

## 输出

按 `debug-state-schema.md` 将 `classification` 对象写入 `current_task/debug_state.json`。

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
    "do not read current_task/kernel before classification",
    "do not scan knowledge/patterns",
    "do not use DumpTensor for compile/build failures"
  ]
}
```

追加 hook：

```bash
echo "[$(date -Iseconds)] [CHECKPOINT] [SUBAGENT:cv-fusion-debug-agent] [STAGE:阶段三] [HOOK:debug-strategy-decision] [STATUS:triggered] [REASON:failure_class=<class>;strategy=<strategy>;confidence=<high|medium|low>;signals=<csv>]" >> current_task/subagent_chain.log
```

如果在 `cv-fusion-ascendc-agent` 的阶段二内部使用，将 `SUBAGENT` 和 `STAGE` 替换为阶段二对应值。

## Decision Table

| Signals | failure_class | strategy | Notes |
| --- | --- | --- | --- |
| `MODEL_CONTRACT_ERROR`、缺少 `nn.Module`、`ModelNew`/`Model` 入口错误、precheck contract 失败 | `contract` | `contract_fix` | 只改 `current_task/model_new_ascendc.py`，重跑 precheck，再回到原验证命令。 |
| 编译器诊断、模板/类型/API 错误、缺头文件、CMake/build 失败、undefined reference、pybind import 失败、launch symbol 缺失、custom symbol mismatch | `compile_build` | `compile_build_debug` | 禁止 DumpTensor。 |
| AI Core Error、invalid address、illegal read/write、OOB、misaligned、coredump、`.dumpi`、`err_pc`、runtime launch error、build/import 成功后快速返回异常 | `execution` | `execution_debug` | `execution_subtype=runtime_error`。 |
| timeout、无输出、hang、deadlock、超过 `ASCENDC_EVAL_TIMEOUT`、进程卡住、`507014` 或 watchdog 捕获的长时间无进展 | `execution` | `execution_debug` | `execution_subtype=timeout_hang`；使用 `execution-debugger.md`，不调用独立 watchdog skill。 |
| `[ACCURACY_VERDICT] PASS_WITH_WARNING`，且证据满足 Custom-vs-CPU FAIL、Native-vs-CPU FAIL、Custom-vs-Native PASS | `baseline_divergence_warning` | `accept_with_warning` | 非失败来源；禁止修改 kernel，记录 WARNING 后退出。 |
| 命令返回 `FAIL_CUSTOM` / `FAIL_CUSTOM_DIVERGENCE` 与 case-level `bad_count`、`error_ratio`、failed case list | `precision` | `precision_debug` | 进入 strategy 后再用 playbook shape hints 与 index cluster。 |
| 正确性 PASS，仅 performance gate 失败 | `performance_out_of_scope` | `stop_and_report` | 阶段四负责性能。**不触发 `design_infeasible`**：功能对、性能不足 ⇒ 该改的是上游设计（design.md），不是现场改。上报须附「零偏离」证据。 |
| **静态可判定的冲突一次即证伪**（算术 / 容量 / API 存在性 / SoC 核数 / 整除，附可复算算式，fail-fast）；或**动态失败**（编译 / 运行 / 精度）给出**一致失败签名 + 物理/API 依据 + 最小复现**——据此判定 `REF_DIR/design.md` 的**某一条设计合同**不可实现 | **`design_infeasible`** | **`escalate_design`** | **仅在 design.md 携带设计合同时适用。** 写 `current_task/design/desc_deviation.md` 后**停下**，交主 agent 裁决是否回退阶段一（或走有界补丁快车道 `bounded_contract_patch`）。**禁止**自行修改设计合同后继续，**禁止**修改 design.md（只读）。详见 SKILL.md「设计纪律与回退」。 |
| 无 FAIL/TIMEOUT 来源且用户未提供失败信息 | `unknown` | `stop_and_report` | 不改代码。 |

## `design_infeasible` 的反滥用护栏（强制）

`design_infeasible` 的实质是**证明一个否定命题**——"不存在能实现 design.md 这条设计的写法"。LLM 编造否定性结论的成本极低，因此**不得由 agent 自行宣称"已排除实现 bug"**，必须由下列客观判据把关：

- **签名不一致 ⇒ 一律判为实现 bug。** 动态失败的 error class 或位置**每次都不同**时，说明是实现在试错，不是设计不可行 → 按原 failure_class 继续 debug，**禁止**升级到 `design_infeasible`，**禁止**碰设计。
- **必须给出物理 / API 依据。** "我试了几次都不行"**不构成依据**。合格依据形如："该 API 在目标 SoC 上不存在"、"UB 需 197888 B > 上限 196352 B"。
- **必须先真的实现过。** 禁止**预判失败就绕**——`desc_deviation.md` 的 `attempted` 字段必须记录实际尝试，不能为空。
- **静态可证伪的事项不需要 3 次。** 容量 / 算术 / API 存在性这类**一次算清**即可（如 UB 超限），但必须给出**可复算的算式**，让审计者能自己验一遍。对能算清的事情要求"失败三次去体验"是荒谬的。
- **计数与裁决不在 debug agent。** 失败签名与回退轮次写入 `current_task/debug_state.json`；是否回退由**主 agent** 裁决（subagent 之间不共享状态）。

## Precision Topology Hint

路由到 precision 时，可基于 `proto.yaml`、case CSV、`model.py` 语义写入 `operator_topology_hint`：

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
