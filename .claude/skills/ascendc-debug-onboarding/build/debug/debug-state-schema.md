<!-- 生成物：由 scripts/apply_patches.py 从 vendor/ + patches/overlay/ 重建。
     直接改本文件会被下次重跑静默抹掉——build/ 每次都是 rmtree 后全量重建。
     要改就改 vendor/ 原文、patches/overlay/ 整文件替换，或 apply_patches.py 的变换规则。 -->
# Debug State Schema

`${TASK_ROOT}/debug_state.json` 是 debug session 的结构化状态文件，用来记录 routing reason、active hypotheses、collected evidence、abandoned hypotheses 和 validation closure。

## 写入规则

1. `failure-classifier.md` 选定 strategy 后，立即创建或更新此文件。
2. 每次编辑代码前，先更新 active hypothesis 和 expected observation。
3. 每次 validation command 后，立即更新 result 和 interpretation。
4. 保持合法 JSON。
5. 不要在此文件中保存完整日志。长输出放入 `raw_output_excerpt` 或单独 trace/log 文件。

## 迭代预算

- `max_iterations` 默认 **20**，但 **20 是软目标不是硬停**：它表示一个 debug session 内的目标 validation 轮数，到 20 轮仍未通过**不**直接退出。
- **软目标 + 进展闸**：超过 20 轮后每轮 `iterations[]` 额外写 `progress`（`advancing`/`stalled`）+ 一句 `progress_reason`；本轮只要有一个此前没试过的有效假设 / 新改进方向 / 新证据 / 对失败范围的新收窄即记 `advancing` 并把 `post_target_stall_streak` 归 0，真拿不出有效方向才记 `stalled` 并 `post_target_stall_streak += 1`；`post_target_stall_streak` **连续达到 10** → `final_status=fail_no_progress` 退出，任何一轮 `advancing` 都清零（有进展不误杀）。
- 每次真实 validation 后递增 `iteration_count`；precheck-only、只读诊断和 transport 重试不消耗轮数。
- 断联、pipeline 断点续跑和 strategy 切换继续使用原 `debug_session_id` 与累计计数，禁止自动清零或另开 20 轮。
- 只有用户明确授权新增预算时才允许创建 continuation epoch；必须记录授权原因、原计数和新增上限。

## 预算真实计数（F4：按真实资源动作计数，堵住 `noncounting` 漏洞）

`iteration_count` 只数「真实 validation 轮数」，但真正吃墙钟的是**远端资源动作**（build / kernel launch / profiler）。
历史病症：表面 `iteration_count=24`，实际 `iterations[]=88`、attempt 到 65、**63 条动作被标 `noncounting` 逃过预算**。
故本 schema 增设**资源动作计数字段**，与 `iteration_count` 并行落盘（每次动作后立即自增）：

| 字段 | 计什么 |
|---|---|
| `hypothesis_count` | 提出的假设总数 |
| `patch_count` | 真正改了代码的补丁数（一轮 ≤1） |
| `formal_actions` | 支撑 PASS/FAIL 正式裁决的 validation（basic/all）次数 |
| `diagnostic_actions` | 诊断性**远端**动作数（DumpTensor / profiler / synchronize / 单点复算等远端执行） |
| `build_actions` | 远端 clean / incremental build 次数 |
| `kernel_launches` | 远端 kernel launch / execute 次数 |
| `timeout_count` | 命中 validator / 执行超时的次数 |
| `remote_seconds` | 累计远端桥执行墙钟秒 |
| `npu_seconds` | 累计真机 NPU 占用秒（build + run + profile） |

**「一轮」的定义**：一条 hypothesis + **≤1 个 patch** + **固定上限的诊断动作**。一轮里塞多个 patch 或无上限诊断都违规。

**`noncounting` 的唯一合法用途 = 纯本地、只读分析**（读日志、静态读源码、`${VALIDATE_PRECHECK}`、
TileLang AST 静态校验、transport 重试）。**任何远端 build / kernel launch / synchronize / DumpTensor / profiler 都必须计入
对应 action 计数**（`build_actions` / `kernel_launches` / `diagnostic_actions`），**不得**标 `noncounting`。
判据很硬：**动作是否触达远端 / 真机**——触达了就计数，纯本地只读才不计。**「诊断不计轮次」不等于「不计资源」。**

## 收窄字段（G7）

`iterations[]` 必填 `search_space_before` / `search_space_after`，自由文本，回答的是**这一轮排除了什么**。

`iteration_count` 数的是「跑了几轮」，九个资源计数字段数的是「烧了多少远端资源」，`_has_evidence_action` 数的是「这轮有没有做证据动作」——**三者都不回答「范围有没有变小」**。于是「每轮都插桩但候选集合一样大」「点位随机游走」「把猜想包装成我插个探针看看」全部合规通过。

判据故意宽松：与上一轮不同即算收窄，连续 `G7_MAX_SAME_SCOPE_ROUNDS`（默认 3）轮不变才阻断。价值不在判得准，在**逼着每轮显式回答「我排除了什么」**——这个动作本身就能挡住大部分原地打转。

字段缺失只记 WARN 不阻断（历史 state 没有它，不能因此把人拦死）。

## 顶层的算子知识指针（G1）

`mechanism_doc` 与 `adapter_doc` 两个顶层键指向**算子知识面**的必读文档，G1 会校验它们真的被读过。

七个 `REQUIRED_READS` 全是方法论文档、零项算子知识——已实证 agent 读全七份、门判通过，却从未打开机制文档，在重新推导预分析里已有答案的东西。路径不硬编码在门里，因为每个算子一份；门只校验「state 里声明了就必须读到」，没声明就不强求。

## Top-Level Object

```json
{
  "debug_session_id": "ascendc-2026-06-13T15:04:05+08:00",
  "task": "op_name_custom",
  "entry_source": {
    "kind": "validation_event",
    "validator": "${VALIDATE_all}",
    "case_scope": "all",
    "status": "fail",
    "raw_output_excerpt": "general[7] max_abs=..."
  },
  "classification": {
    "failure_class": "precision",
    "execution_subtype": "none",
    "strategy": "precision_debug",
    "confidence": "high",
    "signals": ["validation returned FAIL", "max_abs present", "failed case metrics present"],
    "case_scope": "all",
    "selected_case_ids": ["general[7]"],
    "operator_topology_hint": "type-B-cube-vector",
    "error_pattern_cluster": null,
    "candidate_patterns": [],
    "forbidden_actions": [
      "do not read ${EDITABLE_ROOTS} before classification",
      "do not scan knowledge/patterns",
      "do not modify scripts or utils",
      "do not edit model.py or CSV cases",
      "do not use DumpTensor for compile/build failures"
    ]
  },
  "iteration_count": 0,
  "max_iterations": 20,
  "post_target_stall_streak": 0,
  "hypothesis_count": 0,
  "patch_count": 0,
  "formal_actions": 0,
  "diagnostic_actions": 0,
  "build_actions": 0,
  "kernel_launches": 0,
  "timeout_count": 0,
  "remote_seconds": 0,
  "npu_seconds": 0,
  "iterations": [],
  "abandoned_hypotheses": [],
  "final_status": "in_progress"
}
```

## Iteration Object

`iterations[]` 中每条记录使用如下结构：

```json
{
  "iteration": 1,
  "strategy": "precision_debug",
  "hypothesis": "Vector reads Cube workspace before the data is visible.",
  "expected_observation": "Cube output dump is correct, but Vector input dump differs from it.",
  "operator_topology": "type-B-cube-vector",
  "error_pattern_cluster": "precision / pipeline_stale_read",
  "candidate_patterns": ["AC-017", "AC-028", "AC-024"],
  "knowledge_read": [
    "knowledge/index/ascendc_index.md",
    "knowledge/patterns/ascendc/gm_to_ub_tbuf_mte2_v_event.md"
  ],
  "knowledge_read_summary": "Sync visibility patterns partially match the evidence. The strongest expected observation is desc=300 correct and desc=400 stale.",
  "evidence_action": "Insert DumpTensor desc=300 at Cube output and desc=400 at Vector input for general[7].",
  "search_space_before": "整条 C→V 链路",
  "search_space_after": "Cube 输出到 Vector 读入之间的 workspace handoff",
  "files_changed_before_validation": [
    "`${EDITABLE_ROOTS}` 下的 kernel 头文件"
  ],
  "validation_command": "${VALIDATE_all}",
  "validation_result": "fail",
  "raw_output_excerpt": "same case fails; desc=300 matches golden, desc=400 is stale",
  "result_interpretation": "hypothesis_supported",
  "next_strategy": "precision_debug"
}
```

## 取值说明

`failure_class`：

- `contract`：Python model 入口契约或 model-to-kernel 调用契约失败。
- `compile_build`：C++/AscendC compile、build、link、pybind import、launch symbol 或 custom naming 失败。
- `execution`：build/import 成功，但执行失败、返回 runtime/AI Core/launch error，或 hang。
- `precision`：命令返回 case-level numerical mismatch metrics。
- `baseline_divergence_warning`：验证器已证明 Custom-vs-CPU 与 Native-vs-CPU 同时 FAIL、Custom-vs-Native PASS；这是接受状态，不进入 kernel debug。
- `performance_out_of_scope`：正确性通过，仅 performance gate 失败。
- `unknown`：证据不足，无法安全路由。

`execution_subtype`：

- `runtime_error`
- `timeout_hang`
- `none`

`operator_topology_hint`：

- `type-A-vector`：不含 Cube/MMAD/matmul 的纯 Vector dataflow。
- `type-B-cube-vector`：Cube output 后接一段 Vector post-processing。
- `type-C-multistage`：两段以上 C/V stage，V→C→V dynamic quant、C→V→C、C→V→C→V、workspace handoff loop，或动态 routing/scatter/gather/atomic add/collision writeback 等类似算子。
- `unknown`：classification 阶段不读 kernel，无法可靠判断；由 strategy 读取相关 design/kernel 后 refine。

`final_status`：

- `in_progress`
- `pass`
- `fail`
- `fail_no_progress`
- `stopped_no_failure_source`
- `stopped_unknown_class`
- `stopped_out_of_scope`
- `accepted_with_warning`
