<!-- 生成物：由 scripts/apply_patches.py 从 vendor/ + patches/overlay/ 重建。
     直接改本文件会被下次重跑静默抹掉——build/ 每次都是 rmtree 后全量重建。
     要改就改 vendor/ 原文、patches/overlay/ 整文件替换，或 apply_patches.py 的变换规则。 -->
# 验证事件格式

验证事件用于记录 TileLang 和 AscendC subagent 每次运行验证脚本后的即时事实。事件以 JSONL 形式追加到当前任务目录：

- `${TASK_ROOT}/tilelang.jsonl`
- `${TASK_ROOT}/validation_events.jsonl`

长期知识库不保存当前任务 inbox。阶段五 B 的 `cv-fusion-trace-curate-agent` 会从当前任务 inbox 归档到 `knowledge/events/` 并沉淀 pattern。

## 通用必填字段

- `time`：ISO 时间戳，**必须是写事件时的真实系统时间**（通过 `date -Iseconds` 获取后填入），禁止占位、round（如 `10:00:00Z`）或估算时间
- `stage`：`tilelang` 或 `ascendc`
- `task`：任务名
- `validator`：验证命令
- `status`：`pass` / `warning` / `fail` / `timeout`
- `case_scope`：`basic` 或 `all`
- `raw_output_excerpt`：原始验证输出摘要，必须包含关键错误信息或误差数值，不能只写 PASS/FAIL
- `files_changed_before_validation`：本次验证前修改的文件列表
- `knowledge_usage`：`{"read_playbook":bool, "read_index":bool, "patterns_read":[], "used_patterns":[], "rejected_patterns":[]}`

## 硬性约束（单一 schema，所有写入者一致）

- **字段名固定**：只用上面这套字段名。**禁止**旧字段名 `timestamp` / `op` / `summary`，**禁止**把 case 级信息塞进 `cases:[{...}]` 数组另起结构 —— case 级信息一律写进 `raw_output_excerpt`。stage2(`ascendc-agent`) 与 stage3(`ascendc-debugger`) 必须写**完全相同**的 schema。
- **一行一个 JSON 对象**，追加写入，不覆盖既有行。

## 规范示例

```json
{"time":"2026-05-29T16:10:05+08:00","stage":"debug","task":"${OP_NAME}","validator":"${VALIDATE_all}","status":"fail","case_scope":"all","raw_output_excerpt":"15/22 PASS 7 FAIL; general[6](N=4096,K=512,bf16) max_abs=1.0 mismatch=0%","files_changed_before_validation":["${EDITABLE_ROOTS}/<file>"],"knowledge_usage":{"read_playbook":true,"read_index":true,"patterns_read":["AC-008"],"used_patterns":[],"rejected_patterns":[]},"error_signature":"int8 off-by-one ...","hypothesis":"...","next_action":"..."}
```

## 失败或超时事件必填字段

- `error_signature`：中文概括错误特征，必须包含错误类型 + 出错位置/阶段 + 关键数值（如误差量级、失败行号）。不允许只写"精度错误"或"编译失败"。
- `hypothesis`：本轮对失败根因的假设，必须说明怀疑哪段代码/哪个参数/哪个逻辑环节出了什么问题，以及为什么这么怀疑。不允许只写"需要检查"。
- `next_action`：下一步的具体行动，必须包含要检查/修改的文件名或函数名，以及期望的验证方式。不允许只写"修复问题"。

## WARNING 事件必填字段

`status=warning` 只允许用于验证器已输出 `WARNING_BASELINE_DIVERGENCE` 的情况，并必须包含：

- `warning_class`：固定为 `baseline_divergence`；
- `acceptance_reason`：说明 Custom-vs-CPU FAIL、Native-vs-CPU FAIL、Custom-vs-Native PASS；
- `raw_output_excerpt`：包含三组比较的 `bad_count/element_count/error_ratio` 和最终 `[ACCURACY_VERDICT] PASS_WITH_WARNING`。

WARNING 是可继续的 `PASS_WITH_WARNING`，不得填写失败修复假设，不得触发 precision debug，也不得在 trace 中改写为普通 PASS。

## 成功事件必填字段

- `successful_strategy`：本轮通过验证的关键策略，必须说明做了什么、为什么这样做能解决问题。不允许只写"修复了问题"。
- `applicable_when`：该策略适用的具体条件，必须包含算子类型、数据特征、硬件约束等限定信息。不允许只写"通用"。
