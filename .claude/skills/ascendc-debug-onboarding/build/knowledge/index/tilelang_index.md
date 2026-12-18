<!-- 生成物：由 scripts/apply_patches.py 从 vendor/ + patches/overlay/ 重建。
     直接改本文件会被下次重跑静默抹掉——build/ 每次都是 rmtree 后全量重建。
     要改就改 vendor/ 原文、patches/overlay/ 整文件替换，或 apply_patches.py 的变换规则。 -->
# TileLang Error Pattern Index

本索引是 TileLang bug knowledge 的唯一路由入口。它只保存 error pattern cluster、signals 和候选 TL pattern，不保存完整修复正文。

读取规则：

1. 先由 TileLang 阶段根据真实验证输出锁定 `failure_class / subtype`。
2. 再用本索引按 signals 选择最匹配的 cluster。
3. 从 cluster 中挑选候选 TL pattern；默认最多读取 3 个正文。
4. 若 pattern 不适用，必须在 `${TASK_ROOT}/tilelang.jsonl` 的 `knowledge_usage.rejected_patterns` 中写明原因。
5. 禁止为了找灵感扫描整个 `knowledge/patterns/tilelang/`。

## compile_build / tir_language_contract

Signals:

- TileLang/TIR lowering 失败。
- AST visitor 不支持某个 Python 语句。
- 比较、索引、shape 表达式两侧 dtype 不一致。

Candidate patterns:

- **TL-002** `knowledge/patterns/tilelang/tir_control_flow_limitation.md`
  - 状态：候选
  - 场景：TileLang TIR 中使用 Python `break` / `continue` 等控制流导致 lowering 失败。
- **TL-003** `knowledge/patterns/tilelang/tir_type_mismatch_comparison.md`
  - 状态：候选
  - 场景：TIR 比较操作两侧 dtype 不一致，例如 int32 标量与 int64 tensor 元素比较。

## runtime / npu_memory_access

Signals:

- runtime/aicore exception。
- D-cache / UB 访问错误。
- 很小的运行时 tensor 作为 kernel 输入后触发硬件访问异常。

Candidate patterns:

- **TL-004** `knowledge/patterns/tilelang/small_tensor_npu_access_error.md`
  - 状态：候选
  - 场景：小型 int32/int64 辅助 tensor 作为 kernel 输入时触发 NPU D-cache/UB 访问错误，优先改成编译时参数或更稳定的 shape 参数化。

## design_contract / cv_stage_graph

Signals:

- 阶段一结构自检失败。
- C/V stage 边界、workspace producer/consumer、logical sync name 不清晰。
- 算子是 CV fusion，不是 attention；需要给 AscendC 转译提供稳定 stage graph。

Candidate patterns:

- **TL-005** `knowledge/patterns/tilelang/cv_stage_graph_contract.md`
  - 状态：设计约束
  - 场景：纯 V、C->V、V->C->V、C->V->C、C->V->C->V、workspace handoff loop 或 routing/scatter/gather/atomic writeback 等 CV graph 需要明确 stage 合同。

## design_contract / cv_quant_workspace

Signals:

- row-wise / token-wise / group-wise quant、dequant、scale 生成或 scale 消费。
- scale workspace、xq workspace、mm workspace、dequant output 的 shape/dtype/producer/consumer 不清楚。
- split-N/group 后，full-row statistic 与 segment-local statistic 容易混淆。

Candidate patterns:

- **TL-006** `knowledge/patterns/tilelang/cv_dynamic_quant_workspace_contract.md`
  - 状态：设计约束
  - 场景：CV dynamic quant/dequant 设计中需要显式记录 scale、amax、xq、mm、dequant 的 workspace 合同和统计作用域。

## 不沉淀项

- 环境缺失、`python` 解释器缺失、TileLang/CANN 工具链缺失：记录为 `SKIPPED/env_missing` 或 `environment_or_static_only`，不读取 pattern。
- 静态链路测试或 synthetic validation：不得沉淀为成功 pattern。
- FlashAttention / PageAttention / causal mask 知识不进入本 CV TileLang active index；需要 attention 知识时应使用专门 attention skill 或历史审计报告。
- CV 算子的 runtime precision mismatch 不应直接在 TileLang pattern 中猜修；优先确认设计合同，随后转入 AscendC precision debug。
