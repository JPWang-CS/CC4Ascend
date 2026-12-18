# AC-033: OPS-guided finalize-routing uses fused epilogue atomic scatter-add

- 状态：已采纳
- 创建时间：2026-06-10
- 最近更新：2026-06-24
- 命中次数：2
- 有效修复次数：2
- 误用次数：0
- 适用阶段：AscendC 设计 / 性能优化 / 增量开发

## 适用场景

Grouped Matmul / MoE routing 类算子需要把 grouped int8 matmul 结果按 `rowIndex + shared_input_offset` 累加到最终输出 `y`，同时还要保留 shared input / residual 初始化语义。典型信号：

- baseline correctness PASS，但 duration-only performance FAIL 或风险很高；
- reference 语义是 `y = sharedInput * shared_input_weight` 后再 scatter-add matmul contribution；
- contribution 需要经过 `int32 -> float -> scale -> perTokenScale -> logit`；
- `rowIndex` 可能重复，存在 high-collision 或 offset-collision case；
- 旧生成路径倾向完整 float `contrib[M,N]` workspace 后再做 second finalize pass。

## 推荐结构

优先复刻 OPS 数据流，而不是复刻 OPS 源码：

1. 任务 benchmark 中注入并强制读取 `design.md`，把 OPS 数据流、禁用路径和验收口径写成任务级硬约束。
2. AIV prologue 先初始化最终输出：

   ```text
   y = sharedInput * shared_input_weight
   ```

3. prologue 后用 hard sync，确保后续 scatter-add 不会和初始化写回竞争。
4. AIC 只负责 grouped int8 matmul tile，输出 int32 tile / workspace。
5. AIV epilogue 在 tile 内完成：

   ```text
   int32 -> float
   * scale[group, n]
   * perTokenScale[row]
   * logit[row]
   ```

6. AIV epilogue 直接按 `rowIndex[row] + shared_input_offset` 原子累加到最终 `y`：

   ```cpp
   AscendC::SetAtomicAdd<float>();
   AscendC::DataCopyPad(yGm[dst * outStride + nOffset], outLocal, copyParams);
   AscendC::SetAtomicNone();
   ```

7. `usedCoreNum` / blockDim 由 shape 或 expert 数动态决定，不把历史 `usedCoreNum=1` 或固定 `blockDim=20` 当最终方案。

原子累加的通用使用边界、collision stress 和 `SetAtomicNone` guardrail 见 AC-035。

## 禁止路径

- 不要创建完整 float `contrib[M,N]` 中间矩阵作为主路径。
- 不要用 second deterministic finalize pass 作为主性能路径。
- 不要为了 correctness 把 scatter-add 退回 Python / torch / aclnn。
- 不要只写“参考 OPS”而没有在任务报告或知识报告中记录实际采用的数据流和禁用路径。

## 调试要点

- high-collision case 通过不代表所有 offset case 通过；必须单独 stress 重复 `rowIndex` 和 `shared_input_offset`。
- fused epilogue 中不要随意合并标量因子；若 reference 按 `scale -> perTokenScale -> logit` 顺序计算，kernel 也按该顺序做，详见 AC-034。
- atomic scatter-add 不是替代同步；prologue 初始化完成后仍要保证后续 scatter-add 不会和初始化写回竞争，详见 AC-035。
- 如果 atomic scatter-add 性能差，再分析 collision 分布、tile N 粒度、AIV 并行分工和 sync 开销；不要第一反应退回完整 contrib workspace。
- （v1.2 强化）把 prologue residual 与 scatter 都设计成对 zeroed `out`（`at::zeros` 预清零）的**可交换+可结合** atomic-add，可**彻底删除 prologue↔scatter 之间的 phase barrier / 全局 SyncAll**，从根上规避 1C2V 下 soft-SyncAll 的 block 计数坑（block 数 ×GetSubBlockNum → 早释放或 507014，见 AC-016）。注意 `SetAtomicAdd` 自身不预清零，须靠 `out=at::zeros` 提供 stream-ordered 预清零。

## 证据来源

- `history_tasks/grouped_matmul_finalize_routing_a8w8_pertoken/kernel/vector_finalize.h`
- `knowledge/reports/grouped_matmul_finalize_routing_a8w8_pertoken_ops_design_20260610_curation.md`
- 本次 OPS-guided design.md 注入预实验：correctness `basic 2/2 PASS`、`all 22/22 PASS`；duration-only performance gate `22/22 PASS`，min/avg/max speedup `4.48x / 11.62x / 23.93x`。
- high-collision `general[18]` speedup `8.877x`，offset-collision `general[19]` speedup `4.758x`。
- `knowledge/reports/grouped_matmul_finalize_routing_a8w8_pertoken_v1.2_20260623_curation.md`（候选 2，2026-06-23）：v1.2 用交换性 atomic（prologue+scatter 同对 zeroed out）消除 phase barrier、绕开 1C2V SyncAll 计数死锁；perf gate 22/22 PASS（mean 7.03x）。
