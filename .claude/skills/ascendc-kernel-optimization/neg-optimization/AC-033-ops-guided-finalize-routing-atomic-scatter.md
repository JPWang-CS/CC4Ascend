# ops_guided_finalize_routing_atomic_scatter（OPS-guided finalize-routing 融合 epilogue atomic scatter-add 的负优化边界）（AC-033）

> Grouped Matmul / MoE finalize-routing 类把 grouped int8 matmul 结果按 `rowIndex + shared_input_offset` 累加到最终 `y` 的数据流，正确形态是 OPS-guided：prologue 先 `y = sharedInput * shared_input_weight` 预清零初始化、AIC 只出 int32 tile、AIV epilogue 在 tile 内完成 `int32 → float → scale[group,n] → perTokenScale[row] → logit[row]` 后 `SetAtomicAdd<float> + DataCopyPad + SetAtomicNone` 直写最终 `y`。常见负优化：建完整 float `contrib[M,N]` 中间矩阵作主路径、用 second deterministic finalize pass 作主性能路径、为绕 nondeterminism 退回 Python/torch/aclnn、把「参考 OPS」当口头禅不在报告里记录实际数据流与禁用路径。本 pattern 的原子三件套微观纪律见 AC-035，乘法顺序见 AC-034——本 pattern 只讲 finalize-routing 整体结构选型与跨算子的「何时该用 / 何时绝不滥用 atomic-add」边界。

## pattern 本质（什么失效、为什么——算法/架构根因）

finalize-routing 的语义是「分组结果散写回最终输出且允许重复目标行累加」：

```text
y[rowIndex[row] + shared_input_offset] += dequant(grouped_matmul_out[row, group, n])
```

`rowIndex` 在 top-2 / top-k routing 下可能重复（同一最终 token 行被多 expert 命中），`shared_input_offset > 0` 时多 token 段也会映射到同一输出行——这是 **offset-collision / high-collision** 的根源。普通覆盖写（`DataCopyPad` 不开 atomic）会丢失更新，故正确路径必须 atomic-add，且目标 `y` 须先预清零（host `at:zeros` 或 kernel Pre `InitOutput + SyncAll`），否则 atomic-add 读到脏值累加。

OPS-guided 数据流的根因有三层：

1. **融合 epilogue 替代中间矩阵**。把 `int32 → float → scale → perToken → logit → atomic-add y` 全压在 AIV epilogue 的 tile 内，省掉 `contrib[M,N]` 完整 float workspace 与一次额外 finalize pass。退回 `contrib + second finalize` 实测 duration 4.5x~24x 劣化（OPS 注入预实验 22/22 PASS，min/avg/max speedup 4.48x / 11.62x / 23.93x）。
2. **prologue 预清零与 scatter-add 之间 hard sync**。prologue 写 `y = sharedInput * shared_input_weight` 后须 `SyncAll()` / CrossCore fence，否则 atomic-add 与初始化互相竞争。v1.2 强化：把 prologue residual 与 scatter 都设计成对 zeroed `y` 的可交换+可结合 atomic-add，可彻底删 phase barrier，规避 1C2V 软 SyncAll 的 block 计数坑（参 AC-016）。
3. **乘法顺序对齐 golden**。epilogue 多因子 `scale → perTokenScale → logit` 顺序若与 golden 不一致，near-zero 元素 `max_rel` 放大触发 relative-only FAIL（详见 AC-034）。

第二层根因是 **「近亲算子误套」**。MoE routing 类里大量算子是 scatter-write（覆盖）或纯 gather/copy，**没有 reduction 累加语义**，本不该用 atomic-add；但开发者看到「finalize-routing + rowIndex + 散写」就条件反射套 AC-033 的三件套，反而引入不必要的 atomic 串行化代价与预清零负担。判准是语义：输出位是否会被多次写回且需要累加——会则 atomic-add，不会（唯一写者 / 覆盖语义）则普通 DataCopyPad。

第三层根因是 **deterministic 路径定位**。X10 per-core 私有槽 + 二阶段归约是 correctness-only 路径，满足 batch 一致性诉求；非确定性诉求下强开它会被 AC-033 实测判 duration 大幅劣化。deterministicFlag=1 是退路不是主性能路径。

## 跨算子命中点

| 算子 | 类 | 命中分支 file:line | 失效模式 |
| --- | --- | --- | --- |
| grouped_matmul_finalize_routing（a8w8 pertoken） | gmm（OPS-guided 参考实现 / 正向命中） | `history_tasks/grouped_matmul_finalize_routing_a8w8_pertoken/kernel/vector_finalize.h:113`（`SetAtomicAdd<float>` 开 atomic）`:249`（散写循环前再开 atomic，注释 :244-246 明确「ONE SetAtomicAdd/DisableDmaAtomic bracketing the whole curM loop」）；散写主体 :250-253（`dst64 = rowIdxLocal.GetValue(m0+r) + offset` 越界 `continue`）；乘法链 `Mul(outLocal, outLocal, plBrcb):241` 在 scatter 前 | 参考实现本身正确，是其它算子的对齐基准。负优化点：把它的三件套盲目复制到无累加语义的近亲算子；或反之，本该用它却退回 contrib+second finalize 致 duration 4.5x~24x 劣化。注释 :244-246「distinct dst rows independent; duplicate dst sum atomically」是 collision 语义判据的权威表述 |
| moe_finalize_routing_v2 | moe（finalize-routing 但走标准 DataCopyPad，非 atomic） | `op_kernel/arch35/moe_finalize_routing_v2_base.h:364`（`DataCopyPad(outputGm, outputTensor, dataCopyParams)` 写最终输出，**无 SetAtomicAdd**）；CopyOut 入口 `moe_finalize_routing_v2_common.h:105`（`CopyOut(n, bias, dataLen)` 宏调用）；A2A3 各 cuth/cutk/db 变体同模式（`_bf16.h:41` / `_bf16_all_bias.h:42` / `_bf16_cuth.h:40` 等 `CopyOut` 声明） | 本算子是 finalize 路由但每个 `(i,j)` 输出唯一核写、`rowIndex` 不重复，故走标准 DataCopyPad 写回（非 atomic scatter-add）。**若未来要支持 rowIndex 重复 / drop_pad 累加场景，应参考 grouped_matmul_finalize_routing 的 prologue residual + atomic-add + `y=zeros` 预清零模式，而非建 `contrib[M,N]` 中间矩阵**。误用：当前语义下强加 atomic → 无谓串行化代价；或加累加语义时漏开 atomic → lost update |
| moe_init_routing | moe（routing scatter-write / gather，非 atomic scatter-add） | `op_kernel/moe_src_to_dst_op.h:117`（`DataCopyPad(expandSrcToDstRowGm[outOffset], outLocal[...], intriParams)` 散写 `expandedRowIdxOut[sortedRowIdx[i]]=i`，`outOffset = inLocal.GetValue(idx):113`）；`op_kernel/moe_gather_out.h:144`（`DataCopyPad(expandedActivationsGm[outOffset], inLocal[inOffset], intriParams)` 按 `indicesLocal.GetValue:138` 散写 expandedXOut）；越界跳过 guard `gather_out.h:139`（`if (outIndex < this->activateRows)`） | **scatter-write 非 scatter-add**：`outIndex` 重复（同 expert 多 token）会互相覆盖，但 routing 语义保证 `sortedRowIdx` 唯一故无 collision。误用：把 scatter-write 误当 scatter-add 上 atomic → 无累加语义下白付串行化代价；改 routing 语义引入重复 dst 时须改 `SetAtomicAdd`（否则覆盖丢更新），这是「条件触发」升级点 |
| moe_re_routing | moe（token 重排，纯 gather/copy 偏移搬运，非累加） | `op_kernel/moe_re_routing.h:155`（`DataCopyPad(srcLocal, srcGm[offset * tl_->tokensSize], ...)` 读源）`:170`（`DataCopyPad(dstGm[offset * tl_->tokensSize], dstLocal, copyParams)` 写目标）；scale 通道 :160/:175；index 通道 :189（`DataCopyPad(indexGm[offset], indexLocal, ...)`） | **纯偏移搬运无 reduction 累加语义**：src→dst 一对一 copy，`offset` 由 token 重排索引驱动，无 atomic-add 需求。AC-033 部分相关（同为 MoE routing 后段）：若未来要做 token 聚合+累加融合，可参考 finalize-routing 的 atomic-add + `SetAtomicNone` guardrail；当前 moe_re_routing 不适用。误用：把 token 重排误套三件套 → 引入无谓 atomic |

> 范围说明：本 pattern 的 4 算子全部落在 MoE / GMM finalize-routing 谱系。其中仅 `grouped_matmul_finalize_routing`（gmm）是真正的 OPS-guided atomic scatter-add 命中（正向参考实现）；其余 3 个 MoE 算子是「近亲但当前未用 atomic」——记录它们的写回形态是为划清「何时该升级 atomic / 何时绝不滥用 atomic」的边界，全 manifestations 不丢。

## 判据/信号（怎么识别——语义特征 / 性能特征）

语义判据（决定是否该用 atomic scatter-add）：

- **输出位是否被多次写回且需累加**：top-2 / top-k routing 下 `rowIndex` 重复、`shared_input_offset > 0` 多 token 段映射同一输出行 → 必须 atomic-add。`rowIndex` 唯一、每个 `(i,j)` 单一核写 → 普通 DataCopyPad（moe_finalize_routing_v2 / moe_init_routing / moe_re_routing 当前形态）。
- **prologue 是否预清零目标**：atomic-add 是 RMW，`y` 未初始化（含残留脏值）则累加 = 脏值 + partial。预清零责任在 host（`at:zeros` stream-ordered）或 kernel Pre（`InitOutput<float>(...,0) + SyncAll`）。
- **乘法链顺序**：epilogue 多因子 `scale → perTokenScale → logit` 顺序与 golden 不一致 → near-zero `max_rel` 放大，`mismatch 0%` 仍 FAIL（参 AC-034）。

性能信号（duration-only gate，不用 host wall-clock）：

- **退回 contrib+finalize 后 duration 4.5x~24x 劣化**：AC-033 实测惩罚（min/avg/max 4.48x / 11.62x / 23.93x），证明不该退。high-collision `general[18]` 8.877x、offset-collision `general[19]` 4.758x 仍正向收益。
- **high-collision case duration 线性涨**：atomic 在 GM 写回串行化，并发度越高越慢——这是 AC-035 的微观纪律要解决的，不构成退回 contrib 的理由。

排除信号（不是本 pattern，转其他）：

- 表现为 kernel hang / 等 flag 超时 → AC-016 跨核 flag 配对。
- near-zero `max_rel` 放大但 `mismatch 0%` → AC-034 乘法顺序，先排乘序再排 atomic。
- atomic scope 漏关污染无关 DataCopy、漏预清零致累加脏值 → AC-035（三件套微观纪律），本 pattern 只讲整体结构选型。
- 同核多 task 边界稀疏 mismatch（不规则、0.26%~0.70%）→ AC-012。

误用信号（修复反推错误）：

- 为绕 nondeterminism 退回完整 float `contrib[M,N]` + second finalize 作主路径 → AC-033 明确禁止，duration 大幅劣化。
- 看到「routing + 散写」就条件反射套三件套，不判输出位是否真有累加语义 → 近亲算子（moe_init_routing / moe_re_routing）误付 atomic 串行化代价。
- deterministicFlag=1 当主性能路径开 → X10 是 correctness-only 退路，非确定性诉求下不开。

## 规避（怎么写 kernel 不踩——正向建议）

数据流选型（按语义判，不按关键词判）：

1. **先判输出位是否需累加**。`rowIndex` / `shared_input_offset` 重复 → atomic-add 三件套（`SetAtomicAdd<float> + DataCopyPad + SetAtomicNone`，参 grouped_matmul_finalize_routing `vector_finalize.h:113/249`）。唯一写者 / 覆盖语义 → 普通 DataCopyPad（moe_finalize_routing_v2 `arch35/moe_finalize_routing_v2_base.h:364`、moe_init_routing `src_to_dst_op.h:117`、moe_re_routing `moe_re_routing.h:170`）。
2. **复刻 OPS 数据流，不复刻 OPS 源码**。把 `int32 → float → scale → perTokenScale → logit → atomic-add y` 全压在 AIV epilogue tile 内，不建完整 `contrib[M,N]` workspace，不做 second finalize pass。
3. **prologue 预清零 + hard sync**。prologue 写 `y = sharedInput * shared_input_weight` 后 `SyncAll()` / CrossCore fence；v1.2 强化：把 prologue residual 与 scatter 都设计成对 zeroed `y` 的可交换+可结合 atomic-add，可删 phase barrier（参 AC-016 block 计数坑）。
4. **越界 rowIndex + offset 必跳过**。scatter 前对每个目标 row 做边界检查（`vector_finalize.h:252` 的 `if (dst64 < 0 || dst64 >= outputBs) continue`）。
5. **乘法链对齐 golden**。epilogue 按 reference 的 `scale → perTokenScale → logit` 逐步乘，不预合并标量因子（参 AC-034）。
6. **scope 严格夹写回区间**。开 atomic、立刻 DataCopyPad、立刻关；atomic scope 不跨无关 DataCopy（参 AC-035）。
7. **usedCoreNum / blockDim 由 shape / expert 数动态决定**。不把历史 `usedCoreNum=1` 或固定 `blockDim=20` 当最终方案。

压测纪律（普通 no-collision 过不代表对，至少补 4 类）：

- 重复 `rowIndex` 的 **high-collision** case（OPS `general[18]`）；
- `shared_input_offset > 0` 的 **offset-collision** case（OPS `general[19]`）；
- out-of-range `rowIndex + offset` case，确认跳过语义；
- 与 reference 的 scatter-add 容差对齐，尤其 FP32 累加顺序带来的 near-zero relative 差异（参 AC-034）。

近亲算子升级边界（条件触发）：

- **moe_finalize_routing_v2**：当前 `rowIndex` 唯一走普通 DataCopyPad。未来支持 rowIndex 重复 / drop_pad 累加 → 升级 prologue residual + atomic-add + `y=zeros` 预清零（参 grouped_matmul_finalize_routing），不建 contrib 中间矩阵。
- **moe_init_routing**：当前 `sortedRowIdx` 唯一保证 scatter-write 无 collision。改 routing 语义引入重复 dst → 改 `SetAtomicAdd`（gather_out.h:144 / src_to_dst_op.h:117），否则覆盖丢更新。
- **moe_re_routing**：当前纯偏移搬运无累加。未来做 token 聚合+累加融合 → 参考 atomic-add + `SetAtomicNone` guardrail。

报告纪律：

- 任务报告或知识报告必须记录实际采用的 OPS 数据流与禁用路径，不只写「参考 OPS」。

禁止路径：

- 不创建完整 float `contrib[M,N]` 中间矩阵作主路径。
- 不用 second deterministic finalize pass 作主性能路径。
- 不为 correctness 把 scatter-add 退回 Python / torch / aclnn。
- 不在无累加语义的近亲算子上滥用 atomic-add。

## 关联优化技巧（与哪些 techniques/ 技巧相关，互引）

- **AC-035 atomic_scatter_add_datacopypad**：姊妹 pattern。AC-033 讲 grouped_matmul_finalize_routing 类的「OPS-guided 数据流复刻 + second finalize 禁止路径 + collision stress 必测」整体结构；AC-035 讲其中的 atomic scatter-add 三件套微观纪律（scope 严格夹写回、预清零、collision stress）。debug finalize-routing 时两者同查：选型与数据流看 AC-033，三件套落地纪律看 AC-035。
- **AC-034 fp32_epilogue_multiply_order_relative_error**：fused epilogue 乘法顺序。AC-033 epilogue 的 `scale → perTokenScale → logit` 链若乘序偏离 golden 即 near-zero `max_rel` 放大；二者常合并排查，先排乘序再排 atomic。
- **X09-atomic-scatter-add-inplace**：正向技巧侧（inplace scatter-add 选型 / A2A3 vs A5 落点 / shape 驱动阈值）。AC-033 的 finalize-routing 整体结构是该技巧的高层应用。
- **X10-deterministic-path-isolation**：确定性路径正向技巧。per-core 私有槽 + 二阶段归约是 atomic scatter-add 的确定性替代；非确定性诉求下 X10 是 AC-033 禁止的退路。
- **AC-016 mixed_aic_aiv_coreidx_crosscore_hang**：跨核 flag 配对失配致 hang/507014。AC-033 规避 §3「v1.2 强化」把 prologue residual 与 scatter 都设计成 atomic-add，可删 phase barrier，从根上规避 1C2V 软 SyncAll 的 block 计数坑。
- **AC-012 multi_task_pipeline_drain**：MTE3 异步写回 UB 复用缺反向依赖。finalize-routing 多 group 边界稀疏 mismatch 走 AC-012，不走 AC-033。
- **MoE routing 谱系写回形态**：moe_finalize_routing_v2（普通 DataCopyPad）/ moe_init_routing（scatter-write）/ moe_re_routing（纯 copy）/ grouped_matmul_finalize_routing（atomic scatter-add）四者构成「finalize-routing 写回语义光谱」，判准是输出位是否需累加——本 pattern 的边界识别核心。
