# atomic_scatter_add_datacopypad (atomic scatter-add 需显式 scope + collision stress)（AC-035）

> 多核把 tile 局部结果按运行时索引（rowIndex / shared_input_offset / (mIdx,nIdx) / expertId / splitK-coreIdx）原子累加到 GM 同一输出位的写回，靠 `SetAtomicAdd<T>() + DataCopyPad + SetAtomicNone()` 三件套（或 SIMT 内建 `asc_atomic_add`）保护。跨 gmm / attention / moe / nn-matmul / posembedding 类均有命中。常见负优化：scope 漏关污染无关 DataCopy、漏预清零致累加脏值、只测 no-collision 不测 high/offset collision、为绕 nondeterminism 退回完整 contrib[M,N] + second finalize 致 duration 大幅劣化。

## pattern 本质（什么失效、为什么——硬件/算法根因）

`SetAtomicAdd<T>()` 把后续 `DataCopyPad`（UB→GM）从普通写改成 read-modify-write：硬件先读 GM 目标、加 UB 源、再写回。这是**架构级能力**（A2A3 arch22 / A5 arch35 均支持 L0C→GM 与 Vector DataCopyPad 两条 atomic-add 通路），约束在 dtype（float/int）与 scope 配对，不在 `AscendC_platform/*.ini` 的某字段——故本 pattern 无 ini 数值门槛，全部落在写回结构与压测纪律。

它只保护「这一次写回本身的累加」三件事，不保护其它：

1. **不预清零目标**。atomic-add 是 RMW，读的是 GM 当前值。若 y 未初始化（含残留脏值），累加结果 = 脏值 + partial，不是 partial。预清零责任在 host（`at::zeros` / stream-ordered zero）或 kernel Pre 阶段（`InitOutput<float>(...,0) + SyncAll`）。
2. **不替代生产者/消费者同步**。prologue 初始化写回与后续 scatter-add 竞争同一 GM 区，二者之间必须有 `SyncAll()` / CrossCore fence；否则 atomic add 与初始化互相覆盖。
3. **不自动收 scope**。`SetAtomicAdd` 开启后，到 `SetAtomicNone` 之前的**所有** `DataCopy/DataCopyPad` 都变成 RMW。若 scope 跨越无关 DataCopy（搬运中间 workspace、tile 内部 GM→UB 读回），这些搬运被错误地串行化为 RMW，轻则性能劣化、重则数据错（无关读被改成读-加-写）。

第二层根因在 **collision 的串行化代价**。atomic-add 把并发命中同一 (m,n) 的写回串行化为 RMW 链。rowIndex 高度集中（high-collision）或 `shared_input_offset>0` 把多 token 映射到同输出行（offset-collision）时，RMW 临界区随并发度线性涨。普通 no-collision case 不复现此代价，**过普通 case 不证明 scatter-add 正确**——必须单独 stress 重复 rowIndex 与 offset 分布。

第三层根因是**浮点加法不可结合**。多核抵达 GM 的顺序非确定，`(a+b)+c != a+(b+c)`，同输入跨 batch 得不同累加结果。这是 X10 确定性路径隔离（per-core 私有槽 + 二阶段顺序归约）的存在理由；但 deterministic 路径是 correctness-only 非主性能路径，非确定性诉求下强开它会被 AC-033 实测判 duration 大幅劣化（4.5x~24x）。

## 跨算子命中点

| 算子 | 类 | 命中分支 | 失效模式 |
| --- | --- | --- | --- |
| grouped_matmul_add | gmm | `op_kernel/grouped_matmul_add.cpp:359-365`（`SetAtomicAdd<CT>:359` → `DataCopyPad<CT>(yGm[outOffset], tensorIn, ...):364` → `SetAtomicNone():365`）；核私有 GM 中转 `yRefGm.SetGlobalBuffer(... blockIdx * baseM * baseN):348` 后 atomic scatter 回 `yGm[outOffset = mIdx*singleM*n + tailN]:346/364`；多核 (mIdx,nIdx) 映射 `MnBlockIdxCompute:180-203`（blockDimM>thresholdDimM 错峰分支 :183/:188-189） | groupType=K 分组下同 (m,n) 被多 group 多核累加；blockDimM>5 错峰时多核映到同 (mIdx,nIdx) 区致 atomic 串行；未见显式 collision stress 测试；`:357-358` 的 `SetFlag/WaitFlag<MTE2_MTE3>` 只覆盖 MTE2→MTE3 正向，不覆盖 MTE3→Vector 反向（边界稀疏 mismatch 见 AC-012） |
| grouped_matmul_finalize_routing | gmm | `history_tasks/.../kernel/vector_finalize.h` `VectorAtomicProcess`（`SetAtomicAdd<float> + DataCopyPad(yGm[dst*outStride+nOffset]) + SetAtomicNone` 三件套）；deterministicFlag=1 走 second finalize pass（FRDeterministic，独立 deterWorkspace） | scatter-add 到 `y[rowIndex*m + shared_input_offset]` 须 prologue 先初始化 `y=sharedInput*weight` 再 `SyncAll`；high-collision / offset-collision 必测；deterministicFlag=1 是 correctness-only 非主性能路径，非确定性诉求下退回它即 AC-033 禁止路径 |
| sparse_flash_attention_grad | attention | `ScatterAddUnDeter`（非确定性，3 槽缓冲）/ `ScatterAddDeter`（确定性，强顺序）全分支 | atomic scope 漏关污染无关 DataCopy；3 槽缓冲漏预清零；deterministic 路径与优化路径分流误配 |
| sparse_flash_mla_grad | attention | A2A3 cube 直出 atomic：`op_kernel/arch22/basic_modules/cube_modules/cube4.h:93-96`（ori 分支 atomicAdd=true）/ :98-100（cmp 分支非 atomic）；A5 Vector scatter：`arch35/sparse_flash_mla_grad_block_vec.h:841-849`（`SetAtomicAdd→DataCopyPad 写 ori/cmpSoftmaxL1Gm→SetAtomicNone`）；A5 Pre 预清零 `pre_regbase.h:157-163` + `entry_regbase.h:34-73` 三 TPipe | A2A3 漏 InitOutput 致 dk 累加脏值（典型）；A5 Pre 预清后漏 SyncAll 致 cube+vec 与初始化竞争；atomic scope 跨无关 DataCopy |
| dense_lightning_indexer_grad_kl_loss | attention | A5 cube 写 per-AIC 私有槽 `service_cube.h:789-794`（FixOutAtomicAdd）+ Vector 二阶段归约 `vector.h:1060-1097`（按 aicIdx 顺序 `SetAtomicAdd+DataCopy+SetAtomicNone` :1095-1097）；loss per-AIV 槽 `vector.h:786-790` → `DeterSumLoss` `base.h:703-707` | deterministic dKeyIndexGrad atomic add 漏 `maxLoopSize` 全核对齐 → SyncAll 计数失配；私有槽 offset 算错致跨核写同槽 |
| dense_lightning_indexer_kl_loss_grad | attention | dK 直接 atomicAdd 累积（非 deter）/ ProcessDeter 私有 deterRes 二阶段归约（deter），分流 `tiling.cpp:73` GetDeterministic | 漏分流条件；deter 与非 deter 工作区错位 |
| sparse_lightning_indexer_grad_kl_loss | attention | deterministic 分支 ping-pong（scatterAddResPong）+ 全核 round-robin 任务分配 + bmm3 per-core 偏移 + 末尾 atomic add | coreNum > totalSize 时多余核 idle 空转仍占 SyncAll barrier；workspace 翻倍（scatterAddOutSize*2 + bmm3 per-core）|
| sparse_lightning_indexer_kl_loss_grad | attention | A2A3 Vector2ScatterAdd：`op_kernel/arch22/sparse_lightning_indexer_grad_kl_loss_vector.h:800-863`（`SetAtomicAdd:800` / `DataCopyPad:857` / `SetAtomicNone:863`），调用点 :943/:974 | scope 跨越无关 DataCopy；尾块 DataCopyPad blockLen 当逻辑元素数误用 |
| moe_init_routing_v2 | moe (MoE routing) | A2A3 `op_kernel/moe_v2_expert_token_out.h:194-202`（`SetAtomicAdd<int32_t>:194` → `DataCopyPad(expertTokensCountOrCumsumGm[firstExpertId], ...):200` → `SetAtomicNone:202`）；cumsum 多段 `:213-225`；`expertTokensBeforeCapacity`+`cumsum` 合并写 `:239-256`。A5 regbase `arch35/moe_v2_expert_token_out_regbase.h:216-218`（`SetAtomicAdd<int32_t>`+`DataCopyPad(output[0], expertTokenIdxOutLocal)`+`SetAtomicNone`）。每核统计本核 token 的专家直方图后 atomic-add 聚合到全局 expertTokens 输出 | 漏预清零 expertTokens 输出（host `at::zeros` 或 Pre `InitOutput<int32_t>+SyncAll`）；重复专家 high-collision（多核同 expertId 区段）；expertCapacity 边界越界写；scope 跨越无关 `DataCopyPad(expertIdxValueGm...)` :276 |
| mat_mul_v3 (MatMulV3 / aclnnMatmul·aclnnMm·aclnnAddmm·aclnnMatmulWeightNz·aclnnAddmmWeightNz) | nn-matmul (GEMM/Cube-dense) | DETERMINISTIC_SPLIT_K / MULTI_CORE_SPLIT_K 多核切 K 归约：`op_kernel/mat_mul_deterministic_splitk_kernel.h:1586-1608`（AIV 段 `if(enAtomic){SetAtomicAdd<float>();:1587}` → `ReduceKInUb` 写 cGM :1594/:1602 → `PipeBarrier<PIPE_ALL>:1606` → `if(enAtomic){SetAtomicNone():1608}`）；`mat_mul_multi_core_splitk_kernel.h:54-70`（`MatMulBlockMultiCoreSplitK` 同 `enAtomic` 三件套）；私有槽二阶段归约（deterministic）`deterministic_splitk_kernel.h:433-436` ping-pong MTE3→MTE2 flag | 漏预清零 cGM（splitK 必须先 zero cGM 再开 atomic）；`enAtomic` gate 漏配（splitK>1 不开 → lost update）；`SetAtomicAdd<float>` scope 跨越非 splitK 写回（普通 mmV3 路径误带）；deterministic 私有槽 offset 算错跨核写同槽；FP32 累加顺序跨核非确定（near-zero relative 差异） |
| sparse_tensor_dense_mat_mul | nn-matmul / 稀疏-稠密矩阵乘 (scatter-add 主导) | A5 SIMT：`op_kernel/arch35/sparse_tensor_dense_mat_mul_b16.h:135-136`（`__gm__ T_SUM* outAddr = workspaceGmAddr + i*p + j; asc_atomic_add(outAddr, v1*v2)`，每线程原子累加到 GM workspace）；b32 同 `b32.h:52`。**已正确实现 init+SyncAll 解耦**：`b16.h:85-93`（`InitWorkspaceGm` 按 `initAndOutUsedCoreNum` 切片 `InitGlobalMemory(workspaceInitGm_, ..., 0)` :91 → `SyncAll():93`）；finalize 普通 `DataCopyPad`（cast 写回 yGm）`:189-210`，atomic scope 由 `asc_atomic_add` 内建自洽 | init 跨核切片漏 `SyncAll` 致 atomic 起点≠0；i 索引 high-collision（同 row 多 nnz 命中）未在 golden 覆盖（tests/assets 无 high-collision trace，验证缺口）；`i*p+j` 越界（nnz→i 映射错）写越界 GM；SIMT 线程并发下 atomic 串行化代价随 collision 线性涨 |
| kv_rms_norm_rope_cache | posembedding (KV-cache 写回：RMSNorm + RoPE + scatter-update KV cache) | 当前是**覆盖写非累加**：`op_kernel/kv_rms_norm_rope_cache_b16_pa.h:616/656/684`（`DataCopyPad(dst[gmOffsetNz/gmOffset], outLocal[ubOffset], ...)` 写 k_cache/v_cache，pageId/tokenOffset 由 `indexGm` 运行时驱动 :608/:647/:680），`b16_pa_blk_nz.h:540/554/576/592` 同模式；**无 SetAtomicAdd**，假设 index 不重复 | 条件触发（潜在负优化点）：若上层 PA 复用同 k_cache 行（多 token 路由到同 page+tokenOffset → gmOffset 重复）当前覆盖写会丢失更新；转 atomic-add 时必须按本 pattern 先 `InitOutput+SyncAll`+边界检查 `pageOffset>=0`（:611/:650/:681 已有跳过）+atomic scope。当前 `indexGm` 假设不重复，多 token 路由同 page 需评估是否升级 atomic |

> 锚点说明：cluster manifest 给的 `sparse_lightning vector.h:1019-1117 / :1052` 实为 P-reduce 的 Muls(gRec) 路径，非 dk writeback；真实 dk scatter-add 在 `vector.h:800-863`，调用点 :943/:974（已订正，与 X09/X10 一致）。

## 判据/信号（怎么识别——错误码/现象/精度特征）

精度特征（强信号）：

- **累加结果系统性偏大 / 含未清零残留**：scatter-add 前漏预清零，输出 = 脏值 + partial，整块偏移一个固定量（不是 ULP 噪声，是结构性偏置）。
- **no-collision 全 PASS，high-collision / offset-collision 失败**：重复 rowIndex 或 `shared_input_offset>0` 暴露 atomic 串行与跨核顺序非确定性，表现为 near-zero relative 差异（FP32 累加顺序差异，ULP 级，常见于 attention 反向 dq/dk/dv、KL loss Σ）。
- **越界 `rowIndex + offset` 未跳过**：GM 越界写回，触发地址异常或相邻行污染。
- **tail N / 小 N 写回长度错**：`DataCopyPad` blockLen 当逻辑元素数误用，末列丢字节（与 AC-008 对齐边界混淆，先按字节对齐判）。
- **无关 DataCopy 数据错**：atomic scope 跨越非累加搬运，无关 GM→UB 读被改成读-加-写。
- **expertTokens 统计偏大 / 全零**（moe_init_routing_v2）：每核 atomic-add 聚合直方图前漏预清零 expertTokens 输出 → 残留累加；或 high-collision（多 token 同 expertId）暴露跨核顺序非确定。
- **splitK 部分和丢失 / 全零**（mat_mul_v3）：`enAtomic` gate 漏配（splitK>1 不开 atomic → lost update）或 cGM 漏预清零 → 部分和累加到脏值；deterministic 私有槽 offset 算错跨核写同槽 → 二阶段归约串味。
- **稀疏累加结果偏大**（sparse_tensor_dense_mat_mul）：SIMT `asc_atomic_add` init 切片漏 `SyncAll`（`b16.h:93`）→ workspace 起点≠0；同 `i` 多 nnz 命中 high-collision 暴露 FP32 累加顺序差异。
- **KV-cache 行被后写覆盖**（kv_rms_norm_rope_cache）：当前覆盖写假设 `indexGm` 不重复，若 PA 多 token 路由到同 page+tokenOffset → `gmOffset` 重复 → 后写覆盖前写（lost update），需升级 atomic-add。

性能信号（duration-only gate，不用 host wall-clock）：

- **high-collision case duration 线性涨**：atomic 在 GM 写回串行化，并发度越高越慢。
- **退回 contrib+finalize 后 duration 4.5x~24x 劣化**：AC-033 实测惩罚，证明不该退。

排除信号（不是本 pattern）：

- 表现为 kernel hang / 等 flag 超时 → AC-016 跨核 flag 配对（CrossCoreSetFlag 只 Set 不 Wait 死锁）。
- 同核多 task 边界稀疏 mismatch（不规则、0.26%~0.70%）→ AC-012（MTE3_V 反向依赖），不是 atomic scope 问题。
- 写回点 `validRows*sizeof(dtype)` 非 32B 对齐的稀疏失败 → AC-008（blockLen 字节对齐）。
- 同址 UB 先 `Duplicate` 预清零后被 MTE2 覆写 race → AC-049。

误用信号（修复反推错误）：

- 为绕 nondeterminism 退回完整 float `contrib[M,N]` + second finalize 作主路径 → AC-033 明确禁止，duration 大幅劣化。
- high-collision 慢时只写「atomic 慢」，不拆 collision 分布 / tileN / AIV 并行 / sync / GM 写回流量 → 无法定位真瓶颈。

## 规避（怎么写 kernel 不踩——正向建议）

写回结构（顺序不可换）：

1. **预清零目标 y**。host 侧用 `at::zeros`（stream-ordered 预清零）或 kernel Pre 阶段 `InitOutput<float>(...,0)`；A5 三 TPipe 结构里 Pre 阶段清完必须 `SyncAll` 保证 atomic 起点=0（范例 `sparse_flash_mla_grad pre_regbase.h:157-163` / `entry_regbase.h:34-73`）。
2. **prologue 初始化与 scatter-add 之间 hard sync**。prologue 写 `y = sharedInput * shared_input_weight` 后 `SyncAll()` / CrossCore fence，避免 atomic add 与初始化竞争（v1.2 强化：把 prologue residual 与 scatter 都设计成对 zeroed `out` 的可交换+可结合 atomic-add，可彻底删 phase barrier，从根上规避 1C2V 软 SyncAll 的 block 计数坑——见 AC-016）。
3. **scope 严格夹写回区间**。开 atomic、立刻 DataCopyPad、立刻关：
   ```cpp
   AscendC::SetAtomicAdd<float>();
   AscendC::DataCopyPad(yGm[dst * outStride + nOffset], outLocal, copyParams);
   AscendC::SetAtomicNone();
   ```
   范例：`grouped_matmul_add.cpp:359-365`、`sparse_lightning_indexer_grad_kl_loss_vector.h:800-863`、`moe_v2_expert_token_out.h:194-202`、`mat_mul_deterministic_splitk_kernel.h:1586-1608`。**atomic scope 不跨无关 DataCopy**。
4. **A5 SIMT 用内建 `asc_atomic_add`**（不显式 SetAtomicAdd）。SIMT 路径（`sparse_tensor_dense_mat_mul_b16.h:135-136`）按线程粒度直接对 GM `__gm__` 地址 RMW，scope 内建在单条指令里，不污染同核其它 DataCopy；但仍需 Pre `InitGlobalMemory+SyncAll`（`b16.h:85-93`）保证起点=0。
5. **越界 rowIndex + offset 必跳过**。scatter 前对每个目标 row 做边界检查（`kv_rms_norm_rope_cache` 的 `pageOffset>=0` 跳过 :611/:650/:681 是同源边界纪律的覆盖写版本）。
6. **tail N 用 DataCopyPad，不把 blockLen 当逻辑元素数**。blockLen 是字节搬运参数，padding 只做越界保护不补齐；非 32B 对齐的尾块单独处理（参 AC-008）。

压测纪律（普通 no-collision 过不代表对，至少补 4 类）：

- 重复 `rowIndex` 的 **high-collision** case；
- `shared_input_offset > 0` 的 **offset-collision** case；
- out-of-range `rowIndex + offset` case，确认跳过语义；
- tail N / 小 N case，确认 `DataCopyPad` 写回长度正确；
- 与 reference 的 scatter-add 容差对齐，尤其 FP32 累加顺序带来的 near-zero relative 差异（参 AC-034 乘法顺序）。

性能优化方向（不退回 contrib）：

- high-collision 成瓶颈时调 **tileN / AIV 分工 / row batching / 局部归并**，不退完整 `contrib[M,N]`。
- A5 路径用 **cGlobal 直接写**（cube 直出 atomic 或 Vector ScatterAdd 模板特化），避开 GM atomic 串行，优于 A2A3 两跳（核私有 yRefGm + atomic 回原）。
- 先跑 **duration-only gate**，对比 high-collision 与 no-collision speedup，再决定是否调 tileN。

边界识别（何时本 pattern 不触发）：

- 目标 y 无重复写回（单核单写者）、无跨核命中 → 不需 atomic，普通 DataCopyPad 即可。
- deterministic 需求 → 走 X10 per-core 私有槽 + 二阶段归约，不直写 atomic。

## 关联优化技巧（与哪些 techniques/ 技巧相关，互引）

- **techniques/X09-atomic-scatter-add-inplace**：本 pattern 的正向技巧侧。X09 讲「什么时候选 inplace scatter-add、A2A3 vs A5 落点差异、shape 驱动阈值、收益与负优化条件」；本 pattern（AC-035）讲「inplace scatter-add 怎么写不踩坑、踩了怎么识别」。二者成对：选型看 X09，落地纪律看 AC-035。
- **techniques/X10-deterministic-path-isolation**：确定性路径的正向技巧。当 batch 一致性诉求压倒性能时，X10 的 per-core 私有槽 + 二阶段归约是 atomic scatter-add 的确定性替代；非确定性诉求下 X10 是 AC-033 禁止的退路。
- **AC-033 ops_guided_finalize_routing_atomic_scatter**：姊妹 pattern。AC-033 讲 grouped_matmul_finalize_routing 类的「OPS-guided 数据流复刻 + second finalize 禁止路径 + collision stress 必测」整体结构；AC-035 讲其中的 atomic scatter-add 三件套微观纪律。debug finalize-routing 时两者同查。
- **AC-034 fp32_epilogue_multiply_order_relative_error**：FP32 epilogue 乘法顺序相对误差。AC-035 的 near-zero relative 差异判据依赖累加顺序，与 AC-034 的乘法顺序共同决定 scatter-add 容差，二者常合并排查。
- **AC-008 datacopypad_blocklen_byte_alignment**：DataCopyPad blockLen 字节对齐截断。AC-035 的 tail N 写回长度错与之混淆，先按字节对齐判（blockLen 非 32B 倍数 → AC-008）。
- **AC-012 multi_task_pipeline_drain**：MTE3 异步写回 UB 复用缺反向依赖。grouped_matmul_add `:357-358` 的 `MTE2_MTE3` flag 只覆盖正向，多 group 边界稀疏 mismatch 走 AC-012，不走 AC-035。
- **AC-016 mixed_aic_aiv_coreidx_crosscore_hang**：跨核 flag 配对失配致 hang/507014。1C2V 软 SyncAll 的 block 计数坑是 AC-035 规避 §2「v1.2 强化」要解决的根因；atomic scope 与跨核 flag 是两个独立维度，hang 走 AC-016，scope 污染走 AC-035。
- **AC-005 gm_forward_fence_sparse_attention**：prologue 初始化与 scatter-add 之间缺 sync 致 GM→UB→GM 首拍错位。AC-035 规避 §2 的 SyncAll 与 AC-005 的 fence 同源。
- **SIMT `asc_atomic_add` vs Vector `SetAtomicAdd`**：A5 SIMT 路径（`sparse_tensor_dense_mat_mul`、`moe_v2_expert_token_out_simt`）用内建 `asc_atomic_add(addr, val)` 线程粒度 RMW，scope 自洽不需三件套；A5 Vector / A2A3 Vector 路径用 `SetAtomicAdd<T>+DataCopyPad+SetAtomicNone` 三件套，scope 需手动夹。两者纪律同（预清零+SyncAll+collision stress），落地形态不同。
- **PA KV-cache 覆盖写 vs atomic-add**：`kv_rms_norm_rope_cache` 当前是覆盖写（`DataCopyPad` 写 k_cache/v_cache，`indexGm` 驱动 page offset），假设 index 不重复。若上层 PA 多 token 路由同 page 行（gmOffset 重复），覆盖写丢更新，需升级为 atomic-add；这是本 pattern 的「条件触发」边界，参 GQA/PA 写回类算子（gqa_group_head_writeback）的 index 唯一性假设。
