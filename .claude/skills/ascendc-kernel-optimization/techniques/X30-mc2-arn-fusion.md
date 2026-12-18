# MC2-ARN 通算融合 (matmul + AllReduce + Add + RmsNorm 5-mode 自适应)（X30）

> 簇 X30。Transformer FFN/residual 通路上的 `matmul → AllReduce → Add(residual) → RmsNorm` 四步序列，单独发会变成 4 个 kernel + 3 次 GM 往返（cube fixpipe 落 GM，HCCL 读 GM 做 reduce，结果落 GM，vector 再读 GM 做 add+norm）。本簇把这四步融进单 entry kernel：cube 算 mm，HCCL 在同核做 reduce-scatter/allreduce，vector 在同核做 add+rmsnorm，结果直接落 GM 不回中间 buffer。共性是按 N 维形状在 5 种 ARN 子模式（SPLIT_D/SINGLE_N/MERGE_N/MULTI_N/NORMAL）间自适应，inplace 变体让 norm 输出 y 直接覆盖 residual 内存。inplace、5-mode、bf16-bias 预升 fp32、atomic scatter-add 是该簇的四个独立优化面，分属不同算子但机制互证。

## 本质：硬件为什么需要 + 数学/算法原理 + 为什么有效（深挖）

### 硬件为什么需要

MC2 类算子跑在 MIX AIC/AIV 核型上。A2A3（Ascend910B1，`Ascend910B1.ini`：`ai_core_cnt=24` / `vector_core_cnt=48` / `ub_size=196608` / `l1_size=524288`）是 1 cube + 2 vector 配对；A5（Ascend950，`Ascend950DT_950x.ini`：`ai_core_cnt=8` / `vector_core_cnt=16` / `ub_size=253952` / `l1_size=524288`）是 CV-paired。

mc2 通算融合的硬件前提：

1. **cube 与 vector 同核 / 同核对**：cube 在 L0C 累加完 mm 结果后，fixpipe 可以落到本核对 vector 可见的 UB 或 GM，vector 立刻接 add+rmsnorm。无须跨核对搬运（不像 attention bmm2 需要 cross-core，见 X23）。
2. **HCCL 占用整核**：集合通信需要所有参与核同步，host tiling 必须调 `context_->SetScheduleMode(1)`（`matmul_all_reduce_tiling_950.cpp:228`、`matmul_all_reduce_tiling_910.cpp:111-112`）独占全核，否则网络挂死。这是 MC2 类算子的硬性前提，也是负优化点（独占下其他任务被阻塞）。
3. **UB 是 ARN 5-mode 选择的硬约束**：rmsnorm 需要把 `x*x → reduce → sqrt → div → mul` 的中间张量全部塞进 UB，UB 容量直接决定一次能处理多少行（rowFactor）和多少列（ubFactor）。`common_add_rms_norm_tiling.cpp` 用 `ascendcPlatform.GetCoreMemSize(UB, ubSize)` 拿到真实 UB 后，按 numCol × rowFactor 预算切模式。

### 数学/算法原理

ARN 计算的是残差归一化：

```
y = RmsNorm(x + residual)
   其中 x = AllReduce(mm(x1, x2))   # mm 出来的部分和跨卡 reduce_sum
RmsNorm(z) = z / sqrt(mean(z²) + eps) * gamma
```

四步串行里 reduce 与 sqrt 是固有串行点（reduce 必须跨全列聚合，sqrt 必须等 reduce 结果），但 add、gamma-mul、cast 可重叠。5-mode 的本质是**按 numCol（gamma 维，即 hidden size）与可用核数/UB，把 (numRow × numCol) 矩阵切成不同粒度的 tile，让 reduce 指令的启动开销被足够多的元素摊销**：

- **SPLIT_D**（numCol > UB 装不下整行）：按列切，UB 一次装一段列，多次 reduce 拼回。
- **SINGLE_N**（blockFactor==1，即每核只分到 1 行）：每核独立算自己那行，全核并行最大化，rstd 是单标量。
- **MERGE_N**（numColAlign ≤ 2000）：UB 装得下多行，一次 `ReduceSum` 处理 rowFactor 行，摊销 reduce 启动。
- **MULTI_N**（fp16 + numCol 16 对齐 + 大列宽）：用 `Gather` 把 per-row rstd 紧凑排，再 `Mul` 用 `src1BlkStride=0` 的 repeat 把一个 rstd 块广播到 numCol 元素。
- **NORMAL**：上述 rowFactor 算出来为 0（UB 装不下任何一行）时的兜底，逐行处理。

inplace 变体（`mm_allreduce_add_rms_norm_910_general.h:87`）：`ArnGmAddrs = {residualGM, gammaGM, yGM, normOutGM}` 四字段，inplace 时 yGM 指针直接等于 residualGM，norm 输出覆盖 residual，省一份 GM 输出张量。

### 为什么有效

1. **省 3 次 GM round-trip**：单 kernel 内 cube→HCCL→vector 全在核内/核间共享 GM 区，不落中间 GM 张量。GM 往返走 L2/DDR 单次数百 cycle，FFN 每层都发，累计显著。
2. **省 3 个 kernel launch**：host→device launch 开销（aclnn executor 的 GetKernel/tiling/init/finalize）从 4 份压成 1 份。
3. **inplace 省 residual 显存**：大 batch × 大 hidden 的 residual 张量是 GB 级，inplace 省一份分配 + 一次大块 CopyOut。
4. **MERGE_N/MULTI_N 摊销 reduce**：reduce 指令有固定启动开销，小 numCol 时单行 reduce 利用率低；多行批处理让该开销被 rowFactor 行摊销。
5. **cube/vector tile 接力（GetCurFinishedCnt 轮询）**：vector 侧轮询 HCCL Query 返回的 finished count，cube 产出多少 tile vector 处理多少，重叠 cube 计算与 vector 后处理（`add_rms_norm_kernel.h:56-89`）。

## 跨算子呈现

| 算子 | 类 | arch | 本算子呈现/变体 | 触发条件 | file:line |
|------|------|------|----------------|----------|-----------|
| inplace_matmul_all_reduce_add_rms_norm | mc2 (matmul-allreduce + add + rmsnorm fusion) | A2A3（本仓源码仅 arch22；A5 路径未见本仓源码，cluster JSON 标 A5 待核） | inplace 输出：y 写回 residual 内存。`ArnGmAddrs = {residualGM, gammaGM, yGM, normOutGM}`，inplace 时 yGM 指针=residualGM | inplace 变体（def.cpp 算子名带 Inplace） | `mm_allreduce_add_rms_norm_910_general.h:87` |
| inplace_matmul_all_reduce_add_rms_norm | mc2 | A2A3（+A5 待核） | ARN 5-mode 按 numCol/numRow/dtype 自适应分 SPLIT_D/SINGLE_N/MERGE_N/MULTI_N/NORMAL；rowFactor==0 回退 NORMAL | 所有非量化 MRN/IMRN；tiling 按 numCol/blockFactor/对齐 选模式 | `common_add_rms_norm_tiling.cpp:222-246`（modeKey 选择 + 回退 NORMAL 在 :241-245） |
| inplace_matmul_all_reduce_add_rms_norm | mc2 | A2A3（+A5 待核） | cube/vector tile 接力：block0 轮询 HCCL GetCurFinishedCnt 写 rcvCntGM，DataCacheCleanAndInvalid flush，其他核 SyncAll 后读；tile/tail 双 ARNKey 动态切 | AddRmsNormKernel.ComputeAddRmsNorm 全场景 | `add_rms_norm_kernel.h:56-89`（while 循环）；`:64-69`（DataCacheCleanAndInvalid CACHELINE_OUT flush/invalid） |
| inplace_matmul_all_reduce_add_rms_norm | mc2 | A2A3（+A5 待核） | V_S/S_V 取 rstd 标量：ReduceSum 后 GetValue 回 scalar，S_V 广播 Muls；HardEvent V_S/S_V 配对 SetFlag/WaitFlag | SINGLE_N 模式（blockFactor==1） | `add_rms_norm_single_n.h:123-129`（V_S Set/Wait + GetValue + S_V Set/Wait） |
| inplace_matmul_all_reduce_add_rms_norm | mc2 | A2A3（+A5 待核） | 单 entry 按 TILING_KEY 分发 struct，符合单入口合同；多 struct 共享 ARN kernel | REGISTER_TILING_FOR_TILINGKEY 多 struct | `inplace_matmul_all_reduce_add_rms_norm.cpp:73-77` |
| matmul_all_reduce_add_rms_norm | mc2 (MatMul + AllReduce + Add + RmsNorm fusion) | A2A3（本仓源码仅 arch22） | 同上 5-mode 自适应（与非 inplace 共享 tiling/kernel） | 同上 | `common_add_rms_norm_tiling.cpp:222-246` |
| matmul_all_reduce_add_rms_norm | mc2 | A2A3 | MERGE_N BroadCast 复用 tmpBuf_：gamma 广播(1,N)→(rowFactor,N) 与 rstd 广播(calc_row_num,1)→(calc_row_num,N) 复用同一 `tmpBuf_` | MergeN 分支 | `add_rms_norm_merge_n.h:63`（InitBuffer tmpBuf_）；`:174-183`（BroadCastGamma 用 tmpLocal）；`:219-222`（rstd BroadCast 用 sharedTmpLocal） |
| matmul_all_reduce_add_rms_norm | mc2 | A2A3 | MULTI_N Gather + 段式 repeat：Gather 把 per-row rstd 从 [rowFactor,8] 紧凑排，再用 `src1BlkStride=0`（Mul 第 3 参数 0）的 repeat 分段广播 | MultiN 分支（fp16 + numCol 对齐 + 大列宽） | `add_rms_norm_multi_n.h:213`（Gather rstd）；`:220-221`（Mul `{1,1,0,...}` src1BlkStride=0 广播）；`:179`（Muls avgFactor） |
| matmul_all_reduce_add_rms_norm | mc2 | A2A3 | bias bf16→fp16 预转换（PreProcForBiasOnVector）：Process 开头 BF16 时把 bias 在 vector 侧预转，喂给 cube | ORIG_DTYPE_X1==DT_BF16 | `mm_allreduce_add_rms_norm_910_general.h:50-52`（Process 开头 `#if (ORIG_DTYPE_X1 == DT_BF16) PreProcForBiasOnVector()`） |
| matmul_all_reduce | mc2 (MatMul-Communication 融合；base aclnnMatmulAllReduce 主路径) | A2A3 + A5（arch22 + arch35） | bias bf16→fp32 预处理：AIV0 把 bias cast fp32 写 workspace，biasGM 重定向 workspace | ORIG_DTYPE_X1==DT_BF16 且 biasLen>0；biasLen==0 直接 return | `matmul_all_reduce_base.h:87-101`（PreProcForBiasOnVector BF16 门控 + CastBF16OnAiv0 + biasGM 重定向）；`:90`（biasLen==0 return）；`common.h:283-333`（CastBFtoFloatOnAiv0：仅 AIV0 执行 + 分块 cast） |
| matmul_all_reduce | mc2 | A2A3 + A5 | A2A 路径 needPad 检测：M%rankDim≠0 时需 pad + GmUbGmCopy 去 pad | M 非卡数倍数 | `matmul_all_reduce_based_a2a_rs_ag.h:160-165`（CalcNeededPad：tilePad/tailPad → needPad_）；`:256-264`（needPad 时 AIV DataCopy 去 pad） |
| matmul_all_reduce | mc2 | A2A3 + A5 | SetScheduleMode(1) 独占全核（batch_mode=1）：SyncAll/HCCL 需所有核同步 | 全场景（A2A3 + A5 都设） | `matmul_all_reduce_tiling_950.cpp:228`（A5）；`matmul_all_reduce_tiling_910.cpp:111-112`（A2A3 batch_mode=1） |
| allto_all_all_gather_batch_mat_mul | mc2 (AllToAll+AllGather+BatchMatMul) | A2A3（本仓源码仅 arch22；cluster JSON 标 A5 待核） | bf16→fp32 中间精度 + 分支化 act/bias：BF16 或 SILU 时分配 xCastTmp(f32)+actCastOutTmp(f32)，Cast→fp32 做 bias Add + 激活再 Cast 回；FP16+非 SILU 走 half actOutTmp 省一次 cast | IsNeedBias \|\| actType≠NONE，且 (BF16 \|\| SILU) | `allto_all_all_gather_batch_mat_mul.h:242-247`（BF16/SILU 分配 fp32 tmp）；`:248-251`（else 分配 half tmp） |
| allto_all_all_gather_batch_mat_mul | mc2 | A2A3（+A5 待核） | 无 bias 无激活快路径：直接 DataCopyPad 拷出跳过全部 V 计算（cast/add/act） | `!IsNeedBias && actType==NONE` | `allto_all_all_gather_batch_mat_mul_shard_h.h:884-894`（no-bias/no-act 跳过 V）；`:902-912`（BF16 cast fp32 + bias Add） |
| batch_mat_mul_reduce_scatter_allto_all | mc2 (BatchMatMul→ReduceScatter→Add→AlltoAll) | A2A3（+A5 待核） | BF16 bias Add 走 FP32 中间：rsOutCastTmp(f32) 分配，Cast→FP32 Add→Cast 回；FP16 路径直接 Add 不 Cast，NEED_BIAS constexpr 编译期裁掉 | X_T==bfloat16_t 且 NEED_BIAS | `batch_mat_mul_reduce_scatter_allto_all_shard_zero.h:279-281`（BF16 分配 rsOutCastTmp f32）；`batch_mat_mul_reduce_scatter_allto_all.h:890-903`（BF16 cast→Add→cast）；`:904-912`（FP16 直接 Add） |
| grouped_matmul_add | gmm | A2A3（本仓源码 arch35；cluster JSON 标 A2A3，A5 用 cGlobal 原子累加不走此模式） | workspace + AtomicAdd inplace 输出：cube 结果先落 yRefGm（per-block workspace），再 DataCopyPad + SetAtomicAdd scatter-add 回 yGm[outOffset]，省完整 contrib workspace + second finalize pass | A2A3 全场景（groupType=K 分组） | `grouped_matmul_add.cpp:347-365`（yGm.SetGlobalBuffer + IterateAll + DataCopyPad tensorIn + SetAtomicAdd/SetAtomicNone + DataCopyPad yGm[outOffset]）；`:357-358`（MTE2_MTE3 flag） |
| fused_quant_mat_mul | nn-matmul (fused quant matmul + epilogue activation) | A5（arch35） | bias dtype 模板化（BiasMode）：GetBiasMode 把 bias BF16/FP16 编进 tilingKey（CUBE_BIAS_BF16_TEMPLATE=1 / CUBE_BIAS_FP16_TEMPLATE=2），让 cube 直接吃该 dtype bias 省一次 cast；INT8/FP32 bias 走 EXCLUDE(0) 不进模板 | arch35 ReLU 路径 bias 为 BF16/FP16 时 | `quant_batch_matmul_v3_tiling_util.cpp:199-216`（GetBiasMode + CUBE_BIAS_BF16/FP16_TEMPLATE）；`fused_quant_matmul_asw_tiling.cpp:175`（bias 默认 DT_INT32 → 恒 EXCLUDE，模板化实际未启用） |

## shape 驱动选择（阈值 + 为什么）

ARN 5-mode 选择在 `common_add_rms_norm_tiling.cpp:215-246`（`SetAddRmsNormTilingData`），纯按 numCol/numRow/dtype/UB：

```
numColAlign = CeilDiv(numCol, 16) * 16          # BLOCK_ALIGN_NUM=16
ubFactor    = UB_FACTOR_B16(12288) / B32(10240) # 默认 dtype 选
modeKey 选择（按优先级，第一个命中即用）：
  (1) numCol > ubFactor                         → K_SPLIT_D (1)
      ubFactor 改 B16_CUTD(12096)/B32_CUTD(9696)，按 colTileNum 重算
  (2) blockFactor == 1                          → K_SINGLE_N (3)   # 每核 1 行
  (3) numColAlign <= SMALL_REDUCE_NUM(2000)     → K_MERGE_N (2)
      rowFactor = ubSize / (numColAlign * weight + COL_ALIGN_SIZE)
      weight = (fp32?24:18)                     # fp32 多一份中间精度
  (4) dataType==FP16 && numCol==numColAlign     → K_MULTI_N (4)
      rowFactor = (ubSize - 1024 - 256 - numColAlign*2) / (numColAlign*16 + 64)
      若 rowFactor == 0                         → 回退 K_NORMAL (0)，rowFactor=64, ubFactor=B16
  (5) 都不命中                                  → K_NORMAL (默认)
```

为什么这套阈值：

- **SPLIT_D 阈值 = UB_FACTOR（12288/10240）**：单行 numCol 元素 > UB_FACTOR 时一次装不下整行，必须按列切。UB_FACTOR 是"单行单次 reduce 能装的元素上限"，留余量给 sqx/tmp/gamma 同驻。
- **SINGLE_N 触发 = blockFactor==1**：blockFactor = numRow / numCore（每核分到的行数）。blockFactor==1 意味着行多到每核只 1 行，此时 MERGE_N 的 rowFactor 摊销失去意义（每核就 1 行），干脆全核并行每核算自己那行，rstd 单标量。`SINGLE_N_BUFFER_SIZE=195584`（`(192-1)*1024`，`add_rms_norm_single_n.h:23`）接近 A2A3 UB 192KB 上限，留 1KB 余量。
- **MERGE_N 阈值 = numColAlign ≤ 2000**：2000 列 × 16B 对齐 ≈ 32KB/行，UB 装得下多行，rowFactor = UB/(每行开销) 把 reduce 启动开销摊到 rowFactor 行。fp32 的 weight(24) 比 bf16/half(18) 大，因为 fp32 中间张量多一份。
- **MULTI_N 触发 = FP16 + numCol 16 对齐**：需要 Gather + `src1BlkStride=0` repeat 技巧，这只在 fp16（元素 2B，16 元素 = 32B = 1 block）且 numCol 整 block 时才成立。bf16 虽然也 2B 但 cast 往返抵消（无 tilingKey 34）。
- **rowFactor==0 回退 NORMAL**：UB 太小或 numCol 太大算出 rowFactor=0，`K_MULTI_N` 分支显式回退 `K_NORMAL`（`:241-245`），避免除零和 UB 不足。

## 实现变体对比（A2A3 vs A5 / 算子间）

| 维度 | A2A3 (arch22, 910B) | A5 (arch35, 950) | 备注 |
|------|---------------------|------------------|------|
| 核型 | 1C2V（`ai_core_cnt=24`/`vec=48`）MIX_AIC_1_2 | CV-paired（`ai_core_cnt=8`/`vec=16`） | A2A3 SyncAll count = usedCoreNum×GetSubBlockNum(=2)；A5 = aicCoreNum |
| UB | 196608 B | 253952 B | A5 多 56KB，rowFactor 算出来更大，MERGE_N/MULTI_N 更易命中 |
| L1 | 524288 B | 524288 B | 同 |
| ARN kernel 源码 | `op_kernel/arch22/*.cpp` 存在（inplace + 非 inplace） | 本仓未见 arch35 ARN cpp（cluster JSON 标 A5 待核） | matmul_all_reduce 有 arch35，ARN 暂仅 arch22 |
| SetScheduleMode(1) | `matmul_all_reduce_tiling_910.cpp:111-112` batch_mode=1 | `matmul_all_reduce_tiling_950.cpp:228` | 都强制独占全核 |
| atomic scatter-add（grouped_matmul_add） | 用 SetAtomicAdd + DataCopyPad scatter 回 yGm | 直接 cGlobal 原子累加，不走 atomic | A5 路径性能优于 A2A3（cluster JSON neg_when） |
| bias bf16→fp32 预处理 | matmul_all_reduce: `CastBFtoFloatOnAiv0`（仅 AIV0） | 同机制 | ARN 的 bias 是 bf16→fp16（`mm_allreduce_add_rms_norm_910_general.h:50-52`），matmul_all_reduce 是 bf16→fp32（`matmul_all_reduce_base.h:96`），粒度不同 |

算子间变体：

- **inplace vs 非 inplace**：唯一差别是 `ArnGmAddrs.yGM` 是否 = `residualGM`（`910_general.h:87`）。kernel/tiling 完全共享，5-mode 选择一致。
- **bias 预转换粒度**：matmul_all_reduce 升 fp32（cube 累加 bf16 bias 精度损失大）；ARN 升 fp16（cube 路径 bias 是 fp16，喂 cube 前对齐）；fused_quant_mat_mul 编进 tilingKey 模板（cube 直接吃 BF16/FP16）。三者都是"vector 侧预处理 bias 喂 cube"，但目标 dtype 因 cube 接口而异。
- **MULTI_N vs SINGLE_N 广播**：SINGLE_N 用 `V_S GetValue` + `S_V Muls` 标量广播（rstd 单标量）；MULTI_N 用 `Gather` + `Mul src1BlkStride=0` repeat 批广播（rstd 多行）。前者每行 1 个 rstd，后者 rowFactor 行一起。
- **5-mode dispatch 共享**：inplace_matmul_all_reduce_add_rms_norm 与 matmul_all_reduce_add_rms_norm 共享同一份 `common_add_rms_norm_tiling.cpp` 和同一套 `add_rms_norm_*.h` kernel，仅 entry cpp 不同。

## 收益

- **kernel launch**：4 → 1（matmul/AllReduce/Add/RmsNorm 单 entry）。
- **GM round-trip**：3 次（cube→GM, HCCL→GM, vector←GM）压成核内/共享区传递。
- **residual 显存**：inplace 省一份输出 GM 张量分配 + 一次大块 CopyOut。
- **reduce 摊销**：MERGE_N 让小 numCol（≤2000）也能用 rowFactor 行批 reduce；MULTI_N 用 stride Mul 一次广播多行 numCol。
- **cube/vector overlap**：GetCurFinishedCnt 轮询让 vector 不等 cube 全部产完才开始，tile 级接力。
- **grouped_matmul_add**：省完整 contrib[M,N] workspace + second finalize pass，直接 atomic scatter-add 回原 y。

## 负优化条件

- **MERGE_N/MULTI_N rowFactor==0 强行用**：会 UB 不足或除零。tiling 已在 `:241-245` 显式回退 NORMAL，但若手动改 rowFactor 公式分母（`numColAlign*16+64`）算错会除零。对应 AC-001（UB 容量超）。
- **MULTI_N 误用于 bf16 或 numCol 非 16 对齐**：`src1BlkStride=0` repeat 技巧失效，stride 不对齐导致数据错位。bf16 因 cast 往返抵消（无 tilingKey 34）故不启用。
- **inplace 误用于上游仍读旧 residual**：inplace 把 y 写回 residual 内存，若上游（如另一个并行分支）还需读旧 residual 会读到被覆盖的 norm 输出。此时必须走非 inplace `MatmulAllReduceAddRmsNorm`。
- **grouped_matmul_add atomic 串行化**：同一 (mIdx,nIdx) block 被多核并发命中时 SetAtomicAdd 串行化，性能下降。A5 用 cGlobal 原子累加避开。对应 AC-035。
- **SetScheduleMode(1) 独占副作用**：MC2 类算子独占全核期间其他任务阻塞，吞吐降低。仅 MC2 类必须，非 MC2 不要照搬。
- **needPad 触发额外 GM→GM**：M 非卡数倍数时 A2A 路径多一次全量 DataCopy（`a2a_rs_ag.h:256-264`）。修法是上层 pad M 到卡数倍或选 AllReduce 单段。
- **HCCL_BUFFSIZE 误调**：默认 200MB window，设小（如 100MB）强制多 tile 走 OUTPUT buffer 增拷贝；设大需确保显存。仅 tileSendOff+tailSendOff 接近边界时调整有意义。
- **MC2_DEBUG_ONLY_AICPU 误开**：debugMode==ONLY_AICPU 走纯 AICPU 通信路径绕过 cube/vector，失去 calc-comm overlap，仅定位用。
- **5-mode dispatch 不配平**：tail 与 tile 用不同 ARNKey（大 M 走 NORMAL，小 tail 走 SINGLE_N），若 tiling 没分两份（`add_rms_norm_kernel.h:81,90`）会越界。

## debug 失效模式（related_negopt AC-0xx）

- **AC-016（MIX AIC/AIV coreIdx + SyncAll 计数）**：1C2V 下 GetBlockIdx() 非稳定业务 core id，SyncAll count = usedCoreNum×GetSubBlockNum(×2)，不匹配会 507014 timeout/hang。inplace ARN `SetBlockDim=aicCoreNum 且 batch_mode=1`（父 tiling.cpp:174-178）正是为满足 SyncAll；改 tiling numBlocks 不配平 `aic*2>=numBlocksOfArn` 会 hang。`allto_all_all_gather_batch_mat_mul` TransposeBefore/AfterBMM 用 GetBlockIdx 分核（h:686/811/926）未做 GetSubBlockNum 归一，若 transpose 行切分与 HCCL handle 跨 sub-block 不配对表现为 timeout/507014/挂死。`batch_mat_mul_reduce_scatter_allto_all` 同（`.cpp:56` KERNEL_TYPE_MIX_AIC_1_2 + 大量 SyncAll）。
- **AC-038（FetchEventID 内层循环复用）**：`allto_all_all_gather` TransposeBeforeBMMShardC(h:865-873)/ShardH(shard_h.h:761-769)/TransposeAfterBMM(h:988-992) 内 while 循环每轮 FetchEventID 做 SetFlag/WaitFlag，loop 次数随 tileCnt×tileLen 增长，event id 复用/状态残留→timeout。ARN single_n.h ProcessFp16 内 FetchEventID 多次（MTE2_V/V_MTE2/V_MTE3/MTE3_V/V_S/S_V），单次 Process 不在长循环内安全，改造多行循环须注意。
- **AC-008（DataCopyPad blockLen 32B 字节对齐截断）**：`allto_all_all_gather` TransposeBefore/AfterBMM 全用 DataCopyPad+DataCopyExtParams，blockLen=dataCnt*dataLen1，尾块非 32B 对齐时末尾行丢失。`grouped_matmul_add` blockLen=curSingleN*sizeof(CT)，curSingleN 非 8(32B/4B)倍数时 yGm 末列丢字节。
- **AC-012（MTE3 异步写回 UB 复用需反向依赖）**：`allto_all_all_gather` transposeTmp/xTmp 单 TBuf 复用（h:237），while 循环内 DataCopyPad 写 GM 后复用同 buffer（h:870-873），i>1 时 SetFlag(MTE3_MTE2) 建立反向依赖（h:865-869）；跨 task 边界若 MTE3 未排空下一 task InitTpipe 覆盖 buffer，稀疏不规则 mismatch。`batch_mat_mul_reduce_scatter_allto_all` Shard0 ReshapeAfterBmm/AddTranspose 同（shard_zero.h:731-738,818-875）。
- **AC-029（bias FP32 预转换 C2V epilogue）**：`allto_all_all_gather` bf16 路径 Cast(xCastTmp,xTmp,f32) 后 Add bias（h:1010-1020），bias 经 DataCopyPad(biasTmp) 进 UB（h:994-996），MALIGN 与 biasCnt 不一致偏移错位，仅 with-bias case 失败。`fused_quant_mat_mul` 带 bias BF16 同。修法是先在 pybind/wrapper 边界把 BF16 bias 转 FP32 contiguous 再让 Vector 消费。
- **AC-020（910B2 GELU Erf/Tanh 手写多项式）**：`fused_quant_mat_mul` arch22 GELU 路径须手写 gelu_erf 有理多项式（erf=x*P(x²)/Q(x²), clip[-3.92,3.92]）+ gelu_tanh exp 公式（clip[-8.8,8.8]），910B2 不支持原生 Erf/Tanh API。
- **AC-034（fused fp32 epilogue 乘法顺序须对齐 golden）**：`fused_quant_mat_mul` 反量化 epilogue `(int32*scale)*(pertoken*logit)` vs `((int32*scale)*pertoken)*logit`，near-zero 上 max_abs~1e-6 但 max_rel 放大，须按 golden.py 顺序逐步乘不预合并标量。
- **AC-022（grouped_matmul LLM tile retune）**：`grouped_matmul_add_tiling.cpp:29-38` BEST_BASEN=256/MAX_BASEM=256/BEST_L1_PARTA=128KB 硬编码经验值，LLM 大 shape（M=512/1024, K=1024+, N=2560+）tile 循环过多，须补扫参验证。
- **AC-037（scalar_setvalue 跨 pipeline 同步）**：`add_rms_norm_single_n.h:123-129` V_S GetValue 取 rstd 标量 + S_V Muls 广播，scalar pipe 与 V/MTE pipe 不同序列，V_S/S_V HardEvent 必须配对 SetFlag/WaitFlag，否则首轮失败第二轮通过/stale data。
- **AC-005（WholeReduceSum AIC/AIV 核型分支）**：`rms_norm_base.h:66-72` / `reduce_common.h:49-55` 强制 `__CCE_AICORE__==220 且 g_coreType==AIV` 才调 WholeReduceSum，误把 AIC 也调会在 cube core 上无 vector reduce 单元导致挂死/结果错误。ARN 全在 AIV 跑故正确。
- **DataCacheCleanAndInvalid 跨核共享 GM 计数**：`add_rms_norm_kernel.h:64-69` block0 写 rcvCntGM 后须 CACHELINE_OUT flush，其他核读前须 invalid。漏 flush/invalid → vector 读到旧 count 漏处理 tile 或 busy-loop。
- **AC-045（mix_multi_entry key metadata mismatch）**：本簇各 ARN 算子单 entry 按 TILING_KEY 分发 struct（`inplace...cpp:73-77`），符合单入口合同。若拆成多 `__global__` entry 须保证 host func_key 与 AIC/AIV metadata 一一对应，否则只 cube raw 生效 AIV epilogue 不生效。

## 硬件约束（ini 真值）

来源：`./AscendC_platform/*.ini`（CLAUDE.md §3.3：原始数字真值只认 ini）。

| SoC | ini | ai_core_cnt | vector_core_cnt | ub_size | l1_size | memory_size | 核型 |
|-----|-----|-------------|-----------------|---------|---------|-------------|------|
| A2A3 (910B1) | `Ascend910B1.ini` | 24 | 48 | 196608 | 524288 | 68719476736 (64GB) | 1C2V MIX_AIC_1_2 |
| A2A3 (910B2C) | `Ascend910B2C.ini` | 24 | 48 | 196608 | 524288 | — | 同 |
| A5 (950x) | `Ascend950DT_950x.ini` | 8 | 16 | 253952 | 524288 | 25769803776 (24GB) | CV-paired |

与 ARN 相关的硬约束：

- **UB 是 5-mode 选择的硬上界**：A2A3 196608 B，`SINGLE_N_BUFFER_SIZE=195584`（`add_rms_norm_single_n.h:23`）占满 99.5%，留 1KB 余量；A5 253952 B 多 56KB，rowFactor 更大。
- **ai_core_cnt 决定 SyncAll 计数与 SetScheduleMode(1) 独占范围**：A2A3 24 cube + 48 vector（1C2V，SyncAll count=48）；A5 8 cube + 16 vector（CV-paired）。
- **l1_size 512KB 同代一致**：cube tile 在 L1 的 baseM/baseN 预算（grouped_matmul_add BEST_L1_PARTA=128KB）以此为界。
- **HCCL window 默认 200MB**（`base.cpp CalcBufferTypeByWindowSize`），超 `memory_size` 自动降级 OUTPUT buffer，tileSendOff+tailSendOff 接近边界时调 HCCL_BUFFSIZE。
