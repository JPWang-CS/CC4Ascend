# workspace_per_core_allocation（AC-001）

多核并发写 GM workspace 的 kernel 必须按**物理核**分区，每核以 `coreIdx * WS_PER_CORE`（或 `blockIdx * perCoreSize`，当 `usedCoreNum == blockNum` 时等价）偏移访问独占区。若 host 按 `totalBlocks`（逻辑任务块数）分配、或 kernel 按"会膨胀的逻辑维度"偏移，当 `totalBlocks > usedCoreNum` 时多个逻辑块映射到同一物理核，共享同一段 workspace——多核并发写互相覆盖。Cube+Vector 融合类（AIC 写 / AIV 消费）表现为**跨 batch/head 互相污染**；纯向量/标量类（每核独立输出）表现为多核写同地址段。

本篇是跨算子专篇（attention ring-buffer / MoE 多核分桶 / 量化 matmul split-K / MC2 ARN / 稀疏 / MHC 全覆盖），与各算子类目录内同 pattern 条目同源不重复。

## pattern 本质（什么失效、为什么——硬件/算法根因）

### 硬件根因：物理核调度 vs 逻辑块划分

AI Core 是按**物理核索引（coreIdx）**调度的：同一物理核在不同 task 轮次会被分配多个逻辑 block。`GetBlockIdx()` 返回的是**逻辑 block id**，不是物理核 id。当：

```
totalBlocks（逻辑任务块数）  >  usedCoreNum（实际启动物理核数）
```

时，多个逻辑 block 会轮流落到同一物理核上执行。若 workspace 按 `blockIdx * WS_PER_BLOCK` 偏移：

- 物理 core0 先后执行 block0、block8、block16……它们写的 workspace 区不重叠，但**与 AIV 侧按 coreIdx 读的区域错位**。
- AIC 写完 block0 的结果，还没被对应 AIV 消费，block8 又覆盖写同一物理区——AIV 读到的是最后一轮的残留，或与别的 batch/head 串味。

正确做法是把 workspace 划成 `usedCoreNum` 段，每核用**同一** `wsBase = workspace + coreIdx * WS_PER_CORE`，AIC 与 AIV 共享该段（参考 flash_attention 的 AIC/AIV workspace 分别独立、均按 `usedCoreNum` 分配的布局）。这样同一物理核的多轮 block 复用同一段 workspace，AIC↔AIV 交接在核内闭环，不跨核串味。

### 算法根因：ring-buffer + dbWorkspaceRatio 叠加

ring-buffer workspace 常叠 `dbWorkspaceRatio=2` 双缓冲：每核占 `dbWorkspaceRatio * coreGroupNum * perGroupSize`。偏移基址须满足两条件：

1. **核间隔离**：`coreIdx` 维度 stride = `dbWorkspaceRatio * coreGroupNum * perGroupSize`，保证相邻物理核 workspace 不重叠。
2. **核内双缓冲槽隔离**：同一核内 slot0/slot1 用 `cubeDbIdx = cubeLoop++ & (dbWorkspaceRatio-1)` 翻转偏移，`CrossCoreSet/WaitFlag` 的 flag id 也带 `(idx + 1) % dbWorkspaceRatio` 防"等上轮"与"等本轮"撞号。

host 分配总 size 必须按 `maxGroupNum = aicNum / (headDim / dBaseSize)` 算最大核组数，再 ×`dbWorkspaceRatio`——少乘任一维度即整核越界写跨核区。

### 算法根因（变体）：needCoreNum 与 aivNum 解耦后膨胀

MoE 类 sort/src-to-dst 算子的 `needCoreNum` 由数据量（`4^ceil(log4(total/perCoreElements))` 或 `ceil(total/perCoreRows)`）推导，**与 aivNum 物理核解耦**。若 tiling 算出的 `needCoreNum > aivNum`，多个逻辑 block 仍会映射到同一物理核，按 `blockIdx * perCoreRows` 偏移的 workspace 段会互相覆盖。正确做法是 host 在算完后 cap `needCoreNum = min(needCoreNum, aivNum)`（moe_init_routing `tiling.cpp:394` 形式），把逻辑核数锁回物理核上限——这是 MoE 类与 attention 类同根（核数解耦）不同症（无 ring-buffer、无 AIC/AIV 分裂）的变体。

### 与 coreIdx 折算的合同关系

workspace 分区正确的前置是 **coreIdx 折算正确**（AC-016）。MIX 1C2V 下 `GetBlockIdx()` 不是稳定业务核 id，AIC 与其 2 个 AIV 各占一个 block id——若 AIC/AIV 各自用裸 `GetBlockIdx()` 算 workspace 偏移，会落到不同段，AIC 写的区 AIV 永远读不到。必须 `coreIdx_ = GetBlockIdx() / GetSubBlockNum()` 让 AIC/AIV 收敛到同一业务核 id，再用同一 `wsBase`。**coreIdx 折算错则 workspace 分区必错**——这是 AC-001 与 AC-016 的硬合同。

## 跨算子命中点

### attention 类（AIC/AIV ring-buffer 互写）

| 算子 | 类 | 命中分支 file:line | 失效模式 |
|---|---|---|---|
| flash_attn | attention（FlashAttention, non-quant GQA, A5-only Regbase） | A5 Regbase MIX AIC/AIV CrossCore flag 全路径；workspace 按 `usedCoreNum` 分区（AIC/AIV workspace 分别独立） | host 按 `totalBlocks` 分配 → 多逻辑块映射同物理核共享 workspace → AIC/AIV 数据竞争互覆盖 |
| fused_infer_attention_score | attention（antiquant V→C→V 三阶段交接：V 反量化→C QK→V softmax/PV） | antiquant 路径 Vec 侧反量化 scale/offset 搬运；flag/slot 不配平或裁剪 subValidM 即 hang | workspace 按 coreIdx 分区错 + flag/slot 不配平 → V→C→V 三阶段交接数据串味或挂死 |
| quant_compressor | attention（workspace 分核分区 + dbWorkspaceRatio 双缓冲） | `InitWorkspace` `quant_compressor_kernel.h:392-417`（每核 `curGroupIdx * mm1KvResSize` 偏移 `:398`，dbRatio × coreGroupNum × mm1KvResSize 总段 `:399`）；`CalcWorkSpace` `quant_compressor_tiling.cpp:250-268`（`maxGroupNum = aicNum_ / (headDim / dBaseSize)` `:253`，总 size = mm1KvResSize × maxGroupNum × dbRatio `:256`）；host 强制 `SetScheduleMode(BATCH_MODE_SCHEDULE)` `tiling.cpp:936` | host 分配 workspace 不足（少乘 maxGroupNum 或 dbRatio）或 kernel 偏移越界 → AIC 写跨核区污染 AIV 消费 |

### MoE 类（多核分桶 sort/src-to-dst/grad，无 ring-buffer）

| 算子 | 类 | 命中分支 file:line | 失效模式 |
|---|---|---|---|
| moe_init_routing | moe（routing 排序/展开/gather） | `MoeSortMultiCore` `moe_sort_multi_core.h:132/139`（`srcWsGm = workspaceGms[idx][blockIdx*coreOffset+loopOffset]`）/`:321-327`（`workspaceGms[0]/[1]` 按 `coreNum*INT32_ONE_BLOCK_NUM` 偏移分段）；`MoeSrcToDstOp` `moe_src_to_dst_op.h:154-155`（`expandDstToSrcRowGm = workspace + blockIdx*perCoreRows`）；`MoeGatherOut` `moe_gather_out.h:185/188/193`（inputActivations/expandSrcToDstRow 按 `blockIdx*perCoreRows`/`blockIdx*perCoreK*n` 偏移）；host cap `moe_init_routing_tiling.cpp:394`（`needCoreNum = min(needCoreNum, aivNum)`）/`:480`（`perCoreRows = ceil(totalLength/aivNum)`） | `needCoreNum` 由 `4^ceil(log4(...))` 推导与 aivNum 解耦——若破 `:394` cap（needCoreNum>aivNum），多逻辑 block 映射同物理核，`blockIdx*perCoreRows` 偏移段互相覆盖 |
| moe_token_unpermute_with_routing_map_grad | moe（routing/permutation 反向梯度） | `Init` `moe_token_unpermute_with_routing_map_grad_base.h:240`（`coreIndex = GetBlockIdx()`）/`:259`（`probGradGm.SetGlobalBuffer(probs_grad)`）/`:262-267`（`rowIdMapStartOffset = coreIndex*rowIdMapEachCore`、`unpermutedOutputDStartOffset = coreIndex*tokenNumEachCore` 按 former/tail 分核切）；prob_not_none 模板 `..._prob_not_none_drop_pad_false.h:92`（`Fill(probGradInitGm, probGradSize, 0)` 整段清零，单核主导清零非分核） | `probGradGm` 是多核并发写，必须按 `unpermutedOutputDStartOffset`（coreIndex 切）分段；若误整段 InitOutput 不分核、或多核并发清零同段 → 多核写同地址覆盖（注：本仓无 `prob_true.h`/分核 Fill 路径，清零走 `:92` 整段 Fill） |
| moe_distribute_combine_v2 | mc2（MoE Combine / AllToAllV 收端聚合，A5 SplitCoreCal 多核并发） | `maskCalcWorkspaceGM_ = workspaceGM + coreIdx_ * MASK_CALC_NEED_WORKSPACE` `moe_distribute_combine_v2_a5_mte.h:538`（`coreIdx_ = GetBlockIdx()` `:537`）；`maskCalcWorkspaceGM_` 声明 `:174`；`coreIdx_` 声明 `:202` | A5 SplitCoreCal 后多核并发，若 workspace 按 `totalBlocks` 分配会致 mask 计算区互相覆盖。本算子已正确用 `coreIdx_`，但任何重构改 dispatch 数（>aivNum）时需复核（注：JSON manifestation 标 v3，实际符号/file:line 在 v2 仓；v3 的 `moe_distribute_combine_v3_tiling_a5.h` 无此路径） |

### 量化 matmul / 稀疏 / MC2-ARN / MHC 类

| 算子 | 类 | 命中分支 file:line | 失效模式 |
|---|---|---|---|
| quant_batch_matmul_v3 | nn-matmul（量化批量矩阵乘 + dequant epilogue） | split-K / ATOMICLEAN 路径 `singleOffset = Max(singleTimeM,baseM)*Max(singleTimeN,baseN)*sizeof(int32_t)` `quant_batch_matmul_v3_bf16.h:90-92`；`mm.SetWorkspace(workSpace + blockIdx*singleOffset, singleOffset)` `:92` | workspace 按 `totalBlocks` 分配致多 block 映射同核数据竞争；本算子已按 `blockIdx*singleOffset` 偏移规避 |
| sparse_tensor_dense_mat_mul | nn-matmul（稀疏-稠密 scatter-add 主导，非 cube GEMM，A5 B16 模板） | `workspaceInitGm_.SetGlobalBuffer(workspace + blockIdx_*initAndOutFormerCoreElemNum)` `sparse_tensor_dense_mat_mul_b16.h:81`；`resultGmOffset = blockIdx_*initAndOutFormerCoreElemNum + ubLoopNum*outFormerCoreUbFactor` `:176-177`（init 与 output 用同一偏移，`CopyInYWorkspace`/`CopyOutY` 均 resultGmOffset 索引 `:190/:210`）；host `userWsSize += m_*p_*SIZEOF_B32`（即 m*p*sizeof(float)）`sparse_tensor_dense_mat_mul_tiling_arch35.cpp:298` | workspace 按 y 的 [m,p] 行主序整体分配，B16 各核按 `FormerCoreElemNum` 偏移访问自己段——符合 AC-001 正确做法。若误按逻辑 block 偏移会跨段 |
| matmul_all_reduce_add_rms_norm | mc2（MatMul + AllReduce + Add + RmsNorm 融合，A2A3） | `SINGLE_N_BUFFER_SIZE = (SINGLE_N_NUM_BLOCK-1)*SINGLE_N_BLOCK_SIZE`（192-1）*1024 = 195584 字节（191KB）`add_rms_norm_single_n.h:21-23`（`InitBuffer(unitBuf_, SINGLE_N_BUFFER_SIZE)` `:41`，留 1KB 余量逼近 UB 192KB 上限）；merge_n rowFactor/ubFactor 由 ubSize 动态算 `common_add_rms_norm_tiling.cpp:232`（`rowFactor = ubSize/(numColAlign*numColAlignWeight + COL_ALIGN_SIZE)`）/`:239`（`rowFactor = (ubSize-1024-256-numColAlign*2)/(numColAlign*16+64)`），除零 check `:237`（`numColAlign*16+64 != 0`） | UB workspace 容量逼近上限——若改大 rowFactor 或加 buf 会 OOM；merge_n 分母算错（numColAlign=0 致 `:237` check 失败）除零。AC-001 UB 容量变体（非 GM 分核，但同属 workspace 预算超限类） |
| mhc_pre_sinkhorn | mhc（fused RmsNorm+Matmul+Sinkhorn，CV-fused，AIC 算 x@phi，AIV cast/rmsnorm/reduce/iterate） | K-split partial mm/rms 写 GM workspace `mhc_pre_sinkhorn_m_k_split_core_arch35.h:153-156`（`mmGm[mBlkDimIdx*mL1Size*singleCoreMaxRound*hcMix + kBlkDimIdx*bs*hcMix + ...]`，stride bs*hcMix）/`:78`（`mBlkDimIdx = curBlockIdx/cubeBlockDimK`、`kBlkDimIdx = curBlockIdx%cubeBlockDimK`）/`:228-229`（AIV rms CopyOut `rmsGm[kBaseOffset + rmsGmBaseOffset + ...]`，`kBaseOffset = (GetBlockIdx()/2)%kBlockFactor*bs`）；arch22 Stage1 xCastWs `mhc_pre_sinkhorn_m_split_core.h:159`（`xCastoffset = blockIdx*stage1BsFactor*ncSize + ping4vec*stage1VecCoreNum*stage1BsFactor*ncSize`）；host 硬编码 fallback `mhc_pre_sinkhorn_tiling.cpp:75-76`（else 分支 `aivCoreNum_=40; aicCoreNum_=20`） | `cubeBlockDimM/K` 或 `stage1VecCoreNum` 算错致两逻辑 block 映射同一物理核 → partial 互相覆盖 → ~98% mismatch；`:75-76` 硬编码 40/20 vs 平台 query 不一致是 smell：真实芯片核数不同时 stride 假设崩 |

覆盖：10 算子（attention 3 + MoE 3 + 量化 matmul/稀疏/MC2-ARN/MHC 各 1）。flash_attn / fused_infer_attention_score 命中点取自 `_negopt_AC-001.json` manifestations（无具体 file:line，源自归档 events：sink_attention 2026-05-12 首验 mismatch 98.91%、修 workspace 布局后 0.00%）；quant_compressor / moe_init_routing / moe_distribute_combine_v2 / quant_batch_matmul_v3 / sparse_tensor_dense_mat_mul / matmul_all_reduce_add_rms_norm / mhc_pre_sinkhorn / grad op 的 file:line 均在 ops-transformer_AI 与 ops-nn 源码 trace 核对存在且语义吻合。

JSON 标注偏差已订正（trace 源码而非照抄）：① `moe_distribute_combine_v3` 实际符号 `maskCalcWorkspaceGM_/coreIdx_/MASK_CALC_NEED_WORKSPACE` 在 v2 仓 `moe_distribute_combine_v2_a5_mte.h:538`，v3 无此路径；② grad op 无 `prob_true.h:57-73` 分核 Fill 路径，清零走 `..._prob_not_none_drop_pad_false.h:92` 整段 Fill，分核 offset 在 `base.h:240/262-267`；③ qbmm 文件名是 `quant_batch_matmul_v3_bf16.h`（非裸 `bf16.h`）；④ ARN 文件名是 `add_rms_norm_single_n.h`（非 `single_n.h`）；⑤ mhc 文件名是 `mhc_pre_sinkhorn_m_k_split_core_arch35.h` / `mhc_pre_sinkhorn_m_split_core.h`（非 `m_k_split_arch35.h` / `m_split_core.h`）。未补编。

## 判据/信号（怎么识别——错误码/现象/精度特征）

精度特征（强信号）：

- **mismatch 极高（如 98.91% / ~98%）**，误差分布集中在 `>=e-1` 区间（如 87.8%）。
- **误差绝对值极大**（如 `[ABS] 1.86e+01`），远超正常浮点误差范围——不是 ULP 级噪声，是大块数据被另一核结果整体覆盖。
- **不同 batch/head 之间结果混乱，无规律**——典型跨核/跨 batch 串味指纹（attention 类）；MoE 类表现为 sort/src-to-dst 输出整段错位或 gather 结果跨行混。
- dump 单核输出在隔离测试下正确，多核并发才串味——区别于算法/数学错误（单核也错）。
- MC2-ARN UB 容量变体不表现为串味，而表现为 **UB OOM / InitBuffer 失败 / 除零 check 触发**（merge_n `:237`）。

排除信号（不是本 pattern）：

- 误差是首拍全 0 / 慢一拍 / 前一行残留 → AC-005（GM→UB→GM 缺 fence），不是核间 workspace 串味。
- kernel hang / 等 flag 超时 / 507014 → AC-016（CrossCore flag 配对或 SyncAll 计数失配），不是 workspace 分区。
- 单核也能复现的精度错误 → 先查算法/数学/golden，不是物理核分区问题。
- 纯向量算子且每核按 `coreIndex*perCore` 偏移写不重叠段 → 不适用本 pattern（但若按 `totalBlocks` 偏移仍中招）。

误用信号（修复方向错误）：

- 把 workspace 总 size 调大但不改按 `coreIdx` 分区 → 串味不变（多了空闲区，多核仍抢同一段）。
- 改 `dbWorkspaceRatio` 但不动 `maxGroupNum` 推导 → 双缓冲槽越界写到下一核区。
- 用 `SyncAll` / 跨核 flag 修 workspace 串味 → 对"多逻辑块映射同物理核共享区"无效，根因是分区维度选错。
- 把 MoE 的 `needCoreNum` cap 去掉"提升并行度" → 直接踩坑（needCoreNum>aivNum 时多逻辑核压同物理核）。

## 规避（怎么写 kernel 不踩——正向建议）

### host 侧分配

1. workspace 总 size 按 **`usedCoreNum * perCoreSize`** 分配，不要按 `totalBlocks * perBlockSize`。ring-buffer 类叠 `dbWorkspaceRatio`：`totalSize = usedCoreNum * dbWorkspaceRatio * perGroupSize`（quant_compressor `tiling.cpp:256` 形式）。
2. `maxGroupNum` 等派生量在 host 算定后写进 TilingData，kernel 只读不算——避免 host/kernel 各算一套出现分歧。quant_compressor host 用 `maxGroupNum = aicNum_ / (headDim / dBaseSize)`（`:253`），kernel 用 `curGroupIdx = aiCoreIdx / dBasicBlockNum`（`kernel.h:378`），二者必须用同一 `dBaseSize` 语义。
3. host 强制 `SetScheduleMode(BATCH_MODE_SCHEDULE)`（quant_compressor `tiling.cpp:936`）保证全核同时启动，避免部分核先跑完释放 workspace 区被其它核误占。
4. MoE 类 host 在算完 `needCoreNum` 后**必须 cap** `min(needCoreNum, aivNum)`（moe_init_routing `tiling.cpp:394`）——`needCoreNum` 由数据量推导与物理核解耦，不 cap 即多逻辑核压同物理核。
5. sparse 类 host workspace 按输出**物理布局**（y 的 [m,p] 行主序整体）分配，kernel 各核按 `FormerCoreElemNum` 偏移访问自己段（sparse b16.h:81 / tiling_arch35.cpp:298 形式），不要按逻辑 block 切。

### kernel 侧访问

6. 业务 core id 一律折算：`coreIdx_ = GetBlockIdx() / GetSubBlockNum();`（MIX 1C2V 必做），AIC/AIV 用**同一** `wsBase = workspace + coreIdx_ * WS_PER_CORE`。MoE 纯向量类可直接 `coreIndex = GetBlockIdx()`（无 sub-block）。
7. 每核内双缓冲槽用 `cubeDbIdx = cubeLoop++ & (dbWorkspaceRatio - 1)` 翻转偏移，flag id 带 `(idx + 1) % dbWorkspaceRatio` 防"等上轮/等本轮"撞号（quant_compressor `kernel.h:440` 形式）。
8. kernel 末端对所有 dbWorkspaceRatio 槽做完整 `CrossCoreWaitFlag`（quant_compressor `kernel.h:461-466`）——少 wait 一个槽即上一轮写入残留未被消费确认，下一轮覆盖写时 AIV 可能仍在读。
9. 多核并发清零（grad op 整段 `probGradGm`）若走整段 Fill 须保证单核主导或按段分核（prob_not_none `:92` 整段 Fill 隐含单核或串行约束，改并发清零须先分段）。

### 布局合同

10. AIC workspace 与 AIV workspace **分别独立**段，均按 `usedCoreNum` 分配（flash_attention 布局范式）。不要让 AIC 写区与 AIV 写区在同一核段内交错——AIC 写完通知 AIV 消费、AIV 消费完通知 AIC 释放，靠 flag 协议闭环，不靠地址隔离之外的"恰好不撞"。
11. 改 `dbWorkspaceRatio` / `coreGroupNum` / `dBaseSize` / `cubeBlockDimM/K` / `stage1VecCoreNum` 任一参数，必须**同步**改 host 总 size 与 kernel 偏移——两边任一漏改即越界。
12. MC2-ARN UB 容量类（非 GM 分核）按 `SINGLE_N_NUM_BLOCK-1` 留 1 块余量逼近 UB 上限（`add_rms_norm_single_n.h:21-23`），merge_n 分母含 `numColAlign*16+64` 须先 `:237` 除零 check。

### debug 顺序

13. 多核并发串味定位顺序：先确认 coreIdx 折算（AIC/AIV 是否同 wsBase）→ host 总 size 是否覆盖 `usedCoreNum × dbRatio × coreGroupNum × perGroupSize` → kernel 偏移是否越界写跨核区 → MoE needCoreNum 是否 cap → flag/slot 是否配平 → 最后才查算法/数学。
14. 用 `DumpTensor` 在 workspace 中转段取点：单核隔离跑正确、多核并发才错 → 强证核间 workspace 串味；producer dump 正确而 consumer 读到别核结果，是本 pattern 典型证据。
15. mhc 类 ~98% mismatch 且 K-split partial 段错位 → 先查 `cubeBlockDimM/K` 是否让两逻辑 block 映射同物理核，再查 `:75-76` 硬编码核数是否与目标芯片一致。

## 关联优化技巧（与哪些 techniques/ 技巧相关，互引）

- **techniques/X16-ub-workspace-formulaic-budget-bank-conflict-avoidance.md**：UB workspace 预算公式化分配 + bank conflict 规避。AC-001 是 GM workspace 按物理核分区，X16 是 UB workspace 按 bank 分配，两者分层不冲突——GM 段划对了再论 UB 段。MC2-ARN UB 容量变体（`add_rms_norm_single_n.h:21-23`）是 AC-001 与 X16 的交叉点。
- **techniques/X23-bmm2-crosscore-direct-ub-or-gm-ringbuffer.md**：bmm2 跨核直接 UB 或 GM ring-buffer workspace 范式。AC-001 的 GM ring-buffer 分核分区是 X23 的前置合同，X23 选 UB 直通还是 GM ring 都依赖 GM 段已按核隔离。
- **techniques/X02-cube-vector-crosscore-handshake.md**：1C2V CrossCore flag 四元组协议。workspace 分区 + flag 协议是 MIX kernel 的两条命脉——分区错则 flag 配对再对也串味。
- **AC-016 mixed_aic_aiv_crosscore_hang**：coreIdx 折算是 AC-001 的前置合同。AC-016 讲"折算错→flag 挂死"，AC-001 讲"折算错→workspace 串味"，同根（`GetBlockIdx()` 误用）不同症（hang vs 精度污染），排查时并查。
- **AC-017 vcv_workspace_datacopy_handoff**：V→C→V 跨阶段 workspace 交接应走 DataCopy 批量写，不要逐元素 SetValue。AC-001 讲"workspace 按核分区"，AC-017 讲"workspace 跨阶段交接的写入方式"，同 workspace 不同维度——分区对了 + 写入方式对了，handoff 才稳。
- **AC-005 gm_forward_fence_sparse_attention**：GM→UB→GM 转发缺 fence 致首拍错位。AC-005 是单核搬运依赖缺失，AC-001 是跨核 workspace 分区错，症状都表现为"数据不对"但根因不同——AC-005 首拍全 0 / 慢一拍，AC-001 跨 batch/head 整体串味，按精度指纹分流。
- **techniques/moe-need-core-num-cap**（若有）：MoE 类 `needCoreNum = min(needCoreNum, aivNum)` cap 是 AC-001 在无 ring-buffer 纯向量场景的等价合同（moe_init_routing `tiling.cpp:394`）。
