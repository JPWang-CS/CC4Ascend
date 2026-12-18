# 稀疏/掩码早退与稀疏负载均衡 (Mask2Idx / zero-block skip / activeMask)（X12）

> 覆盖 10 算子：attention_to_ffn / block_sparse_attention / engram_fetch / indexer_quant_cache / lightning_indexer_v2 / masked_causal_conv1d / moe_distribute_dispatch_v3 / quant_flash_attn / scatter_pa_kv_cache_with_k_scale / sparse_lightning_indexer_kl_loss_grad。

## 本质：硬件为什么需要 + 数学/算法原理 + 为什么有效（深挖）

### 硬件为什么需要

稀疏/掩码场景的核心结构性浪费有两类，都必须在 host tiling 或 kernel 主循环里显式处理，否则不是"少省一点"，而是"输出脏 / 数值炸 / 通信溢出"：

1. **零块 / 无效 token / 无效 slot 浪费 Cube/Vector/通信带宽**。block-sparse mask（INT8 block mask）多数块为零；causal 下三角 s1 远大于 s2 时首个 query 块窗口全在 s2 负侧；varlen 存在 padding token（slot_mapping=-1）；MoE dispatch 中 active_mask 把部分 token 标为不参与通信。对这些行/块/slot/token 仍做 QK→softmax→PV、仍 CopyIn 量化、仍写对端 window，既耗 L0/L1/UB/MTE2/MTE3 带宽，又因为读到未初始化的输出区把脏数据当成有效累加，或把 padding 写进非法 cache 槽越界崩。
2. **空行 / 越界行 / 无效 S1 段读到脏数据**。varlen batch 间 `seqUsedQ/seqUsedKv` 差异大，存在长度为 0 的 batch；TND 变长各 batch s1/s2 比不同，NO_MASK 之外必有整行被 mask 掉、对应输出行无人写。若不在进入主循环前清零，下游 reduce/log/normalize 读到的是上一轮残留或分配未初始化内存。

A5（Ascend950，`ai_core_cnt=8`，`cube_core_cnt=8`，`vector_core_cnt=16`，源 `Ascend950DT_950x.ini`）与 A2A3（Ascend910B3，`ai_core_cnt=20`，`cube_core_cnt=20`，`vector_core_cnt=40`，源 `Ascend910B3.ini`）核数固定，**所有 AIV 必须协作把整个输出区扫一遍清零**，单核清不完，且清零必须发生在主循环写回之前——否则清零会与正常写回竞争（race）。

### 数学/算法原理

簇内呈现的是同一数学思想的四种落地：

**A. Mask2Idx 压缩 + 命中块早退（block-sparse）**：把 INT8 block mask 在 host/前置核压成两个数组——`selectIdx`（命中块索引）与 `selectNum`（每 query 块的命中数）。kernel 主循环按 query 块遍历，`curSelectNum==0` 直接 `continue`（kernel_regular_arch22.h:512），命中块才进 QK/PV，`gatheredKvSeqlen` 只按命中块累加（regular_arch35.h:278）。数学上把 O(全块) 的 Cube 工作量降到 O(命中块)。

**B. S2 命中区间早退（causal/BAND/compress sparse）**：kernel 主循环按行算 `[curS2Start, curS2End)`：
- `s2Cur < curS2Start && curS2Start < curS2End` → 快进到 `curS2Start`，不跳行（BAND 等 sparse 模式 `curS2Start` 常 >0）。
- `s2Cur < curS2Start || s2Cur >= curS2End` → 整行无有效块或已越过，返回 `SKIP_REMAINING_S2`（quant_flash_attn kernel_mxfp8.h:477-483）。
- `curS2Start >= curS2End` → 该行无效，输出必须由独立清零路径覆盖。

**C. 就地清零 + slot/token 早退（in-place clean invalid output / slot==-1 continue）**：与其另起一个核扫清整个 GM，不如让发现"actS1 < qSeqSize""actSeqLen==0""slot==-1"的那个核，在它已经持有该行/slot 索引上下文时，就地 `Duplicate(UB, INVALID_IDX/-inf, count)` + CopyOut 把无效段刷成哨兵值。两核按 `blockId % 2` 切分无效 S1 段（偶核多担一行余数），避免双核都清同一行（service_vector.h:491-492）。slot==-1（padding token）取到直接 `continue` 不 CopyIn 不 EnQue（single_row.h:65-67 / multi_row.h:71-73）。

**D. activeMask / 向量化索引分类（负载缩减 + 向量并行）**：MoE dispatch 用 `active_mask` 求和算出真实参与通信的 `curBsCnt`，后续 `totalSendNum` 用 `curBsCnt` 替代 `axisBS`（attention_to_ffn.h:500），flag 预置也只给未 mask token（:599-605）。engram_fetch 用 Vector `Div(indices, divisor)` 一次算出所有 token 的 rank 归属，`CompareScalar(EQ ownerRank)` 生 mask，`GatherMask` 压缩出该 rank 的 tokenIdx（ScatterByRank:222-229），比标量 for 循环判 rank 快数倍。

### 为什么有效

- **省对零块/无效行/无效 token/无效 slot 的 Cube/Vector/通信**：sparse 越稀疏（mask 块越零、causal/BAND 窗口越窄、padding 越多、active_mask 越稀），跳过的比例越大，收益与稀疏度近似线性。
- **避免脏数据/越界成为正确性 bug**：早退只解决"少算"，清零才解决"输出干净"，slot guard 才解决"不越界写 cache"。三者配套，缺一即脏数据残留或 NaN 传播或 cache 越界崩。
- **负载均衡消除尾核拖慢**：变长 sparse 各核 S2 工作量随 `s1Idx`（下三角）变化，简单均分严重倾斜。block_sparse_attention 的三级均衡（InitLoad 拿总工作量 → 按 `sparseValidArray` 累加均值粗调 → 前后双向扫描精调取 `max(localValue)` 最小者）让 wall-clock 由工作量总和决定而非由最慢核决定。

mask 全 1 / active_mask 全 true / slot 全合法（NO_MASK 且无空行）时，所有早退分支不命中、清零判定全返 false、Mask2Idx 压缩本身只剩纯开销——故本簇优化是"稀疏度/padding 敏感"的，不是无条件收益。

## 跨算子呈现

| 算子 | 类 | arch | 本算子呈现 / 变体 | 触发条件 | file:line |
|---|---|---|---|---|---|
| block_sparse_attention | attention | A2A3 / A5 | Mask2Idx 零块早退：INT8 block mask 压成 selectIdx+selectNum，主循环 `curSelectNum==0` 直接 continue；A5 `gatheredKvSeqlen` 只按命中块累加（lastSparseIdx 尾块修正） | 任何含 block/sparse mask 的 attention | A2A3: `attention/block_sparse_attention/op_kernel/block_sparse_attention_kernel_regular_arch22.h:512`；A5: `.../arch35/block_sparse_attention_kernel_arch35_regular.h:278` |
| indexer_quant_cache | attention (KV-cache 原位动态量化 + scatter) | A2A3 / A5 | slot==-1 早跳 + 不 EnQue 直 continue；multi_row 把合法 slot 缓存到 indexBuf 后 validIdx 计数，跳过 padding token 的搬运与计算 | slot_mapping 含 -1（padding token） | `attention/indexer_quant_cache/op_kernel/arch35/indexer_quant_cache_single_row.h:65-67`；`.../indexer_quant_cache_multi_row.h:71-73` |
| lightning_indexer_v2 | attention | A2A3 / A5 | `DealActSeqLenIsZero` + BSND invalid-S1 就地清理：主循环遇 `curActSeqLenIsZero` 调清理后 continue；BSND 末块按 `blockId % 2` 切分 invalidS1Num，`CleanInvalidOutput` 刷 INVALID_IDX 到 GM，避免另起核清零 | BSND 布局，actS1 < qSeqSize 或 actSeqLen==0 | `attention/lightning_indexer_v2/op_kernel/arch22/lightning_indexer_v2_service_vector.h:485-507`（blockId%2 在 :491/:492/:500/:501） |
| masked_causal_conv1d | attention | A2A3 / A5 | isMaskNone 跳过 mask 流水：tiling 算 isMaskNone（mask==nullptr → 1），kernel `if (isMaskNone_==0)` 才分配 maskRowQueue_/maskCastQueue_ 并跑 4 步 mask 计算；isMaskNone==1 整段 mask 流水不分配 UB、不跑 | isMaskNone==1（mask 输入 nullptr） | tiling: `attention/masked_causal_conv1d/op_host/masked_causal_conv1d_tiling_arch35.cpp:104,106`；kernel 分支: `.../op_kernel/arch35/masked_causal_conv1d.h:257`（maskRowQueue_/maskCastQueue_ 声明 :136-137） |
| quant_flash_attn | attention | A2A3 / A5 | 块级稀疏 S2 裁剪：换行时按 `HAS_MASK` 调 `CalcCurS2StartEnd{NoSparse,WithSparse}`，主循环据 `[curS2Start, curS2End)` 返回 NOT_START / SKIP_REMAINING_S2 / CREATE_TASK，整块跳过无效 KV 区间 | sparseMode != NO_MASK（HAS_MASK 模板） | `attention/quant_flash_attn/op_kernel/arch35/quant_flash_attn_kernel_mxfp8.h:466-489`（curS2Start/End 字段 :106-107） |
| quant_flash_attn (TND) | attention | A2A3 / A5 | TND 变长 cu_seqlens parser：`ActualSeqLensParser<mode,true>` 编译期带 accumulate，TND 不需 padding 节省无效 token 计算 | TND layout | `attention/quant_flash_attn/op_kernel/arch35/quant_flash_attn_kernel_mxfp8.h:160-171` |
| scatter_pa_kv_cache_with_k_scale | attention (SIMT KV-cache scatter) | A2A3 / A5 | slot 越界 guard 早退：每元素 `if (slot<0 \|\| slot>=maxSlot) continue`，支持负 slot（padding 跳过）+ 防 maxSlot 越界写 cache | 所有 4 个 VF（simt.h:76,108,138,163） | `attention/scatter_pa_kv_cache_with_k_scale/op_kernel/arch35/scatter_pa_kv_cache_with_k_scale_simt.h:76` |
| sparse_lightning_indexer_kl_loss_grad | attention | A2A3 / A5 | `GetInvalidS1Size` 按 sparseMode(RightDown/NoMask)+cmpRatio 算每 batch 无效 S1 段，`GetS2SparseLen` 算每行有效 S2，AIV 协作 InitOutput 清零 dq/dw/softmaxOut 的无效 S1 段 | arch22 mask_mode=3 全程；RightDown 或 NoMask 且 actK<=0 | `attention/sparse_lightning_indexer_kl_loss_grad/op_kernel/arch22/sparse_lightning_indexer_kl_loss_grad_base.h:344-358`（GetInvalidS1Size），`:742-757`（GetS2SparseLen） |
| attention_to_ffn | mc2 (MoE Attention→FFN token dispatch over HCCL windows) | A2A3 / A5 | activeMask 缩减发送量：`ActiveMaskCalCnt` 用 DataCopyPad+Cast+Sum 求 `curBsCnt_=Sum(active_mask)`，后续 `totalSendNum_=axisX_*curBsCnt_*(axisK_+shared)` 用 curBsCnt 替代 axisBS；`SetFlagInAttn` 只给未 mask token（axisBS-curBsCnt）预置 flag | isActiveMask（active_mask 非空） | `mc2/attention_to_ffn/op_kernel/attention_to_ffn.h:280-295`（ActiveMaskCalCnt），`:500`（totalSendNum），`:599-605`（SetFlagInAttn） |
| engram_fetch | mc2 (token fetch/sort by rank) | A2A3 / A5 | 向量化索引分类替代标量循环：`Div(indices, divisor=entriesPerRank)` 一次算出所有 token 的 rankID，CompareScalar/GatherMask 压缩出该 rank 的 tokenIdx，rsvdCnt 即 count；ALIGNED_LEN_256=256 对齐保证 Vector 256 元素对齐 | DEFAULT ScatterByRank / TRAIN CountAndScatterPhase+GatherAndSortPhase | DEFAULT: `mc2/engram_fetch/op_kernel/arch35/engram_fetch_arch35.h:215-229`（ALIGNED_LEN_256 :215，Div :228） |
| moe_distribute_dispatch_v3 | mc2 (MoE dispatch) | A5 | flag 列 Compact padding 轮询：A5 用 `DataCopyPad<Compact>` 只搬 flag 字段（4B stride 跳过 count）而非整 32B block，MTE2 带宽降 8x；轮询循环内只 Sum flag 列。A3 不支持 Compact 强制走 DataCopy+ReduceSum | A5 arch35 WaitStatus 轮询对端 flag | A5: `mc2/moe_distribute_dispatch_v2/op_kernel/moe_distribute_dispatch_v2.h:1228`；A3: `.../moe_distribute_dispatch_v2.h:1261,1268` |

## shape 驱动选择（阈值 + 为什么）

| 判定 | 阈值 / 条件 | 为什么 |
|---|---|---|
| Mask2Idx curSelectNum==0 跳块（block_sparse） | `curSelectNum == 0` | 该 query 块无任何命中 KV 块，QK/PV 全零，Cube 空转浪费 L0/L1 |
| slot==-1 continue（indexer_quant_cache） | `slotMapping[curSlotIdx] == -1` | -1 是 padding token 哨兵，写 PagedSlotOffset(-1) 越界 cache；不 CopyIn 不 EnQue |
| 跳过当前行剩余 S2（quant_flash） | `s2Cur < curS2Start \|\| s2Cur >= curS2End` | 该行有效 S2 区间已确定，越界即整块无效，继续算浪费 Cube/Vector |
| 快进而非跳行（quant_flash） | `s2Cur < curS2Start && curS2Start < curS2End` | BAND 等 sparse 模式 `curS2Start` 常 >0，前面块无效但行有效，要快进到首个有效块而非丢掉整行 |
| isMaskNone=1 跳 mask 流水（masked_causal_conv1d） | mask 输入 nullptr → isMaskNone=1 | 无 mask 时 maskRowQueue_/maskCastQueue_ 与 4 步 mask 计算全冗余，省 ~2 倍 UB 给 ioQueue 更大 |
| BSND 就地清理触发（lightning_indexer_v2） | `invalidS1Num > 0 && isS1LoopEnd && blockS2StartIdx_==0` | 只在末块、且 S2 从头起的核做冗余清理，避免多核重复刷同行；`blockS2StartIdx_==0` 是"只让一组核清"的开关 |
| GetInvalidS1Size（sparse_lightning） | RightDown: `actQ - preCompressS2Len + cmpRatio - 1`（cmpRatio!=0）或 `actQ - actK`（cmpRatio==0）；NoMask 且 `actK<=0`: `actQ`；最后 `Min(Max(x,0), actQ)` 钳到 `[0, actQ]` | RightDown 下三角尾巴长度由 cmpRatio 缩放后的压缩 S2 决定；钳制防止越界与负值 |
| slot<0 \|\| slot>=maxSlot continue（scatter_pa_kv_cache） | `slot < 0 \|\| slot >= maxSlot` | slotMapping 不保证非负（docs:314 明示），负值是 padding；去掉 guard → blk*kcStride0 越界写崩 cache |
| activeMask 缩减（attention_to_ffn） | isActiveMask（active_mask 非空）且 `curBsCnt < axisBS` | 推理 padding token 不参与通信，跳过其发送与 flag 写省 (axisBS-curBsCnt)*(K+shared) 次 window 写；全 true 时无收益 |
| Compact padding（moe_distribute_dispatch_v3 A5） | A5 arch35 + flag 轮询 | flag 字段 4B、count 28B，Compact 只搬 flag 列降 MTE2 带宽 8x；A3 不支持必须整 block |

**稀疏度阈值经验**：mask 全 1 / active_mask 全 true / slot 全合法（NO_MASK 且无空行）时所有早退/清零分支不命中，Mask2Idx 压缩 + 三级负载均衡 + activeMask 求和成纯开销。当稀疏度（零块/padding 占比）低于约 50% 时早退收益边际下降，需 profiling 决定是否值得压缩开销。变长 batch `seqUsed` 方差越大，负载均衡越关键。

## 实现变体对比（A2A3 vs A5 / 算子间差异）

| 维度 | A2A3 (arch22) | A5 (arch35) |
|---|---|---|
| Mask2Idx 命中块查询 | `gSelectNumIdx.GetValue(curSelectIdx)` 标量读 + `curSelectNum==0` continue（kernel_regular_arch22.h:511-513） | `gSparseCount.GetValue` + `gatheredKvSeqlen` 命中块累加（regular_arch35.h:269-278） |
| flag 轮询搬运 | 不支持 Compact，`DataCopy` + `ReduceSum` 整 32B block（moe_distribute_dispatch_v2.h:1261,1268） | `DataCopyPad<float,PaddingMode::Compact>` 只搬 flag 列 4B（v2.h:1228），MTE2 带宽降 8x |
| 早退机制 | 主循环 `continue`（indexer single/multi_row slot==-1） | 返回 enum `TASK_DEAL_MODE::{SKIP_ZERO, NOT_START, SKIP_REMAINING_S2, CREATE_TASK}` 由 task 调度消费（quant_flash kernel_mxfp8.h:478/482/489） |
| blockId 切分清理 | `blockId_ % 2 == 0 ? CeilDiv(n,2) : n/2`（lightning service_vector.h:491）两核均摊余数 | A5 用 aivIdx 偏移均分 |
| scatter slot guard | SIMT `__simt_vf__` 每线程判 slot（simt.h:76） | 同 SIMT 路径，A5 亦走 simt.h |

**算子间差异**：
- **block_sparse_attention**：Mask2Idx 压缩源头（host 把 mask 压成 selectIdx/selectNum），A2A3+A5 双架构，最结构化的零块剔除。
- **indexer_quant_cache**：slot==-1 早退（padding token），single_row 直 continue、multi_row 缓存合法 slot 到 indexBuf 后 validIdx 计数；A2A3+A5。
- **lightning_indexer_v2**：kernel 端就地清理 + `blockId%2` 切分，A2A3+A5；脏数据哨兵是 `INVALID_IDX=-1`。
- **masked_causal_conv1d**：唯一用 isMaskNone 标志整段跳过 mask 流水（不分配 mask UB），tiling 端一次判定；A2A3+A5。
- **quant_flash_attn**：用 task 模式枚举驱动 S2 早退，最结构化；TND parser 编译期带 accumulate；A2A3+A5。
- **scatter_pa_kv_cache_with_k_scale**：SIMT 路径每元素 slot guard，离散 scatter 必备；A2A3+A5。
- **sparse_lightning_indexer_kl_loss_grad**：RightDown/NoMask 双模式分治 + cmpRatio 缩放 + 钳制；A2A3+A5。
- **attention_to_ffn**：activeMask 求和算 curBsCnt 缩减通信量，mc2 类唯一通信侧早退；A2A3+A5。
- **engram_fetch**：Vector Div 一次算所有 token rank 归属替代标量循环，向量化索引分类；DEFAULT ScatterByRank / TRAIN CountAndScatter+GatherAndSort；A2A3+A5。
- **moe_distribute_dispatch_v3**：A5 独有 Compact padding flag 轮询降 MTE2 带宽；A3 不支持强制整 block。

## 收益

- 稀疏度越高收益越大：block-sparse 跳过零块直接省 QK/PV 的 L0/L1/UB 带宽与 Cube 周期。
- padding 场景必装：slot==-1 / active_mask / isMaskNone 把 padding token 的搬运/计算/通信全跳，无收益风险（无 padding 时分支不命中仅多一次比较）。
- 通信侧 activeMask：省 (axisBS-curBsCnt)*(K+shared) 次跨 rank window 写，padding 越多省越多。
- 向量化索引分类（engram_fetch）：Div+CompareScalar+GatherMask 比标量 for 循环快数倍（Vector 并行），ALIGNED_LEN_256 对齐满载。
- A5 Compact padding：flag 轮询 MTE2 带宽降 8x（4B flag vs 32B block）。
- 正确性兜底：清零把"少算"变成"干净输出"，slot guard 防 cache 越界崩，避免脏数据 NaN 传播到下游。

## 负优化条件

- **mask 全 1 / NO_MASK 固定 shape / active_mask 全 true / slot 全合法**：早退分支不命中、清零判定返 false，Mask2Idx 压缩 + 三级负载均衡 + activeMask 求和成纯开销。masked_causal_conv1d 的 isMaskNone 判定正是为此把 mask==nullptr 路径整段跳 mask 流水。
- **判定漏 / 范围错**：
  - block_sparse `curSelectNum==0` 漏判 → 对零块做 QK/PV 空转且读到脏 KV。
  - indexer_quant_cache multi_row 误把 -1 也计入 validIdx → PagedSlotOffset(-1) 越界写 cache。
  - quant_flash 无效行 actSeqLen 重算 preToken/nextToken 错 → curS2Start/End 错位（见 gm_forward_fence_sparse_attention GM->UB->GM fence）。
  - TND `q_len<BLOCK_M` 该 batch 输出区被下 batch 污染（见 tnd_valid_row_clamping）。
  - sparse_lightning GetInvalidS1Size 算错或清零 range 错 → dq/dw/softmaxOut 残留脏数据（AC-008 类尾块）。
  - scatter_pa_kv_cache 去掉 slot guard 假设上游保证合法 → slot_mapping 含负值（padding）时 blk*kcStride0 越界写崩 cache（docs:314 明示不保证非负）。
  - attention_to_ffn active_mask 全 true（curBsCnt=axisBS）→ ActiveMaskCalCnt 的 DataCopyPad+Cast+Sum 纯额外开销却没省任何发送；TilingKey 一旦因 active_mask 非空定为 isActiveMask=1 就无法回退。
  - engram_fetch Div 用 int32 整除，numEntriesPerRank 非 2 幂时整除精确但慢；误用右移代替（仅 2 幂正确）非 2 幂场景 rankID 错 → 数据 fetch 到错 rank。
  - moe_distribute_dispatch_v3 A3 误用 Compact padding → 编译错或精度错。
- **`blockId % 2` 切分错配**：lightning_indexer_v2 若两核都按偶核公式 → 双清同一行（浪费 + 可能 race）；若都按奇核 → 余数行无人清。

## debug 失效模式（related_negopt AC-0xx）

| AC 编号 | 模式 | 命中算子 | 失效机理 |
|---|---|---|---|
| AC-005 | `gm_forward_fence_sparse_attention`（GM->UB->GM 连续搬运缺 fence 首拍错位） | quant_flash_attn / sparse_lightning_indexer_kl_loss_grad / lightning_indexer_v2 / attention_to_ffn | sparse 路径 GM 中转 bmm2 / GATHER workspace / 对端 window 转发首拍读未就绪 UB，需显式 fence（attention_to_ffn 用 SyncFunc<MTE2_S/V_S/S_MTE3> 全程闭合） |
| AC-008 | DataCopyPad 写回 blockLen 32B 字节对齐截断 | sparse_lightning_indexer_kl_loss_grad（P 写回 dwOutTensor/dWeight，vector.h:1522/1674）/ moe_distribute_dispatch_v3（expandX/scale/expandIdx/performanceInfo，blockLen 整字节数）/ engram_fetch TRAIN（sendCount/sdispl/perm/numRecv 小张量） | 清零/写回尾块若用 DataCopyPad，blockLen 不是 32B 整数倍被截断 → 清不干净 |
| AC-016 | `mixed_aic_aiv_coreidx_crosscore_hang`（MIX AIC/AIV coreIdx、counted flag 与同步后端适用性） | quant_flash_attn / lightning_indexer_v2 / sparse_lightning_indexer_kl_loss_grad / attention_to_ffn（attn↔ffn 跨 rank flag 协议，CheckFlagAndSetTableGM while 自旋） | 清零需 SyncAll 跨 AIC/AIV，coreIdx 错或 counted flag 用错后端 → 死锁/超时（aclnn doc 示例 10s timeout） |
| AC-035 | atomic-scatter-add with DataCopyPad needs explicit scope and collision stress | sparse_lightning_indexer_kl_loss_grad（Vector2 ScatterAdd，arch22 vector.h:1019-1117） | 清零后的 scatter 累加需显式 scope + 碰撞压测 |
| AC-037 | `scalar_setvalue_cross_pipeline_sync` | attention_to_ffn（sessionId/microBatchId/layerId/statusTensor/ffnStatusTensor SetValue）/ moe_distribute_dispatch_v3（statusTensor_(cntPosIndex)/outCountLocal）/ engram_fetch TRAIN（counter/flag GetValue/SetValue）/ scatter_pa_kv_cache | scalar SetValue 跨 pipeline 读写需显式 SyncFunc<S_MTE3/MTE2_S/V_S/S_V>，否则清零/缩放 scale/status 读到旧值 → 漏通知对端 hang |
| AC-038 | `fetch_eventid_inner_loop_wrap` | indexer_quant_cache（multi_row.h:81-83 / multi_row_mx_fp4.h:83-85 内层 rowInner 每轮 FetchEventID(S_MTE3)）/ engram_fetch（DEFAULT relayQue TQueBind 双缓冲 tile 循环 arch35.h:374-385 + TRAIN ping-pong event） | 内层循环取 event id 越界或复用错 → reduce/清零 event 错乱 timeout/hang |
| AC-028 | `gm_to_ub_tbuf_mte2_v_event`（GM->UB 后立刻 V 消费需 MTE2_V） | attention_to_ffn（QuantProcess smoothScales / ActiveMaskCalCnt activeMask）/ moe_distribute_dispatch_v3（ProcessToken xInTensor / CalValidBSCnt maskStride） | GM 搬入 UB 后立即 Cast/Mul/Sum 需 SyncFunc<MTE2_V>，漏则首拍读旧值脏数据 |
| AC-049 | 同 UB 上 Vector 预清零与 MTE2 搬入 writer race | masked_causal_conv1d（CopyIn :310/317）/ moe_distribute_dispatch_v3（MaskZeroComputeExpert/ExpertActiveMaskCal Duplicate 再 DataCopyPad 覆写 :842/:888） | Duplicate 预清零与 MTE2 搬入同 UB 需 SyncFunc<MTE2_V> 隔离，误删致首 task 对后续 task 稀疏零值 |
| AC-011 | `cast_bf16_roundmode`（float->bf16 必须显式 roundMode） | masked_causal_conv1d（masked_conv1d_vf.h:132-135,212-213） / indexer_quant_cache（MX-FP4 half->bf16 bridge CAST_TRUNC，mxfp4_base.h:111-113） | mask/量化 cast 漏 roundMode → 垃圾值 |
| AC-009 | Duplicate 目标地址须 32B 对齐 | moe_distribute_dispatch_v3（statusTensor_ mask 0x101010101010101 Duplicate 每 8 元素首填 1.0，:462，statusBufCntAlign Ceil 对齐 :452） | 偏移 Duplicate 致 EZ9999 fixp_error0 0x300009d |

## 硬件约束（ini 真值）

| 资源 | Ascend910B3（A2A3） | Ascend950DT_950x（A5） | 对本簇影响 |
|---|---|---|---|
| `ai_core_cnt` | 20 | 8 | AIV 协作清零的核数上界；A5 核少，单核清扫份额更大；engram_fetch ScatterByRank `totalBlocks>=numRanks_` 分核策略受此约束 |
| `cube_core_cnt` | 20 | 8 | 早退还省 Cube 周期，核少时单核跳过收益占比更高 |
| `vector_core_cnt` | 40 | 16 | `blockId % 2` 切分（A2A3）与 aivIdx 均分（A5）的并行度基数；engram_fetch GatherRankTokens 跨核分配基数 |
| `ub_size` | 196608 (192 KiB) | — | lightning `Duplicate(UB, INVALID_IDX, sparseCount)`、masked_causal_conv1d isMaskNone 省 maskRowQueue_/maskCastQueue_ ~2 倍 UB、attention_to_ffn activeMaskBuf UB 占用，大稀疏需检查 UB 预算 |
| `l1_size` | 524288 (512 KiB) | — | quant_flash 跳块后 L1 复用率变化，影响 s2BaseSize 选择 |
| `l0_a/b/c_size` | 65536/65536/131072 | — | 早退还省 L0 buffer 占用，允许更大 baseM/baseK |

源：`./AscendC_platform/Ascend910B3.ini`、`./AscendC_platform/Ascend950DT_950x.ini`。

---

**纪律说明**：本簇 10 算子 11 manifestations 的 trace_refs 全部已定点核实（file:line 见跨算子呈现表）。masked_causal_conv1d 与 attention_to_ffn、engram_fetch 在簇 JSON 中 trace_refs 为空，本文件据其实际源码补 trace（`masked_causal_conv1d_tiling_arch35.cpp:104,106` + `masked_causal_conv1d.h:257`；`attention_to_ffn.h:280-295,500,599-605`；`engram_fetch_arch35.h:215-229`），已标注。簇 JSON `ops_covered` 中 "engrave_fetch" 为 "engram_fetch" 笔误，实际源码目录为 `mc2/engram_fetch/`。硬件 essence 提及的 Mask2Idx 三级负载均衡（InitLoad + 粗调 avgVal + 精调 BalanceLoad）源头位于 `block_sparse_attention`（已入本簇），本文件对 block_sparse 主循环 curSelectNum 早退（kernel_regular_arch22.h:512）与 gatheredKvSeqlen 命中块累加（regular_arch35.h:278）做了行级 trace，三级均衡 host tiling 代码未逐行 trace。
