# KV-cache / paged 间接寻址 (block_table / scatter-gather cache)（X19）

> 本簇归纳 PagedAttention / KV-cache 间接寻址在 attention 算子中的共性机制。核心是逻辑 `(slot, seq_idx)` 经 `block_table[slot][seq_idx//blockSize]` 二级间接映射到物理块，再 scatter-gather 进出 UB。X19 簇官方 7 算子：gather_pa_kv_cache / indexer_quant_cache / mla_prolog / prompt_flash_attention / quant_sparse_flash_mla / scatter_pa_kv_cache_with_k_scale / sparse_flash_attention；下表另收旧 48 算子扫描期已 trace 验证的相邻 attention 算子（block_sparse_attention / chunk_gated_delta_rule / quant_flash_attn / scatter_pa_kv_cache），标注来源。

## 本质：硬件为什么需要 + 数学/算法原理 + 为什么有效（深挖）

### 为什么需要：KV-cache 物理布局不连续

LLM 推理把历史 K/V 存在 paged cache 里（vLLM PagedAttention 范式）。物理上是 `numBlocks × blockSize × hiddenSize` 的块池，逻辑 batch/seq 的 token 散落在不同物理块中，由 `block_table[slot][blockIdx]` 记录映射。kernel 不能做连续 GM→UB 拷贝，必须逐 token 经 block_table 间接定位。这与 X14（非连续 varlen layout transfer）的差异在于：X14 处理 stride 非连续（同一 tensor 的 view），本簇处理 block_table 二级间接寻址（跨物理块的散点映射），间接层级更深。

### 数学原理：二级间接寻址 + 分页偏移

**PagedAttention 间接寻址公式**（gather_pa_kv_cache arch35_nd.h:258-259, scatter_pa simt.h:79-82）：

```
logical (slot, seq_idx) →
  blockId  = block_table[slot][seq_idx // blockSize]      // 第一级：逻辑块号→物理块号
  offset   = blockId * blockSize * hiddenSize             // 物理块起点
           + (seq_idx % blockSize) * hiddenSize            // 块内偏移
           + head * headDim + elem                         // head/dim 细分
```

**indexer/scatter 的 PagedSlotOffset**（indexer_quant_cache_base.h:59-64）把上述拆成 stride 参数化形式：

```cpp
block = slot / blockSize;   pos = slot % blockSize;
return block * blockStride + pos * rowStride;   // 支持非紧密分页(块间/行间 stride 可不等 hiddenSize)
```

支持 cache view（非紧密分页）：`blockStride` 与 `rowStride` 全由 tiling 从 cache/scale view 的 stride 推导（scatter_pa_kv_cache_with_k_scale tiling，slot 轴 stride），无硬编码 block_size。

**blockId 越界填零**（gather_pa arch35_nd.h:238-250, arch35_nz.h:219-230）——两种越界：

1. `blockTableOffset >= blockTableWidth`（view dim0 < storage 范围）
2. `blockId >= numBlocks`（block_tables 中的 blockId 按 storage 范围取值，view 场景可能超 view dim0）

二者都 `isFilledWithZero=true; blockId=0`，与 golden 对齐（golden 对 view 外的 token 填零），避免 GM 访存越界。

### 为什么有效：用满所有核 + 消除逐 token 同步

间接寻址天然让任务粒度变小（单 token/单 slot），naive 实现是逐 token 循环 + 逐 token MTE2/MTE3 同步，性能塌掉。本簇的优化围绕「把间接寻址的散点性批量化、并行化」展开：

1. **token 维度分核**（scatter_pa/gather_pa：`needCoreNum=min(numTokens,coreNum)`）——把 scatter/gather 任务按 token 切，token 数多时用满所有核。
2. **ND 非连续全局 block 轮询分核**（gather_pa arch35_nd.h:289-413）——batch 少（如 3/6）时按 batch 分核只用极少核；改为每核遍历全 batch 但只处理 `globalBlk % needCoreNum == coreIdx` 的 block，满核。
3. **slot 维批量化**（GatherNcSlotBatchRun, arch35_nd.h:583-660）——一条 `DataCopyPad blockCount=slot数` 一次跳搬整 block 多 slot 进 UB 再批量写出，替代逐 slot 循环 + 逐 slot 同步。
4. **NZ MultiCopy 整 block 一次搬**（gather_pa arch35_nz.h:334-386）——三维 MultiCopy 的 `loopSrcStride`/`loopSize` 直接描述 NZ 分形，一条指令替代 `blockSize` 次 DataCopy + 同步。
5. **Vectorize 预计算物理地址**（quant_sparse_flash_mla tiling.cpp:660-664, IS_VEC_S2PHYADDR）——Vec0 先 SIMT 批量把 sparse_indices→blockTable→物理页偏移（64 元素/寄存器），后续 cube 直接 DataCopy，省逐行 gather。
6. **核间切 G 放大 M 并行**（sparse_flash_attention IS_SPLIT_G）——gSize>64 时相邻两个 cube 核处理同一 s1 行的 G 前半/后半，M 维并行度 ×2，掩盖 cube 计算延迟（kernel_mla.h:198-227, kvcache.h:128-133）。

## 跨算子呈现（全部 manifestations）

> 标 `[X19]` = 本簇官方 7 算子；标 `[相邻]` = 旧 48 算子扫描期已 trace 的相邻 attention 算子（保留已验证内容）。

| 算子 | 类 | arch | 本算子呈现/变体 | 触发条件 | file:line |
|---|---|---|---|---|---|
| gather_pa_kv_cache `[X19]` | attention | A2A3/A5 | NZ Multi Copy 整 block 一次搬（DataCopyFromeCache 用 DIM_THREE MultiCopy，srcStride 描述 NZ 分形，dstStride 连续） | A5 NZ 路径，maxUbHiddenSize×2 装下完整 cache block 且输出连续 | gather_pa_kv_cache_nz.h:334-386（快路径）/ :235-243（RestoreFromCache 逐 token 回退） |
| gather_pa_kv_cache `[X19]` | attention | A2A3/A5 | slot 维批量化（GatherNcSlotBatchRun：blockCount=slot 数一次跳搬整 block 多 slot） | A5 ND 非连续，needHeadLoop=false | gather_pa_kv_cache_nd.h:583-660（:522-531 needHeadLoop 分支） |
| gather_pa_kv_cache `[X19]` | attention | A2A3/A5 | ND 非连续按全局 block 轮询分核（needCoreNum=coreNum，每核遍历全 batch 只处理 globalBlk%needCoreNum==coreIdx） | A5 ND 非连续，batchCount<coreNum | gather_pa_kv_cache_nd.h:289-413 |
| gather_pa_kv_cache `[X19]` | attention | A2A3/A5 | blockId 越界填零（与 golden 对齐）+ 尾块 curBlockSize 截断 | 全 arch（ND/NZ，A5/A2A3） | arch35_nd.h:238-250 / arch35_nz.h:219-230 |
| gather_pa_kv_cache `[X19]` | attention | A2A3/A5 | 非累加 seqLens 前缀和 UB ReduceSum（CalcKvCoreOffset 批切分避免逐 batch GetValue） | non-cumsum seqLens，全 arch | arch35_nd.h:416-451（:191-195 cumsum 直接 GetValue） |
| gather_pa_kv_cache `[X19]` | attention | A2A3 | cacheline 对齐（512B）切块 + sub-dim 交错分核（VEC_SUBDIM=2，taskID 轮询分配） | A2A3 ND，任务级跨核负载均衡 | gather_pa_kv_cache_nd.h:112-131（512B 对齐）/ :131（VEC_SUBDIM）/ :177-196（taskID 轮询） |
| gather_pa_kv_cache `[X19]` | attention | A2A3/A5 | 填零显式 MTE3_V/V_MTE3 同步（Duplicate 前等 MTE3，Duplicate 后等 Vector 再 Free） | A5 ND GatherKvCache / NZ RestoreFromCache 填零路径 | arch35_nd.h:464-471 |
| indexer_quant_cache `[X19]` | attention | A5 | double-buffer TQue（xQue/cacheQue/cacheScaleQue 均 InitBuffer depth=2，CopyIn 与 Compute/CopyOut 乒乓） | 所有模式 UB 装得下多行（rowFactor 二分结果>1） | indexer_quant_cache_single_row.h:44-48 |
| indexer_quant_cache `[X19]` | attention | A5 | 多行合并 UB tile + amortize slot lookup + 4 展开 copyout（MX-FP8 多行 copyout 按 FOUR_UNFOLD=4 展开，减 MTE3 command） | rowFactor>1 多行模式 | indexer_quant_cache_multi_row_mx_fp8.h:97-114 |
| indexer_quant_cache `[X19]` | attention | A5 | roundScale 向上取到最近 2 的幂（Normal，invScale/quantize 全用 ShiftLeft 整型位移免 Div）+ e8m0 强制 round（MX-FP8，scale 恒 2 的幂） | roundScale=true（默认 Normal）/ MX-FP8 | indexer_quant_cache_base.h:407-417（ShiftLeft）/ :406（Div 回退）/ single_row_mx_fp8.h:84（e8m0 round） |
| indexer_quant_cache `[X19]` | attention | A5 | slot==-1 早跳 + single_row 不 EnQue 直 continue（跳过 padding token 搬运计算） | slot_mapping 有 -1（padding token） | single_row.h:65-67 / multi_row.h:71-73 |
| indexer_quant_cache `[X19]` | attention | A5 | PagedSlotOffset 分页寻址 + view stride 自动推导（block*blockStride+pos*rowStride，tiling 全从 view stride 推导无硬编码 block_size） | 分页 cache（cacheHasView && scaleHasView） | indexer_quant_cache_base.h:59-64 |
| mla_prolog `[X19·新增]` | attention | A2A3/A5 | CV 1:1 仅限 NO_QUANT + PA_BSND/PA_NZ（aicNum==aivNum 时 cvMode=1:1，GenTilingKey 强校验 quantMode∈{NO_QUANT} 且 cacheMode∈{PA_BSND,PA_NZ}，违例 OP_LOGE fail） | aicNum==aivNum（CV 1:1 配置） | mla_prolog_tiling.cpp:590-603 |
| prompt_flash_attention `[X19]` | attention | A2A3/A5 | L1 reuse（IBSHARE_NORM，TilingKey +2e6 / BASIC +2e9），KV cache 在 L1 复用跨多个 S1 query 块 | A2A3，高阶 API，bmm2 的 K(=S2) 大 | 未 trace（manifestations trace_refs 空） |
| prompt_flash_attention `[X19]` | attention | A2A3/A5 | 变长 TND actualSeqLengths 驱动真实 S1/S2（省 padded 段计算） | 变长 / KV cache 实际 token 数远小于 padded | 未 trace |
| prompt_flash_attention `[X19]` | attention | A2A3/A5 | GQA matmul policy d128/d192（mla_custom_matmul_policy_d128/d192.h，GQA head 复用 KV tile 避免 ND→NZ 转换） | A5 KV cache NZ 布局 | 未 trace |
| prompt_flash_attention `[X19]` | attention | A2A3/A5 | MmPolicy PA_ND/PA_NZ（MLA VarLen 6 套 key，PageAttention 下 ND/NZ KV cache 最优搬运） | 变长 TND | 未 trace |
| quant_sparse_flash_mla `[X19]` | attention | A5 | Vectorize 预计算 KV 物理地址（IS_VEC_S2PHYADDR：Vec0 先 SIMT 批量把 sparse_indices→blockTable→物理页偏移，省逐行 gather） | CSA/ORI_SPARSE/ORI_CMP_SPARSE + PA_BBND + vectorizeUbSize≤248KB + blockSize 为 2 的幂 | quant_sparse_flash_mla_tiling.cpp:639-664（blocksizeFlag :646-650） |
| scatter_pa_kv_cache_with_k_scale `[X19·新增]` | attention | A2A3/A5 | 泛化拆分 K-V 为两个独立 VF（SCH_MODE≠SPECIALIZED 即 GENERALIZED 走 LaunchKeyVf + LaunchValueVf 两次，Key 用 cK=nT*nH*kH、Value 用 cV=nT*nH*vH 各自独立 count/head_size；SPECIALIZED 合一为 LaunchKVVf 单次） | schMode == GENERALIZED（kHeadSize != vHeadSize） | scatter_pa_kv_cache_with_k_scale_simt.h:291-313（GENERALIZED :292-311 / SPECIALIZED :274-290） |
| scatter_pa_kv_cache_with_k_scale `[X19]` | attention | A2A3 | slot 越界 guard 早退（slot<0 || slot>=maxSlot continue，支持负 slot padding 跳过 + 防 maxSlot 越界写） | 所有 4 个 VF | scatter_pa_kv_cache_with_k_scale_simt.h:76（slot<0/maxSlot 判断 :76-77） |
| sparse_flash_attention `[X19·新增]` | attention | A5 | 核间切 G（IS_SPLIT_G：gSize>64 时 coreNum>>1、aicIdx>>1，相邻两 cube 核处理同一 s1 行 G 前半/后半，M 维并行度 ×2 掩盖 cube 延迟；maxS2LoopCnt 计数配对 CrossCoreSet/Wait flag 防对端 hang） | gSize>64（即 N1>128，因 n2=1） | tiling.cpp:286/:455；kernel_mla.h:198-227/:632-640；kvcache.h:128-133 |
| block_sparse_attention `[相邻]` | attention | A2A3/A5 | L0A/L0B stage 前缀和跨 MM1/MM2 精确调度（CalcCrossMm1Mm2PrefixSumL0ABStages 按 mm1/mm2 phase 累加 stage 数，让 MM1 与延后 PRE_LAUNCH tile 的 MM2 在同一 cube 核共享 L0A/L0B 不冲突） | A5 attention GEMM tile copy | block_sparse_attention_kernel_arch35_regular.h:491 |
| chunk_gated_delta_rule `[相邻]` | attention | A2A3/A5 | AIC:AIV=1:2 配对 + CrossCoreSetFlag/WaitFlag 6 组同步原语（stage1 六段同步 0x9/0x8/0x7/0x6/0x5/0xA，把连续化 Q/K、kk、attn、gBK、vBeta 中间结果对齐时序） | 总是（stage1+stage2+stage3 全程） | chunk_gated_delta_rule_stage1.h:300-333 |
| quant_flash_attn `[相邻]` | attention | A5 | MX-FP8 硬件原生 fused-dequant matmul（MatmulFullMX，scale 进 L0A/L0B 与权重一起做 cube 融合反量化） | MXFP8 matmul | quant_flash_attn_block_cube_mxfp8.h:585 |
| scatter_pa_kv_cache `[相邻]` | attention | A2A3/A5 | A2A3 SMALL_TOKEN 阈值切换 fully/not-fully（numTokens>=1000 且非 NZ 时即便 UB 能装也走 not_fully_load，让单核处理更少 head 提高并行度）—— **负优化警惕点** | A2A3 Membase DoNoCompressOpTiling | scatter_pa_kv_cache_tiling.cpp:632（SMALL_TOKEN=1000 :65） |
| scatter_pa_kv_cache `[相邻]` | attention | A2A3/A5 | NZ lastDim=32/sizeof 对齐 + lastDimK/V 收尾对齐检查（对齐后单 token 写入是整 block，DataCopy 无 padding 开销） | scatter_mode=PA_NZ，keyCache FRACTAL_NZ | 未 trace（防护性对齐） |
| scatter_pa_kv_cache `[相邻]` | attention | A2A3/A5 | non-contiguous stride 走 DataCopyExtParams 的 srcStride/skip（避免为非连续 tensor 做 transpose/copy 中转） | InputIsView 检测，arch35 700/800/900 分支 | 未 trace |
| scatter_pa_kv_cache `[相邻]` | attention | A2A3/A5 | IsNonContiguous 尾轴连续才允许非连续分支（限制非连续支持范围保 stride 搬运正确性） | arch35 tiling | scatter_pa_kv_cache_tiling_arch35.cpp:1158-1186（return :1185） |

## shape 驱动选择（阈值 + 为什么）

| 选择点 | 阈值 | 为什么 |
|---|---|---|
| scatter/gather token 维分核 | `needCoreNum=min(numTokens, coreNum)` | token 少时少核避免空跑；token 多时满核。token 是 scatter/gather 的天然并行轴（每个 token 的 slot 独立） |
| gather ND 非连续全局 block 轮询 | `isNdNonContig && batchCount<coreNum` | batch 少（3/6）时按 batch 分核只用极少核；改为 globalBlk 轮询满核。仅 ND 非连续启用，连续/NZ 维持 batch 分核（arch35_nd.h:289-413） |
| NZ MultiCopy vs RestoreFromCache | `isSmallShape`（maxUbHiddenSize×2 装下完整 block）| UB 装得下整 block 时一条三维 MultiCopy 替代逐 token 循环；装不下退逐 token RestoreFromCache（arch35_nz.h:235-243） |
| gather slot 批量化 slotsPerBatch | `min(maxUbHiddenSize/unitBytesAligned, MAX_BLOCK_CNT=4095, numSlots)` | UB 容量 + 硬件 blockCount 上限 4095 + 实际 slot 数三者取 min。用对齐占位算容量防 UB 溢出（arch35_nd.h:609-613） |
| quant_sparse vectorizeFlag | `CSA/ORI_SPARSE/ORI_CMP_SPARSE && PA_BBND && vectorizeUbSize≤248KB(UB_SIZE) && blockSize 为 2 的幂` | UB 装得下 sparse_indices→物理偏移的预计算缓冲；blockSize 为 2 的幂让 `slot/blockSize` 可用位移。不满足走 GetRealCmpS2Idx 标量回退（tiling.cpp:660-664, :646-650） |
| sparse_flash IS_SPLIT_G | `gSize > 64`（即 N1>128，因 n2=1） | gSize>64 切 G 把 M 维并行度 ×2 掩盖 cube 延迟；gSize≤64 切 G 因核间同步开销得不偿失（tiling.cpp:286/:455） |
| mla_prolog CV 1:1 vs 1:2 | `aicNum==aivNum → 1:1`，否则 1:2 | 1:1 仅合法组合 NO_QUANT + PA_BSND/PA_NZ（vector 侧无 dequant/rope 负担）；1:1 跑量化场景被 GenTilingKey 强 fail 防 vector 算力不足拖累（tiling.cpp:590-603） |
| scatter_with_k_scale SPECIALIZED vs GENERALIZED | `kHeadSize==vHeadSize → SPECIALIZED（LaunchKVVf 单次）`；不等 → GENERALIZED（KeyVf+ValueVf 两次） | head_size 相等时合一减一次 launch；不等时强制拆分避免 stride 共用致下标错位（simt.h:274-313） |
| scatter A2A3 fully/not-fully | `numTokens < SMALL_TOKEN(1000) → fully_load` | token 多时让单核处理更少 head 提高并行度。**警惕**：token 多但 head 小时强制 not_fully_load 可能错失 fully 性能，需 msprof 实测（scatter_pa_kv_cache_tiling.cpp:632） |
| indexer roundScale | `roundScale=true（默认）` | scale 取 exp+mantissa!=0 进位到纯指数，invScale 与 quantize 全用 ShiftLeft 整型位移免 Div；roundScale=false 走 Div<float> cycle 翻倍（base.h:406-417） |
| indexer multi-row copyout 4 展开 | `rowFactor>=4` | 4 行同算减 per-row 标量开销与 MTE3 command 数；行数稀疏（slot_mapping 大量 -1）时 validIdx 计数只处理有效行无额外代价（multi_row_mx_fp8.h:97-114） |

## 实现变体对比（A2A3 vs A5 / 算子间差异）

### A2A3（arch22）vs A5（arch35）核心差异

| 维度 | A2A3 (910B1) | A5 (950) |
|---|---|---|
| 间接寻址计算位置 | Vector 标量 GetValue 累加（arch22 nd.h:177-196 taskID 轮询） | SIMT/Vectorize 批量预计算（quant_sparse tiling.cpp:660-664 IS_VEC_S2PHYADDR） |
| block_table 读取 | 逐 token GetValue（arch35_nd.h:243 GetValue） | 同，但 Vec0 可预计算物理地址后 cube 直接 DataCopy |
| UB 装载 | 逐 token / cacheline 512B 对齐切块（arch22 nd.h:112-131） | NZ MultiCopy DIM_THREE 整 block 一次（arch35_nz.h:334-386）/ slot 维批量化（arch35_nd.h:583-660） |
| 分核 | batch 分核 + taskID 轮询（VEC_SUBDIM=2 交错） | ND 非连续全局 block 轮询满核（arch35_nd.h:289-413） |
| 核间切 G（sparse FA） | 未 trace（A2A3 无 IS_SPLIT_G 路径） | IS_SPLIT_G：gSize>64 时 coreNum>>1 + halfG 配对（kernel_mla.h:198-227） |
| 跨核同步 | CrossCoreSetFlag/WaitFlag（chunk stage1.h:300-333 六段） | 同（block_sparse regular.h:491 L0A/L0B stage 前缀和 / sparse FA CrossCore :488-495/:617-623） |
| UB 真值 | 192KB (196608) | 248KB (253952) |

### 算子间差异

- **gather_pa_kv_cache**：纯搬运（KV cache 重排），无计算。变体最丰富（ND/NZ × A2A3/A5 × 连续/非连续 × slot 批量化/MultiCopy/逐 token）。
- **scatter_pa_kv_cache**：gather 的反向（写回 paged cache）。多一个 SMALL_TOKEN 阈值切换 fully/not-fully（A2A3 负优化警惕点）。
- **scatter_pa_kv_cache_with_k_scale**：scatter + k_scale 反量化，A5 SIMT 路径。SPECIALIZED（kH==vH，LaunchKVVf 单次）vs GENERALIZED（kH!=vH，LaunchKeyVf+LaunchValueVf 两次，各自独立 count/head_size 避免下标错位，simt.h:292-303）；每元素 slot guard 早退（simt.h:76）。
- **indexer_quant_cache**：scatter + 动态量化（in-place quantize 进 paged cache）。A5 专属，多行合并 + roundScale 位移优化 + MX-FP8 e8m0。
- **mla_prolog**：MLA 前置（rmsnorm+rope+scatter_cache+matmul）。CV 1:1 仅 NO_QUANT + PA_BSND/PA_NZ 合法（防 vector 算力不足），其余场景强制 1:2（tiling.cpp:594-603）。
- **block_sparse_attention**（相邻）：attention + block_table 间接寻址 + sparse mask。A5 L0A/L0B stage 前缀和跨 MM1/MM2。
- **chunk_gated_delta_rule**（相邻）：chunked linear attention，CV-fusion，AIC+AIV 1:2 配对 + 6 组 CrossCore 同步。
- **prompt_flash_attention**：高阶 API，L1 reuse（IBSHARE_NORM）+ 变长 TND actualSeqLengths + GQA matmul policy。
- **quant_flash_attn**（相邻）：MX-FP8 硬件原生 fused-dequant matmul（MatmulFullMX）。
- **quant_sparse_flash_mla**：MLA + sparse + paged，Vectorize 预计算物理地址（IS_VEC_S2PHYADDR）。
- **sparse_flash_attention**：PA block_table + sparse 散点 gather 二级间接；A5 IS_SPLIT_G 核间切 G 放大 M 并行。

## 收益

- **消除逐 token 同步**：slot 批量化（GatherNcSlotBatchRun）把 blockSize 次 DataCopy+同步压成 1 次；NZ MultiCopy 把整 block 压成 1 条三维指令。
- **满核利用**：ND 非连续全局 block 轮询解决 batch 少时核利用率瓶颈（batch=3/6 → 满核）。
- **核间切 G 放大并行**：sparse FA IS_SPLIT_G 把相邻 cube 核配对处理同一 s1 行 G 前后半，M 维并行度 ×2（kernel_mla.h:198-227）。
- **省 GM↔L1 带宽**：L1 reuse（IBSHARE_NORM）让 KV cache 跨多个 S1 query 块复用。
- **省逐行 gather**：Vectorize 预计算物理地址（SIMT 64 元素/寄存器），后续直接 DataCopy。
- **减 launch 开销**：scatter_with_k_scale SPECIALIZED 把 K/V 合一为 LaunchKVVf 单次（kH==vH 时）。
- **免 Div**：roundScale 位移路径把 invScale/quantize 从 Div<float> 换成 ShiftLeft 整型位移，cycle 数大幅下降。
- **正确性保证**：blockId 越界填零与 golden 对齐，避免 GM 访存越界 + 非 view 场景脏数据。

## 负优化条件

| 模式 | 触发 | 后果 |
|---|---|---|
| scatter A2A3 SMALL_TOKEN 阈值强制 not_fully_load | numTokens>=1000 且非 NZ 且 head 小 | 错失 fully_load 性能（token 多但 head 小时 fully_load 可能更快）。**需 msprof 实测 fully vs not-fully 在该 shape 下的真实 duration 再决定阈值合理性** |
| block_sparse L0A/L0B 前缀和算错 | CalcCrossMm1Mm2PrefixSumL0ABStages 的 PRE_LAUNCH/kvSLoopNum 不匹配 | L0A/L0B 读写竞态或流水断档（regular.h:491-507） |
| chunk CrossCore flag 命名/顺序/闭合错 | stage1 六段 0x9/0x8/0x7/0x6/0x5/0xA 配对错 | AIC 读未就绪 GM 或 AIV 搬出被覆盖（stale），偶发 mismatch（AC-037/AC-038） |
| sparse FA IS_SPLIT_G flag 不配对 | maxS2LoopCnt 次 CrossCoreSet/Wait 缺一对 | 对端 vec 核 hang（kernel_mla.h:488-495 空核路径补 set/wait 防 hang） |
| sparse FA gSize≤64 误切 G | 强开 IS_SPLIT_G 但 gSize≤64 | 核间同步开销 > M 并行收益，劣化（tiling.cpp:286 阈值 gSize>64） |
| mla_prolog 1:1 跑量化 | aicNum==aivNum 但 quantMode≠NO_QUANT 或 cacheMode∉{PA_BSND,PA_NZ} | GenTilingKey OP_LOGE fail（tiling.cpp:594-603）—— 防御性 fail 非 bug |
| scatter_with_k_scale 强行合一 K/V | kHeadSize≠vHeadSize 时共用 stride 跑单循环 | 下标错位（simt.h:292-303 拆分即为此规避） |
| PFA L1 reuse 短 S2 / 大 D | bmm2 的 K(=S2) 大但 L1 容量被 KV tile 占满 | 挤出 bmm1 中间结果，或 cube/vector 1:2 配对时 vector 空等 cube L1 load |
| indexer double-buffer 降 depth=1 | 改 depth=1 降 UB 占用 | CopyIn/Compute/CopyOut 三阶段无法重叠，d 大时（接近 8192）pipeline bubble 占主导反而劣化 |
| indexer roundScale=false | Normal 模式关 roundScale | 走 Div<float> 求 invScale（base.h:406），cycle 翻倍且依赖 Div 单元，性能劣化（语义上保留更高精度） |
| indexer FLOAT_OVERFLOW_MODE 漏还原 | 入口 SetCtrlSpr<60,60>(0) 关上溢饱和但出口漏还原 | Normal 模式 roundScale 的 Div<float>(inf/zero) 行为随残留 overflow 模式漂移，跨算子精度不可复现 |
| quant_sparse vectorizeFlag=0 回退 | UB 装不下或 blockSize 非 2 的幂 | 走 GetRealCmpS2Idx 标量回退，性能差但正确 |
| gather NZ MultiCopy UB 装不下 | maxUbHiddenSize×2 装不下完整 block 或输出非连续 | 自动退逐 token RestoreFromCache（arch35_nz.h:235-243），性能塌但正确 |

## debug 失效模式（AC-0xx）

本簇的负优化与 debug 失效模式集中在 attention 类的 GM→UB→GM 转发同步、paged tile 尺寸、TND 变长行夹紧、pingpong UB 复用反依赖：

| AC | 算子 | 失效模式 | 机制 |
|---|---|---|---|
| AC-005 | quant_sparse_flash_mla / sparse_flash_attention / prompt_flash_attention | gm_forward_fence_sparse_attention | sparse/not-sparse KV 路径 GM→UB(cast nd2nz)→GM(v0ResGm workspace) 经典转发依赖链，缺 MTE2_MTE3/MTE3_MTE2/FIX_MTE2 fence 致首拍全 0/慢一拍。是数据依赖同步问题非跨核本身，不能用 PIPE_ALL 凑 |
| AC-004 | quant_sparse_flash_mla | tail_block_causal_mask | S2 base=128 但 s2RealSize 尾块<128；Fixpipe mSize/nSize/dstStride 须保持 BLOCK_N(=s2BaseSize=128) 行 pitch；尾块（非 128 倍 S2）行列错位致 softmax/P@V 错（cube_block_cube.h:320） |
| AC-007 | quant_sparse_flash_mla | tnd_valid_row_clamping | TND 某 batch q_len<BLOCK_M(64) 时多余行属下一 batch；Bmm2DataCopyOut DataCopyPad blockCount 须用有效行截断；qLen 非 64 倍数（如 [32,64,64,96]）是必跑全量验证 shape（csa_block_vector.h:974-1016） |
| AC-010 | quant_sparse_flash_mla / sparse_flash_attention / gather_pa_kv_cache | paged_kv_tile_size | PA_BBND blockSize 可 1~1024；blockSize<BLOCK_N(128) 时 DataCopy copyElmenCnt 按 blockSize 切（csa_block_vector.h:607 copyElmenCnt=blockSize-remain）；硬编码 BLOCK_N=128 会跳过/越界物理 block，mismatch~37% 均匀分布 |
| AC-012 | quant_sparse_flash_mla | multi_task_pipeline_drain | pingpong UB→GM(v0ResGm) 复用须 MTE3_V 反向依赖让 MTE3 读完源 UB 才能 Vector 改写（csa_block_vector.h:561/570-571）；误用单 task 正常多 task/multi-pingpong 稀疏 mismatch 0.26%~0.70%，不能用 PIPE_ALL 凑 |
| AC mixed_aic_aiv_coreidx | quant_sparse_flash_mla | mixed_aic_aiv_coreidx_crosscore_hang | MIX_AIC_1_2 下 aivIdx=aicIdx>>1 与 SPLIT_G 的 halfG 按 aicIdx%2 切强耦合；空核/越界循环须发 CrossCoreSet/Wait 对（csa_kernel.h:505-510/:631-637）；flag 不配对直接超时挂死 |
| AC-037 | chunk_gated_delta_rule | scalar_setvalue_cross_pipeline_sync | mask 构建 InitMask 内 SetValue↔MTE3↔S 循环 |
| AC-038 | chunk_gated_delta_rule / indexer_quant_cache / prompt_flash_attention | fetch_eventid_inner_loop_wrap | FetchEventID 放内层循环致 event id 复用/状态残留（hang/timeout）；indexer multi_row.h:81-83/multi_row_mx_fp4.h:83-85 内层每轮 FetchEventID(S_MTE3)，长循环风险 |
| AC-006 | prompt_flash_attention / scatter_pa_kv_cache_with_k_scale | gqa_group_head_writeback | GQA 按 kv_group 分任务时 padding 出来的 head 行不能写回下一个 group；nheads_kv=1 全过/nheads_kv>1 才败，p50=0 p99 抬高 |
| AC-028 | scatter_pa_kv_cache / gather_pa_kv_cache | gm_to_ub_tbuf_mte2_v_event | GM→UB 后立即 Duplicate(Vector) 需 MTE3_V/V_MTE3 同步（gather arch35_nd.h:464-471）；循环复用 TBuf 变体跨迭代竞争风险 |
| AC-008 | scatter_pa_kv_cache / gather_pa_kv_cache | datacopypad_blocklen_byte_alignment | blockLen 32B 对齐截断；scatter 写回按 slot 决定 offset 多为非 32B 对齐 |
| AC-011 | indexer_quant_cache / chunk_gated_delta_rule | cast_bf16_roundmode | float→bf16 必须 CAST_RINT 严禁 CAST_NONE；MX-FP4 base 对 half 输入用 castTraitHalf2Bf16={RoundMode::CAST_TRUNC} 桥接（mxfp4_base.h:111-113） |
| AC-044 | indexer_quant_cache | int8_dynamic_quant_fp32_preround_half_bridge | MX-FP8 InvScale 先写 fp32 中间 buffer（base.h:233）再 Quant 读（base.h:310-314）规避双舍入；删 yFp32Buf 单 pass 会在 fp8 边界（448/57344）off-by-1 |
| AC-034 | prompt_flash_attention | fp32_epilogue_multiply_order_relative_error | fused fp32 epilogue 多因子乘法须保 golden 乘序；softmax scale_value * QK^T / sqrt(d) * deq/pertoken near-zero 相对误差放大 |
| AC-023 | prompt_flash_attention | int8_cube_b_l1_l0b_stride_contract | INT8 Cube B 从 L1 NZ 到 L0B 的 stride 必须匹配当前 K tile |
| AC-025 | prompt_flash_attention | half_zn_b_load_channelsize_k_reduction_truncation | half Zn B-load 在 N<K 时把 K 归约截断到单个 16-fractal |

## 硬件约束（ini 真值）

> 规格原始数字源：`AscendC_platform/*.ini`

| SoC | ai_core_cnt | L1 | UB | L2 | memory_size | 文件 |
|---|---|---|---|---|---|---|
| 910B1 (A2A3, arch22) | 24 | 512KB (524288) | 192KB (196608) | 192MB (201326592) | 64GB | Ascend910B1.ini |
| 910B4 (A5过渡) | 20 | 512KB (524288) | 192KB (196608) | 96MB (100663296) | 32GB | Ascend910B4.ini |
| 950 (A5, arch35) | 28 | 512KB (524288) | 248KB (253952) | 128MB (134217728) | 128GB | Ascend950PR_9579.ini |

**关键约束影响**：

- **UB=248KB (950)** 决定 quant_sparse vectorizeFlag 的 `vectorizeUbSize ≤ UB_SIZE(248KB)` 阈值（tiling.cpp:658-664）；UB 装不下 sparse_indices→物理偏移预计算缓冲则退标量。
- **L1=512KB (全平台一致)** 决定 PFA L1 reuse（IBSHARE_NORM）的 KV tile 容量上限；短 S2/大 D 时被占满挤出 bmm1 中间结果。
- **cacheline=512B (A2A3 gather_pa arch22 nd.h:114-123)** 决定 ND 切块的 burst 对齐粒度（`cachelineBlkK = (blockSize*tokenSizeK*sizeof(T)+511)/512`）。
- **MAX_BLOCK_CNT=4095 (硬件 DataCopy blockCount 上限)** 与 UB 容量共同约束 gather slot 批量化的 slotsPerBatch（arch35_nd.h:612）。
- **blockSize=32B (BLOCK_SIZE)** 是 DataCopyPad/MultiCopy 的元素对齐粒度（gather GatherNcSlotBatchRun 用 `unitBytesAligned=RoundUp(unitBytes,32)` 算 UB 占位）。
- **AIC:AIV 物理配比** 决定 mla_prolog CV 1:1（aicNum==aivNum）vs 1:2（默认 ASCENDC_TPL_MIX_AIC_1_2）选择，及 sparse FA IS_SPLIT_G 的 coreNum>>1 配对（950 上 cube/vector 1:2 时 aicIdx%2 配对前半/后半 G）。
