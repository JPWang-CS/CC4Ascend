# 多核输出块调度 / 分核策略 (multi-core output-block scheduling / core mapping)（X01）

把输出空间（M/N/S/H/B/G/BN…）切成 block 网格，按对角 / 滑窗 / 前缀和 / GCD / 余数补偿等映射函数把 block 分配到 AI Core，使每核负载近均（count ≈ coreNum），并消化 `count % coreNum != 0` 的尾核空转。本簇覆盖 88 个算子，是 attention / GMM / nn-matmul / mc2 / moe / posembedding 类算子最高频的优化维度，亦是跨 arch 差异最大的维度之一（A2A3 规避硬件同地址并行限制、A5 利用 L2 局部性）。

## 本质：硬件为什么需要 + 数学/算法原理 + 为什么有效（深挖）

### 硬件为什么需要

AI Core 是物理多核并行执行单元，核数随 SoC 固定（A2A3=Ascend910B1 24 cube / 48 vector；A5=950x 8 cube / 16 vector，9571 28 cube / 56 vector；310P 10 ai_core）。host 把 `blockDim` 写进调度器后，所有核同时拉起同一份 kernel，每个核按 `GetBlockIdx()` 自取任务。问题：输出 block 总数 `tileCnt` 几乎从不会等于核数，朴素顺序映射 `blk%coreNum` 会让尾核只处理 0~1 个 tile，cube/vector 利用率塌成 `ceil(tileCnt/coreNum)/coreNum` 的倒数。更隐蔽的是：相邻核若映射到同一 GM 输出区段，A2A3 上同地址并行受限会串行化（cube 写 L0C→L1→GM 同 cacheline 抢端口），A5 上则已支持同地址并行但仍要靠 L2 局部性吃相邻 block 复用 weight 行。

稀疏/变长场景更严重：tile 内实际计算量（`sparseValidArray[bS1]`）差异巨大，朴素按 tile 数均分会木桶，必须 host 按真实工作量做负载均衡。递归/序列依赖场景（chunk_gated_delta_rule / recurrent_gated_delta_rule）则受时间依赖约束不能纯并行，需在并行度与同步次数之间折中。

### 数学原理

把输出空间切成 `mTileNum × nTileNum` 网格，构造双射 `f: blockIdx → (mIdx, nIdx)`。目标是让：

1. **覆盖率**：`∀(m,n) ∈ grid, ∃ blockIdx: f(blockIdx)=(m,n)`（无漏块，无重块）；
2. **均衡度**：`max_core load − min_core load ≤ 1 tile`；
3. **错峰**：相邻 blockIdx 落到不同 M/N 区段，避免同 GM 地址并行串行（A2A3）或最大化 L2 weight 行复用（A5）。

四种主流映射函数：

- **对角/LCM 错位**（A2A3 GMM/BMM）：`thresholdBlockNum=8` 子块网格，`localRelativeBlock % curThresholdMThresholdN` 子块内对角铺，`LeastCommonMultiple(curThresholdM, curThresholdN)` 行反转使相邻核 N 错开（`grouped_matmul_finalize_routing_utils.h:155-159` / transpose_batch_mat_mul `block.h:236` `MMLcm`）。
- **ASWT 反对角滑窗**（A5 GMM）：4 行滑窗 + 偶数行 N 反转：`WINDOW_LEN=4`、`EVEN_ROWS=2`（`block_scheduler_grouped_matmul_aswt.h:29-30`），相邻 4 个 blockIdx 落到相邻 M 行同 N 区段，L2 中 weight 行被这 4 个 block 复用后才被 evict。
- **余数前缀补偿**（MoE/MC2/posembedding）：`remainder = totalBlocks % coreNum` 个前缀核各多担 1，`front_core=remainder`，`tail_core=coreNum-remainder`（moe distribute dispatch `arch35.h:523-529` / rope_with_sin_cos_cache `tiling.cpp:245-247`）。
- **GCD 分组**（ring_attention_update SBH）：`BN(b=B*N)` 与 `maxCore` 求 gcd 得 `groupNum`，每组 `coreNumGroup` 核处理连续 `bnNumGroup` 个 BN（`ring_attention_update_tiling_arch35.cpp:802-810`）。
- **工作量前缀和**（稀疏 lightning_indexer 系）：host 按 `sparseValidArray` 累加，InitLoad 均分保底 → avgVal 粗调 → BalanceLoad 精调，取 `max(localValue)` 最小者（`dense_lightning_indexer_grad_kl_loss_tiling.cpp:603-650`）。

### 为什么有效（深挖）

- **对角/ASWT**：本质是把"块编号 → 二维坐标"的映射从朴素行优先改为对角/滑窗，让"核间相邻"等价于"输出区段不撞"。A2A3 这是为了规避硬件同地址并行限制（是绕路），A5 这是为了 L2 局部性（是增益）。两者硬件本质不同但同属输出块到核的映射策略。
- **tail-split / resplit / former-tail / 余数补偿**：把 `tileCnt = q×coreNum + r` 的余数 `r` 个尾块二次细分或前缀补偿，分摊到全部核而非集中在前 r 核。`BlockSchedulerGroupedMatmulAswt` 用 `mTailCnt_/nTailCnt_` 把尾块在 M/N 两方向各再切一刀；moe/gather 类用余数前缀补偿（前 r 核多 1）。
- **host 三级负载均衡**：稀疏/变长场景下 tile 内实际计算量差异巨大，朴素按 tile 数均分会木桶。host 先 InitLoad 均分保底，再按 `avgVal` 粗调前缀和边界，最后 `BalanceLoad` 双向扫描精调，取 `max(localValue)` 最小者。
- **metadata device-visible 分核**（A5 lightning_indexer_v2 / ai_infra_sparse_flash_attention_pioneer）：host 把分核边界写进 GM metadata 桶，kernel 直接读，省每核自算 bN2/gS1/s2 边界的循环与 GM 访问。这是 A5 新增的 host↔device 契约路径。
- **workspace 按 platformInfo_.coreNum 分配**（flash_attn）：每物理核独立 workspace 段无竞争；若误按 totalBlocks 分配 → 多 block 映射同物理核 workspace 互覆盖（AC-001 mismatch ~99%）。

## 跨算子呈现（全 manifestations，无遗漏）

### attention 类（含 omni-attention）

| 算子 | 类 | arch | 本算子呈现/变体 | 触发条件 | file:line |
|---|---|---|---|---|---|
| ai_infra_kv_quant_sparse_flash_attention | omni-attention | A2A3 | meta_data host 预算分核（A2A3 META_DATA 模板） | meta_data 输入非空(size==1024) 且 A2A3 | `kernel_mla.h:642`（manifestations 给，未独立 trace） |
| ai_infra_recurrent_gated_delta_rule | omni-attention | A2A3/A5 | avgload 均衡分核（按 realT*Nv 工作量） | ComputeAvgload，IsCurrentBlock 累 load 跨核分配 head | 未 trace（manifestations 给；realT=sum(cuSeqlens) 必须正确） |
| ai_infra_sparse_flash_attention_pioneer | omni-attention | A2A3/A5 | meta_data device-visible 分核（host↔device 契约） | meta_data 输入非空(existMetaData_)，common.h:278-357 定义 1024 INT32 布局 | `common.h:278-357` / `kernel_mla_rl.h:169`（manifestations 给，未独立 trace） |
| ai_infra_kv_rms_norm_rope_cache | omni-posembedding (RMSNorm+RoPE+KV-cache write) | A2A3/A5 | CutT token-head 折叠分核 | Skv==Srope (B1SD) 或 batchSize>4*coreNum_ | `ds_tiling.cpp:502-511`（blockFactor=bns/coreNum 个 token-head 均匀切；Skv!=Srope 走 CutB） |
| bsa_select_block_mask | attention | A2A3/A5 | Cube-Vector 1C2V 融合 + Q 单缓冲 L1 复用 | 1C2V，Q 复用度高（每 Q chunk 对所有 K block） | 未 trace（manifestations 给） |
| bsa_select_block_mask | attention | A2A3/A5 | D2 按 batch 动态分核（validX/validYBlocks） | 变长序列 batch 间 xBlocks/yBlocks 差异大 | 未 trace |
| chunk_gated_delta_rule | attention (chunked linear-attention) | A2A3/A5 | chunk 内串行→chunk 间并行（T 轴 maxGroupLength 分组，3 stage + SyncAll） | 总是 | `arch35/chunk_gated_delta_rule.h:188-208` / `chunk_gated_delta_rule_tiling.cpp:122`（`maxGroupLength=p×aiCoreNum×chunkSize`，c=64, p=P_NUM） |
| chunk_gated_delta_rule | attention | A2A3/A5 | tail-chunk former/tail 核均分 + halfChunk sub-block | 总是（stage1 arch22+arch35） | 未 trace（manifestations 给） |
| chunk_gated_delta_rule | attention | A2A3/A5 | `(I+attn)^{-1}` 下三角分块前代法求逆（INVERSE_SHAPE=32） | stage1 arch22+arch35 | `arch35/chunk_gated_delta_rule_stage1.h:537/544-580`（InverseAIV Gather+Broadcast+MulAddDst 迭代） |
| common (attention) | attention-common | A2A3 | sInner/mBase 分档压 UB（>1024→256, >512→512）+ workspace | arch22 CalcInnerSize | 未 trace（manifestations 给） |
| compressor | attention | A2A3 | 动态 `dBaseSize` 缩放（D 轴开满核后 M 轴自适应） | arch22 NORMAL，sameSeqUsed 且 mSize <= mBaseSize*(aiCoreNum/dBaseBlockNum) | `compressor_kernel_perf.h:224-239`（headDim 128→dBaseBlockNum=8, 512→16） |
| compressor | attention | A5 | arch35 SplitK：M*D 块不足开满核时切 K(hidden) 轴 | arch35 NORMAL 当 dBasicBlockNum*mBaseNum < usedCoreNum 且 batchConsistency != 3 | 未 trace（manifestations 给） |
| compressor | attention | A2A3/A5 | FULL_LOAD 模板（S≤4 且 token≤128/256） | BSH 小 shape | `arch22/compressor_tiling.cpp:201-229` / `arch35:205-232`（host 预算 splitCoreParam 静态确定 nStart/nEnd/mStart/mEnd/kStart/kEnd） |
| compressor | attention | A2A3/A5 | SkipInvalidBatch + 动态 M 轴 batch 跳转 | 变长 batch/seqUsed | `compressor_kernel.h:497` / `perf.h:272-276`（batchInfo 用完一个 batch 自动跳下一个非空 batch） |
| dense_lightning_indexer_grad_kl_loss | attention | A2A3/A5 | TND 三级稀疏负载均衡（InitLoad 均分 + avgVal 粗调 + BalanceLoad 精调） | TND 变长，sparseMode=3 | `dense_lightning_indexer_grad_kl_loss_tiling.cpp:588-668`（603-606 init / 614-636 粗调 / 641-643 精调 / 646-650 取 max 最小） |
| dense_lightning_indexer_grad_kl_loss | attention | A2A3/A5 | sparse mask 逐行 DataCopyPad + -inf 填充 | sparseMode=3，actualLenFirstRow<S2_BASE_STEP 走逐行 | `vector.h:445-489`（manifestations 给，未独立 trace） |
| dense_lightning_indexer_kl_loss_grad | attention | A5 | 分核 by metadata + T1 负载均衡（VEC_SY_BASESIZE=128，align64 fast path） | metadata 驱动 | `regbase_common.h:22` / `vector_block.h:399-407`（manifestations 给，未独立 trace） |
| dense_lightning_indexer_softmax_lse | attention | A2A3/A5 | A5 SIMD_VF Regbase 微码（DoScaleVF/DoReduceSumBlockVF） | AIV scale+累加 / reduce-sum block | `vector_vf.h:32-96`（manifestations 给，未独立 trace） |
| dense_lightning_indexer_softmax_lse | attention | A2A3/A5 | 1 AIC 配 2 AIV 的 S1 切分 + group 分批累加（outerG=ceil(gSize/16)） | S1 base 块内 | `half.h:184`（manifestations 给，未独立 trace） |
| flash_attention_score | attention | A2A3/A5 | MmPolicy UNSPLITK（固定 baseM/baseN） | D==192 且 BNSD 且 S1/S2 全对齐 | `general.cpp:3695`（manifestations 给，未独立 trace） |
| flash_attention_score | attention | A2A3 | NRatio 动态配比(CV 间 1:16) | A2A3 S1s2 模板；S2/1024 余数(0,16] 或 S2∈[2049,2304] 且 D=64 且 BNSD，或 KV-L1Reuse | 未 trace（manifestations 给） |
| flash_attention_score_grad | attention | A2A3/A5 | BN2 多基本块分核（splitAxis=BN2） | BN2>=numBlocks 且 D 对齐；isInvalidCol/Row 回退 BN2GS1S2 | `s1s2_bn2.cpp:140-144` / `tiling_normal_regbase.cpp:680`（manifestations 给，未独立 trace） |
| flash_attn | attention (FlashAttention, non-quant GQA, A5-only Regbase) | A2A3/A5 | Workspace 按 platformInfo_.coreNum（物理核数）分配 ring-buffer | fa_tiling.cpp | `fa_tiling.cpp:234-240`（manifestations 给，未独立 trace） |
| fused_causal_conv1d | attention | A2A3/A5 | dim-remainder 专用 vector 函数三分支（no-state path） | 所有分支，dim 对齐性驱动 | 未 trace（manifestations 给） |
| fused_causal_conv1d | attention | A2A3/A5 | 粗粒度 tiling 模式（dim>=1024） | BH，dim>=1024（大模型 dim） | 未 trace |
| fused_causal_conv1d | attention | A2A3/A5 | dim<128 兜底（searchN=1，全归 last core） | BSH，dim<128 | 未 trace |
| fused_causal_conv1d | attention | A2A3/A5 | 模板路由 BH vs BSH（短序列走 BH） | BH/BSH 双模板 | 未 trace（阈值 8 驱动） |
| fused_infer_attention_score | attention | A2A3/A5 | FlashDecode（S2 方向分核归约，末段 LSE 合并） | decode s1==1 且 BN loop<0.4×aicNum，GQA maxActualseq>=2048，noquant>=256，antiquant>=sInnerFactor×2 | 未 trace（CheckFlashDecode 阈值，manifestations 给） |
| fused_infer_attention_score | attention | A2A3/A5 | S1 外切分核（L2 cache 复用） | noquant + maxActualSeqLenQ>=sOuterSize + requiredL2×2>=l2Size | 未 trace（CheckS1OutSplit） |
| fused_infer_attention_score | attention | A2A3/A5 | Cube-Vector 分核融合（1C2V） | 全模板 KERNEL_TYPE_MIX_AIC_1_2 | 未 trace（coreIdx 须 GetBlockIdx()/GetSubBlockNum，AC-016） |
| gather_pa_kv_cache | attention (paged-attention KV gather) | A5 | ND非连续按全局block轮询分核（用满所有核） | A5 ND非连续 (batchCount<coreNum 时按batch分核只用极少核) | `arch35_nd.h:289-413` / `arch35_tiling:547-560`（needCoreNum_=coreNum_ 满核，每核遍历全 batch 只处理 globalBlk%needCoreNum==coreIdx 的 block） |
| gather_pa_kv_cache | attention | A2A3 | cacheline对齐(512B)切块 + sub-dim 交错分核 | A2A3 ND，任务级跨核负载均衡 | `nd.h:112-131`（512B对齐 burst+taskID 轮询分配） / `nd.h:131`（coreNum 非偶数时 VEC_SUBDIM=2 分核退化） |
| incre_flash_attention | attention | A2A3/A5 | All-Vec(纯 Vector matmul)降 Cube 启动/CV 通信开销 | 非 PA/非 GQA/纯 FP16 | 未 trace（headDim>512/GQA/PA/BF16/KV 量化 → 回落 C+V） |
| kv_quant_sparse_flash_attention | attention | A5 | IS_SPLIT_G:G>64 核间切 G | TilingKey IS_SPLIT_G=1(gSize>64) | `tiling.cpp:266` / `tiling.cpp:423-429`(S2_BASE_SIZE=128, workspace=aicNum/2×3buf) / `vector_mla.h:435-440`(CalSparseCalSize aicIdx=aivIdx>>1, CeilDiv(s2RealSize,2))（已 trace 确认机制） |
| lightning_indexer_v2 | attention | A2A3/A5 | isSparseCountOver2K 形态切换（virTopK + s1Base 自适应 + S2 单核） | topk>2048 | 未 trace（manifestations 给） |
| lightning_indexer_v2 | attention | A2A3/A5 | FlashDecode 跨核 S2 归约（首核直出 + 链式 MrgSort4） | S2 被切到多核时 always | `service_vector.h:516-688`（manifestations 给，未独立 trace） |
| lightning_indexer_v2 | attention | A5 | A5 AICPU 预分核（metadata 通路） | A5 only，传入 metadata | `lightning_indexer_v2_metadata.h:29-49`（LI_V2_METADATA_SIZE=8/LD_V2_METADATA_SIZE=7/TOTAL=1024，桶字段 CORE_ENABLE/BN2_START/M_START/S2_START/.../BN2_END/M_END/S2_END/FIRST_LD_DATA_WS_IDX） |
| lightning_indexer_v2 | attention | A5 | M_BASIC_BLOCK 分档（256 vs 128） | A5，gSize>32 \|\| topk>2048 → s1Base=2 | `kernel.h:207/85-87`（manifestations 给，未独立 trace） |
| masked_causal_conv1d | attention | A2A3/A5 | H 粒度 = hReg_ = 128/dtypeSize（VF 寄存器宽度，最小调度单元） | H 方向跨核 | 未 trace（manifestations 给） |
| masked_causal_conv1d | attention | A5 | SearchBestCoreSplit 贪心 H>B>S 3D 满核搜索 | H 满核时 | 未 trace |
| masked_causal_conv1d_backward | attention | A5 | H 方向按 64-tile 精确均分核间负载（q+r 余数）+ UB 二分搜索 | 所有 GM↔UB 搬运 | `masked_causal_conv1d_backward_tiling_arch35.cpp:286-314`（tiles=H_/DIM_ALIGN_ELEMENT(64)，q=tiles/usedCoreNum，r=tiles%usedCoreNum，hMainSize=(q+1)×64, hTailSize=q×64） |
| mixed_quant_sparse_flash_mla | attention | A5 | softmax VF 分档常量化（EQ_128 / LTE_64 / GT_64_LTE_128） | ProcessVec1 每次 s2LoopCount | `csa_block_vector.h:1137-1183`（manifestations 给，未独立 trace） |
| mixed_quant_sparse_flash_mla | attention | A5 | FlashDecode 跨核 Reduce（S2 末段 LSE 合并） | isS2Split 由 ApplyS2MetadataRange 置位 | `csa_block_vector.h:1291-1315`（manifestations 给，未独立 trace） |
| mla_prolog | attention | A2A3/A5 | 算力分组 enableGroupComputeOpt (G=8, 8 核 Qc+4 核 Qr) | PARTIAL 量化 + T==1 + Nkv==8 + aic>=16 + cvRatio!=1，强制 aicNum_=16 aivNum_=32 | `mla_prolog_tiling.cpp:436-441` / `split_n.h:1069-1086`(MatmulAndSyncQcQr 分组双路) / `split_n.h:291-304`（manifestations 给，未独立 trace） |
| mla_prolog | attention | A2A3/A5 | MXFP8 大 batch 切 M 模板（splitMFlag） | MXFP8 + T>=8192 + He∈{7168,7680} + N==128，仅 V3 入口 | `mla_prolog_tiling.cpp:274-281`（splitMFlag_=1 路由）/ `mla_prolog.cpp:45`（V1 splitMMode 局部变量未用，V1 不可达） |
| prompt_flash_attention | attention | A2A3 | N-split-by-Cube（SPLIT_NBS_CUBE/SPLIT_ONEN_CUBE） | A2A3 PageAttention 长序列 | 未 trace（923-940，manifestations 给） |
| prompt_flash_attention | attention | A2A3 | MatmulNorm (enableMatmulNorm, +1e6) | A2A3, fp16+KV-int8, BAND mask, S1/S2>=128, D=128 | 未 trace |
| quant_compressor | attention | A2A3/A5 | FULL_LOAD 高性能小 shape 模板 | BSH + seqSize<=4 + tokenSize<=256 + 950 | 未 trace |
| quant_compressor | attention | A2A3/A5 | K-split 兜底开满核 | mGroupNum*mBaseNum < usedCoreNum 且非 batch 一致模式 | 未 trace |
| quant_compressor | attention | A2A3/A5 | batchConsistency 关 K-split 换确定性 | coff=2（C4A/C4Li）且需 batch 一致 | 未 trace |
| quant_flash_attn | attention | A2A3/A5 | bmm2 结果 UB 跨核直写(BMM2_TOUB) 或 GM ring-buffer 3 槽 | BMM2_TOUB=false | `kernel_mxfp8.h:245-253`（manifestations 给，未独立 trace） |
| quant_lightning_indexer | attention | A2A3/A5 | Key L1 cache hit 复用（isKeyCacheValid_） | Cube arch35，actS2<=256 | 未 trace |
| quant_lightning_indexer | attention | A2A3/A5 | 按 base-block 数均匀分核 + 尾核处理空 batch 清零 | SplitCore（块计数法） | 未 trace（usedCoreNum 须 = blockDim=CalcTschBlockDim，AC-016 step10） |
| recurrent_gated_delta_rule | attention | A2A3/A5 | batch×head work-stealing 跨核负载均衡（IsCurrentBlock/ComputeAvgload） | B×Nv 可能 < vectorCoreNum | 未 trace（arch22 ComputeAvgload 无 maxSeqLen 兜底） |
| recurrent_gated_delta_rule | attention | A2A3/A5 | Blockdim=vectorCoreNum（AIV only，纯 vector 算子无 cube） | always | 未 trace |
| ring_attention_update | attention | A5 | SBH GCD 分组均衡（BN×core 最大公约数） | SBH 两 arch 共用 | `ring_attention_update_tiling_arch35.cpp:802-810`（贪心降核求 gcd 最大化 groupNum）/ `ring_attention_update_tiling.cpp:359`（base） |
| scatter_pa_kv_cache_with_k_scale | attention | A2A3/A5 | 按 token 维度核间分块（needCoreNum=min(numTokens,coreNum)） | Process 末尾 | `simt.h:315-316` / `simt.h:68`(gridDim 跨核循环) / `tiling.cpp:477`（manifestations 给，未独立 trace） |
| sparse_flash_attention_grad | attention | A2A3 | deterministic 独立路径 ScatterAddDeter + 全核 SyncAll | IS_DETER 模式 | `kernel.h:251-263`（manifestations 给，未独立 trace） |
| sparse_flash_attention_grad | attention | A2A3/A5 | FP32 中间(workspace) + Post 阶段 Cast 回 dtype | ORIG_DTYPE_QUERY != DT_FLOAT | `entry_regbase.h:56`（manifestations 给，未独立 trace） |
| sparse_flash_mla | attention (sparse/shared-KV MLA) | A5 | FlashDecode S2-split 跨核归并 | A5 arch35 + S2 长 + 多核有空闲 | `csa_kernel.h:485-496` / `flash_decode.h:33-50`（已 trace 确认：FD_MAX_S2_SPLIT_NUM=2，workspaceNum 限 1..2） |
| sparse_lightning_indexer_grad_kl_loss | attention | A2A3/A5 | host 三级稀疏负载均衡（TND InitLoad+粗调+精调 / BSND Balance4DLoad） | TND 变长 / BSND 稀疏 | 未 trace（与 dense 同源，见 `dense_lightning_indexer_grad_kl_loss_tiling.cpp:588-668`） |
| sparse_lightning_indexer_grad_kl_loss | attention | A2A3/A5 | 3 级 task 流水 + preload 尾巴（runInfos[3] 滚动） | MIX AIC/AIV，每 task V0->C1->V1->C2->V2 | 未 trace |
| sparse_lightning_indexer_grad_kl_loss | attention | A2A3/A5 | 确定性路径: scatterAddResPong ping-pong + 全核 round-robin + bmm3 per-core 偏移 | deterministic=true | 未 trace |
| sparse_lightning_indexer_grad_kl_loss | attention | A5 | MQA N2=1 强约束 + N head 静态分档（arch35 48/24 仅 A5） | N2==1 且 gSizeQuery/Index∈{32,64,128,48} | 未 trace |
| sparse_lightning_indexer_kl_loss_grad | attention | A5 | A5 BSND 负载均衡（Balance4DLoad + sparseValidArray） | A5 BSND | `sparse_lightning_indexer_kl_loss_grad_tiling_general_regbase.cpp:818-848/832-836`（sparseArraySum/balanceNum/Balance4DLoad） |
| stem_oam_prep_paged_kv | attention | A2A3/A5 | 向量化 stemBlock 计数 + 单标量 reduce | ComputTotalStemBlockIndex | 未 trace |
| stem_oam_prep_paged_kv | attention | A2A3/A5 | 两阶段不同分核 + GM workspace 中转 | 算子整体两阶段（K/V flat vs V bias 各取最优并行粒度） | 未 trace |
| stem_oam_prep_varlen_q | attention (Stem OAM varlen Q preprocessing) | A2A3/A5 | blocksPerCore 余数式分核 + maxQb*H_q*batch 任务空间 O(1) 解码 | coreNum>=totalBlocks 每核 1 task 均匀；totalBlocks==0(batch/heads=0) 走 usedCoreNum=1 早退 | 未 trace（余核多分 1 task 存在轻微负载不均，最多差 1 task；对小 totalBlocks(<coreNum) 有核空闲） |
### omni-matmul 类（ops-nn omni-ops AiInfraOps:: 移植物）

| 算子 | 类 | arch | 本算子呈现/变体 | 触发条件 | file:line |
|---|---|---|---|---|---|
| ai_infra_matmul | omni-matmul (dense matmul) | A2A3 | OptimizeLoadBalanceBasicKernel（尾核 baseM 重算） | A2A3 24 核 + baseMNK 基本块 + mCore*nCore<4*aicNum 小轮次 | `base_tiling.cpp:679-717`（best_tasks=CeilAlign(mCore*nCore,aicNum) 让尾核凑满，baseM 上调）（库源，未在本仓 trace） |
| ai_infra_matmul | omni-matmul | A2A3/A5 | AL1 全载（A 一次进 TSCM/A1 Que，MDL config） | fp32 GEMV：m≤16 ∧ 16<n≤16*aicNum ∧ k≥4096 ∧ k%128==0 ∧ transB | `DoAL1FullLoadTiling:1604`（manifestations 给，未独立 trace；m>16 或 k<4096 不命中；ShouldUseDeterministicMultiCoreSplitKwithSmallMN 让位 split-k） |
| ai_infra_matmul | omni-matmul | A2A3 | tile reverse 错位 + rowOrder 错位分核 | BASE 全载所有 shape（kernel 默认） | `base_block.h:194-205`（n 方向 reverse=!reverse） / `base_kernel.h:161-164`（UpdateBasicIndex MMLcm 错位避开 A2A3 同地址冲突）（manifestations 给，未独立 trace；A5 同地址并行本可省但代码保留） |

### gmm 类

| 算子 | 类 | arch | 本算子呈现/变体 | 触发条件 | file:line |
|---|---|---|---|---|---|
| grouped_matmul | gmm | A2A3/A5 | 对角/块均衡分核 MNBlockIdxCompute + LCM 行反转 | blockDimM > thresholdDimM(5) 且非 deterministic；A5 non_quant 改由 GroupedMatmulAswtScheduler 内部 ASWT | `grouped_matmul.h:29`（thresholdDimM=5）/ `grouped_matmul_finalize_routing_utils.h:143-161`（对角）/ `arch35/non_quant/grouped_matmul_basic_kernel.h:52`（A5 ASWT） |
| grouped_matmul | gmm | A5 | weight-quant N-first tail resplit（尾块二分重切 firstTail/secondTail） | EnableTailResplit()：非多多多 && (NZ \|\| transB) && !(A16W4NDPergroup && transB) | `grouped_weight_quant_batch_matmul_tiling.cpp:809-825`（manifestations 给 :809） |
| grouped_matmul_activation_quant | gmm | A2A3 | L1 三缓冲掩盖 MTE2（l1BufNum_=3） | MX pergroup 且 !transA（本算子恒满足） | `basic_api_tiling.cpp:90-116`（manifestations 给，未独立 trace） |
| grouped_matmul_activation_quant | gmm | A2A3 | tail-split 多核协作 BlockScheduler UpdateTailTile | transB 选 SetTailAlign(1,BLOCK_CUBE) vs (1,c0=16)；nBaseTail<mBaseTail | `scheduler:149-178`（manifestations 给，未独立 trace） |
| grouped_matmul_add | gmm | A5 | ASWT WINDOW_LEN=4 + 偶数行 N 反转 | A5 arch35 groupNum==1 | `gmm/common/cgmct/block/block_scheduler_grouped_matmul_aswt.h:29-30`（WINDOW_LEN/EVEN_ROWS） |
| grouped_matmul_add | gmm | A5 | tailSplit mTailCnt/nTailCnt 细粒度负载均衡 | A5 arch35 groupNum==1；tailCnt==0 早退 | `block_scheduler_grouped_matmul_aswt.h:46-48`（mTailCnt/nTailCnt） |
| grouped_matmul_add | gmm | A5 | FormulateBasicBlock baseM/baseN 自适应（16 对齐 + 2:1 平衡） | A5 arch35，按 remainCoreNum=aicNum/groupNum | `block_scheduler_policy.h`（manifestations 给，未独立 trace） |
| grouped_matmul_finalize_routing | gmm | A2A3 | diagonal block dispatch（阈值 5/8） | A2A3 A8W8，blockDimM>5 | `grouped_matmul_finalize_routing_utils.h:143`（blockDimM<=thresholdDimM 退顺序）/ `grouped_matmul.h:23`（thresholdBlockNum=8 "obtained by tests"） |
| grouped_matmul_finalize_routing | gmm | A5 | cgmct Blaze basic block + ASWT scheduler with tail split | A5 全量化路径 | cgmct 库内（manifestations 标"未在本仓 trace"） |
| grouped_matmul_finalize_routing | gmm | A2A3 | avg_m shape-tuned baseM/baseN（A8W8 N=7168/7680,K=2048 特例） | n∈{7168,7680} 且 k==2048 | 未 trace（窄特例 obtained by tests，不该泛化） |
| grouped_matmul_swiglu_quant_v2 | gmm | A2A3/A5 | DynamicTilingSingleN 动态 N 分块 + TryFullLoadA 全载左矩阵 | A4W4 NZ + quantGroupNum==1 + tuningConfig(单 group 总 token 数)>0，仅 NZ | 未 trace（ND 直接 return baseN :276-278；taskNumPerCore<=1 无收益 :263-265） |
| grouped_mat_mul_all_reduce | mc2 (GMM+AllReduce) | A2A3/A5 | 二级 M/N 动态分核（网格分块） | 恒开. coreNum=AIC_NUM，先按 N 切 numBlocksN，余核给 M(splitM) | `kernel.h:115-116`（coreNum%numBlocksN!=0 强制 splitM=1） |

### nn-matmul 类

| 算子 | 类 | arch | 本算子呈现/变体 | 触发条件 | file:line |
|---|---|---|---|---|---|
| batch_mat_mul_v3 (BMM 系列) | nn-matmul | A2A3 | Diagonal core partition（错位分核，UpdateBasicIndex） | arch22 CommonKernel/AswKernel BASE & MultiBatch；仅 transConflict < rowConflict 时应用 | `asw_kernel_advanced.h:127`（UpdateBasicIndex）/ `base_tiling.cpp:239`（CheckandSetDiagonalConflict 条件）（库源，未在本仓 trace） |
| batch_mat_mul_v3 | nn-matmul | A2A3/A5 | MergeBatchAndMAxis（batch→M fold） | batchB==1 && !aTrans && batchA*M<=INT32_MAX；biasWithBatch 时跳过 | `base_tiling.cpp:188/191`（库源，未在本仓 trace） |
| batch_mat_mul_v3 | nn-matmul | A2A3 | L2 cache tile + calOrder | arch22 totalSize>l2Ratio*100MB && cBatchDimAll<usedCoreNum | `base_tiling.cpp:249/302`（库源，未在本仓 trace；isFullLoad 时 mTileCntL2=nTileCntL2=1） |
| dual_level_quant_batch_matmul | nn-matmul (mxfp4 GEMM, 1C2V) | A2A3/A5 | 尾窗口尾块多核重切（mTailTile/nTailTile） | tailWinBlockCnt=totalBlockCnt%aicNum≠0 | `block.h:192-222`（最后一轮按 mTailTile/nTailTile 重算 singleCoreMSplit/NSplit）/ `block.h:204-209`（空 tile 跳过）（已 trace 类似范式） |
| dual_level_quant_batch_matmul | nn-matmul | A2A3/A5 | 边缘块负载均衡 perf search（mBaseTailSplitCnt/GetOuterMAxisTailCnt） | mBaseTail=M%baseM>0 且 transA=false 且 (K 内轴 32B 对齐 OR M>=1792 且非 mxfp4) | `adaptive:323-351` OptimizeEdgeBasicBlock（manifestations 给，未独立 trace） |
| dual_level_quant_batch_matmul | nn-matmul | A2A3/A5 | 小 shape baseM/baseN 重切填满核（AdjustBasicBlock） | oriBlock=ceil(M/baseM)*ceil(N/baseN)<aicNum(8) | `adaptive:199-202`（manifestations 给，未独立 trace） |
| fused_mat_mul | nn-matmul | A2A3/A5 | StreamK 分核（K 维跨核流水） | M*N tile 数不足以铺满核(batchC<=1)，opType∈{none,relu,16cast32,add,mul} | `fused_matmul_basic_streamk_tiling.cpp:28`（IsCapable）/ `:47-50`（add/mul 仅 totalMNCnt<=aicNum/2 才走纯 SK）（已 trace 确认机制，文件名带 fused_matmul 前缀） |
| fused_mat_mul | nn-matmul | A2A3/A5 | Small-N baseM 拉伸 | none/relu N<16；add/mul N<=32 且 K<=4096 | `asw_basic_tiling.cpp:36`(IsSmallNShape)/ `:137`(UpdateSmallNTailInfo)/ `:165`(maxBaseL0C 上限)（库源，未在本仓 trace） |
| fused_mat_mul | nn-matmul | A2A3/A5 | K==0 退化短路（copy/clear 替代 GEMM） | K==0（K_EQUAL_ZERO，prio0） | `input_k_eq_zero_copy_x3.h:34`(add 直 copy x3→y) / `k_equal_zero_tiling.cpp:35`(add/mul/gelu 且 batchC>1 拒)（manifestations 给，未独立 trace） |
| fused_mat_mul | nn-matmul | A2A3/A5 | IterBatch ND-DMA 优化 | IterBatch + batchX3==1 + iterBatchX3>1 | `iterbatch_basic_tiling.cpp:32/37`（SetNeedNdDmaDav3510）（manifestations 给，未独立 trace） |
| fused_quant_mat_mul | nn-matmul (quant+act 融合) | A5 | baseM/baseN 自适应 + mLoops×nLoops 二维分核 | arch35 swiglu SetBaseBlockTiling | `swiglu_tiling.cpp:294-352`（manifestations 给，未独立 trace） |
| gemm_v3 | nn-matmul (addmm/baddbmm) | A2A3 | Tile swizzle 调度（swizzleDirect Zn/Nz + 偶块反向） | A2A3 多核，mLoop*nLoop 较大，swizzleCount>1 | 未 trace（manifestations 给；tile 数≤核数时退线性） |
| mat_mul_v3 (MatMulV3 系列) | nn-matmul | A2A3/A5 | K 维切分（Single/Multi/Deterministic Split-K, Stream-K） | K 大且 MN 分不满核（K≥aicNum*MULTI_CORE_SINGLE_K & ceil(M/128)*ceil(N/128)<aicNum/2） | `base_tiling.cpp:2556`(K 太小退回) / `:2575`(N∈[896,2048] fixpipebound 退 L2split)（库源，未在本仓 trace） |
| mat_mul_v3 | nn-matmul | A2A3/A5 | K 轴错峰（K_SHIFT / stepKa 8→4） | NZ×NZ 权重场景；或 aicNum==24 标准shape 负载均衡 | `base_tiling.cpp:775`（OptimizeLoadBalanceBasicKernel，24 核特定 baseMNK 验证）（库源） |
| quant_batch_matmul_inplace_add (QBMMIA) | nn-matmul (A5 Blaze) | A2A3/A5 | A-L1 full-load（CUSTOM_GMTOAL1） | isAFullLoad_ 条件（L1 预算+分核均匀+repeat-load 比），KERNELTYPE=1(MX/HIF8 with-batch)/3(MX without-batch) | 未 trace（manifestations 给） |
| quant_batch_matmul_v3 | nn-matmul | A5 | A5 StreamK 跨核切 K | MX dtype + 小 M 大 K 核利用率不足 | `qbmm_streamk_tiling.cpp`(TPL_VEC_EPILOGUE_STREAMK_WITH_MMAPI=15)（manifestations 给，未独立 trace） |
| quant_batch_matmul_v4 (aclnnQuantMatmulV5) | nn-matmul/quant-bmm | A5 | basic_block Cost 模型多目标排序 | arch35 BASIC_BLOCK GetBasicBlockTiling 枚举 baseM/baseN/baseK | 未 trace（CompareOptionalResult: cycle 最小→Bub 载入大→mte2BWRatio 高→AL1 尾块大） |
| rotate_quant | nn-matmul (rotation matmul+dynamic quant) | A5 | mL1 核数自适应（arch35 B>1 路径） | A5, 3D rot(B=nKRatio>1), mL1=baseM 时核没用满 | `arch35/tiling.cpp:472-483`（manifestations 给，未独立 trace） |
| sparse_tensor_dense_mat_mul | nn-matmul (稀疏-稠密, scatter-add 主导) | A2A3/A5 | init + SyncAll + atomic 解耦（防初始化与累加竞争） | 所有 atomic 路径 | `tiling_arch35.cpp:319`(SetScheduleMode(1)) / `B16 InitWorkspaceGm:85-94+SyncAll:93` / `B32 InitOutputGm:103-112+SyncAll:111`（manifestations 给，未独立 trace） |
| sparse_tensor_dense_mat_mul | nn-matmul | A2A3/A5 | 退化 shape 短路（EMPTY_Y / ZEROING_Y） | m==0\|\|p==0（EMPTY）/ n==0（ZEROING） | `zeroing.h:34-48`（manifestations 给，未独立 trace） |
| transpose_batch_mat_mul | nn-matmul (transpose-fused BMM) | A2A3/A5 | merge-batch-into-M（batch 维合进 M 轴做单 GEMM） | BMM_TRANS / TRANS_BMM_TRANS 模式 | `block.h:410-416`(mergeBatchK) / `block.h:463`(_TRANS_TRANS 拆回二维) / `transpose_batch_mat_mul.h:138`（已 trace 确认 block.h 存在） |
| transpose_batch_mat_mul | nn-matmul | A2A3/A5 | 错位分核（UpdateBasicIndex diagonal stagger） | rowOrder==0（L2Cache 启用），按 Lcm(mCntUse,nCntUse) 错位 | `transpose_batch_mat_mul_block.h:171`(rowOrder) / `:236`(MMLcm nIdx 错位) / `:55`(DIAGONAL_THRESHOLD=5)（已 trace 确认三处行号） |
| transpose_batch_mat_mul | nn-matmul | A2A3/A5 | host TuneBaseMN/TuneBaseMKN 启发式 baseM/N 选择 | bf16/fp16；core utilization<0.6 时换 divisor=2 半起点 | `base_tiling.cpp:188`(fp32 早退) / `:201`(divisor=2) / `:227`(BasicBlock+L2Tile 早退)（库源，未在本仓 trace） |
| weight_quant_batch_matmul_v2 | nn-matmul (weight-only quant BMM) | A2A3/A5 | cache tiling 复用（GetTilingFromCache/InvokeCacheTiling） | CUSTOM，按 (mCeilDiv BLOCK_CUBE, k, n, hasBias, transA, transB, isNz, aicNum) 查 cache | `weight_quant_batch_matmul_v2_tiling_custom.cpp:724`(GetTilingFromCache) / `:746`(CheckCacheTiling) / `:760-761`(< 0.5*aicNum 拦截) / `:768`(InvokeCacheTiling)（已 trace 确认四点） |

### mc2 类（collective communication / MoE comm）

| 算子 | 类 | arch | 本算子呈现/变体 | 触发条件 | file:line |
|---|---|---|---|---|---|
| distribute_barrier | mc2 (barrier) | A2A3/A5 | status toggle 0↔1 翻转（免显式清状态头） | InitStatus dataState_==0 写1 否则写0；CleanStatus 只清本次槽 | `distribute_barrier.h:196-200`(toggle) / `:349-355`(CleanStatus)（已 trace 确认 toggle 机制） |
| distribute_barrier | mc2 | A2A3/A5 | 监工核 + 工作核分工（aivId 0 不参与 rank 分发） | Process aivId_==0→TimeOutTest，其余→BarrierProcess | `distribute_barrier.h:377-381`(Process 分流) / `:268`(sendAivNum_=aivNum_-1)（已 trace 确认） |
| distribute_barrier | mc2 | A2A3/A5 | ReduceSum 标量聚合 + UB 32B 对齐 packed flag | WaitStatus DataCopy 搬 sendRankNum 个 flag，ReduceSum 聚合，scalar GetValue 比较阈值 | `distribute_barrier.h:331-336`(WaitStatus) / `:325`(compareTarget)（已 trace 确认机制） |
| distribute_barrier_extend | mc2 | A2A3/A5 | ReduceSum 汇总状态位替代逐 rank 轮询 | WaitStatus ReduceSum(sendRankNum*8)，GetValue 比对 compareTarget | 未 trace（manifestations 给；状态位用 float 1.0 Duplicate，结果==N 即全员就位） |
| engram_fetch | mc2 | A5 | per-rank 核精确分配（GetCoreAssignment） | DEFAULT 分支 totalBlocks>=numRanks | `engram_fetch_arch35.h:234-241`（manifestations 给，未独立 trace） |
| engram_fetch | mc2 | A5 | sender/receiver/flagCore 三角色分核并发（TRAIN） | numSendCores=totalBlocks/2 | 未 trace（InitCoreRoles:288-307，totalBlocks<=1 退化单核兼任） |
| engram_fetch_grad | mc2 | A2A3/A5 | per-entry 段切并行（segLen=ceil(numEntriesPerRank/totalBlocks)） | UniqueScatterAdd 全场景 | 未 trace（prefixCount 前缀偏移保 unique 输出连续） |
| engram_fetch_wait | mc2 | A5 | AIV-only 双保险 + 自适应分核（GetCoreAssignment） | 通信同步算子，仅需 Vector 核 | `arch35.h:77`(if ASCEND_IS_AIV) / `utils.h:58-75`(GetCoreAssignment)（manifestations 给，未独立 trace） |
| inplace_matmul_all_reduce_add_rms_norm | mc2 (通算融合) | A2A3/A5 | SyncAll + batch_mode 全核同启 | MC2 通算融合全场景 | `tiling.cpp:174-178`（manifestations 给，未独立 trace） |
| matmul_all_reduce | mc2 (MM-Comm 融合) | A2A3 | L2 cache 双层切分（310P 主，910B 可选） | totalSize≥l2CacheSize 或单矩阵≥singleMatrixSize 且 mTileBlock*nTileBlock≥cubeCoreNum | `base.cpp:1109-1115`（manifestations 给，未独立 trace） |
| matmul_all_reduce_add_rms_norm | mc2 | A2A3/A5 | Blockdim=AICoreNum, AIV 2:1 配比 batch_mode | PostTiling SetBlockDim(aicCoreNum)+SetScheduleMode(batch_mode=1) | `matmul_all_reduce_add_rms_norm_tiling.cpp:174-178`（manifestations 给，未独立 trace） |
| mega_moe | mc2 (distributed MoE) | A2A3 | epilogueGranularity expertPerRank 自适应 | arch22 epilogue 分核 | `mega_moe.h:307-318`(INT8 epr>4→epr-3; BF16 epr>2→epr-2)（manifestations 给，未独立 trace） |
| moe_distribute_combine_setup | MC2 (MoE 通信) | A2A3/A5 | coreIdx 偏移分核 (coreIdx_+epRankId)%aivNum | 多 rank 多卡，避免不同 rank 核映射同一对端窗口热点 | `arch22.h:215` / `arch35.h:187`（manifestations 给，未独立 trace） |
| moe_distribute_combine_teardown | MC2 | A2A3/A5 | rank 维 + token 维 双重均分分核（前缀余数补偿） | WaitDispatch 按 rank 分核，LocalWindowCopy 按 token 分核 | `arch22.h:222-236/307-316` / `arch35.h:186-216`（manifestations 给，未独立 trace） |
| moe_distribute_combine_v2 | MC2 (AllToAllV) | A2A3/A5 | 全 AIV 多核并行 + 不均衡余数分配 | 所有路径：activeMaskBsCnt_/aivNum 分核，余数前几核多处理 1 个 token | `a5_ccu.h:271`(SplitRank) / `v2.h:1322-1332`(余数分配) / `v2.h:1333`(空核 return)（manifestations 给，未独立 trace） |
| moe_distribute_combine_v3 | mc2 (MoE Combine) | A5 | batch mode 全核同启 + CalcTschBlockDim 分核 | 含跨核 SyncAll/flag 同步 | `v2_tiling.cpp:1865/1870`(numBlocks=CalcTschBlockDim, SetScheduleMode(1)) / `arch35.cpp:717` / `a5_mte.h:828`(SplitCoreCal) / `:858`(空核 return) / `v2.h:753`（manifestations 给，未独立 trace） |
| moe_distribute_combine_v3 | mc2 | A2A3/A5 | per-core workspace 切片 | mask 计算 workspace(MASK_CALC_NEED_WORKSPACE=10KB/核) | `a5_mte.h:538`(maskCalcWorkspaceGM_=workspaceGM+coreIdx_*10KB) / `v2_tiling.cpp:1596`(workspace=16MB+aivNum*10KB)（manifestations 给，未独立 trace） |
| moe_distribute_dispatch_setup | mc2 | A5 | 分核 SplitToCore 余数前缀分配 | Init 阶段发数据/发状态 | `arch35.h:511-531`(curSendCnt/curUseAivNum 整除+余数) / `:520-522`(共享专家 newAivId 换算)（manifestations 给，未独立 trace） |
| moe_distribute_dispatch_v3 | mc2 | A2A3/A5 | 核间任务按余数前缀分配（SplitToCore） | SendToMoeExpert/SendToSharedExpert/SetStatus | `v2.h:566-586`(余数前缀核多担1) / `:576`(共享专家后段核 isFront=false 反向换算)（manifestations 给，未独立 trace） |

### moe 类（routing/permutation）

| 算子 | 类 | arch | 本算子呈现/变体 | 触发条件 | file:line |
|---|---|---|---|---|---|
| moe_init_routing | moe | A2A3/A5 | FullLoad 单核融合（TilingKey 0） | cols<=16376 且 UB 容得下 sortSpace+gatherSpace（IsFullLoad 试算 remainUbAfterSort>0），原始 key1 | `tiling.cpp:661-691`（manifestations 给，未独立 trace） |
| moe_init_routing | moe | A2A3/A5 | Gather splitFlag 三态切分（SPLIT_N/K/ACTIVATE_ROW） | Tiling4GatherOutCompute 按形状选 SplitK(n<aiv&n<k)/SplitN(默认)/SplitRow(n/2>activateNum) | `tiling.cpp:538-544`(UB 装不下 kFactor/=2 自降粒度) / `:693-712`（manifestations 给，未独立 trace） |
| moe_init_routing_v2 | moe | A2A3/A5 | A5 SIMT 线程级并行 src_to_dst 反演 | A5 dropless/droppad，替代 A2A3 Vector+scalar 循环反演 | `src_to_dst_op_simt.h:78-88`(ComputeSimt, THREAD_NUM=2048) / `src_to_dst_with_capacity_simt.h:58-65/95-116`(ComputeCapacitySimt) / `src_to_dst_op.h:70-108`(A2A3 assist 查表对比)（manifestations 给，未独立 trace） |
| moe_init_routing_v2 | moe | A2A3/A5 | 多核归并树 4^ceil(log4(N)) 对齐 MRG_LIST_NUM=4 | totalLength>sortLoopMaxElement 的 multi_core 排序 | `tiling.cpp:666-670`(needCoreNum=4^ceil(log4)) / `:733-735`(needCoreNum<=4 跳过中间归并)（manifestations 给，未独立 trace） |
| moe_init_routing_v2_grad | moe | A5 | 跨核并 H（SplitH, arch35） | topK<=64 && N<aivNum && N<H/512/typeSize | `split_h_tiling_arch35.cpp:56`（manifestations 给，未独立 trace） |
| moe_init_routing_v3 | moe | A2A3/A5 | 多核归并核数限制 4^x | 多核排序 | `tiling.cpp:1268` / `:1339`(needCoreNum<=MRG_LIST_NUM 无中间归并)（manifestations 给，未独立 trace） |
| moe_re_routing | moe | A5 | 二维分核 ReRegbase（R×E 切块） | A5 且 rankNums<5 && expertNum!=1 | `re_tiling.cpp:39-55` / `re_tiling.h:32-36`（manifestations 给，未独立 trace） |
| moe_token_permute_with_routing_map | moe | A2A3/A5 | 4 路归并核数对齐 4^x | 非 pad 多核 sort | `tiling.cpp:784`(needCoreNum=4^CeilLog4, perCoreElements 32 对齐 SORT32_ALIGN_ELEMENT)（manifestations 给，未独立 trace） |
| moe_token_permute_with_routing_map | moe | A2A3/A5 | schedule_mode=1 独占全核 | 所有分支（含核间 SyncAll 同步） | `tiling.cpp:721`(PostTiling SetScheduleMode(1))（manifestations 给，未独立 trace） |
| moe_token_unpermute_with_routing_map_grad | moe | A2A3/A5 | A5 用 Fill(GM) 替代 InitOutput 分核并行清零 | A5 arch35 probNotNone 两分支(key=1/11) | `prob_not_none_drop_pad_false.h:84-93` / `prob_not_none_drop_pad_true.h:57-73`(按 taskNum=tokensNum*numExpert 重算 initFormerCoreNum/initNum)（manifestations 给，未独立 trace） |

### ffn / mhc 类

| 算子 | 类 | arch | 本算子呈现/变体 | 触发条件 | file:line |
|---|---|---|---|---|---|
| ffn_worker_batching | ffn | A2A3/A5 | RECV 限核"只增不减"（arch35 增式限核 vs A2 flat-32） | A5(64核+4T 带宽) RECV 路径，Y 大到每核可分满 64 行(TH_RECV_MIN_ROWS_PER_CORE) | 未 trace（manifestations 给） |
| ffn_worker_batching | ffn | A5 | RECV group_listing 复用 NORM 的 O(Y) 多核实现替换 O(E×Y) 单核 | arch35 RECV 路径 + 高 expert 数(DeepSeek 级 E=128/256) | 未 trace |
| ffn_worker_batching | ffn | A2A3/A5 | sort MultiCore MrgSort 4 路归并树形缩减 | 多核 sort 且 needCoreNum>MRG_LIST_NUM(4) | 未 trace（log4(N) 层，2 个 workspaceGms ping-pong） |
| mhc_post_backward | mhc | A2A3 | frontCore/tailCore 不均分分核（arch22） | totalTasks 不能被 coreNumber 整除 | 未 trace（arch22 tiling:199-205，frontCore=totalTasks%coreNum 跑 ceil） |
| mhc_pre | mhc (fused RmsNorm+matmul+projection+residual) | A2A3/A5 | Ping-pong workspace double-buffer across cube/vector passes（PARALLEL_NUM=2） | SPLIT_BS / SPLIT_ND | `split_bs.h:204,370,262` / `split_nd.h:513` / `tiling.cpp:675-678`(workspace 公式)（manifestations 给，未独立 trace） |
| mhc_pre_backward | mhc (1C2V Regbase) | A2A3/A5 | 1C2V Cube-Vector 流水 + CrossCore flag 交错（C0↔V2↔C1） | 恒生效（TilingKey=0,ScheduleMode=1） | 未 trace（CrossCoreSetFlag/WaitFlag index 0x2, C0 flag 0x9, C1 flag 0x8；nD 极小<128 退单核 InitStage2AndDataCopy:323-325） |
| mhc_pre_backward | mhc | A2A3/A5 | alpha_grad 跨核 reduce 仅末核执行 | Process blockIdx==GetBlockNum-1 才进 ProcessV3 | `kernel.h:365-368`（manifestations 给，未独立 trace；bias_grad 跨核用 SetAtomicAdd<float>() 走 atomic） |
| mhc_pre_sinkhorn | mhc (fused RmsNorm+Matmul+Sinkhorn) | A5 | CV-fused cube+vector on same physical core（M-split） | arch35 TilingKey=1001/2001（M-split） | 未 trace（bs<256*aicCoreNum 时 M-split 留核空闲，K-split 1000/2000 反优） |
| mhc_pre_sinkhorn_backward | mhc (Sinkhorn 梯度) | A2A3/A5 | 跨核 AtomicAdd 累加（gradPhi/gradAlpha/gradBias） vs 确定性 WS 分核+规约 | 所有路径；默认路用 SetAtomicAdd/IterateAll<false>(...,1)，确定性路改分核写 WS 再 ComputeDeterministic 跨核 sum | 未 trace |

### posembedding 类

| 算子 | 类 | arch | 本算子呈现/变体 | 触发条件 | file:line |
|---|---|---|---|---|---|
| apply_rotary_pos_emb | posembedding (RoPE 融合) | A2A3/A5 | double buffer 流水掩盖（arch22 AB/AB_CAST & arch35 BAB/ABA） | arch22 AB/AB_CAST bufferNumdb=2；arch35 BAB 全 bufferNum=2，ABA DOUBLE_BUFFER=2 | `ab.h:46-49/79-81` / `ab_cast.h:81-83` / `aba_and_ba.h:78-81` / `bab.h:53-56` / `small.h:44`(SMALL bufferNum=1)（manifestations 给，未独立 trace） |
| apply_rotary_pos_emb | posembedding | A5 | SplitCore 两套方案择优（arch35 BAB/ABA） | B/S 都不能整除核数时 | `bab_arch35.cpp:108-147/97` / `aba_and_ba_arch35.cpp:83-133`（manifestations 给，未独立 trace；比较 usedCoreNum*ubFactorS 取大者） |
| inplace_partial_rotary_mul | posembedding (interleave) | A5 | B/S 双轴自适应分核（比较两方案取 usedCoreNum 大者） | A5 BAB / ABAAndBA | `tiling_bab.cpp:50-94` / `tiling_aba_and_ba.cpp:59-92`（manifestations 给，未独立 trace；B 或 S 能被核数整除时单轴早退） |
| rope_with_sin_cos_cache | posembedding | A2A3/A5 | front_core/tail_core 不均分 token + 每 core 多 loop | numTokens 不被 coreNum 整除 | `tiling.cpp:245-247`(front=numTokens%coreNum 多 1, tail=floor) / `:256-265`(每 core 内 maxNPerLoopForUb 再分 loop)（manifestations 给，未独立 trace） |
| rotary_position_embedding | posembedding (RoPE) | A2A3/A5 | FullLoadXD 小 shape 单核全载 | membase RotateHalf，cos 倒数第二维==1(XY1D/111D 广播)，formerCoreNum<=aivNum/2 | `rope_rotate_half_tiling.cpp:498-535` / `:476`(formerCoreNum 上限检查)（已 trace 确认 FullLoadXD/formerCoreNum 逻辑存在，行号 :149/:178/:212/:220 对应 CheckRotHalfFullLoadXDConds/CalcFullLoadXDTiling） |
| rotary_position_embedding_grad | posembedding | A5 | UB 切分纳入分核决策（usedCoreNum*ubFactorS） | arch35 BAB 模板 | `bab.cpp:110-126`（manifestations 给，未独立 trace） |

## shape 驱动选择（阈值 + 为什么）

| shape 触发 | 阈值 | 为什么是这个阈值（依据） |
|---|---|---|
| `blockDimM` 大小分流（GMM/BMM A2A3） | `thresholdDimM=5`（A2A3），`=1`（310P/arch200） | `grouped_matmul.h:23-31` / `transpose_batch_mat_mul_block.h:55`(DIAGONAL_THRESHOLD=5) 注释明确"obtained by tests, threshold for distinguishing strategies for large/small shapes"。block 数足够铺 8×8 对角时对角才优于顺序，否则对角反而 load balance 变差——故"obtained by tests"不是越大越好 |
| 对角子块网格 | `thresholdBlockNum=8` | 同上注释"8 is the threshold of basic block numbers in both directions when using diagonal strategy"。8×8=64 子块网格是 cube 核数（A2A3 24~30）的约 2 倍冗余，保证满核后还有错峰空间 |
| BMM diagonal 启用 | transConflict < rowConflict | `base_tiling.cpp:239` CheckandSetDiagonalConflict。只有错位后冲突数更少才启用，否则跳过 |
| chunk_gated_delta_rule 组长 | `maxGroupLength = P_NUM × aiCoreNum × 64` | `chunk_gated_delta_rule_tiling.cpp:122`，c=64（chunk size），P_NUM 是单核最大 chunk 数。组长大→SyncAll 次数少但 workspace 超 GM；组小→SyncAll=ceil(T/maxGroupLength)×B 爆涨。p=2 是 workspace 与同步次数的折中 |
| FlashDecode（FIA）开启 | decode s1==1 且 BN loop<0.4×aicNum，GQA maxActualseq>=2048 / noquant>=256 / antiquant>=sInnerFactor×2 | CheckFlashDecode 阈值。0.4 比例 + 2048 是经验值：loop 数低于核数 40% 说明 cube 严重空载，值得引入跨核归约开销；KV>=2048 才让切多核的归约成本被并行收益覆盖 |
| S1 外切（FIA） | noquant + maxActualSeqLenQ>=sOuterSize + requiredL2×2>=l2Size | L2 阈值×2：要求两倍 L2 冗余才确保 S1 外切后相邻核 L2 不互相 evict |
| mla_prolog 切 M | MXFP8 + T>=8192 + He∈{7168,7680} + N==128 | `mla_prolog_tiling.cpp:276-278`，8192 是 BS>=8K 阈值，N==128 是 MLA q head 维固定值，He∈{7168,7680} 是 LLaMA/Mistral 的 hidden size 离散取值 |
| mla_prolog 算力分组 | PARTIAL + T==1 + Nkv==8 + aic>=16 + cvRatio!=1 | `mla_prolog_tiling.cpp:436-441`，强制 aicNum=16/aivNum=32。BS=1 低时延场景 Qc(D 大)8 核 + Qr(Dr 小)4 核 = 12 cube 满载 |
| weight-quant tail resplit | 非多多多 && (NZ \|\| transB) && !(A16W4NDPergroup && transB) | `grouped_weight_quant_batch_matmul_tiling.cpp:815-825`。多多多场景 tile 数足够多不需 resplit；ND 非转置无 NZ 分形对齐收益；A16W4NDPergroup+transB 组合 resplit 会破坏 pergroup K 对齐 |
| wqbmm cache 拦截 | cubeBlockDimM×cubeBlockDimN < 0.5×aicNum | `weight_quant_batch_matmul_v2_tiling_custom.cpp:760-761`。分核数小于总核数一半判劣解拦截，避免 cache 命中却核利用不足 |
| compressor dBaseSize 缩放 | sameSeqUsed && mSize <= mBaseSize×(aiCoreNum/dBaseBlockNum) | `compressor_kernel_perf.h:224`。batch 间等长（sameSeqUsed）才能保证缩放后 M 轴均分，否则保守退回 dBaseSize=64 |
| compressor SplitK (A5) | dBasicBlockNum×mBaseNum < usedCoreNum 且 batchConsistency != 3 | 950 仅 8 core，headDim=512 时 D 组=4 不够开满 8 核，切 K 凑满核；batchConsistency==3 强制不切保 batch 一致性 |
| fused_mat_mul StreamK | M×N tile 不足铺满核(batchC<=1) 且 add/mul 时 totalMNCnt<=aicNum/2 | `fused_matmul_basic_streamk_tiling.cpp:28/50`。纯 SK 要求 totalMNCnt<=aicNum/2 否则 SK 产生的 DP fixpipe tile 无法融合 add/mul |
| mat_mul_v3 split-K | K>=aicNum×MULTI_CORE_SINGLE_K 且 ceil(M/128)×ceil(N/128)<aicNum/2 | `base_tiling.cpp:2556`。K 太小头尾开销>收益退回；N∈[896,2048] fixpipebound 退 L2split |
| moe_re_routing 2D | rankNums<5 && expertNum!=1 | `re_tiling.h:32-36`。rank 数少时单轴按 rank 分核打不满 A5 的 8 核；rank>=5 单轴已满 |
| moe_init_routing_v2_grad SplitH | topK<=64 && N<aivNum && N<H/512/typeSize | `split_h_tiling_arch35.cpp:56`。N 维打不满核但 H 巨大时把 idle 核用于 H 维并行 |
| ring_attention_update GCD | BN(b=B*N) 与 maxCore 求 gcd | `arch35.cpp:802-810`。贪心降核求 gcd 最大化 groupNum，保证 BN 维不出现尾核空闲 |
| kv_quant_sparse_flash_attention IS_SPLIT_G | gSize>64 | `tiling.cpp:266`。两 cube 核协作处理一个 S1 tile，gSize>64 才让协作开销被并行收益覆盖 |
| sparse_flash_mla FD workspaceNum | 1 <= workspaceNum <= 2 (FD_MAX_S2_SPLIT_NUM) | `flash_decode.h:33-50`。S2 切成最多 2 段，超出未定义 |
| chunk 求逆块大小 | INVERSE_SHAPE=32（chunkSize=64 的一半） | 32×32 块用 AIV Gather+Broadcast+MulAddDst 迭代求逆，UB 占 5×N² float。改大超 UB，改小求逆块数多变多 cube 算量 |
| 64-tile（masked_causal_conv1d_backward） | DIM_ALIGN_ELEMENT=64 | `tiling_arch35.cpp:290`。64 是 VF 一次 LoadAlign 的元素宽度（128B/dtypeSize，fp16=64），核间最小调度单元不能再细 |
| apply_rotary_pos_emb FullLoadXD | formerCoreNum<=aivNum/2 | `rope_rotate_half_tiling.cpp:476`。单核全载节省 MTE 必须保证单核负载不超过节省的 MTE 开销 |
| distribute_barrier 超时 | A5 建议 5000000us | `distribute_barrier.h:261/44`(CYCLES_PER_US=50)。过小误判 assert 退出致 SyncAll 失配 hang |

## 实现变体对比

### A2A3 vs A5 本质区别

| 维度 | A2A3 | A5 |
|---|---|---|
| 同地址并行 | 受限（cube 写同 GM cacheline 串行化）→ 必须**对角错峰**规避 | 已支持（`BlockGroupedMatmulBuilder` 原生）→ 改用 **ASWT 滑窗**吃 L2 局部性 |
| 映射策略 | `MNBlockIdxCompute` 对角 + LCM 行反转（`finalize_routing_utils.h:143-161` / `transpose_batch_mat_mul_block.h:236` MMLcm） | `GroupedMatmulAswtScheduler` 4 行滑窗 + 偶数行 N 反转（`block_scheduler_grouped_matmul_aswt.h:29-30`） |
| 尾块处理 | `BlockScheduler UpdateTailTile`（mBaseTail/nBaseTail 二次切） | `mTailCnt_/nTailCnt_` + `tailSplit_`（ASWT 内建） |
| AIC/AIV 配比 | 1C2V MIX（`KERNEL_TYPE_MIX_AIC_1_2`），coreIdx 须 `GetBlockIdx()/GetSubBlockNum` | 1C2V 同样，但 A5 有 Regbase/SIMT VF 微码路径 |
| 负载均衡宿主 | host tiling 静态算（如 compressor FULL_LOAD host 预 splitCoreParam） | host + AICPU 预分核（metadata 通路，`lightning_indexer_v2_metadata.h` / `ai_infra_sparse_flash_attention_pioneer common.h:278-357`） |
| workspace 分配 | 按 totalBlocks（注意 AC-001 反例：多 block 映射同物理核） | 按 platformInfo_.coreNum（物理核数，flash_attn 范式） |
| 退化短路 | sparse_tensor_dense_mat_mul EMPTY/ZEROING、fused_mat_mul K==0 copy | 同 + A5 用 Fill(GM) 分核清零替 InitOutput（moe_token_unpermute_grad） |

A2A3 的对角是为了**规避硬件限制**（同地址并行串行），A5 的 ASWT 是为了**利用硬件能力**（L2 局部性）。两者硬件本质不同但同属输出块到核的映射策略——A2A3 把相邻核映射到不同 M/N 区段避免撞，A5 把相邻核映射到相邻 M 行同 N 区段复用 weight。

### 算子类间差异

- **GMM 类**：输出是 M×N 矩阵，映射函数围绕 `(mIdx,nIdx)`；A2A3 用对角/顺序二分（thresholdDimM=5），A5 用 ASWT + tailSplit + FormulateBasicBlock 三件套。weight-quant 路径加 N-first tail resplit。
- **nn-matmul 类（BMM/mat_mul_v3/fused_mat_mul）**：共享 `base_tiling.cpp` 库。BMM 加 batch→M fold（MergeBatchAndMAxis）与 diagonal stagger；mat_mul_v3 加 K 维切分（split-K/stream-K/deterministic）；fused_mat_mul 加 K==0 退化短路 + Small-N 拉伸。dual_level_quant/double-level 加尾块多核重切 + 边缘块 perf search。wqbmm 加 cache tiling 复用 + 拦截阈值 0.5。
- **Attention 类**：输出是 B×N×S（或 BN×S），映射函数围绕 `(bIdx,nIdx,s1Idx,s2Idx)`；decode 走 FlashDecode 切 S2，prefill 走 S1 外切或 BN2 分核。compressor 加 FULL_LOAD（host 预算静态分核）+ dBaseSize 缩放。
- **稀疏/变长类**（dense/sparse lightning_indexer 系）：输出块内实际计算量差异大，朴素按 tile 数均分会木桶，必须 host 三级负载均衡按 `sparseValidArray` 真实工作量分。A5 加 metadata device-visible 分核（host 写边界 kernel 读）。
- **递归类**（chunk_gated_delta_rule / recurrent_gated_delta_rule / ai_infra_recurrent_gated_delta_rule）：序列 T 有时间依赖不能纯并行，按 `maxGroupLength` 分组，组内 3 stage 并行、组间串行刷新 state。recurrent 用 work-stealing（IsCurrentBlock/ComputeAvgload）消化 batch×head 不均。
- **mc2 类**（distribute_barrier / moe_distribute_* / matmul_all_reduce）：核间需 SyncAll 强屏障，host 必 SetScheduleMode(1) BATCH_MODE 全核同启。distribute_barrier 用 status toggle 0↔1 + CleanStatus 防跨调用串味；监工核 + 工作核分工（aivId 0 不参与 rank 分发）。MoE AllToAllV 用余数前缀补偿（前 r 核多 1）+ per-core workspace 切片（coreIdx_ 偏移避 AC-001）。
- **moe routing 类**：多核归并树 4 叉对齐 `MRG_LIST_NUM=4`（needCoreNum=4^CeilLog4）；A5 用 SIMT 线程级并行替 A2A3 Vector+scalar 循环反演。moe_re_routing rank 少时 R×E 2D 分核。
- **mhc 类**：Ping-pong workspace（PARALLEL_NUM=2）跨 cube/vector pass 掩盖 MTE3/FIX latency；1C2V CrossCore flag 交错（C0↔V2↔C1）；alpha_grad 跨核 reduce 仅末核执行（避 AtomicAdd 竞争）。
- **posembedding 类**：B/S 双轴自适应分核（比较两方案取 usedCoreNum×ubFactorS 大者）；FullLoadXD 小 shape 单核全载（formerCoreNum<=aivNum/2）。

## 收益

- **GMM/BMM 对角分核**：大 group + 小 M/N 场景把 tile 均匀压到全部 cube 核，避免 `count%coreNum` 空转。`transpose_batch_mat_mul_block.h:236` MMLcm 错位让相邻核读不同 N-tile 的 B 复用 A，提升 L2 命中。
- **A5 ASWT window=4**：相邻 4 block 复用 weight 行，L2 hit rate 提升；配合 tailSplit 消除尾核空转。
- **weight-quant tail resplit**：N 轴尾块二分重切（firstTail/secondTail）减少尾块空核，NZ/transB 场景显著。
- **dual_level_quant 尾块多核重切**：尾轮 mTailTile×nTailTile 个空闲核二次切尾块，避免末核拖尾。
- **compressor FULL_LOAD**：loopTimes=1 单趟跑完，省 SkipOneLoop/batch 跳转开销；decode 首步/极小 batch 场景。
- **compressor dBaseSize 缩放 / SplitK**：D 方向多开核（8/16 组），coreGroupNum=aiCoreNum/dBaseBlockNum；A5 D 组不够切 K 凑满核。
- **chunk_gated_delta_rule 分组**：对齐 aiCoreNum 让 stage1 满载，SyncAll 次数 = ceil(T/maxGroupLength)×B 被压到最低。
- **host 三级负载均衡**：稀疏长序列省时显著（按 s2RealSize 而非 T 均分）；不均衡会导致尾核拖慢整体 wall-clock。
- **distribute_barrier toggle**：省 barrier 结束后对 status 头区全量清零往返，CleanStatus 只清本次槽，降低 MTE3 写回量。
- **distribute_barrier ReduceSum 聚合**：一次 DataCopy+一次 ReduceSum 替代逐 rank 标量读，把 N 次 GM→Scalar 降为 1 次 GM→UB→Vector，barrier latency 不随 worldSize 线性恶化。
- **moe SIMT src_to_dst**：A5 `__simt_vf__` LAUNCH_BOUND(2048) 起线程束替 A2A3 assist 查表逐元素散写，快得多。
- **wqbmm cache tiling**：命中免跑 MultiCoreMatmulTiling.GetTiling（慢），拦截 0.5×aicNum 劣解。
- **moe distribute 余数前缀补偿**：前 r 核多担 1，负载均衡无尾核拥塞。

多数阈值注释为"obtained by tests"，说明是实测最优而非理论推导；当前真值见各 file:line，无独立 profiling 数据时不强行定量。

## 负优化条件

| 负优化场景 | 何时反而变差 |
|---|---|
| 对角策略被绕过（GMM/BMM A2A3） | `blockDimM<=5` 或 `thresholdDimM==1`（310P）或 `deterministicFlag==1` 时强制退顺序；BMM `transConflict>=rowConflict`（base_tiling.cpp:239）跳过对角。此时若 shape 实际较大（blockDimM=4 但 blockDimN 极大）大 N 方向负载不均 |
| block 数不足以铺对角 | block 数 < 8×8=64 时强开对角反而 load balance 变差——故阈值"obtained by tests"不是越大越好 |
| ASWT window 退化 | `mTileNum<4` 时 window 退化为 mTileNum，无 L2 复用收益；tailSplit 仅 groupNum==1 启用，多组时不生效 |
| weight-quant resplit 三禁 | 多多多 / 单单单 ND 非转置 / A16W4NDPergroup+transB 三种情况 `EnableTailResplit` 返 false，强开破坏对齐 |
| wqbmm cache 漏拦截 | cache 命中但 shape 实际变化（未 ceil 到 BLOCK_CUBE 粒度）→ 用了错误 tiling；拦截阈值 0.5 太松时小 shape 走 cache 反而核利用不足 |
| FULL_LOAD 撑爆 L1 | tokenSize>256 仍强 FULL_LOAD → 单核一次搬全部 mBase×tokenSize，L1 抖动；只能走 NORMAL |
| compressor SplitK 破一致性 | batchConsistency==3 时强切 K 破坏 batch 一致性（同一 batch 跨核），与 deterministic 需求冲突 |
| dBaseSize 缩放不生效 | sameSeqUsed=false（batch 间 seqUsed 不等长）则不缩放，退 dBaseSize=64（保守正确） |
| fused_mat_mul StreamK 退化 | add/mul 且 totalMNCnt>aicNum/2 时退回 BASIC（DP fixpipe tile 无法融合 add/mul）；mat_mul_v3 split-K 在 N∈[896,2048] fixpipebound 退 L2split |
| chunk_gated_delta_rule 小 batch 短 seq | nv×numChunk < aiCoreNum → 大量核空转 formerCoreNum=totalChunk，性能塌；无 fallback |
| recurrent work-stealing 倾斜 | avgload 依赖运行时 GetValue(cuSeqlens) 无法静态预估；arch22 ComputeAvgload() 无 maxSeqLen 兜底，单 batch 长时负载倾斜 |
| FlashDecode 误开 | 小 KV 或 loop 已饱和时强开 FD 引入跨核归约开销与 workspace（accumOut/logSumExp），反而劣化；antiquant+sysPrefixFlag 恒关闭；sparse_flash_mla S2 小时 FD 反增 staging 开销 |
| S1 外切 L2 振荡 | L2 阈值是经验倍数×2，shape 恰好接近时可能振荡 |
| host 负载均衡木桶 | `BalanceLoad`/`Balance4DLoad` 基于预测的 sparseValidArray，与真实 s2SparseLen（运行时）有偏差，极端 shape 仍可能木桶 |
| deterministic 拉满核 | deterministic 路径 coreNum 被强制拉满（min 不生效），负载均衡结果可能被 deterministic 覆盖 |
| mhc_pre_sinkhorn M-split 留核空闲 | bs<256×aicCoreNum 时 M 轴打不满 cube 核，M-split 留核空闲，K-split（SyncAll 代价）反优——M-split 非总最优 |
| mhc_pre_backward nD 极小退单核 | nD<128 致 cubeDealnDPeCore_ 退单核（InitStage2AndDataCopy:323-325），1C2V 退 1C+多 V 空转 |
| distribute_barrier status 残留 | CleanStatus 漏调用或 toggle 与 WaitStatus 比较值不同步 → 残留 flag 致下一轮 WaitStatus 立即假命中（快一拍 stale） |
| distribute_barrier 超时过小 | timeOut 配过小误判 assert 退出 → 其余核 SyncAll 失配 hang |
| ffn RECV 放开满核非瓶颈 | gather 非 bottleneck（小 H 或小 Y）时放开满核反而 SyncAll 开销 > 收益（已用 Y<aivNum×64 阈值挡住） |
| moe_re_routing 2D 多 rank | rankNums>=5 单轴已打满，2D 反增跨核协调开销 |
| sparse_tensor_dense_mat_mul SyncAll 必设 | 省 SyncAll 直接致精度错误（init/atomic 竞争），不可省 |
| kv_quant IS_SPLIT_G workspace | S2_BASE_SIZE×D×3buf×(aicNum/2) 额外 workspace，gSize<=64 不切 G 时浪费 |

## debug 失效模式（related_negopt AC-0xx）

本簇最相关的负优化 pattern 集中在 AC-016 / AC-005 / AC-038 / AC-035 / AC-001 / AC-037，本技巧算子上的具体失效与规避：

### AC-016 mixed_aic_aiv_coreidx_crosscore_hang

**失效**：MIX 1C2V 下 `GetBlockIdx()` 不是稳定业务 core id，AIC 与 AIV 可能落到不同 workspace slot/flag task → 一侧 Set 另一侧 Wait 不上 → 507014/timeout。CrossCore mode 0x2 是 per-AICore（AIC↔AIV core 内）语义不是跨核全局；1C2V 真正跨核死锁源是全局 soft `SyncAll` 的 block 计数（实际 AIV block 数 = usedCoreNum×GetSubBlockNum，1 核 barrier 早释放 / 8 核 16 AIV vs count=8 永不满足）。

**本簇命中算子**：compressor（`compressor.cpp:51` 已正确 /2）/ fused_infer_attention_score（全 MIX 模板）/ grouped_matmul_finalize_routing（`KERNEL_TYPE_MIX_AIC_1_2` + `CrossCoreSetFlag`）/ quant_compressor（`kernel.h:120-124` AIV `GetBlockIdx()/2`，host 强制 `SetScheduleMode(BATCH_MODE)` `tiling.cpp:936`）/ quant_lightning_indexer / sparse_flash_attention_grad（arch22 MIX / arch35 `kernel.cpp:124`）/ sparse_lightning_indexer_grad_kl_loss（全 kernel）/ lightning_indexer_v2（全 MIX pipeline）/ bsa_select_block_mask（mode-2 CrossCore）/ dense_lightning_indexer_softmax_lse / dense_lightning_indexer_grad_kl_loss / dual_level_quant_batch_matmul（controller.h:52-55 blockIdx/GetTaskRation()，双 lane flag AIV_TO_AIC_ID=2/AIC_TO_AIV_ID=3 + AIV_SYNC_FLAG_DIST=16 偏移）/ distribute_barrier_extend（numBlocks=CalcTschBlockDim，blockDim 与 aivNum_ 失配即 hang）/ mhc_pre_backward（1C2V CrossCore flag 交错）/ ai_infra_sparse_flash_attention_pioneer（arch32 mode-2，V_TEMPLATE 4×flag 头尾配对）/ ai_infra_matmul（CvpBase CrossCoreWaitFlag(V_NOTIFY_C)，host 恒 SetScheduleMode(0) 因不产 V_HEAD_ND2NZ 故安全，误触即挂）。

**规避**：
1. 业务 coreIdx 一律 `GetBlockIdx()/GetSubBlockNum()`，不直接用 `GetBlockIdx()`；
2. `SyncAll(usedCoreNum)` 的 block 计数须匹配物理 AIV = usedCoreNum×2；
3. tail/early-return/inactive-core 分支必须仍走 flag 协议（消费者 WaitFlag 永等否则挂）；
4. inactive AIV 不能直接退出须参与 flag 协议；
5. 含 SyncAll 的 MC2 类 host 必须 SetScheduleMode(1) BATCH_MODE。

### AC-005 gm_forward_fence_sparse_attention

**失效**：GM→UB→GM 等有数据依赖的连续搬运之间缺 MTE2_MTE3 / MTE3_MTE2 / FIX_MTE2 fence 致首拍错位（慢一拍 / 首元素 0）。

**本簇命中**：compressor cube→vec workspace handoff（mm1KvResGm/scoreResGm Vec1InputKvGm 复用 mm1 偏移）/ sparse_flash_attention_grad 全分支 / fused_infer_attention_score GM→UB→GM 中转 / mixed_quant_sparse_flash_mla / common(attention) FD lse combine / prompt_flash_attention mm1ResGmDb pingpong / lightning_indexer_v2 mm1Res workspace double-buffer / ai_infra_sparse_flash_attention_pioneer V_TEMPLATE（V0 MergeKv 写 GM→cube 读→Fixpipe 写→Vec1 读，多段 GM↔UB 转发）/ distribute_barrier_extend（状态位跨 rank 读写依赖 DataCacheCleanAndInvalid，删 cache fence 致对端 WaitStatus 死循环 timeout）。

**规避**：每段 GM 中转两端都要 `SetFlag/WaitFlag<MTE2_MTE3>` 等配对，pingpong DB 尤其要查首拍；GM 窗口内存跨 rank 读写必 DataCacheCleanAndInvalid。

### AC-038 fetch_eventid_inner_loop_wrap

**失效**：`FetchEventID`/`AllocEventID` 放内层循环致 event id 复用 / 状态残留 → WAIT-on-UNSET / hang。

**本簇命中**：compressor（`block_perf.h:178-211` flag 同步）/ masked_causal_conv1d_backward（`SetWaitFlag<S_MTE2>` 在 hTile 内层 `:212`，V_MTE3 在 hTile 外层 `:466`）/ grouped_matmul_activation_quant（`block_mmad_mx.h:431-571`）/ quant_compressor（`block_cube_full_load.h:95-112` L0C 4 份 buf 对应 4 个独立 EVENT_ID）/ quant_lightning_indexer（vec 用固定 EVENT_ID 常量 + AllocEventID 预置，正确范式）/ lightning_indexer_v2（cube 5-buffer event dance）/ bsa_select_block_mask（`bsa_radix_topk_service.h:550,598`）/ stem_oam_prep_varlen_q / ai_infra_matmul（base_kernel.h:206-209 双 tile 循环内固定 EVENT_ID7）/ ai_infra_recurrent_gated_delta_rule（CopyInQKV hasGamaK_ 路径，head/batch 循环内 FetchEventID）/ ai_infra_sparse_flash_attention_pioneer（cube 6 个 L1 eventId + 2 个 L0AB eventId，vector AllocEventID/FreeEventID）/ chunk_gated_delta_rule（stage1 InverseAIV 求逆内层循环）。

**规避**：固定 EVENT_ID 常量 + kernel 始末 `AllocEventID/FreeEventID` 一次预置/收尾所有 flag（quant_lightning_indexer 范式）；内层 loop 用 `blockId%N` 轮转 buf；大 Nv/大 B 下累积 FetchEventID 调用要查 event id 池耗尽。

### AC-035 atomic_scatter_add_datacopypad

**失效**：scatter-add 到 `y[rowIndex×m+shared_input_offset]` 须 prologue 先初始化 y=sharedInput×weight 再 SyncAll，scatter 用 `SetAtomicAdd<float>()+DataCopyPad+SetAtomicNone` 配对。high-collision / offset-collision 必测。

**本簇命中**：grouped_matmul_finalize_routing `VectorAtomicProcess`（`.h:388/394` per-row DataCopyPad）/ grouped_matmul_add `MmCompute`（`.cpp:347-365` SetAtomicAdd + DataCopyPad + SetAtomicNone scatter-add 回 yGm）/ sparse_lightning_indexer_kl_loss_grad `Vector2 ScatterAdd`（`vector.h:1019-1117`）/ sparse_lightning_indexer_grad_kl_loss `Vector2ScatterAdd` deterministic ping-pong + 末尾 atomic add / dense_lightning_indexer_kl_loss_grad / dense_lightning_indexer_grad_kl_loss deterministic dKeyIndexGrad / scatter_pa_kv_cache_with_k_scale SIMT path / sparse_tensor_dense_mat_mul（init + SyncAll + atomic 解耦）/ mhc_pre_sinkhorn_backward（gradPhi/gradAlpha/gradBias 跨核 AtomicAdd vs 确定性 WS 分核+规约）/ mhc_pre_backward（bias_grad 跨核 SetAtomicAdd<float>()）。

**规避**：必测重复 row_index high-collision、`sharedInputOffset>0` offset-collision、越界 rowIndex 跳过、tail N、FP32 累加顺序 near-zero 差异；deterministic 路径（second finalize / ScatterAddDeter）是 correctness-only 路径非主性能路径，不要为绕 nondeterminism 退回完整 contrib workspace（AC-033 实测 duration 大幅劣化）；sparse_tensor_dense_mat_mul 的 SyncAll 不可省（省致 init/atomic 竞争精度错误）。

### AC-001 workspace_per_core_allocation

**失效**：workspace 按 totalBlocks 而非物理 coreNum 分配 → 多 block 映射同物理核 workspace 互覆盖（mismatch ~99%）。

**本簇命中**：flash_attn（`fa_tiling.cpp:234-240` 按 platformInfo_.coreNum 分配 ring-buffer）/ quant_flash_attn（bmm2 GM ring-buffer 3 槽，prevCoretotalOffset 算错或 ring 槽数不足致跨核串味）/ moe_distribute_combine_v3（per-core workspace 切片 `a5_mte.h:538` coreIdx_×10KB）/ sparse_tensor_dense_mat_mul（per-core init）。

**规避**：workspace 偏移一律按物理 coreIdx_（`GetBlockIdx()/GetSubBlockNum()`），不按 totalBlocks。

### AC-037 scalar_setvalue_cross_pipeline_sync

**失效**：标量 SetValue/GetValue 参与 PIPE 交接缺 S_*/MTE2_S 同步致 stale。

**本簇命中**：distribute_barrier（大量 scalar GetValue 读 statusSumOutTensor/finishTensor/selfDataStatusTensor，kernel 已显式插 SyncFunc<MTE2_V>/<V_S>/<S_V>/<V_MTE3>/<MTE3_S> 覆盖每处交接，是正面案例）/ common(attention)（learnable-sink / FD combine 标量）/ chunk_gated_delta_rule（mask 构建 InitMask 内 SetValue↔MTE3↔S 循环）/ ai_infra_recurrent_gated_delta_rule（最内层 seq_i 循环高频 GetValue ssmStateIndicesGm/gamaInUb/betaInUb）。

**规避**：每处 scalar↔Vector/MTE 交接插对应 S_V / V_S / MTE2_S；新增 flag 读写漏插对应同步 → stale flag → WaitStatus 假命中。

### 其他相关（精度/对齐）

- AC-008（DataCopyPad blockLen 32B 截断）：本簇 scatter-add/写回多路径命中（dual_level_quant_batch_matmul 尾块 fp4/fp32 用 DataCopyPad2D 字节粒度 + fp4 分支全除2），per-row DataCopyPad 字节粒度 API 已规避。
- AC-021/AC-023/AC-043/AC-046（INT8 Cube C0=32 对齐 + L0B stride 收缩 / direct MMAD fractal L1 复用 reverse dep）：GMM antiquant NZ 路径 `SetGlobalBufferW wOffset=tailN×AlignUp<16>(k)`、A8W4 MSD NZ pre-process；ai_infra_sparse_flash_attention_pioneer 显式 ND2NZ→L1→L0A/L0B→Mmad→Fixpipe，K-tail 对齐按 32/sizeof(T) 而非固定 16。
- AC-007（tnd_valid_row_clamping）：FIA TND / dense_lightning_indexer 系，长度 0/越界必须 clamp/max 归零否则 `currentS2Size` 负值 / `GetBS1Index` 越界死循环。
- AC-034（fp32 epilogue 乘序相对误差）：本簇 attention epilogue（chunk_gated_delta_rule QPrimeCompute/GBKCompute 多因子乘、dual_level_quant vf.h:99-120 MulDoubleAdd）多因子乘序须保 golden 乘序，near-zero 元素 max_rel 放大。
- AC-011（cast_bf16_roundmode）：float→bf16 必须 CAST_RINT 严禁 CAST_NONE（chunk_gated_delta_rule / ai_infra_recurrent_gated_delta_rule / ai_infra_kv_rms_norm_rope_cache 全部 bf16 输出路径）。
- AC-010（paged_kv_tile_size）：compressor paged state_cache 更新，paged KV tile 必须 min(blockSize,BLOCK_N)，硬编码 BLOCK_N 在 blockSize<BLOCK_N 时跳半 block/越界。
- AC-012（multi_task_pipeline_drain）：common(attention) CV1:2 多 task / multi-loop UB 复用、ai_infra_matmul CvpBase 共享 workspace slot 需 drain。
- AC-017（vcv_workspace_datacopy_handoff）：kv_quant_sparse_flash_attention IS_SPLIT_G 两 cube 协作一 S1，GM workspace handoff 若用大量标量 GM SetValue/GetValue 同步会成瓶颈，需用 DataCopy 批量 + flag。
- AC-031（k_padded_65536_a_stride_limit）：ai_infra_matmul 大 K（ND2NZ_ON_THE_FLY_LIMIT=65535）场景 K 接近 65536 时 A-side multi-row stride 风险。

## 硬件约束（ini 真值）

ini 真值（`AscendC_platform/*.ini`）：

| SoC | ai_core_cnt | cube_core_cnt | vector_core_cnt | l1_size | ub_size | l2_size |
|---|---|---|---|---|---|---|
| Ascend910B1（A2A3） | 24 | 24 | 48 | 512KB（524288B） | 192KB（196608B） | 192MB（201326592B） |
| Ascend910_9362（A2A3） | 20 | 20 | 40 | — | — | — |
| Ascend950DT_950x（A5） | 8 | 8 | 16 | 512KB（524288B） | 248KB（253952B） | 32MB（33554432B） |
| Ascend950DT_9571（A5） | 28 | 28 | 56 | — | — | — |
| Ascend310P1（arch200/310P） | 10 | — | 8（mix_vector_core_cnt=18） | — | — | — |

**约束影响**：

- **核数**：A2A3 24~30 cube 核是 GMM/BMM 对角阈值 `thresholdBlockNum=8`（8×8=64 子块网格 ≈ 核数 2 倍冗余）的物理依据；A5 950x 仅 8 cube 核 → ASWT window=4 + tailSplit 必须更激进消化尾块；moe_re_routing 在 A5 8 核上 rank<5 才走 R×E 2D。9571 28 cube 核接近 A2A3 量级。
- **L1（512KB 两代一致）**：compressor FULL_LOAD `mBase×tokenSize` 须 < L1；chunk_gated_delta_rule `INVERSE_SHAPE=32`（5×32² float=20KB UB）受 UB 约束；masked_causal_conv1d_backward UB 二分搜索上限就是 ub_size；quant_batch_matmul_inplace_add A-L1 full-load 单核 A>l1Size/2 物理放不下则 false。
- **L2**：A2A3 192MB vs A5 32MB 差 6 倍——FIA S1 外切 `requiredL2×2>=l2Size` 阈值在 A5 上更紧，L2 振荡风险更高；ASWT window=4 的 L2 局部性收益在 A5 32MB 上比 A2A3 192MB 更显著（cache 更易满）；BMM L2 cache tile 在 totalSize>l2Ratio×100MB 时启用；matmul_all_reduce L2 cache 双层切分是 310P 主路径。
- **UB（A5 248KB > A2A3 192KB）**：ai_infra_kv_quant_sparse_flash_attention `PHYADDR_UB_SIZE=248*1024` 恰好==950x ub_size，硬编码在其他 A5 variant 上可能误启/误禁；apply_rotary_pos_emb double buffer 使单 buffer UB 减半，D 大或 batch 大时撑不下 → tiling 侧 ubFactor 自动缩小。
- **AIV=AIC×2**：所有 1C2V 算子的 `SyncAll(usedCoreNum)` block 计数须按 AIV=usedCoreNum×2 配平（AC-016 死锁源）；matmul_all_reduce_add_rms_norm ARN numBlocks 受 aicCoreNum×2 上限约束（AIV 侧有 2 倍 AIC 的核）。
- **310P（arch200）**：`thresholdDimM=1`（`grouped_matmul.h:27`）表示 310P 不需要任何特殊分核策略（核数少、cube 能力弱，对角收益覆盖不了开销）；matmul_all_reduce L2 cache 双层切分是 310P 主路径。
