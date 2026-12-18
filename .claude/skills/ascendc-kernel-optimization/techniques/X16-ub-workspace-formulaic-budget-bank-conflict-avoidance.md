# UB / workspace 公式化预算与 bank-conflict 规避（X16）

把 UB（Vector 核私有 SRAM）和 workspace 当成有显式契约的稀缺资源：UB 侧按 buffer 占用的二次/线性项解方程求最大并行行数（`maxProcessRowNum` / `headDimLoopEach` / `ubFactorH` / `perMaxRow` / `tileD` / `EPILOGUE_TILE_M` / `perLoopCols`），既不越界也不浪费；bank-conflict 侧按 UB 物理 bank 布局（A2A3 ubbank=64×4KB、A5 ubbank=16×2KB）显式错峰 stride 或加固定 256B offset，消除 reduce 写回与连续行读的同 bank 落点。workspace 侧按物理核数（`coreNum` / `coreGroupNum` / `coreIdx`）分段 ring-buffer，每核独立无竞争，必要时按阶段 `tpipe_->Reset()` 重分配复用同一 UB。三者同源——都是把模糊的"大概够用"换成可上板的精确预算。

## 本质：硬件为什么需要 + 数学/算法原理 + 为什么有效（深挖）

**硬件层面**：UB 是 Vector 核私有 SRAM，A2A3 (910B1) `ub_size=196608` (192KB)、A5 (035B) `ub_size=262144` (256KB)、A5 (035 基础版) `ub_size=32768` (32KB)，多个 TQue/TBuf 共抢这片空间——mm1 结果、weight、scale、reduce 中间量、cast fp32 临时量、通信 window、topkWeights、state cache，少算一个 buffer 即 UB 越界写穿。UB 不是平铺 RAM，是 bank-group/bank/depth/block 四级交织的 SRAM 阵列（A2A3: ubbank_num=64, ubbank_group_num=16, ubbank_size=4096B; A5: ubbank_num=16, ubbank_group_num=2, ubbank_size=2048B，源 AscendC_platform/*.ini），连续 32B 行 stride 若落在同一 bank group，多个并发访问排队串行化，即 bank-conflict——Vector reduce 写回与 score/quant 输出的高并发读写是 bank-conflict 重灾区。SIMT 范式（A5）还需额外扣 `SIMT_DCACHE_SIZE`(64KB arch35:31) 不归 UB 用。

**数学/算法原理**：

1. **公式化预算反解 maxRow/tile**：UB 总占用是 `row`（或 tileM/D/hLoop）的函数 `f(x) = a*n*x + b*alignUp(x,8) + c*n + d`，其中 `a` 是每行 weight 列数因子（A8W4=8.5、A4W4=4.5）、`b` 是对齐 padding 项、`c*n` 是 reduce/perchannel 常驻、`d` 是固定头部。求最大 `x` 使 `f(x) <= ubSize` 是带整数对齐约束的不等式，先解一次 `x0 = (ubSize - c*n - d)/(a*n)` 初估，再 while 递减补偿 alignUp 项（grouped_matmul_swiglu_quant_v2_base_tiling.cpp:75-89）。变体形式多样但同源：
   - **二分 UB 反解 headDim/Seq 双轴**（ring_attention）：UB 预算固定时，`headDim<headDimLoopMax` 一次搬满 headDim、Seq 多吃（`seqNumLoopEach = maxUbSize/(...)`），否则 headDimLoopEach 取最大、Seq 维只搬最小（ring_attention_update_tiling.cpp:431-441）——UB 预算在 headDim/Seq 两轴自适应再分配。
   - **bytesPerTileD 反解 tileD**（mhc_post_backward）：`bytesPerTileD=(2n+2)*2+(n+3)*4` 精确估每 tile 字节，`maxTileD=AlignDown(freeUB/bytesPerTileD,16)` 顶满 UB；尾块 `lastTileD=alignedD-(nTilesD-1)*tileD` 独立处理（kernel.h:304-323）。
   - **perMaxRow 双分支覆盖全 H 域**（allto_all_all_gather_batch_mat_mul）：`perMaxRow=ubCapacityForTrans/H`，`perMaxRow>0` 切行（每片 perMaxRow 行），`perMaxRow==0`（H 超大装不下一行）切列（每片 ubCapacity 个元素单行多次拷）——覆盖 H∈[1,65535] 不 OOB（h:694,706）。
   - **perLoopCols 折半自适应**（moe_init_routing_v3）：UB 装不下整行 cols 时按 `perLoopCols` 折半，保证 `perLoopMaxIndicesElements>0` 不死循环（arch35:1815/1838/2083）。
   - **固定 buffer 数反推 batch**（mega_moe）：先固定 mask buffer 数（MIN=2/MAX=6）作为约束，再用剩余 UB 反推 batch，最坏规格(k=8192,expertNum=2048,N=6) 验证 172KB 可容纳（mega_moe_tiling.h:108-126）。
   - **二进制 cache 树降 ws 占用**（masked_causal_conv1d_backward）：S 归约用 `sCacheLevels=log2(sLoopCnt)+1` 层二叉树，ws 区域 O(kW*log(sLoopCnt)*h) 而非 O(kW*sLoopCnt*h)，大 S 下从线性降对数（masked_causal_conv1d_backward.h:182-199）。
   - **EPILOGUE_TILE_M 按 prefetch 缩半**（mega_moe）：prefetch 模式 UB 需留 topkWeights buffer，`EPILOGUE_TILE_M = prefetch?128:256`（layered.h:286/wave.h:325）。

2. **bank-conflict offset / stride**：reduce 写回时结果连续行落同一 bank group（每 bank group 宽 = bank_per_group × ubblock），并发访问撞同 bank 串行化。规避两路：(a) 在 reduceCacheBuf 起始加固定 256B（=64 float）offset（`REDUCE_BANK_CONFLICT_OFFSETS=256`），让有效数据起点从 bank group 0 错位到 bank group 1（dense_liselse service_vector.h:67-69）；(b) 定义 `UB_BANK_DEPTH_STRIDE=512B`（=整个 bank depth 跨度）作搬运 dstStride，使相邻 G 行天然落到不同 bank group 的同一 depth 槽，从搬运源头就布好局（lightning_indexer_v2_common.h:197-204；quant_lightning_indexer_v2 dualDstCtl dstStride=UB_BANK_DEPTH_STRIDE）。

3. **workspace 按 coreNum/coreIdx 分段 + 物理叠加复用**：MIX_AIC_1_2 模式下多个 block 映射到同一物理核（GetBlockIdx ≠ 物理 core id），按 `totalBlocks` 分 workspace 则多 block 互覆盖。两种正确路径：(a) 按 `platformInfo_.coreNum`（物理核数）分，每物理核独立 ring-buffer 段，PRELOAD_N+1 拍保证预取双缓冲（flash_attn_tiling.cpp:234-240）；(b) 按 `coreGroupIdx*mm1KvResSize` 每核独立区，`dbWorkspaceRatio` 双缓冲叠加（quant_compressor_kernel.h:398-399）。MC2 类用"顺序物理叠加"复用同一 GM：localMMOut→nonLocalMMOut→reduceScatterLocalOut→...→transposeOut 依次占用，最小化 workspace（batch_mat_mul_reduce_scatter_allto_all tiling.cpp:672-744）。

4. **UB 阶段重分配（Reset）+ 脏数据 sentinel**：UB 极紧时两阶段复用同一 UB——进入收发阶段前 `tpipe_->Reset()` 丢弃 Init 阶段 buffer 重新按收阶段需求分配（moe_distribute_dispatch h:839-855）；aclnn 长 batch 连跑复用 UB/workspace 不初始化时，AllocTensor 后整块 Duplicate 预置 sentinel(MIN_FP32/0) 再 DataCopyPad 覆盖真值，杜绝 GatherMask 读脏尾 padding 致 actual_token_num 偏移（ffn_wb_sort_multi_core_arch35.h:84-95）。

**为什么有效**：(1) 公式化预算消除"感觉够"的主观判断——n=10240 时 maxRowInUb<1 直接报错而不是写穿 UB，n 小时挤满不浪费；(2) bank offset/stride 把 reduce 写回从串行变并行——错位后两路 reduce 可同时进不同 group，搬运时布好局比事后偏移更彻底；(3) coreNum/coreIdx 分段消除多 block 对 workspace 的 false-sharing；(4) 二进制 cache 树把大 S 归约的 UB/workspace 占用从线性降对数；(5) UB 阶段重分配让大 H(7168) 通信算子在固定 192/256KB UB 内跑通，perMaxRow 双分支覆盖全 H 域不崩溃；(6) TBuf+GetWithOffset 单块手划分比多 TQue 省 UB（无 queue 元数据开销），UB 紧张场景多挤一个 buffer 进去（recurrent_gated_delta_rule.h:123-139）。

## 跨算子呈现

| 算子 | 类 | arch | 本算子呈现/变体 | 触发条件 | file:line |
|---|---|---|---|---|---|
| grouped_matmul_swiglu_quant_v2 | gmm | A2A3 | `CalMaxRowInUbA8W4`/`CalMaxRowInUb` 公式化反解 maxProcessRowNum：`8.5/4.5*n*row + 4*alignUp(row,8) + 6n + 64 <= ubSize`，初估后 while 递减补偿对齐 | A2A3 base tiling，按 A8W4/A4W4 选 WEIGHT_FACTOR | op_host/op_tiling/grouped_matmul_swiglu_quant_v2_base_tiling.cpp:56-97 (A8W4/A4W4 公式 + while 补偿)；:99-126 (pertoken 路径)；调用点 :243/:245 |
| attention_update | attention | A2A3 | BroadCast dstShape 限 64 + 带 stride 块化 Mul：`hDim>256 且 spAlloc>=8` 时仅广播 64，用 `Mul(...,NUM64, hDim/NUM64,{1,1,1,8,8,0})` 沿 headDim 复用 | headDim>256 且 spAlloc>=8（A2A3）| op_kernel/decode_update.h:403-419 (if hDim>256 分支 + stride(8,8) Mul) |
| bsa_select_block_mask | attention | A5/A2A3 | CV_EXEC_RATIO 自适应（A2A3=5 / A5=4）+ UB 192KB 限制下最大 block 数行预算 | UB 192KB 限制下最大 block 数行预算 | 未 trace（trace_refs 空，机制描述来自 cluster；bsa_radix_topk_service.h FetchEventID 见 :550-583）|
| dense_lightning_indexer_softmax_lse | attention | A2A3/A5 | UB reduce bank conflict offset：reduceCacheBuf 容量 `256 + groupInner*s2BaseSize*4`，写入用 `[REDUCE_BANK_CONFLICT_NUM]` 偏移 64 float(256B) 避开 reduce 写回 bank group 0 | Vector ProcessVec reduceCacheBuf 写入处（DoScale/DoReduce）| op_kernel/dense_lightning_indexer_softmax_lse_service_vector.h:67-69 (常量定义)；:111 (reduceCacheSize)；:215/:221 (偏移写入)；arch35 同名文件 :67-69 |
| flash_attention_score | attention | A5 | D>128 时 Bmm2 输出走 GM workspace（UB 装不下 mm2 输出）| A5 basic.cpp:212-219，大 headDim | op_kernel/arch35/.../basic.cpp:212-219（未 trace 到精确路径，flash_attention_score 目录存在，机制来自 cluster）|
| flash_attn (PRELOAD) | attention | A5 | PRELOAD_N=2 任务环形预取：task ring buffer 容量 `4=next_pow2(2+1)`，用 `loop & MASK` 替代 `% SIZE` 消内层取模 scalar bound；CC_BMM1/CC_BMM2/CC_L1P 各 2-3 slot | MIX AIC/AIV（KERNEL_TYPE_MIX_AIC_1_2）| op_kernel/arch35/flash_attn_kernel_noquant_gqa_dn.h:60-68 (PRELOAD_N/ring size/next_pow2 assert)；op_kernel/flash_attn.cpp:112 (MIX 类型) |
| flash_attn (workspace) | attention | A5 | Workspace 按 `platformInfo_.coreNum` 分 ring-buffer：`(bmm2Bytes+vec2Bytes)*3*coreNum`（3=PRELOAD_N+1）| 大 headDim 需 workspace 中转 bmm2 | op_host/arch35/flash_attn_tiling.cpp:234-240 (coreNum×3 分配)；:244 (PA cacheline 对齐 64B)；:248-251 (flashDecode 双倍) |
| lightning_indexer | attention | A2A3/A5 | (1) LD 跨核 Top-K 归约：S2 长(kSeq大)核间合并 partial TopK，单核 UB 装不下整 S2；(2) reduce 256B bank 冲突避让：`REDUCE_BANK_CONFLICT_OFFSETS=256`，`REDUCE_BANK_CONFLICT_NUM=64 float` | (1) arch22 S2 切多核；(2) arch22 scale+reduce 连续写 UB | op_kernel/arch22/lightning_indexer_service_vector.h:125-126 (常量)；:135 (reduceCacheSize)；:344/:353 (偏移写入) |
| lightning_indexer_v2 | attention | A2A3/A5 | (1) UB bank-conflict 错峰排布：A5 定义 `UB_BLOCK=32/UB_BANK_GROUPS=8/UB_BANKS=2/UB_BANK_DEPTH=512` 导出 `UB_BANK_DEPTH_STRIDE=512B`，vector1 搬运用该值作 dstStride 使相邻 G 行落不同 bank group；A2A3 沿用 256B offset；(2) M_BASIC_BLOCK 分档：A5 M_BASE_SIZE=256/S1_BASE_SIZE=4，gSize>32||topk>2048 时 s1Base=2(mBase 减半)控 UB；A2A3 恒 512/512 | (1) A5 bank stride / A2A3 256B offset；(2) A5 gSize/topk 跨档 | op_kernel/arch35/lightning_indexer_v2_common.h:197-204 (bank 布局常量)；op_kernel/arch35/lightning_indexer_v2_service_vector.h:351 (dstStride)；op_kernel/arch22/lightning_indexer_v2_service_vector.h:111 (256B offset)；kernel.h:85-87/207 (M_BASIC_BLOCK 分档) |
| masked_causal_conv1d | attention | A5/A2A3 | (1) UB<50% 自适应扩张 ubFactorH：先试 B+S 全装下(Situation A)，再 k=2,3,... 倍增 hUb 直到 UB 满；(2) UB 装不下时先缩 B 再缩 S（保 S 连续 prefix 复用友好）；(3) CopyIn/CopyOut 用 xSStride_=B*H 预算 + 32B 对齐 DataCopyPadExtParams | (1) H 大但 S*B 小，全装下后 UB<50%；(2) B+S 装不下（tiling Situation B）| op_host/masked_causal_conv1d_tiling_arch35.cpp:413/417-419/425-432 (hUb 扩张)；tiling Situation B 先缩 B 未 trace 精确行（机制来自 cluster） |
| masked_causal_conv1d_backward | attention | A5/A2A3 | (1) gradX 与 gradWeight 同一次 CopyIn→Compute 共同产出（复用已搬入 UB 的 gradY/x，减半 GM 带宽）；(2) S 归约二进制 cache 树 `sCacheLevels=log2(sLoopCnt)+1` 层，ws 区域 O(kW*log(sLoopCnt)*h) | (1) 核内 ComputeGradXWeight→ReduceSTile；(2) S 大 sLoopCnt 大 | op_kernel/arch35/compute.h:94-129 (ComputeGradXWeight 共产)；masked_causal_conv1d_backward.h:182-199 (sCacheLevels layout)；:228 (ReduceSTile)；:262-388 (树合并) |
| quant_compressor | attention | A5/A2A3 | (1) h 方向错位搬运(交错 prefetch)：同组多核错位取不同 hIdx 提高 L2/DDR 带宽利用；(2) workspace 按 coreGroupNum 分核分区 + dbWorkspaceRatio 双缓冲 | (1) always (cube ComputeMm1 h 循环)；(2) InitWorkspace | op_kernel/arch35/quant_compressor_kernel.h:392-399 (InitWorkspace curGroupIdx*mm1KvResSize + dbWorkspaceRatio)；op_host/op_tiling/...tiling.cpp:250-268 (CalcWorkSpace maxGroupNum)；h 方向错位 prefetch 未 trace 精确行 |
| quant_lightning_indexer_v2 | attention | A2A3/A5 | (1) A5 dualDstCtl 双 UB Fixpipe：M=256 按 M 维拆半 Cube 直写两 Vector 核 UB，`dstStride=UB_BANK_DEPTH_STRIDE` 落同 bank group 无冲突，省一次 GM 中转；(2) A5 bank 冲突规避布局（UB_BANK_DEPTH_STRIDE/UB_BANK_STRIDE） | arch35 QK=float/int32 且 M=2 倍数；bf16 路径 F322BF16 互斥不开 | op_kernel/arch35/quant_lightning_indexer_v2_service_cube.h:660-670 (float/int32 dualDstCtl=1)；:690-709 (bf16 dualDstCtl=0)；:668/:700 dstStride=UB_BANK_DEPTH_STRIDE |
| recurrent_gated_delta_rule | attention | A2A3/A5 | arch22 UB 用单 TBuf+GetWithOffset 手划分：一个 tmpBuff 按 buffOffset 递增切出 delta/attn/v/q/k/state/broadTmp/beta 8 个子 buffer，无 queue 元数据开销 | arch22 UB 紧（910B 192KB 多 buffer 竞争）| op_kernel/arch22/recurrent_gated_delta_rule.h:123 (InitBuffer tmpBuff restUbSize_)；:124-139 (GetWithOffset 递增切分)；arch35 对照 :200-201 (两个固定 tmpBuff1/2) |
| ring_attention_update | attention | A2A3/A5 | headDimLoop 二分 UB 预算：headDim<headDimLoopMax 时一次搬满 headDim、Seq 多吃；headDim 大时 headDimLoopEach=max、Seq 只搬最小 | 全 arch，UB 预算在 headDim/Seq 两轴再分配 | op_host/ring_attention_update_tiling.cpp:431-437 (headDim<max 搬满)；:438-441 (headDim>=max headDimLoopEach=max/seqMin) |
| rope_with_sin_cos_cache | posembedding | A2A3/A5 | (1) sub-32B cos/sin 用 DataCopyPad+Copy(V) 中转避 padding 浪费：先 DataCopyPad 到 copyBuf0Local 再 Copy(V 按元素) 紧密搬到 inCosSin 正确偏移；(2) isNeoxStyle=1 时 temp1/offsetBuf 零字节分配省 UB | (1) mrope 模式 mrope_section%8!=0；(2) isNeoxStyle=1 (NeoX) | op_kernel/rope_with_sin_cos_cache_fp32.h:179-204 (Copy 中转 + 注释避免旧版性能劣化)；:205-207 (对齐快路径)；:113-119 (neox 零字节分配) |
| sparse_lightning_indexer_kl_loss_grad | attention | A2A3/A5 | P/S'Y 任务在 subBlock0/1 间分割 + ReduceSum Y 轴合并：calcP 按 subBlockIdx 偶/奇决定本核算 P 还是 S'Y，两 subBlock 算互补部分后通过 psySyncGm 交换 + ReduceSum 合并 | Vector1 全程 | op_kernel/arch22/sparse_lightning_indexer_kl_loss_grad_vector.h:661 (runInfo.calcP)；:709/:726 (psySyncGm 写回 P/Sum) |
| allto_all_all_gather_batch_mat_mul | mc2 | A2A3/A5 | UB 自适应切行/切列双分支：`perMaxRow=ubCapacityForTrans/H`，perMaxRow>0 走切行(每片 perMaxRow 行)，perMaxRow==0(H 超大装不下一行)走切列(每片 ubCapacity 个元素单行多次拷) | TransposeBeforeBMM/After 内，覆盖 H∈[1,65535] | op_kernel/allto_all_all_gather_batch_mat_mul.h:694 (perMaxRow=ubCapacityForTrans/H)；:706-712 (perMaxRow==0 切列) |
| allto_all_matmul | mc2 | A2A3/A5 | (1) 主块/尾块分离 tiling：Process() 先 ProcessTile 再 ProcessTail，tailCnt=0 跳过，主块与尾块各算两次 MM tiling；(2) 910B 大 Token 分段量化 isSegmentK：tokenSize=K*rankSize 超 UB 时分段 copy+quant | (1) arch35 全分支；(2) 910B 动态量化大 K | op_kernel/allto_all_matmul_arch35.h:78-89 (ProcessTile→ProcessTail)；op_host/op_tiling/arch35/fp_matmul_tiling_base.cpp:156-163 (主/尾各 DoMMTiling)；tiling_910b.cpp:1561-1577 (isSegmentK) |
| batch_mat_mul_reduce_scatter_allto_all | MC2 | A2A3/A5 | workspace 分区顺序物理叠加复用：localMMOut→nonLocalMMOut→reduceScatterLocalOut→reduceScatterNonLocalOut→transposeOut 顺序叠加，LITE 时再叠 transBeforeBMMGM/sharedBMMOutGM | Init(Shard1/Shard0) | op_kernel/.../shard_zero.h:202-212 (Shard0 Init)；op_host/op_tiling/.../tiling.cpp:672-744 (workspace 偏移)；:721-736 (LITE 额外 trans 块) |
| mega_moe | mc2 | A5 | (1) TopkWeightsPrefetch 降 EPILOGUE_TILE_M：prefetch 时 tile 缩半(128 vs 256) 留 topkWeights buffer；(2) SendMaskCal 动态 mask buffer [2,6] + batch 反推：固定 buffer 数(MIN=2/MAX=6)后用剩余 UB 扩 batch，最坏规格(k=8192,expertNum=2048,N=6) 验证 172KB 可容纳 | (1) TILINGKEY_TOPK_WEIGHTS_TYPE=ENABLED；(2) arch35 大 BS 路由 | op_kernel/arch35/mega_moe_tiling.h:108-117 (最坏规格 172KB 验证)；:124-126 (MIN/MAX buffer + BASE_SEND_ROUTE_ITEMS_PER_BATCH=12288)；layered.h:286 / wave.h:325 (EPILOGUE_TILE_M 128/256) |
| moe_distribute_combine_setup | MC2 | A5 | remain_ub_space 动态分块本卡回环：本卡 sendRankId==epRankId 时 GM->Local->winIn 路径，按 `remain_ub_space=totalUbSize-固定 buf 余量` 动态切块，最大化单次 DataCopyPad 吞吐 | 本卡 sendRankId==epRankId 回环，单 token 块可能超 UB | 未 trace（trace_refs 空，机制来自 cluster；arch35.h CurRankComm 路径）|
| moe_distribute_combine_v3 | mc2 | A5/A2A3 | 错位/置换发送分散 window 写竞争：A3 tkIndexFirst 按 epRankId 错位一次循环处理 2 token；A5 permStride=sendCntNum_/2+1(互质)置换打乱 token 访问序 | dispatch 阶段 ExpertAlltoAllDispatchCopyAdd | 未 trace（a5_mte.h:871-874 / v2.h:768/810 文件未在 ops-transformer_AI 当前 checkout 中找到，标记未 trace）|
| moe_distribute_dispatch | mc2 | A5/A2A3 | UB Reset + 按阶段重分配：进入 WaitDispatch 前 `tpipe_->Reset()` 丢弃 Init 阶段 buffer 重新按收阶段需求分配 | A3/A5 进入 WaitDispatch 前，UB 预算紧张支持大 H=7168 | op_kernel/.../h:839-855 (tpipe_->Reset()，文件名简称 h，未 trace 精确路径) |
| moe_distribute_dispatch_v2 | mc2 | A5/A2A3 | A5 CumSum/ReduceSum<AR,true> 替代逐专家循环：epWorldSize>=UB/4 时一次 ReduceSum 跨 [expert][rank] 矩阵求和 + CumSum 做 prefix sum | A5 SetExpertTokenNumsA5/SetExpertPrefixSumA5（epWorldSize>=UB/4）| 未 trace（SetExpertTokenNumsA5:1552 / SetExpertPrefixSumA5:1493 文件未精确匹配，标记未 trace）|
| moe_init_routing_v3 | moe | A5 | perLoopCols 折半自适应：UB 装不下整行 cols 时按 perLoopCols 折半，保证 perLoopMaxIndicesElements>0 不死循环，cols 大时分多 loop 搬 | arch35 UB 装不下整行 cols | op_host/op_tiling/arch35/...:1815 (SetPerLoopParams4NoQuantDropPad)；:1838 (MXFP8)；:2083 (FP8)（行号来自 cluster，文件未精确 trace）|
| ffn_worker_batching | ffn | A2A3/A5 | 脏数据 sentinel 预置：UB AllocTensor 后整块 Duplicate MIN_FP32/0 再 DataCopyPad 覆盖真值，杜绝 GatherMask 读脏尾 padding 致 rsvdCnt 带偏→actual_token_num 偶发变负/减半；V(memset) 必须先于 DMA(MTE2) 落地(SetWaitFlag<V_MTE2>) | aclnn 长 batch 连跑复用 UB/workspace 场景，sort MultiCore VBSCopyIn / scan-sort VBSCopyInAndClear | op_kernel/arch35/ffn_wb_sort_multi_core_arch35.h:84-95 (UB sentinel MIN_FP32 + V_MTE2)；:117-125 (mask 缓冲清零)；ffn_wb_scan_sort_multi_core_arch35.h:104-106/156-157 |
| mhc_post_backward | mhc | A5 | tileD 由 UB 预算反推 + 尾块处理：`bytesPerTileD=(2n+2)*2+(n+3)*4`，`maxTileD=AlignDown(freeUB/bytesPerTileD,16)`；alignedD≤maxTileD 单 tile 快路径(nTilesD=1)，否则多 tile 尾块 lastTileD=alignedD-(nTilesD-1)*tileD 独立处理 | arch35 D 大(典型 5120)装不下整 UB | op_kernel/arch35/mhc_post_backward_kernel.h:304 (actualTileD/lastTileD)；:305 (gmCopyD 防 GM 越界)；:314-317 (rightPad 填零)；tiling:755-757 (单 tile 快路径) |
| mhc_pre_sinkhorn | mhc | A5 | Segmented ReduceSum with UB-bounded chunks：`MAX_REDUCE_SIZE=256` bounds WholeReduceSum working set，大 n*c(=4*4096=16384) 分段累积不溢出 UB | Both arches, RmsNorm stage | op_host/op_tiling/mhc_pre_sinkhorn_tiling.cpp:59 (MAX_REDUCE_SIZE=256)；:58 (MAX_BS_PER_LOOP=32) |
| ai_infra_sparse_flash_attention_pioneer | attention | A2A3/A5 | RL 模板 L1 4buff→2buff：OP_MODE==RL_XT(无 sink 无 meta)时 QP L1 buffer 从 4 份改 2 份，省下 2 份(每份 72KB)给 sink；RL 路径无 sink 故纯增益 | OP_MODE==RL_XT(无 sink 无 meta)，arch32 | op_kernel/arch32/ai_infra_sparse_flash_attention_pioneer_service_cube_mla_rl.h:259 (bufQPL1 L1_BLOCK_SIZE*2，注释 'QP 4buff改2buff')；:261 (bufSinkL1 sink 常驻) |
| stem_oam_prep_varlen_q | attention | A5 | ppNum 双缓冲掩 MTE2 搬运延迟：3 个 TQue depth=ppNum，下一 task 的 CopyIn 与当前 task 的 Cast/Reduce 并行 | ubFactor>1 时 ppNum=2，否则退回 1 | op_kernel/arch35/stem_oam_prep_varlen_q.h:151 (ppNum = ubFactor>1 ? 2 : 1)；:350-352 (3 TQue InitBuffer ppNum depth) |

注：跨算子呈现表全覆盖簇 `manifestations` 的 33 项（27 算子，部分算子拆多行因机制不同/多 manifestation）。flash_attn 拆 PRELOAD/workspace 两行，lightning_indexer v1 拆 LD 跨核/reduce offset 两行，lightning_indexer_v2 拆 bank stride/M_BASIC_BLOCK 两行，masked_causal_conv1d 拆扩张/缩 B/DataCopy 预算三行，masked_causal_conv1d_backward 拆共产/cache 树两行，quant_compressor 拆 prefetch/workspace 两行，rope 拆 Copy 中转/零字节分配两行，allto_all_matmul 拆主尾块/isSegmentK 两行，mega_moe 拆 EPILOGUE_TILE/mask buffer 两行。grouped_matmul_swiglu_quant_v2 与 stem_oam_prep_varlen_q 保留自旧文件（虽不在新簇 ops_covered 27 内，但机制典型已验证，保留不删）。

## shape 驱动选择（阈值 + 为什么）

**公式化预算阈值（GMM）**：
- `n > 10240` 时 maxRowInUb<1 报错无回退（base_tiling.cpp:120-124 注释 `(ubSize-72)/19=10330`，工程取 10240 安全边界）。阈值来源：ubSize 固定时 `a*n*row` 项随 n 增大，n 触顶后即使 row=1 也超预算，必须 host 层挡住。为什么是 10240 不是 10330——留 1 行余量给 alignUp padding 抖动。
- A8W4 (WEIGHT_FACTOR=8.5) vs A4W4 (=4.5)：8.5 = A8W4 每行 weight 是 int8（1B）但 mm1 结果 int32（4B），8.5 是 n 加权后的等价字节数；A4W4 weight 是 int4（0.5B），等价因子降到 4.5。阈值随 weight dtype 缩放，不是常数。

**bank-conflict offset / stride 阈值（256B / 512B）**：
- 256B（`REDUCE_BANK_CONFLICT_OFFSETS`）：A2A3 reduceCacheBuf 起始偏移 1 个完整 bank group 宽，使首拍 reduce 写不落 bank group 0。NUM=64 float = 256B（dense_liselse service_vector.h:67）。
- 512B（`UB_BANK_DEPTH_STRIDE`）：A5 整个 bank depth 跨度（2 bank × 8 group × 32B）。相邻 G 行 stride 设 512B 使行 i 和行 i+1 落不同 bank group 的同 depth 槽，reduce 读并行无冲突。

**headDimLoop 二分阈值（ring_attention）**：
- `headDim < headDimLoopMax`：headDimLoopMax 由 UB 预算反解（`maxUbSize` / 单行字节），headDim 小于它就一次搬满 headDim，Seq 维多吃并行度。
- `headDim >= headDimLoopMax`：headDimLoopEach 固定取 max，Seq 维只搬 `seqNumLoopMin`（最小经济单元），UB 用满 headDim 方向。两分支互补，UB 永远接近上限利用率。

**perMaxRow 双分支阈值（allto_all_all_gather_batch_mat_mul）**：
- `perMaxRow = ubCapacityForTrans / H`：H 小则 perMaxRow>0 走切行（每片 perMaxRow 行批量 bias add）；H 大到单行超 UB 则 perMaxRow==0 走切列（每片 ubCapacity 个元素，单行多次拷，biasCnt=1 每元素级 add）。阈值边界是 H 是否整除 ubCapacityForTrans。

**EPILOGUE_TILE_M 阈值（mega_moe）**：
- `TILINGKEY_TOPK_WEIGHTS_TYPE=ENABLED` 时 EPILOGUE_TILE_M=128，否则 256。阈值来源：prefetch 模式 UB 需额外留 topkWeights buffer，tile 必须缩半否则 UB 溢出。

**mask buffer 数阈值（mega_moe SendMaskCal）**：
- MIN=2 / MAX=6：双 buffer 保流水最低底线；MAX=6 对应最坏规格(k=8192,expertNum=2048,N=6)下 UB 还能容 6 个 mask buffer。改 MAX_H/MAX_MOE_EXPERT_NUM 必须重算否则 UB 溢出。

**tileD UB 预算阈值（mhc_post_backward）**：
- `alignedD <= maxTileD`：单 tile 快路径(nTilesD=1)；`alignedD > maxTileD`：多 tile 尾块独立处理。阈值来源：freeUB 固定时 tileD 越大单 tile UB 占用越多，超过 maxTileD 必须切多 tile。

## 实现变体对比（A2A3 vs A5 / 算子间差异）

**bank-conflict 规避两代路径**：
- A2A3：固定 256B offset（`REDUCE_BANK_CONFLICT_OFFSETS=256`），仅在 reduceCacheBuf 起始偏移，结构简单，buffer 多了 64 float 死区。lightning_indexer v1/v2/dense_liselse/attention_update 四算子 arch22 同模式。
- A5：bank 布局建模（UB_BLOCK/BANK_GROUPS/BANKS/BANK_DEPTH 四级常量）+ UB_BANK_DEPTH_STRIDE=512B 作搬运 dstStride，从搬运源头就让数据错峰落 bank group，reduce 读时天然无冲突。比 A2A3 的起始 offset 更彻底（不是事后偏移而是搬运时布好局）。代价：dstStride 计算更复杂，需精确知道 bank 几何；若偏移公式用错 sizeof(T) → bank 冲突退化为负优化（quant_lightning_indexer_v2）。

**UB 紧张场景三条路**：
- recurrent_gated_delta_rule arch22：单 TBuf + GetWithOffset 手划分（一个 restUbSize_ 大块切 8 份），省 queue 元数据，手动控生命周期。风险：8 个子 buffer 的生命周期全靠开发者维护，无 queue 自动回收。
- stem_oam_prep_varlen_q arch35：3 个 TQue depth=ppNum(2)，靠 queue 自动滚动掩盖 MTE2 延迟，UB 用得多但流水自动。
- moe_distribute_dispatch A3/A5：UB 阶段重分配——`tpipe_->Reset()` 丢弃 Init 阶段 buffer 重新按收阶段需求分配，让不同阶段复用同一 UB 空间支持大 H=7168。风险：Reset 后仍持有旧 LocalTensor 引用会野指针。三路各有取舍——UB 极紧选手划分，UB 够用优先 queue 自动流水，跨阶段大 buffer 不共存用 Reset。

**workspace 分段三模式**：
- flash_attn：按 `platformInfo_.coreNum`（物理核数）分，不按 `totalBlocks`（逻辑 block 数）——MIX 模式下 totalBlocks > coreNum，按 block 分会多 block 映射同物理核互覆盖。
- quant_compressor：按 `coreGroupIdx*mm1KvResSize` 每核独立区 + `dbWorkspaceRatio` 双缓冲叠加，`maxGroupNum=aicNum/(headDim/dBaseSize)` 算总 size。
- batch_mat_mul_reduce_scatter_allto_all：顺序物理叠加（local→nonLocal→reduceScatter...→transposeOut 同一 GM 区依次占用），最小化 workspace，需 host MC2SetWorkspace 严格匹配偏移。
- 三者都是"按真实并发单元分段"原则在不同存储层落地，但 flash_attn 是核间并行、quant_compressor 是核组并发、MC2 是时序复用。

**PRELOAD ring 的 next_pow2 取整**（flash_attn）：PRELOAD_N=2 只需 3 slot，但 ring 容量取 4=next_pow2(3)，多 1 slot 换 `loop & MASK` 替代 `loop % SIZE` 的位掩码寻址——内层循环消除取模 scalar bound。这是"UB/workspace 空间换 host 标量周期"的明确权衡。

**大 S 归约两路**：
- masked_causal_conv1d_backward：二进制 cache 树（sCacheLevels=log2(sLoopCnt)+1 层），ws 区域 O(kW*log(sLoopCnt)*h)，大 S 下从线性降对数。
- 对比线性暂存（sCacheLevels=sLoopCnt）：ws 区域 O(kW*sLoopCnt*h)，大 S 时 UB 溢出。tiling helper 估 wsSize 已含二进制树项。

**L1 buffer 减半**（ai_infra_sparse_flash_attention_pioneer RL）：QP L1 4buff→2buff 省 2×72KB 给 sink 或其他用途。这是 L1 维度的"按路径裁剪 buffer"，与 UB 维度的"按核私有"是同一原则（按真实使用路径给 buffer）。RL 路径无 sink 故纯增益，有 sink 路径强行走 RL 会无 sink 存储位。

## 收益

- GMM 公式化预算：n 安全上界 10240，n 以下挤满 UB 不浪费，maxRowInUb 自适应到当前 n/ubSize，比固定 maxRow 多吃 ~15-30% 行并行度。
- bank-conflict offset/stride：reduce 写回从串行变并行，连续行读无 stall，reduce 密集算子（softmaxlse/lightning indexer）Vector 占比下降，实测收益与 reduce 占比成正比。
- coreNum/coreIdx workspace 分段：消除多 block workspace 互覆盖（AC-001 mismatch ~99% 误差的根因），PRELOAD 双缓冲隐藏 GM↔L1 latency；MC2 顺序物理叠加最小化 workspace 总量。
- headDimLoop 二分：UB 利用率自适应到接近上限，小 headDim 不浪费（Seq 多吃）、大 headDim 不越界。
- 二进制 cache 树：大 S 归约 ws 占用从 O(linear) 降 O(log)，masked_causal_conv1d_backward 大 S 场景 ws 不溢出。
- perMaxRow 双分支：H∈[1,65535] 全覆盖不 OOB，大 H 不因单行超 UB 崩溃。
- UB Reset 阶段重分配：moe_distribute 大 H(7168) 通信算子在固定 192/256KB UB 内跑通。
- TBuf+GetWithOffset：UB 紧张场景多挤 1-2 个 buffer 进去，relational 类小算子靠此装下全部中间量。
- L1 4buff→2buff：pioneer RL 路径省 144KB L1 给其他用途。
- 脏数据 sentinel：杜绝 aclnn 长 batch 连跑的 actual_token_num 偶发变负/减半（高频非确定 bug），V_MTE2 同步保证 memset 先于 DMA。

## 负优化条件

- **GMM n>10240 无回退**（base_tiling.cpp:120-124）：maxRowInUb<1 直接 `OP_LOGE` 报错返回 0，tiling 失败，无 split-K 或 singleN 降级。负优化触发：用户传 n>10240 必挂。
- **masked_causal_conv1d 扩张过头**：扩张到 UB>50% 会被 CalcUbTiling break；扩张过头挤掉 ioQueue → DMA 吞吐下降。Situation A 的 k 倍增循环无显式 50% 上限检查，靠 calcUsedUb <= ubSize_ 兜底，但 ioQueue 余量未校验。先缩 S 会破坏 S 流水连续性、且 mask 也要重切——必须先缩 B。
- **lightning_indexer arch22 bank offset 落 bank group 边界**：若 reduce stride 恰落 bank group 边界（stride 是 256B 倍数），256B offset 反而把第二拍推回同 bank，劣化。需 reduce stride 不是 256 整数倍时 offset 才有效。
- **quant_lightning_indexer_v2 dualDstCtl + quantPre 互斥**：dualDstCtl=1 与 F322BF16/ReLU 随路功能不能同开（service_cube.h:704 注释明示），bf16 路径强制 dualDstCtl=0 失去双 UB 收益。误开致编译/结果错。
- **stem_oam_prep_varlen_q ppNum 退回**：每 task UB 占用接近上限致 ubFactor<1 时 ppNum 退回 1 失去 MTE2 掩盖，但 tiling 已强校验 ubFactor>=1 否则 fail（不会静默劣化）。
- **flash_attn PRELOAD slot/flag 不配平**：CC_BMM1/CC_BMM2/CC_L1P slot 数不足或 CrossCore flag 不配对 → 跨核 hang（AC-016），不是性能下降是死锁。
- **allto_all_all_gather 切列路径性能差**：perMaxRow==0 触发切列时 biasCnt=1 每元素级 bias add，远差于切行的 blockCount 批量 add；UB 估算偏小误触发切列会大幅劣化。
- **mega_moe prefetch 误开/误关**：非 prefetch 误开 prefetch 会 UB 溢出；prefetch 关闭则 tile 未充分利用（256 vs 128）。
- **mega_moe mask buffer 重算**：改 MAX_H/MAX_MOE_EXPERT_NUM/DISPATCH_RESET_BATCH/mask buffer 数量上限必须重算 172KB 验证前提，否则 UB 溢出。
- **moe_distribute_dispatch Reset 后引用旧 LocalTensor**：tpipe_->Reset() 后 Init 阶段申请的 dstExpIdTensor_/subExpIdTensor_ 等失效，量化复用路径(h:404) 若仍引用需重新 Get，否则野指针。gatherMaskOutSize 取 max 算小了会越界。
- **mhc_post_backward DataCopyPad pad 不匹配**：actualTileD 与 gmCopyD 的差值靠 DataCopyPad 的 rightPad 填零(kernel.h:314-317)，若 pad 量与 UB 实际分配不匹配 → 越界；当前 actualTileD 已 AlignUp 到 16，分配 n*tileD*sizeof(T) 与 actualTileD 一致，安全。
- **pioneer RL 路径条件错配**：有 sink 路径强行走 RL(4buff→2buff) 会无 sink 存储位 → 必须走 Normal；InitParams 条件错配会崩。
- **rope neox 零字节分配误插 Gather**：isNeoxStyle=1 时 temp1/offsetBuf 分配 0 字节，若在 neox 路径误插入需 temp1 的 Gather 重排代码会读未分配 buffer 越界。
- **ffn_worker_batching 单次运行多余 memset**：单次运行(不复用)时预置 memset 浪费 UB 带宽；size==sortNum(无 padding) 则预置可省——当前无条件预置，极小 shape 下是纯开销。

## debug 失效模式

UB/workspace 相关的 false-pass 与 hang 模式（来自 related_neg_optimization，按 AC 编号）：

- **AC-001 workspace_per_core_allocation**（flash_attn arch35 / quant_compressor / batch_mat_mul_reduce_scatter_allto_all / mhc_pre_sinkhorn）：误按 totalBlocks 分 workspace，多 block 映射同物理核互覆盖，mismatch ~99%。debug 信号：结果大范围错乱且与核数相关。修法：按 platformInfo_.coreNum / coreGroupIdx 分段。
- **AC-016 mixed_aic_aiv_coreidx_crosscore_hang**（flash_attn / lightning_indexer / lightning_indexer_v2 / dense_liselse / bsa_select_block_mask / sparse_li_kl_loss_grad / allto_all_all_gather / allto_all_matmul / batch_mat_mul_reduce_scatter / quant_compressor / moe_distribute_combine_setup）：MIX_AIC 模式 GetBlockIdx 不是稳定业务 core id（需 /GetSubBlockNum()），CrossCoreSet/WaitFlag 配对错或单 lane 漏 Set → AIC 集体 WaitFlag 挂死。debug 信号：上板 timeout/hang(507014)，本地编译过。修法：逐分支（tail/首 cvLoopIdx=0）核对 Set/Wait 配对。
- **AC-009 ub_duplicate_alignment**（recurrent_gated_delta_rule arch35）：DK_!=alignDK_ 时 CopyInGamaK/CopyInState/CopyInQK Duplicate 路径 UB 对齐错。debug 信号：特定 headDim（非 32B 对齐）出错。
- **AC-049 vector_preclear_mte2_same_ub_race**（masked_causal_conv1d / recurrent_gated_delta_rule arch22 / moe_distribute_combine_setup arch35 / ffn_worker_batching）：同 UB 上 V 预清零与 MTE2 搬入 writer race。ffn_worker_batching 正向应用此模式（V_MTE2 同步保证 memset 先于 DMA），漏同步则 race。debug 信号：随机性结果错。
- **AC-012 multi_task_pipeline_drain**（lightning_indexer / stem_oam_prep_varlen_q / batch_mat_mul_reduce_scatter / moe_distribute_combine_setup）：MTE3 异步写回期间复用 UB/TBuf 需反向 MTE3_V 依赖，多 task loop 内 UB/TQue 跨 task 复用时漏依赖 → 写回读到旧值。debug 信号：跨 task 边界数据错。
- **AC-008 datacopypad_blocklen_byte_alignment**（masked_causal_conv1d / recurrent_gated_delta_rule / stem_oam_prep_varlen_q / masked_causal_conv1d_backward / sparse_li_kl_loss_grad / moe_distribute_dispatch_v2 / moe_distribute_combine_setup）：DataCopyPad 写回 blockLen 非 32B 对齐被截断。debug 信号：尾块缺数据。
- **AC-028 gm_to_ub_tbuf_mte2_v_event**（stem_oam_prep_varlen_q / masked_causal_conv1d / rope_with_sin_cos_cache / masked_causal_conv1d_backward）：raw TBuf GM→UB 后立即 Vector 消费需 MTE2_V 事件，循环复用同一 raw buf 须改 VECIN TQue depth2。debug 信号：首次对、循环第二轮错。
- **AC-038 fetch_eventid_inner_loop_wrap**（lightning_indexer / bsa_select_block_mask / allto_all_all_gather / allto_all_matmul / rope / masked_causal_conv1d / masked_causal_conv1d_backward / moe_distribute_dispatch_v2）：长内层循环 FetchEventID / event id 复用残留 → timeout/hang。bsa_radix_topk_service.h:550/559/567/575/583 多处 FetchEventID。debug 信号：大 shape hang 小 shape 过。
- **AC-037 scalar_setvalue_cross_pipeline_sync**（recurrent_gated_delta_rule / lightning_indexer_v2 / allto_all_matmul / moe_distribute_combine_v3 / moe_distribute_dispatch_v2 / moe_distribute_combine_setup）：SetValue/GetValue 参与流水交接缺 S_*/MTE2_S 同步 → stale flag/慢一拍/首轮 FAIL 二轮 PASS。debug 信号：偶发状态错。
- **moe_distribute timeout/flag 漂移**（moe_distribute_dispatch / moe_distribute_dispatch_v2 / moe_distribute_combine_v3）：WaitDispatch 轮询无上限，sumTarget/minTarget/maxTarget 边界 ±0.5 计算错(SplitToCore 余数) → 假达标或永不达标 → SyncAll<true> 卡死；CheckWinSize A2 路径软失败(仅 OP_LOGW 不返回错误) → 运行时 window 越界致随机精度错。debug：PRINTF statusTensor/sumOfFlag，msprof 看 flag 字段恒不置位。
- **ffn_worker_batching 多核 GM 清零 cache 一致性**：core0 InitGlobalMemory 后清零滞留 cache，SyncAll 后其他核 atomic-add 读到未清零复用脏值累加脏基。修法：core0 清零后追加 DataCacheCleanAndInvalid flush 再 SyncAll（arch35 sort_multi_core_arch35.h:406-407 补，A2 :382-385 漏此步是 bug）。
- **ffn_worker_batching 32B 粒度 atomic-add 脏字节**：DataCopy(rsvdCntGm,outLocal,CNT_BLK_ELEM=8) 把 8 个 int32 一起 atomic-add，若 outLocal 仅 [0] 写计数其余脏则脏字节累加进计数区。修法：outLocal 先 Duplicate<int32>(0,8) 整块清零再 SetValue[0]（sort_multi_core_arch35.h:348-364）。

## 硬件约束（ini 真值）

UB / bank 几何真值源 `AscendC_platform/*.ini`：

| SoC | ub_size (字节) | ubbank_num | ubbank_size (字节) | ubbank_group_num | ubblock_size | ubburst_in_one_block |
|---|---|---|---|---|---|---|
| Ascend910B1 (A2A3) | 196608 (192KB) | 64 | 4096 | 16 | 32 | 32 |
| Ascend035 (A5 基础) | 32768 (32KB) | 16 | 2048 | 2 | 16 | 8 |
| Ascend035B (A5 premium) | 262144 (256KB) | 16 | 2048 | 2 | 16 | 8 |

关键差异：
- A2A3 UB 192KB / 64 bank / 16 group：bank 数多，bank group 宽 = 16 group × 4 bank × 32B，故 REDUCE_BANK_CONFLICT_OFFSETS=256B 错 1 个 group 宽即可。
- A5 premium UB 256KB 但仅 16 bank / 2 group：bank group 少（2），单 group 宽 = 8 bank × 32B = 256B，depth 跨度 = 2 group × 256B = 512B = UB_BANK_DEPTH_STRIDE。A5 基础版（035）UB 仅 32KB，公式化预算更紧，maxProcessRowNum/tileD 阈值更低。
- A5 ubblock_size=16（A2A3=32）：A5 单 ubblock 是 16B 不是 32B，影响 DataCopy blockLen 对齐基数（与 AC-008 32B 对齐规则在 A5 需看具体 API）。
- A5 SIMT 范式额外占 SIMT_DCACHE_SIZE=64KB（moe_init_routing_v3 arch35:31）不归 UB 用，SetLocalMemorySize(availUbSize) 必须减此项否则 SIMT 线程 DCache 踩 UB。

设计影响：跨代迁移时 UB 预算公式中的 `ubSize` 必须 host 阶段从 compileInfo 取真值（`compileInfoPtr->ubSize_`，base_tiling.cpp:243），不可硬编码 192KB 或 256KB——A5 基础版 32KB 会让固定常量的公式直接失效。bank 几何常量（UB_BANK_DEPTH_STRIDE / REDUCE_BANK_CONFLICT_OFFSETS）A2A3/A5 不同，跨代搬 bank-conflict 优化需重算 stride 与 offset。涉及核间同步的多核归并/sort 算子（moe_init_routing_v3）须 SetScheduleMode(1) 独占全核 + SetLocalMemorySize 减 SIMT_DCACHE_SIZE。
