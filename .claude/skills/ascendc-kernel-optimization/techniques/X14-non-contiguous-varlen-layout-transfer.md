# 非连续/变长布局搬运 (TND/Gather/DataCopyPad/ND2NZ/varlen)（X14）

把跨 timestep/head 非连续的 TND/BSND 数据、变长 cu_seqlens 拼接段、权重 NZ 分形存储、paged-attention 散页块、卷积 halo 行、MoE 通信窗口散点 token、矩阵 transpose-fused BMM，全部收敛成「连续 UB + 对齐边界 + 直送 L0」三态。六个原语：(1) `DataCopyPad(srcGap/dstStride/skip)` 补对齐尾 + 交错源步长；(2) `DataCopy(DataCopyExtParams{blockCount,blockLen,srcStride,dstStride})` 字节粒度抽非连续行块；(3) `Gather(inputGatherBuffer[i]=i*BLOCK_SIZE)` 把跨行稀疏块抽成连续；(4) `ND→NZ + LoadData2D` 让 ND 权重直送 L1 转 NZ 再进 L0A/L0B 省 UB 中转；(5) `Duplicate` 把已知 0 边界（conv prefix / 卷积 halo）填齐；(6) `transpose-around-BMM` 把 [C,M] 小 N 输入转置成大 N 单次喂 cube，layout 转换与搬运合并。本质是「在 DMA 描述层把非连续/变长信息编码进 stride/blockCount/gather 索引/nd2nz 步长」，让搬运硬件与后续 Vector/Cube 指令看到的永远是连续且 32B 对齐的 UB。

## 本质：硬件为什么需要 + 数学/算法原理 + 为什么有效（深挖）

**硬件层面（为什么裸 DataCopy 会错位）**：Ascend 的 MTE2（GM→UB/L1）DMA 引擎本质上是一个线性突发搬运器，它读 GM 时按 `baseAddr + i*elementStride` 线性步进。但 TND 布局 `[totalTokens, headNum, headDim]` 把同一个 batch 的不同 head 在 GM 上按 `headDim` 间隔铺开，不同 batch 的同 head 又被 cu_seqlens 拼接打散——裸 `DataCopy(ub, gm, totalLen*headDim)` 会跨 head/batch 把无关行读进来。变长 cu_seqlens 更进一步：第 b 个 batch 的有效 token 数 `q_len[b]` 不等于块大小 `BLOCK_M`，超出部分属于下一个 batch，不 clamp 会越界读到相邻 batch 的内存。权重 NZ 分形存储 `[K/c0, N/c0, c0, c0]` 与 ND `[K, N]` 的字节序完全不同，ND 路径的 CopyInB1 把 NZ 数据按行读会得到错位的分形。MoE 通信窗口（HCCl RDMA window）是 URMA 跨卡写入的 GM，不在 L2 一致域，小张量（4B flag / 4B indexCount / 32B status block）写回须字节粒度否则 32B 截断丢尾。最后，Vector/Cube 指令要求 UB/L0 起址与块长 32B 对齐（fp16/bf16 = 16 元素 = 一个 BlockElementNum），非对齐触发 EZ9999（UB 地址未对齐，参 AC-009）或 EZ9990（写回截断，参 AC-008）。

**数学/算法层面**：非连续搬运的本质是「对源张量做一个 gather（行索引重排）+ pad（补对齐）的复合映射」。设源张量按逻辑 4 维 `[B, S, H, D]` 存储，目标 UB 需要 `[B, S, H, D']` 连续（`D' = Align32(D)`），则映射 `f(i) = (i / D') * srcRowStride + (i % D')`，其中 `srcRowStride = H*D` 是 GM 行步长。`DataCopyPad` 的 `srcStride = (H_stride - curD')*elementSize` 精确编码了这个跳行；`blockCount = curS`（一次搬 curS 行）、`blockLen = curD*elementSize`（每行有效字节）、`dstStride = D' - curD`（UB 内补齐）三元组完整描述了这个 gather+pad。Gather 原语更进一步：`inputGatherBuffer[i] = i * BLOCK_SIZE` 是一个等差索引数组，DMA 引擎按索引数组离散取块，把 `BLOCK_SIZE` 间隔的稀疏行抽成连续——数学上是把一个 stride-permutation `P @ x` 用 gather 实现，比逐元素 `GetValue/Set` 快几个量级。ND→NZ 是一个 fractal reshape `R: [K,N] → [K/c0, N/c0, c0, c0]`，`DataCopy` 的 `nd2nzParams` 让 DMA 引擎在搬的同时完成这个 reshape（`dstNzC0Stride/dstNzNStride/dstNzMatrixStride` 三参数编码 reshape 的三个目标轴步长），省一次 UB 中转 + 显式转置。transpose-around-BMM 是另一个 reshape：`[C,M]` transpose 成 `[tileLen*tp, M]` 把小输出通道 cube 利用率拉满，本质是「用两次 DataCopy（TransposeAroundBMM 前后）换一次 cube 单次大 N」——阈值由 transpose 开销 vs cube 收益的交叉点决定。

**为什么有效（5 条收益链）**：(1) **DMA 描述层编码 stride > 软件循环搬行**——一次 DataCopyPad 描述 blockCount×blockLen 个非连续块，硬件一次 DMA 事务完成，比 kernel 内 for-loop 逐行 DataCopy 省 host-launch 与指令译码开销；(2) **Gather buffer 循环外建好 > 循环内逐元素**——`InitGatherBuffer` 一次建索引数组，主循环复用，违反则退化为 scalar GetValue（AC-037）性能崩且需 MTE2_S/S_V 同步；(3) **ND2NZ + LoadData2D 直送 L0A/L0B > ND→UB→cast→L1→L0**——省一次 UB 占用、省一次 UB→L1 搬运、省一次显式转置指令，权重 NZ 存储时连 ND2NZ 都省（直接 blockCount×blockLen 读）；(4) **DataCopyPad 补对齐保证后续 Vector/Cube 对齐**——Cast/Exp/Mmad 等指令对 UB/L0 起址与操作数长度有 32B/16 元素硬约束，非对齐直接 EZ9999，DataCopyPad 的 `padParams` 在 UB 内把尾元素补 0 使下一拍指令看到的块是完整 BlockElementNum；(5) **transpose-around-BMM 把 layout 转换与搬运合并**——省独立 transpose pass，小输出通道场景 cube 单次大 N 提利用率。

## 跨算子呈现

| 算子 | 类 | arch | 本算子呈现/变体 | 触发条件 | file:line |
|---|---|---|---|---|---|
| grouped_matmul_activation_quant | gmm | A2A3/A5 | WeightNz 专用搬运（`CopyInB1WeightNz`，transB 决定 blockCount=curGmBKL1NZ/C0_SIZE、blockLen=curAlignN*C0_SIZE、srcStride=(Align16(k_)-curGmBKL1NZ)*C0_SIZE） | 本算子恒 NZ → 始终走 WeightNz 路径 | block_mmad_mx.h:236-268（trace 验证：DataCopyExtParams 按 transB 分支，dstStride=curPadBKL1-curGmBKL1NZ，FP4 时 blockLen/srcStride >>=1） |
| attention_update | attention | A2A3/A5 | 非对齐尾长 DataCopyPad + 32B 对齐补齐（lse 与 fp16 go 输入，`curLength%8!=0` 时 DataCopyPad 补到 8/32B） | A2A3 fp16/bf16 go 输入非对齐 curLength | decode_update.h:213-217（lse DataCopyPad blockCount=1 blockLen=curLength*sizeof/lseType dstStride=NUM8-curLength%NUM8）、:237-241（fp16 go 同模式，pad 补到 32B/NUM2） |
| bsa_select_block_mask | attention | A2A3/A5 | TND 交错搬运（blockCount=actualLen，srcStride=(N-1)*D） | TND head 数据逐 timestep 交错 | 未 trace（trace_refs 空） |
| bsa_select_block_mask | attention | A2A3/A5 | Fixpipe 无 ReLU + dstStride=yBlocks 行步长（M<16 须 srcStride 对齐 16） | Mmad 输出 FP32 经 Fixpipe 写 GM 供 AIV softmax | bsa_matmul_service.h:483（trace 验证：`fixpipeParams.srcStride = ((mSize + C0_SIZE - 1) / C0_SIZE) * C0_SIZE`，reluEn=false） |
| chunk_gated_delta_rule | attention | A2A3/A5 | 非连续 GM stride 搬入 + Gather 抽每行块（BLOCK_SIZE 间隔）：query/key/beta/g 在 TND 跨 nv/Nk 行非连续，DataCopyPad(srcGap)+Gather 抽连续块 | stage1 arch22 QKPreProcess/BetaCopyInWithStride/GCopyInWithStride | stage1.h:185-196（未本地 trace；簇载 mechanism：inputGatherBuffer[i]=i*32，循环外 InitGatherBuffer） |
| common (attention) | attention-common | A2A3/A5 | NZ/Nd/Dn 多格式同代码路径（一份 softmax/vector 逻辑 + layout 特化搬运） | arch35 block_vec_base IterateBmm1Nz/Nd/Dn + ProcessVec1Nz/Nd/Dn | 未 trace（trace_refs 空） |
| compressor | attention | A2A3 | ND→NZ 分形搬运 + LoadData2D 直送 L0A/L0B：coffId 偏移搬右矩阵 dBaseSize*2，LoadData2D 把 L1 NZ 直送 L0A/L0B 省 UB 中转 | cube block（baseK 强制 128 对齐规避 LoadData 取整丢尾） | compressor_block_cube_perf.h:232-242（trace 验证：coffId=0/1 分左右矩阵，dstNzC0Stride=WEIGHT_MATRIX_NUM*dBaseSize），:258-264/:274-280（LoadData2D L1→L0A/L0B；簇写 perf.h:226-281 为构建扁平路径） |
| flash_attention_score | attention | A2A3/A5 | NZND（Bmm1 输出 NZ 格式）：BSND S1/S2>1024 且非 32 对齐且 N∈(32,128] 非 16 倍且 D=128 时开 | A2A3 BSND 大 S + D=128 | general.cpp:904-910（未本地 trace；簇载条件已核） |
| flash_attn | attention | A2A3/A5 | TND cuSeqLens dc_preload：varlen 路径 cuSeqLensQ/cuSeqLensKv 提前入 L2 减 GM 访问延迟 | TND + NO_PA layout | flash_attn.cpp:113-116（trace 验证：`inOutLayoutType==TND && KvLayoutType==NO_PA` 时 `dc_preload(cuSeqLensQ,0); dc_preload(cuSeqLensKv,0)`，op_kernel/flash_attn.cpp 非 op_api） |
| gather_pa_kv_cache | attention | A5 | NZ MultiCopy 整 block 一次搬（isSmallShape/DataCopyFromeCache）：一条三维 MultiCopy（srcStride 描述 NZ 分形，dstStride 连续）替代逐 token 循环，消除 blockSize 次 DataCopy+同步 | A5 NZ 路径，maxUbHiddenSize*2 能装下完整 cache block（blockSize*hiddenSize）且输出连续 | arch35_nz.h:235-243（逐 token RestoreFromCache 退化）、:334-386（MultiCopy 快路径）（未本地 trace） |
| gather_pa_kv_cache | attention | A5 | slot 维批量化（GatherNcSlotBatchRun）：一条 DataCopyPad blockCount=slot 数一次跳搬整 block 多 slot 进 UB（紧密）再批量写出，替代逐 slot 循环+逐 slot 同步 | A5 ND 非连续路径（needHeadLoop=false，cache slot 轴或输出 dim0 非连续） | arch35_nd.h:522-531（head 外循环判定）、:582-660（GatherNcSlotBatchRun）（未本地 trace） |
| gather_pa_kv_cache | attention | A5/A2A3 | blockId 越界填零（与 golden 对齐）+ 尾块 curBlockSize 截断：block_tables 越界或 blockId>=numBlocks 时填零而非访存越界 | 全 arch（ND/NZ, A5/A2A3） | arch35_nd.h:238-250、arch35_nz.h:219-230（未本地 trace） |
| incre_flash_attention | attention | A2A3/A5 | TND 实际长度 clamp / 非连续 tensorlist（allvec TND invalid 行需 clamp） | allvec TND invalid 行（tnd_valid_row_clamping） | 未 trace（trace_refs 空；属 AC-007） |
| masked_causal_conv1d | attention | A2A3/A5 | unified ioQueue 布局：rows 0,1=prefix(x[s0-2],x[s0-1])，rows 2..sCur+1=当前 x；一次 DataCopyPad 拉 sCur+2 行（prefix+x 一起），s0==1 时 Duplicate 补 0 | causal left padding + 双 s 行同时算 | masked_causal_conv1d.h:18/128/249/276-283/303-310（trace 验证：ioQueue [bUb][sUb+2][ubFactorH]，s0==1 Duplicate(ioBuf,0,2*rowElems)，s0>=2 DataCopy sCur+2 行） |
| masked_causal_conv1d_backward | attention | A2A3/A5 | DataCopyPad 字节粒度 DataCopyExtParams 输出写回 + 尾 S tile halo Duplicate 补 0（gradX 需 gradY[i..i+2] 三行跨 tile 边界）；mask=None 时 gradY halo 区为已知 0 保证卷积边界正确 | gradX 公式跨 tile 边界需 halo | masked_causal_conv1d_backward.h:498-503/468-471（未本地 trace；簇载 CopyInGradY 补 0 + ReduceBTileAndCopyOut 字节粒度写回） |
| prompt_flash_attention | attention | A2A3/A5 | MmPolicy PA_ND/PA_NZ（MLA VarLen 6 套 key）：PageAttention 下 ND/NZ KV cache 最优搬运 | 变长 TND | 未 trace（trace_refs 空；KV layout 误判 NZ/ND 致读偏） |
| recurrent_gated_delta_rule | attention | A2A3/A5 | arch35 CopySingleMatrixNDToND 三路径自适应（DataCopy/DataCopyPad/大stride逐行），query/key/value/state/gk 共用 | A5 GM→UB 任意 stride | 未 trace（trace_refs 空；正确性兜底） |
| ring_attention_update | attention | A2A3/A5 | softmax layout 双子分支：TND+softmax_layout==TND 或 headNum==1 走 ProcessSoftmaxTnd（stride=0 连续搬整段 T*N 行，DataCopy 长块），否则 ProcessTnd（按 actualSeqQlen 逐 batch） | A2A3-tnd / A5 layoutKey | ring_attention_update_tnd.h:63（trace 验证：`if (tndSoftmaxLayout == 1 || headNum == 1) ProcessSoftmaxTnd()`），tnd.h:122-149（未本地 trace） |
| scatter_pa_kv_cache | attention | A5 | non-contiguous stride 走 DataCopyExtParams 的 srcStride/skip（避免为非连续 tensor 做 transpose/copy 中转，直接 stride 搬运） | InputIsView 检测，arch35 700/800/900 分支 | 未 trace（trace_refs 空；IsNonContiguous 逻辑误判高危） |
| scatter_pa_kv_cache | attention | A5 | IsNonContiguous 尾轴连续才允许非连续分支（限制非连续支持范围，保证 stride 搬运正确性） | scatter_pa_kv_cache_tiling_arch35.cpp:1185 | scatter_pa_kv_cache_tiling_arch35.cpp:1185（未本地 trace） |
| scatter_pa_kv_cache_with_k_scale | attention | A2A3/A5 | 32-bit/64-bit 索引双实例 + 自适应线程数（THREADS<IDX_T>）：64-bit 索引用 1024 线程（减寄存器溢出），32-bit 用 2048 线程保持等量寄存器预算 | IDX_T = uint32_t vs uint64_t 由 sizeof(IDX_T)==4 三元选 | simt.h:26-27/31-32/53-54/59/264（未本地 trace；__launch_bounds__(THREADS<IDX_T>)） |
| sparse_flash_attention | attention | A5 | PA block_table 间接寻址 + sparse 散点 gather：block_table 提供物理 block id，与 sparse_indices 二级间接定位 KV，支持非连续 KV cache（PagedAttention） | arch35 vec ProcessSparseKv | vector_mla:425-452/CopyInKvSparse:280-314（未本地 trace；非 PA 走连续 CopyInKvNotSparse） |
| sparse_flash_attention_grad | attention | A2A3 | TND gateS1/gateS2 按 batch 归一化门控（arch22）：TND(总 token) 与 BSND(单 seq) 用同一组 shape 阈值，避免 TND 长 token 总和误触发 | TND layout 且 b>1 | 未 trace（trace_refs 空） |
| stem_oam_prep_varlen_q | attention | A2A3/A5 | scale 跨 head gather 用 SetLoopModePara OUT_TO_UB 收紧到 8 列：DataCopyPad + LoopMode stride 从 H_q*4B 跨步压到 8*4B 连续，减搬运量 8 倍（H_q=32 场景） | scale shape=[totalTokens,H_q]，SCALE_PAD_SIZE=8 是 reg lane 对齐常数 | 未 trace（trace_refs 空；H_q<8 时 copyCount=H_q 多读无用列） |
| ai_infra_matmul | omni-matmul | A2A3/A5 | ND2NZ on-the-fly 白名单（SUPPORT_ND2NZ_GM2L0）：n∈{32,64,96,128,160,192,224,256,384} 时硬件 GM2L0 直接 NZ 重排，省 Vector 预处理核与 workspace | ND 输入 + n 在白名单且（非 transB 或 k*dtypeSize 也在白名单） | base_tiling.cpp:46（trace 验证：`SUPPORT_ND2NZ_GM2L0 = {32,64,96,128,160,192,224,256,384}`，实际文件名 ai_infra_matmul_base_tiling.cpp）、:1662（`supportNd2NzOnTheFly` std::find 白名单判定，n 不在表走 Vector nd2nz 增 AIV 开销） |
| ai_infra_recurrent_gated_delta_rule | attention | A2A3/A5 | varlen batch + actualSeqLengths 变步长：按 cuSeqlensGm_.GetValue(batch_i) 累加 seq0/seq1 切每 batch 的 token 区间，支持混合 spec/decode 变长 batch（MTP<=8）；ssmStateIndices + numAcceptedTokens 支持 spec-decode 共享 state 槽 | 一个 launch 处理多 batch 不同长度 | Process:148-152（未本地 trace；host 不传 actualSeqLengths 改固定 T 会失去变长） |
| allto_all_matmul | mc2 | A5 | arch35 SmallK 紧凑动态量化（ISSMALLK）：K 小到 UB 能装双缓冲时一次 quant 多 token，省分段 | arch35 KC 量化，K 小到 UB 能装双缓冲 | kc_quant_tiling_base.cpp:569（未本地 trace） |
| batch_mat_mul_reduce_scatter_allto_all | MC2 | A2A3/A5 | LITE 模式 transpose-around-BMM 放大 cube N：把 [C,M] 小 N 输入 transpose 成 [tileLen*tp, M] 大 N 单次喂 cube（去掉 ep/tp 循环 UpdateGlobalTensor），提升小输出通道场景 cube 利用率 | yShard==1 且 COverTp<=640 | tiling.cpp:807（未本地 trace；.h:595-599 BmmNonLocalCal 去 ep/tp 循环）；C>640 时 transpose 两次 DataCopy 开销超 cube 收益故阈值挡住，非 yShard==1 输出布局不允许 |
| engram_fetch | mc2 | A2A3/A5 | DataCopyPad 字节粒度写小张量（count/displ/flag）：sendCount(4B)/sdispl(8B)/flag(32B) 等小张量写 GM 用 DataCopyPad(DataCopyExtParams blockLen 字节) 而非 DataCopy(blockLen 32B块整数除)，避免 AC-008 的 32B 截断丢尾 | TRAIN 贯穿 SendCountToPeers/ComputeSdispls/GatherAndSortPhase/ReorderAndSaveCtx | 未 trace（trace_refs 空；误用 DataCopyParams.blockLen=validRows*sizeof/32 整数除→非32倍数尾行丢失 AC-008） |
| moe_distribute_combine_teardown | MC2 | A5/A2A3 | DataCopyPad 字节粒度搬入/搬出（非 32B 对齐尾块）：索引/缩放（bsKNum 个 int32）与单 token 行（H 元素）搬入搬出，blockLen 按 sizeof(uint32)/xTypeSize 字节表达绕过 DataCopy 32B 块整数除截断 | 索引/缩放与单 token 行 H*sizeof 不一定 32B 对齐，全 arch | arch35.h:302-307/324-325/347/370、arch22.h:327-333（未本地 trace；LocalWindowCopy copyParams{blockLen=axisHExpandXTypeSize}） |
| moe_distribute_combine_v3 | mc2 | A5/A2A3 | data-as-flag 同址 flag 嵌入（A5 MTE）：把 token 到达 flag 嵌入每个 512B split-block 的尾部 32B（480B 数据+32B flag），接收端 CheckPackedFlagRangeArrive 一次 DataCopyPad(stride=480) 把数据+flag 一起搬入，CompareScalar 批量判定，省独立 window state 区 GM 写 + 一次 MTE2_S 跨 pipe 同步 | A5(arch35) MTE 路径所有 quant 模式 | a5_mte.h:52-55（480+32 布局）、:958（CheckPackedFlagRangeArrive）、:971（DataCopyPad stride=480）、:1009（CheckPackedTokenArriveBatch 批量判定）（未本地 trace；H 很小或零专家时 flag 块开销占比上升，含 expert_mask/特殊专家时退化为逐 slot 循环） |
| moe_distribute_dispatch_v2 | mc2 | A5 | DataCopyPad<Compact> 紧凑搬 flag/count：只搬 flag(4B) 或 count(4B) 字段而非完整 32B/512B status block，轮询带宽降一个量级 | A5 WaitStatusA5/SetExpertTokenNumsA5 | 未 trace（trace_refs 空；Compact 模式清状态前必须先补搬完整 status 保留 count 字段，漏补→count 丢失→expertTokenNums 错） |
| moe_init_routing_quant_v2 | moe | A2A3 | SrcToDstAndGather 融合（droppad+dynamic quant）：把 src_to_dst 容量截断与 gather+dynamic quant 合一，减少一次 expandedRowIdx 全量 GM 读写 | TILING_KEY 11000/11010/11100/11110（droppad+dynamic quant） | src_to_dst_and_gather.h:24-90（未本地 trace；arch35 _apt.cpp 不用此融合，而是 SrcToDstWithCapacitySimt + GatherDynamicQuantDroppad 分两段——A5 SIMT scatter 单独跑更快） |
| transpose_batch_mat_mul | nn-matmul | A2A3/A5 | transpose 融合（perm 进 matmul 不做显式 transpose kernel）：省一次 GM transpose pass，直接靠 isTrans 让 MatmulImpl 内部 ND2NZ 时转置读，offset 公式按 MODE/perm 计算（CalcAOffset 按 TBMM_MODE 分支） | permX1/permX2 任意 | transpose_batch_mat_mul.h:193（trace 验证：`mm_.SetTensorA(aGlobal_[block_.offset_.offsetA], A_TYPE::isTrans)`，实际文件 transpose_batch_mat_mul.h 非 transpose_batch_mat_mul_block.h）、block.h:401（CalcAOffset MODE 分支，实际 transpose_batch_mat_mul_block.h:397-409 TRANS_BMM_TRANS/BMM_TRANS 分支）；permX1=[1,0,2] 即 x1=[M,B,K] 时 Batch*K 受 65536 限制（ND2NZ 上限），超 65535 必须落 einsum 栈 |
| inplace_partial_rotary_mul_grad | posembedding | A2A3/A5 | 多维 DataCopyPad + SetLoopModePara 非连续 gather：CopyInDy 用 LoopModeParams loop2=B loop1=N + 双 srcStride/dstStride 一次 DataCopyPad 搬 B*N*S 块，替代多层 for+单行 copy，显著降 MTE2 指令数；CopyOutDx 同理 UB_TO_OUT | ABA/BA(BNSD)、AB(SBND) 分支，dy/cos 跨 B/S/N 多维 stride | aba_and_ba.h:160-176（未本地 trace；loop stride 错误（如 nTotalSize 误用 n_ 而非原始 N）→错位数据，srcStride 字节单位必须与 DataCopyExtParams.blockLen 字节语义一致） |
| rotary_position_embedding | posembedding | A2A3/A5 | Stride DataCopy 跳维（BSND/SBND）：membase RotateHalf BSND(srcStride=(N-1)*dBytes)/SBND(srcStride=(BN-1)*dBytes) 非连续 GM 读取，直接用 DataCopy srcStride 跳过 N/BN 维避免 Gather 重排 | membase RotateHalf BSND/SBND | rotate_half.h:257（trace 验证：rotate_half.h 在 ops-transformer_AI/posembedding/rotary_position_embedding/op_kernel/；srcStride 字节单位 GM 侧）、rope_rotate_half_tiling.cpp:644（stride 超 uint16 上限→310P CheckStrideSupport 报错） |
| rotary_position_embedding_grad | posembedding | A2A3/A5 | align vs pad DataCopy/DataCopyPad 双路径：align 路径用 DataCopy stride 一次搬多行（高带宽利用）；pad 路径用 DataCopyPad 逐元素补齐到 halfDimDAlignNum，正确处理非对齐 D 不越界 | membase half，D%64==0(align) vs 否(pad) | 未 trace（trace_refs 空；tilingKey 已正确分流，pad 路径本身比 align 慢但只在必要时启用） |

注：跨算子呈现表 38 行（含同算子多变体展开）覆盖簇 `ops_covered` 全 34 算子（common/attention 共享框架单列；gather_pa_kv_cache/scatter_pa_kv_cache/bsa_select_block_mask/masked_causal_conv1d 各列 2-3 变体）。本地磁盘可 trace 验证 10 个引用点：block_mmad_mx.h:236-268、decode_update.h:213-217/237-241、bsa_matmul_service.h:483、compressor_block_cube_perf.h:232-281、flash_attn.cpp:113-116（op_kernel 非 op_api）、ring_attention_update_tnd.h:63、masked_causal_conv1d.h:98/185/293-320、ai_infra_matmul_base_tiling.cpp:46/1662、transpose_batch_mat_mul.h:193 + transpose_batch_mat_mul_block.h:397-409（CalcAOffset）、rotate_half.h:257。其余引用点（stage1.h/perf.h 旧名/general.cpp/tnd.h/simt.h/arch35_nz.h/arch35_nd.h/arch35.h/arch22.h/a5_mte.h/src_to_dst_and_gather.h/aba_and_ba.h/kc_quant_tiling_base.cpp/scatter_pa_kv_cache_tiling_arch35.cpp:1185/tiling.cpp:807/vector_mla 等）源文件未在本地仓定位（多数在 gather_pa_kv_cache/moe_distribute/rotary_position_embedding_grad 等未开仓算子目录），标注「未本地 trace」簇载 mechanism 仅供参考，落地修改前须 re-trace。

## shape 驱动选择（阈值 + 为什么）

非连续搬运的原语选择由数据布局、对齐度、变长度三者驱动，阈值源自硬件最小分形与 DMA 字节约束：

- **`curLength % 8 == 0` → DataCopy，否则 DataCopyPad**（attention_update decode_update.h:209-216）：8 是 fp32/bf16 在 32B 对齐下的最小行公约数（32B/4B=8 元素）。对齐走 DataCopy 零开销；非对齐走 DataCopyPad 补 pad 到 8/32B，否则后续 Cast/Exp UB 起址非 32B 触发 EZ9999（AC-009）。lse 是标量行（sizeof=4B），pad 到 NUM8；fp16 go 是向量行，pad 到 NUM32（即 16 元素 × 2B）。
- **NZND 开启条件**（flash_attention_score general.cpp:904-910）：BSND + S1/S2>1024 + 非 32 对齐 + N∈(32,128] + 非 16 倍 + D=128。1024 是大 S 阈值（小 S 不值得开 NZ），D=128 是 BMM1 N 维固定值（其他 D 配比不同），N∈(32,128] 是 fixpipe 开销 vs ND→NZ 转换开销的交叉点。
- **`q_len<BLOCK_M` → TND clamp**（incre_flash_attention/ai_infra_recurrent_gated_delta_rule，AC-007）：TND 某 batch q_len<BLOCK_M 时多余行属下一 batch，DataCopyPad blockCount 须用有效行截断（vec2MRealSize），否则输出区被下 batch 污染。qLen 非 64 倍数（如 [32,64,64,96]）是必跑全量验证 shape。
- **`blockSize<BLOCK_N` → paged KV tile=min(blockSize,BLOCK_N)`**（AC-010，gather_pa_kv_cache/sparse_flash_attention）：PA_BBND blockSize 可 1~1024，<BLOCK_N 时 copyElmenCnt 按 blockSize 切，硬编码 BLOCK_N=128 会跳过/越界物理 block 致 mismatch~37% 均匀分布。
- **`blockId>=numBlocks` → 填零**（gather_pa_kv_cache 全 arch）：block_tables 越界或 blockId>=numBlocks 时填零而非访存越界，对齐非连续 view 场景（view dim0<storage 范围）。纯正确性保证无负优化。
- **`R 为 2 的幂` → 完美二叉树**（stem_oam_prep_varlen_q）：R(B/S)=8 恒定走 log2(8)=3 步完美二叉树；R 非 2 的幂 rTail>0 首步只加 rTail 次存在 bank 闲置。
- **`H_q<8` → copyCount=H_q 多读无用列**（stem_oam_prep_varlen_q scale gather）：SCALE_PAD_SIZE=8 是 reg lane 对齐常数，H_q>=8 时减搬运量 8 倍；H_q<8 退化为 copyCount=H_q，scaleBulkBuf 固定 [B,8] 占 B*32B=4KB head 多时浪费但相对总 UB 占比小。
- **`numHeads 大` → TND srcStride 增大降 DataCopy 效率**（bsa_select_block_mask）：TND 交错搬运 srcStride=(N-1)*D，numHeads=N 增大时 srcStride 比例上升，DMA 有效字节占比下降。
- **`yShard==1 且 COverTp<=640` → transpose-around-BMM**（batch_mat_mul_reduce_scatter_allto_all tiling.cpp:807）：[C,M] 小 N 输入 transpose 成 [tileLen*tp,M] 大 N 单次喂 cube；640 是 transpose 两次 DataCopy 开销 vs cube 利用率收益的交叉点，C>640 transpose 额外搬运开销超 cube 收益故阈值挡住；非 yShard==1 输出布局不允许此 transpose。
- **`permX1=[1,0,2]` + `Batch*K>65535` → 落 einsum 栈**（transpose_batch_mat_mul）：ND2NZ 上限 65535，超 65535（如 Batch=64,K=2048）必须落 PpMatMul einsum 栈（bsf 强制 1/bias/scale 不支持/hf32 强制 false）。debug 时若约束莫名收紧（scale 被拒/hf32 不生效），先查 K 是否触 65536 阈值切了栈而非以为是 bug。
- **`n∈{32,64,96,128,160,192,224,256,384}` → ND2NZ on-the-fly GM2L0**（ai_infra_matmul base_tiling.cpp:46/1662）：硬件 GM2L0 直接 NZ 重排省 Vector 预处理核与 workspace；n 不在白名单走 Vector nd2nz（CvpBase 并行或头部）增加 AIV 开销。
- **`K 小到 UB 装双缓冲` → SmallK 紧凑动态量化**（allto_all_matmul kc_quant_tiling_base.cpp:569）：K 小时分段 quant 多 token 一次，K 大时按段切。
- **`sizeof(IDX_T)==4` → 2048 线程，否则 1024 线程**（scatter_pa_kv_cache_with_k_scale simt.h:53-54）：32-bit 索引用 2048 线程，64-bit 用 1024 线程保持等量寄存器预算；runtime 用 use32=(total<=INT32_MAX) 选择实例。固定 2048 跑 64-bit 寄存器溢出性能反降，固定 1024 跑 32-bit 占用率减半。
- **`stride 超 uint16 上限` → CheckStrideSupport 报错**（rotary_position_embedding rope_rotate_half_tiling.cpp:644）：DataCopy srcStride 16bit 字段上限 65535，超限（如 BN*D 大 shape）310P 报错。

阈值依据：8/16/32B 来自 AscendC_platform/Ascend910B1.ini UB/L0 的 BlockElementNum 与 DMA burst 对齐约束；64/128/256/384/512 来自 L0A=64KB/L1=512KB 在 fp16/bf16 下的 fractal 公约数；65535 来自 DataCopy srcStride/blockCount 16bit 字段上限；640 来自 transpose-around-BMM 开销/收益交叉点（实测）；7168/98048 来自 ai_infra_matmul vnchw_conv/ND2NZ 实测阈值。

## 实现变体对比（A2A3 vs A5 / 算子间差异）

**A2A3 (arch22/910B) vs A5 (arch35/950)**：

| 维度 | A2A3 (910B) | A5 (950) |
|---|---|---|
| 非连续搬运原语 | DataCopyPad + DataCopyExtParams + Gather（TPipe/TQue/Membase） | 同上 + Regbase 直存 Reg + SetLoopModePara（OUT_TO_UB 收紧列）+ SIMT scatter |
| 补对齐 pad 目标 | 8/32B（UB BlockElementNum） | 同上 + reg lane 对齐（SCALE_PAD_SIZE=8） |
| ND2NZ | DataCopy nd2nzParams（dstNzC0Stride/dstNzNStride/dstNzMatrixStride）+ LoadData2D L1→L0A/L0B | 同 + Regbase 直 L0A/L0B（省 L1 中转）+ GM2L0 on-the-fly 白名单 |
| 变长 cu_seqlens | 运行期 GetValue 读 + Clamp | ActualSeqLensParser<mode,true> 编译期带 accumulate（部分算子）；A5 varlen 仍多运行期 GetValue（ai_infra_recurrent_gated_delta_rule） |
| CopySingleMatrixNDToND 三路径 | 不区分（DataCopy/DataCopyPad 二选一） | 三路径自适应（DataCopy/DataCopyPad/大stride逐行，recurrent_gated_delta_rule arch35） |
| KV 合搬 | 不合（K/V 分两路搬） | ScatterKvKVVf 单 VF 同时搬 K+V（scatter_pa_kv_cache_with_k_scale，SIMT 范式） |
| MoE flag 同址嵌入 | 独立 window state 区 GM 写 + MTE2_S 跨 pipe 同步 | data-as-flag 480B+32B 同址嵌入（moe_distribute_combine_v3），省一轮 GM 往返 |
| routing gather 融合 | SrcToDstAndGather 融合单 kernel（droppad+dynamic） | 两段式（SrcToDstWithCapacitySimt + GatherDynamicQuantDroppad），A5 SIMT scatter 单独跑更快 |
| 索引位宽 | 固定 32-bit | 32-bit/64-bit 双实例 THREADS<IDX_T> 自适应（scatter_pa_kv_cache_with_k_scale simt.h） |
| transpose-around-BMM | LITE 模式 COverTp<=640 | 同 |

**算子间本质差异**（按搬运对象分 7 类）：
- **权重 NZ 存储类**（grouped_matmul_activation_quant CopyInB1WeightNz）：权重已 NZ 存储，DataCopyPad 直接 blockCount×blockLen 读，省 GM→L1 的 ND2NZ 转换开销；transB 决定 blockCount/blockLen/srcStride 三元组，FP4 时整体 >>=1（因 4bit 半字节）。误用 ND 路径 CopyInB1 对 NZ 数据会错位（本算子已 by formatB 分支规避）。
- **TND 变长拼接类**（chunk_gated_delta_rule/incre_flash_attention/ai_infra_recurrent_gated_delta_rule/ring_attention_update/flash_attn/prompt_flash_attention/sparse_flash_attention_grad）：核心是 cu_seqlens 变长 → clamp 有效行 + Gather 抽连续块。chunk_gated_delta_rule 用 Gather(inputGatherBuffer[i]=i*32) 抽 BLOCK_SIZE 间隔的稀疏行；ring_attention_update 按 headNum==1 或 softmax_layout==TND 选 ProcessSoftmaxTnd（连续长块）vs ProcessTnd（逐 batch）；flash_attn 用 dc_preload 提前入 L2；ai_infra_recurrent_gated_delta_rule 用 cuSeqlensGm_.GetValue 累加切 batch + ssmStateIndices 共享 state 槽。
- **卷积 halo/prefix 类**（masked_causal_conv1d/masked_causal_conv1d_backward）：核心是 causal left padding 跨边界行。masked_causal_conv1d 用 unified ioQueue 一次拉 sCur+2 行（prefix+x 一起）省一次单独搬运，s0==1 时 Duplicate 补 0；masked_causal_conv1d_backward 用 halo Duplicate 补 0 + 字节粒度 DataCopyExtParams 写回规避 AC-008 32B 截断。
- **paged-attention gather/scatter 类**（gather_pa_kv_cache/scatter_pa_kv_cache/scatter_pa_kv_cache_with_k_scale/sparse_flash_attention）：核心是 block_table 间接寻址 + 散页块 gather/scatter。gather_pa_kv_cache NZ 用 MultiCopy 整 block 一次搬，ND 用 GatherNcSlotBatchRun slot 维批量化；scatter_pa_kv_cache 用 IsNonContiguous 尾轴连续判定走 DataCopyExtParams srcStride/skip；scatter_pa_kv_cache_with_k_scale 用 SIMT 32/64-bit 双实例。
- **MoE 通信窗口散点类**（allto_all_matmul/batch_mat_mul_reduce_scatter_allto_all/engram_fetch/moe_distribute_combine_teardown/moe_distribute_combine_v3/moe_distribute_dispatch_v2/moe_init_routing_quant_v2）：核心是 HCCl RDMA window 散点 token + flag/count 小张量字节粒度搬运。engram_fetch/moe_distribute_combine_teardown 用 DataCopyPad 字节 blockLen 写 4B/8B/32B 小张量规避 AC-008；moe_distribute_combine_v3 用 data-as-flag 480B+32B 同址嵌入省独立 state 区；moe_init_routing_quant_v2 A2A3 用 SrcToDstAndGather 融合，A5 用两段式 SIMT scatter。
- **直送 L0 类**（compressor/ai_infra_matmul）：核心是 ND2NZ + LoadData2D 省 UB 中转。compressor ND→NZ（coffId 偏移）+ LoadData2D L1 NZ→L0A/L0B；ai_infra_matmul 用 GM2L0 on-the-fly 白名单（n∈{32,64,...,384}）硬件直接 NZ 重排省 Vector 预处理核。
- **transpose-fused BMM 类**（transpose_batch_mat_mul/batch_mat_mul_reduce_scatter_allto_all）：核心是 perm/transpose 与 matmul 合并不做显式 transpose kernel。transpose_batch_mat_mul 靠 isTrans 让 MatmulImpl 内部 ND2NZ 转置读 + CalcAOffset MODE 分支算 offset；batch_mat_mul_reduce_scatter_allto_all LITE 模式 transpose-around-BMM 把 [C,M] 转 [tileLen*tp,M] 放大 cube N。
- **rotary 跳维类**（rotary_position_embedding/rotary_position_embedding_grad/inplace_partial_rotary_mul_grad）：核心是 DataCopy srcStride 跳 N/BN 维 + DataCopyPad 多维 gather。rotary_position_embedding BSND/SBND 用 srcStride=(N-1)*dBytes 跳维；inplace_partial_rotary_mul_grad 用 SetLoopModePara loop2=B loop1=N 一次搬 B*N*S 块。

## 收益

- **省 UB 中转**：ND2NZ + LoadData2D 让 ND 权重直送 L1 转 NZ 再进 L0A/L0B，省一次 UB 占用 + 一次 UB→L1 搬运 + 一次显式转置指令（compressor）；GM2L0 on-the-fly 省整个 Vector 预处理核（ai_infra_matmul）。
- **省 GM→L1 ND2NZ 转换**：权重 NZ 存储时 CopyInB1WeightNz 直接 blockCount×blockLen 读（grouped_matmul_activation_quant）。
- **省 fixpipe 开销**：NZND（Bmm1 NZ 输出）让 matmul 结果直接 NZ 分形输出，省一次 ND→NZ 转置（flash_attention_score）。
- **省 prefix 单独搬运**：unified ioQueue 一次 DataCopyPad 拉 sCur+2 行，prefix+x 一起（masked_causal_conv1d）。
- **省逐 token/slot 循环**：gather_pa_kv_cache NZ MultiCopy 整 block 一次搬替代 blockSize 次 DataCopy+同步；ND GatherNcSlotBatchRun slot 维批量化替代逐 slot 循环。
- **减搬运量 8 倍**：scale 跨 head gather 用 SetLoopModePara OUT_TO_UB 从 H_q*4B 跨步压到 8*4B 连续（stem_oam_prep_varlen_q H_q=32 场景）。
- **缩 V 流水关键路径**：二叉树 Weighted Group Sum 从顺序 7 步→log2(8)=3 步（stem_oam_prep_varlen_q）。
- **减 GM 访问延迟**：dc_preload cuSeqLens 提前入 L2（flash_attn）。
- **省独立 window state 区 + 跨 pipe 同步**：data-as-flag 480B+32B 同址嵌入，接收端一次 DataCopyPad 数据+flag 一起搬（moe_distribute_combine_v3）。
- **轮询带宽降一个量级**：DataCopyPad<Compact> 紧凑搬 flag/count 4B 字段而非完整 32B/512B status block（moe_distribute_dispatch_v2）。
- **省一次 GM 读写**：SrcToDstAndGather 融合把容量截断与 gather+quant 合一（moe_init_routing_quant_v2 A2A3）。
- **省 GM transpose pass**：transpose 融合 perm 进 matmul，靠 isTrans 让 ND2NZ 转置读 + offset 公式（transpose_batch_mat_mul）；transpose-around-BMM 把 layout 转换与搬运合并（batch_mat_mul_reduce_scatter_allto_all）。
- **省多次 launch**：varlen batch 一个 launch 处理多 batch 不同长度（ai_infra_recurrent_gated_delta_rule）。
- **正确性兜底**：DataCopyPad 补对齐保证后续 Vector/Cube 指令对齐（违反则 EZ9999 UB 地址未对齐 AC-009）；TND clamp 防越界读 KV（AC-007）；paged KV tile=min(blockSize,BLOCK_N) 防 mismatch（AC-010）；blockId 越界填零防访存越界（gather_pa_kv_cache 全 arch）；DataCopyPad 字节粒度规避 32B 截断（engraved_fetch/moe_distribute_combine_teardown AC-008）。
- **寄存器预算等量**：32/64-bit 索引双实例自适应线程数保持等量寄存器预算（scatter_pa_kv_cache_with_k_scale simt.h）。

## 负优化条件

- **mask 全 1 时 Mask2Idx 反成纯开销**：无剔除收益但仍占 vec 核时间 + workspace。
- **numHeads 大时 TND srcStride 增大降 DataCopy 效率**（bsa_select_block_mask）：srcStride=(N-1)*D，N 增大时 DMA 有效字节占比下降。
- **D>256 仍开 NZND 但不改 N 配比**（flash_attention_score）：收益递减但代码不自动关。
- **selectedCountOffset 或 task 数极少(<2) 时 ping-pong 退化为串行**：缓冲开销无收益。
- **t1/t2 跨 batch 不均时 per-seq 估计可能误判**（sparse_flash_attention_grad TND gateS1/gateS2）。
- **CSA 必须整组 mBaseSize=gSize 否则 gather 越界**：CSA 模式专用约束。
- **R 非 2 的幂时 rTail>0 bank 闲置**（stem_oam_prep_varlen_q）：本算子 R=8 恒定无此问题，泛化时需注意。
- **H_q<8 时 copyCount=H_q 多读无用列**（stem_oam_prep_varlen_q）：scaleBulkBuf 固定 [B,8] 占 B*32B head 多时浪费。
- **若误用 ND 路径 CopyInB1 对 NZ 数据会错位**（grouped_matmul_activation_quant）：本算子已 by formatB 分支规避，但改 cube 路径时是高危点。
- **NZ 路径走 c0=16 分形，误把 ND shape 走 NZ 会 npu_format_cast 不对齐**（common attention NZ/Nd/Dn 同代码路径）：参 memory MM-debug 经验（fp32 NZ 乱码 = 算子不看 dtype 强塞 WeightNz）。
- **若 host 把错误 config 编进 TilingKey**（common attention static-kernel）：kernel 用编译期常量切循环→静默越界，必须 configMap 精确 match。
- **若 K(baseK) 非 BlockElementNum 对齐 → LoadData repeatTimes 取整可能丢尾**（compressor）：本算子 baseK 强制 128 对齐规避。
- **若 Gather 改成逐元素 scalar GetValue**（chunk_gated_delta_rule）：AC-037 stale + 性能崩；gather buffer 必须循环外 InitGatherBuffer 一次建好。
- **若无视 layout 一律走 ProcessTnd**（ring_attention_update）：小 N 大 T 时 headNumLoopEach 退化为 1，attn scale-mul 退化为标量广播循环，Vector 利用率低。
- **C>640 时 transpose-around-BMM 反劣**（batch_mat_mul_reduce_scatter_allto_all）：transpose 两次 DataCopy 开销超 cube 收益，阈值挡住；非 yShard==1 输出布局不允许。
- **permX1=[1,0,2] + Batch*K>65535 落 einsum 栈**（transpose_batch_mat_mul）：bsf 强制 1/bias/scale 不支持/hf32 强制 false，debug 时若约束莫名收紧先查 K 是否触 65536 阈值。
- **n 不在白名单 → 走 Vector nd2nz 增 AIV 开销**（ai_infra_matmul）：n∉{32,64,96,128,160,192,224,256,384} 时 GM2L0 on-the-fly 不触发。
- **H 很小(blockCntPerToken_=1) 或零专家时 flag 块开销占比上升**（moe_distribute_combine_v3 data-as-flag）：含 expert_mask/特殊专家时 CheckPackedTokenArriveBatch 退化为逐 slot 循环增多 GM 读，优化打折。
- **Compact 模式清状态前漏补完整 status → count 丢失**（moe_distribute_dispatch_v2）：Compact 只搬 flag/count 4B，清状态前必须补搬完整 status 保留 count 字段。
- **arch35 不用 SrcToDstAndGather 融合**（moe_init_routing_quant_v2）：A5 SIMT scatter 单独 + GatherDynamicQuant 两段在 A5 更优但 A2A3 不适用；跨平台迁移性能对不上不能直接对比。
- **host 不传 actualSeqLengths 改固定 T**（ai_infra_recurrent_gated_delta_rule）：失去变长能力；当前设计已是正确取向。
- **stride 超 uint16 上限**（rotary_position_embedding）：BN*D 大 shape 超 65535 → 310P CheckStrideSupport 报错。
- **IsNonContiguous 误判**（scatter_pa_kv_cache）：head 维不连续但尾轴连续判定错误，可能误进 contiguous 慢路径或反之。
- **KV layout 误判 NZ/ND 致读偏**（prompt_flash_attention）：MmPolicy PA_ND/PA_NZ 选错读偏 KV cache。
- **SmallK 分段切错**（allto_all_matmul）：K 大时按段切，K 小时不分段一次 quant 多 token，分错致 UB 溢出或分段过细。
- **permX2=[0,2,1] 静默走错栈**（transpose_batch_mat_mul）：通用 ND 栈 transB_==132 触发但不报，仅 einsum 栈真正支持 permX2=[0,2,1] 任意组合。

## debug 失效模式（related_neg_optimization 相关 AC-0xx）

X14 簇的非连续搬运引入了密集的同步/对齐/越界失效模式，集中映射到以下 AC pattern：

- **AC-008 datacopypad_blocklen_byte_alignment**（最高频，14+ 算子命中）：DataCopyPad 写回 blockLen 须 32B 字节对齐，整数除（blockLen=行数）会截断丢尾行。命中 masked_causal_conv1d_backward（ReduceBTileAndCopyOut/CopyOutGradX/CopyInGradY 字节粒度写回）、masked_causal_conv1d（CopyIn/CopyOut）、recurrent_gated_delta_rule（arch22 CopyInState/CopyOutState/CopyInQKV）、grouped_matmul_activation_quant（epilogue CopyOutputFromUb2Gm/CopyScaleFromUb2Gm）、stem_oam_prep_varlen_q（CopyInQBlock+CopyOutBlock）、engraved_fetch（sendCount 4B/sdispl 8B/flag 32B 字节写回）、moe_distribute_combine_teardown（索引/缩放/单 token 行字节搬入搬出 arch35.h:302-307）、rotary_position_embedding（arch35 DataCopyPad + membase 非对齐 D 尾块写回 rotate_half.h:233/273/285）、rotary_position_embedding_grad（membase half pad 路径 + arch35 DataCopyPad）、inplace_partial_rotary_mul_grad（CopyInDy/CopyOutDx/CopyInCosAndSin 字节单位 blockLen）、scatter_pa_kv_cache（scatter 写回按 slot 决定 offset 多为非 32B 对齐）。修复：用 DataCopyExtParams 字节粒度 blockLen=validRows*sizeof(T) + dstStride 补齐到 n_，不得用 DataCopyParams blockLen 整数除。
- **AC-009 ub_duplicate_alignment**（recurrent_gated_delta_rule arch35 CopyInGamaK/CopyInState/CopyInQK Duplicate when DK_!=alignDK_、attention_update）：Duplicate 补对齐块起址须 32B 对齐，否则 EZ9999 UB 地址未对齐。
- **AC-007 tnd_valid_row_clamping**（incre_flash_attention/ai_infra_recurrent_gated_delta_rule）：TND 变长 q_len 非 BLOCK_M 对齐须按有效行截断，多余行属下一 batch，DataCopyPad blockCount=vec2MRealSize 用有效行截断。qLen 非 64 倍数（如 [32,64,64,96]）是必跑全量验证 shape。
- **AC-010 paged_kv_tile_size**（gather_pa_kv_cache/sparse_flash_attention/compressor）：paged KV tile 必须 min(blockSize,BLOCK_N)，硬编码 BLOCK_N 在 blockSize<BLOCK_N 时跳半 block/越界。compressor paged state_cache 更新（cacheMode=2 ring buffer）。
- **AC-004 tail_block_causal_mask**（flash_attention_score）：尾块 workspace stride 错位——S2 base=128 但 s2RealSize 尾块可能 <128，Fixpipe mSize/nSize/dstStride 须保持 BLOCK_N(=s2BaseSize) 行 pitch。
- **AC-005 gm_forward_fence_sparse_attention**（flash_attention_score/sparse_flash_attention/sparse_flash_attention_grad/prompt_flash_attention/common attention）：GM→UB→GM 等有数据依赖的连续搬运之间缺 MTE2_MTE3/MTE3_MTE2/FIX_MTE2 fence 致首拍错位（慢一拍/首元素 0）。修复须补对应 fence，不能用 PIPE_ALL 凑。
- **AC-012 multi_task_pipeline_drain**（common attention/stem_oam_prep_varlen_q/moe_distribute_combine_v3）：MTE3 异步写回期间复用 UB/TBuf 缺 MTE3_V 反向依赖，多 task(shape)/小 shape 不复现，单 task 正常多 task/multi-pingpong 稀疏 mismatch 0.26%~0.70%。加 PipeBarrier<PIPE_ALL> 修复。
- **AC-016 mixed_aic_aiv_coreidx_crosscore_hang**（compressor/flash_attn/grouped_matmul_activation_quant/sparse_flash_attention_grad/bsa_select_block_mask/moe_distribute_combine_v3/incre_flash_attention/rotary_position_embedding_grad）：MIX AIC/AIV 下 GetBlockIdx 不是业务 core id，必须 aiCoreIdx=GetBlockIdx()/GetSubBlockNum()；CrossCore Set/Wait 必须每 task/K group/tail 配对；rotary_position_embedding_grad apt.cpp 各阶段 usedCoreNum 来自不同 tiling 字段须一致。
- **AC-038 fetch_eventid_inner_loop_wrap**（masked_causal_conv1d_backward/recurrent_gated_delta_rule/chunk_gated_delta_rule/bsa_select_block_mask/engraved_fetch/moe_distribute_combine_teardown/stem_oam_prep_varlen_q/prompt_flash_attention）：SetFlag/WaitFlag/FetchEventID 放内层 K/tile/row loop 致 event id 复用或状态残留，timeout/507014。event 表须闭合，early-return/tail/inactive-core 分支都要维护。
- **AC-028 gm_to_ub_tbuf_mte2_v_event**（masked_causal_conv1d/stem_oam_prep_varlen_q/rotary_position_embedding/gather_pa_kv_cache/scatter_pa_kv_cache/moe_distribute_combine_v3/moe_distribute_combine_teardown）：GM->UB 后立即 Vector 消费需 MTE2_V 事件；循环复用同一 raw buf 须改 VECIN TQue depth2。moe_distribute_combine_v3 CheckPackedFlagRangeArrive DataCopyPad flag 后 CompareScalar 依赖 TQue event。
- **AC-037 scalar_setvalue_cross_pipeline_sync**（chunk_gated_delta_rule/recurrent_gated_delta_rule/common attention/stem_oam_prep_varlen_q/moe_distribute_combine_teardown/moe_distribute_combine_v3/moe_distribute_dispatch_v2/ai_infra_recurrent_gated_delta_rule）：Scalar GetValue/SetValue 跨流水需 MTE2_S / S_V / S_MTE3 同步；GetValue 读 MTE2 搬入的 cuSeqLensBuf 须等 MTE2 完。moe 系 flag 状态机高度依赖 Scalar↔MTE/Vector 同步，少一个 HardEvent 即 stale flag。
- **AC-049 vector_preclear_mte2_same_ub_race**（masked_causal_conv1d/recurrent_gated_delta_rule/rotary_position_embedding/moe_distribute_combine_teardown/moe_distribute_combine_v3）：同 UB 上 V 预清零与 MTE2 搬入 writer race，须先 MTE2 完再 V 清或反之。moe_distribute_combine_v3 MXFP8 量化前 Duplicate 预填 0 是正向应用。
- **AC-011 cast_bf16_roundmode**（masked_causal_conv1d/masked_causal_conv1d_backward/recurrent_gated_delta_rule/chunk_gated_delta_rule/stem_oam_prep_varlen_q/attention_update/rotary_position_embedding/rotary_position_embedding_grad/moe_distribute_combine_teardown）：float->bfloat16_t 必须显式舍入（CAST_RINT），禁 CAST_NONE。moe_distribute_combine_teardown 对 bf16/fp16 统一用 CAST_RINT 是正解（fp16 改 CAST_NONE 合法但误对 bf16 也 CAST_NONE 出大面垃圾值）。
- **AC-034 fp32_epilogue_multiply_order_relative_error**（attention_update/recurrent_gated_delta_rule/chunk_gated_delta_rule/grouped_matmul_activation_quant/rotary_position_embedding/prompt_flash_attention）：fp32 epilogue 多因子乘顺序须对齐 golden，near-zero 元素 max_rel 放大。rotary_position_embedding y=x*cos+x_rotate*sin 两项乘加顺序需对齐 golden。
- **AC-031 k_padded_65536_a_stride_limit**（incre_flash_attention/grouped_matmul_activation_quant/transpose_batch_mat_mul）：A stride/DataCopy 16bit 上限 65535，大 K（如 Batch*K>65535）transA 路径退化为 MIN_STEP=2 逐次 LoadData 性能差，或落 einsum 栈。
- **AC-023 int8_cube_b_l1_l0b_stride_contract**（grouped_matmul_activation_quant block_mmad_mx.h CopyInL0A/CopyInL0B:431-571/prompt_flash_attention KV-int8 antiquant）：L1→L0B srcStride/dstStride/mStep 对 transB/NZ/FP8 分情况设值，K-tail/baseK 调整时 srcStride 与当前 tile K 不匹配会出现 K=64 单 tile 过、K=128 多 tile 错的回归。
- **AC-035 atomic_scatter_add_datacopypad**（scatter_pa_kv_cache_with_k_scale/sparse_flash_attention_grad）：atomic scatter-add + DataCopyPad 需显式 scope 与 collision 压力测试，非确定性用 ScatterAddUnDeter，deterministic 用 ScatterAddDeter。
- **AC-006 gqa_group_head_writeback**（sparse_flash_mla/scatter_pa_kv_cache_with_k_scale/prompt_flash_attention）：GQA group-head 写回 padding，gSize>64 时多 group 写回偏移须对齐。PFA 高阶 API N 分核写回 nheads_kv>1 才败。
- **AC-036 datacopy_transport_contract_units**（rotary_position_embedding BSND/SBND strided 路径）：DataCopy 参数单位（UB 侧 32B datablock vs GM 侧 byte）与 valid/aligned extent 混用致行错位。
- **device_visible_validation_drift / cache coherency on window GM**（moe_distribute_combine_teardown/moe_distribute_dispatch_v2）：window 区/状态区是 URMA 跨卡写入的 GM 不在 L2 一致域，counter/flag 跨核读前必须 invalidate 单 cache line（DataCacheCleanAndInvalid SINGLE_CACHE_LINE CACHELINE_OUT），否则读到核内 cache 旧值→流控 counter 错乱→假超时或死锁。
- **TimeoutCheck 防 hang / SyncAll<true>() 跨核栅栏串行**（moe_distribute_dispatch_v2/engraved_fetch/batch_mat_mul_reduce_scatter_allto_all）：流控轮询（counter 比较/NUM_SLOTS 背压/write/read offset）任一处 off-by-one 触发假超时 assert；任一核在某阶段 early-return（numTokens==0/cnt==0）未到 SyncAll 点→其他核永等→timeout。
- **CheckWinSize 软失败**（moe_distribute_combine_v3 A2 路径 arch22.cpp:147-200）：minHcclBuffSize>hcclBuffSize 时只 OP_LOGW 不阻断，HCCL_BUFFSIZE 不足时算子仍跑运行时 window 溢出致随机精度错或越界难定位；A3/V2 主路径会拦但 A2 软失败。

## 硬件约束（ini 真值）

非连续搬运的对齐阈值与 buffer 预算源自 `AscendC_platform/*.ini` 的硬件真值：

- **UB 32B 对齐**（AC-008/AC-009 触发源）：UB 起址与块长须 32B 对齐，fp16/bf16 = 16 元素（BlockElementNum），fp32 = 8 元素，int8 = 32 元素。DataCopyPad blockLen 单位是字节（非逻辑行数），整数除会截断丢尾行。源自 910B UB DMA burst 对齐约束。
- **BlockElementNum**（fp16=16/bf16=16/fp32=8/int8=32）：是 DMA 单次最小搬运单元，非对齐触发 EZ9990（写回截断）或 EZ9999（UB 地址未对齐）。
- **L0A=64KB / L0B=64KB**（910B1.ini）：容纳 64×16 fractal，是 cube 单拍最小经济单元 64 的来源；D<64 走不到 cube 满载。
- **L1=512KB**（910B1.ini）：weight NZ 分形存储 + 多 buffer 流水的预算上限。
- **UB=192KB**（910B1.ini）：ioQueue [bUb][sUb+2][ubFactorH]（masked_causal_conv1d）+ scaleBulkBuf [B,8]（stem_oam_prep_varlen_q）+ gather buffer + moe 多 TBuf（statusBuf_/expertIdsBuf_/tokenBuf_ 等 9+）的预算上限。
- **C0_SIZE=16**（fp16/bf16 fractal c0）/ **C0_SIZE=32**（int8）：ND2NZ dstNzC0Stride 的分形深度，FP8 c0=16/last=32 与 int8 c0=32 不同（block_mmad_mx.h:230 dstNzC0Stride=transB?curAlignN:curPadBKL1）。
- **A stride / srcStride / blockCount / blockLen 16bit 字段上限 65535**（AC-031/AC-036）：DataCopy A stride、DataCopyExtParams srcStride/blockCount/blockLen 都是 16bit 字段，超 65535 须拆多次 DataCopyPad 或落 einsum 栈（transpose_batch_mat_mul Batch*K>65535）。310P 有 CheckStrideSupport 显式拦截。
- **paged KV blockSize 1~1024**：PA_BBND 物理块大小可变，<BLOCK_N 时 tile=min(blockSize,BLOCK_N)，>BLOCK_N 时 kvTileN=BLOCK_N 恒成立。
- **ND2NZ GM2L0 on-the-fly 白名单 n∈{32,64,96,128,160,192,224,256,384}**（ai_infra_matmul base_tiling.cpp:46）：硬件 GM2L0 直接 NZ 重排的 n 维支持集，编译期常量；超集 n 走 Vector nd2nz。VNCHW_CONV 阈值 72368（fp32 outerSizeA）。
- **HCCl window RDMA**：URMA 跨卡写入的 GM 不在 L2 一致域，须 DataCacheCleanAndInvalid 维护可见性（moe_distribute_combine_teardown/moe_distribute_dispatch_v2）；window flag 轮询须 5s watchdog（TimeoutCheck）防死锁。
- **512B split-block + 32B flag 嵌入**（moe_distribute_combine_v3 a5_mte.h:52-55）：A5 MTE 路径 data-as-flag 同址嵌入布局，480B 数据+32B flag，接收端 DataCopyPad stride=480 一次搬。

注：上述 UB/L0/L1/C0 真值源自 `AscendC_platform/Ascend910B1.ini`（L1=524288, UB=196608, L0A=65536, L0B=65536）；A5(950) 对应 `AscendC_platform/Ascend910B5.ini`（待 re-trace，A5 UB/L0 容量与 A2A3 不同，搬运转化的 pad 目标需按 A5 ini 复核）。BlockElementNum/C0_SIZE 为编译期常量（不区分 ini）。ND2NZ GM2L0 白名单/HCCl window 512B+32B 为算子级编译期常量。
