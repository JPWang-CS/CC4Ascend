# 多级缓冲 ping-pong / 流水掩盖 (L1/L0/UB double-triple buffer / software pipeline)（X03）

## 本质：硬件为什么需要 + 数学/算法原理 + 为什么有效（深挖）

### 硬件前提：五级存储 + 三类搬运引擎可并行

AscendC AI Core 是五级存储 GM→L1(TSCM)→L0A/L0B→L0C→UB，三级搬运引擎 MTE2(GM→L1/UB) / MTE1(L1→L0) / FIX(L0C→UB/GM) 与两类计算引擎 MMAD(Cube) / Vector 在硬件上分属不同流水线，引擎间靠 event-id (SetFlag/WaitFlag) 显式同步。单缓冲下，同一份数据的 MTE2 写 与 MMAD 读 抢同一块物理内存，必须串行：MTE2 写完→event→MMAD 读→计算→event→MTE2 才能写下一拍，搬运与计算无法重叠。

### 数学本质：ring-buffer 模运算

ping-pong 的本质是把单 buffer 改成 depth=N 的环形队列。同一 `TQue<T, depth>`（或手写 `tensorPool[bufIter % N]`），bufferId = idx % N：

- MTE2 写 slot[k%N] 时，MMAD 读 slot[(k-1)%N]
- 两条引擎操作不同物理 slot，无须互等，搬运时间被计算时间掩盖

`bufIter` 自增配对 `SetFlag<HardEvent::MTE2_MTE1>(eventIdBase + (bufIter & (N-1)))` —— 当 N 是 2 的幂，`(bufIter & (N-1))` 等价 `bufIter % N`，硬件 event-id 按取模轮转。mla_prolog service_matmul.h:401/:501/:563 实证：`aL1 = aL1Tensor[(aL1BufIter & 1u) * (L1_A_SIZE/sizeof(T))]` 配 `SetFlag/WaitFlag<MTE1_MTE2>((aL1BufIter & 1u) + A_EVENT0)`，两路 event-id (A_EVENT0/A_EVENT1) 控两路 slot。sparse_lightning_indexer_kl_loss_grad service_cube.h:264-293 实证：L0A/L0B/L0C 各开 2 份 buf（tmpBufL0A[2]/tmpBufL0B[2]/tmpBufL0C[2]）+ L1 query 3 份（queryBuf + queryIndexBuf[2]）。

跨级与跨核也用同一模算子：`taskRunInfo[taskId % PRELOAD_NUM]`（kv_quant_sparse_flash_attention kernel_mla.h:84 PRELOAD_NUM=2、quant_sparse_flash_mla 4 拍 PRELOAD_NUM=3、quant_flash_attn kernel_mxfp8.h:376-424 PRELOAD_N=2）。

### 为什么有效：掩盖搬运延迟 + 尾部空泡权衡

GM→L1 单次搬运数百~数千 cycle，MMAD 单拍百级 cycle。depth=2 时稳态下 MTE2 完全藏在 MMAD 里。但 ring 有代价：

1. 每路 slot 占独立物理内存，buffer 数 N 直接 ×N 占 L1/UB
2. 流水有 fill/drain 空泡：depth=N 需 N-1 拍预热 + N-1 拍排空，loop 次数 < N 时负收益
3. 跨核流水（Cube↔Vector）的 ping-pong 还要把 workspace 切 N 份，AIC 写 slot0 时 AIV 读 slot1，dbWorkspaceRatio=N（compressor、kv_quant_sparse_flash_attention kernel_mla.h:572-602 `aiCoreIdx*dbWorkspaceRatio*baseSize`、quant_sparse_flash_mla 4 拍）

`PRE_LAUNCH=2` 是跨核版本：block_sparse_attention kernel_regular_arch22.h:593-602 实证 Cube MM1 先预跑 2 个 KV tile 才启动 MM2，使 QK→Softmax→PV→RescaleO 四段在 Cube/Vec 两核重叠，`curStackTileMod = stackSeqCount % (PRE_LAUNCH + 1)` + `coreIdx * WORKSPACE_BLOCK_SIZE_DB * (PRE_LAUNCH + 1)` 轮转 GM slot。固定经验值 2~4，过大会让 MM2 启动过晚致尾部空泡放大。

### 关键修正（display 注释纠错）

display 的 hardware_essence 写 "A5 因 L1=512KB/L0C=256KB 更大可三/四缓冲" —— **此表述方向错误**。ini 真值（见 §硬件约束）：A2A3 (910B) L1=1MB，A5 (950) L1=512KB，**A5 L1 反而是 A2A3 的一半**。A5 上能开 L1_KV=4（flash_attn cube_dn.h:87-99 / cube_nd.h:88-98）/ 7-buffer L1（sparse_flash_mla swa_block_cube.h:73-79）不是因为 L1 更大，而是因为：A5 baseK/baseN tile 经 host tiling 缩小（单 tile 字节更小），同 L1 容得下更多副本；且 A5 Cube/Vector 分核架构（MIX_AIC_1_2）的数据流路径与 A2A3 单核不同，允许更深的环形队列。结论：buffer 深度由 tile 大小决定，不由"芯片 L1 更大"决定。

## 跨算子呈现

| 算子 | 类 | arch | 本算子呈现/变体 | 触发条件 | file:line |
|---|---|---|---|---|---|
| ai_infra_kv_quant_sparse_flash_attention | omni-attention | A5 | L1 作 cube↔vec 共享桥梁（vec dequant→L1→cube，免绕 GM） | A5 全场景（BuffersPolicy3buff<L1,CROSS_CORE_SYNC_FORWARD>） | service_vector_mla.h:744 |
| ai_infra_kv_quant_sparse_flash_attention | omni-attention | A2A3 | workspace 五段双缓冲 + topK 离散聚合 buf | A2A3 全场景 | kernel_mla.h:572-602 / tiling.cpp:535 |
| ai_infra_matmul | omni-matmul | A2A3 | OptimizeBasicKernelStepK（stepKa 8→4 错峰） | 24 核 + baseM*baseN==32768 + baseK==64 + fp16/bf16 + 大 shape 对齐 | base_tiling.cpp:720-793 |
| ai_infra_recurrent_gated_delta_rule | attention | A2A3 | time-recursive 单缓冲递推（BUFFER_NUM=1） | S_t 依赖 S_{t-1}，本算子固有不可双缓冲 | 未 trace（arch22:22 constexpr BUFFER_NUM=1） |
| ai_infra_sparse_flash_attention_pioneer | omni-attention | A5 | L1 三缓冲 + L0A/L0B pingpong + L0C 64KB | arch32/35 cube | service_cube_mla.h:178-184 |
| allto_all_all_gather_batch_mat_mul | mc2 | A2A3/A5 | tpipe Reset+InitTpipe 重切 buffer | 每轮 BMM 前后（cube↔vector 交替占 UB/L0） | 未 trace（h:388/394） |
| allto_allv_quant_grouped_mat_mul | mc2 | A2A3/A5 | permute 双缓冲（MTE2/MTE3） | permuteOutFlag=true，AIV 侧 PermuteData | a2av_permute_engine.h:50-100 / :59-60 |
| block_sparse_attention | attention | A5/A2A3 | Cube/Vec 跨核预取流水（PRE_LAUNCH=2） | 所有 attention 跨 Cube/Vec 双核 | kernel_regular_arch22.h:593 / regular_arch35.h:334 |
| block_sparse_attention | attention | A5 | Q 常驻 L1 + D 路径自适应切分（qL1BufNum=1，P 三缓冲） | A5 attention，D∈{64,128} | 未 trace（tiling:1067/1078） |
| bsa_select_block_mask | attention | A2A3/A5 | Cube 4 级 ping-pong 流水 | Cube 固定 128×128、K sub-chunk 128、K 可切多块 | 未 trace |
| common (attention) | attention-common | A5/A2A3 | CV 双缓冲 pingpong（prelaunch=2） | arch22 单缓冲 TQue depth=1 / arch35 UB pingpong（BuffersPolicyDB） | 未 trace |
| compressor | attention | A5/A2A3 | L1/L0 双缓冲 + 权重 4 份 DB（arch22 wBufL1×4 / arch35 ×2，L0C×2或4） | NORMAL arch22 perf.h:379-399 / arch35 | compressor_kernel.h:359-381 / perf.h:379-399 |
| dense_lightning_indexer_grad_kl_loss | attention | A2A3/A5 | weight UB 常驻 + subBlock 切 S1（weightUb_[pingpongFlag]） | weight fp16/bf16 每轮 cast 成 float | base.h:436 / vector.h:492-529 / :503-508 |
| dense_lightning_indexer_grad_kl_loss | attention | A2A3/A5 | fp32→输出 dtype cast 用 pingpong UB + DataCopyPad 写非对齐 | 末段输出 dtype 转 fp16/bf16 | vector.h:1035-1056 / :1046-1053 / vector2.h:132 / :164-165 |
| dense_lightning_indexer_kl_loss_grad | attention | A2A3/A5 | Post 阶段独立 TPipe + ping/pong cast（REGBASE_POST_BASE=128*128） | post.h 双 queue ping/pong | post.h:78-114 |
| dense_lightning_indexer_softmax_lse | attention | A2A3/A5 | Cube L1/L0 多缓冲（KEY_BUF=3/QUERY_BUF=2/L0_BUF=2）+ L0 双缓冲 | Cube 三级循环，M_BASIC=256/S2=256/D=128 | service_cube.h:44-54 |
| dual_level_quant_batch_matmul | nn-matmul | A2A3/A5 | L1 缓冲区交错布局 + scale K 多倍载入（level1ScaleKL1Size=4096） | 恒适用（L1=512KB 固定布局） | block.h:92 / cube_compute.h:86-92 |
| engram_fetch | mc2 | A5 | relayQue TQueBind 双缓冲（DEFAULT LocalCopySlice，RELAY_BUFFER_NUM=2） | engram_fetch_arch35.h:377-382 Alloc→EnQue→DeQue→Free | engram_fetch_arch35.h:76 |
| engram_fetch | mc2 | A5 | ping-pong MTE2_MTE3/MTE3_MTE2 双 event 对（TRAIN LocalCopySlice） | tileIdx%2 轮转 | engram_fetch_train_arch35.h:315-320 |
| engram_fetch_grad | mc2 | A5 | MTE2/MTE3 ping-pong 双 TBuf GM→UB→GM 流水掩盖（LocalCopySlice） | 所有 GM↔GM 中转搬运（UnsortGrad/SendGradLocal/GatherUniqueEntries） | arch35.h:350-353 |
| flash_attention_score_grad | attention | A2A3/A5 | SFMG 融合 dP→dS 子流水（AIV pre kernel，SFMG_DB_SIZE=72K 双 buffer pingpong） | 正向 attention_in 有量、IsAttenMask + 中小 D | s1s2_bn2gs1s2.h:322 |
| flash_attn | attention (A5-only Regbase) | A2A3/A5 | 多级 buffer 双/三/四缓冲（UB_MM1/2_RES=2, L1_P=3, L1_KV=4, L0C=4） | cube_dn / cube_nd 主路径 | cube_dn.h:87-99 / cube_nd.h:88-98 |
| flash_attn | attention (A5-only Regbase) | A2A3/A5 | L0A/L0B BufferManager + LOCK_UNLOCK 策略（32K/64K 分桶） | block_cube_dn | block_cube_dn.h:215-219 |
| fused_causal_conv1d | attention | A2A3/A5 | xWeight 合并 TQue（BH）/ 双 buffer（BUFFER_NUM=2） | BH/BSH 主 dim loop | 未 trace |
| gather_pa_kv_cache | attention (paged-attention) | A5 | DOUBLE_BUFFER 缓存队列（cacheQueue_ depth=2） | A5 arch35 ND/NZ 缓存队列（所有 DataCopy 路径） | arch35_nd.h:68 / arch35_nz.h:67 |
| gemm_v3 | nn-matmul | A2A3 | L1/L0 ping-pong 双缓冲 + K 片预取（L1_PINGPONG=128KB/L0_PINGPONG=16KB） | A2A3 GemmV3BaseKernel，K 较大需多片循环（fragDim_.k>1） | 未 trace |
| grouped_matmul | gmm | A2A3 | Static tiling high-level API（预编译 MatmulApiStaticTiling，depthA1=B1=8/stepKa=Kb=4/dbL0A=B=2） | NO_QUANT/QUANT_A8W8O8/O32 纯 cube 场景 + StaticTilingProcess + 非 ratio2 + 非 fixedAxis | grouped_matmul.cpp:90 |
| grouped_matmul_activation_quant | gmm | A2A3/A5 | L0C double-buffer（dbL0C，enableL0cPingPong_=dbL0C） | MX 场景恒 enable（baseM*baseN*4*2 ≤ 256KB） | basic_api_tiling.cpp:1349-1350 / mxquant.h:159 |
| grouped_matmul_activation_quant | gmm | A2A3/A5 | GM 读带宽对齐 depth（GetDepthWithHighBW，MTE2_MIN_LOAD_SIZE_V120=64KB） | MX 场景 | basic_api_tiling.cpp:167-180 |
| grouped_matmul_add | gmm | A2A3 | cube/vector 双发射 prefetch（computeOp.MmCompute 先于 MmComputePrepare） | A2A3 全场景 | 未 trace |
| grouped_matmul_finalize_routing | gmm | A2A3/A5 | CV pipeline double buffer（depthA1=2*stepKa, dbL0C） | MIX AIC/AIV 全场景；L1opt 因 A 驻 L1 改 depthA1=1（只 B 侧 DB） | 未 trace |
| grouped_matmul_swiglu_quant_v2 | gmm | A2A3 | Workspace 双 buffer 切分 + 三级流水（mid-Process/post-Process 并行） | key=2/4/5，m > mLimit*2 | 未 trace |
| grouped_matmul_swiglu_quant_v2 | gmm | A5 | AIC/AIV 双进程 ping-pong（processId 0/1 切换，AIC 算下一块时 AIV 处理上一块） | arch35 MxA8W4 VCV basic block | 未 trace |
| indexer_quant_cache | attention (KV-cache quant+scatter) | A2A3/A5 | double-buffer TQue（InitBuffer depth=2） | 所有模式 UB 装得下多行（rowFactor>1） | single_row.h:44-48 |
| indexer_quant_cache | attention (KV-cache quant+scatter) | A2A3/A5 | 多行合并 UB tile + amortize slot lookup + 4 展开 copyout | rowFactor>1 即多行模式（tiling rowLoopOfFormerBlock/TailBlock） | multi_row_mx_fp8.h:97-114 |
| inplace_matmul_all_reduce_add_rms_norm | mc2 | A2A3/A5 | 双缓冲（DOUBLE_BUFFER_QUEUE=2） | MERGE_N/MULTI_N 的 inQueueX/outQueueY；SPLIT_D 时单缓冲 | 未 trace |
| inplace_partial_rotary_mul | posembedding | A5/A2A3 | double-buffer（A5 bufferNum=2；A2A3 split 用 BUFFER_NUM=1 但 ABA 用 2） | A5 全部 + A2A3 ABA special | 未 trace |
| inplace_partial_rotary_mul_grad | posembedding | A2A3/A5 | TQue depth=2 隐式 MTE2/V/MTE3 流水 | 所有分支、所有 GM↔UB 搬运 | aba_and_ba.h:269-270 |
| kv_quant_sparse_flash_attention | attention | A5/A2A3 | 三阶段 PreloadPipeline（Nbuffer=2/3，QSFA_PRELOAD_TASK_CACHE_SIZE=3） | 常态（PRELOAD_NUM=2） | kernel_mla.h:84 |
| kv_quant_sparse_flash_attention | attention | A5 | L1 ping-pong + KV 3buf 左矩阵分块 | 常态（cube_mla ComputeMm1） | common_arch35.h:144-145 / cube_mla.h:605 / kernel_mla.h:102-104 |
| lightning_indexer | attention | A2A3 | L1/L0 多缓冲（KEY_BUF_NUM=3, QUERY_BUF_NUM=2, L0_BUF_NUM=2） | arch22 cube 全程 | 未 trace |
| lightning_indexer | attention | A5/A2A3 | groupInner_=16 G 轴切块 + UB 双缓冲 pingpong | arch35 vec ProcessVec1（gSize 对齐 16）/ arch22 CopyIn | 未 trace |
| lightning_indexer_v2 | attention | A2A3/A5 | workspace mm1Res 双缓冲 + loop%2 ping-pong | always | 未 trace |
| lightning_indexer_v2 | attention | A5/A2A3 | UB bank-conflict 错峰排布（UB_BLOCK/BANK_GROUP_STRIDE/BANK_DEPTH_STRIDE=512B） | A5 vec / A2A3 用 REDUCE_BANK_CONFLICT_OFFSETS=256 | common.h:196-204 / service_vector.cpp:111 / service_vector.h:351 |
| lightning_indexer_v2 | attention | A2A3 | Cube L0c 小块 PipeBarrier（ComputeL0c (m/16)*(n/16)<10 时插 PipeBarrier<PIPE_M>） | always（稳健性优化非性能） | service_cube.h:371 |
| masked_causal_conv1d | attention | A2A3/A5 | weight 每 H-tile 仅 DMA 一次，跨整个 B×S 循环复用（weightQueue BUFFER_NUM=2） | weight 每 S-tile 不变（只依赖 H-tile） | 未 trace |
| masked_causal_conv1d | attention | A2A3/A5 | mask 4 步流水：uint8 DMA→half Cast→T Cast→Broadcast+Mul（maskCastQueue 复用省 UB） | mask[B,S] 是 bool(uint8) 而 x 是 bf16/fp16 | vf.h:27 |
| masked_causal_conv1d_backward | attention | A2A3/A5 | weight 每 hTile 只 CopyIn 一次，S/B 内循环复用（weightQ_ 双缓冲但 hTile 内只 DeQue 一次） | weight 在 hTile 内不变，sTile 循环 N 次 | masked_causal_conv1d_backward.h:213-214 |
| mat_mul_v3 (MatMulV3) | nn-matmul | A5/A2A3 | L0C 双缓冲（dbL0c=2） | baseM*baseN*fp32*2 ≤ l0CSize（arch22=131072B, arch35=262144B） | aswt_tiling.cpp:203 |
| matmul_all_reduce_add_rms_norm | mc2 | A2A3/A5 | 细粒度 MTE2/MTE3/V/S 事件交错（SingleN 手写 event 链不依赖 TQue） | SingleN 分支（blockFactor==1） | 未 trace |
| matmul_allto_all | mc2 | A5/A2A3 | workspace 双缓冲（tempComputeOut/transOut；A2 MAX_BLOCK_COUNT=2 pingpong） | 所有 arch、所有模式 | arch35.h:69-70 / tiling_base.cpp:122 |
| mhc_post | mhc | A2A3/A5 | Double Buffer depth=2 全队列 | 所有 arch 所有分支（TQue<VECIN/VECOUT,DOUBLE_BUFFER_DEPTH=2>） | 未 trace |
| mhc_pre_sinkhorn_backward | mhc | A5 | MTE3_V/V_MTE2 ping-pong 流水掩盖（ping=1-ping 双 buffer + 多 flag） | arch35 base ComputeGradXVector | one_stage.h:353 |
| mixed_quant_sparse_flash_mla | attention | A2A3/A5 | CleanOutput 仅 needInit 时整块清零 attnOut（各 AIV 均分按 aivIdx 偏移 InitOutput，SyncAll 后进主循环） | needInit=1（mask 非全 0 或 sparse 模板） | csa_kernel.h:422-424 / csa_block_vector.h:1400-1415 |
| mla_prolog | attention | A2A3/A5 | L1A/L1B/L0A/L0B/L0C 五级 ping-pong 双缓冲 | service_matmul.h 全 matmul 路径 | service_matmul.h:617（flag id A_EVENT0/1 + (bufIter&1u)） |
| moe_distribute_combine_v2 | mc2 | A2A3 | Token 级 window-state 轮询流控（RDMA 异步到达，WaitDispatch 失败则 continue 重试） | A3 MTE LocalWindowCopy | v2.h:1370-1384 |
| moe_distribute_combine_v3 | mc2 | A2A3/A5 | UB 预算动态自适应 bufferNum 降级（totalBufferSize>ubSize 时 1 否则 2） | tiling UbUsedCal | v2_tiling.cpp:1658-1732 |
| moe_distribute_dispatch | mc2 | A2A3/A5 | 量化 buf 复用（dstExpIdTensor_/subExpIdTensor_ 复用 receiveDataCastFloatBuf_/smoothScalesBuf_） | CalTokenSendExpertCnt 量化模式 | 未 trace（h:404-407） |
| moe_distribute_dispatch_setup | mc2 | A5 | 通信中转 tmpTokenQueue_ double buffer（GM→UB→GM 掩盖，remain_ub_space/2 作 TQueBind DB） | arch35 CurRankComm 本卡数据搬运 | arch35.h:846 / :930-971 / :948-960 |
| moe_distribute_dispatch_setup | mc2 | A5 | 非量化 TQueBind xQueue_ 直通（无 V 计算） | key 1000 非量化分支 | arch35.h:476-482 |
| moe_finalize_routing_v2 | moe | A2A3/A5 | OptimizedCutH 网络规模特化（h=5120 切半对齐 512B，真 TQue depth=2 替代手工 Db） | membase h==5120 && FP32 && skip1&&bias && k%2==0 && dropPadMode==0 | membase.cpp:645 |
| moe_finalize_routing_v2 | moe | A2A3/A5 | ping-pong K 内两路并行（PARALLEL_NUM=2，4 EVENT_ID） | membase DB/DB_ALL_BIAS/CUTH_K2 等 K 循环 | fp_db.h:283-379 |
| moe_finalize_routing_v2 | moe | A5 | BF16→FP32 计算升精度（mix-precision key，TRIPLE_BUFFER_V2=3） | membase BF16 路径 | base.h:63-67 / membase.cpp:25 |
| moe_finalize_routing_v2_grad | moe | A5 | A5 双缓冲 + 二分折叠 reduce（BinaryAddVF，主+尾双段同时 load+Add+ReduceSum） | arch35 regbase，hidden>VL_FLOAT32_SIZE(64) | regbase.h:43-70 / regbase_not_cut_h.h:361-407 / tiling.cpp:608 |
| moe_finalize_routing_v2_grad | moe | A5 | A5 cut_h 三级 cache 折叠（level0/1/2，CACHE_BUFF_SIZE=256，MAX_CACHE_DEPTH=3） | arch35 regbase cut_h（key 20012/20022），H 极大需切多块 | regbase_cut_h.h:170-214 |
| moe_init_routing_v2_grad | moe | A2A3 | 二分树 K 路归约（binaryAddBufferNum 自适应：K>=128 用 64 槽满树） | arch22 dropless/active/posPad0 全 mode，topK 大于少量 buffer | base.h:131-145 / tiling.cpp:176 |
| moe_init_routing_v3 | moe | A5 | 动态 xCopyInQueueBufferNum(2~6) 按 UB 余量自适应 | A5 NoQuant DropLess/DropPad | 未 trace（arch35:1781-1841） |
| moe_token_permute_with_routing_map | moe | A2A3/A5 | 双 GM ping-pong workspace 归并排序（srcWsIndex 在 workspaceGms[0]/[1] 间翻转） | 非 pad 多核（key2/4）sort 阶段 | moe_sort_multi_core.h:228 |
| moe_token_unpermute_with_routing_map_grad | moe | A2A3/A5 | TQueBind 单 buffer 直通（probNone 路径 depth=1，DOUBLE_BUFFER 掩 MTE2/MTE3） | key=0/10 纯搬运无计算 | pad_false.h:36 / pad_true.h:37 |
| prompt_flash_attention | attention | A2A3 | GM pingpong DB（mm1ResGmDb） | A2A3 高阶 API mm1/mme | 未 trace |
| quant_batch_matmul_inplace_add (QBMMIA) | nn-matmul | A2A3/A5 | 四缓冲（four-buffer）L1 估计（MX CanOpenFourBufferByL1Estimate，stepK=2 估 4 缓冲 L1 占用 ≤ l1Size） | MX 四缓冲可装；否则回退两缓冲（nBufferNum=2） | 未 trace（mx:382） |
| quant_batch_matmul_v3 | nn-matmul | A5 | A5 MX L0C pingpong 双缓冲（950 L0C=256KB 容纳双缓冲） | A5 + IS_BLAZE + MX dtype + __NPU_ARCH__==3510 | apt_tiling_key.h:143-146 / :262 |
| quant_flash_attn | attention | A2A3/A5 | PRELOAD_N=2 三级任务预取（C1 C1 C1 C2 掩 bmm1→bmm2 跨核延迟） | FA 主循环 | kernel_mxfp8.h:376-424 / :590-615 |
| quant_flash_attn | attention | A2A3/A5 | L0C 缓冲自适应分桶（L0C/4 vs L0C/2） | block_cube_mxfp8 | block_cube_mxfp8.h:79-80 |
| quant_lightning_indexer | attention | A2A3/A5 | Cube 多级 L1/L0 pingpong + L1 复用 | Cube pipeline（两 arch） | 未 trace |
| quant_lightning_indexer | attention | A2A3 | ComputeWs 拆出独立 L0A/B slot 减少 L0 切换 | Cube arch22（actMBaseSize 沿 s1g 方向有多 L0 块） | 未 trace |
| quant_lightning_indexer | attention | A5/A2A3 | TopK 单 trunk vs 多 trunk 自适应（s2LoopNum==1 直采，>1 pingpong 多 trunk gather 合并） | Vec1 arch35（actS2 small）/ Vec arch22（尾块 validS2Len<BASE_TOPK） | 未 trace |
| quant_lightning_indexer_v2 | attention | A2A3 | Cube L1/L0 多级乒乓 + FIX→MTE1→M 反压流水（L0AB_BUF_NUM=4, L0C 双 buffer） | arch22 M=256 S2 切 128 内层 L0 循环 | 未 trace |
| quant_sparse_flash_mla | attention | A2A3/A5 | 4 拍 PRELOAD_NUM=3 软件流水（runInfo[taskId%4] + notLast/notLastTwo/notLastThreeLoop 错峰） | 四个 task 的 LoadQK/Bmm1/Vec1/Bmm2/Vec2 | 未 trace |
| recurrent_gated_delta_rule | attention | A2A3/A5 | input 一次性 Cast+scale 折叠到 UB（Muls 融 scale，减一次 UB 内 pass） | always | 未 trace |
| recurrent_gated_delta_rule | attention | A5 | arch35 QK/V 搬运交错（dvIdx==0&&bSeqIdx==0 才 CopyInQK/CopyInV） | A5，长 dv loop | 未 trace |
| rotary_position_embedding | posembedding | A5 | IsBBoardcast/IsBoardCast 编译期省 cos/sin 双缓冲（COS_DB_BUFFER=1） | arch35 ABA/BA(IsBBoardcast) / A/B(IsBoardCast) | a_and_b.h:58 |
| rotate_quant | nn-matmul | A2A3 | matmul 全字面量参数（baseM128/baseN256/baseK64, stepKa8/stepKb4, depthA116/depthB18, dbL0A/B=2） | A2A3，旋转 matmul 形状规则 | tiling.cpp:348-368 |
| scatter_pa_kv_cache | attention | A2A3 | fully-load 单 token 一次性入 UB | numHead*kHeadSize*sizeof + numHead*vHeadSize*sizeof ≤ ubSize | 未 trace（Membase DoNoCompressOpTiling:618-624） |
| scatter_pa_kv_cache | attention | A5 | A5 TQueBind VECIN/VECOUT 单 buffer depth=1（非双缓冲） | arch35 normal_fully_load/not_fully_load 全分支 | normal.h:50 |
| scatter_pa_kv_cache | attention | A5/A2A3 | A2A3 normal 双缓冲 BUFFER_NUM=2 + UB 均分 | arch35 normal_not_fully_load，rope KVReduceMean | normal_not_fully_load.h:190-196 |
| sparse_flash_attention | attention | A2A3 | L1 7-buffer pingpong（QP×4 + KV×3） | arch22 cube service 全场景 | service_cube_mla.h:14 |
| sparse_flash_attention | attention | A2A3 | N_BUFFER M 维流水（nBufferMBaseSize=256） | arch22 cube ComputeMm1/Mm2 全场景 | 未 trace |
| sparse_flash_attention_grad | attention | A5 | CV 双缓冲 Ping-Pong 软件流水（taskId%2 寻址） | 稳态多 task 在飞、Cube mm 与 Vector softmax-grad/gather/scatter 交替 | 未 trace |
| sparse_flash_attention_grad | attention | A2A3/A5 | mm345 重叠到下一轮 Cube（mm2 结果延后消费） | 稳态每轮都需 mm2/dS 依赖的 Q/K | 未 trace |
| sparse_flash_mla | attention | A2A3 | AIC/AIV 双 block + 7-buffer L1 流水 | A2A3 arch22 | swa_block_cube.h:73-79 |
| sparse_flash_mla | attention | A5 | 跨核 v0ResGmBuffers 3buf staging（Cube 写 v0Res→Vec 读，3buf 轮转） | A5 arch35 + CSA/ORI_SPARSE/ORI_CMP_SPARSE | csa_kernel.h:401-419 |
| sparse_flash_mla_grad | attention | A2A3/A5 | L1/L0 ping-pong 双缓冲 + 多 eventId 反向同步（7 L1 eventId + 4 L0A/B + 2 L0C） | always | matmul.h:34-44 |
| sparse_lightning_indexer_kl_loss_grad | attention | A5 | A5 Regbase UB/L1 双/三缓冲 + BufferManager（mm12ResBuf 3buffer） | A5 全程 | kernel_base.h:77-79 / :82-84 |
| sparse_lightning_indexer_kl_loss_grad | attention | A2A3/A5 | L1/L0A/L0B/L0C 全 pingpong + L1 3buf eventId 矩阵 | Cube 全程 | service_cube.h:264-293 |
| stem_oam_prep_varlen_q | attention | A2A3/A5 | ppNum 双缓冲掩 MTE2 搬运延迟（三 TQue depth=2） | TQue Alloc/EnQue/DeQue/FreeTensor 配合 depth=2 在 ProcessOneBlock 内自动滚动 | 未 trace |
| transpose_quant_batch_mat_mul | nn-matmul | A2A3/A5 | L1 深度/K 步错峰（depthA1=stepKa*DB_SIZE，stepKa 限 ≤4 防 issue queue 阻塞） | MXFP8/HIFP8 自有 CalL1Tiling；FP8 复用 MatMulV3TilingHelper::CalL1Tiling | asw_tiling.cpp:86-128 / :117-120 |

（70 算子 / 97 条 manifestations，全列。）

## shape 驱动选择

buffer 深度不是开关而是预算问题：给定 tile 字节预算 + L1/UB 容量，能开几份 buffer 是算出来的。

**L0C 双缓冲门槛（grouped_matmul_activation_quant / mat_mul_v3）**：`dbL0C = (baseM * baseN * sizeof(fp32) * 2 ≤ L0C_SIZE)`。basic_api_tiling.cpp:1349-1350（gmm）/ aswt_tiling.cpp:203/274（matmul_v3）计算式恒定。MX 场景 baseM*baseN 通常 128×128=16K 元素 → 16K×4×2=128KB ≤ 256KB 开双缓冲；若 baseN 抬到 256 → 256×256×4×2=512KB > 256KB 退单缓冲避免溢出。mat_mul_v3 阈值 arch22=131072B（128KB）/arch35=262144B（256KB），同式 baseM*baseN*4*2 ≤ l0CSize。

**L1 7-buffer 极限（sparse_flash_attention arch22）**：service_cube_mla.h:14 头注释 + :303-318 实证 `bufQPL1 = L1_BLOCK_SIZE * 4`、`bufKVL1 = L1_BLOCK_SIZE * 3`，QP 4 块（Q+rope pingpong）+ KV 3 块。KV 用 3 块是因为 S2 内层循环更长，需更深缓冲掩盖；QP 4 块已是 910B 1MB L1 极限（L1_BLOCK_SIZE≈72KB，4×72=288KB QP + 3×72=216KB KV ≈ 504KB < 1MB）。再增会 OOM。

**L1 交错布局（dual_level_quant_batch_matmul）**：cube_compute.h:86-92 硬编码交错 `B_P0(64KB)|A_SCALE_P0(32KB)|B_SCALE_P0(32KB)|A_P0(128KB)|A_P1(128KB)|B_SCALE_P1(32KB)|A_SCALE_P1(32KB)|B_P1(64KB)`，双缓冲 pingpong。level1ScaleKL1Size=4096（block.h:92）一次载入 128 个 MX group 的 scale。布局 offset 硬编码不能动态调，baseM/baseN/baseK 改动须保证不越界固定区域。

**PRE_LAUNCH=2 vs 3（block_sparse_attention）**：A2A3 固定 PRE_LAUNCH=2（kernel_regular_arch22.h:593 `preKVNum`），A5 P 需要 3 buf（display 引 tiling:1075-1092）。阈值是尾部空泡 vs 掩盖能力的折中：PRE_LAUNCH=N 让 MM1 预跑 N tile 才启 MM2，每增 1 都加 N-1 拍尾部空泡 + 1 份 cross-core buffer。当前固定 2 是经验值，非算出。

**UB 缩 B vs 缩 S（masked_causal_conv1d A5）**：UB 装不下 B+S 时先缩 B 保 S 连续，因 prefix 复用依赖 S 流水连续；先缩 S 会破坏 prefix 复用 + mask 也要重切。这是语义约束驱动的选择，非纯容量计算。

**fully-load 判定（scatter_pa_kv_cache）**：`numHead*kHeadSize*sizeof + numHead*vHeadSize*sizeof ≤ ubSize` 时单 token 一次性入 UB，省 head 维多轮 GM 往返；大 headSize/numHead 时强制走 not_fully_load 多 loop，反而劣化。判定在 Membase DoNoCompressOpTiling:618-624 canLoad。

**UB 预算动态自适应降级（moe_distribute_combine_v3）**：v2_tiling.cpp:1658-1732 UbUsedCal 算 totalBufferSize>ubSize 时 bufferNum=1（BUFFER_SINGLE）否则 2（BUFFER_NUM）。H 大时自动单缓冲避免溢出，H 小时双缓冲藏延迟；但 H 中等（刚好压线）会性能断崖，阈值隐式无显式 tiling 字段暴露。

**动态 xCopyInQueueBufferNum 2~6（moe_init_routing_v3）**：A5 NoQuant DropLess/DropPad 按 UB 余量自适应（arch35:1781-1841 SetPerLoopParams4NoQuant*）；MXFP8/FP8/HIF8 量化路径固定 DOUBLE_BUFFER（arch35:1926）。

**GM 读带宽对齐 depth（grouped_matmul_activation_quant）**：basic_api_tiling.cpp:167-180 GetDepthWithHighBW 把 depth 对齐到满足 64KB（MTE2_MIN_LOAD_SIZE_V120）单次 GM 读的最小 2 的幂，不强制填满 L1——减 MTE2 头开销同时保证带宽；scaleFactor 同理受 64KB/单 scale 字节 上限。K 极小（<baseK）时 depth 退化为 ceil(K/baseK)*2，pow2 对齐可能放大浪费。

**depthA1=stepKa*DB_SIZE 错峰（transpose_quant_batch_mat_mul / rotate_quant / ai_infra_matmul）**：asw_tiling.cpp:86-128 stepKa 限 ≤4 防 issue queue 阻塞（:191-192），GetDepthA1B1 用 BASIC_BLOCK_SIZE_512/256 对齐 2 的幂递增找最大 depthScale；MXFP8 额外 CalScaleFactors 把 scale 与 A/B 在 L1 内协同分 depth。ai_infra_matmul OptimizeBasicKernelStepK（base_tiling.cpp:720-793）把 stepKa 8→4 错峰，仅 24 核 + baseM*baseN==32768 + baseK==64 + fp16/bf16 + 大 shape 对齐才触发，非 24 核 / 非 fp16-bf16 / shape 不在 4 个经验区间不触发（OP_LOGI Doesn't fit）。rotate_quant tiling.cpp:348-368 直接字面量写死（baseM128/baseN256/baseK64, stepKa8/stepKb4, depthA116/depthB18, dbL0A/B=2），因这些参数与 shape 无关。

## 实现变体对比（A2A3 vs A5 / 算子间本质区别）

### A2A3 vs A5：单核多引擎 vs Cube/Vector 分核

- **A2A3（arch22）**：单核内 Cube+Vector 共享 UB，靠 TQue depth/N BUFFER_NUM 做 pingpong。scatter_pa_kv_cache normal.h:50 用 `BUFFER_NUM(=2)` 双缓冲；sparse_flash_attention service_cube_mla.h:14/303-318 手写 7-buffer L1（QP×4+KV×3）+ L0A/L0B/L0C 各 2。
- **A5（arch35）**：MIX_AIC_1_2 下 AIC（cube）与 AIV（vector）物理分核，靠 workspace GM + CrossCore flag（mode-2/mode-4）做跨核 pingpong。dbWorkspaceRatio=2 切 workspace 两份（compressor、kv_quant_sparse_flash_attention kernel_mla.h:572-602 `aiCoreIdx*dbWorkspaceRatio*baseSize`）。A5 同核内 TQueBind 模板 depth 常写 1（gather_pa_kv_cache arch35_nd.h:68 `TQueBind<VECIN,VECOUT,1>`），靠 InitBuffer 第二参 DOUBLE_BUFFER 控实际 buffer 数，且 A5 MTE2/MTE3 引擎吞吐高，单 buffer 已够掩盖搬运，省 UB 容更大 token。

### scatter_pa_kv_cache 的架构反向（关键）

scatter_pa_kv_cache 是跨架构 buffer 策略反转的典型：**A2A3 用 BUFFER_NUM=2 双缓冲 + UB 均分，A5 改单 buffer depth=1**。原因：A2A3 单核 CopyIn/CopyOut 串行，需双缓冲掩盖；A5 MTE2/MTE3 并发能力强，单 buffer 已够，省下的 UB 装更多 token/head。跨架构迁移不能照搬 buffer 数。

### L1 作 cube↔vec 共享桥梁（ai_infra_kv_quant_sparse_flash_attention A5 独有）

A5 Regbase 范式下 vec dequant 后 KV 写 L1（outputL1），cube 从 L1 取右矩阵，避免经 GM 绕行；3 缓冲 FORWARD 同步隐藏延迟（BuffersPolicy3buff<L1,CROSS_CORE_SYNC_FORWARD>，service_vector_mla.h:744 CopyOutKvUb2L1）。**A2A3 无此能力**（不同架构范式，不可迁移），故 ai_infra_kv_quant_sparse_flash_attention A2A3 走 workspace 五段双缓冲（kernel_mla.h:572-602）+ topK 离散聚合 buf（tiling.cpp:535）的 GM 中转方案。

### 跨核流水两类握手

- **mode-2 双向 flag（compressor A5 / block_sparse_attention）**：CrossCoreSetFlag/WaitFlag mode-2 是 per-AICore（AIC↔AIV core 内）语义不是跨核全局，需 AIC-AIV 1:2 配对 + 全核 BATCH_MODE 启动。cubeDbIdx%c1v1DbIdx 轮转。
- **mode-4 双 slot（moe_finalize_routing_v2 fp_db.h:283-379 PARALLEL_NUM=2 / transpose_quant_batch_mat_mul asw_kernel_advanced.h:115-126 AIC_SYNC_AIV_MODE=4）**：loop%2 双 slot 掩盖 K 循环内两路 expandedX+bias 搬运，4 EVENT_ID 配对。loop%2 slot 错配会读写到对侧 buffer。

### attention 类的 PRE_LAUNCH vs GMM 类的双发射 prefetch

- **attention PRE_LAUNCH=2/3**：跨核，Cube MM1 预跑 N tile 才启动 MM2，掩盖 QK→Softmax→PV 全链（block_sparse_attention、flash_attn、quant_flash_attn PRELOAD_N=2 kernel_mxfp8.h:376-424、quant_sparse_flash_mla 4 拍 PRELOAD_NUM=3）。
- **GMM 双发射 prefetch（grouped_matmul_add）**：核内，computeOp.MmCompute 先于 MmComputePrepare 发射，cube IterateAll 与下一 tile 的 SetTensorA/B/SingleShape 并行，掩盖 L1→L0 搬运 + GM 读 weight。本质都是预取，但一个跨核一个核内。

### MC2 通信类的 token 级流控 vs buffer 轮转

MC2 类（moe_distribute_combine_v2/v3、engram_fetch、moe_distribute_dispatch_setup）呈现两种独特变体：
- **token 级 window-state 轮询（moe_distribute_combine_v2）**：v2.h:1370-1384 RDMA 异步到达，WaitDispatch 失败则 continue 下轮重试，天然掩盖 AlltoAll 延迟且无需复杂同步。
- **GM→UB→GM ping-pong（engram_fetch_grad / engram_fetch TRAIN）**：arch35.h:350-353 pingBuf_/pongBuf_ 各 32KB（TILE_BYTES）按 tileIdx%2 切，ppEvtMte2ToMte3_[2]/ppEvtMte3ToMte2_[2] 双 eventId 在 Init 一次 Fetch 固定分配（合规 AC-038），MTE2(GM→UB) 与 MTE3(UB→GM) 引擎并行。

### MoE reduce 类的多级 cache 折叠（A5 独有）

moe_finalize_routing_v2_grad A5 cut_h 三级 cache（regbase_cut_h.h:170-214，CACHE_BUFF_SIZE=256，MAX_CACHE_DEPTH=3）：每算完一段 reduce 结果存 binaryAddCache[level0+cacheIdx%256]，满 256→CacheReduceSum 折叠到 level1，level1 满 256→折叠到 level2，突破单 reduce 上限支持任意大 H。CacheReduceSum 一次 load 4 段 Add+ReduceSum 最大化向量利用率。配合 BinaryAddVF 二分树折叠（regbase.h:43-70，主+尾双段同时 load+Add+ReduceSum）。A2A3 moe_init_routing_v2_grad 用对应二分树 K 路归约（base.h:131-145，K>=128 用 64 槽满树 exp=6，K<128 用 2^(floor(log2 K)-1)），baseStride=2 偶奇交错预取进一步隐藏 MTE2 延迟。

## 收益

定量收益主要在 attention 类（搬运/计算比高）：

- **block_sparse_attention PRE_LAUNCH=2**：稳态下 QK→Softmax→PV→RescaleO 四段重叠，隐藏 GM→L1 搬运与 softmax 计算；A2A3 L1 7-buffer 让 MTE2→MTE1→MMAD 三级流水无 stall（sparse_flash_attention service_cube_mla.h:14 头注释 "use 7 buffer for matmul l1, better pipeline"）。
- **compressor L1/L0 全链 DB**：arch35 wBufL1×2 + L0A/L0B×2 + L0C×4（L0C=256KB 更大可 4 buf），MTE2<>MTE1<>MMAD<>Fixpipe 全链双缓冲（compressor_kernel.h:359-381）。
- **grouped_matmul_swiglu_quant_v2 Workspace 双 buffer**：大 M（m > mLimit*2）时第 n 次 mid(cube) 与第 n-1 次 post(vector) 时间重叠，掩盖 vector swiglu/quant 开销。
- **masked_causal_conv1d_backward weight 复用**：weight 搬运次数 = hLoopCnt（通常 1），远小于 S*B 循环次数。
- **scatter_pa_kv_cache fully-load**：省掉 token 内 head 维多轮 GM 往返，每 token 1 次 CopyIn + 1 次 CopyOut。
- **grouped_matmul Static tiling**：省 host→device tiling 传递 + 让 L0A/L0B double buffer（depthA1=B1=8, stepKa=Kb=4, dbL0A=B=2）编译期确定，减 mm.Init 开销。
- **ai_infra_kv_quant_sparse_flash_attention L1 共享桥梁**：A5 vec dequant→L1→cube 直取，免 GM 绕行。
- **quant_sparse_flash_mla 4 拍软件流水**：PRELOAD_NUM=3，Cube 与 Vector 多 task 重叠掩盖 GM 访存延迟；l1K/l1Q 三缓冲错峰 MTE1↔MTE2。
- **moe_finalize_routing_v2_grad 三级 cache**：突破单 reduce 上限支持任意大 H，CacheReduceSum 一次 load 4 段最大化向量利用率。

代价：depth=N 占 N 倍 L1/UB；fill/drain 各 N-1 拍空泡；跨核 flag 协议复杂度（每条 flag 漏 Set/Wait 即 hang）；MC2 类通信中转 double buffer 在 UB 紧张时循环同步开销占比上升。

## 负优化条件

1. **loop 次数 < 2 / 单 tile**：单 tile 无 fill/drain 之外的收益，多占内存无益。compressor `loopTimes==1` 双缓冲无收益但无害；scatter_pa_kv_cache not_fully_load 多 loop 引入额外 MTE2_MTE3 sync 反而劣化；allto_allv_quant_grouped_mat_mul permute tileNum==0 或单 tile 无重叠收益（a2av_permute_engine.h:59-60）；engram_fetch_grad len<=TILE_BYTES(32KB) 单 tile 无 fill/drain 收益但多占 32KB UB（无害）；grouped_matmul_finalize_routing L1opt 因 A 已驻 L1 改 depthA1=1（只 B 侧 DB）——已知驻留就不必再 pingpong。
2. **tile 字节超 buffer 容量**：grouped_matmul_activation_quant baseM*baseN*4*2 > 256KB 时 dbL0c 强制退 1（InitCommonL1TilingFields 条件）；mat_mul_v3 baseM*baseN 过大超 L0C→dbL0c=1（aswt_tiling.cpp:203/274）。盲目升 buffer 会 OOM。
3. **小 M 单 split（grouped_matmul_swiglu_quant_v2）**：只增加 SyncAll 开销无并行收益。
4. **L1 7-buffer 已极限再增 OOM（sparse_flash_attention）**：QP 4 块 + KV 3 块已满 910B 1MB L1。
5. **A2A3→A5 照搬 buffer 数（scatter_pa_kv_cache）**：A2A3 双缓冲策略在 A5 反成累赘（A5 单 buffer 已够 + 省 UB 装更大 token）。
6. **PRE_LAUNCH 过大（block_sparse_attention）**：MM2 启动过晚致尾部空泡放大，且需更多 cross-core buffer。
7. **mla_prolog FP8+MXFP8 scale 误开 DB**：scale 不做双缓冲（SCALE_EVENT），误开 DB 会被覆盖致精度错（AicProcess:866-878 注释须等 scale 用完才 mmQn）。
8. **time-recursive 递推误开双缓冲（ai_infra_recurrent_gated_delta_rule）**：S_t 依赖 S_{t-1}，BUFFER_NUM=2 会读到上一 token 未更新完的 stateInUb→精度错。本算子天然不适合双缓冲，勿改。
9. **moe_finalize_routing_v2 BF16 triple buffer 挤压 UB**：BF16 triple buffer（TRIPLE_BUFFER_V2=3）使 UB 占用 3x，可能迫使更细切分反而降速。
10. **StaticTiling shape 高度变化**：grouped_matmul static api 的 stepM/stepN/depthA1 固定，shape 高度变化时 tail 比例过大（StaticTilingProcess 准入条件未逐行核，未 trace）。
11. **moe_distribute_combine_v3 H 中等压线断崖**：降级到单缓冲后流水掩盖消失，H 中等（刚好压线）场景性能断崖；阈值隐式无显式 tiling 字段暴露，profiling 时不易察觉是 buffer 降级致性能差。
12. **dual_level_quant L1 硬编码 offset**：L1 布局硬编码 offset 不能动态调；scaleKL1Size 超 4096 会撑爆 A_SCALE/B_SCALE 32KB 区。
13. **rotary_position_embedding 误用 broadcast 双缓冲**：广播模式 cos/sin 仅 1 份（COS_DB_BUFFER=1 省 UB），若误按非广播开 DOUBLE_BUFFER 浪费 UB。

## debug 失效模式（related_negopt AC-0xx）

### AC-038 FetchEventID 内层循环复用 / event id 状态残留（最高频）

ping-pong 依赖固定 event-id 取模轮转。把 `FetchEventID` 挪进内层循环，或同一 id 跨语义复用，会 WAIT-on-UNSET / 状态残留致 hang/timeout。

- **dense_lightning_indexer_softmax_lse**：用固定 EVENT_ID2/3/5 + idx%NUM 取模规避，**禁止内层循环 FetchEventID**（service_cube.h:44-54 注释明示）。
- **masked_causal_conv1d / masked_causal_conv1d_backward**：Process masked_causal_conv1d.h:477；SetWaitFlag<S_MTE2> 在 hTile 内层循环（masked_causal_conv1d_backward.h:212）。
- **compressor / quant_compressor**：L0C 4 份 buf 对应 4 个独立 EVENT_ID，l0cBufId 复合索引（block_cube_full_load.h:95-112），AllocEventID/FreeEventID 在 kernel 始末预置/收尾全 flag 是正确范式。
- **dual_level_quant_batch_matmul**：flag id 均静态 constexpr（cube_compute.h:75-79 EVENT_MTE1_MTE2_ID=2/SCALE=4/M_MTE1_ID=3; vec_compute.h:84-88 V_MTE2_X1=3/X2=0/MTE3_V=0），在 K loop 内按 %level1ScaleKL1Size/%level0ScaleKUbSize 条件 Set/Wait，无 FetchEventID 动态分配故不触发；但改 K loop 边界时须保证条件 Set/Wait 数量配对。
- **engram_fetch / engram_fetch_grad**：DEFAULT relayQue TQueBind 双缓冲 tile 循环（engram_fetch_arch35.h:374-385）+ TRAIN ping-pong event 对 LocalCopySlice tileIdx 循环（engram_fetch_train_arch35.h:1063-1090）。eventId 在 Init 一次 Fetch（arch35.h:350-353）固定分配，合规 AC-038 正向范式。
- **mhc_pre_sinkhorn_backward**：V 侧多 flag（MTE3_V/V_MTE3/V_MTE2/MTE3_MTE2）在 n_ 内层循环 ping-pong，eventIdVToMte3XCast 固定 Alloc 一次（:277）在 Process 末 Release（:1075）。
- **moe_finalize_routing_v2**：membase DB 路径在 K 内循环用固定 EVENT_ID0-3 反复 Set/Wait（fp_db.h:283-379），状态机闭合依赖每轮 V_S→S_MTE2→MTE2_V 完整消费。
- **moe_distribute_combine_v2**：A2 fullmesh 在 expert/token 双层循环里反复 Set/Wait<MTE3_MTE2> EVENT_ID0/1 并 eventId^=1（a2.h:348-371），函数末尾双 WaitFlag<MTE3_MTE2>(EVENT_ID0/1)（:370-371）是必须的状态收尾，删除即 hang。
- **moe_token_unpermute_with_routing_map_grad**：key=1/101 prob_not_none_drop_pad_false 用 8 个 hardcoded event id(0-7)（prob_not_none_drop_pad_false.h:65-69），Process 末尾必须 WaitFlag 全部 8 个收尾（:346-353）保证状态闭合，本算子已用固定 id 非 Fetch 缓解。
- **inplace_matmul_all_reduce_add_rms_norm**：single_n 在 ProcessFp16 内 FetchEventID 多次（MTE2_V/V_MTE2/V_MTE3/MTE3_V/V_S/S_V）。单次 Process 不在长循环内所以安全，但改造成多行循环须注意。
- **stem_oam_prep_varlen_q**：Pipe.AllocEventID<MTE2_S> 两个 event 全局固定。
- **ai_infra_recurrent_gated_delta_rule**：CopyInQKV 的 hasGamaK_ 路径 FetchEventID(HardEvent::V_MTE2) 一次且同次内 Set+Wait 立即闭合（arch22:194-196），状态机闭合干净；但 CopyInQKV 在 head_i+batch 循环内被调用 Nv*B 次，大 Nv/大 B 下累积 FetchEventID 调用，debug hang 优先查此点 event id 池耗尽。正解：event id 提到 kernel 始末 AllocEventID 一次、循环内用固定常量 id。
- **allto_all_all_gather_batch_mat_mul**：TransposeBeforeBMMShardC(h:865-873)/ShardH(shard_h.h:761-769)/TransposeAfterBMM(h:988-992) 内 while(curDataOffset<endDataOffset) 循环每轮 FetchEventID。
- **规避**：固定分配 event-id 常量 + bufIter%N 取模，AllocEventID 一次预置、FreeEventID 一次收尾，禁止 loop 内 Fetch。

### AC-016 MIX AIC/AIV coreIdx / CrossCore flag 配对

跨核 ping-pong 协议下，业务 coreIdx 必须 `GetBlockIdx()/GetSubBlockNum()` 折算，不能裸用 GetBlockIdx。1C2V 下 AIV0/AIV1 都须参与 CrossCore flag 协议，tail/early-return 分支须同数量 Set/Wait，SyncAll block 计数须匹配物理 AIV=usedCoreNum*2。

- **compressor / quant_compressor**（quant_compressor.cpp:39 KERNEL_TYPE_MIX_AIC_1_2，kernel.h:120-124 AIV GetBlockIdx()/2 折算）：tail 分支（EMPTY_X/无效 batch）必须仍走 flag 协议否则消费者 WaitFlag 永等；末端 CrossCoreWaitFlag（kernel.h:462 对 dbWorkspaceRatio 全 slot wait）。
- **grouped_matmul_finalize_routing / grouped_matmul_swiglu_quant_v2 / grouped_matmul_activation_quant**：ResplitController.Process 已用 cubeBlockIdx>>1(AIV) 折算（swiglu_quant_v2:119-121），VCV basic block 内 SetAicToAiv/SetAivToAic + WaitFlag 严格成对。改造 AIC↔AIV flag 序列时必须逐分支（tail/首 cvLoopIdx=0）核对 Set/Wait 配对。
- **quant_lightning_indexer**：flag id 撞号或 AIV1 早 return 不参与协议 → AIC 永远等不到 release hang；loop%2 slot 错配读写到对侧 buffer。
- **ai_infra_sparse_flash_attention_pioneer / kv_quant_sparse_flash_attention / sparse_flash_mla**：MIX_AIC_1_2，V_TEMPLATE 多次跨核握手；arch32 全程 CrossCoreSetFlag/WaitFlag mode2，V_TEMPLATE 4×flag 头尾配对（kernel_mla.h:1277-1280/1344-1348）。
- **transpose_quant_batch_mat_mul**：asw_kernel_advanced.h:115-126 NotifyCube/WaitForVector/NotifyVector/WaitForCube 用 AIC_SYNC_AIV_MODE=4 + flag 6/8 + FLAG_ID_MAX=16 偏移。AIV 用裸 GetBlockIdx 不折算 coreIdx（Init:181 已用 GetTaskRation 除法，正确）。
- **dual_level_quant_batch_matmul**：controller.h:52-55 已正确折算（if ASCEND_IS_AIV: blockIdx=blockIdx/GetTaskRation()），双 lane flag 用 AIV_TO_AIC_ID=2/AIC_TO_AIV_ID=3 + AIV_SYNC_FLAG_DIST=16 偏移避撞。风险点：tail/early-return（block.h:81 singleCoreM/N==0 continue）若跳过 SetAivToAic 会让对端 WaitFlag 永等。
- **mhc_pre_sinkhorn_backward**：全程 KERNEL_TYPE_MIX_AIC_1_2，V 侧算完落 WS 后 CrossCoreSetFlag<0x2,PIPE_MTE3>，AIC CrossCoreWaitFlag<0x2> 才进 mm1/mm2。flag tag(0x2/0x5/0x6) 与 pipe 类型必须 AIV/AIV 两侧精确匹配，ping=(ping+1)%10 用 10 槽循环防 flag 复用污染。
- **规避**：所有分支（含 tail/empty）严格 Set/Wait 配对，blockDim 维持 AIC-AIV 1:2，host SetScheduleMode(BATCH_MODE) 全核同启。

### AC-005 GM→UB→GM 连续搬运缺 fence（首拍错位）

GM→UB→GM 等有数据依赖的连续搬运之间缺 MTE2_MTE3/MTE3_MTE2/FIX_MTE2 fence，致首拍错位（慢一拍/首元素 0）。

- **prompt_flash_attention**：GM pingpong DB（mm1ResGmDb）SetFlag/WaitFlag 错位致首拍错位；arch22 用 bmm1ResGmDb pingpong（x910.h:466 mm.IterateAll<false>(bmm1ResGmDb)）。
- **compressor**：cube→vec workspace handoff（mm1KvResGm/scoreResGm Vec1InputKvGm 复用 mm1 偏移）。
- **sparse_flash_attention_grad / sparse_flash_mla / kv_quant_sparse_flash_attention / quant_sparse_flash_mla / mixed_quant_sparse_flash_mla / ai_infra_sparse_flash_attention_pioneer**：GM→UB→GM 转发路径（kvMerge、lse combine、cache load-back、v0ResGm workspace、V0 MergeKv）。
- **flash_attention_score_grad**：FAG 类共享，Pre→Base→Post 三阶段经 workspace 交接正是此结构。
- **规避**：连续 GM→UB→GM 必须显式 SetFlag/WaitFlag<MTE2_MTE3> 等 fence，勿用 PipeBarrier<PIPE_ALL> 替代。

### AC-028 TBuf GM→UB 后立即 Vector 消费需 MTE2_V 事件

GM→UB 搬入后立即 Vector 消费（Cast/Duplicate/Broadcast）须 MTE2_V 同步，否则 Vector 读到未就绪数据。

- **masked_causal_conv1d / masked_causal_conv1d_backward**：mask 路径 DataCopyPad→Cast→Broadcast→Mul（masked_causal_conv1d_backward.h:543-435）；循环复用同一 raw buf 须改 VECIN TQue depth=2。
- **gather_pa_kv_cache**：GM→UB 后立即 Duplicate(Vector) 需 MTE3_V/V_MTE3（arch35 ND/NZ 全路径）。
- **scatter_pa_kv_cache**：all arch35 branches（rope/omni/alibi ReduceMeanKey/Value）。
- **moe_finalize_routing_v2**：membase FpDb/FpCuthK2Optimized 用 raw TBuf Db0/Db1 装 expandedPermutedRows/bias（fp_db.h:52-55），Compute 内 DataCopyPad 后立即 Mul/Add 消费，已用 SetFlag<HardEvent::MTE2_V>（fp_db.h:359,372）规避。
- **moe_finalize_routing_v2_grad**：base.h:191 WaitMte2ToVec 显式建 MTE2_V 依赖（ComputeWithBias/Out 内 DataCopyPad(expandedX)后）；arch35 regbase path 用 TQue EnQue/DeQue 自动建依赖，故 arch35 不需手动 MTE2_V。
- **stem_oam_prep_varlen_q**：AccumulateBlock 用 raw TBuf scaleBulkBuf。
- **ai_infra_recurrent_gated_delta_rule**：arch22 CopyInQKV 的 hasGamaK_ 路径先 Duplicate<float>(gamaKLocal,0,...)(V 写预清零)→FetchEventID(V_MTE2)+SetFlag/WaitFlag(V_MTE2)→DataCopyPad(gamaKLocal,...)(MTE2 覆写)→Exp(Cast)，V→MTE2 反向合同，当前代码已正确补 HardEvent::V_MTE2（:194-196），勿删。
- **rotary_position_embedding**：FullLoadXD xBufFp32/cosBufFp32/sinBufFp32 是 TBuf<VECCALC> 而非 TQue，cos/sin DataCopy 后立即 BroadcastMul 用 Vector 消费，缺 MTE2_V 读到旧值/0。
- **moe_distribute_combine_v2/v3**：A3/A5 MTE 各处 DataCopyPad(mask/scale/expertIds/gamma)后紧跟 Vector(Cast/Mul/Add) 必须有 SyncFunc<MTE2_V>。
- **规避**：raw TBuf GM→UB→Vector 用 SetFlag/WaitFlag<MTE2_V>；循环复用 raw TBuf 跨迭代覆写须改 VECIN TQue depth=2 让生命周期强制 MTE2↔V 排序。

### AC-012 multi_task_pipeline_drain（MTE3 异步写回期复用 UB/TBuf）

MTE3 异步写回后若复用 UB/TBuf 需 MTE3_V 反向依赖；多 task 边界用 PipeBarrier<PIPE_ALL>()。

- **quant_flash_attn**（PRELOAD_N=2 多 task，ExecuteTask 跨轮复用 taskRunInfo UB）：task UB 复用前未 drain GM → 慢一拍污染。
- **quant_lightning_indexer**：Vec1 显式 SetFlag<V_MTE3>/WaitFlag<V_MTE3>（arch22:696 / arch35:411-412/422）即遵守此合同。
- **common (attention)**：arch22 fia_block_vec_nonquant ProcessVec1SingleBuf 内层 mSplit loop、FD combine 复用 softmaxMax/Sum Ub。
- **kv_quant_sparse_flash_attention**：arch35 ProcessVec0 多 task UB 复用，kvDequantOutQue DeQue 后复用须补 PipeBarrier<PIPE_ALL>，否则 0.26%~0.70% 稀疏 mismatch。
- **quant_sparse_flash_mla**：pingpong UB 复用 stage0InBuf/stage0OutBuf pingPongV0^=1（csa_block_vector.h:571），mte3ToVV0Id/vToMte3V0Id 配对。
- **grouped_matmul_add**：MmCompute（grouped_matmul_add.cpp:347-365）用 DataCopyPad + SetAtomicAdd + SetAtomicNone 把 workspace tile scatter-add 回 yGm，多 group 边界若出现稀疏 mismatch 应按此 pattern 复查。
- **ai_infra_matmul**：NeedSolveFixBound ALIGNOUT/UNALIGNOUT 分支 C 先写 workspace 再 DataCopyPad 回 GM，多 tile 复用 workspace UB 需 drain；CvpBase 分支 AIV/Cube 共享 workspace slot 同理。
- **allto_all_all_gather_batch_mat_mul**：transposeTmp/xTmp 单 TBuf 复用（h:237），while 循环内 DataCopyPad 复用同 buffer；跨 task（tpipe Reset 重切）边界若 MTE3 未排空，下一 task InitTpipe 覆盖 buffer。
- **moe_distribute_combine_v2 A3**：token 循环每轮复用 tokenBuf_/rowTmpFloatBuf_/sumFloatBuf_（v2.h:1340-1342），MTE3 回写 GM 异步，下一 token 必须等 V_MTE3 完成才能复用 buf。
- **stem_oam_prep_varlen_q**：multi-task loop，tasksPerCore 可>1，UB/TQue 跨 task 复用。
- **dual_level_quant_batch_matmul**：cFp32Ub 双 slot 复用（cFp32BufId），vec_compute.h:374-383 SetMte3ToV/WaitMte3ToV 配对；Init 预 SetFlag（cube_compute.h:122-129 for DOUBLE_BUFFER_NUM 预置 MTE1_MTE2/M_MTE1 flag）是 ping-pong 启动惯例，drain 时 EndSync 全部 WaitFlag。

### AC-049 vector_preclear_mte2_same_ub_race（同 UB 上 V 预清零与 MTE2 搬入 writer race）

同 UB 上 Vector 预清零（Duplicate 填零）与 MTE2 搬入并发写竞争。

- **masked_causal_conv1d**：CopyIn（masked_causal_conv1d.h:310/317）。
- **recurrent_gated_delta_rule / ai_infra_recurrent_gated_delta_rule**：arch22 CopyInQKV gamaK path（recurrent_gated_delta_rule.h:198-206）。
- **quant_flash_attn**：vecFaBlock.ClearOutput/ProcessVec1 UB 复用。
- **fused_causal_conv1d**：BH numComputed==0 zero-init；BSH allZeroConv/Duplicate path。
- **moe_distribute_combine_v3**：A5 MXFP8 量化前 Duplicate(singleByteTok,QUANT_PADDING_VALUE,...)（a5_mte.h:833,916）显式预填 0 防脏数据。
- **moe_finalize_routing_v2_grad**：drop_pad_mode=1 InitOutput 与 SyncAll 负优化陷阱——SyncAll 必须在 InitOutput 后、Process 前，删掉会触发多核 prologue 与 scatter 写竞争。
- **rotate_quant**：AllocateLocalBuffers 后若误加 Duplicate 清零再 DataCopyPad 同 UB → 首个 task 正确后续 task 稀疏零值。修法是删冗余 Duplicate（DataCopyPadExtParams 已配 padding）。

### AC-037 scalar_setvalue_cross_pipeline_sync（标量 GetValue/SetValue 跨 PIPE）

标量 GetValue（GM/UB）跨 MTE2/MTE3/V 流水消费需 S_MTE3/MTE2_S/S_V 同步。

- **inplace_matmul_all_reduce_add_rms_norm**：single_n.h:123-129 用 V_S 把 reduce 结果 GetValue 到 scalar，再 S_V 广播 Muls。
- **matmul_all_reduce_add_rms_norm**：add_rms_norm.h:192 / split_d.h:250 / single_n.h:126 sqx.GetValue(0) 取 rstd 标量再 Muls 广播，RMS 固有串行点不可消除。
- **moe_distribute_combine_v2 / moe_distribute_combine_v3**：A3 MTE LocalWindowCopy SetValue 写 statePos 后 MTE3 DataCopyPad 写 GM；combine 全程 flag 状态机高度依赖 Scalar↔MTE/Vector 同步，少一个 HardEvent 即 stale flag。
- **engram_fetch TRAIN**：大量 scalar GetValue 读 GM counter/flag + SetValue 写 statusBuf，每处后接 S_MTE3 或 MTE2_S SyncFunc 正向闭合。
- **ai_infra_recurrent_gated_delta_rule**：最内层 seq_i 循环高频 GetValue（ssmStateIndicesGm_.GetValue(seq_i) GM 标量读→MTE3 域、gamaInUb.GetValue/betaInUb.GetValue UB 标量读→V 域），随后喂给 Compute 的 Muls。
- **lightning_indexer_v2**：arch22 ProcessVec LD param write（vec1ParamGm）/ arch35 ProcessTopK paramBuf。
- **moe_token_unpermute_with_routing_map_grad**：大量 GM scalar GetValue（sortedTwiceIndexGm/Indices.GetValue、probGm.GetValue、routingMap.GetValue），pad_false/pad_true Process 在 GetValue 后都接 SToMTE2Sync/MTE3ToSSync 建依赖。
- **moe_finalize_routing_v2_grad**：base.h:224-226 expertIdx_/expandedRowIdx_/scale_ = LocalTensor.GetValue(0) 是 scalar 从 MTE2 搬入 UB 读，后续参与 offset 计算。

### AC-034 fp32_epilogue_multiply_order_relative_error（fp32 乘序）

多 fp32 因子串行乘累加值，乘序与 golden 不一致在 near-zero 元素上 max_rel 放大。

- **dual_level_quant_batch_matmul**：epilogue = cTmpFp32(L0C出) + cFp32(累加) + x1L0*x2L0(scale乘)，MulAddDst 乘序 vf.h:102-103/:145 固定。
- **grouped_matmul_activation_quant**：epilogue 含 GELU+多步 fp32 量化乘法（scale→perToken→cast），最终 cast 到 FP8。
- **transpose_quant_batch_mat_mul**：FP8 V 端 dequant int32_acc * scale[N] * perTokenScale[M]，当前逐步乘未预合并。
- **prompt_flash_attention / sparse_flash_mla_grad**：softmax scale_value * QK^T / sqrt(d) * (可选 deq/pertoken) 多因子乘序。
- **mhc_post / rotary_position_embedding**：Mul 在前 Axpy 链累加在后（mhc_post.h:185-190）/ y=x*cos+x_rotate*sin 两项乘加。
- **quant_batch_matmul_inplace_add**：HIF8 T-T 与 MX cube fixpipe 三因子 scale1·scale2·acc，near-zero yRef 敏感。

### AC-035 atomic_scatter_add_datacopypad（scatter-add 需显式 scope + collision 压测）

- **grouped_matmul_finalize_routing**：VectorAtomicProcess（SetAtomicAdd<float>+DataCopyPad+SetAtomicNone）即此 pattern 原型，必须 prologue 先初始化 y=sharedInput*weight 再 SyncAll，scatter 用 SetAtomicAdd 配对。
- **sparse_flash_attention_grad**：非确定性 ScatterAddUnDeter，deterministic ScatterAddDeter，优化路径 3 槽缓冲。
- **mat_mul_v3**：DETERMINISTIC_SPLIT_K / MULTI_CORE_SPLIT_K 多核切K归约，deterministic_splitk_kernel.h:434 私有 slot 两阶段归约是确定性实现。
- **sparse_lightning_indexer_kl_loss_grad / dense_lightning_indexer_grad_kl_loss / dense_lightning_indexer_kl_loss_grad**：attention 反向类 scatter-add。
- **mhc_pre_sinkhorn_backward**：默认路全程依赖 AtomicAdd 跨核累加 gradHcBase/Scale/Weight/Alpha/Bias。

### AC-008 datacopypad_blocklen_byte_alignment（blockLen 32B 字节对齐截断）

- **allto_all_all_gather_batch_mat_mul**：TransposeBefore/AfterBMM 全用 DataCopyPad+DataCopyExtParams，dataCnt 由 perMaxRow*H 或 ubCapacity 决定，尾块非 32B 对齐存在末尾行丢失风险。
- **mat_mul_v3**：fixpipe/VecNZ2ND 非对齐 N 输出路径（VEC_NZ2ND_UNALIGNOUT），blockLen 按 32B 整数除截断。
- **grouped_matmul_add**：MmCompute:352-355 copyParams.blockLen=curSingleN*sizeof(CT)=curSingleN*4，tail N 块非 32B 对齐时末列可能丢字节。
- **transpose_quant_batch_mat_mul / moe_finalize_routing_v2 / indexer_quant_cache / masked_causal_conv1d(_backward) / scatter_pa_kv_cache / gather_pa_kv_cache / recurrent_gated_delta_rule / mhc_post / stem_oam_prep_varlen_q / inplace_partial_rotary_mul_grad / rotary_position_embedding**：DataCopyPad 写回非对齐尾块用 DataCopyExtParams 字节单位规避整数除截断。
- **engram_fetch TRAIN**：写 sendCount(4B)/sdispl(8B)/perm/numRecv 等小张量全程用 DataCopyPad+DataCopyExtParams 字节 blockLen 规避。
- **dual_level_quant_batch_matmul**：vec_compute.h:340-355 CopyUbToGm 尾块 realML0Size<128 时单独算 mOutSize，须保证 blockLen 字节向上取整（DataCopyPad2D tool_arch35.h:50-94）。

### 其他 debug 模式（未归编号但已落 trace）

- **AC-004 tail_block_causal_mask（尾块 workspace stride 错位）**：quant_sparse_flash_mla Fixpipe dstStride=s2BaseSize 写死 128，尾块 s2RealSize<128 时 srcStride=Align16(mSize) 须保持 BLOCK_N 行 pitch；flash_attn FA ComputeMM1/MM2 尾块 Fixpipe stride；dense_lightning_indexer_softmax_lse Cube Fixp Fixpipe stride。
- **AC-010 paged_kv_tile_size**：PA KV tile 须 min(blockSize,BLOCK_N)，硬编码 BLOCK_N 在 blockSize<BLOCK_N 时跳半 block/越界（gather_pa_kv_cache、sparse_flash_attention PA、sparse_flash_mla PA_BBND、quant_lightning_indexer KeyNd2NzForPA、quant_flash_attn PA）。
- **AC-019 vcv_1c2v_tile_split_dynamic_quant**：1C2V 切到 MIX_AIC_1_2 必须同步设计两 AIV 计算分工+握手协议，per-token 归约不可跨 AIV partial split。dual_level_quant / transpose_quant / grouped_matmul_swiglu_quant_v2 / kv_quant 均遵守按 M 行切不重叠。
- **AC-021/AC-023 int8_cube_n_c0_alignment / int8_cube_b_l1_l0b_stride_contract**：INT8 Cube fractal C0=32，baseN/padN/baseK 必须 32 对齐；B 侧 LoadNzL1ToZnL0B 的 colC0Stride 语义是当前 tile 的 K 维(kLen)不是 baseN。grouped_matmul antiquant NZ、rotate_quant、prompt_flash_attention KV-int8 antiquant、grouped_matmul_activation_quant block_mmad_mx CopyInL0B、quant_batch_matmul_inplace_add Blaze/Cmct BlockMmad B split、mat_mul_v3 BL1_FULLLOAD fractal 布局复用均命中。
- **AC-029 bias_fp32_preconvert_c2v_epilogue**：bf16 bias 在 AIV 预处理转 fp32 进 UB，C2V handoff 须保证 bias UB 可见性。dual_level_quant InitUbToBias、mat_mul_v3 bias fp32 与 fp16/bf16 混合、quant_batch_matmul_v3 pertoken_opt.h:455 CastBias2Fp32 即此模式落地。
- **AC-031 k_padded_65536_a_stride_limit**：K 接近 65536 时 ND2NZ/DataCopy2L1 A-side multi-row stride 风险（ai_infra_matmul ND2NZ_ON_THE_FLY_LIMIT=65535 common.h:60、grouped_matmul_swiglu_quant_v2 K 大时 LoadData2D srcStride、quant_batch_matmul_inplace_add MX/HIF8 大K）。
- **AC-022 grouped_matmul_llm_tile_retune**：大 shape 下 duration-only 劣化需先扫 baseM/baseN/baseK tile（grouped_matmul fixed-axis/A8W4 MSD/A16W8 MSD/A4W4、grouped_matmul_add_tiling 硬编码 BEST_BASEN=256）。
- **AC-045 mix_multi_entry_function_key_metadata_mismatch**：单 cpp 多 __global__ MIX entry 会导致 host func_key 与 AIC/AIV metadata 不匹配，输出只剩 cube raw。grouped_matmul_activation_quant / inplace_matmul_all_reduce_add_rms_norm / quant_batch_matmul_v3 / quant_batch_matmul_inplace_add 均用单 entry + ASCENDC_TPL_SEL 编译期实例化规避。
- **AC-020 gelu_erf_tanh_manual_approx_910b2**：grouped_matmul_activation_quant 强制 gelu_tanh 但 910B2 用 gelu_sigmoid 近似（epilogue VFDoActivationAndQuantForMX:637-641），golden 必须按 sigmoid 近似。
- **fp8_overflow_set_ctrl_spr（自定义未归档）**：grouped_matmul_swiglu_quant_v2 apt.cpp:76-90/94-96 显式 GetCtrlSpr<60>→SetCtrlSpr<60>(0) 关闭 fp8 overflow mode 防 nan/inf，Process 后恢复。漏设或恢复时机错（FIXPIPE 后）会出 nan。
- **OVERFLOW_MODE_CTRL save/restore（indexer_quant_cache / moe_init_routing_v3）**：入口保存 oriOverflowMode=GetCtrlSpr<60,60>()，量化 kernel 内 SetCtrlSpr<60,60>(0) 关浮点上溢饱和，出口恢复。负优化：忘记还原（或单分支漏 SetCtrlSpr=0）会致跨算子精度不可复现。
- **DataCacheCleanAndInvalid 跨核 GM 可见性（MC2 类）**：counter/flag 跨核读前必须 invalidate 单 cache line，否则读到核内 cache 旧值→流控 counter 错乱→假超时或死锁（engram_fetch TRAIN、inplace_matmul_all_reduce_add_rms_norm add_rms_norm_kernel.h:64-69）。
- **TimeoutCheck 防 hang（engram_fetch/engram_fetch_grad）**：5s watchdog（ascendc_assert(nowUs-startTime)<5s），流控逻辑（counter 比较、NUM_SLOTS 背压、write/read offset）任一处 off-by-one 触发假超时 assert。

## 硬件约束（ini 真值 bound）

权威源 `AscendC_platform/*.ini`，本节为真值。

### Ascend910B（arch22 / A2A3，代表芯片）

| 资源 | 真值 | 含义 |
|---|---|---|
| ai_core_cnt | 30 | 物理核数 |
| l1_size | 1048576 (1 MB) | L1/TSCM，QP×4+KV×3 7-buffer 即填此；dual_level_quant L1 交错布局填此 |
| l0_a_size | 65536 (64 KB) | L0A 单 buf，pingpong ×2 = 128KB |
| l0_b_size | 65536 (64 KB) | L0B 单 buf |
| l0_c_size | 262144 (256 KB) | L0C，dbL0C 双缓冲门槛 baseM*baseN*4*2 ≤ 此值 |
| ub_size | 262144 (256 KB) | UB，scatter/conv1d 装不下判定基准；moe_distribute_combine_v3 降级基准 |

### Ascend950（arch35 / A5，多 variant）

| 资源 | 真值（950DT_950x / 950PR_9579 / 950DT_9582 等一致） | 含义 |
|---|---|---|
| ai_core_cnt | 8 / 28 / 32（variant 依赖） | A5 核数因芯片 variant 不同 |
| l1_size | 524288 (512 KB) | **A5 L1 是 A2A3 的一半**，display 注释方向错误 |
| l0_a_size | 65536 (64 KB) | 与 A2A3 同 |
| l0_b_size | 65536 (64 KB) | 与 A2A3 同 |
| l0_c_size | 262144 (256 KB) | 与 A2A3 同，flash_attn L0C=4 buf 即填此（单 tile 缩小）；quant_batch_matmul_v3 MX L0C pingpong 双缓冲填此 |
| ub_size | 253952 (~248 KB) | 略小于 A2A3；ai_infra_kv_quant PA PHYADDR_UB_SIZE=248*1024=253952 恰好==此值 |

关键含义：A2A3→A5 L1 减半（1MB→512KB），同 tile 大小下 A5 能开的 buffer 份数更少；A5 能开 L1_KV=4 / 7-buffer 是靠 host tiling 缩小 baseK/baseN（单 tile 字节更小）+ Cube/Vector 分核数据流路径差异，不是 L1 更大。L0C 256KB 两代一致，是 dbL0C 双缓冲阈值的硬约束。A5 ub=253952 略小，跨 variant 硬编码 248KB（如 ai_infra_kv_quant tiling.cpp:42）在其他 A5 variant 上可能误启/误禁，debug PA 性能异常先核对该 ini。
