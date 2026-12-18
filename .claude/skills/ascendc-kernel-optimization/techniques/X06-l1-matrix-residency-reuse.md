# L1 (TSCM) 矩阵驻留复用 (Q/KV/weight 常驻, 全载, cache hit)（X06）

## 本质

### 硬件为什么需要

Cube 核私有 SRAM 分三级：L0A/L0B/L0C（寄存器级，与 MMAD 直连）/ L1 即 TSCM（Cube 私有大容量 SRAM）/ GM（HBM，全核共享）。L1 与 GM 的访问延迟差距约 10~100×，因此 Cube 矩阵乘的瓶颈绝大多数时候不是 MMAD 算力，而是 GM→L1→L0 的搬运带宽。L1 容量有限（A2A3 910B1/B3=512KB，Ascend031=64KB；A5 950=512KB；见 AscendC_platform/*.ini `l1_size` 真值），不可能把整批 K/V/weight 装下，但装一两个 tile 的左/右矩阵绰绰有余。

关键观察：attention 的 Q 对一批 K/V 块复用，GQA 下 Q 对所有 K block 复用，GMM 的左矩阵 A 对多个右矩阵 N 块复用，这些场景下若每内层循环都把同一份数据从 GM 搬一遍 L1，纯粹是带宽浪费。让可复用矩阵只搬一次 GM→L1，常驻单 buffer（不 pingpong），内层循环直接复用 `GetPre`/`sYQL1Tensor[taskIdMod3]`，把搬运次数从 O(外层×内层) 降到 O(外层)。

L0C 是另一个驻留点：MMAD 输出累加寄存器。K 轴若分多次进 L0A/L0B，每次 MMAD 结果可在 L0C 内累加（`isL0CInit`/`needAccumL0C`），末块才 Fixpipe 写回，省 L0C→GM→重读的往返。

L0A/L0B 也有跨 stage 共享变体（A5 attention 的 MM1/MM2 在同一 cube 核共享 L0A/L0B，由前缀和 stage 数精确调度，避免双 cube 各搬一份）。

### 数学/算法原理

矩阵乘 C[m,n]=Σ_k A[m,k]·B[k,n]。attention Bmm1: Q[m,d]·K[d,n]→S[m,n]；Bmm2: P[m,n]·V[n,d]→O[m,d]。GQA 下 K/V 的 head 数 Nkv 是 Q 的 head 数 Nq 的 1/g，故一份 Q 在内层 K/V 块循环里被乘 g 次——Q 是天然可复用左矩阵。

复用契约：复用矩阵必须在内层循环维度上不变。Q 常驻要求内层循环变量是 S2/KV 块索引（Q 不随 S2 变）；KV L1Reuse 要求 Bmm2 右矩阵 S2·D 在外层 S1 循环里不变（一份 V 服务所有 S1 块）。SameAB 是 GQA 极端形式：Q 与 K 同地址（A=L=R 同 buffer），一次 GM→L1 加载服务两次矩阵乘。

L1 缓冲区布局层面，多 operand（A/B/ScaleA/ScaleB/Bias）交错排布让同一 bufferId 内operand连续，配合多 flag id（A/B 各占 INPUT_BUFFER、Scale 占 SCALE flag）精细同步，避免缓冲复用冲突——这是"一次装满整组 operand，多 tile 复用同一组"的全量化变体。

### 为什么有效

1. **省重复 GM→L1 搬运**：weight/KV 是搬运大头（int4/int8 大 K），驻留一次省下 (内层循环数−1) 次搬运。Q 常驻配合 KV 滑窗让 QK 的 MTE2 不重复。
2. **L0C K-axis 累加省 Fixpipe 往返**：多 K 块在 L0C 内累加，末块才 Fixpipe，省 L0C→GM 写回 + 重读的两次 GM 往返/块。
3. **L0A/L0B 跨 MM1/MM2 共享**：attention 的 S=QK^T 与 O=PV 在同一 cube 核先后执行，共享 L0A(Q/K) 与 L0B，由前缀和 stage 数精确让 MM2 复用 MM1 残留的 L0AB，省二次 GM→L0。
4. **配合 D 路径切分装下整个 D**：D>128（有 rope 192）时把 D 切 128 块循环，L1 单 buffer 仍装得下整个 D（dense_lightning_indexer_grad_kl_loss service_cube.h:221 `queryBuf 128*192*sizeof(Q_T)=48K`），Q 在 D 轴累加而不是重传。
5. **K 方向 depth 填充最大化 L1 复用**：GMM 按 leftL1Size/(baseA+baseB+scale) 二分 depthA1/depthB1，stepKa/stepKb 错峰掩盖 L1→L0 搬运，把 L1 的 K 轴预算吃满。
6. **反量化融进 cube load 路径**：A5 把 weight 反量化融进 L0B load（CMCT convertor），省 UB→GM workspace 往返，是"驻留点从 UB 移到 L1/L0B"的变体。

## 跨算子呈现

| 算子 | 类 | arch | 本算子呈现/变体 | 触发条件 | file:line |
|---|---|---|---|---|---|
| grouped_matmul_activation_quant | gmm | A2A3/A5 | L1 缓冲区布局交错（A/B/Scale/Bias 按 bufferId 交错，SetFlag 多 flag id 0-5 精细同步） | orderAL1BL1_=kAL1>=kBL1 决定（Init block_mmad_mx.h:155） | block_mmad_mx.h:155（orderAL1BL1_）/ 169-184（l1BufferAOffset/l1BufferBOffset/ScaleA/B/Bias offset 交错计算）|
| grouped_matmul_finalize_routing | gmm | A2A3 | A8W4 L1-opt（左矩阵 TSCM Nd2Nz 复用，TilingKey 11→7） | A8W4 + 非确定性 + tuningConfig list size>1 + K<=A8W4_L1OPT_MAX_K(2048) | grouped_matmul_finalize_routing_base_tiling.cpp:72（A8W4_L1OPT_MAX_K=2048）/ 179-188（useL1OptKernel_ 判定）；manifestations trace_refs 空，K 上限常数见 base_tiling.cpp |
| grouped_matmul_swiglu_quant_v2 | gmm | A5 | MX NZ depth 按 MTE2_MIN_LOAD_SIZE_V120(64KB) 反算 + scaleFactorA/B 双向 cap | arch35(A5) MX 全量化 basic_tiling 950 | 未 trace（manifestations trace_refs 空； scaleFactor 超[1,127]报错在 basic_tiling.cpp:860-867）；A4W4 NZ+DynamicTilingSingleN+TryFullLoadA 见 base_tiling.cpp:307-340 |
| quant_grouped_matmul_inplace_add | gmm | A2A3/A5 | L1 depth 二分深度填充 + stepKa/stepKb 错峰 | 所有分支（CalL1Tiling） | 未直接 trace（manifestations trace_refs 空；CalL1Tiling 框架 GroupedQmmBasicApiTiling，depthA1/stepKa/stepKb 落盘于 quant_grouped_matmul_inplace_add_tiling.cpp:1382-1434/1468） |
| block_sparse_attention | attention | A5 | L0A/L0B stage 前缀和跨 MM1/MM2 精确调度（同一 cube 核共享 L0AB） | A5 attention GEMM tile copy | regular_arch35.h:491（CalcCrossMm1Mm2PrefixSumL0ABStages 累加 mm1/mm2 phase 的 L0A/L0B stage 数）；A2A3 Q 常驻见 block_sparse_attention_tiling.cpp:1067/1078/1092 |
| dense_lightning_indexer_grad_kl_loss | attention | A2A3/A5 | L1 单 buffer K-axis 累加 + dLoopTimesCube 切 D（needAccumL0C 末块才 FixOut） | D 轴 K 累加跨多个 CUBE_BASE_BLOCK | service_cube.h:221（queryBuf 48K InitBuffer）/ 577（needAccumL0C=dLoopTimesCube>1）/ 597-611（kIdx 循环）/ 600（isFixOut=kIdx==last） |
| dense_lightning_indexer_kl_loss_grad | attention | A2A3/A5 | Q 在 L1 跨 s2 块复用（s2Offset==0 才搬，复用 sYQL1Tensor[sTaskIdMod3]，isLastBlock 才 MTE1_MTE2 释放） | MmSy 内 s2 块循环 | dense_lightning_indexer_kl_loss_grad_cube_block.h:180-187（if s2Offset==0 只搬一次）|
| flash_attention_score | attention | A2A3 | KV L1Reuse（Bmm2 右矩阵 S2·D 常驻 L1，tilingKeyBmm2Source=L1） | S2∈[512,1024] 且 S1<=3840 且 D=64 且非稀疏；或增量 S2>=512 且 BNG>64 且 D<=128 | flash_attention_score_tiling_general.cpp:2645-2666（enableL1Reuse/Bmm2Source=L1 判定）/ 2660-2661（互斥） |
| flash_attention_score | attention | A2A3 | SameAB（Cube 主核 + 左矩阵复用 + L0C 累加，FlashAttentionScoreTilingS1s2Bn2gs1SameAB 模板） | D 不对齐或 D∈(128,196) 或 D=64 且 s2 非对齐 | flash_attention_score_tiling_general.cpp:3679（FP32 不支持 return false）/ 3690-3696（isSameAB=true）/ 4002（n1==n2==1 强制关） |
| flash_attention_score_grad | attention | A5 | SameAB 复用 Q/K（A=L=R 同 buffer，isNEqual GQA 判定） | GQA（Nq≠Nkv 成整数比），TND isTndSABHit 命中且 D=128/B∈[1,16]/g>=4/t1==t2/sparseMode∈{0,3}/无 pse/drop | flash_attention_score_grad_tiling_s1s2_bn2gs1s2_sab.cpp:123-174（IsCapable TND 分支 sparseMode/pse/drop 门控 + actualSeqQ/Kv 校验）；tiling_common_regbase.h:465（isNEqual） |
| flash_attn | attention (FlashAttention GQA, A5 Regbase) | A2A3/A5 | DN 路径：BMM1 用 K@Q^T 布局（MatmulK<KV,Q>），规避 decode 单 query 场景的转置 | 无 mask 或 config∈{0,2} 时 useDn=true | flash_attn.cpp:95-101（EnableSoftmaxDn: hasAttenMask=false 且 config∈{0,2}）/ 138（constexpr useDn） |
| flash_attn | attention (FlashAttention GQA, A5 Regbase) | A2A3/A5 | sOuter/sInner tile 自适应（query 短且 KV 长且窗口宽时切 32/256） | maxSeqQ<=64 且 maxSeqKv>128 且 vHeadDim<=128 且 maskMode!=2 且 winLeft+winRight>128 | fa_adjust_sinner_souter.h:62-81（checkQueryAndValueS/checkSparseMode 命中切 SOUTER_32/SINNER_256）；vHeadDim==256 强制切（78-81） |
| fused_infer_attention_score | attention | A2A3/A5 | SmallHead 优化（sOuter32/sInner256 增大 K 方向分块） | noquant + s1<=64 + s2>128 + 非 MLA D128 + 稀疏覆盖>128 行 | 未 trace（manifestations trace_refs 空；AdjustSinnerAndSouter:351-353/323 命中门控，vHeadDim>128 或 MLA_D128 时无效） |
| fused_infer_attention_score | attention | A2A3/A5 | PFA-merge layout（sOuter32/sInner256） | vHeadDim>128 且 s1!=1 且 PFA-merge 不满足 | 未 trace（manifestations trace_refs 空；AdjustSinnerAndSouter:360-365 命中，CheckPfaMergeLayout 仅 BSH/BSND/TND+pfaMergeFlag_ 非 MLA） |
| gather_pa_kv_cache | attention (paged KV gather) | A5 | 非累加 seqLens 前缀和 UB ReduceSum（CalcKvCoreOffset 批切分） | non-cumsum seqLens，全 arch | arch35_nd.h:191-195（cumsum 模式直接 GetValue(0)）/ 416-451（非 cumsum ReduceSum 批切分）/ arch35_nz.h:298-332 |
| prompt_flash_attention | attention | A2A3 | L1 reuse（IBSHARE_NORM，TilingKey +2e6 / BASIC +2e9） | A2A3 高阶 API 路径，bmm2 的 K(=S2) 大 | 未 trace（manifestations trace_refs 空；高阶 API 内部 IBSHARE_NORM 配置） |
| quant_batch_matmul_v3 | nn-matmul | A2A3/A5 | stepKa/stepKb 错峰递减 | UpdateSmallMTbeTiling 调整 baseM/N/K 后，L1 装不下 (stepKa*baseM+stepKb*baseN)*baseK*2 | tiling.cpp:788-802（按优先级 (8,4)>(4,4)>(4,2)>(2,4)>(2,2)>(2,1)>(1,1) 递减） |
| quant_lightning_indexer_v2 | attention | A5 | A5 maxSeqlenQ<=4 时 s2BasicBlock 128→256 + L1 key 缓存复用（isKeyCacheValid_） | arch35 maxSeqlenQ∈[0,4]（解码极短 Q） | 未 trace（manifestations trace_refs 空；isKeyCacheValid_ 初值/s2BasicBlock_ 选错致 keyGmStart_ 越界） |
| sparse_flash_attention | attention | A5 | 左矩阵 Q L1 驻留复用（arch35 cube Bmm1，s2LoopCount==0 才搬） | arch35 cube service Bmm1 全场景，s1BaseSize=64 固定 | sparse_flash_attention_service_cube_mla.h:280-305（PrepareLeftMatrixBmm1SFA: s2LoopCount==0 Get+CopyToL1Nd2Nz / else GetPre） |
| sparse_flash_mla_grad | attention | A2A3 | Gather K/V to workspace + selected block 切分 | SCFA mode（A2A3 general） | cube1.h:55-56（!isOri 走 selectedKWorkspaceGm）/ tiling_general.cpp:172-178（单核 selectedKWorkspaceLen=128*d*B16*4 DB） |
| sparse_lightning_indexer_kl_loss_grad | attention | A2A3/A5 | Mm5/Mm6 reluGrad L1 复用（topK<=2K 时 IS_RELUGRAD_REUSE） | topK<=2K | service_cube.h:708（IS_RELUGRAD_REUSE 复用 mm5 的 l1ReLuGradTensor 在 mm6） |
| weight_quant_batch_matmul_v2 | nn-matmul | A5/A2A3 | arch35 RegBase/CMCT 反量化融进 cube（L0B load 路径） | arch35 A16+WQBMMV2_S4 或 (S8+WEIGHT_ND) | registry.cpp:66-68（A2A3 无 l12bt bf16 intrinsic 已挡） |
| mhc_post_backward | mhc | A2A3 | HLPost/HLRes 单 task UB 驻留跨 channel 累加 | arch22，channel>1024 需分块，dHLPost[alignN]/dHLRes[n*alignN] 累加器跨所有 channel 块累加 | arch22.h:196-199（HLPost[n]/HLRes[n*n] 每 task 搬一次）/ 205-206（Duplicate 清零）/ 380-381（task 末尾 CopyOut） |
| ai_infra_sparse_flash_attention_pioneer | attention (MLA-absorb / sparse KV-cache / FlashDecoding) | A5 | 左矩阵(Q) GS1 循环内 L1 复用 | arch35 IterateBmm1SFA，s2LoopCount==0 首块加载 Q 到 l1QBuffers，后续块 GetPre 复用 | 未 trace（manifestations trace_refs 空；arch32 cube QP buffer 跨 s2 复用见 service_cube_mla.h） |

24 manifestations 全列（覆盖 21 算子，flash_attention_score/flash_attn/fused_infer_attention_score 各 2 变体）。trace_refs 带行号的 14 项已定点核实，8 项 manifestations 未带 file:line 标"未 trace"（quant_batch_matmul_v3 tiling.cpp:788-802 为簇给 trace_ref 已核路线）。

## shape 驱动选择

驻留复用本质是"L1 容量 vs 复用收益"的预算权衡。触发阈值都源自这条：

**Q 常驻（attention Bmm1）—— D 限制**
- block_sparse_attention: D∈{64,128}（block_sparse_attention_tiling.cpp:1065 `embeddingSizeAligned128` 分支）。D=256 时 Q tile 翻倍，需把 D 切 256/128 两块，K 侧开 2buf 才能保 QK 的 MTE2 不重复。D>256 时单块 Q 超预算失效。
- dense_lightning_indexer_grad_kl_loss: D 实际 128（有 rope 192），用 dLoopTimesCube 切 128 块循环，单 buffer queryBuf=128·192·2B=48K（service_cube.h:221）。D 再大需同步扩 buf 否则越界。
- sparse_flash_attention: s1BaseSize=64 固定，Q 块小故驻留收益稳定（manifestations neg 注释）。
- ai_infra_sparse_flash_attention_pioneer: s1BaseSize 固定 Q 块小，S2 内层循环复用稳定；S2 单块即结束（s2LoopLimit==0）时仍发 MTE1_MTE2 释放但无复用收益。
- quant_lightning_indexer_v2: maxSeqlenQ∈[0,4]（解码极短 Q）触发 s2BasicBlock 128→256，短 Q 时 key 一次搬 L1 复用于所有 Q 行。

**KV L1Reuse（attention Bmm2 右矩阵）—— S2·D 限制**
- flash_attention_score: 原始 L1Reuse 需 S2∈[512,1024] 且 S1<=3840 且 D=64 且非稀疏（tiling_general.cpp:2658-2659）。阈值来源：Bmm2 右矩阵一份 S2·D，2 份（一 Cube 配两 Vector）若 s2SizeAlign16·dSizeAlign16 超 64K 则不使能（注释 2655）。增量 L1Reuse：S2>=512 且 BNG>64 且 D<=128（2645-2646）。
- prompt_flash_attention: A2A3 高阶 API IBSHARE_NORM，bmm2 的 K(=S2) 大时 KV cache 跨多 S1 query 块复用。短 S2 / 大 D 时 L1(512KB) 被 KV tile 占满反而挤出 bmm1 中间结果。

**SameAB（GQA Q/K 共享）—— D 区间 + n1/n2 + sparseMode**
- flash_attention_score: D 不对齐或 D∈(128,196) 或 D=64 且 s2 非对齐触发（3682-3704）。FP32 不支持（3679-3681），n1==n2==1 性能劣化强制关（4002）。
- flash_attention_score_grad: TND SameAB 需 D=128/B∈[1,16]/g>=4/t1==t2/sparseMode∈{0,3}/无 pse/drop（sab.cpp:131-134）+ actualSeqQ/Kv 校验（136-153）。

**A8W4 L1-opt（GMM 左矩阵）—— K 限制**
- grouped_matmul_finalize_routing: K<=A8W4_L1OPT_MAX_K=2048（base_tiling.cpp:72）。原因：int4 权重 baseM·K/2 在 K=2048 时单块约 baseM·1KB，加 B 侧/scale 仍 fit L1；K>2048 时左矩阵单块占满 L1 挤爆 B/scale，退化走 base MSD。

**MX 全量化 L1 depth —— 64KB 有效载荷**
- grouped_matmul_swiglu_quant_v2: MX NZ depth 按 MTE2_MIN_LOAD_SIZE_V120(64KB) 反算，保证 L1 单次搬运达 64KB 有效载荷；scaleFactorA/B∈[1,127] cap，超报错（basic_tiling.cpp:860-867），depthInit 满足不了 baseL1Size 时回退相等 depth。

**stepKa/stepKb 错峰（量化批量矩阵乘）—— L1 装不下判定**
- quant_batch_matmul_v3: UpdateSmallMTbeTiling 后若 (stepKa*baseM+stepKb*baseN)*baseK*2 超 L1，按优先级 (8,4)>(4,4)>(4,2)>(2,4)>(2,2)>(2,1)>(1,1) 递减（tiling.cpp:788-802）。M>96 时 stepKa 从 4 起（8 头开销大），递减过头=1 退化为无 L1 复用。

**flash_attn tile 自适应—— 短 Q 长 KV 宽窗口**
- flash_attn: maxSeqQ<=64 且 maxSeqKv>128 且 vHeadDim<=128 且窗口宽（winLeft+winRight>128）触发 sOuter32/sInner256（fa_adjust:62-81），增大 K 方向分块提升 Cube 利用率。vHeadDim==256 强制切。

**CMCT 反量化融 cube —— A5 专属**
- weight_quant_batch_matmul_v2: arch35 A16+WQBMMV2_S4 或 (S8+WEIGHT_ND) 走 cmct_convertor.h，反量化进 L0B load；A2A3 无 l12bt bf16 intrinsic 不走（registry.cpp:66-68 挡）。

**HLPost/HLRes 跨 channel 累加 —— channel>1024 分块但累加器驻留**
- mhc_post_backward: channel>1024 需分块，但 dHLPost/dHLRes 累加器跨所有 channel 块累加，每 task 头部搬一次 HLPost/HLRes（arch22.h:196-199），内层 loopC+tailC 累加不回 GM。

## 实现变体对比

**A2A3 vs A5 差异（本质区别）**

| 维度 | A2A3 (910B) | A5 (950) |
|---|---|---|
| L1 容量 | 512KB（910B1/B3，ini l1_size=524288） | 512KB（950DT，ini l1_size=524288） |
| L1 管理 | TPipe + TBuf<TPosition::A1> 显式 InitBuffer | BufferManager<BufferType::L1> + Buffer RAII |
| Q 复用 API | LocalTensor 索引 `l1QueryTensor[kIdx·BASE·BASE]` 偏移 | `l1QBuffers.Get()`/`GetPre()` pingpong 槽 + Wait/Set Hard Event |
| P 矩阵驻留 | L0C 累加为主，P 出 L1 少 | P 在 950 常驻 L1，配 prelaunch=2 需 3 buf（block_sparse tiling.cpp:1075/1089 注释） |
| SameAB | A2A3 S1s2 模板 isSameAB（general.cpp:3683） | A5 regbase isNEqual kernel 模板参数 |
| L0AB 跨 MM 共享 | 各 cube 独立 L0AB | MM1/MM2 同 cube 共享 L0AB，前缀和 stage 数调度（regular_arch35.h:491） |
| 反量化路径 | UB→GM workspace 往返（无 l12bt intrinsic） | CMCT convertor 融进 L0B load，省 GM 往返 |
| MIX AIC/AIV | KERNEL_TYPE_MIX_AIC_1_2 + CrossCore flag | 同左，mode 0x2 per-AICore |

**算子间差异**

- **attention Bmm1 Q 常驻**（block_sparse / sparse_flash / ai_infra_pioneer / dense_lightning 两兄弟 / quant_lightning_indexer_v2）：Q 是左矩阵，按 S2 内层块复用。统一模式：`if (s2LoopCount==0) 搬一次 else GetPre`。区别在 D 切分（block_sparse 按 128/256 自适应，dense_lightning 用 dLoopTimesCube 循环）和 buffer 数（block_sparse P 三缓冲配 prelaunch，其余单/双缓冲）。
- **attention Bmm2 KV L1Reuse**（flash_attention_score / prompt_flash_attention）：V 是右矩阵，按 S1 外层复用。与 Q 常驻互斥点：Bmm2Source=L1 与 enableL1Reuse 互斥（general.cpp:2660-2661），不能同时开。
- **GMM 左矩阵全载**（finalize_routing A8W4 / swiglu_quant_v2 A4W4/MX / activation_quant 交错布局 / inplace_add）：A 对多个 N 块复用。A8W4 是 K 上限 2048 硬门控；A4W4 NZ+DynamicTilingSingleN 把 N 拆细提核利用率 + TryFullLoadA 全载；activation_quant 交错布局让多 operand 同 bufferId 连续配多 flag id；inplace_add 按 leftL1Size/(baseA+baseB+scale) 二分 depthA1/depthB1 最大化 K 轴复用 + stepKa/stepKb 错峰。
- **SameAB**（flash_attention_score / FAG）：GQA 极端形式，Q 与 K 同地址。FAG 比 FA 更严（还要查 t1==t2/actualSeqQ/Kv 校验 TND varlen 约束）。
- **L0C K-axis 累加**（dense_lightning_indexer_grad_kl_loss / SameAB / sparse_lightning_indexer_kl_loss_grad reluGrad 复用）：`isL0CInit=(kIdx==0)` + `isFixOut=(kIdx==last)`，K 块在 L0C 内累加末块才 Fixpipe。reluGrad 复用是同一思路在 L1 级（topK<=2K 时 mm5 已 load 的 reluGrad 在 mm6 直接复用 IS_RELUGRAD_REUSE）。
- **L0AB 跨 MM 共享**（block_sparse_attention A5）：MM1 与延后 2 tile 的 MM2 在同一 cube 核共享 L0A/L0B，前缀和 stage 数精确调度避免竞态。
- **SCFA Gather workspace**（sparse_flash_mla_grad）：把 cmp_kv 按 indices Gather 到 selectedKWorkspaceGm 再统一 mm，是"先规整化再驻留复用"的变体。
- **CMCT 反量化进 cube**（weight_quant_batch_matmul_v2 A5）：把反量化融进 L0B load 路径，省 UB→GM workspace 往返，是 A5 相对 A2A3 的核心增量。

## 收益

定量（已 trace 注释或可推算）：
- Q 常驻省 (s2LoopCount−1) 次 GM→L1 Q 搬运。block_sparse 单 Q 块 64·128·2B=16KB，s2LoopCount 典型 8~16，省 ~8·16KB=128KB GM 带宽/核。
- L0C K 累加省 (dLoopTimesCube−1) 次 L0C→GM Fixpipe + 重读。dense_lightning D=192 切 2 块，省 1 次往返/块。
- SameAB 省 Q/K 一份 L1 占用（big-O 减半 mm2/mm3 输入搬运，manifestations payoff）。
- A8W4 L1-opt TilingKey 11→7 切专用 kernel，左矩阵 Nd2Nz 复用省 K 方向重载。
- stepKa/stepKb 错峰最大化 L1 复用 K 轴，递减到 (1,1) 即无复用（quant_batch_matmul_v3）。
- CMCT 反量化融 cube 省一次 GM 读写（weight_quant_batch_matmul_v2）。
- mhc_post_backward HLPost/HLRes 驻留省 (loopC-1) 次 n/n×n 的 GM 往返。

定性：减 GM 带宽依赖（manifestations 多处 payoff），让 Cube 算力（MMAD）不再是搬运受限。

## 负优化条件

什么时候反而变差：

1. **L1 放不下硬塞**：D>256 或 Q tile 过大强驻留 → L1 溢出挤爆 B/scale，退化或越界（block_sparse neg_when / dense_lightning neg_when）。
2. **A8W4 K>2048 强开**：左矩阵单块占满 L1，B 侧/scale 无空间，反不如 base MSD（finalize_routing neg_when）。
3. **确定性场景强开 L1-opt**：useL1OptKernel_ 恒 false（base_tiling.cpp:179），强开破坏确定性（finalize_routing）。
4. **SameAB n1==n2==1 强开**：性能劣化（general.cpp:4002 强制关），多一次 K GM→L1 加载反而更慢。
5. **Bmm2Source=L1 与 enableL1Reuse 同开**：互斥（general.cpp:2660-2661），逻辑冲突。
6. **调大 baseK/depthA1 撑爆 L1**：CalL1Tiling 按 leftL1Size/(baseA+baseB+scale) 二分 depthA1，盲目调大 baseK 让单块超 L1 反而 depthA1=1（inplace_add neg_when）。
7. **depthA1=1 仍 stepKa>1**：A 已驻 L1 不需 double buffer A，stepKa=1 强制（CalStepKs:1468）；G-B 量化 stepK 上限 4 防 issue queue 阻塞（注释 1478）——非 G-B 不触发但同框架规则需知。
8. **MX scaleFactor 超[1,127]**：报错（swiglu_quant_v2 basic_tiling.cpp:860-867）。
9. **smallHead/AdjustSinner 强切 sOuter32**：稀疏掩码覆盖窄（sparseMode2 或 pre+next<=128）时强制 sOuter32 反而浪费算力；vHeadDim>128 或 MLA_D128 时无效（fused_infer_attention_score）。
10. **isKeyCacheValid_ 初值/s2BasicBlock_ 选错**：256 分支用于长 Q → GM 搬运量翻倍性能劣化或 keyGmStart_ 越界（quant_lightning_indexer_v2）。
11. **SCFA Gather 用于非 sparse 模式**：sparse_flash_mla_grad 非 SCFA 场景不该 Gather，多一次 GM 写。
12. **reluGrad 强复用 topK>2K**：l1ReLuGradTensor(64*2048) 装不下（sparse_lightning_indexer_kl_loss_grad）。
13. **CMCT 反量化强迁 A2A3**：A2A3(910B) 无 l12bt bf16 intrinsic 不该走此路径（registry.cpp:66-68 已挡），强迁会崩（weight_quant_batch_matmul_v2）。
14. **D>128 或 N1>128 单块 L1 占用上升挤压其他 tile**（dense_lightning_indexer_kl_loss_grad）。

## debug 失效模式

本技巧算子命中的相关负优化（related_negopt）：

- **AC-005 gm_forward_fence**（flash_attention_score / sparse_flash_attention / sparse_flash_mla_grad / sparse_lightning_indexer_kl_loss_grad / FAG / fused_infer_attention_score）：GM→UB→GM 连续搬运缺 MTE2_MTE3/MTE3_MTE2/FIX_MTE2 fence 致首拍错位。L1 驻留算子若把 P/scale 经 workspace 跨阶段交接，首拍读错慢一拍。规避：每段 GM→UB→GM 间显式 SetFlag/WaitFlag 配对。
- **AC-016 mixed_aic_aiv_coreidx_crosscore_hang**（ai_infra_pioneer / block_sparse_attention / dense_lightning 两兄弟 / FAG / flash_attn / grouped_matmul_finalize_routing / swiglu_quant_v2 / activation_quant / quant_grouped_matmul_inplace_add / weight_quant_batch_matmul_v2 / mhc_post_backward）：L1 驻留常配 MIX 1C2V，coreIdx 必须 GetBlockIdx()/GetSubBlockNum()，CrossCore Set/Wait 每 task/K group/tail 配对，SyncAll block 计数须匹配物理 AIV=usedCoreNum·2。L1 驻留本身不触发此模式，但驻留 + MIX 必须同步配对。ai_infra_pioneer FD 二阶段 SyncAll 受 resident capacity(8 核)约束，误判 core id 或 flag 漏配会 507014 timeout。
- **AC-038 fetch_eventid_inner_loop_wrap**（ai_infra_pioneer / FAG / quant_batch_matmul_v3 / sparse_flash_mla_grad）：内层 S2/K tile loop 反复 Set/Wait 若用 FetchEventID 动态分配或同 id 跨语义复用 → 状态残留 hang。ai_infra_pioneer cube 用 6 个 L1 eventId + 2 个 L0AB eventId，PreloadPipeline 每轮重复用固定 eventId，状态不闭合 WAIT on UNSET hang。规避用固定 EVENT_ID 常量 + AllocEventID 一次预置。
- **AC-046 direct_mmad_fractal_layout_l1_reuse**（ai_infra_pioneer / dense_lightning_indexer_grad_kl_loss）：本技巧直接相关——L1/L0C pingpong reverse dep + K-tail 对齐。单 A1/B1 buffer 下一 K tile 覆写前须等 MTE1 LoadData 完，补 HardEvent::MTE1_MTE2；多 segment 共享 CO1 须每 segment 后 FIX_M。改 L1 buf 数/pingpong 序列须核。K-tail 对齐按 32/sizeof(T) 而非固定 16。
- **AC-012 multi_task_pipeline_drain**（FAG / weight_quant_batch_matmul_v2）：MTE3 异步写回后复用 UB/TBuf 缺 MTE3_V 反向依赖，多 task/小 shape 不复现。L1 驻留算子 Vec 写回 dq/dk/dv 后复用 UB 须 PipeBarrier<PIPE_ALL>。weight_quant_batch_matmul_v2 多 task tasksPerCore>1 命中。
- **AC-010 paged_kv_tile_size**（gather_pa_kv_cache / sparse_flash_attention / fused_infer_attention_score）：paged KV tile 须 min(blockSize,BLOCK_N) 不能硬编码 BLOCK_N。gather_pa_kv_cache KvLayoutType!=0 路径需校验。
- **AC-021/023/043 int8_cube 对齐**（grouped_matmul_finalize_routing / swiglu_quant_v2 / activation_quant / quant_batch_matmul_v3 / weight_quant_batch_matmul_v2）：INT8/INT4 Cube fractal C0=32，baseN/baseK 须 32 对齐；B 侧 LoadNd2Nz→LoadNzL1ToZnL0B 的 colC0Stride 是当前 tile K 维不是 baseN；MX scale 沿 K 每 64 一组，loadData2DMxParams.srcStride 调 K-tail/baseK 时须匹配。L1-opt 的 Nd2Nz dstNzC0Stride 按 16 row 粒度需核 32 对齐精神。
- **AC-008 datacopypad_blocklen_byte_alignment**（grouped_matmul_finalize_routing / dense_lightning_indexer_grad_kl_loss / sparse_lightning_indexer_kl_loss_grad / gather_pa_kv_cache）：DataCopyPad blockLen 32B 对齐截断，tail 行丢弃。L1 驻留算子 FixOut/写回多路径 tail 须 32B 边界。
- **AC-035/033 atomic_scatter_add**（grouped_matmul_finalize_routing / sparse_flash_mla_grad / dense_lightning_indexer_kl_loss_grad / sparse_lightning_indexer_kl_loss_grad）：scatter-add 须 prologue 初始化 + SetAtomicAdd/DataCopyPad/SetAtomicNone 配对。L1 驻留的 Cube FixOutAtomicAdd deterministic 分支命中。
- **AC-022 grouped_matmul_llm_tile_retune**（quant_grouped_matmul_inplace_add / swiglu_quant_v2）：LLM 大 shape baseM/baseN/baseK 决定 tile 循环数，CalL1Tiling 只按 L1 预算二分 depthA1 不扫参。先粗粒度扫 base 候选。
- **AC-019 vcv_1c2v_tile_split_dynamic_quant**（grouped_matmul_swiglu_quant_v2）：arch35 MX/pertoken 全量化路径 V→C→V 一轮多次跨核交接，per-token absmax 归约不可跨 AIV partial split（冗余算同 scale）。
- **AC-031 k_padded_65536_a_stride_limit**（grouped_matmul_activation_quant / swiglu_quant_v2）：K 接近 65536 时 A 侧 srcStride/dstStride 溢出/非法配置，baseM=1 可能触发 AICore illegal config。
- **AC-034 fp32_epilogue_multiply_order_relative_error**（grouped_matmul_activation_quant / mhc_post_backward / sparse_flash_mla_grad）：fused fp32 epilogue 多因子乘法须保 golden 乘序，near-zero 相对误差放大。
- **fp8_overflow_set_ctrl_spr（未归档新失效模式）**（grouped_matmul_swiglu_quant_v2）：apt.cpp:76-90/94-96 显式 GetCtrlSpr<60>→SetCtrlSpr<60>(0) 关闭 fp8 overflow mode 防 nan/inf，Process 后恢复。MX/MxA8W4 必要步骤；漏设或恢复时机错（FIXPIPE 后）出 nan。标注供后续归档。
- **AC-006 gqa_group_head_writeback**（prompt_flash_attention / sparse_flash_mla_grad）：GQA 按 kv_group 分任务时 padding 出来的 head 行不能写回下一 group。nheads_kv=1 全过 / >1 才败。
- **AC-025 half_zn_b_load_channelsize_k_reduction_truncation**（weight_quant_batch_matmul_v2 / prompt_flash_attention）：half Zn B-load 在 N<K 时把 K 归约截断到单个 16-fractal，channelSize=N 致只归约前 16 行。NZ perChannel/perGroup 小 N 需警惕，须按 16 宽 K-chunk 逐块从 GM reload+累加。
- **AC-011 cast_bf16_roundmode**（mhc_post_backward / quant_batch_matmul_v3）：float→bf16 必须显式 RoundMode（CAST_RINT/CAST_ROUND），CAST_NONE 对 float→bf16 失败。输出全错（非小偏差）优先查 cast RoundMode。
- **AC-029 bias_fp32_preconvert**（quant_batch_matmul_v3）：bf16 bias 加上后 mismatch，应先转 fp32 连续再让 AIV 消费（pertoken_opt.h:455 CastBias2Fp32）。
- **AC-014 split_n_rowwise_reduce**（quant_batch_matmul_v3）：pertoken 行级归约在小 M 大 N 时并行度不足，UpdateSmallMTbeTiling 评分公式缓解。
- **maxBlkPerLoop min UB block数与 MAX_BLOCK_CNT(4095)**（gather_pa_kv_cache）：arch35 NZ RestoreFromCache 大 hiddenSize 须取 min，否则超 4095。
- **tnd_valid_row_clamping**（fused_infer_attention_score / dense_lightning_indexer_kl_loss_grad）：TND varlen 长度 0/越界须 clamp/max 归零，否则 currentS2Size 负值/GetBS1Index 越界死循环。

## 硬件约束（ini 真值）

| SoC | ai_core_cnt | l1_size (TSCM) | ub_size | l0_a/b/c | 来源 |
|---|---|---|---|---|---|
| Ascend910B1 (A2A3) | 24 | 524288 (512KB) | 196608 (192KB) | 64K/64K/128K | Ascend910B1.ini |
| Ascend910B3 (A2A3) | 20 | 524288 (512KB) | 196608 (192KB) | 64K/64K/128K | Ascend910B3.ini |
| Ascend950DT (A5) | 32 | 524288 (512KB) | 253952 (248KB) | 64K/64K/256K | Ascend950DT_9582.ini |
| Ascend031 (老 A2A3) | — | 65536 (64KB) | 30720 (30KB) | 8K/8K/16K | Ascend031.ini |
| Ascend310B (A2A3) | — | 1048576 (1MB) | 253952 (248KB) | 64K/64K/128K | Ascend310B1.ini |

关键 bound：
- L1 单矩阵驻留预算 ≤512KB（910B/950），扣 L0/L1 其他 tile 后实际可用约 256~384KB。Q 单 buffer 典型 48KB（dense_lightning queryBuf）占 ~10%，安全。
- Ascend031 L1 仅 64KB，Q 驻留几乎不可行（D>64 即超），故老芯片此技巧受限。
- A5 L0C=256KB（vs A2A3 128KB）翻倍，L0C K 累加可装更多 K 块，SameAB/L0C 累加路径更宽裕；L0AB 跨 MM1/MM2 共享仅 A5 有（regular_arch35.h:491）。
- A5 l12bt bf16 intrinsic 支撑 CMCT 反量化融 cube（weight_quant_batch_matmul_v2），A2A3 无此能力。
- activation_quant FP8 c0=16/last=32 与 int8 c0=32 不同，L1 交错布局 IS_FP4 时 offset 右移1（半字节），FP8 不走，误用于 FP4 越界（block_mmad_mx.h:173/180）。
