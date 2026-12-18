# SplitK / SplitN / SplitG 维度切分凑满核（X25）

本簇覆盖 20 个算子 / 31 个呈现点，核心是同一动机在 attention / nn-matmul / mhc / mc2 四大类算子中的多种呈现：**当 M/N 维不够分核时，沿 K / G / S（reduction 或 batch）维再切一刀凑满核；StreamK 让 K 子块跨核流动而非静态切；FlashDecode 切 S2（KV seq）让 decode 单 query 也能多核并行**。

涉及算子（按 num_ops=20）：ai_infra_kv_quant_sparse_flash_attention / ai_infra_sparse_flash_attention_pioneer / batch_mat_mul_v3 / common(attention) / flash_attention_score / incre_flash_attention / lightning_indexer / mat_mul_v3 / mega_moe / mhc_post_backward / mhc_pre / mhc_pre_backward / mhc_pre_sinkhorn / mla_prolog / quant_batch_matmul_v3 / quant_sparse_flash_mla / sparse_flash_attention / sparse_flash_mla / transpose_quant_batch_mat_mul / weight_quant_batch_matmul_v2。

## 本质：硬件为什么需要 + 数学/算法原理 + 为什么有效（深挖）

### 硬件动机

矩阵/GEMM/Attention 类算子的天然分核是 `tile总数 = M基本块数 × N基本块数`（nn-matmul 类）、`M × D`（compressor/attention KV 投影）、`G × S1`（sparse MLA）、`B × N2 × S1`（FlashAttention）。当某条轴（典型 headDim=512 让 D 组只有 4 块、BS1 decode 让 B×N2 不足）让 tile 总数 < 物理核数时，部分核空跑，cube 利用率塌缩。凑满核的本质是把"沿 M/N/D 二维切不够"扩展到"沿 M/N/D/K/G/S 三维切"，让 `可用 tile 总数 ≥ usedCoreNum`。950（DAV_3510 / arch35）AIC 仅 8 核是核心驱动；910B（DAV_2201 / arch22）AIC 数多（典型 24）切 G 需求弱。

### 数学/算法原理

切 K（reduction 轴）时，单个 matmul `C[m,n] = Σ_k A[m,k]·B[k,n]` 被拆成 `kBlockNum` 段独立部分和，各核算各自 k 段的局部累加，最后跨核归约（加法可拆）。三种归约实现并存：
1. **atomic-add 到 GM 同一位**（mat_mul_v3 MULTI_CORE_SPLIT_K / qbmm ATOMICLEAN）：各核 SetAtomicAdd 部分和，需先 prologue 清零 + SyncAll。
2. **per-core 私有 slot 两阶段归约**（mat_mul_v3 DETERMINISTIC_SPLIT_K）：每核独立 workspace slot，vector 端串行 Add，规避 atomic 非确定性，是 batch_invariant/deterministic_level>0 的落地。
3. **log-sum-exp 数值稳定合并**（FlashDecode）：各核算 S2 分片的 accumOut + lseMax + lseSum，Phase2 用 `exp(lse_i - lseMax_global) * accumOut_i` 加权求和，保证 softmax 跨核合并不溢出。

切 G（GQA group 轴）时，`gSize` 个 query group 的 Q×K^T 被劈半给相邻两 AIC，V0 中间结果经 GM 中转（三倍缓冲 + CrossCore flag）再合并，等价于把单核算 G 翻倍成两核协作算同一 S1 行的不同 G 段。切 S2（KV seq）时（FlashDecode / Sparse MLA），Q 端并行不足（BS1）时沿 S2 切摊 KV 长序列，二阶段 SyncAll 归约。切 N 时（mla_prolog Qc/Qr），N 轴局部化让后续 Rope/DynamicQuant 的向量化操作 L1 命中率提升。StreamK（batch_mat_mul_v3）让 K 子块跨核流水流动，区别于静态 SplitK 的"K 段固定绑核"。

### 为什么有效

1. **凑满核提升多核利用率**：cube 空闲 = 浪费最贵算力。950 8 核只用 4 核 = 吞吐砍半，切 K 让 8 核全跑直接翻倍。
2. **batch 一致性是确定性约束的硬上限**：`deterministic_level > 1` / `batchConsistency == BATCH_CONSISTENCY` / `GetDeterministic()==1` 时强制**不切 K**——同一 batch 的不同 token 一旦跨核分到不同 k 段，浮点累加顺序差异让 batch 间结果不可复现。这是"牺牲满核换确定性"的显式权衡，多个算子有独立守卫。
3. **小 M 大 N / BS1 场景的特殊价值**：FlashDecode 让 decode（BS1，Q 端无并行度）也能多核——传统沿 Q 分核在 BS1 时只能用 1 核，切 S2 让 KV 长序列并行。weight_quant MSD 在 k/n 差距 ≥30 倍时切 K 提 N 方向并行度。
4. **切 G/切 S 必须配套跨核数据通路**：两个 cube 协作一个 tile 时，部分结果不能走核内 L1（另一核看不到），必须经 GM + 多倍缓冲 + CrossCore flag，否则同步错乱。
5. **回避切 M 的工程复杂度**：部分算子切 K 后 mGroupNum=1 刻意回避沿 M 切的尾块/同步复杂度。

## 跨算子呈现

> trace_refs 用算子源码缩写文件名（kernel.h / split_bs.h / tiling.cpp / general.cpp / msd.cpp），实际文件多为 `<op>_<role>.<ext>`。已 trace 的给出解析后真实绝对路径，未在本工作区找到源码的标"未 trace"。

| 算子 | 类 | arch | 呈现/变体 | 触发条件 | file:line |
|---|---|---|---|---|---|
| common (attention) | attention-common | A2A3 | TilingKey 位域编码(layout/type/pa/splitKV/sparse/tree) | arch22 GenTilingKey 各位正交 | 未 trace（trace_refs 空，据簇描述） |
| flash_attention_score | attention | A2A3 | MmPolicy UNSPLITK（固定 baseM/baseN 优化 Cube，不走 splitK） | D==192 且 BNSD 且 S1/S2 全对齐 → MATMUL_POLICY_UNSPLITK | `ops-transformer_AI/attention/flash_attention_score/op_host/arch22/flash_attention_score_tiling_general.cpp:3695`（enum :228，SameAB 模板类 :3522） |
| incre_flash_attention | attention | A2A3/A5 | FlashDecode(SplitKV 多核并行 + lse 跨核规约) | `BN2*N_kv <= 0.4-0.5×核数` 且 (G==1 或 maxActualseq>=2048) | 未 trace（trace_refs 空，据簇描述） |
| incre_flash_attention | attention | A2A3/A5 | C1_V1(CV 1:1) 与按核数动态选 CV 比例 | perfMode=NORMAL 且 `B*N_kv*2<=aivNum` 且 splitKVFlag=false 且非 sysPrefix | 未 trace（trace_refs 空，据簇描述） |
| lightning_indexer | attention | A5 | splitMFlag 切 M=L0C | arch35 且 `gSize==64` 且 `sparseCount<=2048` | 未 trace（trace_refs 空，机制据簇描述） |
| mla_prolog | attention | A2A3/A5 | 切 N + dequant 流水掩盖 enableDequantOpt | INT8 全量/半量 或 FP8/HIF8 全量化 | `ops-transformer_AI/attention/mla_prolog/op_host/mla_prolog_tiling.cpp:443-450`（已 trace，旧文件已验） |
| mla_prolog | attention | A2A3/A5 | 空 tensor 短路（blockDim=1 + constexpr return） | T==0 或 B*S1==0 (EMPTY_QUERY) 或 blockNum==0 (EMPTY_CACHE) | `mla_prolog_tiling.cpp:251-258` + `mla_prolog.cpp:40-42`（据簇，未逐行重核） |
| mla_prolog | attention | A2A3/A5 | stepBatchSize tile 与 stepK=3 tail 处理 | mmCq/mmCkvKr，M 维 tile 上限 128 | `mla_prolog_tiling.cpp:419-420`（kernel `split_n.h:420-422`，未逐行 trace） |
| quant_sparse_flash_mla | attention | A2A3/A5 | Flash-Decode SPLIT_G (gSize>64)，workspace 各核独立 | FLASH_DECODE 恒 0；SPLIT_G 由 `gSize>64` 决定 | `attention/quant_sparse_flash_mla/op_host/.../tiling.cpp:666-670,721`（旧文件已验路径 `quant_sparse_flash_mla_tiling.cpp:666-670`） |
| sparse_flash_attention | attention | A2A3/A5 | FlashDecode S2 核间切分（当前未触发） | s2Loop 在 [256,512] 且 FlashDecode（splitKVFlag_ 当前恒 false） | 未 trace（trace_refs 空，据簇描述，当前为未启用代码） |
| sparse_flash_mla | attention | A5 | SPLIT_G 按相邻 AIC 劈半 gSize | A5 arch35 + `gSize>64`（halfG=ceil(gSize/2)） | `attention/sparse_flash_mla/op_host/sparse_flash_mla_tiling.cpp:2133-2135`（旧文件已验 :2129-2137） |
| mega_moe | mc2 | A2A3 | enableShuffleK（K 维切分后跨核 shuffle 累加） | arch22 Catlass BlockMmad | `ops-transformer_AI/mc2/mega_moe/op_kernel/arch22/mega_moe.h:209`（constexpr enableShuffleK=true，:245 透传 BlockMmad） |
| batch_mat_mul_v3 | nn-matmul | A2A3 | ND2NZ on-the-fly vs workspace（batch 轴切） | arch22 inner-axis 192B 奇/384B 偶/512B mod4；reject if inner>65535 | 未 trace（trace_refs 空，据簇描述 UpdateMultiBatchNd2nz:804 / CheckNd2NzOnTheFlyLimit:335） |
| batch_mat_mul_v3 | nn-matmul | A5 | Tensor-API vs Basic-API auto-select（fp32 splitK 强制 BASIC） | ASW_BASIC CheckTensorApiSupport — contiguous && non-fp32-splitK && !avoidTensorApi && DAV_3510 | `ops-nn/matmul/batch_mat_mul_v3/op_host/op_tiling/arch35/batch_matmul_v3_asw_basic_tiling.cpp:81,87-101`（fp32 K>FP32_K_SWITCH_BASE → isSplitK → BASIC_LEVEL :92-99；DAV_RESV 恒 BASIC :101） |
| mat_mul_v3 | nn-matmul | A2A3/A5 | Fixpipe 优化 + SplitN 降级 BASIC_LEVEL | N 非对齐 & 多轮(mCnt*nCnt>aicNum) & aiv=aic*2；UB 装不下 baseM*align(baseN)*stepN*cDtype*ubDB 时 CheckIsSplitN 降级 | 未 trace（trace_refs `aswt_tiling.cpp:284`，本工作区 ops-nn 无 mat_mul_v3 独立 aswt_tiling.cpp，据簇描述） |
| quant_batch_matmul_v3 | nn-matmul | A2A3/A5 | split-K + BmmDequantInitOutput 预清零 (NEED_ATOMICLEAN) | NeedAtomiClean：非 supportL0c2Out 且 N 维非 32B 对齐，或 supportL0c2Out 且 singleCoreK<kSize | `ops-nn/matmul/quant_batch_matmul_v3/op_kernel/quant_batch_matmul_v3.cpp:175-188`（INVOKE_..._SPLITK_IMPL 宏，BmmDequantInitOutput 清零）；SetScheduleMode(1) 实际在 `arch35/qbmm_streamk_tiling.cpp:1071`（非 tiling.cpp:1032-1038，簇 ref 偏移） |
| transpose_quant_batch_mat_mul | nn-matmul | A2A3/A5 | UB 分块输出（FP8 四分块写回，2 AIV 切 M 维 halfSingleM） | FP8 分支 DequantCompute，UB 受限 | 未 trace（trace_refs `asw_kernel_advanced.h:309-347`，本工作区无该算子源码，据簇描述） |
| weight_quant_batch_matmul_v2 | nn-matmul | A2A3/A5 | MSD SplitK(kBlockNum 1..6 经验搜索) | MSD perChannel int8 当 `k>13696` 或 `n>32000`；MSD perGroup int4 always(splitKFlag_=true) | `ops-nn/matmul/weight_quant_batch_matmul_v2/op_host/op_tiling/weight_quant_batch_matmul_v2_tiling_msd.cpp:129,224-284`（k/n>=30 且 !transB 起点 kBlockNum=4 :230；搜索上界 6 :234） |
| weight_quant_batch_matmul_v2 | nn-matmul | A2A3/A5 | MSD preloadTimes 白名单（cube 预载多轮 B 减 L1↔L0B 往返） | MSD non-splitK perChannel int8 | `weight_quant_batch_matmul_v2_tiling_msd.cpp:196-205`（MM_PRELOAD_TIME_MAP 按 (m,k,n,hasBias,transA,transB,aicNum) 精确给 1/2/3） |
| weight_quant_batch_matmul_v2 | nn-matmul | A2A3/A5 | DAV_2201 SetScheduleMode(1)（SyncAll 跨核同步） | MSD/MSD_GROUP PostTiling，npuArch==DAV_2201(910B) | `weight_quant_batch_matmul_v2_tiling_msd.cpp:78-82` + `weight_quant_batch_matmul_v2_tiling_msd_group.cpp:47-50` |
| mhc_post_backward | mhc | A5 | HierarchicalReduceSum 折半归约（grad_h_post 的 D 维内积，突破单次归约长度上限） | arch35 AIV，actualTileD 可能远超单次 ReduceSum 长度上限 | `ops-transformer_AI/mhc/mhc_post_backward/op_kernel/arch35/mhc_post_backward_kernel.h:411-459`（函数 :389，BLOCK_SIZE=64 :393；小 count≤64 直接 ReduceSum 快路径 :406-409；折半 Add 原地改 src :415-448，const_cast） |
| mhc_pre | mhc | A2A3/A5 | Prefill/decode split-by-M-threshold（SPLIT_BS vs SPLIT_ND） | totalLength_(=matmul M) `<=512` 走 decode K-split+SPLIT_ND，`>512` 走 prefill SPLIT_BS | 未 trace（trace_refs 空，据簇描述 SPLIT_BS/SPLIT_ND 双模板） |
| mhc_pre | mhc | A2A3/A5 | Cube partial-K accumulation via `mm.IterateAll(..., offsetNd==0?0:1)` | SPLIT_BS only（in-place 复用 hMixGm 累加器跨 ND_LENGTH=256 K-strips） | `ops-transformer_AI/mhc/mhc_pre/op_kernel/arch35/mhc_pre_split_bs.h:268`（已 trace：`mm.IterateAll(hMixGm_[outOffset], offsetNd == 0 ? 0 : 1)`） |
| mhc_pre | mhc | A5 | MicroAPI Regbase（LoadAlign/MaskReg/__VEC_SCOPE__，无 TQue 中间量） | All vector compute（kernel_base.h, split_bs.h, split_nd.h） | `mhc_pre_split_bs.h:385-417`（已 trace：AIV1Prologue __VEC_SCOPE__ 内 matmulResReg/invRmsReg/biasInReg/alphaInReg 多 live RegTensor） |
| mhc_pre | mhc | A2A3/A5 | Two-stage invRms accumulation（isFirstND Duplicate0 vs Load-partial） | V0Prologue across ND_LENGTH K-strips | `mhc_pre_split_bs.h:293-310` + `mhc_pre_split_nd.h:444-455`（据簇，未逐行 trace） |
| mhc_pre_backward | mhc | A2A3/A5 | N 分支特化 bias_grad reduce（N8 双寄存器 / N4N6 单寄存器） | kernel.h:750-756，N==8 走 VFDoV1ProcessBiasGradForN8（双 mask1=64/mask2=fusionSize-64），否则 N4N6 单 mask=fusionSize | 未 trace（trace_refs `kernel.h:750-756`，据簇 LEGAL_N_VALUES={4,6,8}） |
| mhc_pre_sinkhorn | mhc | A2A3 | Fused square-sum + matmul in cube（reserved K-split，当前死代码） | arch22 reserved K-split branch (key=1，当前不可达)；HcCubeComputeSplitK | 未 trace（trace_refs 空，据簇 host 仍算 K-split 字段但 PostTiling 强制 key=0） |
| mhc_pre_sinkhorn | mhc | A5 | Determinism override（kill K-split when deterministic_level=3） | arch35 CalcOpTiling，user 设 deterministic_level=3 | `ops-transformer_AI/mhc/mhc_pre_sinkhorn/op_host/op_tiling/mhc_pre_sinkhorn_tiling_arch35.cpp:487-494`（据簇，强制 kDimNum=1） |
| ai_infra_kv_quant_sparse_flash_attention | omni-attention | A5 | FD 两阶段 Phase1 计算 + Phase2 vec 全局归约 | A5 + isFd + !fdBypass(sumS2Size>1024) | 未 trace（trace_refs `kernel_mla.h:645-654`/`:646-648`，本工作区无该算子 arch35 kernel_mla.h，据簇描述） |
| ai_infra_sparse_flash_attention_pioneer | omni-attention | A5 | FlashDecoding 二阶段归约（KV 跨核切分，SyncAll 归约 lseMax/lseSum/accumOut） | A5 + decode(bs1 小, S2>=1024) + TND/PA_BSND | `CC4Ascend/projects/<op>/omni-ops/inference/ascendc/src/ops-transformer/attention/ai_infra_sparse_flash_attention_pioneer/op_host/ai_infra_sparse_flash_attention_pioneer_tiling.cpp:286-288`（splitKVFlag 决策：`totalBN2S1 <= aicNum_/2 ? true : false`；簇 ref `:376` 偏移到 FillTilingSplitKVMla 区，非决策点） |
| ai_infra_sparse_flash_attention_pioneer | omni-attention | A5 | PA 场景 IS_VEC_S2PHYADDR 前置物理地址计算 | A5 + PA_BSND + 非 splitKV + blockSize 幂2 + UB 够 | 未 trace（trace_refs 空，据簇 CalcVecS2PhyAddrFlag:483） |

## shape 驱动选择（阈值 + 为什么）

### SplitK（compressor/quant_compressor/mat_mul_v3/batch_mat_mul_v3/weight_quant MSD/qbmm）

- **凑满核阈值**：`dBaseNum*mBaseNum < usedCoreNum`（compressor_tiling.cpp:200）；fp32 大 K 触发 `K > FP32_K_SWITCH_BASE` 强制 splitK（batch_mat_mul_v3 asw_basic:92-99）。
- **切 K 公式**：`kBaseNum = usedCoreNum / dBaseNum`，`kBaseSize = ceil(hiddenSize / kBaseNum)` 再 16 对齐（切 K 的 size 须 16 对齐，否则 LoadData 越界）。
- **weight_quant MSD 经验搜索**：k/n>=30 且 !transB 时 kBlockNum 起点=4，for 循环搜索上界 6（65535 最大规格切 6 份后处理数据量已饱和）；singleCoreK<=12*1024（前处理基本块上限）；postProcess 反算 `singleNSize=16MB/(kBlockNum*order*m*4B)`。
- **为什么**：`dBaseNum = headDim/dBaseSize` × `mBaseNum = ceil(tokenSize/mBaseSize)` 是沿 M×D 二维能铺出的核数上限。低于物理核数 = 有核空跑，必须借第三维 K。headDim=512 实例：950 仅 8 core，dBaseSize=128 → `dBaseBlockNum=4`，4<8 → 切 K 让 `kBaseNum=8/4=2`，8 核全跑。

### StreamK（batch_mat_mul_v3 arch35）

- **阈值**：`STREAM_K_MAX_K_THRESHOLD=2000000`（fp32 K 上限，超此走 BASE 保精度）；`STREAM_K_MIN_K_THRESHOLD=8192`（K 下限，小于此静态 SplitK 更优）；`deterministic_level>1` 拒绝（batch 一致性）。
- **为什么 StreamK vs 静态 SplitK**：静态 SplitK 把 K 段固定绑核，末核 K 段小先结束空等；StreamK 让 K 子块跨核流水流动，所有核负载均衡。代价是跨核同步更复杂，故确定性场景禁用。

### FlashDecode / SplitKV（incre_flash_attention / sparse_flash_mla / quant_sparse_flash_mla / pioneer / kv_quant）

- **阈值**：`BN2*N_kv <= 0.4-0.5×核数`（IFA）或 `totalBN2S1 <= aicNum_/2`（pioneer tiling.cpp:288）；`gSize>64` 决定 SPLIT_G 位。
- **为什么**：BS1 decode 时 Q 端 B×N2 不足分核（典型 1×N2 远小于核数），切 S2 让 KV 长序列沿核分摊，把闲置核利用起来。lse（log-sum-exp）合并保证 softmax 跨核数值稳定。
- **半核 staging**：SPLIT_G 时 `v0ResTotalOffset = v0ResSize * 3 * (aicIdx >> 1)`，两个 AIC 共享一组三倍缓冲槽，槽位数减半（全核 aicNum → 半核 aicNum>>1）。
- **A2A3 禁用守卫**：A2A3(DAV_2201) 的 `IsA5Arch` 守卫强制 splitG=0，因 A2A3 AIC 数多（24）无需切 G。

### SplitN（mla_prolog）

- **阈值**：INT8 全量化且 `N>=8`，或 FP8/HIF8 全量化（mla_prolog_tiling.cpp:443-446）。
- **为什么**：mmQcQr 沿 N 切后，mmQn 之后的 Rope/DynamicQuant 等向量化操作因 N 维局部化而 L1 命中率提升。
- **FP8+MXFP8 例外**：baseN 强制 128（MmQcQrParamInit:482-484），防 L1B 被 scale 占用后扩 baseN 踩踏。

### 算力分组（mla_prolog enableGroupComputeOpt）

- **阈值**：PARTIAL 量化 + T==1 + Nkv==8 + aivNum>=16 + aicNum>=16 + cvRatio!=1（mla_prolog_tiling.cpp:436-442）。
- **为什么 BS==1**：低时延场景，Qc（D 大）用 8 核、Qr（Dr 小）用 4 核，12 cube 核满载；mmQcQr n=128 固定消除尾核。

### SPLIT_BS vs SPLIT_ND（mhc_pre）

- **阈值**：`totalLength_(=M) <= 512` 走 decode 路径（SPLIT_ND：K 轴 split + vector allreduce 归约 mmResBlockNum partials）；`> 512` 走 prefill 路径（SPLIT_BS：M 轴分核 + cube in-place accumulate via IterateAll offsetNd）。
- **为什么**：prefill M 大沿 M 分核让 cube 喂饱；decode M 小沿 K 切凑满核，代价是 vector 端 Add-reduce 多个 partial。

### 空场景短路（mla_prolog）

- **阈值**：`T==0` 或 `B*S1==0`（EMPTY_QUERY）/ `blockNum==0`（EMPTY_CACHE）。
- **为什么**：空 tensor 仍分发多核会空跑/越界，直接 blockDim=1 + kernel constexpr return 跳过全部 GEMM；EMPTY_CACHE 须 MatmulSplitN needCheckEmptyEmpty=true 旁路 mm2 否则 scatter 越界。

## 实现变体对比（A2A3 vs A5 / 算子间差异）

### K-split 归约三实现对比

| 实现 | 算子 | 同步原语 | 确定性 | 代价 |
|---|---|---|---|---|
| atomic-add 到 GM | mat_mul_v3 MULTI_CORE_SPLIT_K / qbmm ATOMICLEAN | SetAtomicAdd + SyncAll | 非确定（atomic 顺序不定） | 需 prologue 清零 + 写后 SetAtomicNone |
| per-core 私有 slot 两阶段 | mat_mul_v3 DETERMINISTIC_SPLIT_K | pingpong 双 event + vector 串行 Add | 确定（batch_invariant） | workspace 占用 ×核数 |
| GM workspace + lse 合并 | FlashDecode / sparse MLA | CrossCore flag + SyncAll | 确定（加法可换） | Phase2 vec 全局归约开销 |

### SplitG：A2A3 vs A5

| 维度 | A2A3 (arch22) | A5 (arch35) |
|---|---|---|
| 是否启用 | 禁用（IsA5Arch 守卫强制 splitG=0） | 启用（gSize>64） |
| 原因 | AIC 数多（24），无需切 G | AIC 仅 8，gSize 大时单核算不完 |
| 数据通路 | 核内 L1（CopyOutKvUb2L1） | GM 中转（CopyOutKvUb2Gm + 3buf + CrossCore flag） |

A5 切 G 的代价是必须配套跨核 GM 通路：V0 部分结果经 GM 三倍缓冲掩盖跨核搬运延迟。

### mhc_pre SPLIT_BS vs SPLIT_ND 关键差异

| 维度 | SPLIT_BS（prefill） | SPLIT_ND（decode） |
|---|---|---|
| 并行轴 | M（M 大时 cube 喂饱） | K（M 小时凑满核） |
| cube accumulate | in-place `mm.IterateAll(...,offsetNd==0?0:1)` 复用 hMixGm（split_bs.h:268） | 写独立 tempMMResGm 块，vector 端 Add-reduce |
| 适用 | baseK*N*4 装得下 L0C | K 是并行轴时强制 |

### weight_quant MSD kBlockNum 搜索 vs qbmm ATOMICLEAN

| 维度 | weight_quant MSD | qbmm ATOMICLEAN |
|---|---|---|
| 触发 | k/n>=30 经验搜索 1..6 | N 维非 32B 对齐 或 singleCoreK<kSize |
| 归约 | postProcess 反算 singleNSize | SetScheduleMode(1) 独占全核 SyncAll |
| 确定性 | GetDeterministic()==1 拒（splitk.cpp:51） | NEED_ATOMICLEAN 路径非确定 |

### mhc_pre MicroAPI（A5）vs 传统 TQue（A2A3）

A5 Regbase 路径用 `__VEC_SCOPE__` + RegTensor + LoadAlign/MaskReg + DIST_PACK_B32/DIST_UNPACK_B16（bf16↔fp32 packing），热内循环无 TQue 中间量，直接 `__ubuf__` 指针运算。代价是多 live RegTensor（AIV1Prologue 4 个 reg，split_bs.h:385-417）在 A5 上有 register pressure 风险，编译器溢出到 UB 会抵消寄存器窗口收益（无显式 reg-count 预算可见）。

### lightning_indexer splitMFlag（未 trace）

据簇：arch35 + gSize==64 + sparseCount<=2048 时切 M=L0C 提升单核 cube 利用率；`actMBaseSize<=128` 时 fallback 不切防尾块切错。本工作区无 lightning_indexer 源码可逐行核实。

## 收益

- **SplitK 凑满核**：950 headDim=512 时 D 组=4 < 8 core，切 K 让 8 核全跑，cube 利用率 50% → 100%（compressor/quant_compressor/mat_mul_v3 fp32 splitK）。
- **StreamK 负载均衡**：batch_mat_mul_v3 大 K 静态 SplitK 末核空等，StreamK 让 K 子块跨核流动消除尾核空闲。
- **FlashDecode BS1 多核**：decode 单 query 传统只能用 1 核，切 S2 让 KV 长序列并行（IFA/sparse MLA/pioneer/kv_quant）。
- **SplitG 翻倍有效核**：gSize>64 时半核 split 让 M 维并行度 ×2（sparse_flash_mla/quant_sparse_flash_mla）。
- **SplitN 提升 L1 命中**：mla_prolog 切 N 让向量化操作局部化。
- **weight_quant MSD k/n>=30 切 K**：提 N 方向并行度，经验搜索 1..6 上限。
- **算力分组满载 12 cube 核**：mla_prolog BS1 场景 Qc8+Qr4 不留空核。
- **空 tensor 短路**：blockDim=1 跳过全部 GEMM，避免空跑/越界开销。
- **mega_moe enableShuffleK**：K 维切分后跨核 shuffle 累加减少末核空闲。
- **mhc_pre SPLIT_BS in-place accumulate**：跨 ND_LENGTH=256 K-strips 复用 hMixGm，省 N 次 workspace 拷贝。

## 负优化条件

- **deterministic_level>1 / batchConsistency==3 / GetDeterministic()==1 强切 K**：破坏 batch 间一致性。batch_mat_mul_v3 StreamK 在 `:72` 拒绝；weight_quant SPLIT_K(`splitk.cpp:51`)/CUSTOM_NZ_SPLITK(`custom_nz_splitk.cpp:83`)/MSD_GROUP(`msd_group.cpp:71`) 全 IsCapable 拒；mhc_pre_sinkhorn deterministic_level=3 强制 kDimNum=1（`tiling_arch35.cpp:487-494`）。
- **fp32 大 K 强 StreamK**：超 STREAM_K_MAX_K_THRESHOLD=2000000 走 BASE 保精度（`basic_streamk_tiling.cpp:38-44`），hf32 旁路。
- **weight_quant kBlockNum 超 6**：后处理 workspace 爆 + 同步开销反噬；k/n<30 倍强切 K 反降并行度。
- **weight_quant k/n 差距大但 transB=true**：DoMSDGeneralOpTiling 只在 `transB==false` 时 kBlockNum 起点=4（msd.cpp:230），transB=true 强切收益不同。
- **gSize<=64 仍切 G**：核间同步开销（CrossCore flag 配对、GM 中转延迟）> 收益。各算子均用 gSize>64 守卫。
- **A2A3 切 G**：AIC 数足够，切 G 反而增同步开销。IsA5Arch 守卫强制 splitG=0。
- **mla_prolog 非 BS1 大 batch 算力分组**：group 后 mm4BlockNum 不足，算力浪费（split_n.h:291-304 须修正 vectorCoreNum 防越界）。
- **mla_prolog FP8+MXFP8 AFullLoad**：scale 占 L1B，全载会 L1 溢出。
- **lightning_indexer splitMFlag + actMBaseSize<=128**：尾块切错，须 fallback。
- **mhc_post_backward HierarchicalReduceSum 原地改 srcLocal（const_cast）**：当前调用点（:360-361 tempLocal 是临时 Mul 结果）安全；若未来复用 srcLocal 归约后值会读到被改写值。
- **transpose_quant_batch_mat_mul UB 分块 offsetL0c/offsetPtScale 越界 / 2 AIV 写重叠 output row**：mSizeForOnce 算错或 M 切重叠即撕裂写。
- **mega_moe enableShuffleK 单核 K tile**：K 不可分或单核 K tile 时无收益。
- **quant_batch_matmul_v3 N 已对齐且 K 不切强加 ATOMICLEAN**：多一次 GM 写零开销。

## debug 失效模式（related_negopt AC-0xx）

簇 related_neg_optimization 涉及本簇的失效模式：

- **AC-016 mixed_aic_aiv_coreidx_crosscore_hang**：MIX AIC/AIV 下 `GetBlockIdx()` 不是业务稳定 core id，必须 `aiCoreIdx = GetBlockIdx()/GetSubBlockNum()`。本簇 sparse_flash_mla / quant_sparse_flash_mla / kv_quant / pioneer（KERNEL_TYPE_MIX_AIC_1_2，1C2V）/ mhc_post_backward / mhc_pre_sinkhorn / weight_quant / transpose_quant_batch_mat_mul（flag 6/8 + FLAG_ID_MAX=16 偏移）的 MIX 跨核切分路径全覆盖。SplitG 半核配对时 `aicIdx >> 1` 与 flag 配对强耦合，flag 不配对直接超时挂死。pioneer V_TEMPLATE 4×flag 头尾配对（kernel_mla.h:1277-1280/1344-1348），FD 二阶段 SyncAll 受 resident capacity（8 核）约束，超容量会 hang（见 AC-016）。
- **AC-005 gm_forward_fence_sparse_attention**：GM→UB→GM 连续转发缺 MTE2_MTE3/MTE3_MTE2/FIX_MTE2 fence 致首拍错位。本簇 sparse_flash_mla / quant_sparse_flash_mla / kv_quant / sparse_flash_attention / pioneer V_TEMPLATE V0 MergeKv 多段 GM↔UB 转发路径全覆盖。修复补 HardEvent fence，勿用 PipeBarrier<PIPE_ALL> 替代。
- **AC-017 vcv_workspace_datacopy_handoff**：kv_quant IS_SPLIT_G 路径 V0 出核 GM（v0ResGmBuffers）。若用大量标量 GM SetValue/GetValue 同步会成瓶颈，须用 DataCopy 批量 + flag；maxS2LoopCnt 不正确递减 → 尾部 CrossCoreWaitFlag 空等 hang。
- **AC-038 fetch_eventid_inner_loop_wrap**：核内 SetFlag/WaitFlag 必须配对闭合，early-return/tail/inactive-core 分支都要维护 event table。本簇切 K/G 后尾核/空核分支多最易漏；pioneer cube 6 个 L1 eventId + 2 个 L0AB eventId（service_cube_mla.h:178-188），PreloadPipeline 每轮重复用固定 eventId，状态不闭合（Mmad 未消费完又 SetFlag）会 WAIT on UNSET hang。
- **AC-001 workspace_per_core_allocation**：workspace 须按物理核数 + coreGroupNum 分区。SPLIT_G 时槽位减半（aicNum>>1）须保证不重叠；qbmm singleOffset=Max(singleTimeM,baseM)*Max(singleTimeN,baseN)*4 按 blockIdx 偏移规避（bf16.h:90-92）；mhc_pre_sinkhorn K-split partial mm/rms 按 (mBlkDimIdx,kBlkDimIdx) stride（m_k_split_arch35.h:153-156）。
- **AC-012 multi_task_pipeline_drain**：MTE3 异步写回后复用 UB 需反向 MTE3_V 依赖。本簇 SPLIT_G 三倍缓冲 pingpong 复用路径覆盖；weight_quant CUSTOM 分支多 task tasksPerCore>1 须 Process() 末尾 PipeBarrier<PIPE_ALL> 或 PIPE_MTE3，单 task 测通上线 → 多 task 稀疏 mismatch 0.26%-0.7%。
- **AC-021 int8_cube_n_c0_alignment**：INT8 Cube N/K tiling 必须按 C0=32 对齐，只按 16 对齐致尾列错位，失败集中在小 N（N=16/48）。qbmm W8A8 int8 cube 路径 UpdateSmallMTbeTiling baseN 走 64 步进规避。
- **AC-029 bias_fp32_preconvert_c2v_epilogue**：bf16 bias 加上后 mismatch，应先转 fp32 连续再让 AIV 消费。qbmm pertoken_opt.h:455 CastBias2Fp32 即此模式。
- **AC-011 cast_bf16_roundmode**：Cast float->bf16 必须显式 roundMode（CAST_RINT），CAST_NONE 对 float->half 可对 float->bf16 失败。qbmm 多处 Cast(biasFp32, oriBiasBf16, CAST_NONE) 需检查目标类型；mhc_post_backward 两处（arch35 CAST_RINT、arch22 CAST_ROUND）均正确。
- **AC-008 datacopypad_blocklen_byte_alignment**：DataCopyPad blockLen 按 32B 字节对齐，非对齐尾块致行丢弃。mat_mul_v3 fixpipe/VecNZ2ND 非对齐 N 输出路径；transpose_quant_batch_mat_mul scale/dequant 写回；mhc_post_backward channelStride 计算。
- **AC-025 half_zn_b_load_channelsize_k_reduction_truncation**：WeightNz + half(c0 沿 N) + reduction K > free N 时 LoadNzL1ToZnL0B_2B channelSize=N 致只归约前 16 行 K-fractal。weight_quant NZ perChannel/perGroup 小 N 场景需警惕。
- **AC-019 vcv_1c2v_tile_split_dynamic_quant**：per-token 归约不可跨 AIV partial split。transpose_quant_batch_mat_mul FP8 按 M row 切 2 AIV 不重叠正确，若改 1C2V 把 K 归约切到两 AIV 各算 partial max 即撕裂读/精度错。
- **AC-045 mix_multi_entry_function_key_metadata_mismatch**：单 cpp 多 __global__ MIX entry 致 host func_key 与 AIC/AIV metadata 不匹配，输出只剩 cube raw。qbmm/pioneer 单 entry 内按 TPL 分发规避。
- **AC-027 fp16x2 / HF32 precision wall**：cube matmul HF32 模式下 L0B 把 fp32 weight 舍到 bf16 mantissa，迭代算法（如 Sinkhorn）放大近零相消致 max_rel 高。mhc_pre_sinkhorn x@phi 高风险。
- **AC-034 fp32_epilogue_multiply_order**：多因子乘序（scale * perTokenScale * acc）不可预合并。transpose_quant_batch_mat_mul VFDoDequant 逐步乘正确；mhc_pre_sinkhorn ProcessPre MulABLastDimBrcInline(rsrqt)->Muls(scale)->Add(bias) 须与 golden 完全一致。
- **stream_k stale fingerprint**：batch_mat_mul_v3 TilingKey 经 GET_TPL_TILING_KEY 编码，kernel binary stale 致 constexpr 分支选错 kernel 类。debug 验 OP_LOGI 的 tilingKey hex vs 编译模板参数，重装 op-api .so。
- **fdBypass 双重判定（kv_quant A5 FD 分支）**：host IsFlashDecode/FlashDecodeSplitBalanced 已按 effectiveS2Size>=1024 决 splitKV，但 kernel InitCalcParamsEach 重新 sum 全 batch effectiveS2 并按 >1024 判 fdBypass。host 与 actual_seq_len 不一致会 fdBypass=true→Phase2 直接 return 致 splitKV workspace 已分配却未归约。debug 看到 FD 路径走了却结果错，先查 fdBypass。
- **mhc_pre MIX_AIC_1_2 cross-core flag sync ordering**：split_bs.h SYNC_V2C=0x1/SYNC_C2V=0x2/SYNC_C2V1=0x3 与 split_nd.h SYNC_V0toV0=0x1/SYNC_V0toC=0x2/SYNC_CtoC=0x3/SYNC_CtoV1=0x4 flag-id 不同，配错致 cube hang 或 stale partial。
- **mhc_pre hasResi 极性反转**：host GetTilingKey 的 hasResi_ 与 kernel HAS_RESI enum（MHC_PRE_HAS_RESI=0, MHC_PRE_NO_RESI=1）语义相反，翻转致 kernel 跳过 hRes 路径，hRes GM 未写 = 垃圾。
- **mhc_pre_sinkhorn AC-016 Stage1 arch22 脆弱点**：CrossCoreSetFlag 在 loop top 无条件调用（:97-98）先于 per-task WaitFlag，尾 task 跳过内层 block 即破坏 Set/Wait 对。debug 症状：kernel hang / watchdog kill / 无异常。
- **mla_prolog 专属**：empty-tensor-tilingkey-confusion / group-compute-needs-1to2 / sync-flag-counter-overflow / v1-tilingkey-vs-v1-kernel-template-param-mismatch（无 AC 编号）。

## 硬件约束（ini 真值）

> 规格原始数字只认 `AscendC_platform/*.ini`。下列为本簇设计依赖的硬件事实，未逐一回查 ini 字段标注"据簇/未回查 ini"。

- **950 (DAV_3510 / arch35) AIC = 8**：本簇 SplitK/SplitG/FlashDecode 的核心驱动——8 核太少，headDim=512 时 D 组=4 喂不满；A5 sparse MLA gSize>64 时单核算不完须劈半。（据簇 hardware_essence，未回查 ini）
- **910B (DAV_2201 / arch22) AIC ≈ 24**：A2A3 无需切 G 的原因。（据簇，未回查 ini）
- **910_93 (非 DAV_2201)**：误开 SetScheduleMode(1) 可能破坏调度；910B（DAV_2201）漏开 → SyncAll 死锁/超时（weight_quant msd.cpp:78-82 / msd_group.cpp:47-50）。
- **mla_prolog 算力分组强制 aicNum=16/aivNum=32**：mla_prolog_tiling.cpp:441-442 硬编码，对应 AIV>=16 + AIC>=16 硬件前提。
- **L1 容量约束 AFullLoad 阈值**：split_n.h:1046-1047 INT8_AFULLLOAD_MAX_MSIZE / BF16_AFULLLOAD_MAX_MSIZE 据簇 int8 m<=64、bf16 m<=32，超阈值 L1 溢出。（具体 byte 值未回查 ini）
- **K 切 16 对齐**：compressor_tiling.cpp:203 / quant_compressor_tiling.cpp:214 `kBaseSize = kAlignSize/16*16`，硬约束来自 LoadData2D 对 K 轴 16 对齐要求。（未回查 ini L0B 对齐字段）
- **mhc_post_backward 单次 ReduceSum 长度上限**：驱动 HierarchicalReduceSum 折半归约设计（actualTileD 可能远超上限），BLOCK_SIZE=64 是快路径阈值。（据簇，未回查 ini ReduceSum max length）
- **pioneer A5 AIC 8 核 resident capacity**：FD 二阶段 SyncAll 受 8 核约束，超容量 hang。（据簇 AC-016，未回查 ini）
