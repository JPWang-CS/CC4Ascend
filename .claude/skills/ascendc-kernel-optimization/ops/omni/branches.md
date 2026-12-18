# omni 类 TilingKey 分支总表

跨 5 算子的 TilingKey / dispatch 模板 / 选择条件 / trace。按算子分组。

trace 真源：`omni-ops/inference/ascendc/src/ops-transformer/{matmul|attention}/ai_infra_*/op_host/op_tiling/` 设 key，`op_kernel/*.cpp` 读 key。

约定：
- `key 设：file:line` 指 host tiling 调 `SetTilingKey(...)` 或 `GET_TPL_TILING_KEY(...)`
- `key 读：file:line` 指 kernel 入口 `TILING_KEY_IS(...)` 或 `ASCENDC_TPL_SEL` / `constexpr if`
- "未 trace" = trace JSON 的 untraced 字段明确标注的项，不编

---

## ai_infra_matmul（基准，稠密 GEMM）

### A2A3（arch22，910B/910_93，`__CCE_AICORE__<220`）

6 维 TilingKey（LOADMODE/SPLITCOREMODE/FIXOPTI/MIXND2NZ/SPECIALOPT/FP32ADDMM，tiling_key.h:55-69）。A2A3 受限模板（kernel.cpp:187 #if）：仅 BASE_FULLLOAD + BASE_SPLIT_K + BASE_FIXOPTI + MIXND2NZ∈{TRUE,FALSE} 两组合（tiling_key.h:71-87，无 K_SHIFT/AL1/BL1/SPLITK 选项）。

| 分支 | TilingKey 字段 | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| BASE 全载 + MIXND2NZ_TRUE | LOADMODE=BASE(0) ∧ SPLITCORE=BASE(0) ∧ FIXOPTI=BASE(0) ∧ MIXND2NZ=TRUE(0) | DoTilingKey 默认（base_tiling.cpp:1975-1989）；99% 大中 shape | `AiInfraMatmulBaseKernel<...,AiInfraMatmulBaseBlock, MM_CFG_VEC_ND2NZ>` | 设 base_tiling.cpp:1975 GET_TPL_TILING_KEY；读 ai_infra_matmul.cpp:187-191 → base_kernel.h:28/Process:150 |
| BASE 全载 + MIXND2NZ_FALSE | 同上 MIXND2NZ=FALSE(1) | 同上 | `AiInfraMatmulBaseKernel<..., MM_CFG_NO_PRELOAD>` | 同上 |
| SPECIALOPT=K_SHIFT(1)（死分支） | SPECIALOPT=ENABLE_K_SHIFT | host 无 set 路径（DoTilingKey 仅 batchInvariant==true 时强制 BASE，无 ENABLE 路径） | `MM_CFG_K_SHIFT` 模板存在但 host 不产 key | 未 trace：kernel.cpp:204 模板存在 host 不可达（对齐 MEMORY mm-determinism-batch-invariant-pr：当前 no-op） |

### A5（arch35，950/950x，`__CCE_AICORE__>=220`，supportL0c2out）

| 分支 | TilingKey 字段 | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| BASE 全载（默认） | 同 A2A3 BASE 组合，MIXND2NZ∈{TRUE,FALSE} | DoSelectTiling TilingCalcSelect::ALL 全 miss → 默认兜底 | `AiInfraMatmulBaseKernel<...,AiInfraMatmulBaseBlock, MM_CFG_NO_PRELOAD>` | 设 base_tiling.cpp:1975；读 kernel.cpp:201-221（默认兜底 :220）|
| AL1_FULLLOAD | LOADMODE=AL1_FULLLOAD(1) | DoAL1FullLoadTiling:1604：supportL0c2out ∧ aType==DT_FLOAT ∧ !isATrans ∧ isBTrans ∧ !SupportForceGrpAccForFp32；m≤16 ∧ 16<n≤16*aicNum ∧ k≥4096 ∧ k%(512/4)==0；al1Size≤l1Size-bl1Size-biasSize | `MatmulBaseKernelAL1FullLoad<..., MM_CFG_MDL>`（l1_full_load.h:135，A 走 TSCM/A1 Que DataCopy2L1 直入） | 设 base_tiling.cpp:1143 DO_CACL_TILING_ENABLE(DoAL1FullLoadTiling) → kernel.cpp:209-211 |
| BL1_FULLLOAD | LOADMODE=BL1_FULLLOAD(2) | DoBL1FullLoadTiling:1648：!SupportForceGrpAccForFp32；validMK = m>16*max(k,n) ∧ k≤256；supportNd2NzOnTheFly n∈SUPPORT_ND2NZ_GM2L0{32,64,96,128,160,192,224,256,384} | `MatmulBaseKernelBL1FullLoad`（kernel.cpp:212-214） | 设 base_tiling.cpp:1144 → DoBL1FullLoadTilingBase/CoreSplit:1700/1746 |
| CvpBase 并行 nd2nz | MIXND2NZ=TRUE_PARALLEL(2) | DoBL1FullLoadTiling 命中 + MIXND2NZ_TRUE_PARALLEL；bf16/fp16 m∈[30848,98048] n=k=512 transB（CoreSplit 固定优化） | `AiInfraMatmulCvpBaseKernel`（cvp_base_kernel.h，CrossCoreWaitFlag(V_NOTIFY_C) 等 AIV 完成 nd2nz） | 设 DoBL1CoreSplitFullLoadTiling:1746；读 kernel.cpp:215-218 |
| NeedSolveFixBound ALIGNOUT | FIXOPTI=BASE_ENABLE_ALIGNOUT(1) | DoBL1FullloadWithFixpipeTiling:1556：supportL0c2out ∧ !supportL12BtBf16 ∧ n<256 ∧ fixpipeBound(k≤256 ∧ n%(256/cDtypeSize)!=0) ∧ m≥aicNum*512；force BL1_FULLLOAD+ALIGNOUT | 复用 BL1_FULLLOAD kernel，FIXOPTI 维度切 ALIGNOUT（tiling_key.h:177-200），GetWorkspaceSize 加 ALIGNOUT workspace（base_tiling.cpp:2002-2010） | 设 base_tiling.cpp:1142 → NeedSolveFixBound:1772 → kernel.cpp:212-214 |
| NeedSolveFixBound VEC_NZ2ND_UNALIGNOUT | FIXOPTI=VEC_NZ2ND_UNALIGNOUT(2) | 同上 + aType==FLOAT ∧ k%c0==0 ∧ n≤192 ∧ !nd2nzA ∧ !isATrans（升级 :1593-1598） | 同上 UNALIGNOUT 模板（vector NZ2ND 去对齐） | 同上 |
| SPLITCOREMODE 非 BASE 全系（死分支） | SINGLE_CORE_SPLIT_K(2)/NKM(5)/GM_TO_L1(6)/MULTI_CORE(4)/DETERMINISTIC(3) | host 无 set 路径：tilingEnableSplitCore 全文仅赋 BASE（base_tiling.cpp 7 处 + common.h:132）；AiInfraMatmul 仅注册 1 模板 prio0 | tiling_key.h:201-282 声明 + arch32/sc_splitk_block.h 文件存在但 host 不可达 | 未 trace：疑似继承自 GemmV3 共享 tiling 框架的死代码或预留给 BatchAiInfraMatmul/GemmV3 节点类型（GetDtype:225/GetShape:362 区分）|

注：SPECIALOPT=K_SHIFT / FP32ADDMM=ENABLE / SPLITCOREMODE 非 BASE 全系为死分支（详见 untraced）。

---

## ai_infra_kv_quant_sparse_flash_attention（MLA-absorb KV 量化稀疏注意力）

8 维 TilingKey（FLASH_DECODE/HAS_SINK/PAGE_ATTENTION/LAYOUT_T/KV_LAYOUT_T/TEMPLATE_MODE/META_DATA/IS_VEC_S2PHYADDR，template_tiling_key.h:32-41）。

### A2A3（arch32，910b/910_93）

| 分支 | TilingKey 字段 | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| dtype dispatch | (无独立 key 维，编译期 dtype 实例化) | fp16+int8 / bf16+int8 | `AiInfraKvQuantSparseFlashAttentionMla<QSFAType<...>>`（kernel.cpp:205-226 else；arch32 kernel_mla.h:53） | 读 kernel.cpp:205-226 |
| TEMPLATE_MODE 恒 V_TEMPLATE | TEMPLATE_MODE=V_TEMPLATE(1) | perfMode_ 默认 V_TEMPLATE_MODE（tiling.cpp:285 硬编码，无外部入口） | V_TEMPLATE 多一步 MergeKv（KV 合并 nope+rope+scale 到 GM 再 matmul） | 设 tiling.cpp:264；读 arch32 kernel_mla.h:89 + PreloadPipeline:1385 if constexpr(TEMPLATE_MODE==V_TEMPLATE) MergeKv |
| FLASH_DECODE | bit0 | totalBN2S1 <= aicNum/2 → splitKVFlag_=true（tiling.cpp:294） | arch32 fdService.SfaBlockVecFlashDecode（flashdecode.h:32）由 vectorService FlashDecode（kernel_mla.h:215）驱动 | 设 tiling.cpp:259；读 kernel.cpp:111 → arch32 kernel_mla.h:90 |
| HAS_SINK | bit1 | key_sink/value_sink 非空且 sinkNumber=128 | sinkNum constexpr | 设 tiling.cpp:253；读 kernel.cpp:112 |
| PAGE_ATTENTION | bit2 | kvLayout==PA_BSND | QSFAType::pageAttention | 设 tiling.cpp:255-257；读 kernel.cpp:113 |
| LAYOUT_T / KV_LAYOUT_T | 4bit × 4bit | layout_query ∈{BSND,TND}；layout_kv ∈{BSND,TND,PA_BSND}；非 PA 时必须==LAYOUT_T | GetS2SizeForBatchContinuous vs ForPageAttention | 设 tiling.cpp:251-252；读 kernel.cpp:114-115 |
| META_DATA | bit6 | meta_data 非空 size==1024 | InitCalcParamsFromMetaData（kernel_mla.h:642） | 设 tiling.cpp:295；读 kernel.cpp:117 |

注：IS_VEC_S2PHYADDR 仅 A5。TEMPLATE_MODE=C_TEMPLATE 实为死代码（perfMode_ 不可改，kernel.cpp:205 编译但 tiling 永不产 key）。

### A5（arch35，950，`__CCE_AICORE__==310`）

| 分支 | TilingKey 字段 | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| dtype dispatch 4 组合 | (编译期 dtype) | bf16+fp8e4m3 / bf16+hifloat8 / fp16+fp8e4m3 / fp16+hifloat8 | `KvQuantSparseFlashAttentionPioneerMla<CubeBlockType,VecBlockType>`（kernel.cpp:143-201） | 读 kernel.cpp:140-201 |
| FLASH_DECODE（A5 真生效） | bit0=1 | 仅 TND+PA_BSND ∧ bs1<=0.5*coreNum ∧ effectiveS2Size>=1024 才 IsFlashDecode（tiling.cpp:359-378）；kernel 二次判 sumS2Size>1024 才真进 FD 否则 fdBypass | FlashDecodeSplitBalanced（tiling.cpp:380-401）+ vec 核 FlashDecodeCompute 二阶段 SyncAll 归约 | 设 tiling.cpp:259；读 arch35 kernel_mla.h:226-244（fdBypass 判定）|
| IS_VEC_S2PHYADDR | bit7=1 | A5+PA_BSND+非FD+blockSize 幂2+sparseBlockCount>=128+UB<=PHYADDR_UB_SIZE(248KB)（tiling.cpp:482-508，#ifdef USE_ASCEND950 才生效） | vecBlock.GetKVPhyAddr（__simd_vf__ 预算 PA 物理地址） | 设 tiling.cpp:482 CalcVecS2PhyAddrFlag；读 kernel.cpp:118 → arch35 kernel_mla.h:211 |

---

## ai_infra_sparse_flash_attention_pioneer（稀疏 MLA-absorb + PA/FD/sink/rope）

10 维 TilingKey（HAS_SINK/FLASH_DECODE/IS_KROPE_SEPARATED/PAGE_ATTENTION/LAYOUT_T/KV_LAYOUT_T/TEMPLATE_MODE/META_DATA/IS_VEC_S2PHYADDR/OP_MODE，template_tiling_key.h:37-49）。host GenTilingKey（tiling.cpp:229-255）填值，kernel 入口（kernel.cpp:146-264）按槽位实例化。

### A2A3（arch22，910b1）

| 分支 | TilingKey 字段 | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| OP_MODE=RL_XT | OP_MODE=RL_TEMPLATE(0) | InitParams:277-280：(batch_invariant && sinkNumber==0 && !existMetaData_) \|\| (!batch_invariant && sinkNumber==0 && isKropeSeparated && !existMetaData_) | `SFA_OPRL_IMPL(AiInfraSparseFlashAttentionPioneerMlaRl<half/bf16>)`（kernel_mla_rl.h:34；service_cube_mla_rl.h:259 'QP 4buff 改 2buff, sink 常驻'） | 设 tiling.cpp:280；读 kernel.cpp:214/239 if(OP_MODE==RL_TEMPLATE) |
| OP_MODE=NORMAL | OP_MODE=NORMAL(1) | 其余（has-sink / 无 rope 分离 / meta_data 存在） | `SFA_OP_IMPL(AiInfraSparseFlashAttentionPioneerMla<half/bf16>)`（kernel_mla.h:34） | 设 tiling.cpp:280；读 kernel.cpp:226 |
| FLASH_DECODE（A2A3 不真生效） | bit1 | A2A3 Split() 不调 FlashDecodeSplitBalanced（tiling.cpp:348 #ifdef USE_ASCEND950 包裹） | arch32 fdService.SfaBlockVecFlashDecode（flashdecode.h:32）由 vectorService FlashDecode（kernel_mla.h:215）驱动 | 设 tiling.cpp:244；注：A2A3 此分支实际不触发 |
| HAS_SINK / PAGE_ATTENTION / LAYOUT_T / KV_LAYOUT_T / META_DATA | bit | 同 kv_quant 算子 | 同上 dispatch | 设 tiling.cpp:237-250；读 kernel.cpp:113-117 |
| TEMPLATE_MODE 恒 V | TEMPLATE_MODE=V(1) | InitParams:271 sparseBlockSize<=4 → V_TEMPLATE 否则 'C_TEMPLATE not supported anymore' | V 模式 4 次 CrossCoreSetFlag/WaitFlag 头尾配对（ProcessBalance:1277-1280,1344-1348） | 设 tiling.cpp:249；读 arch32 kernel_mla.h:1377-1380 |

### A5（arch35，950）

| 分支 | TilingKey 字段 | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| 单一 Regbase | (OP_MODE 恒 NORMAL，A5 kernel.cpp 无 OP_MODE 分支) | A5 恒走 NORMAL 入口 | `SparseFlashAttentionPioneerKernelMla<CubeBlockType,VecBlockType>`（kernel_mla.h:51） | 读 kernel.cpp:181/:196 SFA_OP_IMPL |
| FLASH_DECODE（A5 真生效） | bit1=1 | A5+TND+PA_BSND+bs1<=FD_BN_RATIO(0.5)*coreNum+effectiveS2>=IS_FD_LIMIT_SIZE(1024)（tiling.cpp:355-374） | Process:638 if constexpr(isFd) → SyncAll→InitFDBuffers→FlashDecodeCompute（service_vector_mla.h:1785）二阶段归约 | 设 tiling.cpp:376 FlashDecodeSplitBalanced；读 arch35 kernel_mla.h:638 |
| IS_VEC_S2PHYADDR | bit7=1 | A5+PA_BSND+非 splitKV+blockSize 幂2+UB<=248KB（tiling.cpp:483-508） | vec 侧预算 BS1×sparseBlockCount int64 物理地址写 workspace | 设 tiling.cpp:483 CalcVecS2PhyAddrFlag；读 kernel.cpp:118 |
| IS_KROPE_SEPARATED | bit2 | hasKeyRope_=isKropeSeparated（A2/A3 不支持 key_rope，A5 K_D=512 时支持） | arch35 CopyToL1Nd2Nz nope(512)+rope(64) 分段 | 设 tiling.cpp:236；读 kernel.cpp |

注：ACL_SEL 仅允许 3 组合（PA(TND/BSND × PA_BSND) / 无 sink 无 PA TND×TND / 无 sink 无 PA BSND×BSND，template_tiling_key.h:53-94）。

---

## ai_infra_recurrent_gated_delta_rule（循环门控 Delta 规则，单模板）

| 分支 | TilingKey | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| 唯一分支 | 0（恒定） | DoLibApiTiling 显式写死 tilingKey_=0（tiling.cpp:115） | `RGDR<inType=bfloat16_t, outType=bfloat16_t>`（arch22/ai_infra_recurrent_gated_delta_rule.h:44-67） | 设 tiling.cpp:115；读 ai_infra_recurrent_gated_delta_rule.cpp:24-39（KERNEL_TYPE_AIV_ONLY 纯 Vector，无 TilingKey 读取）|

设计原因：本版 state 锁 BF16 + 单 arch22（无 arch35），无 dtype 维也无 arch 维需要 TilingKey 编码。optional 输入(g/gk/numAcceptedTokens) 的有无通过 tilingData 字段 hasGama/hasGamaK/hasAcceptedTokens 在 kernel 内 if 判断（GetOptionalInput tiling.cpp:556-578），不进 TilingKey。

注：本 omni-ops 版仅 A2A3（op_def.cpp:87-88 只注册 ascend910b/ascend910_93）。上游 ops-transformer_AI 版有 TILING_KEY_RGDR_FP32_STATE/BF16_STATE + arch35 _apt，本版无（trace 标 untraced）。

---

## ai_infra_kv_rms_norm_rope_cache（RMSNorm+RoPE+KV cache write）

DS（A2A3）+ Regbase（A5）两套 tiling class，prio 顺序 + IsCapable 竞争。

### A2A3（arch22，910B1/B2，DS prio=1000，ds_tiling.cpp:644）

DS TilingKey 由 5 维（cache_mode / methodMode / isCutT / quantMode / isMTP）组合产 1xxx-5xxx。

| 分支 | TilingKey | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| NORM no-quant | 1000 / 1001(+MTP) | methodMode==V2 ∧ !isCutT_ ∧ !PA ∧ quantMode==NONE；+isMTP_(seqLen>1) | `KernelAiInfraKvRmsNormRopeCacheB16MTP<false>`（b16_mtp.h:23） | 设 ds_tiling.cpp:574-606；读 kernel cpp:98-109 |
| NORM + static quant | 1010 / 1011(+MTP) | methodMode==V2 ∧ !isCutT_ ∧ !PA ∧ quantMode>NONE | `KernelAiInfraKvRmsNormRopeCacheB16MTPQUANT<false>`（b16_mtp_quant.h） | 设 ds_tiling.cpp:578-583；读 kernel cpp:110-127 |
| PA no-quant | 2000 / 2001(+MTP) | !isCutT_ ∧ isPagedAttention_（PA/PA_BNSD attr） | `KernelAiInfraKvRmsNormRopeCacheB16MTP<true>`（PA 特化） | 设 ds_tiling.cpp:574-575；读 kernel cpp:134-139 |
| B1SD CutT no-quant | 3000(NORM)/3001(PA) | isCutT_(Skv==Srope 或 batchSize>4*coreNum_ 强制) | `B16MTP<isPA>`（token-head 折叠分核） | 设 ds_tiling.cpp:502-572；读 kernel cpp:140-151,185-193 |
| B1SD NORM quant | 3010 | methodMode==V2 ∧ isCutT_ ∧ !PA ∧ quantMode>NONE | `KernelAiInfraKvRmsNormRopeCacheB16BNSDQUANT<false>` | 设 ds_tiling.cpp:566-567；读 kernel cpp:185-193 |
| PA_BLK_NZ | 4000(no-q)/4010(q) | cache_mode=PA_BLK_NZ | `B16PABLKNZ` / `QuantB16PABLKNZ`（NZ scatter） | 设 ds_tiling.cpp:479-487；读 kernel cpp:152-157/194-202 |
| PA_NZ | 4001(no-q)/4011(q) | cache_mode=PA_NZ | `B16PA<PA_NZ_NO_QUANT>` / `B16PANZQUANT` | 设 ds_tiling.cpp:469-477；读 kernel cpp:203-208/158-166 |
| PA_BLK_BNSD | 5000(no-q)/5010(q) | cache_mode=PA_BLK_BNSD | `B16PA<PA_BLK_BNSD_NO_QUANT>` / `B16PABLKBNSDQUANT` | 设 ds_tiling.cpp:459-467；读 kernel cpp:209-214/167-175 |
| PA BNSD quant（含 pertile128） | 5001(NONE)/5011(STATIC+10)/5031(PERTILE_128+20)/5021(c8) | PA ∧ inputQuantMode!=NONE；TilingKeyAttachQuantStat | `B16BNSDQUANT<true>` / `B16PA<PA_BNSD_NO_QUANT>` / `B16PAC8` | 设 ds_tiling.cpp:451-455,397-403；读 kernel cpp:176-184/215-226 |

注：V1（methodMode==0，kv 含 Dv+Dk，D=576）不可量化。isCutT_ 强制覆盖（batchSize>4*coreNum_）是绕 MTP 无 tailcore 缺陷的临时设计（ds_tiling.cpp:507-511，代码注释自承 'temporary lazy design'，已知性能劣化点）。

### A5（arch35，950/950x，Regbase）

| 分支 | TilingKey | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| FullLoad（D 全载） | 10000（固定，FULL_LOAD_BASE_TILING_KEY） | IsCapable()=isRegbase_（full_load_tiling.cpp:43-46），prio=2000；ubFactor>0（D 装得下） | `AiInfraKvRmsNormRopeCacheRegbaseFullLoad`（arch35 regbase_full_load.h:24），Regbase MicroAPI D 全载 WholeReduce | 设 full_load_tiling.cpp:398；读 kernel cpp:77-84 |
| Recompute（D 二分累加） | 20000（固定，NON_FULL_LOAD_BASE_TILING_KEY） | FullLoad 失败（ubFactor<=0 返 GRAPH_PARAM_INVALID）才走，prio=3000 | `AiInfraKvRmsNormRopeCacheRegbaseRecompute`（arch35 regbase_recompute.h），FindNearestPower2 折叠 reduce | 设 recompute_tiling.cpp:300；读 kernel cpp:85-93 |

注：A5 KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY)，`__NPU_ARCH__==3510` 时 SetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL>(0) 关溢出模式（cpp:69-76）。

---

## shape→tile 关键阈值汇总（跨算子，已 trace file:line）

### ai_infra_matmul

| 阈值 | 值 | 用途 | trace |
|---|---|---|---|
| SMALL_SHAPE_THRES / LOWER | 256 / 128 | m<256 ∨ n<256 触发 DoSmallShapeTiling 压 baseM/N 到 128 | common.h:55 / base_tiling.cpp:47 |
| basicBlockBaseM | l0CSize==256KB→256 else 128 | baseM cap | DoBasicTiling:610 |
| baseN cap | BASIC_BLOCK_SIZE_256=256 | baseN 上限 | host_util.h:51 |
| baseK | BASIC_BLOCK_K_256_BYTE=256/dtypeSize | 基本块 | base_tiling.cpp:40-44 |
| AL1_FULLLOAD 门 | m≤16 ∧ 16<n≤16*aicNum ∧ k≥4096 ∧ k%128==0 | fp32 GEMV 长序列 | DoAL1FullLoadTiling:1616-1618 |
| BL1_FULLLOAD validMK | m>16*max(k,n) ∧ k≤256 | B 小可全载 | DoBL1FullLoadTiling:1666 |
| BL1 CoreSplit | m∈[30848,98048] ∧ n=k=512 ∧ transB ∧ !transA ∧ ND ∧ !bias | 固定 bf16/fp16 FFN 投影 shape | DoBL1FullLoadTiling:1657-1691 |
| NeedSolveFixBound | n<256 ∧ fixpipeBound ∧ m≥aicNum*512 | fixpipe 瓶颈补 workspace | base_tiling.cpp:1772-1789 |
| OptimizeBasicKernelStepK | baseM*baseN==32768 ∧ baseK==64 ∧ aicNum==24 | stepKa 8→4 错峰，仅 A2A3 24 核 | base_tiling.cpp:720-793 |
| ND2NZ on-the-fly 白名单 | n∈{32,64,96,128,160,192,224,256,384} | 硬件 GM2L0 直接 NZ | base_tiling.cpp:46（SUPPORT_ND2NZ_GM2L0） |
| ND2NZ_ON_THE_FLY_LIMIT | 65535 | K 上界 stride 风险 | common.h:60 |

### omni-attention（两算子共用）

| 阈值 | 值 | 用途 | trace |
|---|---|---|---|
| splitKVFlag（A2A3） | totalBN2S1 <= aicNum/2 | BN2S1 任务少于核数一半沿 S2 切 | tiling.cpp:294 |
| IsFlashDecode（A5） | qLayout==TND && kvLayout==PA_BSND && bs1<=0.5*coreNum && effectiveS2>=1024 | decode 长 KV 序列 | tiling.cpp:369-378 |
| FlashDecodeSplitBalanced | splitNum=ceil(effectiveS2/256)，splitNum*bs1<=aicNum | 每核至少 2 块防碎片 | tiling.cpp:380-401 |
| fdBypass（kernel 二次判） | sumS2Size>1024 才真 FD | host tiling 与 actual_seq_len 不符防护 | arch35 kernel_mla.h:242-244 |
| mBaseSize | A2A3=128 / A5 s1BaseSize=64 | MLA gSize 常见倍数 | kernel_mla.h:96 / service_vector_mla.h:60 |
| sInnerSize（A2A3） | 默认 512；sink/splitKV 强制 512 | UB 占用大固定避溢出 | tiling.cpp:318-333 |
| PHYADDR_UB_SIZE | 248KB | vecS2PhyAddr UB 预算上限 | tiling.cpp:42 |
| gSize 白名单 | A2A3={1,2,4,8,16,32,64,128}；A5={1,2,3,4,6,8,12,16,24,32,48,64}（A5 Regbase 去掉 128 加 12/24） | MLA 多头共享 KV | tiling.cpp:1343-1354 |
| sparseBlockSize | [1,16] 且 2 的幂；block_size 16 对齐且被其整除 | sparse token/block wise | tiling.cpp:845-853 / 1457-1468 |
| FD_BN_RATIO / IS_FD_LIMIT_SIZE / FD_S2_LIMIT_SIZE | 0.5 / 1024 / 256 | FD 触发与切分 | tiling.cpp:355-401 |
| VF 分档（A5） | EQ_128 / GT_0_LTE_64 / GT_64_LTE_128 × isUpdate(首/续) | softmax 编译期常量化 | service_vector_mla.h:768-850 |
| sink token | 前 128 固定（key_sink D=576, value_sink D=512） | learnable sink | CheckKeySink tiling.cpp:1022-1034 |
| qHeadDim/kHeadDim/vHeadDim | 576/656/512（当前不可泛化） | MLA-absorb 维度 | tiling.cpp:1356-1362 |
| pre/next_tokens | INT64_MAX（无局部窗） | sparse_mode 仅 0/3 | tiling.cpp |

### recurrent_gated_delta_rule

| 阈值 | 值 | 用途 | trace |
|---|---|---|---|
| TilingKey | 恒 0 | 无 shape 驱动分支 | tiling.cpp:115 |
| vStep 下界 | <8 报错（'shape is too big'） | UB 装不下被拒 | tiling.cpp:634-637 |
| MAX_MTP | 8（每 batch token 数上界，UB 按 8 分配） | MTP/spec-decode | arch22:24 |
| Dk/Dv 上界 | 512 | host 校验 | tiling.cpp:301-309 |
| Nk/Nv 上界 / Nv%Nk | 256 / ==0 | GQA 兼容 | tiling.cpp:283-320 |
| BF16_NUM_PER_BLOCK / FP32_NUM_PER_BLOCK | 16 / 8 | alignK=Ceil(Dk,16)*16 | arch22:24-25 |
| REPEAT_LENTH / MAX_REPEAT_TIME | 64 / 255 | MatVecMul Vector 指令 tile | arch22:239-242 |
| BUFFER_NUM | 1（time-recursive 强依赖） | 无双缓冲空间 | arch22:22 |

### kv_rms_norm_rope_cache

| 阈值 | 值 | 用途 | trace |
|---|---|---|---|
| DS prio | 1000 | A2A3 Membase | ds_tiling.cpp:644 |
| FullLoad prio / Recompute prio | 2000 / 3000 | A5 Regbase 顺序 + fallback | full_load_tiling.cpp:416 / recompute_tiling.cpp:318 |
| D 固定硬约束（A2A3） | dk=64, dv=512(V1)/192(V2), kv=576(V1)/v=128(V2) | RMS_NORM_LENGTHS | ds_tiling.cpp:34-39,435-448 |
| UB 170KB 阈值 | needUbSize=174080 | UB≥阈值→ubFactor=16(V1)/32(V2) else 1 | ds_tiling.cpp:524-530 |
| numBlocks 上限 | 65535（MAX_BLOCK_DIM） | CutB batchSize 上限 | ds_tiling.cpp:541-543 |
| FullLoad 失败门 | (ubSize-1024-kScaleUb-vScaleUb-gammaUb-ropeWsp)/(2*inUb+2*cosSinUb+2*outUb+rmsNormWsp)<=0 | D 全载 UB 装不下 | full_load_tiling.cpp:378-386 |
| Recompute ubFactor | floor((ub-1024-32-2048)/(11*2*dtypeSize)) | D 分块二分累加预算 | recompute_tiling.cpp:264-266 |
| numHead | V1 限 1，V2 限{1,2,4,8} | base_tiling.cpp:288-294 | base_tiling.cpp:288-294 |
| BATCHES_FOR_EACH_CORE | 4 | CutB 每核 batch 数 | ds_tiling.cpp |

注：trace 标 untraced 的项——ascend910_93 走 IsAdvancedSocVersion 哪条分支未实跑验证；omni-ops 版 recurrent_gated_delta_rule 无 A5（仅 A2A3）；A5 950PR/9599 与 950x UB 差异未 trace；kv_rms_norm 各 NZ/BNSD 量化模板 Process 内部 scatter 实现细节（仅 trace dispatch 与 InitBuffer）；ACLGraph 适配（get_max_workspace/.out/_infer_output）V2/V3 差异未 trace；recurrent 的 TilingBaseClass 完整生命周期（IsCapable/GetPlatformInfo 虚函数调度）未深入 trace。
