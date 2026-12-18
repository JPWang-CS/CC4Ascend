# other 类 TilingKey 分支总表

跨 6 算子的 TilingKey / dispatch 模板 / 选择条件 / trace。按算子分组。

trace 真源：
- 四类 nn-matmul GEMM：`ops-nn/matmul/${op}/op_host/op_tiling/` 设 key，`op_kernel/*.cpp` 读 key
- allto_all_matmul：`ops-transformer_AI/mc2/allto_all_matmul/op_kernel/{,arch22,arch35}/`
- attention-common：`ops-transformer_AI/attention/common/op_kernel/` + 各消费算子 FIA/FA/PFA 自带 op_host

约定：
- `key 设：file:line` 指 host tiling 调 `SetTilingKey(...)` 或 `GET_TPL_TILING_KEY(...)`
- `key 读：file:line` 指 kernel 入口 `ASCENDC_TPL_SEL` 或 if-constexpr 串匹配
- "未 trace 到" = trace JSON 明确标 untraced 的项

---

## mat_mul_v3（GEMM base，aclnnMatmul/Mm/Addmm/InplaceAddmm/MatmulWeightNz/AddmmWeightNz）

### A2A3（arch22，6 维模板：LOADMODE·SPLITCOREMODE·FIXOPTI·MIXND2NZ·SPECIALOPT·FP32ADDMM）

| 分支 | TilingKey 字段 | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| BASE 全载 | `LOADMODE=BASE_FULLLOAD(0)` | DoCommonTiling 兜底（base_tiling.cpp:1405-1416 顺序试三全载失败） | `MatmulBaseKernel<...,MatmulBaseBlock,MM_CFG_NO_PRELOAD>` | 设 base_tiling.cpp:2799 GET_TPL_TILING_KEY；读 mat_mul_v3.cpp:256 |
| AL1 全载 | `LOADMODE=AL1_FULLLOAD(1)` | CheckAL1FullLoad：!cubeBound & !fixpipe & nCnt>aicNum & aL1+bias<3/4·L1(aswt_tiling.cpp:45-77) | `MatmulBaseKernelAL1FullLoad(MM_CFG_MDL)` | 设 base_tiling.cpp:1879 DoAL1FullLoadTiling；读 mat_mul_v3.cpp:186-187 |
| BL1 全载+fixpipe | `LOADMODE=BL1_FULLLOAD(2)`+`FIXOPTI=BASE_ENABLE_ALIGNOUT` | CheckBL1FullLoad：!cubeBound & mCnt>aicNum & bL1+bias<3/4·L1(aswt_tiling.cpp:79-103) | `MatmulBaseUnalignedNKernel/MatmulBaseAToNZWithBL1FixpipeKernel` | 设 base_tiling.cpp:1831 DoBL1FullloadWithFixpipeTiling；读 mat_mul_v3.cpp:272/282 |
| 单核切 K | `SPLITCOREMODE=SINGLE_CORE_SPLIT_K(2)` | IsSupportSingleCoreSplitK：K=1536(DeepSeekV3 pref)&M%128&N%128&(N>>M,M=384) 或 K≥SPLIT_K_THRES(base_tiling.cpp:2318) | `MatMulSingleCoreSplitKKernel` + GM_TO_L1 变体 | 设 base_tiling.cpp:2463 DoSingleCoreSplitKTiling；读 mat_mul_v3.cpp:212/217/219 |
| 确定性切 K | `SPLITCOREMODE=DETERMINISTIC(3)` | ShouldUseDeterministic：fp32 & M≤64 & N≤64 & K≥MIN_SPLITK_MN64(base_tiling.cpp:2646) | `MatMulKernelDeterministicSplitK`(per-core 私有 slot 两阶段归约) | 设 base_tiling.cpp:2667；读 mat_mul_v3.cpp:242/295 |
| 多核切 K | `SPLITCOREMODE=MULTI_CORE(4)` | fp32fp32 & !ATrans & BTrans & 单轮 & SupportMultiSplitK(base_tiling.cpp:747) | `MatMulMultiCoreSplitK`(仅 fp32) | 设 base_tiling.cpp:2533 SupportMultiSplitK；读 mat_mul_v3.cpp |
| NKM/GM_TO_L1 | `SPLITCOREMODE=NKM(5)/GM_TO_L1(6)` | 33 算法 step=3，MN·tileK·L2Cache<0.65·L2(IsSupportSingleCoreSplitSmallK base_tiling.cpp:2312) | `MatMulSingleCoreSplitKKernel` 的 NKM/GM_TO_L1 子模板 | 设 base_tiling.cpp:2421/2423/2425；读 sc_splitk_kernel.h / gm_to_l1.h |
| fixpipe 非对齐 | `FIXOPTI=VEC_NZ2ND_UNALIGNOUT(2)` | N>128 & N%16!=0(base_tiling.cpp:1863/1872/2632) | `MatmulBaseAToNZWithBL1FixpipeKernel` + vec nz2nd | 设 base_tiling.cpp:2811/2894/2899；读 mat_mul_v3.cpp:282 |
| MIX ND2NZ 头部 | `MIXND2NZ=TRUE(0,V_HEAD)` | supportL0c2out & (nd2nzA\|\|nd2nzB) & !supportL12BtBf16(GetMixNd2nzType base_tiling.cpp:2285) | `MatmulBaseUnAlignedKernel(MM_CFG_VEC_ND2NZ)` | 设 base_tiling.cpp:2285；读 mat_mul_v3.cpp:174 |
| MIX ND2NZ 并行 | `MIXND2NZ=TRUE_PARALLEL(2,CVP)` | 同上 + 内轴 256-512B(base_tiling.cpp:2623 ND2NZ_THRES) | `MatmulCvpBaseKernel`(Cube-Vector-Parallel 双流) | 读 mat_mul_v3.cpp:281 |
| K 轴错峰 | `SPECIALOPT=K_SHIFT(1)` | AOE enable，仅 NZ×NZ(tiling_key.h:117) | `MatmulBaseKernel(MM_CFG_K_SHIFT)` | 设 TranslateAoeTiling；读 mat_mul_v3.cpp:196/208 |
| FP32 addmm | `FP32ADDMM=TRUE(1)` | IS_ND_NZ_FP32=false 的 GemmV3 base(tiling_key.h:286-294 #else 分支唯一 ENABLE) | `GemmV3 Base Kernel`(FP32_ADDMM_ENABLE) | 设 base_tiling.cpp:2803 固定 FALSE；读 mat_mul_v3.cpp:288 |

### A5（arch35，7 维模板：API_LEVEL·A_TRANS·B_TRANS·BATCH_MODEL·MODEL·FULL_LOAD·L0C2OUT_MODEL）

| 分支 | TilingKey 字段 | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| BASIC_ASWT | `MODEL=BASIC(0)`+`API_LEVEL=BASIC/HIGH` | 兜底（priority 末位，aswt_tiling.cpp:28 注册） | `MatMulActKernel`(BASIC) / `MatMulBasicKernel`(TENSOR Blaze) | 设 aswt_tiling.cpp:356 GetTilingKey；读 mat_mul_v3.cpp:129/161 |
| TENSOR API 升级 | `API_LEVEL=TENSOR(2)` | isMatmul & !isAvoidTensorApi & IS_BLAZE(devkit≥9.0)(aswt_tiling.cpp:317) | Blaze `MatMulBasicKernel/MatMulBFullLoadTensorKernel/MatMulAL1FullLoadKernel` | 设 aswt_tiling.cpp:317-331；读 mat_mul_v3.cpp:111-119 layoutA/layoutB |
| A/B 全载 | `FULL_LOAD=A(1)/B(2)/AB(3)` | DoAL1/DoBL1FullLoad(aswt_tiling.cpp:138/212)，判据同 A2A3（L1<3/4 & 非cubeBound & 单轴cnt>核数）| `MatMulActKernel<A/B_FULL_LOAD_MODE>` / `MatMulAL1FullLoadTensorKernel` | 设 aswt_tiling.cpp:208/280；读 mat_mul_v3.cpp |
| BASIC_STREAM_K | `MODEL=STREAM_K(1)` | deterministic≤1 & ND & aiv=aic·2 & (SK or DPSK)(streamk_tiling.cpp:139) | `MatMulStreamKKernel`(Blaze, L0C2Out::ON_THE_FLY/ND_FIXPIPE_1_2) | 设 streamk_tiling.cpp:163；读 mat_mul_v3.cpp:192/203/224 |
| SK_SPLIT_K | `MODEL=SK_SPLIT_K(7)` | DPSK: MN 256对齐 & K≥max(8192,aicNum·128B)/dtype & totalMN%aic!=0 & 余数≤aic/2(streamk_tiling.cpp:31) | `MatMulStreamKSplitKKernel` | 设 streamk_tiling.cpp；读 mat_mul_v3.cpp:203 |
| K_EQUAL_ZERO | `MODEL=K_EQUAL_ZERO(2)` | !bias & K==0(k_equal_zero_tiling.cpp:27) | `MatMulInputKEqZeroClearOutput`(AIV only) | 设 k_equal_zero_tiling.cpp；读 mat_mul_v3.cpp:258 |
| TO_MUL | `MODEL=TO_MUL(3)` | isForceGrpAccForFp32 & (M==1\|\|N==1) & fp32(to_mul_tiling.cpp:27) | `MatMulToMulActKernel`(GEMV→vector mul) | 设 to_mul_tiling.cpp；读 mat_mul_v3.cpp:339 |
| TO_MULTI_MUL | `MODEL=TO_MULTI_MUL(4)` | !ATrans & BTrans & !bias & fp32(to_multi_mul_tiling.cpp:27) | `MatMulToVectorActKernel`(batched gemv) | 设 to_multi_mul_tiling.cpp；读 mat_mul_v3.cpp:344 |
| ND_FIXPIPE_1_1/1_2 | `L0C2OUT_MODEL=ND_FIXPIPE_1_1(1)/1_2(2)` | K≤256 & M≥256 & 多轮 & N·cDtype%128!=0 & >256(非对齐) & aiv=aic·2(GetL0C2OutDav3510 tiling_helper.cpp:164) | `MatMulFixpipeOptiActKernel/TensorKernel`(Blaze L0C2Out) | 设 aswt_tiling.cpp:336；读 mat_mul_v3.cpp:263/271/301 |

注：BATCH_MODEL 维（tiling_key_public.h:25-32 的 8 值）host 选择逻辑 GetTilingKey 各处固定，iter-batch/broadcast 路径在本算子 tiling 注册表未出现（可能由 fusion_pass 上层处理，未 trace）。

---

## batch_mat_mul_v3（BMM，aclnnBatchMatMul/WeightNz/Addbmm/Baddbmm/Einsum）

### A2A3（arch22，5 维模板：MULTIBATCHL1FULLLOAD·MULTIBATCH·LOADMODE·ISMULTIBATCHOUT·MIXND2NZ）

| 分支 | TilingKey 字段 | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| BASE common | `MIXND2NZ_FALSE`(全 false) | DoCommonTiling 兜底；TuneBaseMKN 选 baseMNK，L0C 32768B cap(base_tiling.cpp:494-541) | `BatchMatMulCommonKernel+CommonBaseBlock,MM_CFG_VEC_ND2NZ` | 设 base_tiling.cpp:1333 DoTilingKeyCustom；读 batch_mat_mul_v3.cpp:166 |
| UnalignCommon | `MIXND2NZ_TRUE` | CheckNd2NzOnTheFlyLimit：innerSizeA/B>65535(base_tiling.cpp:335-340)，DoLibApiTiling:366 先于 Common | `BatchMatMulUnalignedKernel+MatmulBaseBlock,MM_CFG_NO_PRELOAD` | 设 base_tiling.cpp:1333；读 batch_mat_mul_v3.cpp:174 |
| AL1/BL1 全载 | `LOADMODE=AL1/BL1_FULLLOAD` | DoL1FullLoadTiling:991；AL1: aNoBatch & aSize·2≤totalL1 & (bSize≥L1·aicNum\|\|bBatch≥4·aicNum)(base_tiling.cpp:1015-1017) | `CommonKernel+CommonBaseBlock+BmmCopyAL1/BL1 callback` | 设 base_tiling.cpp:1333；读 batch_mat_mul_v3.cpp:186-187/193-194 |
| MultiBatch | `MULTIBATCH_TRUE` | DoMultiBatchTiling:621；equalBatch & iterBatch>1(=FloorDiv(L1,(alignM·K+K·N)·dtype+bias))(base_tiling.cpp:643) | `BatchMatMulMultiBatchKernel` / Unaligned+MM_CFG_MULTI_BATCH_OUT(:207/:219) | 设 base_tiling.cpp:1333；读 batch_mat_mul_v3.cpp:201 |
| MultiBatchOut | `ISMULTIBATCHOUT_TRUE` | DoMultiBatchOutTiling:599；batchOutCnt=l0CSize/(baseN·baseM·dbL0C·4)>1 & batchC>1000 & singleCore≤base & not(n==1&&m==1)(base_tiling.cpp:606-614) | `BatchMatMulMultiBatchKernel,MM_CFG_MULTI_BATCH_OUT` | 设 base_tiling.cpp:1333；读 batch_mat_mul_v3.cpp:213 |
| MultiBatchL1FullLoad | `MULTIBATCHL1FULLLOAD_TRUE` | DoMultiBatchL1FullLoadTiling:735；equalBatch & !bias & bBatch==1 & aBatch≥2；IsMultiBatchAL1FullLoad:687 白名单(1500,1,128) fp32 transB | `BatchMatMulMultiBatchFullLoadKernel+Block` | 设 base_tiling.cpp:1333；读 batch_mat_mul_v3.cpp:235 |
| Vector 退化 | `LOADMODE=VECTOR_FULLLOAD`(AIV-only) | CheckVectorComputationCondition:1259；DAV_2201 only & transA=false & transB=true & 3≤dims≤6 & B 2nd-last==1 & M,K≤8 & fp32+ND & batch no broadcast | `BatchMatmulVectorKernel`(batch_mat_mul_v3_vector.h:25) | 设 base_tiling.cpp:1296 PostTiling blockDim=coreNumber；读 batch_mat_mul_v3.cpp:228 |

### A5（arch35，7 维模板：BATCH_API_LEVEL·BATCH_A_TRANS·BATCH_B_TRANS·BATCH_ITER_MODEL·BMODEL·BATCH_FULL_LOAD·BATCH_L0C2OUT_MODEL）

DAV_3510 11 策略按 priority（tiling_strategy.h:39-48，first IsCapable wins）：

| 分支 | priority | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| K_EQUAL_ZERO | 0 | K==0 & !bias | `MatMulInputKEqZeroClearOutput`(AIV) | 设 basic_tiling.cpp / k_equal_zero_tiling.cpp；读 batch_mat_mul_v3.cpp:351 |
| TO_MUL | 1 | K==1 & batchC≥128 & N∈(VL/dtype,256/dtype] & N%256!=0 & UB fits | `BatchMatMulToMulActKernel`(AIV) | 设 matmul2mul_tiling.cpp:26；读 batch_mat_mul_v3.cpp:344 |
| STREAM_K | 2 | K≥max(8192,aicNum·256/dtype) & batchC·mCnt·nCnt≤aicNum/2 & deterministic≤1；fp32 K>2M 拒 | `MatMulStreamKActKernel+MatMulL0C2Out` | 设 basic_streamk_tiling.cpp:25；读 batch_mat_mul_v3.cpp:253/260 |
| MERGE_BATCH_BASICAPI | 3 | batchC≥4·aicNum & K aligned≥64 & m≤n & no bias | `BatchMatMulActMergeBatchKernel` | 设 mergebatch_basicapi_tiling.cpp:25；读 batch_mat_mul_v3.cpp:338 |
| ITER_BATCH_BROADCAST_BASICAPI | 4 | hasBroadcastAxis<MAX_BATCH_DIM & 非连续 view(TENSOR_LEVEL Blaze) | `BatchMatMulIterBatchBroadcastKernel` | 设 iterbatch_broadcast_basicapi_tiling.cpp:25；读 batch_mat_mul_v3.cpp:277 |
| ITER_BATCH_BASICAPI | 5 | ND & batchBias≤1 & equalBatch；GetL0C2OutFlagDav3510(:30) N 非对齐+aiv=2·aic→ND_FIXPIPE_1_2 | `BatchMatMulActIterBatchKernel+MatMulL0C2Out::ON_THE_FLY/ND_FIXPIPE_1_2` | 设 iterbatch_basicapi_tiling.cpp:51；读 batch_mat_mul_v3.cpp:247/332(MIX_AIC_1_2) |
| ITER_BATCH | 6 | ND & batchBias≤1 & equalBatch & iterBatch>1 & formulateBalanceRate≥0.8(iterbatch_tiling.cpp:108) | `BatchMatMulMultiBatchKernel+MM_CFG_MULTI_BATCH_OUT_SING_BIAS` | 设 iterbatch_tiling.cpp:24(DAV_3510 only)；读 batch_mat_mul_v3.cpp:325 |
| AL1_FULL_LOAD_BASIC | 7 | batchA≤1 & m≤256 & batchBias≤1 & alignMatA·2≤L1 & (alignMatB≥L1·aicNum\|\|batchB·ceilDiv(N,256)≥4·aicNum) | `MatMulAL1FullLoadKernel`(Blaze) / AswKernel+AL1 callback | 设 asw_al1_full_load_basic_tiling.cpp:26；读 batch_mat_mul_v3.cpp:314 |
| BL1_FULL_LOAD_BASIC | 8 | batchB≤1 & n≤256 & batchBias≤1 & alignMatB·2≤L1 & (alignMatA≥L1·aicNum\|\|batchA·ceilDiv(M,256)≥4·aicNum) | `MatMulBFullLoadTensorKernel` / MatMulActKernel+B_FULL_LOAD | 设 asw_bl1_full_load_basic_tiling.cpp:29；读 batch_mat_mul_v3.cpp:236/221 |
| ASW_BASIC | 9 | equalBatch & fp16/bf16(或 NZ)；fp32 splitK when k>FP32_K_SWITCH_BASE 强制 BASIC | `BatchMatMulAswKernel+BatchMatMulAswBlock,MM_CFG_NO_PRELOAD` | 设 asw_basic_tiling.cpp:28；读 batch_mat_mul_v3.cpp:199-203/303(TENSOR Blaze) |
| BASE | 999 | NZ 兜底 | 同 ASW_BASIC NZ 路径 | 设 tiling_strategy.h:39-48 |

注：BatchMatMulV3AswBroadcastKernel（arch35/batch_mat_mul_v3.cpp:292 引用）的 IsCapable/shape-gate 未 trace（asw_broadcast.h 未打开）；DAV_RESV 5 元素子集（supportMmadS8S4 → A8W4 int8 cube）的 int8-quant 专属 kernel 行为未 trace 超过注册层。

---

## quant_batch_matmul_inplace_add（QBMMIA，A5-only，inplace add 融合）

量化场景分流（dtype 优先）：MX = IsMxQuant(a/b∈{E4M3,E5M2} & scale/pertoken=E8M0 & isMxPerGroup, helper.h:188) + batchC==1；HIF8 = IsHiFloat8TTQuant(a/b=HIF8 & scale/pertoken=FP32 & isDoubleScale & isPerTensor, helper.h:196) + base.IsCapable。

| 分支 | TilingKey 字段 | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| MX-Blaze WITH_MMAPI | `ATRANS·BTRANS·KERNELTYPE=0`(TPL_NO_VEC_EPILOGUE_WITH_MMAPI) | MX & batchC==1 & isAFullLoad_=false(GetKernelType mx:69) | `QbmmiaMxTensorApiKernel<...,NDExtLayoutPtn,0>`(qbmmia_mx_tensor_api_blaze.h:24) | 设 mx_basic_api_tiling.cpp:76 GetTilingKey；读 quant_batch_matmul_inplace_add.cpp:140 |
| MX-Blaze A_FULL_LOAD | `KERNELTYPE=1`(TPL_NO_VEC_EPILOGUE_CUSTOM_GMTOAL1) | isAFullLoad_=true：单核A≤l1Size/2 & mBlockCnt<4 & aicNum%mBlockCnt==0 & totalBlockCnt>aicNum & batchC==1(mx:372)；repeatA/totalLoad>0.20 强制保持 | 同上 `Blaze::Gemm::A_FULL_LOAD_MODE`(blaze:34 模板参) | 设 mx_basic_api_tiling.cpp:73；读 cpp:143 |
| MX-Blaze WITHOUT_BATCH | `KERNELTYPE=2`(TPL_NO_VEC_EPILOGUE_WITH_MMAPI_WITHOUT_BATCH) | MX & IsTensorapiCapable()(devkit≥9.1, tiling_util.h:90) & isAFullLoad_=false & batchC==1 | `QbmmiaMxWithoutBatchTensorApiKernel<...,0>`(qbmmia_mx_without_batch_tensor_api_blaze.h:25) | 设 mx_basic_api_tiling.cpp:87 useWithoutBatchTilingData_；读 cpp:132 |
| MX-Blaze WITHOUT_BATCH+A_FULL_LOAD | `KERNELTYPE=3` | KERNELTYPE=2 + isAFullLoad_=true | 同上 `A_FULL_LOAD_MODE` | 设 mx_basic_api_tiling.cpp:70；读 cpp:136 |
| MX-Cmct 回退 | 同上 KERNELTYPE=0/1 | IS_BLAZE=false(devkit<9.0) 回退 | `QbmmiaMxBasicApiKernel`(qbmmia_mx_basic_api_cmct.h:25) | 读 cpp:148/151(死代码，当前交付环境 devkit≥9.1) |
| HIF8 T-T Cube-Cmct | `KERNELTYPE=0/1`(强制 ATRANS=1,BTRANS=0) | HIF8 & base.IsCapable(cube_basic_api_tiling.cpp:37) | `QbmmiaCubeBasicApiKernel<...,ColumnMajor,RowMajor,RowMajorAlign,0>`(qbmmia_cube_basic_api_cmct.h:27) | 设 cube_basic_api_tiling.cpp:65 GetTilingKey；读 cpp:157/162 |

注：CheckDtype(helper.h:213) 强制 transA=true/transB=false → 运行时只走 ATRANS=1,BTRANS=0 唯一组合，其余 3 种转置组合编译产物存在但永不命中。inplace add 融在 cube fixpipe（BlockEpilogueEmpty + QuantMmBatch<...,true>），无 vec epilogue。

---

## quant_batch_matmul_v4（aclnnQuantMatmulV5，多量化模式）

### 顶层 dispatch（QuantBatchMatmulV4TilingFunc，按 SoCVersion 三选一）

| SoCVersion | registerList | trace |
|---|---|---|
| 910B/910_93/KIRINX90 | {MSD=2, PERBLOCK=3, PERGROUP=4} | tiling_registry.cpp:62-72 |
| 950 & supportMmadS8S4 | {LUT=5} | :62-72；supportMmadS8S4 来自 TilingParseForQuantBatchMatmulV4(:102-104) 查 Intrinsic_mmad 含 s8s4 |
| 其余(arch35 DAV_3510) | {BASIC_PERBLOCK=0, PERGROUP_ARCH35=6, BASIC=1} | :62-72 |

### A2A3（5 维位域：TRANS·QUANT_TYPE·OPTION_ATTRS·WEIGHTNZ·KERNEL_TEMPLATE_TYPE）

| 分支 | TilingKey 字段 | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| MSD A8W4 (K_C/K_G) | `QUANT_TYPE=K_C/K_G`+MSD_BASIS | MSD prio=2；IsCapable(msd_tiling.cpp:595)：K≤29576，K_G 时 groupSize==256 & K%groupSize==0，K_C 时 groupSize==0；x1=INT8 x2=INT4 x1Scale=FLOAT x2Scale=UINT64 yOffset=FLOAT | `QuantBatchMatmulV4Msd<int4b_t,int4b_t,float,yType,quantType,bTrans,weightNz>` | 设 msd_tiling.cpp:515-521 GetTilingKey(MSD_BASIS)；读 quant_batch_matmul_v4.cpp:67-97 |
| Perblock A8W8 G-B | `QUANT_TYPE=PER_TILE/MX`+PERBLOCK_BASIS | PERBLOCK prio=3；AnalyzeAttrs(perblock_tiling.cpp:78-117)：groupSizeK=N=128 M=1，transA=false transB=true；x1=x2=INT8 scale=FP32 y=BF16 | `QuantBatchMatmulV4Perblock<int8_t,int8_t,float,float,float,bfloat16_t>` | 设 perblock_tiling.cpp；读 cpp:98-110 |
| Pergroup A4W4 MX | `QUANT_TYPE=MX`+PERGROUP_BASIS | PERGROUP prio=4；AnalyzeAttrs(pergroup_tiling.cpp:180-205)：groupSizeK==256；K%1024==0 N%256==0 bias=null；x1=x2=INT4 offset=FP16 y=FP16 | `QuantBatchMatmulV4Pergroup<int4b_t,int4b_t,float,float,DTYPE_Y>` | 设 pergroup_tiling.cpp:133-138 GetTilingKey(MX+PERGROUP_BASIS not_trans)；读 cpp:112-124 |

### A5（arch35，同 5 维位域，加 LUT_ASW/LUT_AL1FULL 模板类型）

| 分支 | priority | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| BASIC_BLOCK A8W8 G-B | BASIC_PERBLOCK=0 | DAV_3510 & INT8/INT8/FP32/FP32/BF16 & groupSizeM=1 K=N=128(adaptive_sliding_window_basic_api_v4_tiling.cpp:117-147)；强制 aivNum==2·aicNum(CheckCoreNum :335-346) | `QbmmCmctPertileKernel`(CMCT Cube-Vector) | 设 :348-354 GetTilingKey(PER_TILE+LUT_ASW)；读 arch35/cpp:130-144(CMCT_PRETILE_INT8_INT8_BF16) |
| PERGROUP arch35 int4 K-G 非对称 | PERGROUP_ARCH35=6 | DAV_3510 & groupSizeK==256 transA=false transB=true & INT4/INT4/FP32/FP32/y∈{FP16,BF16}/x2Offset=FP16 & K%1024==0 N%256==0 bias=null(pergroup_arch35_tiling.cpp:199-219) | 同 `QbmmCmctPertileKernel`(4 trans→4 layout) | 设 pergroup_arch35_tiling.cpp:472-479 GetTilingKey(INT4_ASYMMETRICAL+LUT_ASW)；读 arch35/cpp:130-144 |
| LUT_ASW/AL1FULL | LUT=5(supportMmadS8S4 平台) | x2Table 必须存在(isLut 强制 asw_tiling.cpp:127)；禁 AB/B 全载(:247-259) | `MatMulASWKernel/MatmulAswKernelAL1FullLoad`(复用 V3 arch35) | 设 arch35/asw_tiling.cpp:345-351 GetTilingKey(LUT_ASW/AL1FULL)；读 arch35/cpp:202-216(__FIXED_POINT_ONLY_CUBE_TO_L0C__ 分支) |
| PER_CHANNEL/MX Regbase | BASIC=1(默认路径) | __FIXED_POINT_ONLY_CUBE_TO_L0C__==0 且非 CMCT_PRETILE 特化；QUANT_TYPE==PER_GROUP 或 MX | `QuantBatchMatmulV4PerChannelKernel` via InvokeWeightQuantBmmOpImpl | 设 kernel；读 arch35/cpp:178-189 + perchannel.h:23-388 |
| INT4_ASYMMETRICAL 两阶段 | (同 PERGROUP_ARCH35 key) | CMCT_PRETILE_INT4_INT4_ASYMMETRICAL==1(x1=x2=INT4 scale=FP32)；QUANT_TYPE==INT4_ASYMMETRICAL | `QbmmInt4ToInt8Preprocess`(AIV) → `QuantBatchMatmulV4Pergroup<int8_t,int8_t,...>` | 读 arch35/cpp:146-177(preprocess 在 userWS) |

注：fusion pass `quant_batch_matmul_v4_to_v3_fusion_pass.cpp/.h` 图编译期把 V4 融合成 V3(ND 路径) 当 V4 输入/量化模式落在 V3 能力域内（未 trace 触发条件）。

---

## allto_all_matmul（MC2，AlltoAll+permute+matmul 融合）

### A5（arch35，5 维模板：QUANTMODE·X2TRANSPOSE·DTYPEBIAS·ISSMALLK·COMMTYPE）

三种 tiling 类按 quant_mode 准入（TilingRegistryArch allto_all_matmul_tiling.cpp:31-33）：

| 分支 | TilingKey 字段 | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| NON_QUANT (FP) | `QUANTMODE=NON(0)`+X2TRANSPOSE·DTYPEBIAS·ISSMALLK=false·COMMTYPE | AllToAllFpMatmulTilingBase prio0 DAV_3510(fp_matmul_tiling_base.cpp:33-42)；ISSMALLK 固定 false(:232) | `AlltoAllMatmulArch35<Scheduler,SchedulerContext,TilingData>` + FP pipeline | 设 fp_matmul_tiling_base.cpp:232-251 GetTilingKey；读 arch35/allto_all_matmul_apt.cpp:103-106/114-124(FP_IMPL) |
| KC 动态量化 (FP8) | `QUANTMODE=KC_FP8E5M2(1)/KC_FP8E4M3(2)`+DTYPEBIAS=FP32+ISSMALLK 动态判 | AllToAllKcQuantMatmulTilingBase；IsCapable：x1QM==7 & x2QM==2(kc_quant_tiling_base.cpp:44)；ISSMALLK：sizeOfSmallKUsed<sizeOfUB(248KB)(:559-569) | 同上 + KC pipeline(AlltoAllKCQuantMatmulPipeLine) | 设 kc_quant_tiling_base.cpp:550-582 GetTilingKey(ISSMALLK :569)；读 apt.cpp:138-143 |
| MX 量化 (FP8/FP4) | `QUANTMODE=MX(3)`+ISSMALLK=false 固定+DTYPEBIAS=FP32 | AllToAllMxQuantMatmulTilingBase；GetTilingKey 固定 ISSMALLK=0(mx_quant_tiling_base.cpp:817) | 同上 + MX pipeline(AlltoAllMXQuantMatmulPipeLine，4 段含 scaleTranspose) | 设 mx_quant_tiling_base.cpp:805-821 GetTilingKey；读 apt.cpp:129-137 |
| rankDim 二级分支 (arch35 内) | rankDim∈{4,8}→FitBalanceTiling；2/16→formulaic 兜底 | fp:91 rankDim==4\|\|8 走 FitBalance(STANDARD_CARD/EIGHT_P)；AICPU maxTileCnt=5(fp:103) | `CutResult{tileM,tileCnt,tailM,tailCnt,shortTileAtBack}` | 设 fit_balance_tiling.cpp:48 EstimateMMCommTime→:255 FitTileLengthDiscrete→:216 ReTilingByFactor |

### A2A3（arch22，5 维模板：HAS_BIAS·TRANSPOSE_X2·QUANT_TYPE·QUANT_BIAS_DTYPE·SOC_VERSION）

| 分支 | TilingKey 字段 | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| 910B NOQUANT/quant | QUANT_TYPE∈{NOQUANT,A16W8,A4W4,A16W4}×HAS_BIAS×TRANSPOSE_X2×(quant 时)QUANT_BIAS_DTYPE | IsCapable Short_SoC_version=="Ascend910B"(tiling_910b.cpp:832)；quantType 由 dtype 组合判定(:942-1005) | `AlltoAllMatmul<...>:public CommBase`(allto_all_matmul.h:60，基于 Catlass) | 设 tiling_910b.cpp:1521 GetTilingKey；读 arch22/allto_all_matmul.cpp:69-147 三层 constexpr 分流 |
| 910_93 NOQUANT | SOC_VERSION=910_93+QUANT_BIAS_DTYPE{FP16,FP32} | 仅 FP16/BF16 非量化(def.cpp:147-220) | 复用 A5 `AlltoAllMatmulArch35` + AllToAllMatmulTilingDataA3 | 读 arch22/allto_all_matmul.cpp:80-92 A3_FP_IMPL |
| 910B rankDim 二级 | rankDim∈{2,4,8}×quantType = 12 个 DoXxxTiling | DoMmCommTiling(tiling_910b.cpp:1442-1473) 按 quantType 再按 rankSize 分发 | 查表 g_alltoAllMatmulNPU910B{X}Rank{Y}{Z}tilingCodeMap，DecodeTilingData(:1255) 拆 5/5/4 位 code 为 m0/pValue/sendCore/recvCore | 设 tiling_910b.cpp:1281/1303/1325/1351/...；读 arch22/allto_all_matmul.h:796 AlltoAll |

注：batch_mode=1 强制 SetScheduleMode(tiling_910b.cpp:1478) 因 SyncAll 需全核同启；HCCL_BUFFSIZE 校验 ≥200MB(tiling_910b.cpp:1498-1500 MAX_BUFF_BYTES)。

---

## attention-common（共享 FIA/FA/PFA/MLA tiling+kernel 框架）

本"算子"非独立 OpDef，是被 fused_infer_attention_score / flash_attention_score / prompt_flash_attention / *_mla / sparse / quant variants 共享的 tiling+kernel 框架。三套 host 编码体系：

| 编码体系 | TilingKey 结构 | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| arch22 legacy（10 进制位） | `baseOffset=1×1e17` + perfMode×1e15 + FIA_GET_TILINGKEY(layout/type×5/layout×4/sparse-tree) | GenTilingKey(fia_tiling_nonquant.cpp:191-197)；IsHighPerformanceTemplate(:229) D=128/64/192+rope & 无 pse/prefix/padding → HIGH_PERFORMANCE_GQA(+1e15) | `fia_block_cube_nonquant_gqa + fia_block_vec_nonquant` | 设 fia_tiling_nonquant.cpp:191-197；读 fused_infer_attention_score_v3.cpp:98+ TILING_KEY_LIST 声明式分发 |
| arch22 MLA 专用 | baseOffset+perfMode + FIA_GET_TILINGKEY((pa+splitKv) 合并位) | MlaMode!=NO_MLA & CV1:1 场景(fia_tiling_nonquant_mla.cpp:202-208)；sparseMode=9(TREE)→enableTreeVal=2 | `fia_block_cube_nonquant_mla + fia_block_vec_nonquant_mla` | 设 fia_tiling_nonquant_mla.cpp:202-208；读 fia_kernel_nonquant_mla.h |
| arch22 empty-tensor | FIA_TILINGKEYOFFSET(1e17) + EMPTY_KV_TILING_KEY(20) | emptyTensorFlag 或 s2==0(fia_tiling_empty_tensor.cpp:62-63)；按 aivNum 均分 zero-init | `fia_kernel_empty_tensor`(纯 VECOUT) | 设 fia_tiling_empty_tensor.cpp:62-63；EMPTY_KV_TILING_KEY=20(:27) |
| arch35 重构（ASCENDC_TPL 显式定宽） | `GET_TPL_TILING_KEY(inputLayout,config,pseMode,quantMode,hasAttenMask,hasRope,kvLayoutType,isFd,emptyTensor,enableKvPrefix,enableS1OutSplit)` | IsCapableBasicCheckGqa + IsCapableFeatureCheckGqa(无 sysPrefix/pse/alibi/padding/outQuant/learnableSink/tensorList) + IsCapableSparseLayoutCheckGqa(fia_tiling_nonquant_gqa.cpp:154-165)；config 由 GetGqaSplitConfigMap()(:48-88) 按 (sOuter,sInner,dSize,dVsize) tuple 查 19 档 Config_S1Aligned* | `FANoQuantGqaBlockCube + FANoQuantGqaBlockVec + FiaBlockVecFlashDecode(FD)` | 设 fia_tiling_nonquant_gqa.cpp:210 GET_TPL_TILING_KEY；读 fia_template_dispatcher.h:30-61 run_fia_noquant_gqa_kernel |
| arch35 full-quant GQA | 同上 quantMode=QK_PER_TOKEN_HEAD_V_PER_HEAD=5 | IsCapable(fia_tiling_fullquant_gqa.cpp:40-49) 仅该 fullQuantMode；config 默认 Config_S1Aligned128_S2Aligned256_DAligned128_DVAligned128 | `FAFullQuantGqaBlockCube + FAFullQuantGqaBlockVec + FiaBlockVecFlashDecodeFullQuant` | 设 fia_tiling_fullquant_gqa.cpp:455 GET_TPL_TILING_KEY；读 fia_template_dispatcher.h:155-180 |
| arch35 full-quant MX | 同上 quantMode=QKV_MXFP8_FULL_QUANT=3 或 PREFILL | MXFP8 量化路径；config 覆盖 S1Aligned64/128 多档(fia_tiling_fullquant_mx.cpp:648) | `FAFullQuantMxBlockCube + FAFullQuantMxBlockVec`；ProcessVec2DSplit 分 DV 维(DV>256) | 设 fia_tiling_fullquant_mx.cpp:101/688 GET_TPL_TILING_KEY；读 dispatcher.h:80-110 |
| arch35 antiquant (W8A16) | ASCENDC_TPL bit-field(InOutLayoutType/Config/PseMode/...) | antiquantMode!=0，走 flash_attention_score_antiquant_* 通路 | `flash_attention_score_antiquant_block_cube/block_vec/kernel` + antiquant processor(:39372B 在线反量化) | 设 fia_arch35_template_tiling_key_enum.h:28 PARSE_PARAMS_AntiQuant；读 flash_attention_score_antiquant_processor.h |

注：arch38(P3/910C) 分支未 trace（op_host 为空目录，推断 reg 走各算子自带 op_host/arch38）；GET_TPL_TILING_KEY 与 ASCENDC_TPL_ARGS_DECL 的精确 bit-width 总表（template_tiling_key.h 2834 行声明式）未逐字段枚举每个 key 数值；load_balance/section_stream_k 的 stream-K 负载均衡触发阈值未 trace 到 host 端判定点。

---

## shape→tile 关键阈值汇总（跨四类 nn-matmul GEMM）

| 阈值 | 值 | 用途 | trace |
|---|---|---|---|
| 3/4·L1（全载门） | 393216B（A2A3 512KB）| AL1/BL1 full-load 数据+bias 上限 | aswt_tiling.cpp:45-103 CheckAL1/BL1FullLoad |
| MULTI_CORE_SINGLE_K | K≥aicNum·MULTI_CORE_SINGLE_K & ceil(M/128)·ceil(N/128)<aicNum/2 | A2A3 多核切 K 触发 | base_tiling.cpp:2533 SupportMultiSplitK |
| MIN_SPLITK_MN64 | M≤64 & N≤64 & K≥MIN_SPLITK_MN64 | A2A3 小 MN 大 K 确定性切 K | base_tiling.cpp:2646 ShouldUseDeterministic |
| SPLIT_K_THRES / K=1536 | DeepSeekV3 pref：M%128 & N%128 & (N>>M,M=384) | A2A3 单核切 K 专项 | base_tiling.cpp:2318 IsSupportSingleCoreSplitK |
| FP32_K_SWITCH_BASE | fp32 K>阈值 → splitK → BASIC_LEVEL | A5 Tensor→Basic 降级 | asw_basic_tiling.cpp:87-99 |
| STREAM_K_MAX_K_THRESHOLD | 2000000 | A5 fp32 StreamK K 上限（binary 累加精度）| basic_streamk_tiling.cpp:38-44 |
| DPSK K 阈 | K≥max(8192,aicNum·128B)/dtype & totalMN%aic!=0 & 余数≤aic/2 | A5 DPSK 触发 | streamk_tiling.cpp:31 |
| SK K 阈 | K≥max(8192,aicNum·256B)/dtype & MN切份≤aic/2 | A5 SK 触发 | streamk_tiling.cpp:60 |
| L0C2Out 触发 | K≤256 & M≥256 & 多轮 & N·cDtype%128!=0 & aiv=2·aic | A5 fixpipe 非对齐 N | tiling_helper.cpp:164 GetL0C2OutDav3510 |
| formulateBalanceRate | 0.8 | A5 IterBatch L0 multi-batch 可行性 | iterbatch_tiling.cpp:108 |
| ND2NZ inner 上限 | 65535 | A2A3 超限走 workspace UnalignCommon | base_tiling.cpp:335 CheckNd2NzOnTheFlyLimit |
| MSD K 上限 | 29576 | A2A3 qbmm_v4 MSD（L1 装不下）| msd_tiling.cpp:597 IsCapable |
| Pergroup K/N 对齐 | K%1024==0 & N%256==0 | A2A3/A5 qbmm_v4 Pergroup（baseN=256+groupSizeK 对齐）| pergroup_tiling.cpp:377-382 / pergroup_arch35_tiling.cpp:379-388 |
| A8W8 Perblock groupSize | groupSizeK=N=128 M=1 | A2A3 Perblock / A5 BASIC_BLOCK（匹配 cube int8 NZ c0=16 + UB 32B 对齐）| perblock_tiling.cpp:93-96 / adaptive_sliding_window_basic_api_v4_tiling.cpp:217-226 |
| isAFullLoad_ 阈（qbmm_inplace_add） | 单核A≤l1Size/2 & mBlockCnt<4 & aicNum%mBlockCnt==0 & totalBlockCnt>aicNum & repeatA/totalLoad>0.20 | A5 inplace_add KERNELTYPE=0/2 vs 1/3 分流 | mx_basic_api_tiling.cpp:372 / cube_basic_api_tiling.cpp:236 |
| A_L1_LOAD_THRESHOLD | 256KB | qbmm_v4 cube HIF8 full-load 硬编（与 l1Size/2 巧合一致但前者硬编后者动态）| adaptive_sliding_window_cube_tiling.cpp:138 |
| ISSMALLK（allto_all KC） | sizeOfSmallKUsed<sizeOfUB(248KB) | A5 KC 动态量化 K 小时 UB 装双缓冲走紧凑模板 | kc_quant_tiling_base.cpp:559-569 |
| CALC_COMM_RATIO | 2.0 | A5 通算平衡阈值 max/min(通信/计算)<2.0 视为平衡 | mc2_fit_based_balance_tiling.h:24 / fit_balance_tiling.cpp:77 |
