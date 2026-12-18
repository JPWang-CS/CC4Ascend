# GMM 类 TilingKey 分支总表

跨 6 算子的 TilingKey / dispatch 模板 / 选择条件 / trace。按算子分组。

trace 真源：`ops-transformer_AI/gmm/${op}/op_host/op_tiling/` 设 key，`op_kernel/*.cpp` 读 key。

约定：
- `key 设：file:line` 指 host tiling 调 `SetTilingKey(...)` 或 `GET_TPL_TILING_KEY(...)`
- `key 读：file:line` 指 kernel 入口 `TILING_KEY_IS(...)` 或 `ASCENDC_TPL_SEL`
- "未 trace 到" = trace JSON 明确标 untraced 的项

---

## grouped_matmul

### A2A3（arch22，GMMSetTplTilingKey tiling.cpp:1201）

| 量化分支 | TilingKey 字段 | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| ANTIQUANT A8W4 | `A8W4_KERNEL_TEMPLATE`（6 值：NONE/MSD_API_DEQUANT=1/MSD_VECTOR_DEQUANT=2/PERCHANNEL_ANTIQUANT=3/PERGROUP_ANTIQUANT=4/AUTOTILING=5） | int8×int4。`isMSD=(tuningConfig==0 \|\| avg_m==0 \|\| n/avg_m>4 \|\| withOffset) && bias 非空`（tiling.cpp:2172）；`isShortM=avg_m<32` 切 baseM64/baseN512 否则 128/256（:2239）；K%64==0 且 K≤18432 | `GMM_CV_SPLIT_IMP_A8W4_MSD(GMMA8W4MSDCompute/A8W4_GMM_CFG_MDL)` / `GMMA8W4MSDComputeNew(isPartialOutput=true)` / `GMM_CV_SPLIT_IMP_A8W4_FAKEA8W8` / `GMM_CV_SPLIT_IMP_A8W4` / `GMMA4W8AutotilingCompute` | 设 tiling.cpp:2172/2239/2302/2329；读 grouped_matmul.cpp:397-423 |
| ANTIQUANT A16W4 | `A16W8_KERNEL_TEMPLATE`（4 值：NONE/MSD=1/ANTIQUANT=2/MSD_ANTIQUANT_GS32=3） | D_T_A=BF16/FLOAT16, weight=int4。`antiquantPerformance_` 需 minK×baseN×aicNum≥5MB 且 cube 利用率 dimMN×dtype≥aicNum×0.4（tiling.cpp:634-640）→ ratio2+Performance；否则 ratio1+Norm。MSD_ANTIQUANT_GS32 走白名单（:1787） | `GMM_IMP(GMMAntiquantComputeNorm/Performance)` | 设 tiling.cpp:1213；读 cpp:426-455 |
| ANTIQUANT A16W8 | `A16W8_KERNEL_TEMPLATE=MSD(1)/ANTIQUANT(2)` | x=fp16/bf16, weight=int8。`isA16W8Msd_=isAllSingle && groupType==0 && N%256==0 && K%256==0 && K≤MAX_K && N≥MIN_N && totalM/groupNum≤AVG_TOKEN`（tiling.cpp:525-531） | `GMM_CV_SPLIT_IMP(GMMA16W8MSDCompute)` | 设 tiling.cpp:1216；读 cpp:458-477 |
| QUANT A8W8O16 | `AIV_AIC_RATIO`(CUBE_ONLY=0/RATIO_1=1/RATIO_2=2) × `IS_STATIC_TILING_API` × `IS_ENABLE_FIXED_AXIS` | int8×int8→fp16/bf16。ratio2：`K≤1024 \|\| K≥2048 且 tuningConfig≥128 且 perToken/perGroup 存在`（:1148）；fixedAxis：K/N∈{(2048,7168),(7168,4096)} groupNum=4 perM∈[128,512] 无 bias（:1156-1174） | `GMM_CV_SPLIT_IMP(GMMQuantMixCoreCompute)` 或 STATIC_TILING 变体；fixedAxis 走 `Catlass::grouped_matmul_fixaxismove` | 设 tiling.cpp:1222-1230；读 cpp:484-536 |
| QUANT A4W4 | `isA4W4Optimize` runtime flag（无独立 uint key） | K∈[1024,16384] N∈[128,16384] group∈[1,256] perM∈[16,10240] perGroupSize=256 y=bf16 scale=uint64 NZ 无 bias（tiling.cpp:1177-1194） | `Catlass::grouped_matmul_a4w4_catlass` vs `GMM_A4W4_IMP(GMMA4W4Compute/SparseCompute)` | 设 tiling.cpp:1177；读 cpp:543 |
| NO_QUANT / QUANT_INT8 / INT32 | dtype 直接驱动 | fp16/bf16/fp32 / int8 out int8/int32（强制 cube-only :1196-1199） | `GMM_FLOAT` / `GMM_QUANT_INT8` / `GMM_QUANT_INT32` macro → `GMM_CUBE_IMP` / `GMM_CUBE_STATIC_TILING_IMP` | 读 cpp:567/569/594 |

### A5（arch35）

| 量化分支 | TilingKey 字段 | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| NO_QUANT | `NO_QUANT_B_TRANS × NO_QUANT_A_TRANS` | transB/transA 决定 layout(RowMajor/Nz/ColMajor) | `arch35/non_quant GmmNoQuantAswt` via `Kernel::KernelGroupedMatmul + BlockGroupedMatmulBuilder + GroupedMatmulAswtScheduler` | 设 arch35/non_quant/grouped_matmul_tiling_key.h:33-41；读 apt.cpp:465-490 |
| ANTIQUANT weight-quant | `TEMPLATE_CUSTOM_SC`(MTE2_INNER_SIZE×BUF_NUM 8 值) × `ALGORITHM_SUB_CATEGORY` × `ALGORITHM_CATEGORY` | TEMPLATE_CUSTOM_SC 由 dtype/group_size：A16W4 ND pergroup→256/2(CONFIG_6)；A8W4 NZ perchannel→512/default(CONFIG_4) 或 groupSize=192→384/3(CONFIG_5)；MX FP8→dynamic/4(CONFIG_DYNAMIC)（wq_tiling.cpp:978-992）。ALG_SUB：`EnableTailResplit(非多多多 && (NZ\|\|transB) && !(A16W4NDPergroup&&transB))` → N_FIRST_TAIL_RESPLIT 否则 N_FIRST_BASIC_BLOCK（:809-827） | `GMMWeightQuantBasicController / GMMWeightQuantResplitController` + `WeightQuantMatmulBasicBlock/Vcv` | 设 weight_quant_tiling_key.h:62-85；读 apt.cpp:350-461 |
| QUANT A8W8/A4W4 | `KERNEL_TYPE`(GMM_DEQUANT_FIXP/GMM_DEQUANT_VECTOR) × `QUANT_B_TRANS` × `QUANT_A_TRANS` | MX/perTensor/perTile/perChannel 各选 cube-on-the-fly / mix-online-dynamic / tensor-api-mx / cgmct-pertile | `GqmmCubeOnTheFly / GqmmMixOnlineDynamic / GmmTensorApiMxKernel(Blaze) / GmmCgmctMxKernel / GmmCgmctPerTileKernel` | 设 arch35/quant_adaptive_sliding_window_templates/gqmm_tiling_key.h；读 apt.cpp:255-344 |

---

## grouped_matmul_activation_quant（仅 MX，仅 A5）

| 分支 | TilingKey | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| 非转置 weight | `GMM_ACTIVATION_QUANT_NO_TRANS(0)` for both QUANT_B_TRANS/QUANT_A_TRANS | `transpose_weight=false`（transA 恒 false tiling.cpp:116）。aclnn 侧 `IsTransposeForMxShape(weightScale)` 与 `IsTransposeLastTwoDims(weight)` 均 false。weightScale shape=[E,ceil(K/64),N,2] | `GmmActivationMxQuant<RowMajor,Nz>`，BlockMmadMx 走 CopyInB1WeightNz 的 !transB 分支（block_mmad_mx.h:253-265） | 设 tiling_key.h:16-23 + tiling.cpp:402-405；读 apt.cpp:41-44 |
| 转置 weight | `QUANT_B_TRANS=GMM_ACTIVATION_QUANT_TRANS(1)`，`QUANT_A_TRANS=NO_TRANS(0)` | `transpose_weight=true`。weightScale shape=[E,N,ceil(K/64),2]，二者须一致（op_api:338-339 否则 ACLNN_ERR_PARAM_INVALID） | `GmmActivationMxQuant<RowMajor,Zn>`，CopyInB1WeightNz 的 transB 分支（block_mmad_mx.h:242-252） | 设 tiling_key.h:25-31；读 apt.cpp:45-48 |

注：ASCENDC_TPL_SEL 只实例化 2 种 binary 变体（B0A0 / B1A0），transA 恒 false。

---

## grouped_matmul_add（K 分组 inplace-add）

| 分支 | TilingKey | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| A2A3 FP16 | `TILING_KEY_DEFAULT_FP16=0` | 非 AdvancedNpuArch + x.dtype==DT_FLOAT16。CalMmTiling tiling.cpp:163-164 | `GmmAddCompute<MmImplType<xType<true,half>,weightType<false,half>,yType>, false> + GmmAddProcess` | 设 tiling.cpp:164；读 grouped_matmul_add.cpp:410 |
| A2A3 BF16 | `TILING_KEY_DEFAULT_BF16=1` | 非 AdvancedNpuArch + x.dtype==DT_BF16 | 同上 dtype 换 bfloat16_t | 设 tiling.cpp:166；读 cpp:419 |
| A5 split_k | `10000900009000090001`（TILINGKEYOFFSETGMM + gmmTrans=1） | AdvancedNpuArch(DAV_3510) + GetAttrs 强制 transposeX=true / transposeWeight=false / groupType=2（no_quant_tiling.cpp:91-101）。gmmTrans = transX\|(transW<<1) = 0b01 = 1 | `GmmAddCgmct<ColumnMajor, RowMajor>` → `Kernel::KernelGroupedMatmulAdd<MatmulShape, BlockGroupedMatmulBuilder<...,MatmulMultiBlockBias<>>, BlockEpilogueEmpty, GroupedMatmulAswtScheduler>` | 设 arch35/grouped_matmul_add_no_quant_tiling.cpp:302-308；读 cpp:398 → arch35/grouped_matmul_add_basic_cgmct.h:30 |

注：A2A3 走 inplace-add workspace+atomic 链路；A5 走 cGlobal 直写 GM（避开 atomic handoff）。

---

## grouped_matmul_finalize_routing（MoE finalize-routing）

### A2A3（arch22，全量化）

| 分支 | TilingKey | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| A8W8 base | `10000000000000000001` | x=INT8 w=INT8；base_tiling.cpp:402 W8A8TilingProcess；row_index INT64（默认）+ scale FP32（默认）+ shared_input 存在 + group_list_type=1 count（默认） | `QuantGroupMatmul<Param<true,int64_t,GroupMatmulFRTilingData,float,false,false>>`（GMMFR_A8W8_IMPL） | 设 base_tiling.cpp:402；读 cpp:121 |
| A8W8 INT32 rowIdx | `10000000000000000011`（+ROW_INDEX_FACTOR=10） | row_index dtype==DT_INT32 | 同上 RowIndexDtype=int32_t | 设 base_tiling.cpp:403-405；读 cpp:123 |
| A8W8 scale BF16 | `10000000000000000101`（+SCALE_FACTOR=100） | scale dtype==DT_BF16 | 同上 SCALE_TYPE=bfloat16_t | 设 base_tiling.cpp:410-412；读 cpp:125 |
| A8W8 INT32 rowIdx + BF16 scale | `10000000000000000111` | row INT32 & scale BF16 | 同上 | 读 cpp:127 |
| A8W4 MSD base（GM A） | `11000000000000000011` | x=INT8 w=INT4；非 deterministic + 非 useL1OptKernel（tuningConfig list size≤1 或 K>2048）；base_tiling.cpp:294 | `GMMA8W4MSDCompute`（GMMFR_A8W4_IMPL） | 设 :294；读 cpp:129 |
| A8W4 MSD L1-opt（TSCM A） | `11000000000000000111` | x=INT8 w=INT4 + tuningConfig list size>1 + K≤A8W4_L1OPT_MAX_K=2048 + 非确定性；base_tiling.cpp:185/351 | `GMMA8W4MSDL1OptCompute`（GMMFR_A8W4_L1_OPT_IMPL，aT=TSCM） | 设 :351；读 cpp:131 |
| A8W8 cumsum groupList | `...1001 / 1011 / 1101 / 1111`（+GROUP_LIST_TYPE_FACTOR=1000） | attr group_list_type==0（cumsum 前缀和） | `QuantGroupMatmul groupListType_=true` | 设 base_tiling.cpp:434-435；读 cpp:133/135/137/139 |
| A8W8 sharedInput None | `...10001..10111`（+SHARED_INPUT_FACTOR=10000） | shared_input 可选输入为 null | `QuantGroupMatmul sharedInputIsNone_=true` | 设 base_tiling.cpp:426-427；读 cpp:145/147/149/151 |
| A8W4 cumsum 变体 | `11000000000000001011 / 11000000000000001111` | A8W4 + groupListType=0 | `GMMA8W4MSDCompute/L1Opt groupListType=true` | 读 cpp:141/143 |
| A8W4 sharedInput None 变体 | `11000000000000010011 / 11000000000000010111` | A8W4 + shared_input null | `GMMA8W4 sharedInputIsNone=true` | 读 cpp:153/155 |

### A5（arch35，DAV_3510）

第一级 dispatch（tiling.cpp:48）：npuArch==DAV_3510 + `GetSizeByDataType(x)!=GetSizeByDataType(w)` → weight-quant list{2}；否则 full-quant list{1}。

| 分支 | TilingKey | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| A5 full-quant per-token dequant（FP32 scale） | `ASCENDC_TPL` 编码 ATRANS=0, BTRANS=0/1, SCALETYPE=1(fp32), ROWINDEXTYPE=0/1 | A5 + x/w dtype size 相等 + scaleDtype==DT_FLOAT；quant_tiling.cpp:554-557 | `grouped_matmul_finalize_routing_pertoken_dequant<RowMajor,Nz/Zn,1,rowIndType>`；deterministicFlag=1 走 `KernelGmmFinalizeRoutingPertokenDequantDeter` | 设 quant_tiling.cpp:167-168；读 _apt.cpp:146/150/162/166 |
| A5 full-quant per-token dequant（BF16 scale） | `SCALETYPE=2(bf16)` | A5 + scaleDtype==DT_BF16 | `grouped_matmul_finalize_routing_pertoken_dequant<...,2,...>` | 设 quant_tiling.cpp:169-170；读 _apt.cpp:154/158/170/174 |
| A5 MX full-quant（FP8/FP4） | `SCALETYPE=0(e8m0)` | A5 + x=FP8 w=FP4 + scale/perTokenScale=FP8_E8M0 | `grouped_matmul_finalize_routing_mx<RowMajor,RowMajor/ColumnMajor>` | 读 _apt.cpp:128/138-141 |
| A5 weight-quant MX-A8W4-NZ | `GET_TPL_TILING_KEY(0,1,hasBias)` | A5 + x/w dtype size 不等 + x=FP8_E4M3FN w=FP4_E2M1 + wFormat NZ/NZ_C0_32 + scale&perTokenScale=FP8_E8M0；weight_quant_tiling.cpp:220-223 scenarioType=MX_A8W4_WEIGHT_NZ | `GMMFRWeightQuantResplitController<...,MXA8W4_NZNK,VEC_ANTIQUANT_CONFIG_DYNAMIC>` | 设 weight_quant_tiling.cpp:151；读 _apt.cpp:80 |

---

## grouped_matmul_swiglu_quant_v2（GMM + SwiGLU + 动态量化）

顶层分流（tiling.cpp:62-83）：`supportL12BtBf16`（A5 通过 `Intrinsic_data_move_l12bt` 含 bf16 判定 :98-99）→ A5；否则 A2A3。

### A2A3（int8 系）

| 分支 | TilingKey | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| A8W8 fusion | `3`（A8W8_FUSION_KEY_MODE） | A2A3 + weight=DT_INT8 + NZ 5D/4D | `GroupedMatmulDequantSwigluQuantFusion`（spilit_fusion.h:35） | 设 fusion_tiling.cpp:131；读 cpp:96 |
| A8W4 MSD | `2`（A8W4_MSD_TILING_KEY_MODE） | A2A3 + x=DT_INT8 && weight=DT_INT4（isA8W4MSD_）+ `SetScheduleMode(BATCH_MODE_SCHEDULE=1)` | `GMMSwigluQuantPipelineSchedule + GMMA8W4MSD`（a8w4_msd_*.h） | 设 base_tiling.cpp:473-475；读 cpp:36 |
| A4W4 不转置 | `4`（A4W4_WEIGHT_NOTRANS） | A2A3 + x=DT_INT4 && weight=DT_INT4 && !transpose_weight | `GMMSwigluQuantPipelineSchedule`（a4w4_pipeline.h），weightType isAnti=false | 设 base_tiling.cpp:476-478；读 cpp:57 |
| A4W4 转置 | `5`（A4W4_WEIGHT_TRANS） | 同上 + transpose_weight=true | 同上 weightType `MatmulType<...,isAnti=true>` | 设 base_tiling.cpp:479-481；读 cpp:75 |
| split-workspace common | `1`（SPLITWORKSPACE） | A2A3 非 A8W4-MSD/非 A4W4 且 `m > mLimit*2`（isSplitWorkSpace_=true，base_tiling.cpp:416） | `GroupedMatmulSwigluQuantV2_1`（tiling.h:91） | 设 base_tiling.cpp:482-484；读：kernel 入口未显式处理 key 1，走 _apt.cpp 或 GroupedMatmulSwigluQuantV2_0 注册 |
| common 兜底 | `0`（COMMON） | A2A3 else | `GroupedMatmulSwigluQuantV2_0` | 设 base_tiling.cpp:485-487 |

### A5（arch35）

| 分支 | TilingKey | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| MX 全量化（FP8×FP8/FP4×FP4） | `GET_TPL_TILING_KEY(transB,transA)` 4 组合 | A5 + x_scale=DT_FLOAT8_E8M0 + 非 (FP8_E4M3FN×FP4_E2M1)；transA 恒 NO_TRANS | `GmmSwigluAswt`（mxquant.h）/ `GmmSwigluMxFp4WeightNz`（mxfp4_weight_nz.h） | 设 basic_tiling.cpp:884-887；读 apt.cpp:97-122 |
| MX pertoken | 同上 tiling_key.h（ORIG_DTYPE_X_SCALE==DT_FLOAT 分支 apt.cpp:41） | A5 + x_scale=DT_FLOAT + aQuantMode=PERTOKEN（xScale 1D==mSize）+ bQuantMode=PERCHANNEL（wScale 2D==nSize） | `GmmSwigluAswtPertoken`（pertoken_quant.h） | 设 basic_tiling.cpp:884；读 apt.cpp:123-135 |
| MxA8W4 weight_quant（伪量化） | `GET_TPL_TILING_KEY(wTrans,0,isSingleMultiSingle)`（3 参数） | A5 + x=DT_FLOAT8_E4M3FN && weight=DT_FLOAT4_E2M1（tiling.cpp:70-73）；wTrans 强制 true（weight_quant_tiling.cpp:293-297）；IS_SINGLE_MULTI_SINGLE 由 weight tensor list size>1 | `GMMSQWeightQuantResplitController`（resplit_controller.h）→ `GMMSQWeightQuantVcvBasicBlock`（vcv_basic_block.h） | 设 weight_quant_tiling.cpp:700-704；读 apt.cpp:73-90 |

---

## quant_grouped_matmul_inplace_add（量化 GMM + inplace add）

分支不由 M/N/K 数值阈值驱动，而由 scale dtype / scale shape 三级判定（详见 shape_branch_analysis）。所有分支 `transA` 恒真（AnalyzeAttrsForInplaceAdd 强置，tiling_utils.cpp:48），`transB` 恒假。

| 分支 | TilingKey | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| T-T FixpipeDequant（cube 随路） | `GET_TPL_TILING_KEY(transB=0, transA=1, kernelType=0)` KERNEL_TYPE=DEQUANT_FIXP | scale2=(g,)或(g,1) 即 pertensor（T-T）。HIFLOAT8×HIFLOAT8。priority 0 模板 IsCapable 命中（basic_api_tiling.cpp:48-50） | `QGmmInplaceAddCubeBasicAPI`（BlockMmadFixpipeDequant + KernelQGmmInplaceAddFixpipeDequant） | 设 tiling_utils.cpp:235-239；模板 basic_api_tiling.cpp:38-51；读 _apt.cpp:56-61 |
| T-C Vector dequant（mix） | `GET_TPL_TILING_KEY(transB=0, transA=1, kernelType=1)` KERNEL_TYPE=DEQUANT_VECTOR | scale2=(g,N) 即 perchannel（T-C）。priority 0 IsCapable 因 scale lastDim≠1 返回 false 回退 priority 1；aQuant=PERTOKEN/bQuant=PERCHANNEL → SetKernelType 落 isScaleEpilogue → kernelType=1（grouped_quant_matmul_tiling.cpp:1247-1251） | `QGmmInplaceAddMixAswt`（BlockMmadBuilder DAV3510 + BlockEpilogueDequant + KernelQGmmInplaceAddMixOnlineDynamic） | 设 tiling_utils.cpp:235-239；读 _apt.cpp:50-55 |
| MX on-the-fly cube pergroup（MXFP8/FP4） | `GET_TPL_TILING_KEY(transB=0, transA=1, kernelType=0)`（同 key 数值，但编译期宏 V310_QGMM_QUANT_MX 区分） | scale2.dtype==DT_FLOAT8_E8M0（IsMicroScaling，grouped_quant_matmul_tiling.cpp:94-97）；aQuant=bQuant=MX_PERGROUP_MODE → SetKernelType 直接 return 0（:1230-1231） | `QGmmInplaceAddAswt`（BlockQuantMatmulBuilder QuantMatmulMultiBlock + KernelQGmmInplaceAdd） | 设 tiling_utils.cpp:235-239；读 _apt.cpp:18-23/42-48（#if V310_QGMM_QUANT_MX） |

注：`QGMM_INPLACE_ADD_PERGROUP_PERBLOCK=2` 模板枚举值（qgmm_inplace_add_tiling_key.h:32）在本算子是死代码——SetQuantModeForQGmmInplaceAdd 不产 PERBLOCK，仅继承父类 GroupedQmmTiling 通用框架。

---

## shape→tile 关键阈值汇总（跨算子）

| 阈值 | 值 | 用途 | trace |
|---|---|---|---|
| thresholdDimM | 5 | 对角线分核启用阈值 | grouped_matmul.h:29 "obtained by tests"；finalize_routing utils.h:19-23 |
| thresholdBlockNum | 8 | 对角线窗口边长 | utils.h:19-23 注释明确 |
| AVG_M_THRESHOLD | 128 | A8W4 shortM 切换 | grouped_matmul tiling.cpp:2239；finalize_routing base_tiling.cpp:255-256 |
| AVG_M_BIG_THRESHOLD | 256 | finalize_routing A8W8 特例 baseM/baseN 对调 | base_tiling.cpp:377-383（n∈{7168,7680} && k==2048） |
| MAX_K_A8W4_MSD | 18432 | A8W4 MSD K 上限（一行 X 须入 UB） | grouped_matmul tiling.cpp:2160；finalize_routing base_tiling.cpp:51/285 |
| A8W4_L1OPT_MAX_K | 2048 | finalize_routing A8W4 L1-opt 启用 K 上限 | base_tiling.cpp:72/185 |
| ANTIQUANT_PERFORMANCE_THRESHOLD | 5MB | antiquantPerformance minK×baseN×aicNum 阈值 | host_util.h:114 "obtained by test" |
| cube 利用率阈值 | aicNum×0.4 | dimMN×dtypeSize ≥ | grouped_matmul tiling.cpp:634-636 "0.4 factor by practice" |
| BASIC_BLOCK_SIZE_256 / 128 | 256 / 128 | baseM/baseN cap | host_util.h:50-51 ops 长期经验值 |
| MXFP_BASEK_FACTOR | 64 | MX baseK 对齐 | grouped_quant_matmul_tiling.cpp:1320 |
| MTE2_MIN_LOAD_SIZE_V120 | 64KB | A5 depth 最小 GM 读 | activation_quant basic_api_tiling.cpp:167-180 |
| MIN_UB_FACTOR_DIM_X_N / MID | 4600 / 8192 | swiglu_quant A8W8 UB factor dimx 切换 | fusion_tiling.cpp:29-30,85-91（实测派生，无显式注释） |
| EFFECTIVE_TASK_RATIO | 0.95 | swiglu A4W4 动态 singleN 任务均衡 | swiglu base_tiling.cpp:26 "obtained by tests" 类经验值 |
