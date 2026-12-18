# nn-matmul 类 TilingKey 分支总表

跨 10 算子的 TilingKey / dispatch 模板 / 选择条件 / trace。按算子分组。

trace 真源：`ops-nn/matmul/${op}/op_host/op_tiling/` 设 key，`op_kernel/*.cpp` 读 key。

约定：
- `key 设：file:line` 指 host tiling 调 `SetTilingKey(...)` 或 `GET_TPL_TILING_KEY(...)`
- `key 读：file:line` 指 kernel 入口 `TILING_KEY_IS(...)` 或 `ASCENDC_TPL_SEL` / `constexpr if`
- "未 trace" = trace JSON 的 untraced 字段明确标注的项，不编

---

## quant_batch_matmul_v3（基准，量化 batched matmul + dequant epilogue）

### arch22（A2A3，910B/910_93，`__CCE_AICORE__==220`）

4 维 TilingKey：TRANS(2bit) × KERNEL_TEMPLATE_TYPE(2bit: TBE=0/BASIC=1/OPT=2/PPMATMUL=3) × PERTOKEN(1bit) × OPTION_ATTRS(2bit: NONE/NEED_ATOMICLEAN/IS_AICAIV_1_2)（quant_batch_matmul_v3_tiling_key.h:56-70 ASCENDC_TPL_ARGS_DECL）。

| 分支 | TilingKey 字段 | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| W8A8 INT8 cube 随路（TBE） | trans × (BASIC) × NOT_PERTOKEN × (NONE/ATOMICLEAN) | x1/x2 INT8，scale INT64/UINT64，输出 FP16/INT8/INT32 | `BmmDequant` / `QuantBatchMatmulV3BaseKernel`（cube_basic.h:24，SetQuantScalar/Vector 随路） | key 设 tiling.cpp:990 GetTilingKey；读 quant_batch_matmul_v3.cpp:213 entry→:281-350 constexpr 链 |
| BF16 输出（TBE/OPT/BASIC） | (isBf16Opt<<1)\|isBasic | cDtype==BF16（isUbQuant_，tiling.cpp:809）；isBf16Opt_ 多条件触发（:682-688） | `BmmDequantBf16` / `BmmDequantBf16Opt` / `BmmDequantBasicBlock` | 读 cpp:427 bf16 分支；bf16_opt.h:360 mm.IterateAll |
| perToken（TBE/OPT/BASIC） | IS_PERTOKEN=1 | pertoken_scale 存在（DT_FLOAT，行级） | `BmmDequantPertoken` / `...Opt` / `...Basic`（pertoken_opt.h:488 MulPertokenAndScale+BroadCastMN） | 读 cpp:427-571 pertoken 子分支 |
| split-K + 预清零 | OPTION_ATTRS=NEED_ATOMICLEAN | NeedAtomiClean（tiling.cpp:1540）：非 supportL0c2Out 且 N 非 32B 对齐，或 singleCoreK<kSize | `BmmDequantInitOutput` 先清零再累加（cpp:175-188） | 设 tiling.cpp:1540-1558；cpp:319-326 |
| arch20（310P/200I A2） | B_TRANS+PPMATMUL+NOT_PERTOKEN+NONE 等 4 组 | ORIG_DTYPE_Y∈{FP16/INT8/INT32} 且 (SCALE!=FLOAT 或 Y==INT32) | `PpMatmul<0,false,true,false,int8_t,uint64_t,int32_t,half>` / `QuantBatchMatMulPertokenArch20` | 设 tiling.cpp:1573 IsSocVersionArch20Pertoken；读 cpp:190-210 INVOKE_*_ARCH20 |

### arch35（A5，950/350，`__NPU_ARCH__==3510`）

5 维 TilingKey：ATRANS(1bit) × BTRANS(1bit) × BIASMODE(4bit) × KERNELTYPE(8bit，18 模板 0-17) × APILEVEL(2bit: HIGH/BASIC/BLAZE)（quant_batch_matmul_v3_apt_tiling_key.h:156-175）。

| 分支 | TilingKey 字段 | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| 非 MX cube ND/NZ（BLAZE/HIGH/CMCT） | APILEVEL × KERNELTYPE∈{0,5,1,8} | scale=FLOAT/BF16，perChannel/perTensor，TPL_NO_VEC_EPILOGUE_* | `QbmmCubeTensorApiKernel`(BLAZE) / `QbmmCubeCmctKernel`(BASIC) / `MatMulASWKernel`(HIGH) | 设 arch35 5 维 key（tiling.cpp:1563→DoTilingImpl）；读 arch35/quant_batch_matmul_v3.cpp:257→:724-849 |
| MX FP8/FP4（scale=E8M0） | KERNELTYPE∈{11-15}（MX_L0C_PINGPONG/STREAMK/WITHOUT_BATCH） | x1/x2∈{FP8_E4M3FN/FP8_E5M2/FP4_E2M1}，scale=FP8_E8M0 | `QbmmMxTensorApiKernel` / `QbmmMxBasicApiKernel` / `QbmmMxL0CPingpong` / `QbmmMxStreamK` | 读 arch35 entry:366-544 IsMxType 分支 |
| MIX perToken/perChannel（CV 融合） | KERNELTYPE∈{2,3,4,11,12}（TPL_VEC_EPILOGUE_*） | scale=FLOAT/BF16，perToken 或 perChannel 且需 AIV | `QbmmMixTensorApiKernel` / `QbmmMixWithoutBatchTensorApiKernel` / `QuantBmmPertokenRegbaseKernel` / `QbmmCmctPertileKernel`(perblock, x1=fp8) | 读 arch35 entry:298-363 MIX 分支 |
| A4W4 int4→int8 AIV 预处理 | IS_A4W4I 编译宏 | x1=INT4 && x2=INT4 且 !__CUBE_S8S4_S4S4__ | AIV 先 pack int4→int8 写 user1 workspace，SyncAll 后 cube 按 int8 算 | 读 arch35 entry:273-295（qbmm_int4_to_int8_preprocess.h） |

---

## fused_mat_mul（fused matmul + elementwise act，纯浮点 GEMM+act）

8 维 TilingKey：API_LEVEL × TRANS_MODEL × BATCH_ITER_MODEL × MODEL × FULL_LOAD × L0C2OUT_MODEL × OPTYPE × INNER_PRECISE（tilingkey.h:128-282）。strategy 优先级表 builtin_tiling_strategy.h:40-51，首个 IsCapable 选中。

| 分支 | TilingKey 字段 | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| BASIC + ON_THE_FLY | API_LEVEL=BASIC + L0C2OUT=ON_THE_FLY | none/relu/16cast32（add/mul/gelu 含子分支）；非 K==0 非 builtin fallback | `MatMulActKernel` / `MatmulV3Advanced::MatMulActKernel`（mat_mul_pingpong_basic_cmct.h） | 设 asw_basic_tiling.cpp:269；读 fused_mat_mul.cpp:204/251/432 |
| BASIC + ND_FIXPIPE_1_2 | L0C2OUT=ND_FIXPIPE_1_2 | none/relu/16cast32 NO_FULL_LOAD；iterbatch/mergebatch 的 add/mul(hasX3) 强制 | `MatMulFixpipeOptiActKernel`（mat_mul_fixpipe_opti_basic_cmct.h） | 设 tilingkey.h:127-138；读 cpp:256/437 |
| STREAM_K | MODEL=STREAM_K | batchC<=1 + opType∈{none,relu,16cast32,add,mul}；add/mul 额外 totalMNCnt(256 对齐)<=aicNum/2（纯 SK） | `MatMulStreamKActKernel`（mat_mul_streamk_basic_cmct.h） | 设 basic_streamk_tiling.cpp:73；读 cpp:292/474/598/707 |
| FULL_LOAD | A_FULL_LOAD / B_FULL_LOAD | 一侧矩阵整 tile 能常驻 L1（BatchAswAL1/BL1FullLoad IsCapable） | `MatMulActKernel`/`MatMulMixWithoutQueActKernel` 带 A/B_FULL_LOAD_MODE | 设 batch_asw_al1/bl1_full_load_basic_tiling.cpp:47；读 cpp A_FULL_LOAD_MODE 分支 |
| ITER_BATCH_SINGLE_BIAS | BATCH_ITER=ITER_BATCH_SINGLE_BIAS | 非 gelu；BatchMatMulV3IterBatchBasicApiTiling.IsCapable | `BatchMatMulActIterBatchKernel`（iterbatch_basicapi_cmct.h） | 设 iterbatch_basic_tiling.cpp:81；读 cpp:215/395/531/640 |
| MERGE_BATCH | BATCH_ITER=MERGE_BATCH | opType∈{none,relu,add,mul}；batch 合并到 M | `BatchMatMulActMergeBatchKernel`（mergebatch_basicapi_cmct.h） | 设 mergebatch_basic_tiling.cpp:48；读 cpp:206/386/540/649 |
| FOR_FUSED_BATCH（原生 BMM） | BATCH_ITER=FOR_FUSED_BATCH | dim>2 + opType∈{none,relu,add,mul} | `MatMulMixWithoutQueActKernel`（FusedBatchBasicAddMul cpp:170-188） | 设 batch_asw_basic_tiling.cpp:45；读 cpp:228/409 |
| K_EQUAL_ZERO（退化） | MODEL=K_EQUAL_ZERO（AIV_ONLY） | K==0（BatchMatMulV3KEqZeroTiling.IsCapable，prio0 最高） | add→`MatMulInputKEqZeroCopyX3ToOutput`；mul→clear output；none/relu/gelu→clear | 设 k_equal_zero_tiling.cpp:42；读 cpp:526/634/744 |
| GELU_ERF/GELU_TANH | OPTYPE=GELU | 仅 2 维 + BASIC + NO_FULL_LOAD + ON_THE_FLY + aivNum==2*aicNum + 仅 FP16/BF16 | `MatMulGeluMixWithoutQueActKernel<OP_TYPE_GELU_ERF/ERF/TANH>`（gelu_basic_cmct.h:45） | 设 asw_basic_tiling.cpp:276；读 cpp:505 |
| ascend350 高阶 RELU | API_LEVEL=HIGH + RELU（AIC_ONLY） | DAV_RESV/ascend350 + __FIXED_POINT_ONLY_CUBE_TO_L0C__ | `BatchMatMulAswKernel` + MM_CFG_NO_PRELOAD_RELU（enableRelu=true） | 读 cpp:757-813 FIXED_POINT_ONLY 段 |
| 非 builtin fallback（极简） | GET_TPL_TILING_KEY(0,trans,0,0,0,0,fusedOpType,innerPrecise) | fused_op_type 不在 NpuArchFusedOpSupport[DAV_RESV]（仅 relu）；3510 列表全覆盖不走此 | 高阶 API（不实例化 fused_mat_mul.cpp 模板） | 设 tiling.cpp:455；读 tiling.cpp:442 DoTiling |

---

## fused_quant_mat_mul（quant GEMM + dequant + gelu/swiglu/relu 融合）

### arch22（910B，Unary/GELU，`supportL0c2Out==true && supportMmadS8S4==false`）

5 维 TilingKey：TRANS(2) × KERNEL_TEMPLATE_TYPE(2: 仅 BASIC 编译) × PERTOKEN(1, 恒 1) × OPTION_ATTRS(2) × FUSED_OPTYPE(4: GELU_TANH=3/GELU_ERF=4)。

| 分支 | TilingKey 字段 | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| Unary GELU | FUSED_OPTYPE=GELU_TANH/ERF | 910B（supportL0c2Out && !supportMmadS8S4）；registerList={2} | `BmmDequantPertokenBasic<...,QuantBatchMatmulV3Update,epilogueClass>`（QBMMV3 basic + perToken dequant + GELU） | 设 unary_tiling.cpp:336 GetTilingKey；读 fused_quant_mat_mul.cpp:92 entry→:114(fp16)/:140(bf16) → INVOKE_:81 |
| bf16 scale 分支 | ORIG_DTYPE_X2_SCALE 子模板 | y=BF16→x2Scale 可 BF16/FP32（:229-235）；y=FP16→x2Scale 必 FP32（:210-216） | 同上 dtype 换 | 读 fused_quant_mat_mul.cpp:114-162 |

注：isBf16Opt_=1 的 OPT(3) 路径在 kernel_tilingkey.h:104-115 TPL_SEL 未列，本算子无对应 kernel 实例（潜在未覆盖，trace 标 untraced）。

### arch35（950/A5，Swiglu/ReLU，`supportMmadS8S4==true`）

5 维 TilingKey：ATRANS(2) × BTRANS(2) × BIASMODE(4) × KERNELTYPE(4: {0,5,1,8}) × OPTYPE(4: SWIGLU=2/RELU=1)。registerList={1,0} 先 Swiglu(prio1) 再 ASW(prio0)。

| 分支 | TilingKey 字段 | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| Swiglu（A8W4 INT8×INT4） | OPTYPE=SWIGLU，BIASMODE=0（拒 bias） | fused_op_type==swiglu；x1=INT8/x2=INT4/x2Scale=UINT64/INT64(2,n)；x2_ori=(2,k,n)；M/K/N 命中白名单 17 组 | `FusedQuantMatmulSwiglu`（A1 全载 + 双段 matmul + Swish + Mul/MulQuant） | 设 swiglu_tiling.cpp IsCapable:103；读 arch35/fused_quant_mat_mul.cpp:58→:110 SWIGLU |
| ReLU（A8W8 INT8×INT8） | OPTYPE=RELU，KERNELTYPE∈{0,5,1,8} | fused_op_type==relu；Swiglu IsCapable 返回 GRAPH_PARAM_INVALID 落 ASW | `MatMulASWKernel`(0) / `MatmulAswKernelABL1FullLoad`(5) / `AL1FullLoad`(1) / `BL1FullLoad`(8) 带 FusedOpType::RELU | 设 asw_tiling.cpp:338 GetTilingKey + util.cpp:218 GetKernelType；读 arch35 entry:73 RELU |

注：arch35 上 gelu 不可达（asw AnalyzeAttrs 只接受 relu/swiglu，:35-38）。

---

## gemm_v3（addmm/baddbmm 累加 GEMM，无量化）

arch 顶层分流（gemmv3_tiling.cpp:54-57）：IsAdvancedSocVersion→A5 GemmV3Tiling.DoTiling；否则 TilingRegistry.DoTilingImpl（GemmV3BaseTiling prio0 / MatmulV3BaseTiling prio1）。

### A2A3（910B/910_93）

6 维编译期 TilingKey：LOADMODE × SPLITCOREMODE × FIXOPTI × MIXND2NZ × SPECIALOPT(K_SHIFT) × FP32ADDMM。

| 分支 | TilingKey 字段 | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| GemmV3BaseKernel（c 非 FP32 或 c==y dtype） | (BASE_FULLLOAD, BASE_SPLIT_K, BASE_FIXOPTI, MIXND2NZ_FALSE, K_NOT_SHIFT, FP32_ADDMM_ENABLE) 唯一组合 | prio0 GemmV3BaseTiling.IsCapable 限 soc∈{910B,910_93}+dtype；c 非纯 fp32 累加 | `PpMatMulNS::GemmV3BaseKernel`（手写 mmad cube+vector） | 设 gemm_v3_base_tiling.cpp:132-136 GET_TPL_TILING_KEY(BASE,BASE,BASE,NO_ND2NZ,BASE,TRUE)；读 gemm_v3.cpp:376-384 #else 块 INVOKE_GEMM_V3_BASE_KERNEL |
| mat_mul_v3 高阶树（IS_FP32_BIAS 路径） | mat_mul_v3 完整模板树 ~20 组合 | c==FP32 且 y!=FP32（16in32out）→ prio0 IsCapable false 回落 prio1 | `MatmulBaseKernel` / `MatmulBaseUnAlignedKernel` / `MatMulSingleCoreSplitKKernel` / `MatMulKernelDeterministicSplitK` / `MatMulMultiCoreSplitK` 等 | 读 gemm_v3.cpp:295-375 18 个 constexpr else-if；REGISTER_TILING_DEFAULT(MatmulTilingData) |

### A5（arch35，950/350）

7 维：API_LEVEL × A_TRANS × B_TRANS × BATCH_MODEL × MODEL × FULL_LOAD × L0C2OUT_MODEL。host GetGemmV3Priorities(DAV_3510)=={BASE} 单 ASW 模板。

| 分支 | TilingKey 字段 | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| ASW 高阶（on-the-fly） | (HIGH_LEVEL, A_TRANS, B_TRANS, FOR_BATCH, BASIC, NO_FULL_LOAD, ON_THE_FLY) 唯一 | IsAdvancedSocVersion(DAV_3510)；强制 alpha==beta==1.0；仅 2D；dtype 三组（FP16,FP16,FP32）/(BF16,BF16,FLOAT)/(FLOAT,FLOAT,FLOAT) | `MatmulV3Advanced::MatmulAswKernel`（MM_CFG_NO_PRELOAD，AIC_ONLY） | 设 arch35/gemmv3_tiling_key.cpp:21-27；读 arch35/gemm_v3.cpp:69-78 MMV3_IMPL_CLASS_TRNAS |

---

## transpose_batch_mat_mul（transpose 融合 BMM，纯浮点 + 可选 scale→INT8）

4 维 TilingKey：BATCH_SPLIT(2) × PP_MAT_MUL_EINSUM_MODE(1) × PERM_X1(4) × PERM_X2(4)（transpose_batch_mat_mul_tiling_key.h:34-44）。platform 顶层分流（tiling.cpp:43 IsAdvancedSocVersion）。

### A2A3（910B）

| 分支 | TilingKey 字段 | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| ND BMM_TRANS（permX1=[0,1,2] bsf=1） | PERM_X1=0_1_2 BATCH_SPLIT=0 | 通用 ND 栈，permX1=[0,1,2] | `TransposeBatchMatMulKernel` + `MM_CFG_NO_PRELOAD` | 读 transpose_batch_mat_mul.cpp:90-131（:104 BMM_TRANS） |
| ND TRANS_BMM_TRANS（permX1=[1,0,2] bsf=1） | PERM_X1=1_0_2 | A 转，merge-batch-into-M | 同上 MODE=TRANS_BMM_TRANS | 读 cpp:91-97 |
| ND *_TRANS_TRANS（bsf>1） | BATCH_SPLIT=1 | batchSplitFactor>1，out=[bsf,M,B*N/bsf] | 同上 _TRANS_TRANS | 读 cpp:105-118；host base_tiling.cpp:349 |
| ND PpMatMul einsum | PP_EINSUM=1，PERM_X2∈{0_1_2,0_2_1} | K≥65535 或 Batch*K≥65535 或 permX2=[0,2,1] 或全 fp32 | `PpMatmulEinSum<...,false,false/true>`（pp_matmul_ein_sum_kernel.h:37） | 设 einsum_tiling.cpp:215 GetTilingKey ppMatmulMode=1；读 cpp:119-131 |
| WeightNZ（x2=FRACTAL_NZ） | MM_CFG_K_SHIFT（独占） | FORMAT_X2==FRACTAL_NZ 编译宏；强制 permX1=[1,0,2]/permX2=[0,1,2]/bsf=1/bias=null | `TransposeBatchMatMulKernel`(NZ) + MM_CFG_K_SHIFT | 读 cpp:74-89（#if NZ） |

### A5（arch35）

| 分支 | TilingKey 字段 | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| ASW 4 分支 | (PERM_X1, PERM_X2=BTRANS, BATCH_SPLIT) ∈ 4 组合 | DAV_3510；aTran 恒 false（无 einsum 无 permX2_0_2_1） | `TransposeBatchMatMulAswKernel`（asw_kernel_advanced.h:32）+ MM_CFG_NO_PRELOAD | 读 arch35/transpose_batch_mat_mul.cpp:67-87；MM_REGISTER DAV_3510 BASE（asw_tiling.cpp:24） |

---

## transpose_quant_batch_mat_mul（FP8/MXFP8/HIFP8 quantized BMM + transpose）

4 维 TilingKey：PERM_X1(4) × PERM_X2(4) × BATCH_SPLIT(2，恒 FALSE) × PRECISION_MODE(4: FP8/MXFP8/HIFP8)（tiling_key.h:20-30）。仅 A5（DAV_3510）。

| 分支 | TilingKey 字段 | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| FP8（K-C per-channel，1C2V） | PRECISION_MODE=FP8，MIX_AIC_1_2 | sizeof(x2Scale)==4(float)；K 必须==512 且 N==128（TQBMM_VALID_K/N）；aivNum==2*aicNum | `TransposeQuantBatchMatMulAswKernel`（V 端 dequant：int32→fp32→scale→perTokenScale→half） | 设 asw_tiling.cpp:225-229 GetTilingKey；读 transpose_quant_batch_mat_mul.cpp:60-86（:76-80 FP8） |
| MXFP8（MicroScaling E8M0，AIC_ONLY） | PRECISION_MODE=MXFP8 | sizeof(x2Scale)==1(e8m0)；x1=x2=E4M3FN；K%64==0；groupSizeK==32 | 同上类，mm 用 `MatmulWithScalePolicy` 折 scale 进 cube | 读 entry:81-86（MXFP8）；block_advanced.h MX offset |
| HIFP8（T-C，scale UINT64，AIC_ONLY） | PRECISION_MODE=HIFP8 | sizeof(x2Scale)==8(uint64)；x1=x2=HIFLOAT8；perm_x2 允许 [0,2,1] | 同上类，mm 用 `TQBmmCustomMatmulPolicy` + `TQBmmCustomCopyCubeOut`(DUAL_DST_SPLIT_M) | 读 entry:71-75（HIFP8） |

注：BATCH_SPLIT_TRUE 无合法 TPL 项（batch_split_factor 硬约束=1，infershape:216）。

---

## weight_quant_batch_matmul_v2（weight-only quant BMM，反量化权重）

TilingKey 由 7+ tiling 模板优先级 registry（registry.cpp:33-44）竞争决定，首中即用。SOC 顶层分流（registry.cpp:77）：310P→WEIGHT_NZ 独占；supportMmadS8S4→{ITERBATCH,ASW}(arch35)；否则全 registry(910B)。

### arch22（910B/910_93，全 registry）

| 分支 | algo / subAlgoCustom | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| CUSTOM（兜底） | algo=3 subAlgo=CUSTOM_ANTIQUANT=3 | IsCapable 默认 true；唯一拒：antiQuantScaleDtype∈{uint64,int64} | `WeightQuantBatchMatmulV2CustomKernel` | 设 tiling_custom.cpp:693-722；读 cpp:181-183 |
| MSD | algo=3 subAlgo=MSD_MULTI_CORE=6 | 不 transA，cDtype!=int8，scale!=uint64/int64；perChannel m<=64 或 perGroup int4 | `MsdMultiCoreKernel` / `MsdSplitKKernel`(splitKFlag) / +HIGH_PRECISION(白名单) | 设 msd.cpp:382；读 cpp:189-236 |
| MSD_GROUP | algo=3 subAlgo=MSD_GROUP=7 | 非确定性；gs∈{64,128}；m<=gs/8；k<=13952；n<=aicNum*2048 | `WeightQuantBatchMatMulV2MsdGroupKernel` | 设 msd_group.h:61；DoMSDGroupSplitKOpTiling msd.cpp:297-344 |
| FIXPIPE | algo=2(FIXPIPE_ANTIQUANT) | antiQuantScaleDtype∈{uint64,int64}；cDtype=fp16；perChannel+transB | `WeightQuantBatchMatmulV2FixpipeKernel`(L0C→out，templateCustom A_FULL_LOAD/A_NORMAL) | 设 fixpipe.cpp:188；读 cpp:152-166 |
| SPLIT_K（MIX） | algo=3 subAlgo=MIX_SPLIT_K=9 | 仅 bf16*int8=bf16；perGroup+ND；命中 jyxc 白名单 | `WeightQuantBatchMatmulV2MixSplitKKernel` | 设 splitk.cpp:233；读 cpp:269-283 |
| CUSTOM_NZ_SPLITK | algo=0(VECTOR_ANTIQUANT) subAlgo=SPLIT_K=1 | perChannel+!transA+transB+NZ；64<m<=256；(n,k)%64 或白名单 | `WeightQuantBatchMatmulV2CustomNzSplitkKernel`(templateCustom A_MK_FULL_LOAD) | 设 custom_nz_splitk.cpp:168；读 cpp:357-371 |
| WEIGHT_NZ（perChannel/perGroup NZ） | algo=3 subAlgo=WEIGHT_NZ=8 | bFormat==NZ 触发（CUSTOM.GetTilingKey 换 subAlgo） | `WeightQuantBatchMatmulV2CustomWeightNzKernel` | 设 tiling_custom.cpp:695-697；读 cpp:285-299 |

### arch35（950/350，DAV_3510）

| 分支 | 编译条件 | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| ASW（s8s4 cube 直吃） | __CUBE_S8S4_S4S4__ | supportMmadS8S4；adaptive_sliding_window.h | `WeightQuantBatchMatmulV2BasicBlockController`（int8/int4 cube 无需先反量化） | 读 arch35/weight_quant_batch_matmul_v2.cpp:58-61 |
| IterBatch（batched iterate） | __CUBE_S8S4_S4S4__ | supportMmadS8S4；iterbatch.h，多 batch 复用 L1 | 同上 IterBatch 变体 | 读 arch35 entry:58-61 |
| RegBase/CMCT 反量化融合 | A16+WQBMMV2_S4 或 (S8+WEIGHT_ND) | Intrinsic_data_move_l12bt bf16；cmct_convertor.h | 反量化融进 cube L0B load 路径 | 读 arch35 entry:31-32 |
| Custom WeightNz（A16+S8+非ND） | 非 ND weight | NZ weight | `custom_weight_nz` 系列 | 读 arch35 entry:34-43 |

### 310P

| 分支 | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|
| WeightNz（Performance/Kernel） | transB+NZ+weight 维数∈[4,8]；batchY 全=1→Performance 否则 Kernel | `WeightQuantBatchMatmulV2WeightNzPerformanceKernel` / `WeightNzKernel` | 设 weight_nz_tiling.cpp:734；读 cpp:374-390（#else 非 220/3003） |

---

## rotate_quant（rotation matmul + 动态量化融合）

两 arch 均 GetTilingKey 恒返回 DEFAULT_TILING_KEY=0（无 TilingKey 分支），shape 驱动落 tilingData 数值，CMake 编译期选 arch 二进制。

| 分支 | TilingKey | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| arch22（1C2V GM 中转） | 0（常量） | ascend910b/910_93；x=[M,N]，N 整除 K，K∈[16,1024] | `RotateQuant<xDtype,yDtype,MT>`（rotate_quant.h）Membase 1C2V，AIC matmul 写 workspace + AIV absmax+量化 | 设 rotate_quant_tiling.cpp:386；读 rotate_quant.cpp:28 entry MIX_AIC_1_2 |
| arch35（CMCT 融合） | 0（常量） | ascend950；K∈{32,64,128}；rotType=2D rot(B=1)/3D rot(B=nKRatio>1) | `RotateQuantCmctKernel`（BlockMmad+BlockEpilogueRotateQuant，同核 epilogue MX 量化，无 GM 中转） | 设 arch35/tiling.cpp:502；读 arch35/rotate_quant.cpp:25 entry MIX_AIC_1_2 |

注：scaleAlg(0/1/2)/roundMode/dstTypeMax/hasAlpha 全进 tilingData 由 epilogue 读，非模板分支。

---

## dual_level_quant_batch_matmul（二级 MX perGroup mxfp4 GEMM，仅 A5）

9 字段位域 TilingKey（ASCENDC_TPL_ARGS_DECL，tiling_key.h:44-65）：SOC_VERSION_TYPE(4) / SUB_SOC_VERSION_TYPE(2) / TEMPLATE_CUSTOM(8) / LEVEL1_QUANT_TYPE(4) / LEVEL0_QUANT_TYPE(4) / TRANS_A(bool) / TRANS_B(bool) / HAS_BIAS(bool) / IS_WEIGHT_NZ(bool)。

| 分支 | TilingKey 字段 | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| ASW CubeBound（唯一分支） | SOC=DLQBMM_SOC_RESERVERD(0) / SUB=DEFAULT(0) / TEMPLATE=CUBEBOUND(0) / L1=MX(4) / L0=PER_GROUP(3) / TRANS_A=false / TRANS_B=true / HAS_BIAS∈{0,1} / IS_WEIGHT_NZ=true | DAV_3510 硬门（aicNum:aivNum==1:2 强校验）；checker 硬锁 transA=false/transB=true/x2=FRACTAL_NZ/level1=MX/level0=PER_GROUP/groupSize=32/512 | `BasicBlockController<DTYPE_X1...DTYPE_Y,false,true,HAS_BIAS>`（CV-fusion V↔C ping-pong） | 设 adaptive_sliding_window_tiling.cpp:94 硬编码全字段；读 arch35/dual_level_quant_batch_matmul.cpp:35 entry |

注：无其它模板分支（无 NO_QUANT/PERCHANNEL 等，与 GMM 类多模板形成对比）。HAS_BIAS 二值位构最多 2 编译产物。

---

## sparse_tensor_dense_mat_mul（稀疏-稠密 scatter-add，非 cube，纯 AIV SIMT）

TilingKey 由 dtype + adjoint + 退化 shape 三维查表（无 size-based 多模板）。仅 arch35（def.cpp:78-79 仅注册 ascend950/ascend350）。

| 分支 | TilingKey | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| B16_ADJA_ADJB | 10001 | x1_values/x2=FLOAT16 + adjoint_a=true + adjoint_b=true | `SparseTensorDenseMatMulB16<...,half,float,true,true>`（SIMT atomic-add 到 fp32 workspace + SIMD Cast 回 fp16） | 设 tiling_arch35.cpp:339-348；读 sparse_tensor_dense_mat_mul.cpp:52-55 |
| B16_ADJA_NOT_ADJB | 10002 | FLOAT16 + adjA=true + adjB=false | 同上 ADJ_A=false ADJ_B=true | 设 :342-343；读 cpp:56-59 |
| B16_NOT_ADJA_ADJB | 10003 | FLOAT16 + adjA=false + adjB=true | 同上 | 设 :345-346；读 cpp:60-63 |
| B16_NOT_ADJA_NOT_ADJB | 10004 | FLOAT16 + adjA=false + adjB=false（主路径） | 同上 | 设 :347；读 cpp:64-67 |
| B32_ADJA_ADJB | 20001 | x1_values/x2∈{FLOAT,INT32} + adjA=adjB=true | `SparseTensorDenseMatMulB32<...>`（直接 atomic-add 到 y GM，无 workspace/Cast） | 设 :349-358 else；读 cpp:68-71 |
| B32_ADJA_NOT_ADJB | 20002 | FLOAT/INT32 + adjA=true + adjB=false | 同上 | 设 :352-353；读 cpp:72-75 |
| B32_NOT_ADJA_ADJB | 20003 | FLOAT/INT32 + adjA=false + adjB=true | 同上 | 设 :355-356；读 cpp:76-79 |
| B32_NOT_ADJA_NOT_ADJB | 20004 | FLOAT/INT32 + adjA=false + adjB=false（B32 主路径） | 同上 | 设 :357；读 cpp:80-83 |
| EMPTY_Y | 30000 | m==0 或 p==0（输出元素数=0） | 无 kernel 类（entry 空体） | 设 :330-332 IsEmptyOutput；读 cpp:84-85 |
| ZEROING_Y | 40000 | n==0（内维 0，输出全 0 需写 0） | `SparseTensorDenseMatMulZeroing<T_VAL>`（仅 InitGlobalMemory 清零 y 分核段） | 设 :333-335 IsZeroingOutput；读 cpp:86-88 |

---

## shape→tile 关键阈值汇总（跨算子，已 trace 注释依据）

| 阈值 | 值 | 用途 | trace |
|---|---|---|---|
| innerPrecise 两值 | 0=高精度 / 1=高性能 | fused_mat_mul add/mul MixWithoutQueActKernel 模板枚举（shape 无关） | tilingkey.h:148/160/184 等 INNER_PRECISE |
| SMALL_N_BASE_M | k>=2048→256 / k>=128→512 / else 1024；add/mul fp32→512 else 1024 | fused_mat_mul small-N baseM 拉伸 | asw_basic_tiling.cpp:160 AdjustSmallNTiling |
| SMALL_N 触发 | none/relu N<16；add/mul N<=32 且 K<=4096 | fused_mat_mul IsSmallNShape | asw_basic_tiling.cpp:36 |
| StreamK add/mul 门槛 | totalMNCnt(256 对齐)<=aicNum/2 | fused_mat_mul 纯 SK（否则产 DP fixpipe tile 无法融合 x3） | basic_streamk_tiling.cpp:50 |
| workspace(fused_mat_mul) | 16MB 固定 | 默认 workspace | tiling.cpp:487 |
| workspace(gemm_v3 A2A3) | 2*m0*n0*blockDim*sizeof(float)+libApiWs | GemmV3BaseKernel cv 中转 | gemm_v3_base_tiling.cpp:142-150 |
| alpha==beta==1.0 | \|val-1.0\|<1e-6 | gemm_v3 A5 强制（on-the-fly 无法 fixpipe 阶段加 c） | gemmv3_tiling.cpp:232 |
| 内轴 65535 / Batch*K 65536 | SUPPORTED_INNER_AXIS | transpose_batch_mat_mul ND2NZ 上限，超则落 einsum 栈 | einsum_tiling.cpp:79/96-99 |
| FP8 K=512/N=128 | TQBMM_VALID_K/N | transpose_quant_batch_mat_mul FP8 硬 shape 门 | common.h:42-43 |
| MXFP8 K%64==0 | K_ALIGNMENT64 | transpose_quant_batch_mat_mul MX group 对齐 | common.h:68 |
| groupSizeK==32 | SUPPORTED_GROUP_SIZE | transpose_quant / dual_level MX | common.h:53 / checker.cpp:66 |
| level0GroupSize==512 | DEFAULT_LEVEL0_GROUP_SIZE | dual_level_quant level0 perGroup | dual_level checker.cpp:71 |
| Swiglu 白名单 | 17 组 LLM shape | fused_quant_mat_mul arch35 swiglu 性能保护 | swiglu_tiling.cpp:34-44 |
| Swiglu baseN/M 自适应 | baseN 256→64 / baseM 128→16 | fused_quant arch35 swiglu | swiglu_tiling.cpp:300-317 |
| MSD_M_LIMIT | 64 | weight_quant perChannel MSD m 上限 | msd.cpp:32 |
| MSD_PERCHANNEL_MAX_K/N | 13696 / 32000 | weight_quant MSD splitK 触发 | msd.cpp:33-34 |
| MSD_GROUP k/n 上限 | k<=13952 / n<=aicNum*2048 | weight_quant MSD_GROUP | msd_group.cpp:88-94 |
| CUSTOM_NZ_SPLITK m 范围 | 64<m<=256（M_MIN/M_MAX） | weight_quant NZ splitK | custom_nz_splitk.cpp:94-103 |
| groupSize | 64(W8/W4) / 128(W4 only) | weight_quant perGroup | msd_group.cpp:78-86 / custom.cpp:57 |
| groupPack*gs | =1024（gs=128→pack=8 / gs=64→pack=16） | weight_quant MSD_GROUP cube N 对齐 | msd.cpp:303 |
| MAX_SHAPE_DIM | 65535 | weight_quant Custom NZ k,n 上限 | custom_nz_splitk.cpp |
| BASIC_BLOCK_K_128_BYTE | 128B 对齐 | gemm_v3 A5 asw baseM/baseN 对齐 | matmul_v3_asw_tiling.cpp:39/42 |
| BASEK_LIMIT | 4095 | fused_quant swiglu 防 L0A 64KB 溢出 | swiglu_tiling.cpp:51 |
| stepKa 上限 | ≤4 | transpose_quant MXFP8 防 issue queue 阻塞 | asw_tiling.cpp:191-192 |
| SIMT 每核线程 | 2048（SIMT_MAX_THREAD_NUM） | sparse_tensor_dense_mat_mul | base.h:26 / tiling_arch35.cpp:35 |
| SIMT DCache | 64KB（SIMT_DCACHE_SIZE） | sparse_tensor_dense_mat_mul 占 UB | tiling_arch35.cpp:36 |
| ONE_CORE_MIN_COPY_BYTES | 16KB（coreMinElemNum=4096） | sparse init/output 分核门槛 | tiling_arch35.cpp:656-657 |
| rotate_quant K（arch22） | [16,1024]，N 整除 K，N∈[128,16000] | rotate_quant A2A3 硬约束 | arch22/tiling.cpp:181-187 |
| rotate_quant K（arch35） | ∈{32,64,128} | rotate_quant A5 MX 块对齐 | arch35/tiling.cpp:332 |

注：trace 标 untraced 的项——ASCENDC_TPL_* 宏位编码定义（CANN SDK ascendc/host_api/tiling/template_argument.h，本仓无源）；CheckSupportConditionQbmm（Legacy lib 动态符号，源码不在本仓）；arch35 adaptive_sliding_window base block 计算内部（base_block_calculator.cpp / l1_tiling_data_calculator.cpp）；A5 ascend350 与 ascend950 ini 真值差异（无 Ascend350*.ini，平台映射未确认）；ascend910_93 走 IsAdvancedSocVersion 哪条分支未实跑验证（推断同 910b 落 BaseTiling）。
