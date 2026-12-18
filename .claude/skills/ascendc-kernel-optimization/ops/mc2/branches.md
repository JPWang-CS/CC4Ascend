# MC2 类 TilingKey 分支总表

跨 29 个 MC2 类算子的 TilingKey / dispatch 模板 / 选择条件 / trace。按算子分组。Cube+通信融合类在前，纯通信/window 类在后。

trace 真源：`ops-transformer_AI/mc2/${op}/op_host/op_tiling/` 设 key，`op_kernel/*.cpp` 读 key。

约定：
- `key 设：file:line` 指 host tiling 调 `SetTilingKey(...)` 或 `GET_TPL_TILING_KEY(...)`
- `key 读：file:line` 指 kernel 入口 `TILING_KEY_IS(...)` / `ASCENDC_TPL_SEL` / `if constexpr`
- "未 trace" = trace JSON 明确标 untraced 的项；不编
- 极简正式保留"矩阵"

---

## matmul_all_reduce（Cube+AllReduce 融合，canonical base）

host dispatcher 按 npuArch 二分 tiling 注册表：DAV_3510 → A5（950.cpp:403 MatmulAllReduceTilingA5）；否则（含 DAV_2002=310P / DAV_2201=910B）→ A2A3（910.cpp:349 MatmulAllReduceTiling910）。本表聚焦 FP MM 主路径；量化/weight-quant 作为 MM_TYPE 分支列出。

### A2A3（arch22，910.cpp:50-77）

| 分支 | TilingKey | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| FP cube-only | `260`（FP_MM_CUBE_ONLY，MIXND2NZ_FALSE） | disableMixNd2nz==FALSE && !enableBiasConvert && !isAdd（910.cpp:64-67），AIC_1_0 | `Mc2MatmulBaseKernel`（910_general.h:122，ON_CUBE） | 设 tiling_key.h:392-414；读 matmul_all_reduce.cpp:118-126 |
| FP cube+vector | `256`（FP_MM，MIXND2NZ_FALSE） | 脱离 cube-only（MRN isAdd=true / bias 需 bf16→fp32）但 B 无需 ND2NZ | `Mc2MatmulBaseKernel`（ON_CUBE_AND_VECTOR） | 设 tiling_key.h:392-414；读 cpp:118-126 |
| FP UnAligned | `0`（FP_MM，MIXND2NZ_TRUE） | B 内轴不对齐 / 超 ND2NZ_ON_THE_FLY_LIMIT / NeedNd2NzVnchw（matmul_v3_base_tiling.cpp:481-497） | `Mc2MatmulBaseUnAlignedKernel` | 设 910.cpp:122-125；读 cpp:118-126 |
| EMPTY_INPUT | EMPTY_INPUT=T 分支 | isKZero_（base.cpp:926-947） | 同上空矩阵旁路 | 设 tiling_key.h:392-414 |
| QUANT_MATMUL | `MM_TYPE=QUANT_MATMUL` × `ORIG_DTYPE`（INT8×BF16 / INT8×FP16 / else） | 编译期 `__CCE_AICORE__==220` 三段条件化 | `QuantMatmulAllReduceTilingData`，KERNEL_TYPE_SEL(MIX_AIC_1_1 / 1_2) | 设 tiling_key.h:419-522；BF16 key 4104/20488/8/16392/4136/20520/40/16424 |
| WEIGHT_QUANT_MATMUL | `MM_TYPE=WEIGHT_QUANT` × `SUB_ALGORITHM_CUSTOM`（CUSTOM_ANTIQUANT 等）| weight-quant 反量化路径 | 12+4=16 子键 | 设 tiling_key.h:524-557 |

### A5（arch35，950.cpp:134 GetTilingKey）

| 分支 | TilingKey | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| AllReduce 单段 | `GET_TPL_TILING_KEY(MMTYPE_FP_MM, isA2ARSAG=false, commMode, matmulWithAdd)` | rankDim∉{4,8} 或非标准卡 | `Mc2MatmulAswKernel`（based_all_reduce.h:20） | 设 apt_tiling_key.h:141-161；读 apt.cpp:77-83 |
| A2A_RS_AG | `APT_A2A_RS_AG=true` | IsUseA2APath = DAV_3510 && rankDim∈{4,8}（mc2_tiling_utils.h:284） | `Mc2MatmulAswKernel + ReduceSumAndAllGather`（a2a_rs_ag.h:25） | 设 950.cpp:134；读 apt.cpp:253-255 |
| quant KERNEL_TYPE | NO_VEC_EPILOGUE_WITH_MMAPI / VEC_EPILOGUE_WITH_MMAPI / VEC_EPILOGUE_WITH_CUSTOM_MM | pertoken 需 vector epilogue；perblock 自定义 mm | `Mc2MatmulV3Advanced` variant | 设 apt_tiling_key.h |

注：A2A3 determinism 默认关；A5 默认开。CheckCommModeA2 base.cpp:1586-1598：A2 comm_mode 只能 ai_cpu/null。

---

## grouped_mat_mul_all_reduce（Grouped MM + AllReduce）

| 分支 | TilingKey | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| fp16/bf16 单分支 | `0`（唯一） | 无条件 host 恒 SetTilingKey(0)（tiling.cpp:379）；dtype 由编译期 DTYPE_X/DTYPE_WEIGHT 宏下发 | `MMImplType<xType,weightType,yType,biasType,CFG_MDL>` → `GMMCompute<mmType>` → `GMMProcess<>`（ND non-transpose） | 设 tiling.cpp:379；读 arch22/grouped_mat_mul_all_reduce.cpp:79 |

注：arch22 AIC-only。所有 shape 驱动分支在 kernel 运行时 GMMProcess.Process 逐 group 动态计算（baseN 自适应 BEST_BASEN=256，baseK 上限 MAX_BASE_K=128，splitM/numBlocksN 二级分核，MAX_TURN_NUM=16 通信轮次上限）。无 GEMV 路径（小 M 仍走 Cube padding）。

---

## inplace_matmul_all_reduce_add_rms_norm（matmul-allreduce + add + rmsnorm 融合）

复用父算子 MatmulAllReduceAddRmsNormTiling 模板（prio 2，inplace...tiling.cpp:41-42）。两级键机制：mc2 key 选 cube kernel，ARN sub-key 嵌 tiling data 选 vector kernel。

| 分支 | TilingKey | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| mc2 key=260 | cube-only（MIXND2NZ_FALSE） | disableMixNd2nz==FALSE && !enableBiasConvert && !isAdd | `Mc2MatmulBaseKernel`（ON_CUBE） | 设 matmul_all_reduce_tiling_910.cpp:64-67；读 inplace...cpp:122 |
| mc2 key=256 | cube+vector（MIXND2NZ_FALSE） | isAdd=true(MRN 融合 add) 或 enableBiasConvert | `Mc2MatmulBaseKernel`（ON_CUBE_AND_VECTOR） | 同上；读 cpp:122 |
| mc2 key=0 | UnAligned（MIXND2NZ_TRUE） | B 需 ND2NZ 重排 | `Mc2MatmulBaseUnAlignedKernel` | 同上 |
| ARN sub-key | SPLIT_D / SINGLE_N / MERGE_N / MULTI_N / NORMAL（按 numCol 选 5 种） | numCol>12288(b16)/10240(fp32)→SPLIT_D；blockFactor==1→SINGLE_N；numColAlign≤2000→MERGE_N；fp16 + 16 对齐→MULTI_N；else NORMAL | `MatmulAllReduceAddRmsNorm910General`（mm_allreduce_add_rms_norm_910_general.h:33） | 设 common_add_rms_norm_tiling.cpp:216-246；ARNKeyTile/ARNKeyTail 嵌入 tiling data |

---

## matmul_all_reduce_add_rms_norm（与 inplace 同源，非 inplace 变体）

同 inplace_matmul_all_reduce_add_rms_norm 的 mc2/ARN 两级键。trace：op_def → matmul_all_reduce_add_rms_norm_tiling.cpp:199 DefaultTilingFunc → MatmulAllReduceAddRmsNormTiling::GetTilingKey（:184）→ MatmulAllReduceTiling910::GetTilingKey（matmul_all_reduce_tiling_910.cpp:50-77）。kernel 入口 arch22/matmul_all_reduce_add_rms_norm.cpp:116 TILING_KEY_IS(260)‖256 → INVOKE_MC2_ARN_910_OP_IMPL(Mc2MatmulBaseKernel)。

---

## matmul_reduce_scatter_v2（Cube + ReduceScatter 融合）

### A2A3（arch22，aiv_mode）

| 分支 | TilingKey | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| large-M | `GET_TPL_TILING_KEY(isBias, isTransA=false, isTransB, isSmallM=0, biasDType∈{0=FP16,1=BF16,2=FP32})` | isSmallM=false（大 M） | `MatmulReduceScatterAivMode`（aiv_mode.h:168，CatlassMatmul + AIVComm 串行，no overlap） | 设 aiv_mode_tiling.cpp:666 GetTilingKey；读 arch22/matmul_reduce_scatter_v2.cpp:48-59 |
| small-M | `TPL_IS_SMALLM=1` | M≤2048 && N>512 && !is910C && !quant && M·N·2<180MB（aiv_mode_tiling.cpp:642-654） | `MatmulReduceScatterAivModeSmallM`（smallM.h:50，decision-tree tiling） | 设 :671；读 cpp:60-72 |

注：commMode 必 =='aiv'（a2a3.cpp:36）。tiling 由 hash-coded lookup table（g_...CodeMap）或 small-M decision tree 选，参数对开发者不透明（trained constants）。

### A5（arch35，apt）

| 分支 | TilingKey | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| fp16/bf16 native ReduceScatter | `TPL_COMMALG=CCU_REDUCESUM` | 非 4P/8P 标准卡 | `MatmulReduceScatterFP16BF16`（legacy，serial within tile） | 设 tiling_base.cpp:253/259；读 apt.cpp:101-103 |
| fp16/bf16 A2A+VecReduce | `TPL_COMMALG=CCU_ALL2ALL_VEC_REDUCE` | IsUseA2APath（4P 标准/8P）&& commMode==CCU | `MatmulA2AVecReduceFP16BF16`（cube/vector cross-core ping-pong overlap） | 设 tiling_base.cpp:279；读 apt.cpp:99-100 |
| fp8/hif8/fp4 pertensor MX | `SCALETYPE=PERTENSOR 或 MX(fp8e8m0)` | DAV_3510 + fp8/fp4 + pertensor 或 MX scale | `QuantBmm(A2AVec)ReduceFP8HiF8`（MatMulASWKernel + fp8_e8m0_t 累加器 variant） | 设 quant_bmm...tiling.cpp:528；读 apt.cpp:118-123 |
| perblock | `TPL_ISPERBLOCK=1` | perblock quant（scale [ceil(M/128),ceil(K/128)]） | `Mc2QuantBatchMatmulV3::MatMulPerBlockASWNonContiguous` | 设 :558；读 apt.cpp:124-131 |

注：A2A 需 2× result buffer（sendBuf + recvBuf，tiling_base.cpp:245）。perblock 当 `orgMValue%(128·rankDim)!=0` → isSerial_，无 formulaic M-split。

---

## matmul_allto_all（MatMul + AllToAll 融合）

### A5（arch35）— A2A3 路径未 trace

| 分支 | TilingKey | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| NON_QUANT | `GET_TPL_TILING_KEY(NON_QUANT_MODE=0, X2TRANSPOSE{0,1}, DTYPEBIAS{SAME=0,FP32=1}, COMMMODE{CCU=0,AICPU=1})`（8 组合） | x1/x2 同 dtype∈{BF16,FP16}（util_tiling.cpp:764） | `MatmulAlltoAllArch35`（arch35.h:26） | 设 fp_matmul_allto_all_tiling_base.cpp:286；读 matmul_allto_all_apt.cpp:114-121 |
| KC_QUANT | `KC_QUANT_MODE=1` × X2TRANSPOSE × DTYPEBIAS=FP32 × COMMMODE（4 组合） | x1QuantMode==3(PerToken) && x2QuantMode==2(PerChannel)（util_tiling.cpp:767） | `KcQuantMatmulAlltoAllArch35`（kc_quant_..._arch35.h:21） | 设 kc_quant...tiling_base.cpp:493；读 apt.cpp:132-135 |
| MX_QUANT | `MX_QUANT_MODE=2` × X2TRANSPOSE × DTYPEBIAS=FP32 × COMMMODE（4 组合） | x1/x2QuantMode==6,6（MX，group=64） | `MxQuantMatmulAlltoAllArch35` | 设 mx_quant...tiling_base.cpp；读 apt.cpp |

---

## batch_mat_mul_reduce_scatter_allto_all（BMM+ReduceScatter+Add+AlltoAll）

| 分支 | TilingKey 字段 | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| bit0 Y_SHARD | 0=沿 H 分片 / 1=沿 C 分片 | attr y_shard_type（def.cpp:51） | Shard0=`BatchMatMulReduceScatterAlltoAllShard0`（shard_zero.h）/ Shard1=`BatchMatMulReduceScatterAlltoAll`（.h） | 设 tiling.cpp:231 GET_TPL_TILING_KEY；读 arch22/.cpp:75-83,90-98 |
| bit1 WEIGHT_TRANSPOSE | 0/1 | attr transpose_weight（def.cpp:52） | `bType=MatmulType<...,IS_TRANS>` 影响权重读取 | 设 :807 isWeightTrans；读 .h:59 |
| bit2 IS_BIAS | 0/1 | bias input 是否非空 | `NEED_BIAS` → InitBuffers .h:463-472 + Add 通路 .h:865-927 | 设 :818 isBias；读 .h:53 |
| bit3 LITE | 0/1 | c≤640 && yShard==1（:807 isLite） | 轻量 buffer 切分 | 设 :231；读 kernel |

key 由 4 布尔笛卡尔积编码（GET_TPL_TILING_KEY(yShardFlag, isWeightTrans, isBias, isLite)，tiling.cpp:231）。shape 分块只进 TilingData 不进 key。

---

## all_gather_matmul_v2（AllGather-then-MatMul）

### A2A3（arch22，aiv_mode，tiling_a2a3.cpp:28）

| 分支 | TilingKey | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| aiv_mode | `GET_TPL_TILING_KEY(isBias, isTransposeX1, isTransposeX2)` | npuArch != DAV_3510 AND comm_mode=='aiv'（强制，:33）；dtype INT8/INT4/FP16/BF16；rankSize∈{2,4,8} | `AllGatherMatmulAIVMode`（all_gather_matmul_aiv_mode.h:93） | 设 aiv_mode_tiling.cpp:93；读 arch22/all_gather_matmul_v2.cpp:46 |

注：isBias 恒 false（aiv mode 拒 bias，:350-354）；transA 恒 false（kernel ParamType 强制）。4 个有效组合。

### A5（arch35，apt）

| 分支 | TilingKey | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| fp16/bf16 base | `INPUT_IS_BF16FP16=1, TRANS_B{0,1}, OUTPUTDTYPE, QUANTMMMODE=TPL_DEFAULT_MODE, SCALETYPE=NOT_MX, HCCL_COMM_MODE{0,1}` | DAV_3510 + x1/x2∈{FP16,BF16} + x1Scale/x2Scale nullptr（tiling_v2.cpp:47 IsCapable） | `AllGatherMatmulFP16BF16`（arch35/all_gather_matmul_fp16_bf16.h:42） | 设 tiling_a5.cpp:26；读 apt |

量化五形态（fp16/bf16 plain / fp8-int quant pertensor/perchannel / perblock[128] / mx[32]）作 IsCapable/scenario 分流，未 trace 具体子 key。

---

## allto_allv_quant_grouped_mat_mul（AlltoAllv+Permute+QuantGMM）

TPL-arg 机制（非位编码）：`ASCENDC_TPL_ARGS_DECL` 声明 3 个模板参数 `GMM_WEIGHT_TRANSPOSE(bool) × MM_WEIGHT_TRANSPOSE(bool) × COMM_MODE(uint 1bit, [CCU=0,AICPU=1])`（tiling_key.h:34-55）。8 个 kernel 特化。

| 分支 | TilingKey | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| TTQuant（prio 1） | `GET_TPL_TILING_KEY(transGmmWeight, transMmWeight, commMode)` | gmmX==HIFLOAT8 && gmmWeight==HIFLOAT8（tt_tiling.cpp:28-36）；PERTENSOR(1)，scale=1D float32 | `AlltoAllvTTQuantGmmTiling`（手工 SetTilingParams，baseM≤256/baseN≤256/baseK≤128） | 设 tt_tiling.cpp:434 REGISTER prio1；读 apt.cpp:55-62 |
| MXQuant（prio 2） | 同上 key 编码 | gmmX/gmmWeight∈{E5M2,E4M3,E2M1}（mx_tiling.cpp:25-38）；MX(6)，scale=e8m0，groupSize 分解 M=1,N=1,K=32 | `AlltoAllvMXQuantGmmTiling` 委托 Mc2GroupedQbmmTiling，packFactor=2（fp4 通信量减半） | 设 mx_tiling.cpp:606 prio2；读 apt.cpp |

注：quant 模式（pertensor/mx）不进 TilingKey，是编译期宏 `ORIG_DTYPE_GMM_X_SCALE` 选（a2av_gmm_utils.h:36-52）。实际只 1 份 kernel 源码 + 8 个 TilingKey 特化实例。

---

## mega_moe（分布式 MoE 全流水：dispatch→GMM1→SwiGLU→GMM2→combine）

### arch22（mega_moe_tiling_arch22.cpp:1171-1194）

| 分支 | TilingKey | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| 5 维 TPL | `TPL_IS_TRANSPOSE_W1 × W2 × TPL_QUANT_MODE(NO_QUANT=0/PER_TENSOR=1) × TPL_QUANT_OUT_TYPE(UNDEFINED=0/INT8=1) × TPL_ARCH(910B=0/910_93=1)` | isQuantRouting = w1dtype∉{FP16,BF16}（:882）；isW4A8 = w1∈{INT4,INT32}（:883） | MegaMoeTilingDataQuant（含 MoeInitRoutingQuantV2） / MegaMoeTilingDataNonQuant（含 MoeInitRoutingV2），共享 MegaMoeA2A3TilingData common | 设 :1191-1194 GET_TPL_TILING_KEY；读 mega_moe.cpp:45-80（按 isA2(TPL_ARCH) 分 MegaMoeA2 / MegaMoe） |

### arch35（mega_moe_tiling.cpp:257-270 CalTilingKey）

| 分支 | TilingKey | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| 5 维 TPL | `DISPATCH_QUANT_MODE(只列 MXFP=4) × DISPATCH_QUANT_OUT_DTYPE(E5M2=3/E4M3FN=4/E2M1=5) × COMBINE_QUANT_OUT_TYPE(NO_QUANT=0/E5M2=3/E4M3FN=4) × COMM_MODE(MTE=0/URMA=1) × TOPK_WEIGHTS_TYPE(DISABLED=0/ENABLED=1)` | groupedMatmulMode 由 dtype/format 推 A8W4/A8W8_NZ/A4W4/A4W4_NZ/GENERAL（:528-548）；isA8W8DtypePair（apt.cpp:68-72）→MegaMoeWave，else MegaMoe base | MegaMoeTilingData（单一结构） | 设 mega_moe_tiling_key.h:47-56；读 mega_moe_apt.cpp:64,91（CommModeType 选 Wave(MTE) vs Layered(URMA)） |

注：topoType host 硬编码 MTE=0（:265）。URMA 强制 H%1024==0（MTE 仅 %32，W4 NZ_C0_32 仅 %64，mega_moe_tiling.cpp:1593-1595）。几乎无纯 shape 阈值切 kernel 类，分支维度是 dtype/format/通信拓扑/量化模式。

---

# 纯通信 / window 类

## moe_distribute_dispatch（EP-AllToAllV distribute）

| 分支 | TilingKey 编码 | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| bitfield `(ARCH_TAG<<11)\|(COMM_MODE<<9)\|(FULLMESH<<7)\|(SCALE<<6)\|QUANT_MODE` | QUANT_MODE 4bit / SCALE 1bit / FULLMESH 2bit / COMM_MODE 2bit / ARCH_TAG 2bit（tiling_key_decl.h:30-39） | quantMode→NO_QUANT(0)/STATIC(1)/PERTOKEN(2)；isScales→SCALE；fullMesh 恒 NO_FULLMESH(0)；layeredMode: A3A5 恒 MTE(0)，A2 看 isLayered；archTag 由 SoC 决定 | 见每 arch 行 | 设 tiling.cpp:586 CalTilingKey / tiling_a2a3.cpp:244；SetTilingKey@tiling.cpp:748 |
| A2 MTE 非量化 | key=0 | Ascend910B + !isLayered + quantMode=0 + 无 scales | `MoeDistributeDispatchA2<...,false,false,false,false>`（a2.cpp:40） | 设 tiling_a2a3.cpp:256；读 a2.cpp:39 |
| A2 AICPU 分层 | COMM_MODE=1 | Ascend910B + HCCL_INTRA_PCIE_ENABLE=1 && HCCL_INTRA_ROCE_ENABLE=0（tiling_a2a3.cpp:228-242） | `MoeDistributeDispatchA2Layered` / `...LayeredAicpu`（dataplaneMode 运行时分发，a2.cpp:44-57,70-98） | 设 :330；读 a2.cpp:44 |

注：与 moe_distribute_combine 必须配套使用。HCCL BatchWrite（opType=18，level0:fullmesh）写远端 window 内存，再 window status 空间做状态同步。

---

## moe_distribute_dispatch_setup（发送侧准备，四件套之一）

| 分支 | TilingKey | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| UNQUANT 无 scales | `1000` | quantMode==0 && scalesOptional==nullptr（BF16/FP16 输出） | `MoeDistributeDispatchSetup<XType,YType,UNQUANT(0),false>` | 设 tiling_base.cpp:765-771；读 dispatch_setup.cpp:36-41 |
| STATIC 有 scales | `1011` | quantMode==1 && scalesOptional!=nullptr（INT8/HIF8 输出） | `MoeDistributeDispatchSetup<...,STATIC_QUANT(1),true>` | 设 :765-771；读 :44-48 |
| PERTOKEN 无 scales | `1002` | quantMode==2 && scalesOptional==nullptr | `MoeDistributeDispatchSetup<...,PERTOKEN_DYNAMIC_QUANT(2),false>` | 设 :765-771；读 :49-53 |
| PERTOKEN 有 scales | `1012` | quantMode==2 && scalesOptional!=nullptr | `MoeDistributeDispatchSetup<...,PERTOKEN_DYNAMIC_QUANT(2),true>` | 设 :765-771；读 :54-58 |
| PERGROUP 无 scales | `1003` | quantMode==3 && scalesOptional==nullptr（FP8E5M2/E4M3 输出） | `MoeDistributeDispatchSetup<...,PERGROUP_DYNAMIC_QUANT(3),false>` | 设 :765-771；读 dispatch_setup.cpp |

注：quantMode=1 当前 aclnn 未开放，kernel/tiling 路径保留。INIT_TILINGKEY=1000@tiling_base.cpp:49 +quantMode +shared。

---

## moe_distribute_dispatch_teardown（接收侧收口）

| 分支 | TilingKey | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| UNQUANT 非共享 | `10000` | quantMode=0 + epRankId≥sharedExpertRankNum（BF16/FP16） | `MoeDistributeDispatchTeardown<DTYPE_X,DTYPE_EXPAND_X,UNQUANT,false,false>` | 设 tiling_base.cpp:762-773；读 teardown.cpp:35-47 |
| UNQUANT 共享 | `11000` | quantMode=0 + epRankId<sharedExpertRankNum（scope out 共享专家，实测不触发） | `...UNQUANT,false,true>` | 设 :767-769；读 :41-47 |
| MX_QUANT 非共享 | `10004` | quantMode=4（当前主力量化路径，FP8/INT8 输入，dynamicScales=fp8_e8m0） | `...MX_QUANT,false,false>` | 设 :762-773；读 :104-109 |
| MX_QUANT 共享 | `11004` | quantMode=4 + 共享专家（潜在 BUG：entry 内 op.Process() 被调两次，scope-out 未爆） | `...MX_QUANT,false,true>` | 读 :110-117 |
| STATIC_QUANT 非共享/共享 | `10011/11011` | host↔kernel 契约不一致：host 生成 10001/11001，kernel 检查 10011/11011；aclnn 未列入支持 | 未 trace 实例化 | 设 host :762-773；读 entry 检查 |

---

## moe_distribute_dispatch_v2（v2 版本，含 A2/A3/A5 三 arch）

| 分支 | TilingKey | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| A2 MTE/AICPU 非量化 | `ARCH_TAG=0, QUANT_MODE=0, SCALE∈{0,1}, FULLMESH=0, COMM_MODE∈{0(MTE),1(AICPU)}` | socVersion=='Ascend910B'（arch22 tiling_arch22.cpp:738）；commMode = isLayered?AICPU:MTE | `MoeDistributeDispatchA2`（MTE）/ `...A2Layered`/`A2LayeredAicpu`（dataplaneMode 分发） | 设 tiling_arch22.cpp:132-150；读 a2.cpp:27-112（BF16/FP16→MTE，INT8 按 ScaleMode 拆 4 子分支，INT32 packed） |
| A3 MTE | `ARCH_TAG=1, QUANT_MODE∈{0,1,2}, SCALE∈{0,1}, FULLMESH∈{0,1,2}, COMM_MODE=0(MTE)` | socVersion!='Ascend910B'（tiling_arch22.cpp:740-768）；FULLMESH_V2(comm_alg=='fullmesh_v2') / HIERARCHY('hierarchy') / NO_FULLMESH | `MoeDistributeDispatchV2` / `...FullMesh` / `...Layered`（a3.cpp:29-114，按 FullMesh×QuantMode 选） | 设 CalTilingKey:584-603；读 tiling_key.h:31-64（A3 五块） |

注：A2 路径用旧式 `TILINGKEY_BASE_A2=2000000000`，新式走 ASCENDC_TPL。quantMode 限 [0,2]（CheckQuantModePtr:802-813）。

---

## moe_distribute_dispatch_v3（v3 版本，仅 910_93/950）

| 分支 | TilingKey | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| A3 NO_QUANT | `quantMode=0, scale=0`（5 字段位拼：quantMode 4bit\|scale 1bit\|fullMesh 2bit\|commMode 2bit\|archTag 2bit） | SoC=ascend910_93, comm_alg 空/fullmesh, comm_quant_mode=0 | `MoeDistributeDispatchV2<...,NO_QUANT,false>`（v3 entry _a3.cpp:45-67） | 设 v2_tiling_arch22.cpp:584-603 CalTilingKey；读 a3.cpp:45-67 |
| A5 STATIC | `quantMode=1, scale=1` | A5 only（v2_tiling.cpp:165 注释 "static quant is only supported on A5"） | `MoeDistributeDispatchV2FullMesh` / `V2<...,STATIC_QUANT,ScaleMode>`（_apt.cpp:90-114） | 设 v2_tiling_arch35.cpp:1303-1322；读 _apt.cpp:90-114 |
| PERTOKEN | `quantMode=2, scale 0/1` | isScales(smooth scale)→scale=1 | `V2/FullMesh<...,PERTOKEN_DYNAMIC_QUANT,ScaleMode>` | 设 CalTilingKey；读 _a3.cpp:68-111 / _apt.cpp |

注：v3 仅 910_93 + 950 注册（def.cpp:149-150）。config.isMc2Context=true 时拒绝 layered（"does not support comm with context"，GetAttrAndSetTilingData:329-332）。

---

## moe_distribute_combine（v1，AllToAllV 收端聚合）

| 分支 | TilingKey | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| A2 MTE 非量化 | `0`（quant=0\|layer=MTE=0<<2\|arch=A2=0<<4） | Ascend910B + !isLayered + commQuantMode=0 | `MoeDistributeCombineA2<DTYPE_EXPAND_X,int32>`（v2 实现 include） | 设 tiling_a2a3.cpp:89-109 CalcTilingKey；读 a2.cpp:39-44 |
| A2 AICPU 非量化 | `4`（layer=AICPU=1<<2） | Ascend910B + isLayered（HCCL_INTRA_PCIE_ENABLE=1 && ROCE=0）+ commQuantMode=0 | `MoeDistributeCombineA2Layered(AIV)` / `...A2LayeredAicpu(AICPU)`（dataplaneMode 运行时分发，a2.cpp:45-59） | 设 :72-87,98-103；读 a2.cpp:45-59 |
| A2 AICPU int8 | `5`（quant=1\|layer=AICPU=1<<2） | isLayered=true && commQuantMode=2(int8) | `MoeDistributeCombineA2Layered<int8>`（仅 AIV dataplane，a2.cpp:64-69） | 设 :98-103；读 :60-70 |

TilingKey encoding template_argument.h:278-309 FastEncodeTilingKeyDirect：2-bit/field，key=quant\|layer<<2\|arch<<4。

---

## moe_distribute_combine_v2（v2，含 A2/A3/A5）

TPL 三元组 `QUANT_MODE[2bit] × LAYERED_MODE[2bit] × ARCH_TAG[2bit]`（tiling_key_decl.h:34-42）。QUANT_MODE: 0=NO_QUANT/2=INT8/3=MXFP8_E5M2/4=MXFP8_E4M3；LAYERED_MODE: 0=MTE/1=AICPU/2=CCU/3=HIERARCHY；ARCH_TAG: 0=A2/1=A3/2=A5。

| 分支 | TilingKey | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| A2 fullmesh MTE 非量化 | `0`（A2，NO_QUANT+MTE） | epWorldSize≤8 强制 fullmesh（arch22 tiling:87,141）+ commQuantMode=0 | `MoeDistributeCombineA2`（a2.h:121，BUFFER_NUM=2 flag-pong，Hccl<AICPU>） | 设 a2.cpp:44-49；读 a2.h:343-373 |
| A2 hierarchy AICPU NO_QUANT/INT8 | `AICPU=1<<2` (+INT8 quant=1) | epWorldSize>8 + commAlg='hierarchy'（或 HCCL 环境变量）+ commQuantMode 0/2 | `MoeDistributeCombineA2Layered(AIV)` / `...A2LayeredAicpu(AICPU)`（dataplane 分发） | 设 arch22 tiling:79-137；读 a2.cpp:50-74 |
| A3 fullmesh MTE NO_QUANT/INT8 | `arch=A3=1<<4` | Ascend910B3 + commAlg 空/fullmesh | `MoeDistributeCombineV2<MTE>`（v2.h:57，单缓冲 BUFFER_NUM=1，token 级流控掩盖延迟） | 设 v2_tiling.cpp:1601-1613 CalTilingKey；读 a3.cpp:42-48 |
| A3 hierarchy HIERARCHY | `layered=HIERARCHY=3<<2` | A3 + commAlg='hierarchy' | `MoeDistributeCombineV2Layered`（layered.h:55，BUFFER_NUM=2，三段核分工） | 设 CalTilingKey:1608-1611；读 a3.cpp:49-63 |
| A5 CCU NO_QUANT | `arch=A5=2<<4, layer=CCU=2<<2` | DAV_3510 + CCU engine（arch35 tiling:683） | `MoeDistributeCombineA5`（a5_ccu.h:59，BUFFER_NUM=2，AlltoAllvWrite 异步 + CalculateInit overlap） | 设 arch35 tiling:724-732；读 apt.cpp:42-46 / a5_ccu.h:434-462 |
| A5 MTE NO_QUANT/INT8/MXFP8_E5M2/E4M3 | `arch=A5, layer=MTE=0, quant∈{0,2,3,4}` | A5 + MTE 复用 A3 base tiling（arch35 tiling:838-839）；MXFP8 仅 A5 | `MoeDistributeCombineV2A5Mte`（a5_mte.h:58，BUFFER_NUM=2，QuantMode>UNQUANT 走 QuantProcess/DeQuantProcess） | 设 arch35 tiling:799-807；读 apt.cpp:47-54 |

注：INT8 量化仅 hierarchy 或特定 HCCL 环境变量下开启；MXFP8 仅 A5。commQuantMode A2A3 限 0/2（v2_tiling.cpp:336）。v3 走 context 通路时禁 layered。

---

## moe_distribute_combine_v3（v3，仅 910_93/950）

复用 v2 TPL 三元组机制。仅 910_93 注册（def.cpp:189），不走 910B（纯 A2）路径。

| 分支 | TilingKey | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| A3 MTE NO_QUANT | `quant=0, layer=MTE=0, arch=A3=1` | SoC=A3, comm_alg 空/fullmesh, comm_quant_mode=0 | `MoeDistributeCombineV2<...,NO_QUANT,false>`（arch22/v2.h:57） | 设 v2_tiling.cpp:1601-1613；读 _a3.cpp:48-54 |
| A3 HIERARCHY NO_QUANT | `quant=0, layer=HIERARCHY=3, arch=A3=1` | A3 + comm_alg='hierarchy' | `MoeDistributeCombineV2Layered` | 设 :1608-1611；读 _a3.cpp |
| A3 HIERARCHY INT8 | `quant=2, layer=HIERARCHY=3, arch=A3=1` | A3 + hierarchy + commQuantMode=2 | `MoeDistributeCombineV2<...,INT8_COMM_QUANT,true>` | 设 CalTilingKey；读 _a3.cpp:49 |

注：v3 config.isMc2Context=true（v3_tiling.cpp:88）时拒绝 layered。

---

## moe_distribute_combine_add_rms_norm（combine + Add + RmsNorm 融合）

| 分支 | TilingKey | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| A3 MTE NON_QUANT | `quant=0, layer=MTE=0, arch=A3=1` | ascend910_93 + commAlg 空/fullmesh（或 epWorldSize≤8）+ commQuantMode=0 | `MoeDistributeCombineV2<...,QuantMode==INT8?false, HasAddRmsNorm=true>` | 设 arch22 tiling:621 MoeDistributeCombineA2CalcTilingKey→GET_TPL_TILING_KEY(0,0,1)；读 _a3.cpp:48 |
| A3 HIERARCHY NON_QUANT | `quant=0, layer=HIERARCHY=3, arch=A3=1` | ascend910_93 + commAlg='hierarchy' + commQuantMode=0 | 同 A3 类，layered 走 AICPU AlltoAll 路径 | 设 CalTilingKey:1601-1611；读 tiling_key.h:39-42 |
| A3 HIERARCHY INT8 | `quant=2, layer=HIERARCHY=3, arch=A3=1` | ascend910_93 + hierarchy + commQuantMode=2(INT8) | `MoeDistributeCombineV2<...,INT8_COMM_QUANT,HasAddRmsNorm=true>` | 同上；读 _a3.cpp:49 |

tiling key 位域 moe_distribute_combine_v2_tiling_key_decl.h:34-42（3 个 2-bit 字段 QUANT/LAYERED/ARCH）。

---

## moe_distribute_combine_setup / teardown（四件套）

| 分支 | TilingKey | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| combine_setup tp=false | `0`（GET_TPL_TILING_KEY(false)） | 无条件 host 恒写 tp=false（tiling_base.cpp:670-675） | `MoeDistributeCombineSetup<...,HasTp=false>`（HasTp=true 路径未实例化） | 设 :670-675；读 combine_setup.cpp:32-50 |
| combine_teardown tp=false | `0` | 无条件 host 恒写 tp=false（tiling_base.cpp:753-761） | `MoeDistributeCombineTeardown<ExpandXType,int32_t>`（仅 !HasTp 路径编译） | 设 :753-761；读 teardown.cpp:41 |

注：TP 模板参数仅作 multi-kernel 占位，实际无真分支。arch 选 tiling 类进而选 kernel header：A5 prio0 / A3 prio1 fallback，由 `#if __NPU_ARCH__==3510` 编译期决定。

---

## attention_to_ffn / ffn_to_attention（Attention↔FFN 跨 worker 分发）

| 算子 | TilingKey | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| attention_to_ffn | `GET_TPL_TILING_KEY(isQuant, isSync, isActiveMask, TILINGKEY_TPL_A3=1)`（3 bool × ArchTag，8 实例） | isQuant=(quantMode==2) / isSync=(syncFlag==1) / isActiveMask=(active_mask 非空)；ArchTag 恒 A3（def.cpp:83 仅注册 ascend910_93） | `AttentionToFFN<DTYPE_X,isQuant,isSync,isActiveMask>`（arch22/attention_to_ffn.cpp:35） | 设 tiling.cpp:839-843；读 tiling_key.h:25-58 |
| ffn_to_attention | `GET_TPL_TILING_KEY(rankTableMode, TILINGKEY_TPL_A3=1)`（2 参数） | rankTableMode = (attnRankTable 非空)（tilling.cpp:268,325,568）；ArchTag host 硬编码 A3（A2/A5 候选从不被选） | `FFNToAttention<...,ArchTag>`（arch22/ffn_to_attention.cpp:48，仅 ARCH_TAG==A3 编译） | 设 tilling.cpp:568-571；读 tilling_key.h:28-35 |

注：两算子都仅 910_93 注册，无 ascend950/arch35 配置（aclnn doc 明示 950PR/950DT/A2/310B/310P/910 全部不支持）。纯 AIV 向量核 + Hccl window 跨 rank 写，无 Cube。

---

## engrav_fetch / engrav_fetch_grad / engrav_fetch_wait（分布式 embedding gather）

| 算子 | TilingKey | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| engrav_fetch DEFAULT | `GET_TPL_TILING_KEY(ENGRAM_FETCH_DEFAULT_MODE=0)` | with_grad 属性缺省或 ==0（推理/单边读 URMA RDMA） | `EngramFetchArch35`（engr_fetch_arch35.h） | 设 tiling.cpp:558-565；读 engrav_fetch.cpp:38-42 |
| engrav_fetch TRAIN | `GET_TPL_TILING_KEY(ENGRAM_FETCH_TRAIN_MODE=1)` | with_grad !=0（训练/全 AllToAll + 流控握手，NUM_SLOTS=4 槽位） | `EngramFetchTrainArch35`（engr_fetch_train_arch35.h） | 设 tiling.cpp:558-565；读 engrav_fetch.cpp:43-48 |
| engrav_fetch_grad DEFAULT | `GET_TPL_TILING_KEY(ENGRAM_FETCH_GRAD_DEFAULT_MODE)=0`（唯一，template 参数预留未用 dead switch） | 无条件恒 0 | `EngramFetchGradArch35`（arch35/engr_fetch_grad_arch35.h:37，KERNEL_TYPE_AIV_ONLY） | 设 tiling.cpp:549-555；读 engrav_fetch_grad.cpp:35-40 |
| engrav_fetch_wait | `0`（恒） | 无条件 SetTilingKey 恒 0（tiling.cpp:45-48）；TilingData 为空体 | `EngramFetchWaitArch35`（arch35 专属，A5/950） | 设 :45-48；读 arch35/engr_fetch_wait.cpp:21-31 |

注：8-bit ASCENDC_TPL_8_BW UI_LIST 模板槽机制。engrav_fetch_grad 是纯通信+scatter-add（无 matmul），靠核间 sender/receiver/flag-core 分工并行掩盖。

---

## distribute_barrier / distribute_barrier_extend（全卡同步 barrier）

| 算子 | TilingKey | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| distribute_barrier | 无 TilingKey 分支 | helper.h:26 定义 INIT_TILINGKEY=10000UL 但 tiling.cpp/kernel 均不读；分支靠 OpDef AddConfig('ascend910_93','a3') / AddConfig('ascend950','apt') + ExtendCfgInfo opFile 编译期选二进制 | `DistributeBarrierImpl::DistributeBarrier<XType>`（distribute_barrier.h:51-384，两 arch 共享） | 设 def.cpp:62/75 opFile；读 arch22/distribute_barrier_a3.cpp:27 / arch35/distribute_barrier_apt.cpp:27 |
| distribute_barrier_extend | 无 TilingKey 分支 | 同上，无 SetTilingKey 调用；arch 由 AddConfig 限定 ascend950（def.cpp:69）+ 运行时 aclnn is950 二分（distribute_barrier_base.cpp:82,94-106） | `DistributeBarrier<XType>`（distribute_barrier.h:52） | 设 distribute_barrier_extend_tiling.cpp:42-58（不设 key）；读 arch35/distribute_barrier_extend_apt.cpp:36-42 |

注：两阶段状态机（SetStatus 写对端 → WaitStatus polling ReduceSum 直到 sum==sendRankNum·8 → CleanStatus 清零）。UB_ALIGN=32，每 32B 一个 float slot。世界大小：A3∈[2,384]，A5(950DT)∈[2,1024]（distribute_barrier_tiling_helper.h:47-49）。multi_kernel 走动态图多 kernel 机制（ExtendCfgInfo 'multiKernelSupportDynamicGraph'）而非 TilingKey。

---

## allto_all_all_gather_batch_mat_mul（AllToAll+AllGather+BMM 融合）

| 分支 | TilingKey | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| 5 维 TPL | `GET_TPL_TILING_KEY(xShardFlag, isWeightTrans, isBias, y2Flag, y3Flag)`（最多 32 个 key） | xShardFlag 来自 attr xShardType；isWeightTrans 来自 transpose_weight；isBias 来自 bias 非空；y2Flag/y3Flag 来自可选输出 attr（tiling.cpp:359-365 UpdateTilingKey） | tiling_key.h:21-32 声明 5 个模板参数（X_SHARD UINT 0/1 / WEIGHT_TRANSPOSE BOOL / IS_BIAS BOOL / Y2_NEED BOOL / Y3_NEED BOOL） | 设 tiling.cpp:365→SetTilingKey@1262；读 arch22/*.cpp:62-82 |
| xShardFlag=1（C 维 gather） | 同上，xShard=1 | attr xShardType==1 | `AlltoAllAllGatherBatchMatMul`（.h，TransposeBeforeBMMShardC/ShardC） | 读 arch22/*.cpp:76 |
| xShardFlag=0（H 维 gather） | 同上，xShard=0 | attr xShardType==0 | `AlltoAllAllGatherBatchMatMulShardH`（shard_h.h，支持 E/C 双轴切分+尾块） | 读 arch22/*.cpp:79 |

注：不按 shape/分核数分 key，shape 分块只进 TilingData 不进 key。

---

## 关键阈值汇总（跨算子）

| 阈值 | 值 | 用途 | trace |
|---|---|---|---|
| IsUseA2APath | DAV_3510 && rankDim∈{4,8} | A5 走 A2A 重通信（matmul_all_reduce / matmul_reduce_scatter_v2） | mc2_tiling_utils.h:284 |
| RANK_NUM_PER_NODE_A2 | 8 | A2 fullmesh 上限，>8 强制 hierarchy（combine/dispatch） | arch22 moe tiling:87/141/255/281 |
| smallM 激活 | M≤2048 && N>512 && !is910C && !quant && M·N·2<180MB | matmul_reduce_scatter_v2 smallM 专用 kernel | aiv_mode_tiling.cpp:642-654 |
| ARN SPLIT_D | numCol>12288(b16)/10240(fp32) | ARN RmsNorm UB 装不下切 D | common_add_rms_norm_tiling.cpp:216-246 |
| MAX_TURN_NUM | 16 | grouped_mm_all_reduce 单 group M 方向通信轮次上限 | tiling.cpp:421 |
| BEST_BASEN / MAX_BASE_K | 256 / 128 | grouped_mm_all_reduce baseN/baseK 起点 | tiling.cpp:538-555 |
| MAX_MOE_EXPERT_NUMS_A2_HIERARCHY | 512 | A2 hierarchy moeExpertNum 上限（fullmesh 1024） | arch22 moe tiling:54 |
| mega_moe W4A8 K tile | 1024/256（W4A8）vs 512/128（INT8）vs 256/64（BF16） | INT4 单 mmad 吞吐高需更深 K tile 喂满 cube | mega_moe.h:232-236 |
| CombineV1 开关 | m·topK>4096 用 V1 否则 V2 | 大规模 combine 走 V1 高吞吐 | mega_moe_kernel_a3.hpp:344-348 |
| URMA H 对齐 | %1024 | URMA 通信路径强制（MTE 仅 %32，W4 NZ_C0_32 仅 %64） | mega_moe_tiling.cpp:1593-1595 |
| HCCL_BUFFSIZE 默认 | 200MB | maxWindowSize 阈值选 WINDOW_IN vs OUTPUT buffer | matmul_all_reduce base.cpp:202-232 |
| COMM_TILE / CORE_THRESHOLD | 8 / 20 cubeCoreNum | commTurn 默认 / L2 切分新参启用 | matmul_all_reduce base.cpp:43-53/1080-1121 |
| LENGTH_SUM_THRESHOLD / LARGE_NK_BAR | 24576 / 32 MB | L2 cache totalSize 切分线 / largeNK 鼓励 M 切分 | formulaic.h:20-29 |
