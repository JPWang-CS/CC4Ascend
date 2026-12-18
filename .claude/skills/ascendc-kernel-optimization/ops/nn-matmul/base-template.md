# nn-matmul 类 base 模板（深度版）

以 `quant_batch_matmul_v3` 为基准，整合 10 个 nn-matmul 类算子的 per_branch_trace：`quant_batch_matmul_v3` / `fused_mat_mul` / `fused_quant_mat_mul` / `gemm_v3` / `transpose_batch_mat_mul` / `transpose_quant_batch_mat_mul` / `weight_quant_batch_matmul_v2` / `rotate_quant` / `dual_level_quant_batch_matmul` / `sparse_tensor_dense_mat_mul`。

trace 真源：`ops-nn/matmul/${op}/op_host/op_tiling/` 与 `op_kernel/`。

## 为什么选 quant_batch_matmul_v3 做基准

覆盖最全（arch20/arch22/arch35 三套、perTensor/perChannel/perToken/perGroup/MX/FP8 六种量化粒度、A2A3 cube 直出 / C2V 双核 / A5 BLAZE+CMCT+HIGH 三 API 层），是 nn-matmul 类「cube + dequant epilogue」范式的最 canonical 实现，其余算子均为其子集或变体。其余 9 算子的偏离点见各分支。

## 数学本质（优化出发点）

nn-matmul 类统一语义：`y = epilogue(dequant(x1 @ x2, scale), bias, act)`，即 batched GEMM 得中间结果（int32/fp32），按量化粒度做反量化（cube 随路 或 vector epilogue），叠加 bias / activation / cast。

| 算子 | 数学 | 与基准偏离 |
|---|---|---|
| quant_batch_matmul_v3 | y = dequant(x1@x2, scale) + bias + offset (+pertoken_scale)。int8/int4/fp8 batched cube + 三类量化粒度 | 基准 |
| transpose_batch_mat_mul | C = Transpose(x1@x2)。纯浮点 BMM + perm 融合 | 无量化、无 bias；transpose 进 matmul offset |
| transpose_quant_batch_mat_mul | y = dequant(x1@x2, scale)。FP8/MXFP8/HIFP8 + perm | 量化 dtype 收窄到 fp8 系，perm 固定 |
| weight_quant_batch_matmul_v2 | y = x @ ((weight+off)*scale) + bias。权重伪量化 | 反量化对象是 weight 不是 acc，多分支 MSD/CUSTOM/FIXPIPE/ASW |
| fused_mat_mul | y = OP(x1@x2 + bias, x3)，OP∈{none/relu/gelu/add/mul/16cast32} | 纯浮点 + act 融合，无量化 |
| fused_quant_mat_mul | 量化 GEMM + dequant + gelu/swiglu/relu 融合 | act 融合（基准只 dequant 无 act） |
| gemm_v3 | Y = alpha*(A@B) + beta*C | addmm/baddbmm 累加，无量化；A5 强制 alpha=beta=1 |
| dual_level_quant_batch_matmul | 二级 scale（level0=perGroup 512 / level1=MX 32）mxfp4 GEMM | scale 分两处 apply（cube level1 / vector level0） |
| rotate_quant | 旋转 matmul + 动态量化（perToken int4/int8 / MX fp4/fp8）融合 | rotation 是方阵 GEMM + quant；A2A3 GM 中转 |
| sparse_tensor_dense_mat_mul | 稀疏-稠密 scatter-add | 非 cube，纯 AIV SIMT + atomic-add |

核心矛盾：
1. **量化粒度决定 cube/vector 分工** → perTensor/perChannel 可 cube 随路反量化（AIC_ONLY，省 GM 往返）；perToken/perGroup/MX 需 vector epilogue（1C2V CV 融合）或 cube 硬件级 scale 折叠（A5 MatmulWithScalePolicy）。这一选择决定 AIC:AIV 比例（1:0 / 1:1 / 1:2）与 workspace 交接。
2. **A2A3 与 A5 算力代差** → A5 L0C 翻倍（128KB→256KB）+ 原生 fp8/s4 cube（supportMmadS8S4）+ L1→L0B bf16 直搬（Intrinsic_data_move_l12bt），使 A5 能用 cube 直吃量化权重（ASW/CMCT），A2A3 必须先 vector 反量化再 cube（多一次 GM workspace 往返）。
3. **tile 预算 + batch/M/N/K 分核均衡** → baseM/baseN/baseK 受 L1/L0A/L0B/L0C 反推，M*N tile 数 vs aicNum 决定是否走 StreamK/splitK/tail 优化。

## A2A3 base pipeline 结构（arch22 / Ascend910B）

### 纯 cube 随路反量化（W8A8 perTensor/perChannel，INT32 acc→直接乘 scale）
`QuantBatchMatmulV3BaseKernel`（quant_batch_matmul_v3_cube_basic.h:24）。pipeline（AIC-only）：
```
SetTensorA/B → mm.Iterate() → mm.GetTensorC(yGm)   // cube 内 SetQuantScalar/SetQuantVector 随路乘 scale
```
cube 随路反量化避免 int32 workspace 落 GM（cube_basic.h:138-149）。M<=baseM 时 `weightGm_.SetL2CacheHint(CACHE_MODE_DISABLE)` 防小 M 多核竞争 L2（cube_basic.h:82-84）。

### C2V 双核融合（BF16/perToken）
AIC+AIV（MIX_AIC_1_1 默认）：AIC cube 出 int32 写 workspace，AIV cast+bias+scale+offset 写 y（bf16_opt.h:360 mm.IterateAll 连续写；pertoken_opt.h:488-496 MulPertokenAndScale + BroadCastMN 行级反量化）。
- `isBf16Opt_` 触发条件（tiling.cpp:682-688）：isDecode&&(isAllMix|isPertoken) || IsKCNetDecode || CheckSupportConditionQbmm。
- Opt 模板 AIC 把 int32 连续写 mmOutGm_[batch*m*n]（非分形），AIV DataCopy 带宽最大化。

### PpMatMul 手写 cube 栈（仅 arch20 / 910B fp32 / 超 65535 内轴）
`PpMatmulEinSum`（pp_matmul_ein_sum_kernel.h:37）：手写 CopyGmToCbuf→LoadCbufToCa/LCb→mmad→CopyCcToGm，ping-pong L1（l1_base_a/b RoundUp 256）+ swizzleDirect Zn/Nz 双模式错位分核。仅 `__CCE_AICORE__==220`（ASCEND_V220）。

### GemmV3 双核分离（A2A3 GemmV3BaseKernel）
cube+vector 分离（gemm_v3_base_kernel.h）：RunVector 先搬 c 到 UB 做 Muls(beta)，Cube Mmad 后 fixpipe 出 GM workspace，Vector CopyGmToUbuf + Axpy(alpha) 加到 ubSum_ + Cast 出 dtype。CrossCoreSetFlag/WaitFlag（C_NOTIFY_V=0/V_NOTIFY_C=2/INTRA_BLOCK_SYNC=2）跨核同步（:514/:598）。

## A5 base pipeline 结构（arch35 / Ascend950）

### BLAZE Regbase 纯 cube（非 MX / MX，tensor api）
`QbmmCubeTensorApiKernel`（qbmm_cube_tensor_api_blaze.h）/ `QbmmMxTensorApiKernel`。AIC-only，Regbase tensor-api 范式，cube 直接吃 fp8/fp4+e8m0 scale（MX 硬件级，MatmulWithScalePolicy），L0C pingpong 双缓冲隐藏 fixpipe 延迟（qbmm_mx_l0c_pingpong.h）。

### CMCT BASIC 手写 cube（QBMMV3 Cmct）
`QbmmCubeCmctKernel`（qbmm_cube_basic_api_cmct.h）/ `QbmmMxBasicApiKernel`（qbmm_mx_basic_api_cmct.h）。CubeMatmulCompileTime basic API，无 vec epilogue。

### HIGH 高阶 MatmulImpl + ASW（adaptive sliding window）
`MatMulASWKernel`（qbmm_asw_block.h）+ `MatMulV3AswTiling`（matmul_v3_asw_tiling.cpp:26）。高阶 MatmulImpl<> API 屏蔽底层 ping-pong/preload，MM_CFG_NO_PRELOAD。CalcTailBasicBlock（matmul_v3_asw_tiling.cpp:28-48）按 aicNum=8 与 baseM/baseN 算 tail；GetRebalanceBlock 重平衡核间负载。

### MIX perToken/perChannel CV 融合（A5）
AIC+AIV（TPL_VEC_EPILOGUE_*）：cube 出 int32/fp32 + AIV epilogue 做 dequant+bias+pertoken（qbmm_mix_online_dynamic.h）。perblock（SUPPORT_PERBLOCK, x1=fp8）走 QbmmCmctPertileKernel（qbmm_mix_pertile_cmct.h，custom MM）。

### CMCT CUTLASS 式融合（rotate_quant / transpose_quant_bmm MX/HIFP8）
`BlockMmad` 做 cube，`BlockEpilogue*` 在同核接 CType→量化出 OutType+Scale（无 GM 中转）。MXFP8 经 MatmulWithScalePolicy 折 scale，HIFP8 经 TQBmmCustomMatmulPolicy + TQBmmCustomCopyCubeOut（DUAL_DST_SPLIT_M）。

## 关键 base 参数（已 trace）

### A2A3 cube basic tiling（quant_batch_matmul_v3）
- depthA1/depthB1/stepKa/stepKb：由 TBE tiling 算（m_al1/n_bl1/kal1_16/kbl1_16，db_al1/db_bl1=2 双缓冲）；stepKa/stepKb 错峰优先级 (8,4)>(4,4)>(4,2)>(2,4)>(2,2)>(2,1)>(1,1)（tiling.cpp:788-802）。
- L0C 单缓冲（UpdateSmallMTbeTiling db_l0c=1）。
- NeedAtomiClean（split-K）：非 supportL0c2Out 且 N 维非 32B 对齐，或 supportL0c2Out 且 singleCoreK<kSize（tiling.cpp:1540）。

### A5 asw base tile
- baseM/baseN：128B 对齐（BASIC_BLOCK_K_128_BYTE），由 ASW tiling 算（adaptive_sliding_window_*_tiling.cpp + base_block_calculator.cpp + l1_tiling_data_calculator.cpp）。
- fullLoadMode：A 是否能整载 L1（A_FULL_LOAD_MODE，CUSTOM_GMTOAL1 模板）。
- StreamK：小 M 大 K 核利用率不足时切 K（TPL_VEC_EPILOGUE_STREAMK_WITH_MMAPI=15）。

### 硬件级约束常量（fused_mat_mul / gemm_v3 等）
- L1TileShape=_256,_256,_256 / L0TileShape=_256,_256,_64（fused_mat_mul.cpp:81-82）。
- DB_SIZE=2 pingpong（L1/L0C/UB），dbL0C 与 ubDB 受 l0CSize/ubSize 约束（asw_basic_tiling.cpp:227-228）。
- aivNum==2*aicNum 是 add/mul/gelu/perToken/fp8 dequant 的必要条件（builtin_tiling.cpp:199, asw_basic_tiling.cpp:128, transpose_quant asw_tiling.cpp:46-56）。

## buffer 约定

### L1（A2A3=512KB / A5=512KB，双缓冲 ping-pong）
- A2A3 static：STATIC_TILING_DEPTH_A1_B1 / STATIC_TILING_STEP_KA_KB / DOUBLE_BUFFER（grouped 类风格，本类多动态算）。
- A5 L0C 双缓冲条件：baseM*baseN*4*2 ≤ l0cSize（A5 256KB → baseM*baseN≤32768）。
- dual_level_quant L1 硬编码交错：B_P0(64KB)|A_SCALE_P0(32KB)|B_SCALE_P0(32KB)|A_P0(128KB) | A_P1(128KB)|B_SCALE_P1(32KB)|A_SCALE_P1(32KB)|B_P1(64KB)（cube_compute.h:86-92），level1ScaleKL1Size=4096（block.h:92）。
- swiglu halfL1 预算校验：kSize*baseM*1 ≤ halfL1=256KB 否则 fail（swiglu_tiling.cpp:275-281，性能保护非通用）。

### L0A/L0B（A2A3/A5 均 64KB，双缓冲）
- A2A3 L0_PINGPONG_BUFFER_LEN=16384（gemm_v3_base_kernel.h:51），kFrag=L0_PINGPONG/max(mTileRound,nTileRound)/16*16（:342）。
- A5 L0AB_BUFFER_NUM=2，L0AB_B4_OFFSET_ELEM=128*512（dual_level_quant cube_compute.h:81）。

### L0C
- A2A3 128KB 单缓冲；A5 256KB（dual_level_quant L0C_BUFFER_NUM=3，三缓冲 cube_compute.h:82）。

### UB（A2A3=192KB / A5=248KB）
- A2A3 GemmV3 UB 4 块：ubProd_(64KB)/ubSum_(64KB)/ubC_(32KB)/ubY_(剩余)（base_kernel.h:676-682）。
- A5 dual_level_quant UB：x1L0ScaleUB(84KB,32KB)/x2L0ScaleUB(116KB,2KB)/biasUB(118KB,2KB)/cFp32Ub(120KB,128KB)（vec_compute.h:105-108），cTmpFp32Ub_{VECIN,0,248KB}（basic_block.h:90）。
- SIMT（sparse_tensor_dense_mat_mul）：SIMT 占 64KB 作 DCache（SIMT_DCACHE_SIZE=65536, tiling_arch35.cpp:36），availUbSize=ubSize-65536。

## 硬件规格参考（已 trace ini）

| SoC | ai_core_cnt | cube / vec | L1 | UB | L0A/L0B | L0C | L2 |
|---|---|---|---|---|---|---|---|
| Ascend910B1（A2A3，arch22） | 24 | 24 cube / 48 vec | 512KB | 192KB | 64KB | 128KB | 192MB |
| Ascend910_93（A2A3） | — | — | 512KB | — | 64KB | — | — |
| Ascend310P（arch20/31） | — | — | 512KB | 192KB | 64KB | 128KB | — |
| Ascend950DT_950x（A5，arch35） | 8 | 8 cube / 16 vec | 512KB | 248KB | 64KB | 256KB | 32MB |
| Ascend950PR_9599（A5） | 36 | 36 cube | — | — | — | — | — |
| Ascend350（A5 die variant） | — | — | — | — | — | — | — |

源：`AscendC_platform/Ascend910B1.ini`（A2A3）/ `Ascend950DT_950x.ini`（A5）。A5 关键增量：L0C 翻倍（128→256KB）、UB 略增（192→248KB）、L2 缩小（192→32MB）、原生 s8s4/fp8 cube（Intrinsic_mmad 含 s4/fp8）、Intrinsic_data_move_l12bt bf16（RegBase/CMCT 反量化融合前提）。

注：A5 950PR/350 的 L0/L1/UB 真值未在 ini 单独 trace（trace 标 untraced），def.cpp AddConfig 时 ascend950/ascend350 共用 arch35 kernel（CMakeLists 编译期选）。

## A2A3 vs A5 范式本质差异

| | A2A3（arch22 / 910B） | A5（arch35 / 950） |
|---|---|---|
| cube 直吃量化权重 | 否（需 vector 先反量化） | 是（supportMmadS8S4 / fp8 intrinsic） |
| 量化反量化路径 | workspace GM 中转（V→C→V） | cube 硬件级（MatmulWithScalePolicy）/ CMCT 同核 epilogue |
| 编程范式 | Membase（TQue/TBuf 手工）/ PpMatMul 手写 cube | Regbase BLAZE / CMCT BASIC / HIGH MatmulImpl |
| L0C | 128KB | 256KB（翻倍） |
| L2 | 192MB | 32MB（1/6，L2 tiling 更关键） |
| 分核策略 | swizzleDirect Zn/Nz 错位 / K shuffle | ASW（adaptive sliding window）/ StreamK / TailSplit |
| transpose 进 matmul | ND2NZ 随路（内轴 65535 上限） | 同（但 einsum 栈绕过） |
| inplace-add / atomic | workspace + SetAtomicAdd / atomic-add | cGlobal 直写 GM（A5）/ atomic-add（B16/B32） |

迁移要点：A2A3→A5 反量化阶段可折叠进 cube（CMCT convertor）省 GM 往返，但需先确认 supportMmadS8S4 / l12bt_bf16 平台门（registry.cpp:66-68 已挡 A2A3 走 ASW/CMCT 路径）。L2 容量从 192MB→32MB，A2A3 的 mTileCntL2/nTileCntL2 切法在 A5 装不下，改用 ASW aswWindow 滑窗替代。

## 类层次与 dispatch 链（quant_batch_matmul_v3 为例）

```
host: TilingFunc (tiling.cpp:1563)
  → IsAdvancedArch ? TilingRegistryArch::DoTilingImpl (arch35) : TilingRegistry::DoTilingImpl (arch22/arch20)
  → strategy::GetQuantBatchMatmulV3Priorities(npuArch) 取优先级列表
  → 首个 IsCapable()=true 的 strategy.DoTiling → GetTilingKey → SetTilingKey
kernel entry: quant_batch_matmul_v3.cpp:213 (arch22) / arch35/quant_batch_matmul_v3.cpp:257 (A5)
  → constexpr TPL_APILEVEL/KERNELTYPE/TRANS/PERTOKEN if-else 分发
  → 具体 Impl class (BmmDequant / QbmmMxTensorApiKernel / MatMulASWKernel ...)
```

fused_mat_mul / gemm_v3 / transpose_batch_mat_mul 同构（GET_TPL_TILING_KEY 宏编 TilingKey，kernel 入口 constexpr if 链选模板特化）。weight_quant_batch_matmul_v2 走 7+ 模板优先级 registry（非单 TilingKey）。rotate_quant / dual_level_quant 单模板（GetTilingKey 恒 0，shape 驱动落 tilingData 数值非模板分支）。sparse_tensor_dense_mat_mul 非 cube（纯 AIV SIMT + atomic）。

## 相关

- [分支总表](branches.md)
- 同 skill：`gmm/base-template.md`（GMM 类，grouped matmul 范式）/ `attention/base-template.md`（Attention 类）
