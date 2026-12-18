# 量化/反量化折叠进 Cube/GEMM (MSD / antiquant / MX fold-in / fixpipe-fused dequant)（X04）

覆盖 26 个算子：量化 weight (A8W4/A16W8/A4W4/MX/FP8/HIFLOAT8) 配矩阵乘场景下，把"先反量化再 matmul"折叠进 cube 累加尾 / fixpipe / cube 内随路 apply，省掉 Vector epilogue 与 GM↔UB 往返。A2A3 与 A5 都支持；A5 还有 Load2DMX 一步加载 data+scale 到 L0。本簇分两条折入路径：(1) cube epilogue 折入——per-channel/per-token scale 在 fixpipe 出口或 SetQuantVector per-loopK 随路乘；(2) cube prologue 折入——antiquant/MX 在 L1/L0A/L0B 入口完成（Load2DMX、MSD 两阶段 int8→int4 拆解）。

## 本质：硬件为什么需要 + 数学/算法原理 + 为什么有效（深挖）

### 硬件为什么需要

Cube 硬件原生做 int8×int8/int4×int4→int32 (A2A3 cube_m/n/k=16，NZ fractal C0=32；910B3 `Ascend910B3.ini` l1_size=524288/ub_size=196608/l0_a_size=65536/l0_c_size=131072，ai_core_cnt=20；950 `Ascend950DT_9582.ini` l1_size=524288/ub_size=253952/ai_core_cnt=32)。但 weight 实际存的是 int4/int8 + scale。若按朴素流程"先反量化再 matmul"，Vector 要对每个 weight tile 逐元素 dequant 循环 (GM→UB→GM 一轮)，搬运开销远大于计算开销，且 cube 与 vector 间多一次 C2V handoff。把 scale 折叠进 cube 尾部 / fixpipe / cube 内随路 apply，可让 cube 边算边 apply scale，省一次全量反量化搬运。

### 数学/算法原理

核心等式（per-channel/pergroup scale 可整体提出到 cube 尾，因 scale 与 K 维正交）：
```
y = dequant(W) @ x = (W_int ⊙ scale) @ x = W_int @ x ⊙ scale
```
- A16W8 per-channel：scale 沿 N 维，标量乘可整体提出到 fixpipe 尾 (dequant 一次 cube 出 int32/fp32，尾部乘 per-channel scale)。
- A8W4 MSD (Multi-Scale-Dequant)：scale 沿 K 分段 reduce，每推进一段 K (SetQuantVector per loopK) cube 边累加边 apply 该段 scale。
- A8W4 int8×int4（cube 不直接支持）：转化为 int4×int4 高低 4bit 两路 cube + weightAssistMatrix 修正，复用 int4 cube 硬件。在线预处理路径用 `And(0x0F0F)` 把 int8 X 拆 high/low 两行 int4 写回 GM (QBMMV4 msd.h:158/184)。
- MX (mxfp8/mxfp4)：E8M0 scale 每 32 元素一组，cube 内随路 apply 每 32 元素一组 scale (Load2DMX 一步加载 data+scale 到 L0；A5 用 MatmulFullMX 模板)。
- fixpipe-fused dequant：cube 出 int32 后 fixpipe 单条指令 `Intrinsic_fix_pipe_l0c2l1` 完成乘 scale + cast + (可选 ReLU) + NZ→L1。

### 为什么有效

1. 省一次 GM→UB→GM 反量化搬运循环（antiquant 全量搬运是带宽 bound）。
2. scale 沿 K 推进 (SetQuantVector per loopK) 让 cube 边算边 apply，scale 复用 L0B 旁的小 buffer，不占额外 GM 往返。
3. MSD 两阶段把 int8×int4 转化为 int4×int4 两路 + 辅助矩阵修正，复用已有 int4 cube 硬件路径，避免 unsupported dtype 回退到纯 vector。
4. fixpipe 内置 DEQF16 + ReLU + NZ→L1 一体化 (A2A3 `Intrinsic_fix_pipe_l0c2l1`，910B3 ini:58 支持 f32/s32/f16)，L0C→L1 单指令完成反量化+激活+格式转换，省 V 核后处理一轮 UB 读写。
5. inplace add 融进 fixpipe：C(L0C)→UB(vec)→GM→UB 的 round-trip 直接被 fixpipe 写回 yRef GM 地址消掉（QBMMIA 核心收益）。
6. 通信量化（commQuant int8/mxfp8）把 bf16 数据压缩一半再通信，反量化时融 expertScale 乘法省一轮 V 指令（moe_distribute_combine_v2 quant.h:159 ApplyExpertScale）。

## 跨算子呈现（全 37 manifestations）

| 算子 | 类 | arch | 本算子呈现/变体 | 触发条件 | file:line |
|---|---|---|---|---|---|
| grouped_matmul | gmm | A2A3/A5 | A8W4 MSD pre-process + cube 融合 | A8W4 + (tuningConfig==0 \|\| avg_m==0 \|\| n/avg_m>4 \|\| withOffset) && bias 非空 | grouped_matmul_tiling.cpp:2172 |
| grouped_matmul | gmm | A2A3/A5 | A16W8 MSD (groupType=0 + KN 对齐白名单) | N%128==0 && K%128==0 && K<=12288 && N>=1024 && totalM<=64*groupNum && groupType==0(split M) | grouped_matmul_tiling.cpp:525-531 |
| grouped_matmul | gmm | A2A3 | antiquantPerformance 双 workspace 分支 | minK×baseN×aicNum >= 5MB && cube 利用率 dimMN×dtype>=aicNum×0.4 && !transposeWeight | grouped_matmul_tiling.cpp:634-640; grouped_matmul_host_util.h:114 |
| grouped_matmul | gmm | A5 | A5 MTE2 innerSize/bufNum 形状亲和选模板 | A5 antiquant; group_size=192→384/3buf, A16W4 ND pergroup→256/2buf, MX FP8→dynamic/4buf | grouped_weight_quant_batch_matmul_tiling.cpp:978-992; apt.cpp:60-67 |
| grouped_matmul_activation_quant | gmm | A2A3/A5 | scaleAlg 双算法(scaleAlg=0 OCP / scaleAlg=1 cuBLAS epilogue 分治) | 本算子支持 scaleAlg=0/1 两种 | 未 trace（机制描述，无精确行号） |
| grouped_matmul_finalize_routing | gmm | A2A3 | MSD multi-step dequant (K 维分段 scale) | A8W4 全场景; quantGroupSize=K/quantGroupNum; K<=18432 | grouped_matmul_tiling.cpp:2160 (MAX_K_A8W4_MSD=18432) |
| grouped_matmul_swiglu_quant_v2 | gmm | A2A3 | MSD 两阶段 workspace 反量化 (weightAssistMatrix 离线预算辅助矩阵) | key=2, isA8W4MSD_(x=int8,weight=int4) | 未 trace（机制描述） |
| block_sparse_attention | attention | A2A3/A5 | FP8 dequant 融合进 GEMM TileCopy | A5 full-quant FP8 attention, ScaleGranularity=PER_TENSOR | bsa_gemm_tile_copy.hpp:84,178; interface.cpp:243 |
| fused_infer_attention_score | attention | A2A3/A5 | GS-merge / IFA-merge (n2 合轴) | antiquant 且 GQA; gsMergeFlag 时 nLoopTimes=n2Size, gsSize=gSize*s1 | fused_infer_attention_score_tiling_impl.cpp:262-263 |
| fused_infer_attention_score | attention | A2A3/A5 | MLA ropeSplit512 / d576 特例 kernel | MLA D=576 noquant/antiquant, Aligned576 | fia_arch35_noquant.h:98-105 |
| incre_flash_attention | attention | A2A3/A5 | Cube-view(CUBE_VIEW_MM)+ matmul 基础 API (Preload 模板) | FP16/BF16 KVINT8 antiquant PER_CHANNEL, headDim==128, nNumOfQInOneGroup<=16, B*N_kv*s2Loop>128 | 未 trace（设计文档描述） |
| incre_flash_attention | attention | A2A3/A5 | PRE_LOAD_NUM=4 N-Buffer + L1 统一调度 (PreloadDD/MLA) | BF16+KVINT8+PA+antiquant (EnableCubeViewMMDD) | 未 trace（设计文档描述） |
| incre_flash_attention | attention | A2A3/A5 | L2CacheOff (NZ/BNSD 或 BSH+numKvHeads==1 时关 L2 cache) | EnableCubeViewMMDD: BF16+KVINT8+PA+antiquant PER_CHANNEL/PER_TOKEN+NZ, 非 TND, 无 antiquant_offset | 未 trace（UpdateL2CacheOffFlag:729 机制描述） |
| incre_flash_attention | attention | A2A3/A5 | 高精度模式 msdIterNum 翻倍 | antiquant 启用 (inputQType != inputKvType 且 KV INT8/INT4), inner_precise=0 | 未 trace（机制描述） |
| indexer_quant_cache | attention (KV-cache in-place dynamic quant) | A2A3/A5 | roundScale 向上取最近 2 的幂 (Normal) + e8m0 强制 round (MX) | roundScale=true (默认) Normal/MX-FP8 模式 | indexer_quant_cache_base.h:244-256 (arch35, ShiftLeft 整型位移免 Div); single_row_mx_fp8.h:84 (MX e8m0) |
| kv_quant_sparse_flash_attention | attention | A5 | A5 Regbase + 跨核 L1/GM 双通道 KV 交接 (AntiquantVFFp8D448) | 常态 (DequantKv) | 未 trace（arch35 DequantKv:384-401 机制描述） |
| mixed_quant_sparse_flash_mla | attention | A2A3/A5 | FP8/HIF8 Dequant 在 vec0 侧 VF 完成 (AntiquantVFFp8D448) | 每次 16 行; DequantKv 内; CONTIGUOUS 走 AntiquantVFFp8D448 否则 _FloatScale | mixed_quant_sparse_flash_mla_csa_block_vector.h:778-787 |
| prompt_flash_attention | attention | A2A3/A5 | KV antiquant 融合 (Q-fp16 & KV-int8 自动) | fp16 Q + KV-int8 + per-channel antiquant scale | 未 trace（机制描述） |
| quant_compressor | attention | A2A3/A5 | per-tensor x_descale 预融合 + per-channel 反量化 | quantMode=1 always (AIV vec1) | 未 trace（机制描述） |
| quant_flash_attn | attention | A2A3/A5 | MX-FP8 硬件原生 fused-dequant matmul (MatmulFullMX) | MXFP8 matmul, group=32 硬约束 | quant_flash_attn_block_cube_mxfp8.h:585/691 |
| quant_lightning_indexer | attention | A2A3/A5 | Fixpipe DEQF16 + ReLU + NZ→L1 一体化 | Cube arch22 (FixpSToL1 + QuantMode_t::DEQF16) | quant_lightning_indexer_service_cube.h:536-567 |
| sparse_flash_mla | attention | A2A3/A5 | headDim=512 两段迭代 (msdIterNum=2) | 全 arch; D_SPLIT_SIZE=256, K_L1_SPLIT_SIZE=256 | sparse_flash_mla_swa_block_cube.h:62; tiling.h:610 |
| all_gather_matmul_v2 | MC2 | A2A3 | fixpipe-fused dequant (int8+int64scale+fp16out) | quantFlag && YType==half && isX2ScaleTypeInt64 && !int4 | all_gather_matmul_aiv_mode.h:375 |
| allto_allv_quant_grouped_mat_mul | MC2 | A2A3/A5 | MX scale 通信 + scale 重排 (InitScaleBuffer / LaunchScaleBeforeCompute) | MX_QUANT_MODE; e>=32(SCALE_BATCH_THRESHOLD) 时 permuteScaleOutSize 翻倍 | allto_allv_mx_quant_grouped_mat_mul_tiling.cpp:542-543; scheduler.h:66-74,108-119 |
| matmul_all_reduce | mc2 | A5 | weight-quant VecAntiQuantConfig 自适应切分 | arch35 weight-quant, 按 trans_B/bias/fp32 选 VEC_ANTIQUANT_CONFIG_{0..4} | apt.cpp:39-46 |
| mega_moe | mc2 | A5 | MX 量化 SwiGLU 融合 epilogue (BlockEpilogueSwigluMxQuant) | arch35 | block_epilogue_swiglu_mx_quant.h |
| moe_distribute_combine_v2 | MC2 | A5 | 通信量化 (int8/mxfp8) 压缩带宽 + 反量化融 expertScale 乘法 | commQuantMode=2(int8)/3,4(mxfp8); 仅 hierarchy 或 A5 | moe_distribute_combine_v2_quant.h:159 (ApplyExpertScale); moe_distribute_combine_v2_tiling.cpp:336-339 |
| fused_mat_mul | nn-matmul | A2A3/A5 | ascend350 高阶 API enableRelu cfg | DAV_RESV/ascend350 + RELU + FIXED_POINT_ONLY_CUBE_TO_L0C__ | fused_mat_mul.cpp:103/107 (enableRelu/MM_CFG_NO_PRELOAD_RELU); :755/762 |
| fused_quant_mat_mul | nn-matmul | A5 | out buffer 复用 swish 结果内存 (省一份 UB) | arch35 swiglu MulCompute/MulQuantCompute | fused_quant_mat_mul_swiglu.h:267/323 (outAddr=left.GetPhyAddr) |
| quant_batch_matmul_inplace_add (QBMMIA) | nn-matmul | A2A3/A5 | inplace add 融合进 cube fixpipe (无 vec epilogue) | 所有分支(BlockEpilogueEmpty + QuantMmBatch<...,true>); yRef 既是输入又是输出 | 未 trace（机制描述） |
| quant_batch_matmul_v3 | nn-matmul | A5 | A4W4 int4→int8 AIV 预处理 (qbmm_int4_to_int8_preprocess) | ORIG_DTYPE_X1==INT4 && X2==INT4 且 !__CUBE_S8S4_S4S4__ | quant_batch_matmul_v3.cpp:273 (IS_A4W4I entry) |
| quant_batch_matmul_v4 (aclnnQuantMatmulV5) | nn-matmul | A5/A2A3 | X04 量化折叠进 cube (SetQuantVector) | A2A3 MSD K_C/K_G, arch35 MX; scale 在 cube 乘而非 vector 后乘 | quant_batch_matmul_v4_msd.h:417/430 (SetQuantVector per nIdx/loopK) |
| quant_batch_matmul_v4 (aclnnQuantMatmulV5) | nn-matmul | A2A3 | X15 FP32 累加 + CAST_RINT 出 BF16/FP16 | A2A3 Perblock/Pergroup dequantAccu float 累加, 末尾 Cast RINT | 未 trace（机制描述） |
| quant_batch_matmul_v4 (aclnnQuantMatmulV5) | nn-matmul | A2A3 | int8→int4 在线预处理 (QuantBatchMatmulV4MsdPre) | A2A3 MSD A8W4; AIV 用 And 0x0F0F 拆 high/low 两行 int4 写回 GM | quant_batch_matmul_v4_msd.h:158/184 (And 0x0F0F) |
| quant_batch_matmul_v4 (aclnnQuantMatmulV5) | nn-matmul | A2A3 | X08 L2 cache hint adaptive (blockDimM_==1 禁缓存) | A2A3 MSD blockDimM_==1 | quant_batch_matmul_v4_msd.h:413-414,426-427 (SetL2CacheHint CACHE_MODE_DISABLE) |
| weight_quant_batch_matmul_v2 | nn-matmul | A2A3/A5 | UB 预算驱动的 vec 基本块二分搜索 (CUSTOM 分支) | ND/NZ × int8/int4 × perGroup/perChannel/perTensor × trans/noTrans | weight_quant_batch_matmul_v2_tiling_custom.cpp:442-630 |
| weight_quant_batch_matmul_v2 | nn-matmul | A2A3/A5 | highPrecision 白名单 (llama3-70B) | MSD perChannel int8, shape 命中 MSD_HIGH_PRECISION_LIST | weight_quant_batch_matmul_v2_tiling_msd.cpp:43-46,132 (templateExtra=HIGH_PRECISION) |

注：上表覆盖本簇全部 37 manifestations (26 算子)。trace_refs 中 `interface.cpp:243` `apt.cpp:39-46/60-67` `scheduler.h:66-74/108-119` 为别名（实际文件带算子前缀，已替换为真实路径核实）。`grouped_matmul_swiglu_quant_v2` MSD 两阶段、`incre_flash_attention` CUBE_VIEW_MM/PreloadDD/L2CacheOff/msdIterNum、`grouped_matmul_activation_quant` scaleAlg、`prompt_flash_attention`/`quant_compressor` antiquant、QBMMIA inplace-add、QBMMV4 X15-RINT 为设计文档/机制级描述，未逐行 trace，已显式标注。

## shape 驱动选择（阈值+为什么）

### A16W8 MSD 白名单（grouped_matmul）
精确阈值（grouped_matmul_host_util.h）：
- `A16W8_MSD_KN_BASE_BLOCK=128` (:53) — N/K 必须 128 对齐（簇数据"256"为旧值，当前真值 128）
- `A16W8_MSD_MAX_K=12288` (:55) — K 上限，超了回退 ANTIQUANT
- `A16W8_MSD_MIN_N=1024` (:56) — N 下限，小 N 走普通 antiquant
- `A16W8_MSD_AVERAGE_TOKEN_NUM=64` (:54) — totalM/groupNum<=64，长 token 序列回退
- groupType==0 (SPLIT_M)

为什么是这些阈值：MSD 把 per-channel scale 折叠进 cube 尾部要求 weight 沿 N/K 对齐到 cube fractal 边界 (128=8×16 fractal)；K 上限受 L1 单 buffer 能放的 baseK 数 + 多 scale 段预算约束；N 下限保证 baseN=512 (`BEST_BASEN_MSD` host_util.h:44) 切分不产生过多尾块；平均 token 上限保证 cube 利用率（长 M 时 antiquant 全量反量化反而比 cube 内 apply 更优，因 scale 段数过多）。

触发后 baseN 从默认 `BEST_BASEN`(=256) 提到 `BEST_BASEN_MSD`=512 (tiling.cpp:1644-1645)，扩大 baseN 让单次 cube 尾部 apply scale 复用更高。

### A8W4 MSD 触发（grouped_matmul）
精确条件 (tiling.cpp:2172-2173)：
```
isMSD = (tuningConfig==0 || avg_m==0 || n/avg_m>4 || withOffset) && bias 非空
```
- K 上限 `MAX_K_A8W4_MSD=18432` (tiling.cpp:2160) — 受 pre-process UB 单行 X 容量约束
- avg_m<32 (shortM) 用 BASE_M=64/BASE_N=512；长 M 用 128/256 (tiling.cpp:2238-2242)

为什么 n/avg_m>4：短 M (token 少) 时 cube 利用率低，MSD 把反量化折叠进 cube 可掩盖 vector 反量化延迟；avg_m 大且 n/avg_m<=4 时 MSD 不优于 fakeA8W8 (假量化 perchannel 走 CV11)。

### antiquantPerformance 双 workspace（grouped_matmul A16W8 非 MSD）
精确阈值 (host_util.h:114)：
```
ANTIQUANT_PERFORMANCE_THRESHOLD = 5L*1024*1024  // 5MB (注释写 12M 为旧测试值，当前真值 5MB)
```
条件 (tiling.cpp:634-640)：`minK * baseN * aicNum >= 5MB && dimMN*dtype >= aicNum*0.4 && !transposeWeight`。dimMN 是 cube tile 数，0.4 因子保证 cube 利用率够高，否则双 workspace 仅增占用无收益。命中后 workspace 翻倍 `maxN*maxK*2` (:646)，预反量化 weight 掩盖 L2→GM 延迟。

### A5 MTE2 innerSize/bufNum 选模板（grouped_weight_quant / matmul_all_reduce）
按 dtype/group_size 选 `MTE2_INNER_SIZE_xxx_BUF_NUM_yyy` (grouped_weight_quant_batch_matmul_tiling.cpp:978-992)：
- 默认 antiquant：INNER_SIZE_256/BUF_NUM_4 (:978)
- A16W4 ND pergroup：INNER_SIZE_256/BUF_NUM_2 (:980)
- INT8×INT4 group_size=192：INNER_SIZE_384/BUF_NUM_3 (:984-985)
- MX FP8 (FP8_E4M3 × FP4 + E8M0 scale)：INNER_SIZE_DYNAMIC/BUF_NUM_4 (:987-990)

matmul_all_reduce weight-quant 走 VEC_ANTIQUANT_CONFIG_{0..4} (apt.cpp:39-46)，按 trans_B/bias/fp32 组合选 (2/4 buf)×(256/512/1024 innerSize)；solomon 用 CONFIG_4(2,256)，非 trans_B 非 bias 用 CONFIG_3(4,256)。

为什么 innerSize 256~384：匹配 UB 带宽与 UB 容量 (950 ub=248KB)，innerSize 越大单次 MTE2 带宽利用率越高但 UB 占用越大；bufNum=2/3/4 在 pipeline 深度与 UB 占用间权衡。

### all_gather_matmul_v2 fixpipe 折入（A2A3 int8+int64scale+fp16out）
精确条件 (aiv_mode.h:375)：
```
need_fixpipe = quantFlag && YType==half && isX2ScaleTypeInt64 && !int4
```
fixpipe 只覆盖 per-channel (标量广播)；per-token (needPerToken) 仍需独立 AIV Dequant (aiv_mode.h:623)；bf16 out 也强制 AIV dequant (needAivDequant :274)。即 fixpipe 折入仅对 int8×int64scale→fp16 的 per-channel 子集生效。

### allto_allv MX scale workspace 翻倍阈值
`SCALE_BATCH_THRESHOLD=32` (mx tiling.cpp:542-543)：e（expertNum）>=32 时 permuteScaleOutSize 翻倍。原因：大 expert 数下 scale 通信与 data 通信时序错配，翻倍 workspace 做 pingpong 掩盖 scale 通信延迟。

### MatmulNorm (PFA)
精确阈值 (prompt_flash_attention_tiling.cpp:127-128)：`MATMUL_NORM_MIN_SEQ=128, MATMUL_NORM_MIN_HEADSIZE=128`。S1/S2>=128 && D==128 才触发；命中后 tilingKey += 1000000 (:577)，仅开 matmul tiling 优化不开 l1reuse (l1reuse 是 +2000000)。

### indexer_quant_cache roundScale 位移优化
Normal roundScale=true 时 scale 取 exp+mantissa!=0 进位到纯指数，invScale 与 quantize 全用 ShiftLeft 整型位移 (arch35 base.h:253-256)，免 Div 单元；roundScale=false 时走 Div<float> 求 invScale，cycle 翻倍但语义精度更高。MX-FP8 scale 恒为 e8m0 (2 的幂)，InvScale 只有 round 路径 (single_row_mx_fp8.h:84-87)。

### fused_quant_mat_mul swish buffer 复用
swiglu.h:267/323 `outAddr = left.GetPhyAddr()`：swish 结果(left=outBuf)消费完即被 Mul 结果原地覆盖，省 baseM*baseN*half 一份 UB。安全前提：swish→mul 严格串行（由 V_MTE3 事件 :293-296/:341-344 保证写序）。

## 实现变体对比（A2A3 vs A5/算子间）

### A2A3 vs A5 本质区别

| 维度 | A2A3 (910B) | A5 (950) |
|---|---|---|
| scale apply 位置 | cube fixpipe 尾部 (DEQF16) 或 cube 内 SetQuantVector per loopK (MSD) | Load2DMX 一步加载 data+scale 到 L0；或 vec0 侧 VF (AntiquantVFFp8D448) |
| MX 支持 | cube 内随路 apply 每 32 元素一组 (Load2D + scale fusion) | Load2DMX 单指令完成 data+scale 加载，MXFP4 packed uint8 寻址 (FP4_PACK_NUM 除法)；MatmulFullMX 模板 (quant_flash_attn) |
| 多量化路径 | 运行时按 quantMode 分支 | 编译期分派，无运行时分支 |
| 反量化粒度 | per-channel/per-token/pergroup (MSD K 维分段) | 增加 per-block、MX E8M0、FP8 PER_TENSOR (block_sparse ScaleGranularity 模板参) |
| VF 能力 | 标准 Vector | SIMD/MicroAPI 寄存器级 |
| cross-core 同步 | SetFlag/WaitFlag (PIPE_MTE2 等) | CrossCoreSetFlag/WaitFlag mode-2 (per-AICore AIC↔AIV 作用域) |
| int4×int8 cube | 不支持，需 MSD 两阶段(int4×int4 两路+辅助矩阵) 或 online int8→int4 拆解(And 0x0F0F) | 部分平台 supportMmadS8S4 直吃 int4，否则 AIV 预处理 int4→int8 (QBMMV3 IS_A4W4I) |

### 算子间差异

- **GMM 系** (grouped_matmul/activation_quant/finalize_routing/swiglu_quant_v2/inplace_add)：MSD 主战场。A8W4/A16W8/A4W4/MX 各有独立 tiling 分支与白名单。swiglu_quant_v2 在 cube 后还要做 SwiGLU+quant，故用 AIC/AIV ping-pong 掩盖 vector 开销；fused_quant_mat_mul arch35 把 SwiGLU+per-token 反量化+MX 再量化融到单 epilogue pass。grouped_matmul_activation_quant 的 scaleAlg=0/1 双算法分别向 OCP/cuBLAS 参考对齐（精度语义不同）。
- **Attention 系** (block_sparse/IFA/incre_flash/PFA/quant_lightning_indexer/quant_sparse_flash_mla/sparse_flash_mla/mixed_quant/kv_quant/quant_flash_attn/quant_compressor)：反量化发生在 KV 侧 (Q-fp16 + KV-int8 antiquant)。IFA/PFA 用 GS-merge 合并 GQA query；IFA MLA D=576 走 FAKernelNoquantMla 特例；IFA EnableCubeViewMM 把 3 阶段顺序→N-Buffer 软件流。quant_lightning_indexer 用 FixpSToL1+DEQF16 一体化。mixed_quant_sparse_flash_mla A5 把 FP8 反量化放 vec0 侧 VF (AntiquantVFFp8D448)，cube 只做 bf16 matmul。quant_flash_attn 用 MatmulFullMX 原生 fused-dequant。indexer_quant_cache 是 KV-cache in-place 动态量化（量化方向，非反量化），roundScale 位移免 Div。
- **MC2 系** (all_gather_matmul_v2/allto_allv_quant_grouped_mat_mul/matmul_all_reduce/mega_moe/moe_distribute_combine_v2)：通算融合下的量化折叠。all_gather fixpipe 折入(int8+int64scale+fp16out)；allto_allv MX scale 通信+重排；mega_moe MX SwiGLU epilogue 融合；moe_distribute_combine_v2 通信量化(int8/mxfp8)压缩带宽 + 反量化融 expertScale 乘法。matmul_all_reduce weight-quant 走自适应 VecAntiQuantConfig。
- **nn-matmul 系** (fused_mat_mul/fused_quant_mat_mul/quant_batch_matmul_v3/v4/QBMMIA/weight_quant_batch_matmul_v2)：QBMMV4 用 SetQuantVector 把 scale 折进 cube (msd.h:417/430)，A8W4 在线 int8→int4 拆解 (And 0x0F0F)，blockDimM_==1 时禁 L2 hint (msd.h:413-414)；QBMMV3 A4W4 走 AIV int4→int8 预处理；QBMMIA inplace-add 融进 fixpipe 省 round-trip；weight_quant_batch_matmul_v2 UB 预算驱动 vec 基本块二分 + highPrecision 白名单。fused_mat_mul ascend350 用高阶 API enableRelu cfg；fused_quant_mat_mul swish buffer 复用。

## 收益

可定量（设计文档/注释级，未独立复测）：
- antiquantPerformance 双 workspace：注释明示"用 2 块 GM workspace 预反量化 weight 掩盖 L2→GM 反量化延迟"，命中后强制 ratio2 pipeline，掩盖一轮 GM 反量化搬运（≈省一次 maxN×maxK 的 GM→UB→GM 往返）。
- A16W8 MSD baseN 256→512：单次 cube 尾部 apply scale 复用翻倍，尾块减少。
- FixpSToL1 + DEQF16：省 V 核后处理一轮 UB 读写（L0C→L1 单指令完成反量化+ReLU+格式转换）。
- A8W4 MSD：把逐 tile 反量化循环折叠进 cube，省 int4 weight 逐 tile 解包到 int8 的 vector 开销（pre-process 一次写 workspace，cube 直接消费）。
- all_gather fixpipe 折入：省一次独立 AIV dequant pass + 一次 GM round-trip（per-channel 子集）。
- moe_distribute_combine_v2 通信量化：跨机/跨卡通信量 2x 压缩，大 EP 集群带宽瓶颈场景收益大；反量化融 expertScale 省一轮 V 指令。
- QBMMIA inplace-add：省 C(L0C)→UB→GM→UB 的 round-trip，micro-batch 梯度累计场景核心收益。
- QBMMV4 int8→int4 在线拆解：cube 原生 int4 比 int8 省 K 维一半带宽。
- indexer roundScale 位移：免 Div 单元，cycle 数减半（Normal 路径）。

定性：
- 省 C2V handoff（cube→vec→cube 多阶段变 cube 内自闭环，如 QBMMIA 走 AIC-only kernel 无 CrossCore flag 开销）。
- A5 编译期分派：多种量化各一次专门优化的 reduce+dequant，无运行时分支开销。
- mega_moe / fused_quant_mat_mul SwiGLU epilogue 融合：避免多次 GM↔UB 往返。

## 负优化条件

| 条件 | 后果 | 规避 |
|---|---|---|
| A16W8 MSD 非对齐 K/N 或 totalM 超平均 token 上限 | MSD 不生效回退 ANTIQUANT (a16w8KernelTemplate=ANTIQUANT) | 保持 N%128/K%128 对齐，totalM/groupNum<=64 |
| A8W4 isMSD && is_in_a8w4_white_list 为假 | 优先 enableCV11(假量化 perchannel)，MSD 反而是次选 | avg_m<=128 && groupNum<=4 && k<=8192 && n<=8192 时不强开 MSD |
| A8W4 MSD K>18432 | 直接报错 (tiling.cpp:2161-2164) | host 侧 K 上限校验，超了走 A8W8 |
| antiquantPerformance minK*baseN*aicNum < 5MB | 回退 GM 反量化 (antiquantPerformance_=false)，双 workspace 仅增占用无收益 | 小 K/小 baseN 不强开 ratio2 |
| A5 bufNum=4 在小 shape | 空转槽位浪费 UB (AC-022) | 小 shape 用 bufNum=2/3 |
| MX scale 非 E8M0 / baseK 未对齐 64 | 走错分支精度全错 / 破坏 MX 分组语义 | 强制 E8M0 + baseK 64 对齐 |
| HIFLOAT8 非 HIFLOAT8 路径乘 1/16 | 精度错 | 仅 IsSameType<Q_T,hifloat8_t> 才乘 |
| antiquant stride 不匹配 K tile | 精度错 (AC-023/AC-025) | B 侧 L1→L0B stride 必须匹配当前 K tile |
| all_gather fixpipe 对 per-token/bf16 out 强用 | per-token 仍漏 AIV Dequant，bf16 out 强制 AIV dequant | 仅 per-channel + int64scale + fp16out 子集用 fixpipe 折入 |
| moe_distribute_combine_v2 小 worldSize+小 H 通信量化 | 量化/dequant 开销 > 通信节省；A2/A3 不支持 mxfp8 强用被 tiling.cpp:336-339 拒 | 小集群关通信量化；A2/A3 只用 int8 |
| mega_moe SwiGLU epilogue 融合 UB 寄存器压力 | 融合增加 UB 寄存器压力，shape 边界退化 | 极端 shape 拆独立 SwiGLU |
| fused_quant_mat_mul swish buffer 复用下游仍读 | 复用不安全 | swish→mul 严格串行才安全 |
| weight_quant_batch_matmul_v2 套常数 vecSingleK/N | UB 越界或利用不足 | 必须重跑 ComputeVectorDefaultBlock 二分搜索 |
| grouped_matmul_activation_quant scaleAlg 选错 | 与 golden 数值不符 (cuBLAS 指数向上取整边界) | scaleAlg 与 golden 参考实现一致 |

## debug 失效模式（related_negopt AC-0xx）

本技巧相关负优化（按 related_neg_optimization 整理）：

- **AC-023 int8_cube_b_l1_l0b_stride_contract**（IFA/PFA/GMM/QBMMV4/QBMMIA antiquant NZ）：手写 INT8/FP8 Cube B 从 L1 NZ 到 L0B 的 stride 必须匹配当前 K tile。本技巧 MSD/antiquant 路径在固定 baseK + 多 K tile 累加 / K tail 清理时若 stride 与当前 K tile 不匹配即精度错。规避：LoadNzL1ToZnL0B 的 colC0Stride 用当前 tile 的 kLen 不是 baseN。
- **AC-025 half_zn_b_load_channelsize_k_reduction_truncation**（PFA/weight_quant_batch_matmul_v2 KV antiquant weight fp16/bf16 且 N<K）：half Zn B-load 在 N<K 时把 K 归约截断到单个 16-fractal，channelSize=validN 致只归约一个 16 宽 K-fractal。均匀权重看对、随机权重暴露。
- **AC-031 k_padded_65536_a_stride_limit**（IFA/GMM swiglu_quant_v2/QBMMIA/QBMMV4 antiquant Cube）：MM_OUT_T=int32 走 matmul 基础 API 时 K 接近 65536 A 侧 srcStride/dstStride 溢出风险，baseM=1 触发 AICore illegal config。
- **AC-022 grouped_matmul_llm_tile_retune**（GMM 所有 CV 融合分支）：大 shape duration-only 劣化先扫 baseM/baseN/baseK tile。本技巧 MSD/antiquant 分支全是 V→C→V 结构，依赖 CrossCoreSetFlag/WaitFlag 与 workspace slot 交接。
- **AC-016 mixed_aic_aiv_coreidx_crosscore_hang**（GMM/quant_lightning_indexer/swiglu_quant_v2/IFA/quant_compressor/quant_flash_attn/sparse_flash_mla/mixed_quant/kv_quant MIX 路径）：V→C→V 多阶段融合跨核交接挂死。本技巧 antiquantPerformance/A8W4 MSD/通信量化都是 V→C→V 一轮内多次跨核交接，flag 配对错或 coreIdx 算错即挂死。
- **AC-012 multi_task_pipeline_drain**（IFA/GMM quantMixCore/moe_distribute_combine_v2/quant_flash_attn/weight_quant_batch_matmul_v2）：MTE3 异步写回期间复用 UB/TBuf 需反向依赖。本技巧 quantMixCore 与 A8W4 FakeQuantPreProcess 逐行/tile 写 compact workspace 后下迭代复用 TBuf，多 group/task 长时复现。
- **AC-034 fp32_epilogue_multiply_order_relative_error**（PFA/recurrent/fused_quant_mat_mul/QBMMIA/grouped_matmul_activation_quant）：本技巧 fp32 epilogue 多因子乘法 (deq_scale2/quant_scale2/1÷16/scale·scale2·acc) 须保 golden 乘序，near-zero 参考上相对误差被放大，mismatch 0% 仍 FAIL。
- **AC-021 int8_cube_n_c0_alignment**（QBMMV3/QBMMIA/QBMMV4/weight_quant INT8/FP8 cube）：baseN/baseK 必须 C0=32 对齐，尾列错位致小 N(N=16/48) shape 失败。
- **AC-045 mix_multi_entry_function_key_metadata_mismatch**（QBMMIA/QBMMV3/weight_quant 多 entry build）：单 cpp 多 __global__ MIX entry 致 host func_key 与 AIC/AIV metadata 不匹配，输出只剩 cube raw。规避：单 entry 内 TPL 分发或独立 binary+metadata 对齐。
- **AC-001 workspace_per_core_allocation**（QBMMV3 split-K/quant_flash_attn/quant_compressor）：workspace 按 totalBlocks 分配致多 block 映射同核数据竞争；须按物理核数 + coreGroupNum 分区。
- **fp8_overflow_set_ctrl_spr**（swiglu_quant_v2/ fused_quant_mat_mul 自定义，未归档）：apt.cpp 显式 GetCtrlSpr<60>→SetCtrlSpr<60>(0) 关闭 fp8 overflow mode 防 nan/inf，Process 后恢复。MX/MxA8W4 必要步骤；漏设或恢复时机错 (FIXPIPE 后) 出 nan。
- **L2 hint 条件反置**（QBMMV4 msd.h:413-414）：blockDimM_==1 才禁 L2 缓存；若误改成 blockDimM_>1，多 M tile 本可复用的 weight 被禁缓存→L2 miss 暴涨。
- **K 维 groupSize 整除约束**（QBMMV4 MSD K_G msd.h:305）：K%groupSize 须整除；删 IsCapable 检查直接进 kernel→groupNum_ 截断或除零。
- **allto_allv TilingKey≠量化模式选择源**：量化模式由编译期 ORIG_DTYPE_GMM_X_SCALE 宏选，TilingKey 只编码 trans/mode；误以为改 TilingKey 能切 quant 模式=负优化方向。
- **moe_distribute_combine_v2 低精度大 N golden 溢出 (AC-052)**：combine 在 K(topK)维累加 expertScales，golden 若用 fp16 中间累加易溢出 Inf；kernel 用 fp32 累加 (v2.h rowTmpFloatBuf_)，golden 须 fp32 累加否则 INVALID_REFERENCE。
- **indexer_quant_cache SetCtrlSpr save/restore**（base.h:44 + kernel cpp:52,84）：入口保存 oriOverflowMode=GetCtrlSpr<60,60>()，InitBuffer 后强制 SetCtrlSpr<60,60>(0) 关浮点上溢饱和，出口还原。漏还原致跨算子精度不可复现。

## 硬件约束（ini 真值）

ini 真值（AscendC_platform/*.ini）：

| 资源 | 910B3 (A2A3) | 950DT_9582 (A5) | 对本技巧影响 |
|---|---|---|---|
| ai_core_cnt | 20 | 32 | antiquantPerformance 阈值用 aicNum 乘进 5MB 判定 |
| l1_size | 524288 (512KB) | 524288 (512KB) | K_L1_SPLIT_SIZE=256 (sparse_flash_mla swa_block_cube.h:62), MSD baseK 受 L1 单 buffer baseK 数约束 |
| ub_size | 196608 (192KB) | 253952 (248KB) | A5 MTE2 innerSize/bufNum 选模板受 UB 约束；A8W4 MSD pre-process 单行 X 容量受 UB 约束 (K<=18432) |
| l0_a_size | 65536 (64KB) | — | cube baseK 受 L0A 约束 |
| l0_c_size | 131072 (128KB) | — | cube 累加尾 apply scale 的 int32 中间结果容量 |
| cube_m/n/k | 16/16/16 | — | NZ fractal C0=32，baseN/baseK 必须 32/64 对齐 |
| Intrinsic_fix_pipe_l0c2l1 | f32/s32/f16 (id=58) | 同 | DEQF16 + ReLU + NZ→L1 一体化的硬件基础 |
| supportMmadS8S4 (compileInfo) | 910B 永返 DAV_2201 (否) | 950 探测 | 决定 int4 是否需 AIV 预处理 (QBMMV3 IS_A4W4I) / MSD 两阶段 |

L1→L0 rate=256 (950)、L1→UB rate=128 (950)：决定 MSD scale 段数与 SetQuantVector 频率的带宽上限。
