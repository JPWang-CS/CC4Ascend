# NZ 分形 scatter / MX fp4-packed / dual-level quant Cube on-the-fly（X38）

本簇把三条彼此独立但常被同一批低比特/分形算子叠加使用的硬件原语收拢：**NZ 分形 scatter**（把权重/激活的 NZ 重排嵌进 Cube 入口或 Vector scatter 写回，省独立 layout 转换 pass）、**MX fp4-packed**（fp4 两元素打包成 1 字节，半带宽通信/搬运；e8m0 scale 同址搬运）、**dual-level quant Cube on-the-fly**（LoadData2D 联合 scale，把 MX 双级量化在 Cube L1→L0 入口随路 apply，省 Vector 反量化）。三者都靠「把转换/反量化下沉进 Cube 数据通路」省掉一个独立 Vector/Cube pass，且都需要 NZ 分形或 packed 语义做前提。

## 本质：硬件为什么需要 + 数学/算法原理 + 为什么有效（深挖）

### 硬件为什么需要

Cube 单元吃 L0A/L0B 的分形（fractal），且 A2A3（910B / Ascend310B2）有独立的 L1 SRAM（`Ascend310B2.ini: l1_size=1048576`）做 GM→L0 的分形缓冲；A5（Ascend035）`l1_size=0`，L1 虚拟化、靠 L0 直接接 GM/UB（架构差异，不是单纯缩水）。Cube L0A/L0B 入口的 `LoadData`（A2A3）或 `LoadData2D`（A5）支持两类「联合」：

1. **L1→L0A/L0B 转置联合**：`Intrinsic_data_move_transpose_l12l0a/l0b`（`Ascend310B2.ini` 53/54 号 intrinsic）让 B 矩阵在 L1→L0B 一步内完成转置，省一次 GM 层 ND↔NZ 重排。
2. **MX scale 联合（LoadData2DMx）**：A5 Cube `LoadData2D` 扩展出 `LoadData2DMxParams`，允许同一条 LoadData 同时取 data 矩阵与 e8m0 scale 矩阵，在 L0 内部把 scale 与 data 绑定，Mmad 出来的 partial 已 apply 过该级 scale。这是 MX 量化（mxfp8/mxfp4）能做 Cube on-the-fly 的硬件根基。

NZ 分形本身是 Cube 必需的物理排布（`Ascend310B2.ini: cube_m_size=16 / cube_n_size=16 / cube_k_size=16`，即 BLOCK_CUBE=16）。任何 ND 布局进 Cube 前必须先 Nd2Nz 或 Dn2Nz 成分形；这一步如果走独立 Vector 预处理核，会多一次 GM 往返 + 1:2 配比开销。本簇的核心动作就是「把这个 Nd2Nz/Dn2Nz 融进 Cube 数据流或 Vector 端 scatter 写 UB」。

### 数学/算法原理

- **NZ 分形**：把 [M,K] 行主序矩阵重排为 [K/16, M/16, 16, 16] 的 macro-fractal，让 Cube 每 16×16 tile 在 L0 内连续。Nd2Nz（GM→L1，整行→分形）、Dn2Nz（GM→L1，scale 等小矩阵的分形化）是搬运语义。
- **MX 双级量化**：MX 标准下每 32 个 data 元素共享一个 e8m0 scale（`MX_GROUPSIZE=32`，`tool_arch35.h:47`）。dual_level_quant 的 level1 scale（block 级，e8m0，每 K=32 一组）与 level0 scale（token 级）两层：level1 在 Cube 内 on-the-fly apply，level0 在 Vector epilogue 乘。数学上 `acc_ij = sum_k (a_ik * scaleA_i_kgroup * b_kj * scaleB_kj_kgroup)`，scaleA/scaleB 与 a/b 在 Cube 入口绑定后，partial 出 L0C 时已是 fp32 partial、带 level1 scale。
- **fp4 packed**：mxfp4 两个 fp4 元素打包成 1 字节（`PF4_DATA_NUM_PER_BYTE=2`，`B8_IN_B16_NUM=2`）。搬运时把 fp4x2 看作 int8（`DataCopyBGmToL1` ReinterpretCast<int8_t>），所有步长/长度除 2；e8m0 scale 是 1 字节、用 half（2 字节）的搬运指令一次搬两个 e8m0（`Dn2Nz ... ReinterpretCast<half>`）。通信场景把 fp4 张量当 uint8 走 HCCL（`HCCL_DATA_TYPE_UINT8`），通信量减半。

### 为什么有效

1. **省独立 layout 转换 pass**：NZ scatter 把权重/激活 NZ 重排嵌进 Cube fixpipe/L1 入口或 Vector scatter 写 UB，免去一次 GM↔GM 的 ND→NZ 转置核（典型省 1 个 AIV 核 + 一次 GM 往返）。
2. **省 Vector 反量化**：MX level1 scale 在 Cube 内 apply，fp32 partial 直出 L0C，Vector 只做 level0（token 级）乘 + cast，少一次 C2V handoff 的反量化乘（多一次 C2V 会放大近零元素的相对误差，见 AC-034）。
3. **降通信带宽**：fp4×2 packed 让 AllGather/ReduceScatter 的通信量减半，对 MC2 类多卡 barrier 算子是直接吞吐收益。

三条本质是「把转换/反量化下沉进 Cube 数据通路」，前提是数据本来就是 NZ 分形或可 packed 语义；前提不成立时这些路径全部负优化。

## 跨算子呈现

全 manifestations，按类聚合。file:line 为已 trace 的真实源码位置（仓库根：ops-nn / ops-transformer_AI / omni-ops）。

| 算子 | 类 | arch | 呈现/变体 | 触发条件 | file:line |
|---|---|---|---|---|---|
| dual_level_quant_batch_matmul | nn-matmul | A2A3/A5 | MX level1 Cube on-the-fly（LoadData2D 联合 scale，恒适用） | level1QuantType 硬编码 MX，level1GroupSize 硬锁 32 | cube_compute_tools.h:81-144（LoadAAndScaleL1ToL0/LoadBAndScaleL1ToL0，LoadData2DMxParams yStep=kL0/64） |
| dual_level_quant_batch_matmul | nn-matmul | A2A3/A5 | fp4/e8m0 B4-in-B8 / B8-in-B16 搬运重排（恒适用） | x1/x2=F4_E2M1，level1 scale=E8M0 | cube_compute.h:157（Nd2Nz A dValue=kL1Size>>1）/ :174-180（DataCopyBGmToL1 ReinterpretCast<int8_t> 全除2）/ :194-205（Dn2Nz scale ReinterpretCast<half>）；cube_compute_tools.h:62-70（GetC0Size fp4=128）；tool_arch35.h:65-72（DataCopyPad2D fp4 分支全除2）；block.h:92（LEVEL1_SCALE_K_L1_SIZE=4096） |
| quant_batch_matmul_inplace_add (QBMMIA) | nn-matmul | A2A3/A5 | MX 逐 K-block(32) scale 重缩放 Cube 内融合 | MX 路径（BlockMmadMx/BlockMmad<MatmulWithScaleMx>），gsK=32，scale 3D E8M0 | helper.h:307（CheckParamsForMxQuant 校验 scale shape/dtype） |
| quant_grouped_matmul_inplace_add | gmm | A2A3/A5 | MX pergroup Cube on-the-fly | scale2 dtype=E8M0（MX 量化） | （未 trace 具体行，机制同 QBMMIA MX 路径） |
| grouped_matmul_activation_quant | gmm | A2A3/A5 | tail-split 多核协作（BlockScheduler UpdateTailTile） | transB 选 SetTailAlign(1,BLOCK_CUBE) vs (1,c0=16)；nBaseTail<mBaseTail | scheduler:149-178（未独立 trace 行号，JSON 内引） |
| all_gather_matmul_v2 | MC2 | A5 | MX fp4 comm-as-uint8（半带宽） | A5 fp4/mx only | quant_bmm.h:166（dataNumPerByte=IsMxFp4?2:1）/ :372（CeilDiv(tileK,dataNumPerByte)）/ :410（debugMode!=ONLY_CUBE 才 AllGatherCommit）；quant_bmm_tiling.cpp:501（hcclDataType=HCCL_DATA_TYPE_UINT8，JSON 记 :500 偏 1） |
| all_gather_matmul_v2 | MC2 | A5/A2A3 | SetScheduleMode(1) 独占全核 + batch mode | 跨核 SyncAll/HCCL 同步需要 | tiling_v2.cpp:122 / quant_bmm_tiling.cpp:706（A5）/ aiv_mode_tiling.cpp:549（A2A3 batchMode=1） |
| matmul_all_reduce | MC2 | A2A3/A5 | cube-only 路径（key 260 / MIX_AIC_1_0） | disableMixNd2nz==FALSE && !enableBiasConvert_ && !isAdd | 910.cpp:64-67 |
| matmul_all_reduce | MC2 | A2A3/A5 | MixNd2nz 对齐融合 vs UnAligned kernel | FP_MM 按 GetMixNd2nzType 选 | （未 trace 行，JSON 内引） |
| inplace_matmul_all_reduce_add_rms_norm | MC2 | A2A3/A5 | cube-only 路径（key 260 / MIX_AIC_1_0） | B 已 NZ 或无需 ND2NZ 且非 add/bias-convert | matmul_all_reduce_tiling_910.cpp:64-67 |
| inplace_matmul_all_reduce_add_rms_norm | MC2 | A2A3/A5 | MIXND2NZ 自动选择（vector 头部 ND2NZ） | B 内轴不对齐 / 超 on-the-fly limit / mata 冲突（key 0） | （未 trace 行） |
| matmul_reduce_scatter_v2 | MC2 | A2A3 | weight_nz template specialization | A2A3 且 FORMAT_X2==FRACTAL_NZ | matmul_reduce_scatter_v2.cpp:50/54（weight_nz=FORMAT_X2==FORMAT_FRACTAL_NZ 作模板 bool）/ aiv_mode.h:119（hasBAlign forced false when weight_nz） |
| matmul_reduce_scatter_v2 | MC2 | A2A3 | ENABLE_SHUFFLE_K + L1 ping-pong（Catlass int8 quant） | A2A3 CatlassMatmul int8 quant path（FixpipeBlockMmad） | aiv_mode.h:177（ENABLE_SHUFFLE_K=true）/ :171（need_fixpipe 条件）；block_mmad_preload_fixpipe.h:84-85（L0A_PINGPONG_BUF_SIZE=L0A_SIZE/STAGES）/ :170（if ENABLE_SHUFFLE_K） |
| mat_mul_v3 (MatMulV3) | nn-matmul | A2A3/A5 | MIX ND2NZ（头部 V_HEAD / 并行 CVP） | ND 输入 + supportL0c2out；内轴 256-512B 随路 nd2nz 收益大 | base_tiling.cpp:2287（GetMixNd2nzType，supportL12BtBf16 平台不支持 mix → NO_ND2NZ） |
| batch_mat_mul_v3 (BMM 系) | nn-matmul | A2A3/A5 | MultiBatchOut（NBatchOut L0C accumulate） | batchC>1000 && l0CSize/(baseM*baseN*dbL0C*4)>1 && singleCore<=base && not(m==n==1) | （DoMultiBatchOutTiling:599，JSON 内引） |
| batch_mat_mul_v3 (BMM 系) | nn-matmul | A5 | ND_FIXPIPE_1_2（1cube+2vector fusion） | arch35 当 nValue*bDtype>256 && n%(256/dtype)!=0 && aivNum==2*aicNum | iterbatch_basicapi_tiling.cpp:30 |
| weight_quant_batch_matmul_v2 | nn-matmul | A2A3/A5 | weight 反量化产物 workspace 多份缓存 | CUSTOM tiling | tiling_custom.cpp:646-665（GetWorkspaceSize，weightCacheCount=min(3,cubeSingleNLoop)）/ :657（transB 内轴 256 对齐提 nd2nz） |
| transpose_quant_batch_mat_mul | nn-matmul | A2A3/A5 | X18 direct-mmad-handwritten-fractal（自定义 CopyCubeOut） | HIFP8 分支 TQBmmCustomMatmulPolicy + TQBmmCustomCopyCubeOut | tqbmm_copy_cube_out.h:21-205 / tqbmm_custom_mm_policy.h:21-27 |
| sparse_tensor_dense_mat_mul | nn-matmul | A5 | 分阶段异构分核（init/output SIMD / compute SIMT，BlockDim 取 max） | 所有非 empty/zeroing 路径 | tiling_arch35.cpp:732-740（SetGlobalBlockDim）/ b16.h:143 / b32.h:117（currCoreIdx>=computeUsedCoreNum return） |
| sparse_tensor_dense_mat_mul | nn-matmul | A2A3/A5 | atomic scatter-add 直接写最终 GM（省 contribution 矩阵） | 所有计算路径（B16 写 workspace / B32 直接写 y） | b16.h:136（asc_atomic_add）/ b32.h:52 |
| dense_lightning_indexer_grad_kl_loss | attention | A2A3/A5 | Cube 直连 Mmad（绕高阶 Matmul<>）+ L1/L0 pingpong | 所有 cube 计算（service_cube.h 全文） | arch35 service_cube.h:259-272（SetFlag MTE1_MTE2/M_MTE1/FIX_M 全套 flag）/ :294-317（CopyGmToL1 Nd2Nz）/ :394（LoadDataMmA，with/without transpose）；arch22 service_cube.h:100-107/294-308/394-468/507-509（JSON 原引） |
| lightning_indexer_v2 | attention | A5/A2A3 | Cube 5-buffer 流水（KEY x3 / QUERY x2 / L0 x2），always | always | arch22 service_cube.h:43-65 / arch35 service_cube.h:44-62 |
| quant_lightning_indexer_v2 | attention | A5 | A5 Load2DMX 一步加载 data+scale 到 L0 + MXFP4 packed uint8 寻址 | arch35 quant_mode=3/5（MX） | （未 trace 行，JSON 内引） |
| quant_lightning_indexer_v2 | attention | A5 | A5 dualDstCtl 双 UB Fixpipe（M 拆半写两个 AIV 的 UB） | arch35 M=256（QK=float/int32）或 M/2（bf16） dualDst | （未 trace 行） |
| ai_infra_matmul | omni-matmul | A2A3/A5 | BL1 全载 + Cvp 并行 nd2nz（MIXND2NZ_TRUE_PARALLEL） | m>16*max(k,n) ∧ k≤256 或 n∈SUPPORT_ND2NZ_GM2L0 白名单 | （DoBL1FullLoadTiling:1648-1697，JSON 内引） |
| ai_infra_sparse_flash_attention_pioneer | omni-attention | A5 | Fixpipe dualDstCtl=1 双目标 M 拆半 | arch35 IterateBmm1SFA | （未 trace 行，JSON 内引 :328/:898-905） |
| ai_infra_kv_rms_norm_rope_cache | omni-posembedding | A2A3/A5 | 量化模板特化 by scatterType（NZ/BLK_BNSD/BNSD） | PA 模式三种 cache 排布 | b16_pa.h:21-23 |
| kv_rms_norm_rope_cache | posembedding | A5 | NZ 分形 dk0/dk1 逐子块写 + 半区右移重排 | arch35 PA_NZ/PA_BLK_NZ，dk/2 非对齐 | recompute_tiling.cpp:321-322（注释：逐 dk0 子块写 + back 半区右移 r=dk0/2） |
| qkv_rms_norm_rope_cache_with_k_scale | posembedding | A5 | NZ 分形直接 scatter 预处理（省 layout 转换） | Vector RMSNorm/RoPE 后结果要喂 Cube 当 A 矩阵（需 NZ 进 L1/L0A） | vec.h:299-307（BuildRopeNzScatterIndexTable 128-entry uint16 scatter index）/ vf.h:102-115（MicroAPI::Scatter 按 NZ 偏移写 UB）/ vec.h:326-343（DataCopy UB(NZ)→L1(NZ)，srcStride=rowStride-copyRows） |
| qkv_rms_norm_rope_cache_with_k_scale | posembedding | A2A3/A5 | rotation 矩阵整核复用（一次 GM→L1→L0B） | Q/K 共享同一 rotation 矩阵且整个核生命期不变 | cube.h:46-54（PrepareRotationBeforeLoop，CopyRotationGmToL1Nz ifTranspose=false）/ :86-111（LoadData L1→L0B with ifTranspose=true 转置）/ :150（l0b_[dStart*128] 只换 K 维 offset 复用） |
| qkv_rms_norm_rope_cache_with_k_scale | posembedding | A2A3/A5 | Q/K 段共享 L0C 单 buffer（连续段式 Mmad） | Q、K 是同一 A 矩阵的两段（tokenSize*Nq + tokenSize*Nk 行） | cube.h:64-67（kL0cOffset=AlignUp(qRows,16)*128）/ :114-124（ComputePreprocessedQkToL0C Q 段 offset0/K 段 offset kL0cOffset）/ :195（FixpipeSegmentToAivUb dstBaseRow） |
| scatter_pa_kv_cache | attention | A2A3/A5 | NZ lastDim=32/sizeof 对齐 + lastDimK/V 收尾对齐检查 | scatter_mode=PA_NZ，keyCache FRACTAL_NZ | （未 trace 行） |
| mhc_pre_sinkhorn | mhc | A5 | splitM DUAL_DST_SPLIT_M Fixpipe | arch35 cube CopyOut to UB | cube_compute_arch35.h:205-206（fixpipeParams.dualDstCtl=splitM_?DUAL_DST_SPLIT_M:0） |

说明：上表 manifestations 覆盖 JSON 全部 33 项、23 算子。标注「未 trace 行」的条目其 trace_refs 在 JSON 中为空或仅有描述性引用，源码行号未在本次核实，机制描述来自 JSON；凡给出 file:line 的均已在源码中确认机制存在。

## shape 驱动选择（阈值 + 为什么）

本簇三条原语不是任意 shape 都该选，各有硬阈值：

1. **NZ scatter / Nd2Nz-on-the-fly**
   - 触发：B 已是 FRACTAL_NZ（matmul_reduce_scatter weight_nz、QBMMIA MX）或 Vector 产物要喂 Cube（qkv RMSNorm/RoPE 后进 L1）。内轴字节 ≥256B 时随路 nd2nz 收益大（mat_mul_v3 MIX ND2NZ、weight_quant_batch_matmul_v2 transB 内轴 256 对齐）。
   - 为什么：NZ 是 Cube 物理必需，问题只是「在哪做」。已 NZ 就别再做 ND2NZ；未 NZ 且内轴对齐就把 Nd2Nz 融进 Cube 数据流（Mc2MatmulBaseBlock / Cvp 并行），未 NZ 且不对齐才用 vector 头部 ND2NZ 或 UnAligned kernel。
   - 阈值反例：`nValue*bDtype>256 && n%(256/dtype)!=0` 触发 batch_mat_mul_v3 的 ND_FIXPIPE_1_2（非对齐 N 不能 on-the-fly L0C2out）；`nBaseTail<mBaseTail` 触发 grouped tail-split。

2. **MX dual-level quant Cube on-the-fly**
   - 触发：scale dtype=E8M0（MX 量化），`baseK` 必须对齐 `MX_GROUPSIZE=32`（dual_level 硬锁 32，QBMMIA MX gsK=32）。level1 scale L1 预算 `LEVEL1_SCALE_K_L1_SIZE=4096`（block.h:92）。
   - 为什么：level1 在 Cube apply 后 fp32 partial 直出，省 Vector 反量化；但 baseK 非 32 倍数会撕裂 MX 分组语义，scale shape 非 [ceil(K/32),N] 或 dtype 非 E8M0 直接 CheckParamsForMxQuant 失败（helper.h:307）。

3. **fp4 packed / comm-as-uint8**
   - 触发：dtype=fp4x2（mxfp4）或 MXFP4 通信场景。`PF4_DATA_NUM_PER_BYTE=2`，所有 stride/length 必须除 2（cube_compute.h:157/174-180、tool_arch35.h:65-72）。`C0_SIZE` 对 fp4=128（=`ONE_BLK_SIZE*2`）而非 B16 的 16。
   - 为什么：fp4×2 半带宽；但 dtype 误判（非 fp4 走进 fp4 路径）会让所有 offset 静默除 2 → 地址错乱（quant_lightning_indexer_v2 neg_when）。

## 实现变体对比（A2A3 vs A5 / 算子间）

| 变体维度 | A2A3（910B / arch22） | A5（950 / arch35） |
|---|---|---|
| L1 | 独立 SRAM `l1_size=1048576`（1MB），可做 BL1 全载、weight 全载 | `l1_size=0`，L1 虚拟化，靠 L0/UB 直接接 GM，全载语义靠 L0/L2 |
| L1→L0A/L0B 转置 | `Intrinsic_data_move_transpose_l12l0a/l0b`（ini 53/54），LoadData with ifTranspose | LoadData2D，同指令转置 |
| MX scale 联合 | LoadData2DMx（cube_compute_tools.h，A2A3 与 A5 共用 arch35 目录的同套 LoadA/BAndScaleL1ToL0） | 同 LoadData2DMx，arch35 原生 |
| NZ scatter 写 UB | DataCopy / Vector cast | MicroAPI::Scatter（A5 SIMT，vf.h:102-115 按 uint16 nzIndex 写 UB） |
| Fixpipe 双目标 | 单 dst | dualDstCtl / DUAL_DST_SPLIT_M（A5，M 拆半写两 AIV UB） |
| 直接 Mmad fractal | service_cube.h 手写 Nd2Nz/LoadData/Mmad flag 全套（dense_lightning arch22） | 同手写范式（arch35 service_cube.h:259-317） |

算子间变体：
- **dense_lightning / lightning_indexer_v2**：手写 Cube（绕高阶 Matmul<>），5-buffer 流水（KEY x3/QUERY x2/L0 x2），牺牲 fractal 映射易错换 L1/L0 pingpong 精控 + 隐藏 CrossCore 同步。
- **dual_level_quant / QBMMIA**：用 LoadData2DMx 做 MX on-the-fly，scale L1 独立预算（`LEVEL1_SCALE_K_L1_SIZE=4096`）避免与 A/B 争用；fp4 走 B4-in-B8 搬运。
- **all_gather_matmul_v2**：fp4 走 comm-as-uint8（HCCL_DATA_TYPE_UINT8），通信侧半带宽；计算侧仍走 Cube MX。
- **qkv_rms_norm_rope_cache_with_k_scale**：NZ scatter 走 MicroAPI::Scatter + 预建 128-entry uint16 index 表，把 RMSNorm/RoPE 产物直接按 NZ 偏移写 UB 再 DataCopy UB→L1，省一次显式 ND→NZ 转置；rotation 矩阵整核复用（L0B 常驻，只换 K offset）。
- **matmul_reduce_scatter_v2**：weight_nz 作编译期模板 bool，NZ 已对齐时跳过 align workspace（`hasBAlign=false`）；Catlass 路径开 ENABLE_SHUFFLE_K + L0A pingpong（`L0A_PINGPONG_BUF_SIZE=L0A_SIZE/STAGES`）。
- **mhc_pre_sinkhorn**：Fixpipe dualDstCtl=DUAL_DST_SPLIT_M，M 拆半写两 AIV UB，baseM 须 2 对齐（`SPLIT_M_ALIGN=2`）。
- **sparse_tensor_dense_mat_mul**：scatter-add 主导（非 cube GEMM），atomic-add 直接写最终 GM，省 contribution 矩阵；init/output SIMD 分核 / compute SIMT 分核，BlockDim 取 max。

## 收益

1. **省独立 layout 转换 pass**：NZ scatter/nd2nz-on-the-fly 省 1 个 AIV 预处理核 + 一次 GM 往返（qkv、mat_mul_v3 MIX、ai_infra_matmul Cvp）。
2. **省 Vector 反量化乘**：MX level1 Cube on-the-fly 让 fp32 partial 直出 L0C，少一次 C2V handoff（dual_level、QBMMIA、quant_grouped）。
3. **半带宽通信**：fp4×2 packed 让 AllGather/ReduceScatter 通信量减半（all_gather_matmul_v2、quant_lightning_indexer_v2）。
4. **Fixpipe 双目标**：M 拆半一次写两 AIV UB，省 GM 中转（mhc、quant_lightning、ai_infra_sparse_flash）。
5. **直接 Mmad 精控**：绕高阶 Matmul 模板的 tiling 开销与隐藏 CrossCore 同步，手写 flag 精确控 L1 pingpong 与 L0C 复用（dense_lightning、lightning_indexer_v2、transpose_quant_batch_mat_mul HIFP8）。

## 负优化条件

- **MX 误分支**：scale dtype 非 E8M0 却进 MX 路径 → 精度全错；baseK 非 32/64 对齐破坏 MX 分组语义（dual_level、QBMMIA、quant_grouped neg_when）。
- **fp4 dtype 误判**：非 fp4 shape 走 fp4 路径 → 所有 offset 除 2 静默错乱（quant_lightning、all_gather_matmul_v2 neg_when）。
- **cube-only 误退**：已 cube-only（key 260）再叠 ND2NZ 是多余 vector 预处理（inplace_matmul_all_reduce、matmul_all_reduce neg_when）；反之有 add/bias-convert 强制脱离 cube-only（走 256）。
- **SetScheduleMode(1) 独占**：MC2 类必须独占全核（SyncAll/HCCL 需全核同步），但会阻塞其他算子，仅 MC2 barrier 场景可接受；若误开会让吞吐劣化（all_gather、matmul_all_reduce、inplace_matmul_all_reduce、matmul_reduce_scatter、sparse_tensor_dense_mat_mul）。
- **MultiBatchOut 误判**：singleCore>base（batch 内有 M/N loop）或 m==n==1 时 NBatchOut 失效（batch_mat_mul_v3 neg_when）。
- **BL1 全载退出**：loadSize>l1Size 且 baseM 折半到 0 退出（ai_infra_matmul DoBL1FullLoadTilingBase）。
- **MXFP4 寻址错算**：对 MXFP4 不除以 FP4_PACK_NUM 算 keyStride0 或用错 MX_DATA_SRC_T → 地址错乱（quant_lightning_indexer_v2）。
- **atomic scatter-add 碰撞退化**：rowIndex 高度集中时 atomic 在同 GM 地址串行化，high-collision 性能反退化（sparse_tensor_dense_mat_mul AC-035）。
- **direct Mmad fractal 映射错**：B 的 macro-fractal 排布易错（AC-046），不熟 fractal 布局应优先高阶 Matmul<>（dense_lightning neg_when）。

## debug 失效模式（related_negopt AC-0xx）

本簇 related_negopt 数量极大（MX/CV-fusion 类算子固有），与本簇三条原语强相关的失效模式：

- **AC-016 mixed_aic_aiv_coreidx_crosscore_hang**：所有 1C2V MIX（dual_level、QBMMIA、qkv、mhc、transpose_quant、weight_quant、all_gather、inplace_matmul_all_reduce、matmul_reduce_scatter、ai_infra_matmul CvpBase、dense_lightning、lightning_indexer、quant_lightning、grouped、quant_grouped）。GetBlockIdx() 非业务 core id，需 /GetSubBlockNum()；C2V/V2C flag 每 K group/tail 严格配对；mode-2 是 per-AICore 非 global；SyncAll block 计数 = usedCoreNum×GetSubBlockNum()×2。误判 core id 或 flag 漏配 → 507014 timeout。NZ scatter 场景因 V→C 多次跨核交接（rope UB→L1 给 AIC，AIC Fixpipe→UB 给 AIV 后处理）尤其敏感。
- **AC-023 l1_nz_l0b_stride_match_ktile**：NZ weight 在 L1→L0B 搬运时 srcStride 须与 K tile 匹配（dual_level、QBMMIA int8/fp8 cube、weight_quant）。`colC0Stride` 语义是当前 tile 的 K（stride）不是 baseN；多 K-tile 累加或 K-tail 清理后 K=64 单 tile 过、K=128/160/320 多 tile mismatch 15-39%。
- **AC-046 direct_mmad_fractal_layout_l1_reuse**：单 A1/B1 buffer 跨 K-tile 复用须补 HardEvent::MTE1_MTE2 反向依赖；多 segment 共享 CO1 须每 segment 后 FIX_M（dense_lightning、QBMMIA Cmct 回退、ai_infra_sparse_flash）。缺依赖 → row-constant 对/random 错或 507015 L0C read/write conflict。
- **AC-031 k_padded_65536_a_stride_limit**：K 近上界（ND2NZ_ON_THE_FLY_LIMIT=65535）A-side multi-row stride 风险（ai_infra_matmul、QBMMIA MX/HIF8 大K）。
- **AC-008 datacopypad_blocklen_byte_alignment**：DataCopyPad 写回非 32B 对齐张量时 blockLen 整数除截断丢尾行（dual_level fp4/fp32 尾块 DataCopyPad2D、kv_rms_norm_rope_cache ScatterUpdateK/V、mat_mul_v3 fixpipe/VecNZ2ND、scatter_pa_kv_cache、sparse_tensor_dense_mat_mul CopyOutY）。修法：blockLen 字节向上取整或拆主体+tail。
- **AC-034 fp32_epilogue_multiply_order_relative_error**：多 fp32 因子串行乘累加，乘序与 golden 不一致在 near-zero 元素 max_rel 放大（dual_level `MulDoubleAdd` cTmp*cFp32 then x1L0*x2L0、QBMMIA HIF8/MX、mhc_pre_sinkhorn、transpose_quant FP8 dequant、grouped activation_quant）。修法：按 golden 顺序逐步乘，不预合并。
- **AC-019 vcv_1c2v_tile_split_dynamic_quant**：1C2V 切到 MIX_AIC_1_2 必须同步设计两 AIV 计算分工 + 握手协议，perTokenScale 不可跨 AIV partial split（dual_level vec0/vec1 切 M、transpose_quant FP8 dequant 按 M row 切、qkv rotation GEMM cubeHalfTokenSize）。
- **AC-049 vector_preclear_mte2_same_ub_race**：同 UB 上 Vector 预清零与 MTE2 搬入 writer race（qkv inputDbPool/outputDbPool/cosSin/slotMapping 预置 V_MTE2 credit）。
- **AC-037 scalar_setvalue_cross_pipeline_sync**：scalar SetValue/GetValue 参与流水交接缺 S_*/MTE2_S 同步（qkv BuildCacheOffsetsFromSlotMapping、lightning_indexer vec1ParamGm）。
- **AC-052 low_precision_large_n_reduction_reference_overflow**：RMSNorm Σx² 大 N 归约 fp16 中间和溢 65504（kv_rms_norm_rope_cache fp32 累加 + SetCtrlSpr<60> 规避）。
- **fp4 packed 寻址类**：tool_arch35.h:65-72 IsSameType fp4 分支必须命中（误用 B16 步长搬 fp4 越界）；C0_SIZE fp4=128 vs B16=16，offset 公式必须匹配（dual_level neg_when）。
- **MX scale shape 类**：QBMMIA scale shape 非 [ceil(K/64),N,2] 或 scaleDtype 非 E8M0 → CheckParamsForMxQuant 失败（helper.h:307）。
- **MC2 debug 模式残留**：MC2_DEBUG_ONLY_CUBE/AICPU 开着会禁用 overlap / 跳过通信或计算，是静默 perf killer / no-op kernel（all_gather、matmul_all_reduce、matmul_reduce_scatter debugMode）。

## 硬件约束（ini 真值）

权威源 `AscendC_platform/*.ini`：

- **A2A3（Ascend310B2.ini）**：
  - `l1_size=1048576`（1MB 独立 L1 SRAM，BL1 全载 / weight 全载的物理基础）
  - `cube_m_size=16 / cube_n_size=16 / cube_k_size=16`（BLOCK_CUBE=16，NZ 分形单元）
  - `l1_to_l0_a_rate=512 / l1_to_l0_b_rate=256`（L1→L0A/B 搬运速率，LoadData srcStride 计算依据）
  - `l1_to_ub_rate=128 / ub_to_l1_rate=128`（L1↔UB 互通，Fixpipe UB→L1 / DataCopy UB→L1(NZ) 的带宽基础）
  - `Intrinsic_data_move_transpose_l12l0a/l0b`（ini 53/54，B 矩阵 L1→L0B 同指令转置的硬件根基，qkv cube.h:86-111 LoadData ifTranspose=true 即用此）
  - `Intrinsic_data_move_l12l0a/l0b`（ini 44/45，普通 LoadData）
  - `Intrinsic_data_move_l12ub`（ini 47，Fixpipe L1→UB，dualDstCtl 双 UB 写的物理基础）
  - dtype 支持：`Intrinsic_data_move_out2l1|u8,s8,f16,u16,s16,f32,s32,u32`（含 u8/s8 → int8 cube 与 fp4 走 int8 搬运可行）

- **A5（Ascend035.ini）**：
  - `l1_size=0`（L1 虚拟化，与 A2A3 1MB 独立 L1 是架构分水岭；A5 全载语义靠 L0/L2，BL1 全载类优化在 A5 不直接对应）
  - `ub_size=32768`（单位待核，A5 UB 物理容量，dualDstCtl 双 UB Fixpipe 的预算约束）
  - `cube_m_size=1 / cube_n_size=16 / cube_k_size=16`（A5 Cube fractal，M 维粒度更细，配合 dualDstCtl M 拆半）
  - `cube_vector_split=0`（A5 cube/vector 不做硬件 split，靠 CV-fusion 1C2V 软件协作）

- **MX 量化硬约束（源码常量，非 ini）**：`MX_GROUPSIZE=32`（tool_arch35.h:47）；`LEVEL1_SCALE_K_L1_SIZE=4096`（block.h:92，MX level1 scale 的 L1 预算）；`PF4_DATA_NUM_PER_BYTE=2` / `B8_IN_B16_NUM=2`（fp4×2 packed）；fp4 `C0_SIZE=ONE_BLK_SIZE*2=128`（cube_compute_tools.h:62-70 GetC0Size）。

- **通信带宽**：`HCCL_DATA_TYPE_UINT8`（quant_bmm_tiling.cpp:501，fp4 以 uint8 走 HCCL，半带宽）；`CCL_BUFFER_MIN_BYTES=200MB`（matmul_reduce_scatter A2A3 HCCL buffer 下限，aiv_mode_tiling.cpp:43 CheckHCCLSize）；A2A3 peer-mem `FLAG_OFFSET=180MB/sizeof(int32)` 在 204MB peer-mem 内（all_gather aiv_mode.h:61，gather 数据越界进 flag 区会静默死锁）。
