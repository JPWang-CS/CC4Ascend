# 静态 kernel / 编译期常量模板 (TilingKey 位域 / constexpr / template specialization)（X11）

把 host 决定的分支条件（D / S1 / S2 / layout / config / pse / quant / mask / rope / GQA 合轴 / quantMode / colRange / cache-dtype / optional-gamma）压成单个 int 的 TilingKey，kernel 侧 `constexpr` decode 后整个进模板参；或用 `template <bool/int X>` 把"运行时变量但取值有限"的开关提升为编译期常量。循环边界、stride、buffer 维度全部编译期已知，for-loop 可深度 unroll，运行期分支消除，`if constexpr` 把不命中分支整段字节码剔出二进制。代价：kernel 二进制数 = 各正交位的笛卡尔积，靠 `ORIG_DTYPE` + used-key 预编译裁剪 / `ASCENDC_TPL_SEL` 合法组合裁剪控制产物体积。

## 本质：硬件为什么需要 + 数学/算法原理 + 为什么有效（深挖）

**硬件层面**：Cube/Vector 的指令发射与流水排布依赖循环 trip-count。当 trip-count 在运行期才从 `__gm__` tiling buffer 读出，编译器只能保守向量化、保留尾块判断与边界分支；当 trip-count 编译期已知（const 常量/模板参），编译器可：常数寻址折叠、循环完全 unroll、predicate mask 静态生成、`if constexpr` 消死分支。A5 static-kernel 框架更进一步——把 S1/S2/D/DV/layout/config/pse/quant/mask/rope **全编进 TilingKey**，host 不再传 tiling 字段，kernel 启动零 `__gm__` 读。多 kernel 模式（`multiKernelSupportDynamicGraph=multi_kernel`）则让每种 TilingKey 组合各有专用二进制，按需加载，动态 shape 复用。

**数学/算法层面**：TilingKey 是分支正交位编码（`paVal=2, splitKvVal=1, softmaxBrcb=4, sparseTree=2` 等独立位域；PERM_X1/PERM_X2/BATCH_SPLIT/PRECISION_MODE 四模板参编进位域 tiling_key.h:20-30；colRange 三档编进 key 末位 tiling.h:192-201），单 int 即可表示上千种 (layout, dtype, mask, pse, quant) 组合而无冲突。每条算子把自己关心的轴（D / SInner / SOuter / GQA-mode）按对齐枚举值（64/128/192/256/512）编进高位（1e12/1e13/1e14/1e15 位段），低位留给动态 tiling 字段。kernel 侧 `static_cast<DTemplateType>(ConfigValue[config].d)` 把 key 段 cast 成强类型 enum，模板实例化时即常量传播。

**为什么有效**：(1) 编译期常量让循环可 unroll——D=128 时 BMM2 的 N 维 128 步进可全展开成定长指令序列，省 trip-counter 维护与尾块判断；(2) `if constexpr` 消分支——DN 路径不带 pse/prefix/padding，整个分支的字节码不入二进制，icache 友好；moe_distribute_dispatch_setup 的 UNQUANT 场景 scale 处理代码整段不生成（arch35.h:690-698 if constexpr 链）；(3) stride 编译期算——block_sparse_attention 的 layout 维度进模板参后寻址偏移是编译期常数（regular_arch35.h:137-166 三 layout 用 `if constexpr` 选 stride），省运行期乘法；(4) 静态图下 tiling 是编译期常量字节数组而非 `__gm__` buffer，`convert_from_bytes` 在静态图展开成栈拷贝、动态图展开成强转，零 `__gm__` 访问（flash_attn.cpp:140-145 注释）；(5) VF 内层 if 常量化——mixed_quant_sparse_flash_mla 把 s2RealSize 三档 EQ_128/LTE_64/GT_64_LTE_128 各走一个 ProcessVec1Vf 模板实例（csa_block_vector.h:1137-1183），消除 VF 体内运行时分支，128 满 block 走 likely 快路径。

**模板参的另一面（template specialization，非位域）**：不需要进 TilingKey 的"取值有限开关"（bool/enum/小整数）可直接作模板非类型参数，配 `if constexpr`：attention_update 的 updateType、mhc_pre_backward 的 hasGamma/isFirstChunk、stem_oam 的 KDownLenFlag、kv_rms_norm_rope_cache 的 cache-dtype（`if constexpr IsSameType<T_cache>`）。机制与位域相同——编译期消分支 + 死代码剔除，但不增加 TilingKey 笛卡尔积，只增加 per-translation-unit 实例数。两类常以混合形态出现（QBMMIA 的 WITHOUT_BATCH 既裁 TilingData 又走 KERNELTYPE TilingKey 编译期裁剪）。

## 跨算子呈现（全 manifestations）

| 算子 | 类 | arch | 本算子呈现/变体 | 触发条件 | file:line |
|---|---|---|---|---|---|
| attention_update | attention (SP 域 logsumexp 合并) | A5/A2A3 | updateType 分流为独立 kernel 类（A5 with_lse vs without_lse 两 .h） | A5 updateType=0；A2A3 同 DecodeUpdate 类内 `if updateType==1` 运行时判 | A5：op_kernel/arch35/attention_update_with_lse_regbase.h / attention_update_without_lse_regbase.h（已 trace 两文件存在） |
| block_sparse_attention | attention | A5 | layout stride 编译期消除（TND/BNSD/BSND 三 layout 进模板参） | 所有 layout 变体 | block_sparse_attention_kernel_arch35_regular.h:137-166（已 trace，`if constexpr qFormat/kvFormat` 选 stride） |
| common (attention) | attention-common (FIA/FA/PFA/MLA 共享 tiling+kernel 框架) | A5 | static-kernel 模板实例化（S1/S2/D/DV 编译期常量） | arch35 全路径（模板化 TilingKey） | 未 trace（共享框架 s1BaseSize/s2BaseSize/dBaseSize constexpr 化点未定位到具体行） |
| common (attention) | attention-common | A2A3 | high-performance vs general 模板二选一 | arch22 high-perf 仅 D∈{128,64}、rope∈{0,64}、DV∈{128,64} 且无 pse/prefix/padding | 未 trace（共享框架 high-perf 选择点未定位） |
| flash_attention_score_grad | attention | A2A3/A5 | 编译期 S1/S2/D Template（ConstAxisTemplateType 常量轴，编入 TilingKey 高位） | 950 static_false jitCompile；S1/S2/D 对齐 {64,128,192,256,512} | op_host/arch35/flash_attention_score_grad_tiling_common_regbase.h:239（enum 定义）；normal_regbase.cpp:1463 写 TilingKey（簇写 def.cpp:271，实际分 arch 拆文件） |
| flash_attn | attention (FlashAttention, non-quant GQA, A5-only Regbase) | A2A3/A5 | needInitOutput 精细判定清零（编译期保留空行/越界行静态守卫） | 全路径 | fa_tiling.cpp:342-369（簇写，未在本环境复 trace） |
| mixed_quant_sparse_flash_mla | attention | A2A3/A5 | softmax VF 分档常量化（EQ_128 / GT_0_LTE_64 / GT_64_LTE_128 三档 ProcessVec1Vf 模板） | ProcessVec1 每次 s2LoopCount 调；s2RealSize∈{1..128}，128 是热点走 likely | csa_block_vector.h:1137-1183（簇写，未在本环境复 trace） |
| prompt_flash_attention (DN) | attention | A5 | DN（D-128 常量化 fast path，cluster 标注 +4e7） | `AlignUp(d,sOuterLimitDN)==128 && !enableIFA && !enableMask` | op_host/prompt_flash_attention_tiling_arch38.cpp:2339（GetEnableDN，簇写，未在本环境复 trace） |
| prompt_flash_attention (D/SInner/SOuter 模板) | attention | A5 | D/SInner/SOuter 常量化模板（TilingKey 1e12/1e13/1e14/1e15 位段） | A5 全量；对齐 D/SInner/SOuter 命中特化模板 | 未 trace（1e12-1e15 位段编码点未定位到具体行） |
| quant_flash_attn | attention | A2A3/A5 | GQA 合轴(DN) vs 不合轴(ND) 编译期双路径（prefill 合轴跑大 M） | prefill useDn=true | block_cube_mxfp8.h:585（`MatmulFullMX<...,128,256,dBaseSize,...>` 128/256 编译期 M/N 维模板，簇写，未在本环境复 trace） |
| quant_lightning_indexer_v2 | attention | A5 | A5 多量化路径编译期分派（IS_MXFP4/IS_MX/IS_WEIGHT_FP16/per-tensor/per-token 5 个 vector1 函数） | arch35 所有量化路径 | 未 trace（5 函数分派点未定位具体行；走错 reduce 函数是正确性问题非负优化） |
| quant_sparse_flash_mla | attention | A2A3/A5 | softmax s2RealSize 三档分桶 VF 常量化（同 mixed_quant_sparse_flash_mla 范式） | ProcessVec1 :796-808，用 likely() 提示分支预测 | 未 trace（:796-808 簇写，未在本环境复 trace） |
| scatter_pa_kv_cache_with_k_scale | attention | A2A3/A5 | 单 VF 同时搬 K+V（ScatterKvKVVf），TilingKey 实例化消除 KV 分发分支 | schMode==SPECIALIZED（kHeadSize==vHeadSize） | simt.h:274-290（dispatch）、simt.h:60-64（29 入参寄存器压力，簇写，未在本环境复 trace） |
| sparse_flash_attention_grad | attention | A5 | S2/D 静态模板化编译（arch35 TilingKey，D=512 固定） | D=512 固定，所有 arch35 | 未 trace（D=512 固定编码点未定位） |
| sparse_lightning_indexer_grad_kl_loss | attention | A5/A2A3 | topK 编译期模板特化（arch22 TopKRange 8 档 / arch35 2 档）+ UB 双 layout（UBAllocPolicy） | TND topKSize 全量进 UB 一次；超限按 K_BASE_SIZE=2048 kLoop 迭代 | 未 trace（TopKRange/UBAllocPolicy 编码点未定位） |
| sparse_lightning_indexer_grad_kl_loss | attention | A2A3/A5 | FP16/BF16 双 dtype 模板 + FP32 中间累加（高精度） | kernel 入口 _tiling.cpp:71-88 按 ORIG_DTYPE_QUERY constexpr 选 half/bfloat16_t | _tiling.cpp:71-88（簇写，未在本环境复 trace） |
| sparse_lightning_indexer_kl_loss_grad | attention | A2A3 | topK<=2K UB 双模板特化（VectorDwDqDkLess2k 单轮 vs MoreThan2k 分 K 轮） | A2A3 路径 kernel 内（tiling 不参与） | 未 trace（Less2k/MoreThan2k 分派点未定位） |
| sparse_lightning_indexer_kl_loss_grad | attention | A2A3/A5 | 三阶段(V0/C1-V1/C2-V2)软流水 + 3 槽 runInfos 循环缓冲 | A2A3 路径全程(1C2V MIX)，high-bit TilingKey | sparse_lightning_indexer_grad_kl_loss_base.h:600-629（runInfos[taskId%3] 三槽 ring + V0/C1-V1/C2-V2 五段，CrossCore flag 605-609）（簇写，实际文件名带算子前缀） |
| stem_oam_prep_paged_kv | attention | A2A3/A5 | `template <bool KDownLenFlag>` 编译期消死代码（kDownLen<=1 跳过整个 reduce+sqrt） | VStd 计算，kDownLen>1 选 true | stem_oam_prep_paged_kv_simd.h:646-649（已 trace：`ComputeVStd<true>/<false>` 分派），simd.h:524-554（ComputeVStd 模板定义，簇写） |
| matmul_allto_all | mc2 (Matmul+AllToAll 通信计算融合) | A2A3/A5 | MultiKernel 动态图支持（jitCompile=static_false 复用二进制） | def.cpp:127/200/261 ExtendCfgInfo multiKernelSupportDynamicGraph=multi_kernel | def.cpp:127（簇写，未在本环境复 trace） |
| moe_distribute_combine_teardown | MC2 (HCCl window-based AllToAll combine teardown) | A5/A2A3 | ASCENDC_OOM 地址范围检查开关（编译期开关生产关闭零开销） | 调试期 ASCENDC_OOM=1 | arch22.h:205-208、arch35.h:175-179（簇写，未在本环境复 trace） |
| moe_distribute_dispatch_setup | mc2 (MoE AllToAllV dispatch setup) | A5 | 编译期量化分流（QuantMode + IsSmoothScaleExist 作模板非类型参数） | 所有量化分支（key 1011/1002/1012/1003/1013/1004） | arch35.h:431-441（UB 对齐布局随 QuantMode）、arch35.h:690-698（QuantProcess if constexpr 链）、arch35.h:750（smoothScale Mul 编译期决定）。QuantMode 常量定义 moe_distribute_dispatch_setup_arch35.h:44-48（已 trace UNQUANT/STATIC_QUANT/PERTOKEN_DYNAMIC_QUANT/PERGROUP_DYNAMIC_QUANT/MX_QUANT） |
| moe_distribute_dispatch_teardown | MC2 (MoE AllToAllV teardown) | A5 | 编译期 constexpr QuantMode 模板分支（int32_t QuantMode 模板参） | arch35 QuantInit/CopyScalesToOut 内 if constexpr | arch35.h:47-48（簇写，dispatch_setup 同目录 QuantMode 常量已 trace，teardown 复用语义） |
| moe_gating_top_k_softmax_v2 | MoE gating top-k + softmax (reduction/sort) | A2A3/A5 | colRange 编译期特化 Reduce instr（Perf softmax 三档 SMALLER_THAN_8/FROM_8_TO_64/BIGGER_THAN_64） | Perf 分支(scene=3)，colNumKey 编码进 key 末位 | perf.h:201-302（簇写 Reduce instr 分档，本环境 arch35 perf.h:201 起为 MergeSort 段未直接命中 ColRangeEnum，标注存疑）；tiling.h:192-201（colNumKey 编码，簇写） |
| fused_mat_mul | nn-matmul (fused matmul + elementwise act 融合) | A2A3/A5 | 16cast32 复用 empty kernel（kernel 同 opType=empty，仅 fixpipe 隐式 cast FP32） | fused_op_type==16cast32 | fused_mat_mul.cpp:323（簇写，未在本环境复 trace） |
| quant_batch_matmul_inplace_add (QBMMIA) | nn-matmul (quant matmul + inplace add fusion, A5 cube basic-API / Blaze-Tensor-API) | A2A3/A5 | WITHOUT_BATCH TilingData 裁剪（KERNELTYPE=2/3 编译期裁 batch 字段） | MX场景 && IsTensorapiCapable()(runtime>=9.1) && batchC==1 | 未 trace（WITHOUT_BATCH 模板/tiling 裁剪点未定位） |
| quant_batch_matmul_v3 | nn-matmul (量化批量矩阵乘 + dequant epilogue) | A2A3 | Cube 随路反量化（SetQuantScalar/SetQuantVector 编译期守卫） | x1/x2 INT8、输出非 INT32（perTensor/perChannel scale）、AICORE==220 | cube_basic.h:138-149（簇写，未在本环境复 trace） |
| quant_batch_matmul_v3 | nn-matmul | A2A3/A5 | Opt 模板 mm.IterateAll 连续 workspace 写（C2V 路径） | isBf16Opt_ 触发（ProcessMSmall line 682） | bf16_opt.h:94、bf16_opt.h:360（簇写，未在本环境复 trace） |
| quant_batch_matmul_v3 | nn-matmul | A5 | A5 WITHOUT_BATCH 变体（编译期 SUPPORT_MIX/MX_WITHOUT_BATCH_TILING_KEY 裁剪） | batchC==1（无 batch 维） | apt_tiling_key.h:141/145/170（簇写，未在本环境复 trace） |
| transpose_quant_batch_mat_mul | nn-matmul (FP8/MXFP8/HIFP8 quantized BMM with transpose-axes) | A2A3/A5 | X11 static-kernel-tilingkey-bitfield（PERM_X1/PERM_X2/BATCH_SPLIT/PRECISION_MODE 4 模板参编进 TilingKey 位域） | 全分支。kernel 入口 constexpr sizeof 选 PRECISION_MODE | tiling_key.h:20-30（4 模板参位域）、tiling_key.h:34-54（ASCENDC_TPL_SEL 实际仅 5 合法组合裁剪 128 理论组合）、transpose_quant_batch_mat_mul.cpp:71-86（kernel 入口 constexpr）（簇写，未在本环境复 trace） |
| mhc_pre_backward | mhc (Manifold-Constrained Hyper-Connections 反向梯度, Regbase/MicroAPI + 1C2V) | A2A3/A5 | Optional gamma/gradXPost 模板特化（编译期消分支） | VFDoV2XCastAndMulGamma<hasGamma,isFirstChunk> / VFDoV2GammaMulXRsGradMm<hasGamma>，withGamma_/withGradXPost_ 在 Init 时定 | 未 trace（VFDoV2 模板特化点未定位） |
| kv_rms_norm_rope_cache | posembedding (RMSNorm + RoPE 双路 + scatter-update KV cache) | A5 | cache dtype 编译期分流（`if constexpr IsSameType`，RmsNorm 分发 5 个特化子函数） | arch35 量化场景，T_K_CACHE/T_V_CACHE 为 int8/hifloat8/fp8 | 未 trace（IsSameType 分流点未定位；InitBuffer 仅量化 dtype 多开 ScaleOffsetQueue） |
| ai_infra_kv_quant_sparse_flash_attention | omni-attention (Sparse Flash Attention + KV 量化 + MLA-absorb) | A5 | VF 基本块 6 分档 constexpr 化（s2RealSize 三档 × isUpdate 首/续） | A5 + s2RealSize 三档(==128/<=64/<128) × isUpdate | service_vector_mla.h:768-850（dispatch）、vf_mul_sel_softmaxflashv2_cast_nz_qsfa.h:35-38（enum）（簇写，未在本环境复 trace） |
| ai_infra_sparse_flash_attention_pioneer | omni-attention (MLA-absorb, sparse KV-cache, FlashDecoding) | A5 | softmax 按 s2RealSize 编译期分档常量化（EQ_128/GT_0_LTE_64/GT_64_LTE_128 三档） | arch35 ProcessVec1:896-935 三档走不同 ProcessVec1Vf 模板实例 | 未 trace（:896-935 簇写，未在本环境复 trace） |

注：跨算子呈现表 33 行全覆盖簇 `manifestations`（33 条，对应 28 算子，common(attention) 与 sparse_lightning_indexer_grad_kl_loss / quant_batch_matmul_v3 / prompt_flash_attention 各有 2+ manifestation）。

## shape 驱动选择（阈值 + 为什么）

TilingKey 高位段是否命中特化模板，取决于 host tiling 阶段对 shape 的对齐判定。判定阈值不是任选，而是硬件最小分形与流水 base block 的公约数：

- **D / DV ∈ {64, 128}**（attention 系）：64 是 Cube L0 一次 baseK 累加的最小经济单元（910B L0A=64KB 容纳 64×16 fractal）；128 是 BNSD 主流 head_dim。低于 64 走不到 cube 满载，高于 128 才考虑拆维。DN 路径锁 D=DV=64 / D=128 是因为 DN 省转置的收益只在 cube 单拍可吃满的尺寸成立。
- **S1 % 128 == 0、S2 % 128/256 == 0**：128 是 arch22 M 维 base block（`s1BasicBlock=NUM_128`），S1 对齐 128 时 mSplit 无尾块、softmax-brcb 整块下发。S2 对齐 256（DN）/512（hifloat8）对应 KV cache 单 block 容量（s2BaseSize=512 见 quant paged_kv_tile_size）。
- **D=128 对齐**（PFA GetEnableDN:2339 `AlignUp(d,sOuterLimitDN)==128`）：DN fast path 仅 D=128 命中，因为 DN 模板的 SOuter 维按 128 静态展开，非 128 触发 ceilDown 截断会丢 token（见负优化）。
- **S1/S2/D ∈ {64,128,192,256,512}**（FAG ConstAxisTemplateNum）：这 5 值是编译产物数 vs 命中率的折中——枚举过密则 .so 膨胀（笛卡尔积），过疏则命中率低。实测工业模型（Llama/Qwen 系）这几个值覆盖绝大多数 prefill/decode shape。
- **colRange 三档**（moe_gating_top_k_softmax_v2，SMALLER_THAN_8 / FROM_8_TO_64 / BIGGER_THAN_64）：阈值 8 = BlockReduceMax 单拍（8 元素 mask 一拍），64 = WholeReduceMax 单拍（REDUCE_MAX_SIZE=64）。>64 才需 DataCopy 首 64 + 循环 Max + BlockReduceMax 两拍。每档用最省指令的 instr 避免统一走慢路径。
- **topK 维度**（sparse_lightning_indexer_grad_kl_loss）：topK<=2K 走单轮 Less2k（sharedUb=32K/resPSYUb=8K），>2K 走 MoreThan2k 分 K 轮（K_BASE_SIZE=2048，sharedUb=33K/resPSYUb=32K）。阈值由 UB 单 buffer 容量上限决定。
- **s2RealSize 三档**（mixed_quant/quant_sparse_flash_mla / pioneer / kv_quant_sparse_flash_attention）：EQ_128 / LTE_64 / GT_64_LTE_128。128 = s2BaseSize 上限即满 block 快路径（likely），<=64 与 64~128 各走独立 ProcessVec1Vf 模板以常量化 VF 内 if。host 改 s2BaseSize_ 需同步加档。
- **groups 整块对齐**（quant_flash_attn GQA 合轴）：n2Size>1 且 groups 不整块对齐时禁合轴，否则 head 写回串味（gqa_group_head_writeback）。
- **kHeadSize==vHeadSize**（scatter_pa_kv_cache_with_k_scale SPECIALIZED）：单 VF 同搬 K+V 仅在两路 count/stride 相等时安全，否则必须退 GENERALIZED。

阈值依据：上述 base block 数（64/128/256/512）= 910B L0A 64KB / L1 512KB / UB 192KB 在 fp16/bf16 下的 fractal 公约数，源自 `AscendC_platform/Ascend910B1.ini`（L1=524288, UB=196608）。

## 实现变体对比（A2A3 vs A5 / 算子间）

**A2A3 (arch22) vs A5 (arch35)**：

| 维度 | A2A3 (910B) | A5 (950) |
|---|---|---|
| 框架 | Membase（TPipe/TQue 三阶段） | Regbase static-kernel（MicroAPI/RegTensor）+ SIMT |
| TilingKey 编码深度 | 部分（D/S2/gqa/topK/layout 进 key，部分运行期字段） | 全量（S1/S2/D/DV/layout/config/pse/quant/mask/rope 全进 key，host 不传 tiling） |
| 常量传播手段 | 模板参 + 局部 constexpr + high-perf/general 模板二选一 | `ConfigValue[config]` constexpr 数组 + `if constexpr` 全消除 + 模板非类型参（QuantMode/hasGamma/KDownLenFlag） |
| 静态图 tiling 取值 | `__gm__` 强转 | `convert_from_bytes` 栈拷贝（flash_attn.cpp:140-145） |
| 多量化路径分派 | cube_basic.h:138-149 守卫 perTensor/perChannel | 5 函数编译期分派（quant_lightning_indexer_v2）/ if constexpr 链（moe_distribute_dispatch_setup arch35.h:690-698） |
| topK 分档 | 8 档 TopKRange + UBAllocPolicy | 2 档 + UBAllocPolicy（sparse_lightning_indexer_grad_kl_loss） |
| colRange | Perf 分支 3 档 ColRangeEnum 编进 key 末位 | 同（moe_gating_top_k_softmax_v2） |
| 典型产物 | attention Update 同类内 if updateType==1 运行时判（不分流） | updateType 分流独立 kernel 类（with_lse / without_lse） |

**算子间本质差异（按"静态化的是什么"归类）**：
- **循环边界常量化**（attention 系 / moe_gating colRange / sparse_lightning topK）：D/S1/S2/colRange/topK 进 TilingKey，for-loop trip-count 已知可 unroll。
- **stride / 寻址常量化**（block_sparse_attention layout / transpose_quant_batch_mat_mul bTran/bFormat）：layout/perm 进模板参，寻址偏移编译期折叠。
- **死分支剔除**（DN 路径不带 pse/prefix/padding；moe_distribute_dispatch_setup UNQUANT 不生 scale；kv_rms_norm_rope_cache 非量化不生 ScaleOffsetQueue）：`if constexpr` 整段字节码不入二进制。
- **死代码消除**（stem_oam KDownLenFlag / mhc_pre_backward hasGamma / attention_update updateType）：模板 bool 参让整段运算不入二进制，最纯粹的编译期模板参。
- **算法重排 + 模板选择**（flash_attn DN 用 K@Q^T、quant_flash_attn GQA 合轴跑大 M）：静态化驱动布局/分核维重选。
- **host→device tiling 传递省略 + L0 重配编译期确定**（fused_mat_mul / QBMMIA WITHOUT_BATCH / grouped_matmul StaticTiling）：TilingData 裁剪 + L0A/L0B double buffer 编译期定，属 host 侧裁剪。
- **流水深度常量化**（sparse_lightning 3 槽 ring buffer，V0/C1-V1/C2-V2 五段重叠深度=3 固定）：属流水编排模板。
- **多 kernel 动态图复用**（matmul_allto_all multiKernelSupportDynamicGraph）：jitCompile=static_false 让动态 shape 复用二进制，多 kernel 按需加载，与"编译期裁死"是同一机制的反向用法（保通用性而非裁专用性）。

## 收益

- **DN fast path**（PFA / flash_attn / FAS）：编译期展开 D=128，省 decode 单 query 转置/重排；PFA cluster 标注 +4e7（量级为单 op duration us 级，未独立 bench trace）。
- **死代码消除**：stem_oam KDownLen<=1 跳过整个 reduce+sqrt，省 N×R 次运算（simd.h:539 `if constexpr`）；mhc_pre_backward gamma/gradXPost 缺省跳过 mul 整段；attention_update updateType=0 省 outLseMaxQueue_ UB 与 CopyLseMaxToGm MTE3 写回。
- **VF 内 if 常量化**：mixed_quant/quant_sparse_flash_mla 三档分桶消除 VF 体内运行时分支，128 满 block 走 likely，指令更密。
- **stride 编译期算**：block_sparse_attention 三 layout stride 编译期折叠，省运行期乘法 + 无 layout 判断分支。
- **流水深度常量化**：sparse_lightning 3 槽流水，V0(N 轮) 与 C1/V1(N-1 轮) 与 C2/V2(N-2 轮) 重叠，掩盖 GM 访存。
- **多 kernel 复用**：matmul_allto_all 动态 shape 不重编译。
- **多量化路径零分支**：moe_distribute_dispatch_setup QuantProcess if constexpr 链运行时零分支，UNQUANT 不生 scale 处理；quant_lightning_indexer_v2 每种量化一次专门优化的 reduce+dequant。

注：除 stem_oam（消除量可静态推算）、sparse_lightning（流水深度可推算）外，其余收益的绝对数字未在本仓 bench 数据中 trace 到，cluster 标注的 PFA +4e7 量级未独立复测。

## 负优化条件

- **shape 高度变化时 static api 的 stepM/stepN/depthA1 固定** → tail 比例过大（fused_mat_mul / grouped_matmul StaticTiling 准入故意卡 singleX/W/Y + 固定 groupType，就是规避此）。
- **DN 误开**：PFA 带 mask/pse/IFA 时 `enableDN=false`（GetEnableDN:2339 的 `!enableIFA && !enableMask`），强开会丢 mask/pse 路径致精度错；FAS DN 锁非 fp32/fp8，FP32/FP8 不开。
- **high-perf 模板塞带 pse 的 case** → 丢 pse 加法，精度错（common attention neg_when）。
- **非对齐 D/SInner/SOuter 走通用模板** → 性能差但正确；**误判对齐**致 `ceilDown` 截断 S → 丢 token（PFA D/SInner/SOuter 模板 neg_when）。
- **n2Size>1 且 groups 不整块对齐** → quant_flash_attn GQA 合轴 head 写回串味（gqa_group_head_writeback）。
- **shape 枚举值少时编译产物多但命中率低** → sparse_flash_attention_grad D=512 固定，浪费编译资源。
- **configMap 精确 match 漏**（attention-common）：host 把错误 config 编进 TilingKey（dSize 与实际 qkHeadDim 不符）→ kernel 用编译期常量切循环 → 静默越界。
- **A2A3 强搬 A5 分流思路**（attention_update）：照搬 A5 updateType 分流到 A2A3 会出现 key 重复定义 / tiling data 结构不匹配。
- **quantMode 判错走错 reduce**（quant_lightning_indexer_v2）：非负优化是正确性——quantMode 走错 reduce 函数精度全错。
- **s2RealSize 分档传错**（mixed_quant / quant_sparse_flash_mla）：档位传错（如 GT_64 但实际 128）VF 内常量化致错。
- **kHeadSize!=vHeadSize 强合**（scatter_pa_kv_cache_with_k_scale）：两路 count/stride 不匹配 → 越界，GENERALIZED 路径绝不能复用 SPECIALIZED 的 ScatterKvKVVf。
- **topK<=2K 场景误用 Less2k 单轮处理 >2K**：UB 单 buffer 装不下 → 越界（sparse_lightning_indexer_kl_loss_grad）。
- **transpose_quant_batch_mat_mul FP8 误判对齐**：走特化模板但 K/N 非 512/128 时 host 直接 GRAPH_FAILED 不降级（tiling_key.h:34-54 ASCENDC_TPL_SEL 仅 5 合法组合）。

## debug 失效模式（related_negopt AC-0xx）

本技巧算子上相关的负优化（cluster `related_negopt`），失效点与规避：

- **AC-004 tail_block_causal_mask**（FAS / flash_attn / quant_sparse_flash_mla ComputeMM1/MM2 / FAG）：非对齐 seq_len 尾块的 P@V 路径 workspace stride 错位。静态模板命中后尾块仍走特化路径，stride 用编译期常量但 seq_len 不对齐时 ceilDown 截断。规避：tiling 阶段保留尾块动态分支。
- **AC-005 gm_forward_fence_sparse_attention**（attention-common / sparse系 / quant_flash_attn / mixed_quant_sparse_flash_mla / kv_quant_sparse_flash_attention / pioneer / sparse_lightning_indexer_kl_loss_grad / FAG CV-paired）：GM→UB→GM 连续搬运缺 MTE2_MTE3/MTE3_MTE2/FIX_MTE2 fence 致首拍错位。静态模板的 pingpong DB（PFA bmm1ResGmDb）在常量化后 fence 仍必须配对。规避：DN/ND 双路径各自 SetFlag/WaitFlag 闭合，勿用 PipeBarrier<PIPE_ALL> 凑。
- **AC-016 mixed_aic_aiv_coreidx_crosscore_hang**（sparse_lightning / quant_flash_attn MIX / flash_attn / FAG / kv_quant_sparse_flash_attention / transpose_quant_batch_mat_mul FP8 / mixed_quant_sparse_flash_mla / sparse_lightning_indexer_grad_kl_loss / quant_lightning_indexer_v2 / sparse_flash_attention_grad）：CrossCore Set/Wait 必须每 task/K group/tail 配对，inactive 核不能直接退出。静态模板内层循环展开后 flag 次数翻倍更易复用残留。规避：tail 分支强制参与 flag 协议。
- **AC-012 multi_task_pipeline_drain**（attention-common CV1:2 / quant_flash_attn PRELOAD_N=2 / FAG AIV / sparse_lightning_indexer_grad_kl_loss）：MTE3 异步写回期间复用 UB 缺 MTE3_V 反向依赖。静态模板多 task 流水复用 taskRunInfo UB（sparse_lightning runInfos[3]）需保证上一拍 MTE3 完成再复用。
- **AC-038 fetch_eventid_inner_loop_wrap**（stem_oam / PFA / FAG / qbmm / moe_distribute_combine_teardown / dispatch_setup）：FetchEventID 放内层 K/tile/row loop 致 event id 复用/状态残留，timeout/507014。静态模板内层循环展开后 event 次数翻倍更易复用残留。规避：event fetch 放外层 wrap，每轮 Set/Wait 成对闭合。
- **AC-037 scalar_setvalue_cross_pipeline_sync**（attention-common / stem_oam kScaleCache/vScale / moe_distribute_dispatch_teardown / combine_teardown / moe_distribute_dispatch_setup）：scalar SetValue/GetValue 写 UB 后被 V/MTE3 消费需跨流水同步（S_V/MTE2_S/V_S/S_MTE3）。漏配读旧值/早退/死等。
- **AC-013 tbuf_veccalc_buffer_corruption**（attention-common fia_block_vec_nonquant InitBuffers:369-374，5+ TBuf / moe_distribute_combine_teardown 9+ TBuf）：静态模板复用 TBuf 时 veccalc 中间结果覆盖。
- **AC-006 gqa_group_head_writeback**（PFA / quant_flash_attn GQA / scatter_pa_kv_cache_with_k_scale SIMT）：nheads_kv>1 时 padding 出来的 head 行不能写回下一 group。DN 合轴前必须校验 groups 整块对齐。
- **AC-008 datacopypad_blocklen_byte_alignment**（kv_rms_norm_rope_cache / mhc_pre_backward / transpose_quant_batch_mat_mul / sparse_lightning_indexer_kl_loss_grad）：DataCopyPad blockLen 需 32B 字节对齐；量化 int8 cache 已 CeilAlign，但尾块非对齐写回丢行。
- **AC-011 cast_bf16_roundmode**（attention_update / qbmm / combine_teardown）：float→bf16 Cast 必须显式 CAST_RINT，CAST_NONE 对 bf16 失败致大面垃圾值。
- **AC-034 fp32_epilogue_multiply_order_relative_error**（PFA / attention_update / QBMMIA HIF8/MX / qbmm / transpose_quant_batch_mat_mul FP8）：fused fp32 epilogue 多因子乘法须保 golden 乘序，near-zero 参考上相对误差被放大，mismatch 0% 仍 FAIL。调乘序对齐 golden，不预合并。
- **AC-045 mix_multi_entry_function_key_metadata_mismatch**（attention_update 多 dtype DTYPE_GO / QBMMIA ASCENDC_TPL_SEL / kv_rms_norm_rope_cache 双 entry）：单 cpp 多 __global__ MIX entry 会让 host func_key 与 AIC/AIV metadata 不匹配，输出只剩 cube raw。规避：单文件单 entry 或确认每 TU 的 host symbol/function-key/AIC metadata 一一对应。
- **AC-021 int8_cube_n_c0_alignment / AC-023 int8_cube_b_l1_l0b_stride_contract / AC-025 half_zn_b_load / AC-031 k_padded_65536 / AC-046 direct_mmad_fractal_l1_reuse / AC-026 int8_sub32b_datacopypad_ub_row_padding / AC-029 bias_fp32_preconvert_c2v / AC-001 workspace_per_core_allocation / AC-014 split_n_rowwise_reduce**（QBMMIA / qbmm / transpose_quant FP8 cube 路径）：量化 cube 静态模板命中后这些 cube 对齐 / stride / workspace 分配约束仍生效，非模板可豁免。
- **AC-007 tnd_valid_row_clamping / AC-010 paged_kv_tile_size / AC-035 atomic_scatter_add**（quant_sparse_flash_mla / stem_oam / sparse_lightning_indexer_grad_kl_loss TND/paged/scatter）：静态模板不豁免变长 layout 截断与 atomic scope。
- **AC-052 low_precision_large_n_reduction_reference_overflow**（kv_rms_norm_rope_cache RMSNorm Σx² 大 N 归约，Dv=512）：fp16 中间和易溢 65504，arch35 已 fp32 累加 + SetCtrlSpr<60> 规避。golden 也须 fp32 累加否则误判 kernel bug。
- **AC-028 gm_to_ub_tbuf_mte2_v_event / AC-049 vector_preclear_mte2_same_ub_race**（moe_distribute_combine_teardown）：TBuf GM→UB 直读后立即 Vector 消费需 MTE2_V；同 UB 上 Duplicate 预清零与 DataCopyPad 搬入的 V→MTE2 race。combine_teardown 用 TQue(EnQue/DeQue) 规避是正解示范。
- **fdBypass / perfMode 死代码（cluster 标注非 AC 编号）**（kv_quant_sparse_flash_attention）：perfMode 恒 V_TEMPLATE，C_TEMPLATE 路径虽编译但 tiling 永不产 key，改 C_TEMPLATE 不生效须同步改 tiling；fdBypass host/kernel 二次判定不一致会 Phase2 直接 return 致 splitKV workspace 分配却未归约。

## 硬件约束（ini 真值）

`AscendC_platform/*.ini` 真值（A2A3=Ascend910B1，A5=Ascend950DT_950x）：

| 资源 | 910B1 (A2A3) | 950x (A5) | 对本技巧的约束 |
|---|---|---|---|
| ai_core_cnt | 24 | 8 | A5 核数少，静态模板分核维度更需精确 match |
| cube_core_cnt | — | 8 | A5 MIX 1C2V 的 CrossCore flag 受此约束 |
| vector_core_cnt | 48 | 16 | sparse_lightning 1C2V 流水深度受此约束 |
| L1 | 512KB (524288) | 512KB | fused_mat_mul `depthA1/stepKa` 受 L1 约束（asw_basic_tiling.cpp:190/219，dbL0C/ubDB 因 L1/UB 不足从 DB_SIZE(2) 降级为 1 即双缓冲失效） |
| UB | 192KB (196608) | 248KB (253952) | attention 多 TBuf（softmaxMax/Exp/Sum/default 5+）共享 UB；A5 UB 更大支持更深流水（sparse_lightning 3 槽 runInfos / sparse_lightning_indexer_kl_loss_grad topK<=2K sharedUb=32K resPSYUb=8K vs >2K 33K/32K）；kv_quant_sparse_flash_attention PHYADDR_UB_SIZE=248*1024 硬编码（tiling.cpp:42）须与目标 variant ini 核对（950y/957x UB 可能不同） |
| L0A/L0B/L0C | 64KB/64KB/512KB（已知规格，ini 无 size 字段只有 intrinsic 列表） | 同 | L0A/L0B 64KB 约束 cube baseK fractal（D=64 经济单元）；moe_distribute_dispatch_setup cqeBuf CQ_DEPTH_256×32B=8KB |
| L2 | 192MB (201326592) | 32MB (33554432) | pingpong DB workspace（PFA bmm1ResGmDb / matmul_allto_all workspace）落在 L2 |
| memory | 64GB | 24GB | 静态模板笛卡尔积 .so 体积受 package 内存约束，靠 ORIG_DTYPE + used-key 预编译裁剪；A5 因 mem 小必须严格裁剪（transpose_quant tiling_key.h:34-54 ASCENDC_TPL_SEL 128 理论组合裁到 5 合法） |

TilingKey 高位段（1e12/1e13/1e14/1e15）的特化模板数受 package 体积约束：A2A3 因 L2 大（192MB）可容更多产物，A5 因 mem 小（24GB）必须靠 `ORIG_DTYPE` 与 used-key 严格裁剪，否则编译产物笛卡尔积爆炸。moe_distribute_dispatch_teardown 模板膨胀 5 quantMode × 2 shared = 10 实例化，但 entry 只实例化被引用的可接受；sparse_lightning_indexer_grad_kl_loss arch22 TilingKey 维度（hasRope×8topk×2layout×2layout×2deter）可能数百个 key，二进制体积膨胀是已知风险。
