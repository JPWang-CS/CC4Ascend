# RoPE cos/sin 缓存 + gather/interleave 硬件指令 (rotate_half strided swap)（X37）

> 簇 X37。旋转位置编码（RoPE）一族的共性瓶颈不在旋转乘法本身，而在两件"附属重排"：一是把 `[-x2, x1]`（rotate_half）或偶奇交错（interleave）从原 `x` 里生成出来；二是让 cos/sin 因子在多 B/H/N 间复用而不重复读 GM。这两件事朴素写法是逐元素重排 + 逐 head 重新读 GM，既吃 MTE2 带宽又吃 UB 中转。本簇的统一优化是：用硬件原语把"重排"做成一条指令——A2A3 用 `SetGatherSrcOffset` 生成 `i^1` XOR 偏移表 + 一次 `Gather`/`GatherMask` 完成偶奇交换，A5 Regbase 用 `MicroAPI::DeInterleave`/`Interleave` 在寄存器内拆并；NeoX 风格的 rotate_half 还可用 2 次 `DataCopy`（srcStride=dstStride=calBlockLen）直接把 `[前半,后半]` swap 成 `[后半,前半]`，连 Gather 都省；cos/sin 则 GM 只搬一份（甚至只搬半份，UB 内镜像补 sin），靠 `Broadcast` / `src1RepStride=0` / 两级 SD→SND→BSND 复制广播到所有 head。共性是：一次硬件重排原语 + 一次 cos/sin 广播复用，错判 interleave 风格（GPT-J 偶奇 vs NeoX 半截）或漏掉 cosb 广播判定会表现为稳定数值错（不崩），而把 A2A3 的 Gather/Vector 范式硬搬到 A5（或反之）是本簇最常见的跨代迁移负优化。

## 本质：硬件为什么需要 + 数学/算法原理 + 为什么有效（深挖）

RoPE 的数学核是把每组旋转 `R(θ) = [cosθ, -sinθ; sinθ, cosθ]` 作用到向量相邻元素对上。两种工程实现把"相邻对"放在不同位置：

- **GPT-J / interleave**：`x = [x0, x1, x2, x3, ...]`，对 `(x0,x1)`、`(x2,x3)` 旋转。rotate_half 形式是 `rotate(x) = [-x1, x0, -x3, x2, ...]`，即偶奇交换并取负。
- **NeoX / half**：`x = [前半 x0..x_{d/2-1}, 后半 x_{d/2}..x_{d-1}]`，对 `(x_i, x_{i+d/2})` 旋转。rotate_half 形式是 `rotate(x) = [-后半, 前半]`，即前后半交换并取负。

两种风格的"生成 rotate(x)"都是一次纯重排（再加 sin 项取负）。朴素软件实现要 concat + stride DataCopy + UB 中转，至少 2~3 次 D 长 DataCopy。本簇发现这件事硬件能一条指令做完：

- **偶奇交换（interleave）**：构造一张偏移表 `offset[i] = (i ^ 1) * sizeof(T)`（XOR 1 即偶奇互换下标），`Gather` 一次按表取数即得交换结果。A2A3 的 `SetGatherSrcOffset` 用 `SetValue(i, i^1)` 种子 + `Adds` 倍增填表（`inplace_rotate_interleaved_common.h:97-115`），A5 的 `MicroAPI::DeInterleave(even, odd, in0, in1)` 直接在 vreg 内拆偶奇，`Muls(odd,-1)` 取负，`Interleave` 再并回，全链无 UB 中转（`apply_rotary_pos_emb_common.h:206`、grad 的 `inplace_partial_rotary_mul_grad_common.h:112-114/195-197`）。
- **前后半交换（NeoX）**：用 2 次 `DataCopy(reverseQ[0], in[后半])` 与 `DataCopy(reverseQ[后半], in[0])`，二者 srcStride 与 dstStride 都等于 calBlockLen，硬件 strided DMA 一步完成 swap，比 Gather 逐行还快（`rope_with_sin_cos_cache_fp32.h:266-271`）。

cos/sin 缓存复用的本质是：cos/sin 只依赖 position（S 维）与 rotary_dim，与 B/H 无关。GM 搬一份（甚至 fp32 路径只搬半份 cos，UB 内 `DataCopy` 镜像补出后半当 sin，`rope_with_sin_cos_cache_fp32.h:244`），UB 内再 `Broadcast` / `Copy(src1RepStride=0)` 复制到 num_heads 行（`:245` / `:278`），就把 N×B 倍的 MTE2 cos/sin 流量压成 1 份。

为什么有效：硬件 Gather/Interleave/strided-DataCopy 都是单发射、整 block 吞吐，把"重排"从 Vector 多拍循环降为 1 拍；cos/sin 广播把 GM 读次数从 O(B·H·N) 降到 O(1)，省的是真带宽不是冗余计算。深挖一层——A2A3 的 Vector 指令 repeatTimes 是 uint8（≤255），cos 广播 + `src1RepStride=0` 让一条 Mul 覆盖多 N 行，本质是把"逐 N 行调用"折叠进同一条 repeat，对齐了 Vector 单拍 mask 全开的最优形态（`apply_rotary_pos_emb_compute_ab.h:221-231` LargeQC 分支）。

## 跨算子呈现（表：算子 | 类 | arch | 呈现/变体 | 触发条件 | file:line）

> 共 11 算子、32 manifestations。file:line 为真实 trace；个别 manifestation 的 JSON 行号与当前仓版本有偏移者标"行号偏移，机制已 trace"。

| 算子 | 类 | arch | 呈现/变体 | 触发条件 | file:line |
|---|---|---|---|---|---|
| mega_moe | mc2 | A5 | Wave pingpong UB 软流水（gmm1/gmm2 双槽 idx） | arch35 MegaMoeWave GMM1/GMM2 | `mega_moe_wave.h:222` `gmm1PingPongIdx_`、`:239` `gmm2PingPongIdx_`；EndSync pingpong 分支 `mega_moe_base.h`（163-200 段） |
| rotate_quant | nn-matmul | A5 | CMCT epilogue 融合量化省 GM 中转 | A5 cube 原生 bf16 L0 | `rotate_quant_basic_cmct.h:54-60`（BlockEpilogueRotateQuant）；`basic_cmct.h:39` CType=bf16 |
| rotate_quant | nn-matmul | A2A3 | numBlocks=N/K rot 方阵复用 | N 是 K 整数倍 | `rotate_quant.h:226-231`（`SetOrgShape=mSize*numBlocks_` + `SetTensorB(rotGm_[0])` 共享） |
| rotate_quant | nn-matmul | A2A3 | UB 手工分区单 TBuf | 多中间 tensor 生命期不重叠 | `rotate_quant.h:137-169`（AllocateLocalBuffers 单 TBuf+偏移切 inLocal/castTmp/absTmp/outLocal/scaleLocal/quantScaleTmp） |
| mhc_pre | mhc | A2A3/A5 | Gather-based channel split（pre/post/res 偏移表预算在 UB） | AIV1Prologue 两分支 | `mhc_pre_kernel_base.h:170-193`（AIV1GetHSliceOffset preOffsetBuf/postOffsetBuf/resOffsetBuf）；`mhc_pre_split_bs.h:420-424`、`mhc_pre_split_nd.h:567-570`；host guard `mhc_pre` tiling.cpp CheckUbBufferSize（703-740 段） |
| apply_rotary_pos_emb | posembedding | A2A3 | shengMte mte3 聚合搬出（key=3 AB） | arch22 preCoreBatch>1 非 BF16 shengMte>0 | `apply_rotary_pos_emb` tiling.cpp（335-346 段，shengMte 聚合；`:337` BF16 isCast→shengMte=0） |
| apply_rotary_pos_emb | posembedding | A2A3 | LargeQC vs SmallQC loop 顺序（src1RepStride=0 广播 cos） | qkcNum vs comBatchBB 大小 | `apply_rotary_pos_emb_compute_ab.h:221-231`（qkcNum>=comBatchBB→LargeQC src1RepStride=0；else SmallQC）；ab_cast 对应 `apply_rotary_pos_emb_compute_ab_cast.h:234` |
| apply_rotary_pos_emb | posembedding | A5/A2A3 | PartialRope 部分旋转非连续取数 | q.D>cos.D(reald_) | arch22 `apply_rotary_pos_emb_compute_ab.h:308/376` blockMoveQ 分段；arch35 `apply_rotary_pos_emb_base_arch35.cpp:418` isPartialRope；`apply_rotary_pos_emb_common.h:790-793` CopyInHalfMode/QuarterMode srcStride=D-reald |
| inplace_partial_rotary_mul | posembedding | A2A3 | Gather-offset 偶奇交换替代 concat/重排 | interleave 全 A2A3 branch | `inplace_rotate_interleaved_common.h:97-115`（SetGatherSrcOffset `i^1` XOR + Adds 倍增 + Muls→字节偏移）；ABA 仍用 Gather `.h:310` |
| inplace_partial_rotary_mul | posembedding | A5 | RegBase DeInterleave/Interleave 硬件指令 | A5 全 layout interleave | `apply_rotary_pos_emb_common.h:206`（InterleaveModeVF，DeInterleave+Muls(-1)+Interleave 链） |
| inplace_partial_rotary_mul | posembedding | A2A3 | 两级 SD→SND→BSND 广播 cos/sin | A2A3 split_s/bs/bsn cos=1S1D | `inplace_rotate_interleaved_common.h:33-54`（BroadCastTriToBsnd） |
| inplace_partial_rotary_mul | posembedding | A2A3 | ABA brc 路径 headDim≤64 单条 Mul（src1RepStride=0） | ABA isBrc=true headDim≤64 | `inplace_partial_rotary_mul.h:195-207`（headDim>64 退 N 重循环 :209-214） |
| inplace_partial_rotary_mul_grad | posembedding | A5 | Regbase MicroAPI 寄存器内 Interleave/DeInterleave | interleave 全分支 | `inplace_partial_rotary_mul_grad_common.h:112-114`（DeInterleave+Muls(-1)+Interleave）；`:195-197` Batch 版；VL=64 float/拍，D 按 2*VL=128 步进切 part1/part2 尾块掩码（:58-77 段） |
| inplace_partial_rotary_mul_grad | posembedding | A2A3/A5 | cos/sin broadcast 跨 B 复用（只搬一次） | BA(Key202 cosb==1)/B(Key206)/IsBroadCast | `_apt.cpp:49`（IsBroadCast 模板实参绑定）；cos/sin 单 buffer `aba_and_ba.h:114-115`（ubFactorS_*dAlignCos 无 B 维） |
| inplace_partial_rotary_mul_grad | posembedding | A2A3/A5 | MergeDim 降维（B*N*S 拍扁）单维分核 | NO_BROADCAST(Key205)/BROADCAST_BSN(Key206) | `inplace_partial_rotary_mul_grad_a_and_b.cpp:70-82`（MergeDim 4D→单 B） |
| inplace_partial_rotary_mul_grad | posembedding | A2A3/A5 | effectiveCosOverhead 统一混精度 UB 预算 | dy 与 cos dtype 不同（6/9 组合） | `inplace_partial_rotary_mul_grad_a_and_b.cpp:100`、`ab.cpp:102`、`aba_and_ba.cpp:142`、`bab.cpp:131`（max(1,CeilDiv(dSizeCos,dSizeDy))） |
| kv_rms_norm_rope_cache | posembedding | A2A3 | B1SD 大 batch 专属分支 | batchSize>coreNum*4 或 cos.S==kv.S | `kv_rms_norm_rope_cache_b16_b1sd.h`（KernelKvRmsNormRopeCacheB16B1SD）；按 bns 切核 |
| rope_with_sin_cos_cache | posembedding | A2A3/A5 | DataCopy strided swap 实现 rotate_half（无需逐元素重排） | isNeoxStyle=1（NeoX/HALF） | `rope_with_sin_cos_cache_fp32.h:266-271`（2 次 DataCopy srcStride=dstStride=calBlockLen swap）；bf16 对应 `rope_with_sin_cos_cache_f_bf16.h:316-321` 段（行号偏移，机制同） |
| rope_with_sin_cos_cache | posembedding | A2A3/A5 | cos/sin 镜像 + Broadcast 到所有 head（省 GM 重复读） | 多 head 同 position 共享 cos/sin | `rope_with_sin_cos_cache_fp32.h:244`（DataCopy 镜像补 sin）；`:245` Broadcast<float,2,0,false> 复制到 num_heads_max 行；条件广播 `:320-322`（negOneRows>1 才触发） |
| rope_with_sin_cos_cache | posembedding | A2A3/A5 | negOne buffer 预构 + Broadcast（省逐行 Mul -1） | rotate sin 项需对 x2 取负 | `rope_with_sin_cos_cache_fp32.h:275-278`（Duplicate 构造 [-1..-1,+1..+1] + Broadcast 到 negOneRows + bulk Mul(reverseQ,negOne)） |
| rotary_position_embedding | posembedding | A5/A2A3 | Regbase MicroAPI BatchVF 批量化 | arch35 全路径 | `apply_rotary_pos_emb_common.h`（BatchHalfAlignVF/BatchInterleaveModeVF/BatchQuarterAlignVF/BatchDeepSeekInterleaveModeVF，行号见各模板入口；机制已 trace） |
| rotary_position_embedding | posembedding | A5/A2A3 | TilingKey 优先级驱动 arch 自动选路 | 全部 | REGISTER_OPS_TILING_TEMPLATE priority：10000 regbase ABA < 20000 BAB < 25000 AB < 40000 A/B < 49999 RotateMatrix < 50000 RotateHalf < 60000 InterLeaved（数值小=高优先；IsCapable 用 IsRegbaseSocVersion gate） |
| rotary_position_embedding | posembedding | A5 | D/dSplitCoef 切分对齐 | arch35 HALF/DEEPSEEK dSplitCoef=2、QUARTER=4 | `rotary_position_embedding_aba_and_ba.h:144`、`a_and_b.h:126`、`bab.h:84`、`ab.cpp:71`（dAlign=CeilAlign） |
| rotary_position_embedding | posembedding | A2A3/A5 | BNSD layout 内 BN 循环复用 cos/sin | membase RotateHalf BNSD | `rotate_half.h:157`（SingleStepProcess CopyInR 一次，bnLoop 多次 CopyInX/Compute/CopyOut） |
| rotary_position_embedding | posembedding | A2A3 | RotateMatrix 矩阵化（rotate_half→matmul） | AIC-C-220 + 提供 rotate 2D 方阵 | `rotate_matrix.h`（rope_rotate_matrix_tiling.cpp 选路）；未 trace 具体行（机制：rotate 表达成 matmul） |
| rotary_position_embedding | posembedding | A2A3/A5 | DoubleBuffer 流水掩盖 | 全部 TQue VECIN/VECOUT | `rotary_position_embedding_aba_and_ba.h:81`、`rotate_half.h:33`（DOUBLE_BUFFER） |
| rotary_position_embedding_grad | posembedding | A5 | FP16/BF16 cast FP32 计算（IF_CAST / RegTensor<float>） | membase half + arch35 全 dtype | `rotate_half_grad.h:220-225`（cast buf）；`:23` IF_CAST 开关（FP32 原生 cast=false 省掉） |
| rotary_position_embedding_grad | posembedding | A5 | 维度硬件指令重排（Interleave/DeInterleave） | arch35 INTERLEAVE/DEEPSEEK_INTERLEAVE | `rotary_position_embedding_grad_common.h:213-216`（MicroAPI::Interleave/DeInterleave，:596 同）；HALF/QUARTER 不用（chunk 偏移 LoadTwo） |
| rotary_position_embedding_grad | posembedding | A2A3/A5 | SMALL/LARGE UB 容量二分 | membase interleave | `rope_interleaved_grad_tiling.cpp:165-192`（wholeBufferNum 判 SMALL 单循环 / LARGE 拆 head） |
| rotary_position_embedding_grad | posembedding | A5 | dcos/dsin 复用正向 rotary(x) workspace | arch35 DcosFlag=1（有 x 输入） | `rotary_position_embedding_grad_apt.cpp:90-141`（先全核算 rotary(x) 存 workspace 再 reduce）；workspace 占 GM `base.cpp:651-654`；A 模板跳 ReduceSch `a_dcos_dsin.h` |
| rotary_position_embedding_grad | posembedding | A5 | MergeDim 降维（A/B 模板） | arch35 NO_BROADCAST/BROADCAST_BSN | `a_and_b.cpp:63-74`（b*n*s 合并单维，A 模板借此无需 reduce） |
| ai_infra_kv_rms_norm_rope_cache | posembedding | A2A3/A5 | MTP 多 token 预测共享 rope | !isCutT_ && seqLen>1 | `kv_rms_norm_rope_cache_ds_tiling.cpp` isMTP_ 分支（:351/:371 用 isMTP_ 字段，机制已 trace；JSON 原 ds_tiling.cpp:603-606 行号在当前版本偏移不可逐字定位，标"行号偏移"） |

## shape 驱动选择（阈值 + 为什么）

| 决策点 | 阈值 / 字段 | 选 A | 选 B | 为什么 |
|---|---|---|---|---|
| interleave 风格（GPT-J vs NeoX） | `isNeoxStyle` / mode | =0 GPT-J：GatherMask+Gather 偶奇 | =1 NeoX：DataCopy strided swap 前后半 | 偶奇交错无法用连续 stride swap 表达，必须 Gather；前后半是连续两段，strided DataCopy 一拍完成更快（`rope_with_sin_cos_cache_fp32.h:244-271`） |
| LargeQC vs SmallQC（A2A3 AB/AB_CAST） | `qkcNum vs comBatchBB` | qkcNum≥comBatchBB → LargeQC 外 batch 内 N | 否则 SmallQC 外 N 内 batch | LargeQC 让 cos/sin `src1RepStride=0` 沿 N 广播，一条 Mul repeat 覆盖多 N；选反则 repStride 错位读越界（`apply_rotary_pos_emb_compute_ab.h:221-231`） |
| PartialRope | q.D vs cos.D(reald_) | D>reald → isPartialRope 跳过后半 | D==reald → 全 D 连续 | reald 远小于 D 时虽有 srcStride 损失但总数据量小仍划算；reald==D 走连续最优（`apply_rotary_pos_emb_common.h:790-793`） |
| cos/sin broadcast（grad） | cosb==1 | BA/B/BROADCAST_BSN 单 buffer 跨 B 复用 | ABA/A NO_BROADCAST 每 B 一份 | cosb==1 表示 cos 沿 B 广播，单份复用省 (bBlockLength-1) 倍 MTE2；NO_BROADCAST 强行单 buffer 会读错 B 的 cos（`aba_and_ba.h:114-115`） |
| SMALL vs LARGE UB（interleave grad） | wholeBufferNum（UB 装得下整段 bsnd?） | 装得下→SMALL 单循环 | 装不下→LARGE 拆 head | SMALL 最少 DataCopy；阈值算错把 SMALL 误判 LARGE 增冗余循环（属 tiling bug 非 design） |
| dSplitCoef（arch35） | mode | HALF/DEEPSEEK=2、QUARTER=4 切 D 对齐 | INTERLEAVE=1 不切 | half 把 D 拆前后半各自对齐减单次搬运量；interleave 偶奇粒度不可切 |
| B1SD 专属分支（kv cache） | batchSize vs coreNum*4、cos.S vs kv.S | 大 batch 或 cos.S==kv.S → B1SD | 小 batch → MTP 按 batchSize/4 | 小 batch 走 B1SD 分核不均 numBlocks 偏少 |

## 实现变体对比（A2A3 vs A5 / 算子间）

| 维度 | A2A3（910B / arch22 / dav-c220） | A5（950 / arch35 / Regbase） |
|---|---|---|
| rotate_half 重排原语 | `SetGatherSrcOffset`(`i^1` XOR 表) + `Gather`/`GatherMask`（`inplace_rotate_interleaved_common.h:97-115`）；NeoX 用 DataCopy strided swap | `MicroAPI::DeInterleave`/`Interleave` 寄存器内拆并（`apply_rotary_pos_emb_common.h:206`、grad `common.h:112-114/195-197`）；HALF 用 chunk 偏移 LoadTwo |
| cos/sin 广播 | `Broadcast<T,2,0,false>` + `Copy(src1RepStride=0)` 两级 SD→SND→BSND（`inplace_rotate_interleaved_common.h:33-54`） | BAB 因 cosb==1 直接在 vreg 内按 s 偏移读取，不在 UB 预复制，更省 UB |
| 跨代迁移风险 | Gather+mask 是 A2A3 唯一方案 | A2A3 无 DeInterleave/Interleave 指令，硬模拟反更慢；A5 把 A2A3 Gather 范式搬来丢 CV 融合收益 |
| sin 项取负 | `Duplicate([-1..,+1..])` + Broadcast + bulk Mul（`rope_with_sin_cos_cache_fp32.h:275-278`） | `Muls(odd, -1.0)` 寄存器内单拍 |
| 量化融合（rotate_quant） | cube fp32 结果落 workspace GM，vector 读回做 per-token int4/int8 量化 | CMCT BlockEpilogueRotateQuant 直接接 cube 输出做 MX fp4/fp8 量化，省 1 次 GM 往返（`rotate_quant_basic_cmct.h:54-60`） |
| 算子间差异 | apply_rotary_pos_emb 用 LargeQC/SmallQC + shengMte 聚合；inplace_partial 用 Gather-offset；kv_cache 用 B1SD/MTP 分支 | 全部统一到 BatchHalfAlignVF/BatchInterleaveModeVF/BatchQuarterAlignVF Regbase 模板；rotary_position_embedding 用 TilingKey priority 自动选 regbase |

## 收益

- **重排指令化**：Gather/DeInterleave/strided-DataCopy 把 rotate_half 从多拍 Vector 循环降为 1 拍，省 1~2 次 D 长 UB 中转 DataCopy。
- **cos/sin 流量降阶**：GM 读次数从 O(B·H·N) 降到 O(1)（甚至半份 cos + UB 镜像补 sin）；省 (bBlockLength-1) 倍 cos/sin MTE2 带宽。
- **Vector repeat 折叠**：`src1RepStride=0` 让一条 Mul 覆盖多 N 行，对齐 uint8 repeatTimes 上限（≤255）的最优形态，减少 Mul 调用次数。
- **A5 CV 融合**：rotate_quant 把量化折进 cube epilogue，省 1 次 GM 往返（A2A3 必须落 GM 再 vector 读回）。
- **numBlocks rot 复用**：N 是 K 整数倍时单次 IterateAll 算 numBlocks 块共享同一 rotGm_，减 rot 重复 L1 加载（`rotate_quant.h:226-231`）。

## 负优化条件

- **isNeoxStyle 错判**：GPT-J（=0）路径误插 NeoX DataCopy swap 代码会读未分配的 temp1/offsetBuf 越界；NeoX 路径误加 Gather 重排冗余。
- **跨代硬搬**：把 A2A3 的 Gather+mask 范式搬到 A5（丢 DeInterleave 指令），或把 A5 Regbase 范式搬到 A2A3（无指令只能模拟，反更慢）。
- **cosb 错配**：改 tiling 的 cosb_ 判定而不同步改 _apt.cpp IsBroadCast 模板实参（`:49/55/73/79`）→ InitBuffer 大小错，ABA 把 cos 按 broadcast 单组分配但实际 cos 随 B 变→ UB 越界读邻居 B 数据（inplace 算子最危险的静默精度错，不崩但数值错）。
- **rotate_quant UB 手工分区算错**：singleLoopEleAlign 未对齐 32 → 越界写相邻分区（AC-049 同 UB race）；误加冗余 Duplicate 清零 → V/MTE2 writer race。
- **isCutT_ 强制覆盖**（kv_rms_norm_rope_cache DS 路径）：batchSize>4*coreNum 时强制 isCutT_=true，若 batch 多但 Skv!=Srope 会每 token 重载 rope 致 MTE2 放大（代码注释自承 "temporary lazy design"，已知性能劣化点）。
- **BF16 强制 AB_CAST**（apply_rotary_pos_emb arch22）：`shengMte = isCast ? 0 : shengMte` 永远清零，BF16 永远走 key=4 一一对应搬出，无法享受 key=3 mte3 聚合（设计非 bug：cast 翻倍 UB 装不下聚合）。
- **ubFactorBS_=0 兜底设 1**（arch35 AB）：UB 极紧时强制 1，每核每 loop 只处理 1 个 BS → loop 次数=BSNum，性能退化为逐元素（隐性性能陷阱）。

## debug 失效模式（related_negopt AC-0xx）

| 模式 | 现象 | 根因 | 排查点 |
|---|---|---|---|
| AC-044（rotate_quant / kv_cache） | float→half→int8 量化桥 .5 边界 off-by-1 | 半桥双舍入 | 量化前 fp32 先 RINT（`regbase_base.h:31-59` RoundMode 表 / rotate_quant.h:318-321）；新增 quant 变体未走该表会命中 |
| AC-011（kv_cache / rope_with_sin_cos_cache） | float→bf16 出垃圾值 | 误用 CAST_NONE | 所有 bf16 输出路径强制 CAST_RINT（`regbase_base.h:39/47/55`、`rope_with_sin_cos_cache_f_bf16.h:356-358`）；float→bf16 禁 CAST_NONE，half→fp32 升精度可 CAST_NONE |
| AC-028（rope_with_sin_cos_cache / rotary_position_embedding / grad） | TBuf GM→UB 后立即 V 消费读旧值/0 | 缺 MTE2_V 事件 | arch22 用显式 VToMTE2Sync/MTE2ToVSync（`base.h:121-134`）；arch35 用 PipeBarrier<PIPE_ALL>；FullLoadXD 的 raw TBuf 循环复用需跨迭代排序或改 VECIN TQue depth2 |
| AC-049（rotate_quant / rotary_position_embedding） | 同 UB 先 Duplicate/Muls 再 DataCopyPad 首个 task 正确后续稀疏零值 | V/MTE2 writer race 仅 PipeBarrier<V> 不够 | 需 V→MTE2 跨流水依赖；删冗余预清零（DataCopyPadExtParams 已配 padding） |
| AC-008（多算子 DataCopyPad） | 尾块非 32B 对齐写回丢行 | blockLen 当块数/行数整数除截断 | blockLen 按字节粒度给 DataCopyExtParams（`blockLen=D*sizeof(T)/dSplitCoef`） |
| AC-026（rope_with_sin_cos_cache mrope） | 多行 <32B 行宽 bulk Cast/ Mul 偶数行对奇数行错 | padding 段当真值 | copyBuf0Local 中转 + 按元素 Copy 校正偏移；padding1/2/3 精确算 |
| AC-036（rotary_position_embedding） | BSND/SBND strided 行错位 | DataCopy UB 侧 stride（32B datablock）与 GM 侧 stride（byte）混用 | srcStride byte 单位（GM）；uint16 上限致 310P CheckStrideSupport |
| AC-034（rotary_position_embedding） | near-zero 输出 max_rel 放大 | fp32 epilogue 乘加顺序与 golden 不一致 | BatchHalfAlignVF 内部乘加顺序对齐 golden `x*cos + x_rotate*sin` |
| AC-050（kv_cache） | fp16 极小 group norm 擦边 FAIL | 方差近零放大 ULP，中间量物化回 fp16 | 查 RMSNorm 中间量是否物化 fp16（pertile128 子块 D=128 + fp16 累加路径） |
| AC-052（kv_cache RMSNorm） | fp16 case INVALID_REFERENCE | Σx² 大 N 归约溢 65504 | arch35 已 fp32 累加（recompute.h:115-146）+ SetCtrlSpr<60> 关溢出；先查 golden 是否也 fp32 累加 |
| AC-016（rotate_quant 1C2V / grad） | watchdog kill/挂死 / 507014 timeout | CrossCoreWaitFlag 不匹配或 flag 计数错；SyncAll block 计数与 launch 不一致 | 生产者写 GM 后 PipeBarrier<PIPE_ALL> 排空再 CrossCoreSetFlag；SyncAll usedCoreNum 须与 launch ×GetSubBlockNum() 一致 |
| AC-021（rotate_quant arch22） | cube 输出确定性大面积错（非竞态） | int8 cube N 非 16 对齐 fractal | N 必须整除 8，tiling N_MIN=128；补 alignedN |
| AC-045（kv_cache） | A5 跑出 A2A3 行为 | stale binary（两 entry opFile 绑定错） | def.cpp ExtendCfgInfo opFile=kv_rms_norm_rope_cache_apt 绑 950 config；查编译产物匹配 |
| AC-010（kv_cache PA） | PA 尾块 mismatch~37% | blockSize<默认 tile 未正确用 | 写回按 blockSize 步进（full_load.h:146-148/182） |
| uint8/uint16 静默截断（apply_rotary_pos_emb） | 大 N/head_num 报错或结果错乱 | qkcNum>255 repeatTimes uint8 截断；BF16 blockCount preCBatchB*qkcNum>65535 | tiling.cpp:411 拦截 qkcNum>UINT8_MAX；ab_cast.h:259 blockCount uint16 |
| MIX_AIC_1_2 flag ordering（mhc_pre） | cube hang / stale partial | CrossCoreSetFlag/WaitFlag flag-id mismatch（split_bs SYNC_V2C=0x1 vs split_nd SYNC_V0toV0=0x1 等） | 核对 split_bs.h / split_nd.h flag 枚举一致 |
| hasResi 极性反转（mhc_pre） | hRes GM untouched=garbage | host hasResi_ 与 kernel HAS_RESI enum 极性反 | tiling.cpp:786 vs tiling_key.h:21-24（MHC_PRE_HAS_RESI=0, NO_RESI=1） |

## 硬件约束（ini 真值）

> 源 `./AscendC_platform/Ascend310B4.ini`（A2A3 / 910B）与 `Ascend035.ini`（A5 / 950，SoC 仿真 ini 规格为仿真单元值）。

| 约束 | A2A3（Ascend310B4.ini） | A5（Ascend035.ini） | 对本簇影响 |
|---|---|---|---|
| ub_size | 253952（另有 262144 variant） | 32768（仿真单元） | 决定 shengMte 聚合能否装下、SMALL/LARGE 二分、B1SD ubFactor（kv_cache needUbSize=170KB 阈值，ds_tiling.cpp:311-316） |
| vec_calc_size | 128 | —（A5 用 Regbase vreg） | A2A3 Vector 单拍 128 元素，cos 广播 src1RepStride=0 让一条 Mul 覆盖 128 行 |
| vector_reg_width | 256 | — | A2A3 vreg 256B = 64 fp32，VL_FLOAT32_SIZE=64 即源于此；grad D 按 2*VL=128 步进 |
| l1_size | 1048576 | 0（仿真） | rotate_quant numBlocks rot 复用受 L1 容量约束（depthA1） |
| cube_vector_split | — | 0 | A5 cube_vector_combine=split，inplace_partial_rotary_mul AIC 核入口必 return（apt.cpp:51 g_coreType==AIC 早退），算子在 VectorCore 跑 |
| repeatTimes 类型（架构契约，非 ini 字段） | uint8 ≤255 | — | apply_rotary_pos_emb qkcNum>255 静默截断，tiling.cpp:411 拦截 |
| blockCount 类型（架构契约） | uint16 ≤65535 | — | apply_rotary_pos_emb ab_cast.h:259 preCBatchB*qkcNum 截断风险 |

> A2A3 Gather/Vector 范式受 vec_calc_size=128 与 vector_reg_width=256 约束（mask 全开最优）；A5 Regbase DeInterleave/Interleave 是寄存器原语不受 UB 容量直接约束但受 vreg 数量限制（grad D 不规则时 part1/part2/tail 分支增寄存器压力）。跨代迁移时 ub_size 与 cube_vector_split 差异是最大坑：A2A3 的 shengMte 聚合 / UB 手工分区范式在 A5 不适用，A5 的 CMCT epilogue 融合 / Regbase 指令在 A2A3 不存在。
