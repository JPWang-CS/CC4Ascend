# A5 Regbase / SIMD_VF 寄存器域计算 (MicroAPI / RegTensor / SIMT)（X05）

> A5（arch35/Ascend950）独有：把 UB-resident 数据搬到 vector register (vreg, 256B) 后，用 MicroAPI / RegTensor / `__simd_vf__` 在 **寄存器域** 完成算术循环，全程不落 UB；SIMT (`__simt_vf__`) 把 scalar 循环（sort/histogram/index 拆解）变 warp 并行。Cube 端 catlass/cgmct Blaze 模板也是 A5 only。共 46 算子、71 manifestations。

## 本质：硬件为什么需要 + 数学/算法原理 + 为什么有效（深挖）

### 硬件为什么需要

A2A3（arch22）的 Vector 计算是 **UB 域驱动**：每条二元 Vector 指令（Mul/Add/Exp/Max）默认从 UB 读两个操作数、写回 UB，相邻两条指令之间必须 `PipeBarrier<PIPE_V>()` 等 UB 写落盘，否则第二条读到第一条未提交的脏数据。一个"先 Mul 再 Add 再 Exp"的三步序列 = 3 条指令 + 3 道 PipeBarrier + 多次 UB→UB 往返，UB 带宽与指令发射间隔成为瓶颈而非算力。

A5（arch35）引入 **Regbase 范式**：数据进 `MicroAPI::RegTensor<T>` 寄存器后，用 `__simd_vf__` 微码在 **寄存器域** 内完成所有标量-向量运算，全程不落 UB。三件硬件能力共同支撑：

1. **`vector_reg_width=256`（B）**（Ascend950 ini 真值）= 单条向量寄存器 256B = 64 个 fp32 / 128 个 fp16。整段 softmax（Max→Sub→Exp→Mul→Add→Div）可拆进一组 vreg，全程在 reg 内流转。
2. **`MulAddDst` 单指令融合乘加**：`MulAddDst(dst, a, b, mask)` 一拍完成 `dst += a*b` 且 `dst` 既是源又是目的（lane 内累加寄存器驻留），替代 A2A3 的 `Mul(tmp,a,b) + Add(dst,dst,tmp) + PipeBarrier` 三步。`MulDoubleAdd` 进一步把双寄存器（>64 列）累加压进单指令。
3. **`LoadDist::DIST_BRC_B32` 硬件广播**：DataCopy 的 load 侧修饰符，把 UB 内一个 4B 标量直接 broadcast 填满整条 256B 寄存器，省一条独立的 BroadCast 指令、省一次 UB 中转。`DIST_UNPACK_B16` 把 B16 直接解包进 fp32 寄存器（省一次显式 Cast 落地），`DIST_PACK_B32` / `DIST_PACK4_B32` 在 store 侧直接 pack 出（int16/int8/int4 还原不经 cast 指令）。

**硬件原语级扩展**（A5 寄存器域独有，A2A3 无对应）：
- `dhistv2` / `chistv2`：单指令完成 256-bin 直方图（计数 / 带前缀和 cumsum），替代 SIMT/scalar 逐元素加。
- `DataCopyGather` / `DataCopyScatter`：用 indexReg 一次把 UB 行优先矩阵的一行/一列重排进 vreg 连续 lane，避免转置整个 UB 块。
- `CumSum<LINEBYLINE>`：硬件前缀和原语（moe dispatch 的 expertTokenNums）。
- SIMT (`__simt_vf__`) 线程级并行 + LAUNCH_BOUND：sort/histogram/scatter/index 拆解这种 scalar 循环变 warp 并行。

### 数学/算法原理

把 softmax / 加权收敛 / 外积 / scale-broadcast / reduce / 直方图 / 索引拆解的数学表达重写为"寄存器内 pointwise + lane 内累加 / 硬件原语"形式：

- softmax 在线合并：`m=new_max(old_max,cur_max); s=old_sum*exp(old_max-m)+cur_sum*exp(cur_max-m); o=o*exp(old_max-m)+cur_o*exp(cur_max-m)` —— 全是逐元素 Max/Sub/Exp/Mul/Add/Div，无跨 lane 归约，天然适配寄存器内 pointwise。
- 加权收敛 `O += exp(lse_i) * go_i`：把 `exp(lse_i)` 用 `DIST_BRC_B32` 广播到 vreg，`go_i` 进另一 vreg，`MulAddDst(vregSum, vregLse, vregGo)` 单指令 lane 内累加，无 UB round-trip。
- 外积 `state += k ⊗ delta`：`delta` 标量用 `DIST_BRC_B32` 广播成 vregDelta，`k` 是 vregK，`MulAddDst(vregStateIn, vregK, vregDelta)` —— 外积被改写成"每行一个广播标量 × 行向量"。
- RMSNorm 大 N 归约：`Σx²` 在寄存器内 cast 到 fp32 用 `ReduceSum<float>`（或二分折叠 `FoldBlockVF` 树形归约把 N 次独立 reduce 降到 log2(N)），规避 fp16 溢 65504。
- 直方图：`hist[expert] += 1` 改写成 `dhistv2(reg, src, mask, bin)` 单指令统计 256 bin，int32→uint8 cast 后入硬件 bin。
- token/block 索引拆解：`idx = token * numHead * kHeadSize + head * kHeadSize + blk` 的整数除法，预计算成 `(magic, shift)` 对，循环内 `UintDiv(idx, magic, shift)` = 一次乘 + 移，替代慢除法。

### 为什么有效

1. **省指令**：MulAddDst 一条抵 Mul+Add 两条；softmax 全寄存器内省全部 PipeBarrier；dhistv2 单指令替代 SIMT 逐元素加（"比纯 SIMT 快一个数量级"）。
2. **省同步**：寄存器内序列化天然有序，无 UB 写读竞争，不需要 PipeBarrier<PIPE_V>。
3. **省 UB 往返**：DIST_BRC_B32 / DIST_UNPACK_B16 / DIST_PACK_B32 把"读标量→广播/解包→pack 写"压成 load/store 侧修饰符，标量只读一次进 reg 不落 UB 中转 buffer。
4. **寄存器复用 + unroll**：同一组 w/weight 寄存器在 si 循环内反复用（weight 每块只 LoadAlign 一次），ILP 让 VF 调度器重叠多条独立 load 的延迟。N4/N6/N8 全展开（mhc/sinkhorn）打满 vreg。
5. **SIMT 并行**：scalar 循环（排序/直方图/scatter）变 warp 并行，配合 LAUNCH_BOUND(2048) 控制线程栈 UB 预留。

## 跨算子呈现（全 manifestations）

| 算子 | 类 | arch | 本算子呈现/变体 | 触发条件 | file:line |
|---|---|---|---|---|---|
| attention_update | attention | A2A3/A5 | INF 替换为 -Inf 保护 reduce_max（全掩码行不污染 max，使 exp_sum≠0、lse_m 有限） | lse 含全掩码行的 +Inf（SP 域某行被全 mask 时 PA 输出 lse=+Inf） | decode_update.h:325-341（CompareScalar EQ POS_INF→Duplicate NEG_INF→Select；A5 ComputeLseMVF 同理全在 reg 内） |
| attention_update | attention | A2A3/A5 | unroll 2 + tail-roll 编译期分支（`if constexpr(hasTailRoll)`，sp 偶数常态/奇数尾部特化） | A5 sp 为偶数（常态）；奇数走 hasTailRoll 模板特化 | attention_update_without_lse_regbase.h:299-305 |
| attention_update | attention | A2A3/A5 | Broadcast Load (DIST_BRC_B32) 替代 BroadCast API（lse-exp 标量广播到 vreg，省一次 UB 中转） | A5 全路径（lse 与 go 加权相乘） | attention_update_without_lse_regbase.h:287 |
| attention_update | attention | A2A3/A5 | MulAddDst 单指令融合乘加（exp_i*go_i 累加到 vregSumRes，替代 Mul+Add+PipeBarrier） | A5 go 加权收敛（ComputeOutVF/ComputeOutputVF 内层） | 未 trace（manifestations 未给 file:line；机制同 attention_update_without_lse_regbase.h:291/297 的 MulAddDst 用法，已旁证） |
| dense_lightning_indexer_kl_loss_grad | attention | A5 | 确定性路径 ProcessDeter（各核写私有 deterRes workspace→二阶段归约） | context->GetDeterministic()==1 | dense_lightning_indexer_kl_loss_grad_tiling_general_regbase.cpp:301 |
| dense_lightning_indexer_kl_loss_grad | attention | A5 | A5 Regbase+SIMT VF 内联（vec1/vec2/deter 全 `__simd_vf__`/`__aicore__` inline） | A5 全路径（regbase_common.h 引 MicroAPI） | vf_process_vec1.h:39（`__simd_vf__ inline ProcessVec1BasicVF`）/ vf_process_vec2.h:29 |
| dense_lightning_indexer_kl_loss_grad | attention | A5 | Post 阶段独立 TPipe + ping/pong cast（双 queue 流水，与主 kernel 解耦内存生命周期） | A5 post.h，REGBASE_POST_BASE=128*128 | dense_lightning_indexer_kl_loss_grad_post.h:78-114（ping/pong 双 queue 交替 Cast+DataCopy） |
| dense_lightning_indexer_kl_loss_grad | attention | A5 | DoCastTiling 均分 cast 工作量到 aivNum（softmaxOut/dw/dq 预初始化与后处理均匀分摊到 16 vec 核） | context->SetScheduleMode(1) | dense_lightning_indexer_kl_loss_grad_tiling_general_regbase.cpp:816（usedCoreNum==0→GRAPH_FAILED）/ 882（SetScheduleMode(1)） |
| dense_lightning_indexer_softmax_lse | attention | A5 | A5 SIMD_VF Regbase 微码（DoScaleVF: Cast+LoadAlign DIST_BRC_B16/B32+Mul+Add+StoreAlign+LocalMemBar；DoReduceSumBlockVF: ExpSub+Add） | AIV 向量 scale+累加（W⊙S 累加 outerG 块）与 reduce-sum block（exp-sub-max + add prev） | vector_vf.h:32-96（已 trace：A5 用 `__simd_vf__` 微码；A2A3 退化用 Brcb+逐行 Mul+Add `do_scale`） |
| flash_attention_score_grad | attention | A2A3/A5 | A5 presfmg 融合 dS 子步（enablePreSfmg 把 SFMG pre 步融进独立 kernel，与 cube 主算并行） | FP16/BF16 且 D>64（`dTemplateType > 64` 编译期判定）；FP32 不走 | flash_attention_score_grad_entry_regbase.h:46（enablePreSfmg 门控 + `dTemplateType > 64`）/ 91（Post 仅 `ORIG_DTYPE_QUERY != DT_FLOAT`） |
| fused_causal_conv1d | attention | A2A3 | vector 函数 ILP 展开（no_state_double_tail vf 4 路并行输出寄存器） | no_state_double_tail vf | 未 trace（manifestations 未给 file:line；K=3 下 4 路是经验上限，dim 小走 single_tail） |
| lightning_indexer_v2 | attention | A2A3/A5 | A5 MicroAPI + 直方图 TopK（替代 A2A3 Bitonic Sort）：MulWeightAndReduceSum 用 RegTensor+Gather+Relu+MulAddDst 单遍 G 维 reduce；FloatX2ToSortableKey 出可排序 key；vf_topk_gather.h 用 4 段 8-bit 直方图 LiTopKVF 取 TopK | A5 only | service_vector.cpp:360-396（A2A3 Sort/MrgSort/MrgBasicBlock 对照）/ vector1.h:74（MulWeightAndReduceSum） |
| masked_causal_conv1d | attention | A2A3/A5 | UB<50% 时自适应扩张 ubFactorH（hUb=ubFactorH，减 H 维 loop + 提 VF 内 numHReg） | H 大但 S*B 小（tiling Situation A: UB<50%） | 未 trace（manifestations 未给 file:line；扩张过头会挤掉 ioQueue → DMA 吞吐下降） |
| masked_causal_conv1d | attention | A2A3/A5 | s×2 unroll VF + 奇偶分派（NoTail/WithTail，VF 内零 runtime branch，每 si 迭代发 6 个独立 LoadAlign） | 每次 VF 处理 2 行 | 未 trace（分派在 `__aicore__ CallMaskedConv1dVF:256` 做） |
| masked_causal_conv1d_backward | attention | A5 | VF 两行一拍展开（`si+=2, r0/r1`，Mul+MulAddDst 链复用同一组 w 寄存器，W 固定 3） | gradX 每个输出行需 3 个乘加 | compute.h:61-130（si 循环一次出 2 行 gradX + 6 个 gradWeight 乘积）/ 283-288（`(sLen & 1U)` 分发 NoTail/WithTail 防漏最后一行） |
| quant_compressor | attention | A5 | A5 SIMD/MicroAPI + Coff×D 特化（vf_dequant/vf_softmax/vf_mul/vf_add 全 `__simd_vf__`，按 Coff(1/2)×headDim(128/256/512) 编译期特化 8 变体） | always（vec 路径） | 未 trace（manifestations 未给 file:line；headDim 非 {128,256,512} 落 BaseImpl 单寄存器，性能下降） |
| quant_lightning_indexer | attention | A2A3/A5 | Vec1 用 Regbase MicroAPI MulAddDst 把 reduce+relu 合进单条指令（weight*QK 累加，gSize 全在 reg 内 reduce） | Vec1 arch35（整支 score 写 scoreGm） | 未 trace（manifestations 未给 file:line；退回 AscendC 高层 Mul+Add 会多一倍 V 指令且失去 lane 内累加） |
| recurrent_gated_delta_rule | attention | A2A3/A5 | arch35 手写 `__simd_vf__` VecMulMatVF/OuterAddVF（RegTensor，充分利用 256B vector_reg_width） | A5 (arch35) 平台 | vf_vec_mul_mat.h（VecMulMatVFImpl）/ vf_outer_add.h（OuterAddVFImpl） |
| recurrent_gated_delta_rule | attention | A2A3/A5 | arch35 外积 broadcast 用 LoadDist::DIST_BRC_B32 硬件广播（load 侧 broadcast 替代独立 Broadcast 指令） | A5 outer 积（OuterAddVFImpl） | vf_outer_add.h:38-39/55-56（LoadAlign DIST_BRC_B32 注释"首元素 broadcast 到整个寄存器"） |
| recurrent_gated_delta_rule | attention | A2A3/A5 | arch35 VecMulMat 寄存器按 64-elem 分块（floatRepSize=64）+ tailMask | A5 Dk 非 64 整数倍时 | vf_vec_mul_mat.h:32-33（tailMask=UpdateMask(dTail)）/ 54-60（dTail>0 尾块用 tailMask） |
| ring_attention_update | attention | A5 | prev/cur 双输入共用 UB/寄存器 + 共享 flagid（输入缓冲减半，同一 flagid 完成双输入搬入→计算→搬出） | 全分支 | ring_attention_update.h:159-168 / arch35/*_sbh.h:170-179 / tiling.cpp:412-413（softmaxEleSize/attnEleSize 公式已含此设计） |
| ring_attention_update | attention | A2A3/A5 | MicroAPI 寄存器就地计算 softmax（vreg0..v11 + outreg 全 reg 内 Max/Sub/Exp/Mul/Add/Div）+ BRC 广播 scale | A5 全路径 | ring_attention_update_regbase_common.h:55-129（SoftmaxCompute）/ 157-158（scale 用 DIST_BRC_B32 广播到 attn 每行）/ common.h:71-127 |
| scatter_pa_kv_cache | attention | A2A3/A5 | A5 Regbase MicroAPI `__simd_vf__` CastToOrigin（int8/16 还原，DIST_PACK_B32/DIST_PACK4_B32 直接 pack store，不经 cast 指令） | arch35 rope_fully_load，仅 int8/16 | scatter_pa_kv_cache_rope_fully_load.h:37-54（CastToOriginFullyVf，int16→DIST_PACK_B32 / int8/int4→DIST_PACK4_B32） |
| scatter_pa_kv_cache_with_k_scale | attention | A2A3 | 整数除法转 magic-number 乘移（GetUintDivMagicAndShift + Simt::UintDiv，把 numHead*kHeadSize/kHeadSize/blockSize 除数预计算成 magic+shift 对传入 VF） | 所有 VF 主循环（simt.h:68-69/100-101/130-131/157-158） | simt.h:182-184（Launch helper 算魔数）/ simt.h:68-69（循环内 UintDiv(idx,magic,shift) 替代慢除法） |
| scatter_pa_kv_cache_with_k_scale | attention | A2A3 | 泛化拆分 K-V 为两个独立 VF（ScatterKvKeyVf + ScatterKvValueVf，各自 count 与 vHeadSize 魔数） | schMode == GENERALIZED（kHeadSize != vHeadSize） | scatter_pa_kv_cache_with_k_scale_simt.h:292-303（cK=nT*nH*kH / cV=nT*nH*vH 分别 LaunchKeyVf/LaunchValueVf） |
| sparse_flash_attention | attention | A2A3 | V_TEMPLATE sparse-KV gather + GM merge（稀疏访存聚合为连续 buffer 供 cube 直消） | sparseBlockSize<=4（V_TEMPLATE, arch22）；arch35 因 regbase 与 v-template 不兼容始终 C_TEMPLATE | 未 trace（manifestations 未给 file:line；sparseBlockSize>4 回退 C_TEMPLATE） |
| sparse_flash_attention | attention | A2A3/A5 | A5 Regbase vf_flashupdate + 无 BRC softmax（自定义 vf 算子融合 softmax-flash-update，SoftmaxConfig WITHOUT_BRC，适配 regbase NZ 数据流） | arch35 vector ProcessVec1 | sparse_flash_attention_service_vector_mla.h:30-31（include vf_flashupdate_new.h）/ common.h:25（SoftmaxConfig WITHOUT_BRC） |
| sparse_flash_attention_grad | attention | A2A3 | FP32 中间(workspace) + Post 阶段 Cast 回 dtype（fp32 累加精度，Post 复用 castUsedCoreNum 全核并行） | ORIG_DTYPE_QUERY != DT_FLOAT（bf16/fp16） | flash_attention_score_grad_entry_regbase.h:56（else 分支无 Post）/ 91（门控） |
| sparse_flash_mla_grad | attention | A5 | A5 Pre/Post 三 TPipe 分阶段 + workspace 预清零（pipeIn 预清 dq/dk/dv/dsink/softmax_l1 → SyncAll → pipeBase cube+vec → pipePost cast） | A5 regbase | sparse_flash_mla_grad_entry_regbase.h:34-73（预清零保证 cube AtomicAdd 起点=0） |
| sparse_flash_mla_grad | attention | A2A3/A5 | MLA 特化 n2=1 + GQA group 维当 M（tiling 强制 n2=1, n1=g*n2<=128，cube singleM=curS1g=s1Basic*G 把 group 维并入 cube M 提高立方体利用率） | always（n1>128 或 n2!=1 直接 reject） | sparse_flash_mla_grad_tiling_general.cpp:489-492（`n2 != 1 || n1 > 128`→GRAPH_FAILED）/ bs1_regbase.cpp:941（`n2 != 1 && (n1 != 128 || n1 != 64)`）/ cube1.h:30（`mmParam.singleM = runInfo.curS1g`）/ smlag_basic.h:381（`curS1g = curLoopS1Basic * dimG`） |
| stem_oam_prep_paged_kv | attention | A2A3/A5 | Regbase/SIMD 范式（MicroAPI RegTensor，高吞吐向量计算，FP8 unpack + reduce 在寄存器内完成） | All shapes; A5/Regbase 静态选择 | 未 trace（manifestations 未给 file:line；本算子是 A5-only） |
| stem_oam_prep_paged_kv | attention | A2A3/A5 | FP8 native unpack + 寄存器内 cast（免中间缓冲，FP8→FP32 在 vector 单元直接算） | FP8 输入（全算子） | 未 trace |
| stem_oam_prep_varlen_q | attention | A5 | A5 Regbase/SIMT MicroAPI(VF_CALL) + LoadDist::DIST_BRC_B32（MulsOnAllRows 广播 scale 标量到整行 D，WeightedBinaryReduceFull 走 `__simd_vf__`+RegTensor/MaskReg/DataCopy(reg)） | A5 全路径（D=128 恒定 vlIter 固定） | 未 trace（manifestations 未给 file:line；scale broadcast load 一次填满 reg 行） |
| matmul_allto_all | mc2 | A2A3 | Catlass 模板 L1/L0 双 TileShape 选择（m0==128 选 L1<128,256,256>/L0<128,256,64>；否则 <256,128,256>/<256,128,64>；量化用 <128,256,512> 更大 K 提升 cube 占用） | A2(910B) CatlassMatmul/QuantCatlassMatmul | matmul_allto_all.h:187-229（m0==128 分支）/ :302-392 |
| moe_distribute_combine_v3 | mc2 | A5/A2A3 | A5 fused INT8 反量化+加权和（quantInst.DeQuantProcess 内联完成反量化+expert_scale 加权和；对比 A3 受 `#if !defined(__NPU_ARCH__)||(__NPU_ARCH__!=3510)` 保护在外层再 Cast+Muls+Add） | A5 + INT8/MXFP8 量化（QuantMode>UNQUANT） | moe_distribute_combine_v3_quant.h:381（DeQuantProcess）/ v2.h:1150-1163（A3 外层加权对照）/ v2.h:1152 |
| moe_distribute_dispatch_v3 | mc2 | A5 | CumSum 硬件原语做 expertTokenNums 前缀和（SetExpertPrefixSumA5 用 `CumSum<LINEBYLINE>` 替代标量循环） | A5 且 epWorldSize>=8（useCumSum） | v2.h:1493（SetExpertPrefixSumA5）/ v2.h:1499-1510（<8 退标量循环）/ v2.h:1518（CumSum<LINEBYLINE>） |
| moe_distribute_dispatch_v3 | mc2 | A5 | 饱和模式 SetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL>(0)（防量化溢出）+ MX/perGroup 提前 Duplicate 填 QUANT_PADDING_VALUE=0 防脏数据 | A5 MX/fp8/fp4 量化路径 | v2.h:316（Init 进饱和模式）/ _apt.cpp:137（Process 后恢复）/ v2.h:614（Duplicate 填 0） |
| moe_finalize_routing_v2 | moe | A5 | scale 广播进 reg（DIST_BRC_B16/B32，DataCopy DIST_BRC 把 scale 标量广播到全 reg，省 Duplicate 开销） | arch35 LoadInputDataWithBrc | base.h:280-281 |
| moe_finalize_routing_v2_grad | moe | A5 | main+fold 双段同时算（OverLapPartProcess，foldFactor=mainFactor/2，把一段 gradY 的 main 部分和 fold 部分（隔 mainBlockNum 远）同时拷进同一 UB 前/后，一次 VfCalGradScale 同时 reduce 两段） | arch35 regbase cut_h，foldBlockNum>0 的折叠段 | regbase_cut_h.h:222-283（双段 reduce）/ :286-482（foldTailBlockNum/foldTailLen 边界 TailBlockNumOne/TwoProcess） |
| moe_finalize_routing_v2_grad | moe | A5 | IsBiasExist 模板 bool 编译期特化（bias 存在性编进模板参数<bool>，省 bias buffer InitBuffer/省 bias Add 指令/省 bias DataCopy，`if constexpr IsBiasExist`） | arch35 regbase path（20011/20021,20012/20022） | regbase_not_cut_h.h:141 |
| moe_finalize_routing_v2_grad | moe | A5 | ascend950 编译 `-cce-aicore-dcci-before-kernel-end=false`（regbase/MicroAPI path 保证 kernel end 前 DC CI 不提前刷，避免寄存器生命周期被截断） | ascend950 build | CMakeLists.txt:16-24 / tiling.cpp:26-31（ascend910b path 用默认） |
| moe_init_routing | moe | A5 | SIMT 反索引 + LAUNCH_BOUND(2048)（arch35 regbase/david） | __NPU_ARCH__==3510 | apt.cpp:71-81 / simt_op.h:60（coreRows<2048 时 threadNum=coreRows，SIMT 启动开销可能不抵收益） |
| moe_init_routing | moe | A5 | mrgSortListMaxElement 翻倍（david(950) 单次排序容量 1024→2048，配合更大 UB 248KB 提升单轮归并吞吐） | regbase SocVersion | tiling.cpp:128-130 |
| moe_init_routing_quant_v2 | moe (MoE Routing) | A5 | RegBase 微码直方图 dhistv2/chistv2（硬件单条统计 256 bin，替代 SIMT 逐元素加；Cast int32→uint8 后 CHist(cumsum)/DHist(count)；配合 ExpertTokenOutSimt Process<false> 跳过 SIMT hist） | A5 且 expertNum<=256（histWithRegBase） | expert_token_out_regbase.h:120-134（DHist: dhistv2(dst0,src,mask,Bin_N0); CHist: chistv2 同理）—— **已 trace**：moe/moe_init_routing_v2/op_kernel/arch35/moe_v2_expert_token_out_regbase.h:117-198 |
| moe_init_routing_quant_v2 | moe (MoE Routing) | A5 | SetAtomicAdd 并行直方图累加（多核各自算完 hist 后 SetAtomicAdd<int32> 并发写同一 expertTokens GM，省 reduce kernel） | ExpertTokenOutRegBase CopyOutExpertTokens | expert_token_out_regbase.h:220-226 |
| moe_init_routing_v2 | moe (MoE routing) | A5/A2A3 | A5 RegBase dhistv2/chistv2 硬件直方图替代 scalar 循环（drop_pad 用 chistv2 带 cumsum，dropless 用 dhistv2 纯计数，由模板 bool cumsum 分派） | A5(arch35) + expertNum<=256 + 需要专家 token 统计（expertTokensCountOrCumsumFlag>0 或 expertTokensBeforeCapacityFlag） | moe_v2_expert_token_out_regbase.h:117-198（CalcHistVF<cumsum>，Cast int32→uint8 → DHist/CHist → Cast uint16→uint32 → Interleave → Add 累加）—— **已 trace**；common.h:42（MAX_EXPERT_NUM=5120 tiling 验证，hist 路径只接 256）/ moe_v2_expert_token_out.h:154-184（A2A3 scalar GetValue/SetValue 逐元素对照）/ moe_v2_regbase.h:158-162 |
| moe_init_routing_v2 | moe (MoE routing) | A5 | A5 ScatterOutBatchRow 批量散写（scatterMode=1，利用 dst_to_src 索引批量 DataCopyPad 写出，一次 blockCount=validOutPosRowsNum 整块搬出） | A5 + cols 对齐32B + k<=6 + dropPadMode!=1 + ubRows>=2 | moe_v2_scatter_out_batch_row.h:122-126（整块搬出）/ tiling.cpp:924-925 |
| moe_init_routing_v2_grad | moe | A5 | SequenceReduceSum 4路H×4路K 双展开（VL_F32=64，UNROLL_COEF=4 → 每次 256 float/4 个 RegTensor；16 个 RegTensor 并行 x0_0..x3_3 打满 VReg；K 维 4 路加树减指令数；尾部 UpdateMask 处理非对齐 H） | arch35 三模板全用（base.h:204-377） | base.h:204-377 / base.h:336-374（尾部 UpdateMask） |
| moe_init_routing_v2_grad | moe | A5 | dtype 内联 constexpr cast（FP16/BF16 用 DIST_UNPACK_B16 加载 + Cast<float> castTraitB162B32，输出反向；零额外 buffer 占用，cast 与 load/store 融合进 V 指令流） | FP16/BF16 输入（LoadOneTensorForDtypeT） | base.h:124-139 |
| moe_re_routing | moe | A5 | FP8/HIF8/FP4 复用 int8_t 模板路径（本算子纯数据搬运无类型感知计算，1-byte packed 数据统一走 int8_t 模板避免模板膨胀；tilingData scaleSize×4 补偿 FLOAT32 scale 的 4 字节，TilingKey 复用 *0200） | regbase 侧 FP8_E5M2/FP8_E4M3FN/HIFLOAT8/FP4_E2M1/FP4_E1M2 tokens | apt.cpp:56-65/70-72/81/87-96/101-103/112 / r_tiling.cpp:77-82,113-119 / re_tiling.cpp:77-82,119-122 |
| moe_re_routing | moe | A5 | DataCopyPad 非对齐搬运（关闭 pad，支持任意 blockLen 字节级搬运；residual tail 行用 DataCopyExtParams(1, rows*tokenSize*sizeof(T),0,0,0)） | 所有 CopyIn/CopyOut | r_regbase.h:240-242 / 276-278 |
| moe_token_permute_with_routing_map | MoE | A5 | A5 UB 给 SIMT 预留 40KB（DoOpTiling aicoreParams_.ubSize -= SIMT_UB_SIZE_BYTE(40960)，把 SIMT 线程栈区从 sortLoopMaxElement 计算的 UB 中扣除，避免 SIMT gather 与 sort UB 分配冲突） | A5 regBase 全分支 | DoOpTiling:660（manifestations 未给文件名，未本地 trace；同机制见 moe_init_routing_quant_v2 tiling_base.cpp:101 一刀切扣 40KB） |
| dual_level_quant_batch_matmul | nn-matmul (二级量化 mxfp4 GEMM, CV-fusion 1C2V) | A5 | MicroAPI MulAdd/MulDoubleAdd BRC_B32 广播 + 内联 Cast（nL0Size<=64 用 MulAdd 单寄存器, >64 用 MulDoubleAdd 双寄存器；x1Level0Scale 用 DIST_BRC_B32 一行 scale 乘多行 C；非 fp32 输出内联 Cast<B16> + StoreAlign DIST_PACK_B32 直接写 B16 packed） | 恒适用（level0 反量化在 AIV） | vec_compute.h:307-322（MulAdd/MulDoubleAdd 按 SINGLE_REG_PROCESS_SIZE=64 分治）/ vf.h:108（Cast<B16>）/ vf.h:114-119（yType=fp32 走 else 分支不 cast）/ vf.h:89（DIST_BRC_B32） |
| fused_quant_mat_mul | nn-matmul (fused quant matmul + epilogue activation) | A5 | MicroAPI (Regbase) half→float→half 计算 Swish/Mul（half 直接 Exp/Div 精度差，先 Cast half→float(RegTensor<float>) 做 Exp/Mul/Div 再 Cast 回 half，用 VECTOR_REG_WIDTH 向量化；castTraitHalf2Float CAST_RINT + castTraitFloat2Half NO_SAT） | arch35 swiglu SwishCompute/MulCompute/MulQuantCompute | swiglu.h:196（已 trace：arch35 swiglu 用 RegTensor<float> 全 reg 内 Swish；CANN 自带 swiglu.h 非算子源码，算子源 swiglu.h 未本地 trace 路径，机制已 manifestations 给定） |
| mat_mul_v3 (MatMulV3) | nn-matmul (GEMM/Cube-dense) | A5 | API 层级升级（Blaze TENSOR vs Act BASIC）：Blaze 高阶 layout API + CUTLASS 式 kernel/block/tile，性能与可维护性更优 | A5 且 isMatmul 且 !isAvoidTensorApi 且 devkit≥9.0（IS_BLAZE） | aswt_tiling.cpp:327（DAV_RESV 强制 BASIC）/ mat_mul_v3.cpp:160-166（IS_BLAZE=false 时 TENSOR 分支 fallback 到 ActKernel） |
| mhc_post | mhc | A5 | fp32 中间累加 + CAST_RINT 回写（bf16/fp16 输入全程 Cast 到 fp32 在 VECCALC TBuf 做 Muls/Axpy/MulAddDst，最后 CAST_RINT 写回） | bf16/fp16 输入 | mhc_post.h:180-194 / regbase.h:187 |
| mhc_post | mhc | A5 | A5 Regbase MicroAPI 全展开 n==4 特化 DoMulAndAdd_N4（4 套 xReg0-3/hResReg0-3 预加载，单 repeat 内 4 次 MulAddDst 无分支；DataCopy<float,DIST_BRC_B32> 寄存器广播 hPost/hRes 标量省 scalar broadcast） | arch35 regbase 分支，n==4 时 dispatch | regbase.h:128-129（dispatch）/ regbase.h:133-182（通用 DoMulAndAdd）/ regbase.h:256-260（N4 全展开） |
| mhc_post | mhc | A2A3/A5 | 标量 GM GetValue 读 hRes/hPost（arch22/arch35-base Membase 路径，n=4 时仅 4+16=20 次标量读）—— 这是 **regbase 优化的核心动机**：Membase 高 dInner 时 GetValue 慢路径暴露，Regbase 改用 CopyInHRes/CopyInHPost 一次搬 UB 再 DataCopy BRC_B32 寄存器广播解决 | Membase 路径 ComputeCopyOut/ComputeCopyOutAllX | mhc_post.h:185/190/221/224（hPostGm_/hResGm_ GetValue）/ regbase.h:161/176（CopyInHRes/CopyInHPost + DataCopy BRC_B32） |
| mhc_post_backward | mhc | A5 | Regbase MicroAPI 算核心 Vector 梯度（ComputeGradHOutTile/ComputeGradXTile：LoadAlign<DIST_BRC_B32> 把标量 hPost[i]/hRes[i*n+j] 硬件广播到整拍省一条显式 Broadcast；ntimes=n_ 内层全展开；Cast+StoreAlign<DIST_PACK_B32> 直接下放 bf16/fp16 写 UB；castB32ToB16 RoundMode=CAST_RINT） | arch35 AIV 侧 grad_h_out 与 grad_x 逐元素乘加归约 | kernel.h:495（LoadAlign DIST_BRC_B32）/ kernel.h:65（castB32ToB16=CAST_RINT 规避 AC-011） |
| mhc_pre | mhc (Matmul-Hidden-Cascade preprocessing head) | A2A3/A5 | N-axis reduction full unroll per N value（PROCESS_HIN_IDX macro + N4/N6/N8 funcs；hIn_d = sum_i hPre_i*x_{i,d} unrolled for n in {4,6,8}；LoadAlign+Cast+Muls+Add per channel, single StoreAlign cast back to bf16；minimal instruction count, no loop overhead, register-resident accumulators） | AIV1ProcessHIn | kernel_base.h:485-643 / kernel_base.h:618-625（N8 path 8 hPreValue scalar GetValue() loads，已 hoist 出 dLoop） |
| mhc_pre_backward | mhc (反向梯度, 1C2V) | A5 | MicroAPI Gather 广播 hPre（省 Brcb）：VFDoV2HInMulHPre 把 hPre[1 个标量] 广播到 [copySizeND] 供 hIn 相乘，用 Duplicate(indexReg)+Gather 替代 Brcb 指令 | VFDoV2HInMulHPre | kernel.h:1141-1158 |
| mhc_pre_sinkhorn | mhc (fused RmsNorm+Matmul+Sinkhorn, CV-fused) | A5/A2A3 | Binary-search UB tile sizing（O(log) instead of arch22's O(d) linear scan to find max rowFactor/dFactor fitting UB；finds larger tiles -> better UB utilization） | arch35 CalcRegbaseCommonTiling | tiling_arch35.cpp:158-215（FindMaxRowFactor/FindFirstDFactorDivisor）/ :116（CalcUbBufferSize） |
| mhc_pre_sinkhorn | mhc | A2A3 | Hand-rolled SigmoidPerf（Muls -1 → Exp → Adds 1 → Div，避免 native Sigmoid 指令延迟，>1-block columns 用显式 repeat-stride tiling） | arch22 base.h:484（A5 用 MicroAPI VFSigmoid base_arch35.h:135 替代） | base.h:484 / base_arch35.h:135 |
| mhc_sinkhorn | mhc (Sinkhorn-Knopp 双随机矩阵投影; A5 纯 Vector) | A5 | A5 Regbase 全寄存器化（MicroAPI RegTensor，CalcSoftmax/CalcColNorm/CalcRowNorm/ScatterOutFromNorm 全用 `__VEC_SCOPE__`+MicroAPI 寄存器指令；softmax/exp/div/reduce 全在寄存器内完成） | 本算子全程（arch35 独占） | 未 trace（manifestations trace_refs 空；shape 极小 T=1,n=4 时寄存器化开销 vs 数据量不划算，但本算子无小 shape 旁路固定走 Regbase） |
| mhc_sinkhorn_backward | mhc | A2A3/A5 | DataCopyGather/DataCopyScatter 寄存器内行列重排（用 indexReg 索引一次 Gather 把一行/一列的 n 元素重排进 VReg 连续 lane，算完 Scatter 写回原位，避免转置整个 UB 块） | 需要按列(dim=-2)或按行(dim=-1)对 n×n 矩阵做归约，但矩阵在 UB 是行优先连续存放 | simd.h:182-194（Col）/ :235-248（Row）/ :293-305（Softmax） |
| mhc_sinkhorn_backward | mhc | A2A3/A5 | CreateGatherIndex 寄存器内算索引（Arange+Div+Mul+Sub 在寄存器内生成 64 元素索引，每核 Init 时算一次全程复用，无需 host 下发索引表省 GM 带宽） | 固定 n=4/6/8，gather 索引模式固定（每 8 一组跨步 n·n） | simd.h:482-527 |
| mhc_sinkhorn_backward | mhc | A2A3/A5 | 静态位掩码 + UpdateMask 动态 dataLen（MASK_4/6/8 一次 Duplicate 进 maskBuffer，每轮 UpdateMask(dataLen=perT·align_n) 再 And maskReg，单条指令屏蔽所有向量运算的 padding lane） | n=4/6 < 8（VReg/块=8），需屏蔽 padding 元素 | simd.h:29-31（MASK_4/6/8）/ :177-178（UpdateMask+And） |
| apply_rotary_pos_emb | posembedding (RoPE 融合) | A5/A2A3 | Regbase MicroAPI 寄存器内旋转（q 前后两半 + cos/sin 前后两半全部 Load 进寄存器，Mul/Sub/Add 全在寄存器内完成无中间 UB store，消除 UB 读写往返） | arch35 (950) 全部分支，vector_reg_width=256，用 MicroAPI::RegTensor<float> + LoadTwoTensorForDtypeT/StoreOneTensorForDtypeT | apply_rotary_pos_emb_common.h:82-123（HalfAlignVF，3 个 LoadTwoTensorForDtypeT 加载 q/sin/cos 前后两半 → Mul/Sub/Add 全 reg 内 → StoreOneTensorForDtypeT）—— **已 trace**：ops-transformer_AI/posembedding/apply_rotary_pos_emb/op_kernel/arch35/；common.h:76（repeatTimes=CeilDiv(halfD, VL_FLOAT32_SIZE=64)）/ base_arch35.cpp:152（D>1024 IsCapable 拒绝） |
| apply_rotary_pos_emb | posembedding | A5/A2A3 | BF16 cast 到 float 计算（arch22 SMALL ComputeBF16:178/AB_CAST CTotaryBF16:250 先 Cast→float 算完 Cast 回；arch35 MicroAPI RegTensor<float> 统一用 float reg，LoadTwoTensorForDtypeT<T> 内部按 T 加载但计算 float） | BF16 输入 | common.h:84-90（LoadTwoTensorForDtypeT<T>）/ tiling.cpp:337（BF16 强制 AB_CAST 无 mte3 聚合） |
| kv_rms_norm_rope_cache | posembedding (KV-cache 写回类) | A5 | 二分折叠归约（Recompute 树形 ReduceSum：把 N=ubFactorDvLoopCountCeil 次独立 ReduceSum 降到 basicBlockLoop=FindNearestPower2(N) 次，用 FoldBlockVF 把右半块 x² 加到左半块再归约，UpdateCache 树形合并中间和） | arch35 Recompute 分支(20000)，Dv 大于单 ubFactor 须切片归约 | recompute.h:325-344（Dv<=ubFactor 走单块直归约，折叠无意义且多一次 FoldBlockVF Add 开销） |
| qkv_rms_norm_rope_cache_with_k_scale | posembedding (QKV-RMSNorm-RoPE-Quant-Cache fused) | A5 | DynamicQuant NTD/TND 双 VF 实现（地址公式不共享）：QDynamicQuantD128NtdVfImpl vs TndVfImpl 是两个独立 `__simd_vf__`，loop 次序（token-major vs head-major）和 store 地址公式不同；NTD 不能复用 TND 地址公式（NTD 从 padded cube buffer 写紧凑连续 head-major，复用会 store 重叠） | Q 输出 layout_q_out 有 NTD/TND 两档 | vec.h:383-394（注释明说 NTD 不能复用 TND 地址公式）/ vf.h:246（NtdVfImpl）/ vf.h:286（TndVfImpl） |
| rotary_position_embedding_grad | posembedding | A5 | Regbase 寄存器化（数据驻留 reg，Mul/Add/Sub 全 reg 间不回 UB，D 维循环内反复复用 cos/sin reg；FP16/BF16 经 LoadTwoTensorForDtypeT 自动提到 float reg 算） | arch35 A5 所有 DxTilingKey 分支 | common.h:296-355（BatchHalfGradAlignVF） |
| ai_infra_kv_quant_sparse_flash_attention | omni-attention | A5 | vec 核预算 PA 物理地址 IS_VEC_S2PHYADDR（vector 核用 `__simd_vf__` 并行把 sparse_indices 经 block_table 翻译成物理地址写到 workspace，cube 侧直接顺序读，避免 cube 随机查 block_table） | A5 + PA_BSND + 非 FD + blockSize 是 2 的幂 + sparseBlockCount>=128 + UB 预算<=248KB | service_vector_mla.h:1207（GetKVPhyAddr）/ tiling.cpp:482-508（CalcVecS2PhyAddrFlag）/ tiling.cpp:486-491（sparseBlockCount<128 或 blockSize 非 2 的幂时不启用；FD 时不用） |
| ai_infra_recurrent_gated_delta_rule | attention (线性注意力/Recurrent RNN) | A2A3 | MatVecMul REPEAT_LENTH=64/MAX_REPEAT_TIME=255 双 tile（把 Dv×Dk matrix-vec 拆 i+=64 内层 mask × j+=255 repeatTime 的 Vector 块，stride=alignK_/8） | MatVecMul 拆 Dv×Dk | recurrent_gated_delta_rule.h:235-252（未本地 trace；64=256Byte/float，255=A2A3 Vector repeat 上界） |
| ai_infra_kv_rms_norm_rope_cache | PoseEmbedding (RMSNorm+RoPE+KV-cache write fused) | A5 | Regbase B16 直接 UNPACK 到 fp32 寄存器（DataCopy<half,DIST_UNPACK_B16> 把 B16 数据直接解包进 RegTensor<float>，省一次显式 Cast 到 fp32 的中间 UB 落地，reduce 路径全程 fp32 寄存器） | A5 arch35 全路径 | regbase_base.h:227-236（LoadTensorForDtypeT）—— **未本地 trace**（omni repo），manifestations 给定 |
| ai_infra_kv_rms_norm_rope_cache | PoseEmbedding | A5 | 量化 cast 显式 RoundMode 表（按 dst dtype 编译期选 CAST_RINT/CAST_ROUND/CAST_TRUNC，规避 bf16 必须显式 round 的坑 AC-011） | A5 量化输出 int8/fp8 | regbase_base.h:31-59（constexpr RoundMode 表）—— **未本地 trace**（omni repo） |

## shape 驱动选择

### A5 全路径静态选择（非 shape 触发）
本簇绝大多数变体是 **arch35 全路径静态选择**——只要编译目标 = A5（arch35），就走 Regbase/MicroAPI 路径，不依赖运行时 shape 判定。触发条件是 `vector_reg_width=256`（A5 ini 真值）这一硬件常量，不是 shape 阈值。

### 形状相关的阈值（带依据）

| 阈值 | 含义 | 依据 |
|---|---|---|
| `D > 64` | FAG presfmg 融合 dS 子步触发 | flash_attention_score_grad_entry_regbase.h:46 编译期 `dTemplateType > 64`。64 = 单条 vreg 的 fp32 元素数（256B/4B），D≤64 时一个寄存器装得下无需 pre 融合 |
| `sp 偶数/奇数` | attention_update unroll 2 vs tail-roll 分支 | attention_update_without_lse_regbase.h:299-305 `if constexpr(hasTailRoll)` |
| `Dk % 64 == 0` | recurrent VecMulMat 走全 fullMask vs tailMask | vf_vec_mul_mat.h:32-60。64 = floatRepSize |
| `sLen % 2 == 0` | masked_causal_conv1d_backward NoTail vs WithTail | compute.h:283-288 `(sLen & 1U)` |
| `n2 == 1 && n1 <= 128` | MLA 特化（GQA group 维当 M） | tiling_general.cpp:489-492 / bs1_regbase.cpp:941 |
| `kHeadSize != vHeadSize` | scatter_pa_kv K-V 拆双 VF | simt.h:292-303 |
| `blockSize <= 128*128` | dense_lightning Post ping/pong 是否双有效 | post.h:78-114，REGBASE_POST_BASE=128*128 |
| `sparseBlockSize <= 4` | sparse_flash_attention V_TEMPLATE vs C_TEMPLATE | arch22 tiling；arch35 因 regbase 与 v-template 不兼容始终 C_TEMPLATE |
| `expertNum <= 256` | moe_init_routing_v2 dhistv2 硬件直方图 vs SIMT scalar | moe_v2_expert_token_out_regbase.h:117-198（**已 trace**：256 = dhistv2 reg 容量上限，单指令 256 bin）；>256 退 Simt/generic scalar |
| `nL0Size <= 64` (SINGLE_REG_PROCESS_SIZE) | dual_level_quant MulAdd 单寄存器 vs MulDoubleAdd 双寄存器 | vec_compute.h:307-322。64 = 一条 vreg fp32 lane 数 |
| `n == 4` | mhc_post DoMulAndAdd_N4 全展开 vs 通用 | regbase.h:128-129 dispatch |
| `n in {4,6,8}` | mhc_pre / mhc_sinkhorn_backward N-axis full unroll / gather index 硬编码 | kernel_base.h:485-643 / simd.h:482-527。8 = VReg/块 lane 数 |
| `epWorldSize >= 8` | moe_dispatch CumSum 硬件原语 vs 标量循环 | v2.h:1493。<8 setup 开销大于标量循环故 fallback |
| `sparseBlockCount >= 128 && blockSize 是 2 的幂` | ai_infra_kv_quant_sparse_flash_attention vecS2PhyAddr 启用 | tiling.cpp:486-491 |
| `coreRows >= 2048` | moe_init_routing SIMT LAUNCH_BOUND 满线程 vs threadNum=coreRows | simt_op.h:60 |
| `cols 对齐32B && k<=6 && ubRows>=2` | moe_init_routing_v2 ScatterOutBatchRow 整块搬出 vs 逐行 | tiling.cpp:924-925（SCATTER_MODE_MAX_K=6） |
| `headDim in {128,256,512}` | quant_compressor Coff×D 特化 8 变体 vs BaseImpl 单寄存器 | 未 trace；非该集合落 BaseImpl 性能下降 |

### 为什么是这些阈值
64 / 128 / 256 / 8 这几个数字反复出现，根因都是 **A5 单条向量寄存器宽度 256B**（ini `vector_reg_width=256`）+ **直方图 bin 容量 256** + **VReg/块 lane 数 8**：
- fp32（4B）：64 元素/条 → `D>64` / `Dk%64` / `floatRepSize=64` / `SINGLE_REG_PROCESS_SIZE=64` / `VL_FLOAT32_SIZE=64`
- fp16/bf16（2B）：128 元素/条 → `REGBASE_POST_BASE=128*128`
- 直方图 bin：256 → `expertNum<=256`
- gather/scatter lane：8 → `n in {4,6,8}` / `MASK_4/6/8`

## 实现变体对比

### A2A3 vs A5（本质区别）

| 维度 | A2A3 (arch22) | A5 (arch35) |
|---|---|---|
| 计算域 | UB 驱动（Vector 指令读写 UB） | 寄存器域驱动（RegTensor，`__simd_vf__`） |
| 融合乘加 | Mul + Add + PipeBarrier 三步 | MulAddDst / MulDoubleAdd 单指令（dst 既是源又是目的） |
| 标量广播 | BroadCast / Brcb API（独立指令，UB 中转） | LoadDist::DIST_BRC_B32（load 侧修饰符，直送 reg） |
| B16 加载 | DataCopy + 显式 Cast 到 fp32（UB 落地） | LoadDist::DIST_UNPACK_B16（直接解包进 RegTensor<float>，省 Cast） |
| int 还原 | Cast 指令 + UB 中转 | StoreAlign::DIST_PACK_B32 / DIST_PACK4_B32（store 侧直接 pack 出） |
| 同步 | PipeBarrier<PIPE_V> 串联 | 寄存器内天然有序，无 PipeBarrier（部分场景 LocalMemBar） |
| softmax 实现 | 高阶 SoftMax<> 模板（UB 反复读写）/ hand-rolled SigmoidPerf | 自定义 vf softmax（vreg0-11 全 reg 内流转）/ VFSigmoid 原语 |
| 直方图 | scalar GetValue/SetValue 逐元素循环（expert_token_out.h:154-184） | dhistv2/chistv2 单指令统计 256 bin |
| 整除索引 | 标量 IEEE 浮点除 / 慢整数除 | magic-number (magic, shift) 乘移（Simt::UintDiv） |
| Cube 模板 | ActKernel / quant 高阶 API | Blaze TENSOR（CUTLASS 式 kernel/block/tile，A5 only） |
| 寄存器宽度 | 较窄 | `vector_reg_width=256`（ini 真值） |

A2A3 退化实现等价逻辑用 **Brcb + 逐行 Mul + Add**：先 Brcb 把标量广播到 UB 多行，再逐行 Mul、再 Add 累加，每步间 PipeBarrier。功能等价但指令数/同步数翻倍。**A2A3 上看到 Brcb+Mul+Add 三段式、scalar GetValue/SetValue 直方图循环、手写 SigmoidPerf 不能误判为 bug**——是缺少 Regbase 能力的必然退化。

### 算子间差异

| 算子类 | 变体核心差异 |
|---|---|
| attention_update / ring_attention_update | softmax 全 reg 内，ring 多了 scale 用 DIST_BRC_B32 广播到 attn 每行 + prev/cur 双输入共用 UB/flagid |
| masked_causal_conv1d(_backward) | VF 内两行一拍展开（si+=2），Mul+MulAddDst 链复用同一组 w 寄存器（W 固定 3 个乘加/行） |
| recurrent_gated_delta_rule | 矩阵型小算子的 Regbase 范式，VecMulMat（行向量×矩阵按 64-elem 分块）+ OuterAdd（外积改写为广播标量×行向量） |
| scatter_pa_kv_cache | int8/16 还原用 CastToOrigin（pack store 直出，不经 cast 指令）；fp16/bf16 仍走高阶 Cast+DataCopy；with_k_scale 用 magic-number 整除 + SIMT |
| sparse_flash_attention | A5 自定义 vf_flashupdate 融合 softmax+flash+update，强制 WITHOUT_BRC（适配 regbase NZ 数据流）；isCheckTiling 标准 FA 仍用 WITH_BRC |
| sparse_flash_mla_grad | MLA 特化 n2=1 + group 维当 M，是 tiling 层而非 kernel 层的 Regbase 配套优化（提高 cube 立方体利用率） |
| moe routing 族（init/finalize/re/re_routing/quant_v2） | dhistv2/chistv2 直方图 + ScatterOutBatchRow 整块散写 + CumSum 前缀和 + SetAtomicAdd 并行聚合 + magic-number 整除 + UB 给 SIMT 预留 40KB；FP8/HIF8/FP4 复用 int8_t 模板避免模板膨胀 |
| moe_finalize_routing_v2_grad | main+fold 双段同时算（折叠 reduce）+ IsBiasExist 模板 bool 编译期特化 + `-cce-aicore-dcci-before-kernel-end=false` 保寄存器生命周期 |
| mhc 族（pre/post/sinkhorn 及反向） | n==4/N4/N6/N8 全展开打满 vreg + DataCopyGather/Scatter 行列重排（避免转置 UB）+ CreateGatherIndex 寄存器内算索引省 host 下发 + 静态位掩码 MASK_4/6/8 + fp32 中间累加 CAST_RINT；mhc_pre_backward MicroAPI Gather 替代 Brcb |
| posembedding 族（apply_rotary/kv_rms_norm_rope_cache/qkv_.../rotary_grad） | 全 reg 内旋转（前后两半 Load 进 reg，Mul/Sub/Add 无中间 UB store）+ BF16 cast 到 float reg 算 + 二分折叠树形 ReduceSum + NTD/TND 双 VF 地址公式不共享 + DIST_UNPACK_B16 直接解包 + constexpr 量化 RoundMode 表 |
| nn-matmul 族（dual_level_quant/fused_quant_mat_mul/mat_mul_v3） | MulAdd/MulDoubleAdd BRC_B32 广播 + 内联 Cast+B16 pack store（dual_level_quant）；half→float→half Swish（fused_quant）；Blaze TENSOR API 升级（mat_mul_v3） |
| mc2 族（matmul_allto_all/moe_distribute_combine/dispatch_v3） | Catlass L1/L0 双 TileShape（matmul_allto_all）；fused 反量化+加权和（combine_v3）；CumSum 前缀和 + 饱和模式 SetCtrlSpr（dispatch_v3） |
| stem_oam_prep_* | Regbase/SIMT MicroAPI + LoadDist::DIST_BRC_B32 + FP8 native unpack 寄存器内 cast |
| lightning_indexer_v2 / dense_lightning_* | A5 MicroAPI + 直方图 TopK（LiTopKVF 4 段 8-bit）替代 A2A3 Bitonic Sort + SIMD_VF DoScaleVF/DoReduceSumBlockVF + ping/pong cast Post |

## 收益

| 收益类型 | 量化 | 来源 |
|---|---|---|
| 省指令 | MulAddDst 一条抵 Mul+Add 两条；softmax 全 reg 内省全部 PipeBarrier | 硬件指令语义（无独立量化数据） |
| 省同步 | 寄存器内序列化无 PipeBarrier<PIPE_V>；DIST_BRC_B32 省 BroadCast 指令 | 同上 |
| 省 UB 往返 | 标量只读一次进 reg，不落 UB 中转 buffer；DIST_UNPACK_B16 省 Cast 落地 | 同上 |
| 硬件原语替代循环 | dhistv2/chistv2 单指令 256-bin 直方图"比纯 SIMT 快一个数量级"；CumSum 前缀和替代标量循环；magic-number 整除把除法降为乘+移 | manifestations 定性（moe_init_routing_quant_v2） |
| 隐藏 load 延迟 | unroll 2 / N4 全展开 / 4路H×4路K 双展开让 VF 调度器最大重叠多条独立 LoadAlign | masked_causal_conv1d_backward compute.h:61-130（K=3 下 4 路）；mhc_post regbase.h:256-260（N4）；moe_init_routing_v2_grad base.h:204-377（16 个 RegTensor） |
| cube 利用率 | MLA group 维并入 M 提升 cube 立方体利用率（n1=g*n2<=128） | sparse_flash_mla_grad smlag_basic.h:381 |
| 寄存器复用 | same w/cos/sin reg 在 D 维循环内反复用，单次 LoadAlign 摊薄 | apply_rotary_pos_emb common.h:82-123；rotary_position_embedding_grad common.h:296-355 |
| gather/scatter 免转置 | DataCopyGather/Scatter 用 indexReg 把行列重排进 vreg，避免转置整 UB 块 | mhc_sinkhorn_backward simd.h:182-305 |

注：本簇收益以指令数/同步数/原语替代的定性为主，无统一 profiling 量化数据。MulAddDst/DIST_BRC_B32/dhistv2 的指令节省是硬件语义级确定性收益。

## 负优化条件

| 负优化场景 | 触发条件 | 规避 |
|---|---|---|
| ILP 展开过多致寄存器 spill / 空置 | fused_causal_conv1d 4 路 + K=3 是经验上限；H<VL_F32*4=256 时 4 路展开寄存器空置（moe_init_routing_v2_grad base.h:336-374）；n<4 时 N4 特化寄存器空置 | dim/H 小走 single_tail / 通用 DoMulAndAdd / 尾处理 |
| VF 内塞 runtime branch | masked_causal_conv1d 若把奇偶分支塞进单个 `__simd_vf__` 会让 VF 调度器性能下降 | 分派在 `__aicore__` 层做，VF 内零 runtime branch |
| Post ping/pong 浪费 | dense_lightning blockSize 小（<128*128）时 pong 无效仍 alloc 浪费 UB | blockSize 估算准确 |
| sLen 奇数漏最后一行 | masked_causal_conv1d_backward 若走 NoTail 漏算 | compute.h:283-288 `(sLen & 1U)` 分发 NoTail/WithTail |
| presfmg 空跑 | FAG D≤64 时 presfmg 无效 | entry_regbase.h:46 `dTemplateType > 64` 门控 |
| K-V 共用 stride 下标错位 | scatter_pa_kv 强行把 kHeadSize/vHeadSize 共用单循环 stride | schMode==GENERALIZED 拆双 VF（simt.h:292-303） |
| aivNum=0 | DoCastTiling cast 工作量除 0 | tiling_general_regbase.cpp:816 GRAPH_FAILED |
| DB 预留槽与实际 pingpong 数不匹配 | sparse_lightning UB/L1 越界 | kernel_base.h:77-79 三缓冲 + BufferManager 严格管理 |
| 退回高层 API 失去 lane 内累加 | quant_lightning_indexer 退回 AscendC Mul+Add 分离 | 坚持 MicroAPI MulAddDst |
| 二分搜索 UB 模型不精确 | mhc_pre_sinkhorn fitsInUb 模型漏 temp 致 tile 过大 runtime UB 溢出 | CalcUbBufferSize 模型必须精确（tiling_arch35.cpp:116） |
| UB 给 SIMT 预留 40KB 偏大 | moe_init_routing_quant_v2 小规模时有效 UB 偏小致 gather 切分过细 | tiling_base.cpp:101 一刀切扣 40KB，小规模反劣 |
| expertNum 跨 256 阈值切换 | moe_init_routing_quant_v2 dhistv2↔Simt 切换，两路径实现/workspace 布局不同，跨阈值对拍不可比 | debug 数值差异先确认 histWithRegBase 值 |
| quant_compressor headDim 非特化集合 | headDim 非 {128,256,512} 落 BaseImpl 单寄存器，性能下降 | 落 BaseImpl 接受性能下降，不强行扩特化 |
| NTD/TND VF 地址公式误复用 | qkv_rms_norm_rope_cache_with_k_scale NTD 复用 TND 地址公式会 store 重叠/越界 | 显式两份 VF（vf.h:246 NtdVfImpl / vf.h:286 TndVfImpl） |
| gather/scatter 跨步索引越界 | mhc_sinkhorn_backward nSize_ 与 CreateGatherIndex(n) 不一致致 Scatter 写穿相邻 T 块 | dump indexAddr 与 gradYAddr 偏移验证 |
| 整除用浮点 / 魔数循环内重算 | scatter_pa_kv_with_k_scale 用标量 IEEE 浮点除做 idx/token/head/blk 拆解（精度+性能双输）；魔数算到循环内每轮重算（退 O(count) 次除法） | magic-number (magic,shift) 预计算传 VF，循环内 UintDiv 乘移 |
| 折叠 reduce 在 Dv<=ubFactor 时多一次 Add | kv_rms_norm_rope_cache 二分折叠在 Dv<=ubFactor（basicBlockLoop==0）走单块直归约 | recompute.h:325-344 单块路径 |
| scatterMode 误开越界 | moe_init_routing_v2 cols 非 32B 对齐强开 ScatterOutBatchRow 整块搬出读写越界；k>6 也须退 gather | tiling.cpp:922-925（colsAligned + SCATTER_MODE_MAX_K=6） |

## debug 失效模式（related_negopt AC-0xx）

本簇 Regbase/MicroAPI 范式本身不引入 AC-0xx 失效模式（寄存器内计算无 UB 竞争、无跨流水同步）。失效模式集中在 **Regbase kernel 的搬运/同步外围**——即 MicroAPI 计算前后的 DataCopy / SetFlag / Scalar GetValue 路径。以下 related_negopt 中与本簇算子直接相关的失效模式：

| AC | 失效模式 | 在本簇算子上怎么失效 | 规避 |
|---|---|---|---|
| AC-011 | cast_bf16_roundmode（float→bf16 必须显式舍入，禁 CAST_NONE） | masked_causal_conv1d_backward fp32→DT 回写 castTraitB322B16（compute.h:32-37）；mhc_post fp32→bf16 CAST_RINT（mhc_post.h:194/regbase.h:187/nohres.h:175）；mhc_post_backward castB32ToB16=CAST_RINT（kernel.h:65）；mhc_pre_backward CAST_RINT（kernel.h:1493）+ 输入侧 ctHalf2Fp32Zero 零扩展不对称；ai_infra_kv_rms_norm_rope_cache constexpr RoundMode 表（regbase_base.h:31-59）；apply_rotary castTraitHalf2Float CAST_RINT；stem_oam_prep_varlen_q FlattenAndCast；recurrent_gated_delta_rule stateOut/attnOut（recurrent_gated_delta_rule.h:301,307） | castTrait 显式 RoundMode（CAST_ROUND / CAST_ODD / CAST_RINT）；防御性 constexpr RoundMode 表 |
| AC-044 | int8_dynamic_quant_fp32_preround_half_bridge（float→half→int8 量化桥需 fp32 RINT 预舍入） | ai_infra_kv_rms_norm_rope_cache A5 静态/pertile128 量化路径（regbase_base.h:273-282 int16→half→int8 Cast<...,CAST_FP16_TO_INT8>）.5 边界双舍入致 off-by-1 | 已用 constexpr RoundMode 表（regbase_base.h:31-59）显式 CAST_RINT 缓解；新增 quant 变体须走该表 |
| AC-034 | fp32_epilogue_multiply_order（多 fp32 因子串行乘累加值，乘序与 golden 不一致在 near-zero 元素上 max_rel 放大） | attention_update Compute 加权收敛；recurrent state update + attn output；sparse_flash_mla_grad；dual_level_quant_batch_matmul epilogue（cTmp*cFp32 then x1L0*x2L0 then MulAddDst，vf.h:99-120）；mhc_post DoMulAndAdd Muls+Axpy 顺序（mhc_post.h:185-190）；mhc_pre_sinkhorn ProcessPre/Post（base.h:508/596）；mhc_sinkhorn_backward CalcSoftmaxBackward 先 Sub 再 Mul（simd.h:301-302） | MulAddDst/Muls/Axpy 乘序与 golden 对齐（exp_i*go_i 累加方向一致；逐步乘不预合并标量因子） |
| AC-028 | gm_to_ub_tbuf_mte2_v_event（GM→UB TBuf 后立即 Vector 消费需 MTE2_V 事件） | scatter_pa_kv_cache 全 arch35 分支（rope/omni/alibi ReduceMeanKey/Value）；masked_causal_conv1d Compute（循环复用 raw buf 须改 VECIN TQue depth2）；stem_oam_prep_varlen_q AccumulateBlock raw TBuf scaleBulkBuf；ai_infra_recurrent_gated_delta_rule arch22 CopyInQKV hasGamaK_ 路径（先 V 写 0 后 MTE2 覆写同址，反向合同 V_MTE2，已正确补 HardEvent::V_MTE2）；moe_distribute_dispatch_v3/combine_v3 多处 DataCopyPad 后 Cast/Sum；moe_finalize_routing_v2_grad base.h:191 WaitMte2ToVec | DataCopy 后 SetFlag/WaitFlag<MTE2_V>；循环复用改 TQue depth2；regbase path 用 TQue EnQue/DeQue 自动建依赖 |
| AC-038 | fetch_eventid_inner_loop_wrap（FetchEventID 放内层循环致 event id 复用/残留，timeout/hang） | masked_causal_conv1d Process（masked_causal_conv1d.h:477）；masked_causal_conv1d_backward SetWaitFlag<S_MTE2> 在 hTile 内层循环；stem_oam_prep_varlen_q Pipe.AllocEventID 全局固定；moe_init_routing gather_out/small_activate_row/src_to_dst CopyOut（currentLoopRows 大时 event id 池耗尽）；moe_finalize_routing_v2 DB 路径 K 内循环固定 EVENT_ID0-3；mhc_sinkhorn iter 循环每轮 FetchEventID+Set+Wait MTE3_V（mhc_sinkhorn.h:483-527）；quant_compressor L1/L0 多缓冲 AllocEventID/FreeEventID（block_cube.h:172-209 正确范式）；dual_level_quant_batch_matmul flag id 静态 constexpr | event id 固定分配（AllocEventID 一次预置全 flag），不进内层循环 |
| AC-049 | vector_preclear_mte2_same_ub_race（同 UB 上 V 预清零与 MTE2 搬入 writer race） | masked_causal_conv1d CopyIn（masked_causal_conv1d.h:310/317）；recurrent CopyInQKV gamaK path；stem_oam_prep_varlen_q AccumulateBlock；moe_distribute_dispatch_v3 MaskZeroComputeExpert/ExpertActiveMaskCal 先 Duplicate(maskTempTensor,0) 再 DataCopyPad 覆写（v2.h:842,888）+ A5 MX Duplicate 填 0（v2.h:614-618）；moe_distribute_combine_v3 A5 MXFP8 Duplicate(singleByteTok,QUANT_PADDING_VALUE) 预填 0 | 预清零用独立 UB 或加 MTE2_V 同步（SyncFunc<MTE2_V>） |
| AC-016 | mixed_aic_aiv_coreidx_crosscore_hang（CrossCore flag 严格配对，异常分支只 Set 不 Wait 必死锁） | dense_lightning_indexer_kl_loss_grad / 所有 A5 CV kernel；quant_lightning_indexer 全 arch MIX 路径；FAG A5 全路径（kernel.h:57-121）；dual_level_quant_batch_matmul 1C2V（controller.h:52-55 已正确折算 GetBlockIdx/GetTaskRation）；mhc_pre_sinkhorn 4-flag protocol + flag+FLAG_ID_MAX=16 pingpong；mhc_pre SPLIT_BS/SPLIT_ND flag-id mismatch；qkv_rms_norm_rope_cache_with_k_scale 4 路 flag（basic_block.h:183-229）；quant_compressor MIX_AIC_1_2 mode-2 flag；moe_init_routing KERNEL_TYPE_MIX_AIV_1_0 段间 SyncAll；rotary_position_embedding_grad_apt SyncAll 块计数 | tail/early-return 分支同数量 Set/Wait 配对；业务 core id 用 GetBlockIdx()/GetSubBlockNum()；hard SyncAll 的 usedCoreNum 与 launch 一致 |
| AC-005 | gm_forward_fence（GM→UB→GM 连续搬运缺 fence 首拍错位） | sparse_flash_attention_grad 系 / sparse_lightning_indexer_kl_loss_grad CopyInKv/ProcessVector2 GATHER；lightning_indexer_v2 arch22 mm1Res workspace double-buffer + LD vec1ResGm staging（service_vector.cpp:438）；sparse_flash_attention/sparse_flash_mla_grad | MTE2_MTE3/MTE3_MTE2/FIX_MTE2 fence |
| AC-008 | datacopypad_blocklen_byte_alignment（写回 blockLen 32B 字节对齐截断） | masked_causal_conv1d_backward 输出写回；stem_oam_prep_varlen_q CopyInQBlock/CopyOutBlock；scatter_pa_kv_cache scatter 写回按 slot offset 多非 32B；kv_rms_norm_rope_cache ScatterUpdateK/V（full_load.h:59,69，量化 int8 dkB8Align/dvB8Align 已 CeilAlign）；moe_init_routing gather_out CopyOut（gather_out.h:120）；moe_distribute_dispatch_v3 LocalWindowCopy expandX/scale/expandIdx；moe_re_routing 全 CopyIn/CopyOut；dual_level_quant_batch_matmul DataCopyPad2D 尾块（tool_arch35.h:50-94）；mhc_sinkhorn n=6 时 nnSize=36 元素=144B 非 32B；mhc_post CopyOutY 2D 写回；mhc_sinkhorn_backward CopyInNormAndSumPad | blockLen 按 32B 字节对齐；非对齐用 DataCopyExtParams 字节粒度或拆主体+tail |
| AC-047 | vector_cast_ring_row_pitch_alignment（C→V/逐行 Cast 物理行距需 32B 对齐） | masked_causal_conv1d masked_conv1d_vf.h 任何 `__simd_vf__` Cast 逐行 | 逐行 Cast 行距 32B 对齐 |
| AC-035/033 | atomic_scatter_add_datacopypad / ops_guided_finalize_routing_atomic_scatter | sparse_flash_attention_grad ScatterAdd/Deter；sparse_lightning_indexer_kl_loss_grad Vector2；sparse_flash_mla_grad；moe_init_routing_v2 expert_token_out_regbase.h:216-218 多核并行 hist 聚合 SetAtomicAdd<int32_t>+DataCopyPad+SetAtomicNone；mat_mul_v3 DETERMINISTIC_SPLIT_K/MULTI_CORE_SPLIT_K | 显式 scope + collision 压力测试；atomic-add 前 prologue 初始化 y + SyncAll，写回后立即 SetAtomicNone |
| AC-037 | scalar_setvalue_cross_pipeline_sync（Scalar GetValue/SetValue 跨流水需 MTE2_S/S_V） | recurrent Process/ProcessHead 循环 GetValue on cuSeqlens/ssmStateIndices/beta/gama；stem_oam_prep_varlen_q DecodeTaskId scalar；moe_distribute_combine_v3 ExpertAlltoAllDispatchCopyAdd SetValue + SyncFunc<S_MTE3>；moe_distribute_dispatch_v3 statusTensor_ SetValue/GetValue；moe_finalize_routing_v2_grad expertIdx_/expandedRowIdx_/scale_ GetValue（base.h:224-226）；moe_init_routing_v2 fullload ComputeExpertTokenCountOrCumsum 逐元素 GetValue/SetValue + gather_out CopyOut indicesLocal.GetValue；mhc_sinkhorn maskBuffer_ Duplicate→LoadAlign（同 pipe 一般无碍）；ai_infra_recurrent_gated_delta_rule seq_i 循环高频 GetValue | MTE2_S / S_V 同步；SetWaitFlag<HardEvent::MTE2_S> 封装（common.h:104-110） |
| AC-052 | low_precision_large_n_reduction_reference_overflow（低精度大 N 归约 golden 参考溢出） | kv_rms_norm_rope_cache RMSNorm Σx²（Dv=512，arch35 已用 fp32 中间累加 CastPowVF→fp32→ReduceSum<float> + SetCtrlSpr<60> 关溢出模式规避）；masked_causal_conv1d_backward gradWeight 累加器 gwAccF32_ + ReduceSum<float> + 二进制 ws 树（设计正确预防）；qkv_rms_norm_rope_cache_with_k_scale 同 | golden 测试 fp16 case 报 INVALID_REFERENCE 先查 golden 是否也 fp32 累加，别误判 kernel bug |
| AC-010 | paged_kv_tile_size（PA KV tile = min(blockSize, BLOCK_N)） | sparse_flash_attention/sparse_flash_mla_grad PA 分支；stem_oam_prep_paged_kv CopyInKVCache + ComputeVFlat；quant_lightning_indexer paged KV KeyNd2NzForPA（service_cube.h:313-336/342-366）；kv_rms_norm_rope_cache ScatterUpdateV PA_NZ；qkv_rms_norm_rope_cache_with_k_scale（blockSize 运行时从 kCache.shape 推断） | blockSize 来自 tiling/运行时不能硬编码；按 min(blockSize, BLOCK_N) 切 |
| AC-045 | mix_multi_entry_function_key_metadata_mismatch（同源多 MIX entry function-key 不一致） | attention_update 多 dtype macro DTYPE_GO / apt entry 双分支；kv_rms_norm_rope_cache 两 entry kv_rms_norm_rope_cache.cpp(A2A3) vs _apt.cpp(A5) 由 def.cpp:359 opFile 绑定；moe_init_routing_v2_grad opFile 区分 membase/regbase entry | 单 __global__ entry 内按 TilingKey 分发；改 _apt.cpp 须重装 950 包，改非 _apt 须重装 910b 包 |
| AC-019 | vcv_1c2v_tile_split_dynamic_quant（1C2V 切到 MIX_AIC_1_2 须同步设计两 AIV 计算分工+握手协议） | dual_level_quant_batch_matmul vec0/vec1 按 GetSubBlockIdx() 切 M（CalcRealMSizeForVec）；qkv_rms_norm_rope_cache_with_k_scale cubeHalfTokenSize=tokenSize/2 两 AIV 各处理半 token；mhc_pre_backward 1C2V CrossCore flag + GetXRsGradOffset buffId%2 | 两 AIV 分工非重叠 M 行分治；tail vec1 return 仍须参与 V2C flag |
| AC-012 | multi_task_pipeline_drain（MTE3 异步写回期复用 UB/TBuf 需 MTE3_V 反向依赖） | mat_mul_v3 MIX_AIC_1_2 多核切K pingpong 双 event（deterministic_splitk_kernel.h:434-456）；quant_lightning_indexer Vec1 SetFlag<V_MTE3>/WaitFlag<V_MTE3>；mhc_post_backward arch22 flag slot 0/1/2 三档；dual_level_quant cFp32Ub 双 slot SetMte3ToV/WaitMte3ToV（vec_compute.h:374-383）；stem_oam_prep_varlen_q multi-task loop | CopyOut 后下一轮 CopyIn 前建 MTE3_V 反向依赖；task 头搬驻留 buffer 前 SetFlag<V_MTE2>+WaitFlag |
| AC-023 | int8_cube_b_l1_l0b_stride_contract（NZ weight L1→L0B srcStride 须匹配当前 K tile） | grouped_matmul antiquant NZ 路径 SetGlobalBufferW wOffset=tailN×AlignUp<16>(k)；dual_level_quant LoadBAndScaleL1ToL0 bL0Load2dParams.srcStride=CeilAlign(nL1Align*ONE_BLK_SIZE, L0AB_OPERATE_UNIT=512) | srcStride 与 baseK tile 匹配 |
| AC-022 | grouped_matmul_llm_tile_retune（大 shape 下 duration-only 劣化先扫 baseM/baseN/baseK tile） | grouped_matmul 所有 CV 融合分支（A8W8O16 pertoken、swiglu_quant、A8W4 MSD NEW） | duration-only 劣化先扫 tile |
| AC-046 | direct_mmad_fractal_layout_l1_reuse（direct MMAD A/B 须 NZ fractal 入 L1，N/K tile 按 C0=32 对齐） | quant_compressor cube 路径 hifp8 direct MMAD + L1 NZ + L0 LoadData2DParamsV2（block_cube.h:212-244）；mat_mul_v3 BL1_FULLLOAD fractal 布局复用 | Nd2Nz 转 NZ dstNzC0Stride=Align(nValue,16)；LoadData2D 显式 mStep/kStep/srcStride |
| AC-001 | workspace_per_core_allocation（workspace 须按物理核 coreIdx 分配） | mhc_pre_sinkhorn K-split 按 (mBlkDimIdx, kBlkDimIdx) 偏移；moe_distribute_combine_v3 maskCalcWorkspaceGM_=workspaceGM+coreIdx_*MASK_CALC_NEED_WORKSPACE；moe_init_routing expandDstToSrcRowGm 偏移 blockIdx*perCoreRows；quant_compressor InitWorkspace curGroupIdx*mm1KvResSize + dbWorkspaceRatio=2 | 按 coreIdx_ 分区；cap needCoreNum<=aivNum |
| AC-027 | fp16x2_double_fp16_matmul_precision（HF32 精度墙） | mhc_pre_sinkhorn cube matmul x@phi 跑 HF32 模式 SetHF32Mode(1)，Sinkhorn 迭代放大 near-zero cancellation | round phi to bf16 in golden then matmul 验证；fp16x2 split |
| AC-050 | fp16_small_groupnorm_dtype_materialization（FP16 极小 group norm dtype 物化边界） | ai_infra_kv_rms_norm_rope_cache pertile128 子块 D=128 + fp16 累加路径方差接近零放大 ULP | fp16 case 擦边 FAIL 查 RMSNorm 中间量是否物化回 fp16 |

注：AC-052（低精度大 N 归约 golden 溢出）在 masked_causal_conv1d_backward 被**设计正确预防**——gradWeight 累加器用 gwAccF32_ + ReduceSum<float> + 二进制 ws 树（masked_causal_conv1d_backward.h:83/180-199/262-388），是本簇"寄存器域 fp32 累加"理念向 reduce 阶段的延伸。kv_rms_norm_rope_cache 同理用 fp32 中间累加 + SetCtrlSpr<60> 关溢出模式（recompute.h:115-146）规避。

## 硬件约束（ini 真值 bound）

来源：`AscendC_platform/*.ini`

| 资源 | A5 (Ascend950/arch35) | A2A3 (Ascend910B/arch22) | 对本簇影响 |
|---|---|---|---|
| `vector_reg_width` | 256 B | （较窄） | **本簇核心约束**：单条 vreg 256B = 64 fp32 / 128 fp16。决定 `D>64` / `floatRepSize=64` / `VL_FLOAT32_SIZE=64` / `SINGLE_REG_PROCESS_SIZE=64` / `REGBASE_POST_BASE=128*128` 全部阈值 |
| `ub_size` | 253952 B（≈248 KB） | 262144 B（256 KB） | A5 UB 略小，Regbase 寄存器驻留缓解 UB 压力（数据进 reg 不占 UB）；但 moe_init_routing_quant_v2 给 SIMT 预留 40KB 后有效 UB=213792；ai_infra_kv_quant_sparse_flash_attention PHYADDR_UB_SIZE=248*1024=253952 恰好==ini ub_size |
| `l1_size` | 524288 B（512 KB） | 1048576 B（1 MB） | A5 L1 减半，sparse_lightning 三缓冲（mm12ResBuf[3]）+ BufferManager 严格管理；dual_level_quant L1 全载假设 kSize*baseM*1≤halfL1 |
| `ai_core_cnt` | 8 | 30（910B）/ 32（910A） | A5 核数少，DoCastTiling 均分到 aivNum；MIX_AIC_1_2 AIC-AIV 1:2 配对 |
| `cube_m/n/k_size` | 16 | 16 | cube 基本块 16，MLA singleM=curS1g 折算上限 n1<=128；NZ fractal C0=32/NZ_C0=128（quant_compressor hifp8） |

A5 寄存器域计算有效的前提：**数据可驻寄存器**（块大小 ≤ 寄存器宽度 64-elem@fp32 / 128-elem@fp16 / 对应 dtypeSize；直方图 ≤256 bin；gather/scatter ≤8 lane/块）。块超宽时仍需分块（VecMulMat 按 floatRepSize=64 分块 + tailMask，vf_vec_mul_mat.h）。A2A3 无 Regbase 能力，退化用 Brcb+Mul+Add / scalar GetValue 直方图循环 / 手写 SigmoidPerf 实现，不能误判为 bug。
