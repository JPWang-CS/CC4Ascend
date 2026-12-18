# FP32 中间累加 / cast round-mode 正确性 (溢出/精度保护)（X15）

本簇的主题不是提速，是**数值正确性**：在 fp16/bf16/fp8 输入输出与长序列/大 N 归约场景下，用 FP32 中间累加吸收溢出，末段按输出 dtype 选对 round mode 一次性 cast 回去。round mode 选错或省掉 FP32 bridge 会直接出垃圾值或 golden 全量 FAIL。

## 本质：硬件为什么需要 + 数学/算法原理 + 为什么有效（深挖）

### 硬件为什么需要

- **L0C 是累加器但位宽有限**：Cube 单元（MTEE/MMAD）的累加在 L0C 中进行，物理上是 FP32 累加器（intrinsic `Intrinsic_fix_pipe_l0c2out|f32,s32,f16`，见 `Ascend910B3.ini:142` / `Ascend950DT_950x.ini` fixpipe 行）。所以 bf16 输入的 matmul，L0C 内部本来就是 FP32 累加——这一段天然安全。
- **Vector / VF 是 fp16/bf16 域原生 ALU**：VF 指令对 bf16/fp16 做加法/乘法时直接在低精度域运算，多次累加会逐位吃掉精度（bf16 仅 7 bit 尾数，fp16 仅 10 bit 尾数但 max=65504 极易溢出）。梯度/卷积/conv1d 反向这类**长归约**（S*B 可达 512K）若直接 bf16 累加必溢出。
- **round-mode 是硬件 cast 指令的舍入策略字段**：`Cast(dst, src, RoundMode, count)` 的 RoundMode 不是建议，是 cast 微码的舍入控制位。bf16→fp32 升精度不需要舍入（UNKNOWN 即可），但 **fp32→bf16 必须显式舍入**，否则硬件按未定义行为产出垃圾值（AC-011）。A5 上进一步用 `MicroAPI::CastTrait{RegLayout,SatMode,MaskMergeMode,RoundMode}` 四字段结构体把这四个控制位编译期钉死。
- **溢出模式 SPR**：`GetCtrlSpr<60>/SetCtrlSpr<60>` 控制浮点上溢是 saturation 还是 wrap。RMSNorm/动态量化类大归约算子会在入口 `SetCtrlSpr<60>(0)` 关 saturation 防硬件把有限中间和误判溢出，出口还原——是必要的全局 CSR 状态隔离。

### 数学/算法原理

- **FP32 累加吸收溢出**：bf16 max≈3.39e38（与 fp32 同指数域）但尾数只有 7 bit；fp16 max=65504。两个 fp16 乘加几次就可能超出 65504，或丢掉低位。先 `Cast<float, T>` 升 FP32，在 FP32 域（23 bit 尾数）累加，末段 `Cast<T, float>` 一次舍入回去——把 N 次低精度舍入压成 1 次。
- **Kahan 补偿求和**：fp32 累加本身在大 N 下也有 round-off，Kahan 算法维护一个补偿项 `e` 抵消每步加法的舍入误差（`y=x-e; t=sum+y; e=(t-sum)-y; sum=t`）。mhc 反向 arch22 在 dBias/dPre 跨 c-loop 反复累加时用 Kahan，arch35 用 SIMD 单指令 `Reduce<SUM>` 故不需要。
- **round-mode 分治**：
  - `CAST_RINT`（round to nearest, ties to even）：bf16 输出默认值，IEEE 754 标准舍入，最稳。
  - `CAST_NONE`：升精度方向（bf16/fp16/int32→fp32）安全用，不引入二次舍入；降精度方向 fp16→fp32 已是精确扩展的反向若硬件默认 round-to-nearest 也可不追加。
  - `CAST_ROUND`：hifloat8 / 部分 fp8 路径专用（fp8 范围更窄 448/57344，需匹配 golden 的舍入边界）。
  - `CAST_TRUNC`：MX-FP4 half→bf16 桥接刻意 trunc（移植自 cann-recipes moe_init_routing 的语义，非 bug）。
- **scaleAlg 双算法**（OCP vs cuBLAS）：动态量化的 amax/scale 计算有两套参考实现。OCP 在 bf16 域直取 exp 掩码，cuBLAS 在 fp32 域做 amax/dtypeMax 比例，cuBLAS 的指数向上取整边界与 OCP 直取 exp 是两套精度语义——golden 必须按 scaleAlg 分治对齐，否则 near-zero 元素 max_rel 放大。
- **多因子乘序**：量化 dequant 的 `int32_acc * scale[N] * perTokenScale[M]` 必须逐步乘、不可预合并 `scale*perTokenScale`，否则 near-zero 元素相对误差放大（AC-034）。

### 为什么有效

- L0C FP32 累加保证 matmul 内部天然安全（硬件特性，不需软件干预）。
- VF 内手动 `Cast<float,T>` 升 FP32 后再乘加，把低精度累加的 N 次舍入误差压成末段 1 次 cast——这是软件层精度保护的核心。
- round mode 按**输出 dtype** 编译期 `if constexpr` 选定，消除运行时误用——是 AC-011 垃圾值的根治方式。
- scaleAlg 分治保证与 golden 参考的舍入路径一致——scaleAlg 选错即使数值"看起来接近"也会在 cuBLAS 指数向上取整边界处 FAIL。
- 多因子乘序保持逐步乘、与 golden 顺序一致——预合并在 near-zero 处 max_rel 放大。

## 跨算子呈现（表：算子|类|arch|本算子呈现/变体|触发条件|file:line）

| 算子 | 类 | arch | 本算子呈现/变体 | 触发条件 | file:line |
|---|---|---|---|---|---|
| attention_update | attention | A2A3/A5 | bf16 输出强制 CAST_RINT，fp16 用 CAST_NONE，编译期按 outType 选 round mode | bf16/fp16 输出 | decode_update.h:450 (bf16 CAST_RINT), :456 (fp16 CAST_NONE) |
| attention_update | attention | A2A3/A5 | BroadCast dstShape 限 64 + 带 stride(8,8) 块化 Mul 沿 headDim 复用 | headDim>256 且 spAlloc>=8 | decode_update.h:403-419 |
| bsa_select_block_mask | attention | A2A3/A5 | CV_EXEC_RATIO A2A3=5 / A5=4 自适应（UB 192KB 限 block 数行预算） | softmax UB 占用约束 | 未 trace（无 file:line，cluster 仅给 ratio） |
| chunk_gated_delta_rule | attention | A2A3/A5 | FP32 vInner/state 保留 + 双 matmul tiling（mm1Fp32 vs mm1Bf16C） | arch35 FP32-state 路径（stateDtype==DT_FLOAT） | stage2.h:308-323 (kIsFp32 选 mm1Fp32), tiling.cpp:202 (stateIsFp32 才建 mmFp32C), tiling.cpp:360 (AnalyzeDtype 拦非 950) |
| dense_lightning_indexer_grad_kl_loss | attention | A5 | fp32→输出 dtype cast 用 pingpong UB + DataCopyPad 写非对齐尾块 | 末段 DW/DQ/DK 输出 dtype 转 fp16/bf16 | vector.h:1035-1056 (CastOutQIndexGrad pingpong), :1046-1053 (DataCopyPad blockLen=n1IndexSize*D stride), vector2.h:132 (16KB tile loopTimes), :164-165 (processNum 写回 vs processNumPad cast); cast_vf.h:24-29 (CAST_FP32_TO_B16=CAST_ROUND+SAT) |
| engraph_fetch_grad / engram_fetch_grad | mc2 | A2A3/A5 | FP32 内部累加 + 末尾按 outputDtype cast：入 `Cast(gradTmp,in,CAST_NONE)`→Add(gradSumFp32)；出 `Cast(gradSumFp32,out,CAST_RINT)` 或 fp32 直写 | AccumulateGradForEntry 三态 dtype 全路径；embedding 反向常累加几十上百次 | 未 trace（cluster trace_refs 未定位到主仓 op_kernel；机制按 cluster 记录：CAST_NONE 入避免引入舍入、CAST_RINT 出 banker rounding 减偏置） |
| flash_attention_score | attention | A2A3/A5 | D>128 时 Bmm2 输出走 GM workspace（避免 UB 溢出） | D>128 | basic.cpp:212-219（未 trace：工作树无 flash_attention_score/basic.cpp，cluster 记录此路径） |
| flash_attn | attention | A5 | L0A/L0B BufferManager + LOCK_UNLOCK 策略（L0A/B=64KB 内复用） | block_cube 分桶 | block_cube_dn.h:215-219（未 trace：工作树无 flash_attn/block_cube_dn.h，cluster 记录此路径） |
| flash_attention_score_grad | attention | A2A3/A5 | mm1 NZ 输出格式（mm1IsNZOut）省一次 ND→NZ 转置；FP32 强制 ND（arch22 MM_ND_OUT_NOALIGN） | FP16/BF16，sQ>=4 | 未 trace（cluster 记 bngs1s2_b.cpp:625 / arch22.cpp:893-899，主仓工作树无此文件；仅 experimental/ 下 tiling 侧见 mm1IsNZOut 逻辑 flash_attention_score_grad_tiling_s1s2_bn2gs1s2.cpp:942） |
| fused_causal_conv1d | attention | A2A3/A5 | fp32 中间累加（bf16->fp32 cast 累加，末段 castTraitB322B16=CAST_RINT 回写） | BH/BSH Compute 每 batch，bf16/fp16 输入 | 128dim.h:38-40/:52-57/:73, no_state_single_tail.h:47-49/:86-87 |
| grouped_matmul_activation_quant | attention(gmm) | A2A3 | scaleAlg 双算法 epilogue 分治（scaleAlg=0 OCP / =1 cuBLAS） | scaleAlg 取值 | mxquant.h:84 (传 scaleAlg 到 epilogue), tiling_data.h:29 (scaleAlg 字段) |
| grouped_matmul_activation_quant | attention(gmm) | A2A3 | GM 读带宽对齐 depth（GetDepthWithHighBW, MTE2_MIN_LOAD_SIZE_V120=64KB 上限） | depth 对齐到满足 64KB 单次 GM 读的最小 2 的幂 | 未 trace（cluster 引 basic_api_tiling.cpp:167-180，工作树 GMM 共享 tiling helper 未定位到该函数名） |
| grouped_matmul_add | gmm | A2A3/A5 | L0C fp32 累加 + SetOverflow(1)；输出 DT_FLOAT（def.cpp:46-51） | A2A3 全场景 | grouped_matmul_add_def.cpp:46-51 (DataType DT_FLOAT) |
| inplace_matmul_all_reduce_add_rms_norm | mc2 | A2A3/A5 | bf16 走 fp32 中间计算（RMS 平方和累加升 FP32） | 所有 ARN 模式的 bf16 路径 | 未 trace（cluster 记 bf16 路径；同目录 add_rms_norm.h:135 CAST_NONE 入 / :145 CAST_RINT 出已证模式一致） |
| inplace_partial_rotary_mul | posembedding | A2A3/A5 | fp32 域计算 + castTraitB322B16=CAST_RINT 回写(bf16/fp16)，castTraitB162B32 升 FP32 入 | 所有 bf16/fp16 输入 | inplace_partial_rotary_mul_common.h:104 (castTrait CAST_RINT), :136-141 (B16→FP32 Cast), :183 (FP32→half Cast) [arch35]（cluster 记 split_s.h:276 为 A2A3 路径，工作树无 split_s.h） |
| indexer_quant_cache | attention | A2A3/A5 | MX-FP8 InvScale+Quant 两函数式 + fp32 中间 buffer（yFp32Buf），castTraitF32toFp8Even=CAST_RINT+NO_SAT | quant_mode=0 (MX-FP8) 两遍算法 | base.h:98-103 (castTraitF32toFp8Even CAST_RINT NO_SAT) |
| indexer_quant_cache | attention | A2A3/A5 | MX-FP8 castTraitF32toh8=CAST_ROUND+SAT（hifloat8 边界） | fp32→hifloat8 cast | base.h:119-124 (castTraitF32toh8 CAST_ROUND SAT) |
| indexer_quant_cache | attention | A2A3/A5 | MX-FP4 三阶段 vf（MaxExp→Scale→Data）+ e8m0 指数域整型运算，全程 bf16 指数域无 fp32 中间 | quant_mode=3 (MX-FP4) shared-exponent | 未 trace（cluster 记 vfComputeMaxExpMXFP4/vfComputeScaleMXFP4/vfComputeDataMXFP4，工作树 mxfp4_base.h 未逐函数定位） |
| kv_rms_norm_rope_cache | posembedding | A5 | SetCtrlSpr<60> 关 GLOBAL_OVERFLOW_MODE（入口关、出口恢复）+ RMSNorm fp32 中间累加 | arch35 全分支（RMSNorm 大 N 归约 Σx^2 中间可能溢出 fp32 范围） | kv_rms_norm_rope_cache_apt.cpp:27 (GetCtrlSpr 保存 ori), :32 (SetCtrlSpr<60>(0) 关), :52 (SetCtrlSpr 还原) |
| masked_causal_conv1d | attention | A2A3/A5 | VF 内 fp16/bf16 升 fp32 累加（castTraitB162B32），末段 castTraitB322B16=CAST_RINT 回写 | x/y dtype 是 bf16/fp16 | masked_conv1d_vf.h:90-92 (w cast fp32), :111-116 (x cast fp32), :132-133 (y cast B16 RINT) |
| masked_causal_conv1d_backward | attention | A2A3/A5 | gradWeight 用 fp32 中间累加器 gwAccF32_ + ReduceSum<float> + 二进制 ws cache 树 + 末段 castTraitB322B16=CAST_RINT 一次回写 | gradWeight 的 S→B 两级大归约（S*B 可达 512K，fp16 必溢出） | masked_causal_conv1d_backward.h:180-199 (gwAccF32_[3] + ws tree sCacheLevels=floor(log2)+1), compute.h:32-37 (castTraitB322B16 CAST_RINT NO_SAT) |
| masked_causal_conv1d_backward | attention | A2A3/A5 | mask 处理 u8→half→DT cast 链 + Broadcast<S,h>（bf16 用 CAST_RINT，half 用 Adds 复制） | GMA mask 搬入后广播成 [sEff,h] | masked_causal_conv1d_backward.h:409 (u8→half CAST_NONE), :415 (half Adds 复制), :423 (half→bf16 CAST_RINT), :419/:427 (Broadcast) |
| matmul_all_reduce_add_rms_norm | mc2 | A2A3/A5 | bf16 中间 fp32 累加（RMS 平方和 Add/Mul/Reduce 在 fp32 域做再 Cast 回 bf16 CAST_RINT） | 所有 ARN mode 的 bf16 路径 | add_rms_norm.h:135 (Cast x1_fp32,in,CAST_NONE), :140-141 (Add fp32), :145 (Cast out,fp32,CAST_RINT), :58 (reduceFp32Buf) |
| mhc_pre_sinkhorn_backward | mhc | A2A3 | Kahan 求和（arch22 kahanCustom）：dBiasLocalList_/dpreLocalList_ 双缓冲跨 c-loop 反复累加 | arch22 MhcPreGradKernel ComputeGradHHat2 累加 dScale/dBias + ComputeGradPre 内层累加 | mhc_pre_grad_kernel.h:45 (kahanCustom 模板), :679 (dBias 累加调用), :919-933 (dpre 内层 Kahan Sub/Add/Sub 链) |
| moe_distribute_combine_teardown | MC2 | A2A3/A5 | fp32 中间累加（Cast bf16->fp32 CAST_NONE，Muls/Add fp32 域，Cast 回 dtype CAST_RINT） | K 路加权累加需避免 bf16/fp16 累加精度损失，全 arch | moe_distribute_combine_teardown_arch35.h:353 (Cast rowTmpFloat,in,CAST_NONE), :357 (Muls fp32), :362 (Add sumFloatBuf fp32), :367 (Cast sumBuf,sumFloat,CAST_RINT) |
| moe_distribute_dispatch_setup | mc2 | A5 | UB 内存复用（dstExpBuf_=receiveDataCastFloatBuf_，subExpBuf_=smoothScalesBuf_）——量化中间 fp32 区与发送侧 expert id 计算区复用 | 量化分支 (QuantMode>UNQUANT) | 未 trace（cluster 记 arch35.h:366-367/:370-374；主仓工作树无 moe_distribute_dispatch_setup op_kernel，仅 op_host） |
| moe_distribute_dispatch_v3 | mc2 | A2A3/A5 | 内存复用（dstExpBuf_=receiveDataCastFloatBuf_，subExpBuf_=smoothScalesBuf_）省 2×maxSize UB | 量化档 (QuantMode>UNQUANT) | 未 trace（cluster 记 v2.h:540-541；主仓工作树无 moe_distribute_dispatch_v3 v2.h） |
| moe_finalize_routing_v2 | moe | A5 | in-place K 累加（srcLocalAddr=yOriginAddr，Add 后写回同址），省额外 accumulator buffer | arch35 VFProcessExpandXBiasScaleOptimized K 外循环 | 未 trace（cluster 记 base.h:277-278 (in-place Add) / :312 (LocalMemBar<VEC_STORE,VEC_LOAD>)；主仓工作树无 moe_finalize_routing_v2 op_kernel/base.h） |
| moe_token_unpermute_with_routing_map_grad | moe | A2A3/A5 | fp32 中间计算（Mul/ReduceSum/Muls 全在 fp32 tmpBuffer）+ cast 回原 dtype CAST_RINT（CAST_NONE 仅 float→half 输入侧） | 所有 probNotNone 分支，主输入 fp16/bf16 | moe_token_unpermute_with_routing_map_grad_prob_not_none_drop_pad_false.h:258 (Cast permutedTokensGrad,tmpFp32,CAST_RINT), prob_not_none_drop_pad_true.h:147 (同), :160 (probGrad CAST_RINT) |
| quant_flash_attn | attention | A5 | L0C 缓冲自适应分桶（M*S2 与 M*DV 小时 L0C/4 单缓冲留余量，否则 L0C/2 双缓冲掩流水） | block_cube_mxfp8 分桶 | block_cube_mxfp8.h:79-80,236-241（未 trace：工作树无 quant_flash_attn/block_cube_mxfp8.h，cluster 记录此路径） |
| quant_sparse_flash_mla | attention | A2A3/A5 | HIFLOAT8 输出 Q_T 时 Bmm2DataCopyOut 先 Muls(...,1/16) 反量化再 Cast ROUND 到 BF16，一次 VF 出结果 | Q_T=hifloat8_t | quant_sparse_flash_mla_csa_block_vector.h:947 (IsSameType<Q_T,hifloat8_t> 分支)；cluster 记 :943-961 |
| qkv_rms_norm_rope_cache_with_k_scale | posembedding | A2A3/A5 | 全核开 overflow 模式 SetCtrlSpr<60>(0)（入口开、出口恢复 oriOverflowMode） | RMSNorm 内部 Div/Sqrt，bf16→fp32 累加可能产生 inf/nan 中间值 | qkv_rms_norm_rope_cache_with_k_scale_apt.cpp:34 (GetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL=60> 保存), :36 (SetCtrlSpr<60>(0) 关溢出 sat), :51 (SetCtrlSpr 还原) |
| recurrent_gated_delta_rule | attention | A2A3/A5 | g/gk 预算 exp 一次，每步只做标量 Muls（α=e^g） | hasGama_/hasGamaK_ true | recurrent_gated_delta_rule.h:354 (Adds 标量 gama), :357 (Exp 一次) [arch35] |
| recurrent_gated_delta_rule | attention | A2A3 | stateOut/attnOut Cast 用 CAST_RINT（bf16 路径） | arch22 Compute CopyOut | recurrent_gated_delta_rule.h:301 (stateOut CAST_RINT), :307 (attnOut CAST_RINT) [arch22] |
| ring_attention_update | attention | A2A3/A5 | softmax 最小搬运 256B 对齐（seqNumLoopMin/tnNumLoopMin = REPEAT_NUM_B32/softmaxTailSize）；fp32 中间 buffer tempFp32Buf1/2 做合并归约 | 全 arch、全分支（softmax 8-wide 数据需填满 256B repeat；attn 合并走 fp32） | ring_attention_update_tiling.cpp:415 (seqNumLoopMin=REPEAT_NUM_B32/softmaxTailSize), tiling_arch35.cpp:580 (tnNumLoopMin), regbase_softmax_tnd.h:60-64/:166/:203-214 (tempFp32Buf1/2 fp32 中间) |
| rope_with_sin_cos_cache | posembedding | A2A3/A5 | 升 FP32 计算（BF16/FP16 路径）：Cast NONE 入升 FP32，全旋转算 FP32 保精度，Cast_RINT 出回 BF16 | TilingKey=20/21 (BF16/FP16) | rope_with_sin_cos_cache_f_bf16.h:298-313 (Cast temp1/in,CAST_NONE 升 FP32 + GatherMask 重排), :356-363 (Cast inQueCal,temp1,CAST_RINT 回 BF16) |
| scatter_pa_kv_cache | attention | A2A3/A5 | A5 cast-round-mode 按 dtype 分治（hifloat8 用 CAST_ROUND，其余 CAST_RINT） | scatter_mode=Rope/Omni/Alibi，arch35 ReduceMeanKey/Value | scatter_pa_kv_cache_rope_fully_load.h:220 (hifloat8 CAST_ROUND), :222 (其余 CAST_RINT), :300/:302 (ReduceMeanValue 同) |
| scatter_pa_kv_cache_with_k_scale | attention | A2A3 | 32-bit/64-bit 索引双实例 + 自适应线程数（THREADS<IDX_T>，64-bit 减线程避免寄存器溢出） | IDX_T=uint32 vs uint64 | simt.h:26-27/:31-32/:53-54/:59/:264（未 trace：工作树无 scatter_pa_kv_cache_with_k_scale/simt.h，cluster 记录此路径） |
| sparse_lightning_indexer_grad_kl_loss | attention | A2A2/A5 | FP16/BF16 双 dtype 模板 + FP32 中间累加（BF16 累加精度靠 FP32 bridge） | kernel 入口按 ORIG_DTYPE_QUERY constexpr 选 half/bfloat16_t | _tiling.cpp:71-88（未 trace：工作树 sparse kernel 无 _tiling.cpp 文件名，cluster 记录此入口） |
| stem_oam_prep_paged_kv | attention | A2A3/A5 | FLT_MIN 初值 + Block-Max reduce（全零块正确返回极小值而非 0，下游 log/normalize 数值稳定） | ComputeVFlat max reduce | 未 trace（cluster 记 ComputeVFlat max reduce；主仓工作树有 stem_oam_prep_paged_kv arch35 源但 FLT_MIN 初值未逐行定位） |
| stem_oam_prep_varlen_q | attention | A5 | FP8 Cast 到 FP32 做加权归约（Cast<float,fp8_e4m3fn_t> CAST_NONE 升精度），末段 Cast<bfloat16_t,float> CAST_RINT 出 | 输入 dtype 固定 FP8，每 task 处理 [B,D]=[128,128] block | stem_oam_prep_varlen_q.h:244 (FP8→FP32 CAST_NONE), :300 (FP32→BF16 CAST_RINT), :66-96 (MulsOnAllRows fp32 域) |
| transpose_quant_batch_mat_mul | nn-matmul | A2A3/A5 | FP8 V 端 dequant：int32 acc 先 Cast fp32（ctInt322Fp32=CAST_RINT）再逐步乘 scale/perTokenScale（LoadDist::DIST_BRC_B32 广播），最后 Cast fp32→half/bf16（ctFp322Half=CAST_RINT NO_SAT），逐步乘不预合并因子 | FP8 分支 V 端 dequant | transpose_quant_batch_mat_mul_asw_kernel_advanced.h:46-48 (ctInt322Fp32 CAST_RINT), :50-52 (ctFp322Half CAST_RINT NO_SAT), :419-462 (VFDoDequant: DataCopy l0cOut→castSrcOutReg→Mul scale→Mul perTokenScale→Cast ctFp322Half) |

> 表覆盖全 28 manifestations（26 算子）。含 attention_update 两变体、grouped_matmul_activation_quant 两变体、indexer_quant_cache 三变体、masked_causal_conv1d_backward 两变体、recurrent_gated_delta_rule 两变体，分别对应不同触发条件。标"未 trace"者为 cluster trace_refs 指向的 file:line 在当前主仓工作树（ops-transformer_AI / ops-nn）中未找到对应源文件（flash_attention_score/basic.cpp、flash_attn/block_cube_dn.h、quant_flash_attn/block_cube_mxfp8.h、scatter_pa_kv_cache_with_k_scale/simt.h、sparse kernel _tiling.cpp、GMM 共享 tiling helper、engr_fetch_grad op_kernel、moe_finalize_routing_v2 op_kernel/base.h、moe_distribute_dispatch_setup/_v3 op_kernel v2.h、flash_attention_score_grad bngs1s2_b.cpp/arch22.cpp、fused/部分 stem 内部行），按 cluster 记录引用，不臆造内容；能定位到等价源（如 mm1IsNZOut 在 experimental tiling 侧）者补实际路径。

## shape 驱动选择（阈值 + 为什么）

| 阈值 | 选 FP32 累加 / 特定 round mode 的条件 | 为什么 |
|---|---|---|
| **累加次数 N ≥ ~3（bf16）或 N×max(value) 接近 65504（fp16）** | VF 内升 FP32 累加 | bf16 ULP 大，3 项累加即可能错最后 1-2 bit；fp16 max=65504，K=512 量级归约必溢出 |
| **gradWeight S*B 可达 512K**（masked_causal_conv1d_backward） | gwAccF32_ FP32 累加器 + 二进制 ws 树 | fp16 max=65504，512K 项累加即便 golden 也 Inf（AC-052 INVALID_REFERENCE） |
| **embedding 反向累加几十上百次**（engr_fetch_grad） | gradSumFp32 FP32 域 Add | bf16/fp16 多次加法的精度损失随累加次数线性放大 |
| **MoE K 路加权累加（6/8 路）**（moe_distribute_combine_teardown） | sumFloatBuf/rowTmpFloatBuf/mulBuf 三个 fp32 buffer | K 路累加精度劣化，与 setup 段量化前的高精度表示一致 |
| **RMSNorm Σx^2 大 N 归约（Dv 高达 512）**（kv_rms / qkv_rms / arn） | fp32 中间累加 + SetCtrlSpr<60>(0) 关溢出 sat | bf16→fp32 累加可能产生 inf/nan 中间值；硬件 sat 误判溢出致整核 nan 传染 |
| **输出 dtype == bf16** | CAST_RINT（禁 CAST_NONE） | bf16 cast 必须显式舍入，CAST_NONE 产垃圾值（AC-011） |
| **输出 dtype == fp16** | CAST_NONE 或硬件默认 round | fp16→fp32 已精确扩展，反向 fp32→fp16 硬件默认 round，NONE 避免二次舍入 |
| **输出 dtype == hifloat8 / 部分 fp8** | CAST_ROUND | fp8 范围窄，匹配 golden 的舍入边界语义 |
| **输出 dtype == fp4（MX-FP4）** | CAST_RINT（base 路径）/ CAST_TRUNC（half→bf16 桥接，刻意） | fp4 量化边界敏感；half→bf16 trunc 是 cann-recipes moe_init_routing 移植语义 |
| **int32 L0C 累加 → dequant**（transpose_quant_batch_mat_mul） | int32→fp32 CAST_RINT + 逐步乘 scale/perTokenScale | 预合并 scale*perTokenScale 在 near-zero 处 max_rel 放大（AC-034） |
| **chunk_gated_delta_rule stateDtype==DT_FLOAT 且 SoC==ASCEND950** | mm1Fp32 FP32-state 路径 | A5 L0C 256KB 撑得住 FP32 C，长序列 state 反复 cast 累积误差大；A2A3 L0C 128KB 装不下，AnalyzeDtype 强制拦 |
| **headDim>256 且 spAlloc>=8**（attention_update） | BroadCast dstShape 限 64 + 带 stride Mul | 一次性广播全 headDim 占满 UB，仅广播 64 再沿 headDim 复用降 UB 峰值 |
| **flash_attention_score D>128** | Bmm2 输出走 GM workspace | UB 承载不下 D>128 的 mm2 输出 |
| **softmax 8-wide 数据**（ring_attention_update） | seqNumLoopMin = REPEAT_NUM_B32(64)/softmaxTailSize 强制 ≥32 行 | 单次搬运不足 256B repeat → Vector 重复指令空转极慢 |
| **dbL0c 触发：baseM*baseN*4*2 ≤ l0cSize**（quant_grouped_matmul_inplace_add） | DB_SIZE=2 双缓冲 L0C | L0C 够才双缓冲掩流水，不够则单缓冲避免溢出（fallback 非性能优化） |
| **L0C 分桶（quant_flash_attn）**：M*S2 与 M*DV 小→L0C/4 | L0C/4 单缓冲留余量给其它；否则 L0C/2 双缓冲 | L0C/4 阈值估算偏大会溢出 |
| **scatter_pa_kv_cache_with_k_scale 索引 total≤INT32_MAX** | 32-bit 实例 2048 线程；否则 64-bit 实例 1024 线程 | 64-bit 索引占更多寄存器，固定 2048 线程会 spill；固定 1024 跑 32-bit 占用率减半 |

## 实现变体对比（A2A3 vs A5 / 算子间差异）

### A2A3 vs A5

| 维度 | A2A3（910B，arch22） | A5（950，arch35） |
|---|---|---|
| L0C | 128KB（`a2a3硬件规格.md`） | 256KB（`a5硬件规格.md`，ini 实测 l0c 翻倍） |
| UB | 192KB（`Ascend910B3.ini: ub_size=196608`） | ~248KB（`Ascend950DT_950x.ini: ub_size=253952`） |
| FP32-state 可行性 | L0C 128KB 装不下 FP32 C，chunk_gated_delta_rule AnalyzeDtype 强制拦（tiling.cpp:360） | L0C 256KB 撑得住，开 mm1Fp32（stage2.h:308-323, tiling.cpp:202） |
| cast API | `Cast(dst, src, RoundMode, count)` 标量 RoundMode 参数（A2A3 老接口） | `MicroAPI::Cast<D,S,CastTrait>` 模板 CastTrait 结构体（RegLayout/SatMode/MaskMergeMode/RoundMode 四字段） |
| round-mode 表达 | RoundMode::CAST_RINT / CAST_NONE / CAST_ROUND 枚举直传 | CastTrait{...,RoundMode::CAST_RINT} 编译期常量，可同时表达 SatMode（NO_SAT/SAT） |
| Reduce | 软件实现 Kahan 补偿求和（mhc arch22 kahanCustom） | SIMD 单指令 Reduce<SUM>（mhc arch35，无需 Kahan） |
| 溢出模式 SPR | 无 SetCtrlSpr<60> 控制 | 入口 SetCtrlSpr<60>(0) 关 sat / 出口恢复（kv_rms/qkv_rms/indexer_quant_cache） |
| 索引宽度 | 无 SIMT 双实例 | 32-bit/64-bit 索引双实例 + 自适应线程数（scatter_pa_kv_cache_with_k_scale simt.h） |

### 算子间差异

| 算子 | FP32 累加位置 | round mode 策略 | 特殊点 |
|---|---|---|---|
| attention_update | L0C 天然 FP32（matmul 内部） | bf16=CAST_RINT / fp16=CAST_NONE 编译期 if constexpr | BroadCast 限 64 + stride Mul 是 UB 保护非精度 |
| chunk_gated_delta_rule | L0C FP32-state 路径（mm1Fp32） | kIsFp32 编译期选 mm1Fp32/mm1Bf16 | 唯一 A5-only FP32-state 路径，长序列 state 累积误差保护 |
| masked_causal_conv1d | VF 内 castTraitB162B32 升 FP32 | 末段 castTraitB322B16=CAST_RINT | W=3 只 2 次加法，fp16 未必溢出但 bf16 精度风险大 |
| masked_causal_conv1d_backward | gwAccF32_ FP32 累加器 + ReduceSum<float> + 二进制 ws 树 | 末段 castTraitB322B16=CAST_RINT NO_SAT 一次回写 | 大 N 归约必溢出预防（AC-052），ws 树 O(kW*log(sLoopCnt)*h) 降 UB 占用 |
| mhc_pre_sinkhorn_backward (arch22) | kahanCustom 跨 c-loop 补偿累加 dBias/dPre | FP32 内部无显式 cast（已在 fp32 域） | arch35 改 SIMD Reduce 不需 Kahan；唯一用 Kahan 的算子 |
| indexer_quant_cache MX-FP8 | yFp32Buf fp32 中间 buffer（InvScale→Quant 两 pass） | castTraitF32toFp8Even=CAST_RINT+NO_SAT，castTraitF32toh8=CAST_ROUND+SAT | fp32 中间避免 fp8 边界双舍入（AC-044） |
| indexer_quant_cache MX-FP4 | 全程 bf16 指数域整型运算（无 fp32 中间） | half→bf16 桥 CAST_TRUNC（刻意），fp4 cast CAST_RINT | 比 MX-FP8 更省 UB（无 fp32 buffer） |
| stem_oam_prep_varlen_q | Cast<float,fp8_e4m3fn_t> CAST_NONE 升 FP32 做 Muls+Add | 末段 Cast<bfloat16_t,float> CAST_RINT | FP8 无原生 vector ALU 链，必须升 FP32 做加权归约 |
| scatter_pa_kv_cache | ReduceMean FP32 中间 | hifloat8=CAST_ROUND，其余=CAST_RINT | 唯一按 hifloat8 单独选 CAST_ROUND 的算子 |
| dense_lightning_indexer_grad_kl_loss | Cube MM4 输出 fp32（MM4_OUT_T） | CastFp32ToOut CAST_FP32_TO_B16=CAST_ROUND+SAT | pingpong UB 掩盖 cast 延迟，DataCopyPad 处理非 32B 对齐尾块 |
| recurrent_gated_delta_rule | arch22 state FP32 内部（stateType==float 时 DataCopy 不 cast） | stateOut/attnOut CAST_RINT（arch22） | g/gk 预算 exp 一次是 cycle 优化非精度 |
| rope_with_sin_cos_cache | BF16 路径升 FP32（f_bf16.h:298 CAST_NONE）做 GatherMask+旋转 | 末段 CAST_RINT 回 BF16（f_bf16.h:356） | FP32 路径（TilingKey=22）无 cast 步骤 |
| inplace_partial_rotary_mul | arch35 Reg::Cast<float,T,castTraitB162B32> 升 FP32（common.h:136） | castTraitB322B16=CAST_RINT 回写（common.h:104） | cluster 记 split_s.h 为 A2A3 路径，工作树无该文件 |
| matmul_all_reduce_add_rms_norm | add_rms_norm.h xFp32Buf/sqxBuf FP32 域 Add | :135 CAST_NONE 入 / :145 CAST_RINT 出 | RMS 平方和累加必升 FP32， GetValue rstd 标量是固有串行点 |
| moe_distribute_combine_teardown | sumFloatBuf/rowTmpFloatBuf/mulBuf 三个 fp32 buffer | :353 CAST_NONE bf16→fp32 入 / :367 CAST_RINT 出 | K 路加权累加精度，UB 占用是 fp32 buffer 主要开销 |
| moe_token_unpermute_with_routing_map_grad | tmpBufferProbGradFp32 fp32 域 Mul/ReduceSum | :258/:147 CAST_RINT 回原 dtype | CAST_NONE 仅用于 float→half 输入侧 cast |
| transpose_quant_batch_mat_mul | VFDoDequant int32→fp32→逐步乘→fp32→half/bf16 | ctInt322Fp32 CAST_RINT / ctFp322Half CAST_RINT NO_SAT | perTokenScale 用 LoadDist::DIST_BRC_B32 按 M 行广播 |
| quant_sparse_flash_mla | Bmm2 输出 Q_T=hifloat8 时 Muls(...,1/16) 反量化 | Cast ROUND 到 BF16 | 非 HIFLOAT8 路径不乘 1/16 |
| kv_rms_norm_rope_cache / qkv_rms_norm_rope_cache_with_k_scale | RMSNorm fp32 中间累加 | SetCtrlSpr<60>(0) 关溢出 sat | 全核 CSR 状态隔离，入口关出口必还原 |
| ring_attention_update | tempFp32Buf1/2 fp32 中间做 softmax 合并/attn 收敛 | softmax 数据按 fp32 域处理 | seqNumLoopMin 强制 256B repeat 是 Vector 流水优化 |
| grouped_matmul_add | L0C 天然 FP32（SetOverflow(1)） | 输出 DT_FLOAT 无 cast | correctness 必需，非可选优化 |
| grouped_matmul_activation_quant | L0C 天然 FP32 | scaleAlg=0 OCP bf16 域 exp / =1 cuBLAS fp32 amax 比例 | 两套精度语义分别对齐 golden |
| moe_finalize_routing_v2 | in-place K 累加（src=yOriginAddr）省 accumulator buffer | FP32 域 Add 后写回同址 | 需 LocalMemBar<VEC_STORE,VEC_LOAD> 保可见性 |
| engr_fetch_grad | gradSumFp32 FP32 域 Add | 入 CAST_NONE / 出 CAST_RINT | inputDtype==outputDtype==FP32 退化为直 Add+直写无 cast |

## 收益

本簇收益是**正确性**（非提速）：

- **消除 AC-011 垃圾值**：bf16 输出强制 CAST_RINT，全簇 attention/posembedding/moe 算子已合规（attention_update、masked_causal_conv1d_backward、recurrent_gated_delta_rule、scatter_pa_kv_cache、stem_oam_prep_varlen_q、rope_with_sin_cos_cache、inplace_partial_rotary_mul、moe_token_unpermute_with_routing_map_grad、moe_distribute_combine_teardown、matmul_all_reduce_add_rms_norm）。
- **消除 AC-052 大 N 归约溢出**：masked_causal_conv1d_backward gradWeight 用 FP32 累加器 + 二进制 ws 树；kv_rms/qkv_rms RMSNorm 用 FP32 中间 + SetCtrlSpr<60> 关 sat，S*B=512K 量级不溢出。
- **消除 AC-044 fp8 边界双舍入**：indexer_quant_cache MX-FP8 用 fp32 中间 buffer 完整保留数值，不经 half bridge。
- **Kahan 补偿求和**：mhc_pre_sinkhorn_backward arch22 跨 c-loop 累加 dBias/dPre，fp32 之上再补 round-off。
- **长序列 state 精度保护**：chunk_gated_delta_rule A5 FP32-state 路径减反复 cast 的累积误差。
- **scaleAlg 正确性**：grouped_matmul_activation_quant scaleAlg=0/1 分别对齐 OCP/cuBLAS golden，cuBLAS 指数向上取整边界不 FAIL。
- **多因子乘序正确性**：transpose_quant_batch_mat_mul dequant 逐步乘 scale/perTokenScale 不预合并，near-zero 处不放大。
- **溢出模式隔离**：kv_rms/qkv_rms/indexer_quant_cache 入口 SetCtrlSpr<60>(0) 出口还原，防 CSR 残留致跨算子精度漂移。
- **附带 UB / 流水保护**：attention_update BroadCast 限 64、flash_attention_score D>128 走 GM workspace、ring_attention_update seqNumLoopMin 强制 256B repeat、dbL0c 条件双缓冲——这些是溢出预防/流水非纯精度，但同属"shape 驱动的正确性/效率选择"。

## 负优化条件

- **scaleAlg 选错**：grouped_matmul_activation_quant scaleAlg=1 cuBLAS 路径若用 OCP 的 bf16 exp 实现，cuBLAS 指数向上取整边界处 max_rel 放大，golden 全量 FAIL。
- **预合并 scale*perTokenScale**（transpose_quant_batch_mat_mul）：省一次标量乘但在 near-zero 处 max_rel 放大（AC-034）；cast round mode 偏离 golden 即 AC-011。
- **删 yFp32Buf 改单 pass x→fp8**（indexer_quant_cache MX-FP8）：省 UB 但 fp8 边界 off-by-1（FP8 范围 448/57344 比 int8 更敏感），且 amax reduce 无法掩盖。
- **bf16 误用 CAST_NONE**：attention_update/moe_token_unpermute/moe_distribute_combine_teardown/matmul_all_reduce_add_rms_norm 若把 fp16 那套 CAST_NONE 套到 bf16 → 大面积 mismatch（AC-011）。
- **gradWeight 改回 fp16 直接累加**（masked_causal_conv1d_backward）：大 S*B case 必溢出（fp16 max=65504），即便 golden 也 Inf。
- **SetCtrlSpr<60> 忘还原或单分支漏 SetCtrlSpr=0**（kv_rms/qkv_rms/indexer_quant_cache）：上溢模式默认开启时 RMS Normal 模式 roundScale 的 Div<float>(inf/zero) 与 Min(scale,inf) 行为漂移，跨算子精度不可复现。
- **dbL0c=1 当优化**（quant_grouped_matmul_inplace_add）：L0C 不足时关双缓冲是 fallback，大 tile 反而是性能损失点。
- **L0C/4 阈值估算偏大**（quant_flash_attn）：L0C 溢出。
- **64-bit 索引固定 2048 线程**（scatter_pa_kv_cache_with_k_scale）：寄存器 spill 性能反降；反之 32-bit 固定 1024 占用率减半。
- **arch22 强开 FP32-state**（chunk_gated_delta_rule）：无 mm1Fp32C（tiling.cpp:202 仅 stateIsFp32 才建）+ L0C 128KB 装不下，AnalyzeDtype 已拦（tiling.cpp:360），强开必崩。
- **MX-FP4 改 fp32 求 amax**：bf16 exp 位提取的位运算优势丧失，cycle 数显著上升。
- **headDim<=256 误走 64 路径**（attention_update）：下取性能但不致错；反向（小 headDim 误广播全宽）会 UB 溢出。
- **moe_finalize_routing_v2 in-place 累加漏 LocalMemBar<VEC_STORE,VEC_LOAD>**：可见性错乱致 Add 读旧值。
- **ring_attention_update seqNumLoopMin 不强制 32 行**：单次搬运不足 256B repeat，Vector 空转极慢。
- **RMSNorm 标量 rstd GetValue 移到 InnerProcess 多 turn 循环外**（matmul_all_reduce_add_rms_norm）：破坏 rstd 时序；反之多行批里仍每行取 scalar 退化为串行。

## debug 失效模式（related_negopt AC-0xx）

| AC 编号 | 模式 | 本簇相关算子 | 机制 |
|---|---|---|---|
| **AC-011** | cast_bf16_roundmode（float→bf16 必须显式舍入，禁 CAST_NONE） | attention_update (decode_update.h:450), masked_causal_conv1d_backward (compute.h:32-37, masked_causal_conv1d_backward.h:423), recurrent_gated_delta_rule (arch22 :301/:307), scatter_pa_kv_cache (:222/:302), stem_oam_prep_varlen_q (:300), rope_with_sin_cos_cache (f_bf16.h:356-363), inplace_partial_rotary_mul (common.h:104/:183), moe_token_unpermute_with_routing_map_grad (prob_not_none_drop_pad_false.h:258 / _true.h:147), moe_distribute_combine_teardown (arch35.h:367), matmul_all_reduce_add_rms_norm (add_rms_norm.h:145), chunk_gated_delta_rule (stage1/stage2/3 CopyOut), indexer_quant_cache (mxfp4_base.h fp4 CAST_RINT) | 本簇所有 fp32→bf16 cast 全部显式 CAST_RINT，是 AC-011 的正确做法；若任一处误用 CAST_NONE 即触发垃圾值 |
| **AC-052** | 低精度大 N 归约 golden 参考溢出 → INVALID_REFERENCE | masked_causal_conv1d_backward (gwAccF32_ + ReduceSum<float> + ws 树, :83/:180-199/:262-388), kv_rms_norm_rope_cache (RMSNorm Σx^2 fp32 累加 + SetCtrlSpr<60> 关 sat) | 本算子设计正确预防此问题：FP32 累加器 + 二进制 ws 树 / 关溢出 sat |
| **AC-044** | int8_dynamic_quant_fp32_preround_half_bridge（fp8 边界双舍入） | indexer_quant_cache MX-FP8 InvScale→Quant two-pass (base.h:233 yFp32Buf, :310-314 Quant 读) | fp32 中间 buffer 规避 half bridge，所有 cast 显式选 trait |
| **AC-034** | fp32_epilogue_multiply_order_relative_error（多因子乘法顺序须对齐 golden） | transpose_quant_batch_mat_mul (VFDoDequant :419-462 int32→fp32→Mul scale→Mul perTokenScale 逐步乘), dense_lightning_indexer_grad_kl_loss (KL Loss epilogue), attention_update (Mul/MulAddDst 加权收敛), recurrent_gated_delta_rule (arch22 MatVecMul+ReduceSum fused state update), chunk_gated_delta_rule (QPrimeCompute/GBKCompute 多因子乘), grouped_matmul_activation_quant (epilogue GELU+多步 fp32 量化乘) | near-zero 元素 max_rel 放大；scaleAlg=1 cuBLAS 多步 Sub/Select/ShiftRights 尤其敏感；预合并 scale*perTokenScale 直接命中 |
| **AC-008** | datacopypad_blocklen_byte_alignment（写回 blockLen 32B 字节对齐截断） | dense_lightning_indexer_grad_kl_loss (DW/DQ/DK cast-out 尾块), masked_causal_conv1d_backward (:468-472/:570-572/:492-495), stem_oam_prep_varlen_q (CopyInQBlock + CopyOutBlock), transpose_quant_batch_mat_mul (CopyX1ScaleFromGm2Ub/CopyX2ScaleFromGm2Ub/CopyDequantResFromUb2Gm asw_kernel_advanced.h:369-399), moe_token_unpermute_with_routing_map_grad (pad_false.h:75/:82 字节 blockLen) | 末段 cast 回 dtype 后 DataCopyPad 写非对齐尾块，blockLen 按实际 processNum 非 processNumPad |
| **AC-003** | dtype_extension_bf16（新增 dtype 须独立 cpp + 分发） | attention_update A2A3 多 dtype 分发 + A5 DTYPE_GO 实例化 | 新增 bf16 路径须独立实例化，否则 round-mode 分治缺失 |
| **AC-045** | mix_multi_entry_function_key_metadata_mismatch | attention_update (多 dtype macro DTYPE_GO / apt entry 双分支), kv_rms_norm_rope_cache (A2A3/A5 双 entry opFile 绑定), grouped_matmul_activation_quant (单 entry 但若加 FP4/dtype 分支须守) | 同源多 entry 的 function-key 与 metadata 不一致 |
| **AC-038** | fetch_eventid_inner_loop_wrap（FetchEventID 放内层循环致 event id 复用/残留） | moe_finalize_routing_v2 (fp_db.h:283-379 K 内循环固定 EVENT_ID0-3), moe_token_unpermute_with_routing_map_grad (prob_not_none_drop_pad_false.h:65-69 8 个固定 event id + :346-353 收尾 WaitAll), mhc_pre_sinkhorn_backward (arch35 one_stage.h:358-390 多 flag + deterministic.h:834), stem_oam_prep_varlen_q (AllocEventID<MTE2_S> 全局固定) | 长内层循环持续 FetchEventID 可能 event id 复用/状态残留致 timeout/hang |
| FLOAT_OVERFLOW_MODE_CTRL save/restore | 入口保存 oriOverflowMode=GetCtrlSpr<60,60>()，全模式 InitBuffer 后强制 SetCtrlSpr<60,60>(0) 关浮点上溢饱和，出口还原 | indexer_quant_cache all 6 branches (base.h:44 + kernel cpp:52/:84), kv_rms_norm_rope_cache_apt.cpp:27/:32/:52, qkv_rms_norm_rope_cache_with_k_scale_apt.cpp:34/:36/:51 | 若忘记还原或单分支漏 SetCtrlSpr=0：上溢模式默认开启时 Normal 模式 roundScale 的 Div<float>(inf/zero) 与 Min(scale,inf) 行为漂移，跨算子精度不可复现；是必要的全局 CSR 状态隔离 |

## 硬件约束（ini 真值）

来源 `./AscendC_platform/*.ini` + `ascendc-hardware/a2a3硬件规格.md` / `a5硬件规格.md`：

| 资源 | A2A3（910B，arch22） | A5（950，arch35） | 本簇影响 |
|---|---|---|---|
| L0C | 128KB | 256KB（翻倍） | A2A3 L0C 128KB 限 BF16 C（chunk_gated_delta_rule 不能开 FP32-state）；A5 256KB 可 FP32 C |
| UB | 192KB（`Ascend910B3.ini: ub_size=196608`） | ~248KB（`Ascend950DT_950x.ini: ub_size=253952`） | FP32 中间 buffer 占 2x bf16，UB 预算决定能否开 FP32 累加（stem_oam B*D*4=64KB FP32 vs 16KB FP8；moe_distribute_combine_teardown 三个 axisH*4 fp32 buffer 在 A3 UB 192KB 上很紧） |
| L1 | 512KB（`Ascend910B3.ini: l1_size=524288`） | 512KB（`Ascend950DT_950x.ini: l1_size=524288`） | dbL0c 条件双缓冲阈值与 L0C 关联，非 L1 |
| L0A/L0B | 64KB | （A5 见 a5硬件规格） | flash_attn L0A/L0B BufferManager 64KB 内复用 |
| Fixpipe intrinsic | `Intrinsic_fix_pipe_l0c2out\|f32,s32,f16`（`Ascend910B3.ini:142`） | `Intrinsic_fix_pipe_l0c2out`（`Ascend950DT_950x.ini`） | L0C→OUT 支持 f32/s32/f16，FP32 累加结果可直接 fixpipe；transpose_quant int32 L0C→fp32 也走此通路 |
| CV_EXEC_RATIO | A2A3=5 | A5=4 | bsa_select_block_mask 自适应，UB 192KB 限 block 数行预算 |
| MTE2_MIN_LOAD_SIZE_V120 | 64KB | 64KB | grouped_matmul_activation_quant GetDepthWithHighBW depth 对齐上限；ring_attention REPEAT_NUM_B32=64 对应 256B repeat |
| 溢出模式 SPR (CtrlSpr<60>) | 无 | 有 | kv_rms/qkv_rms/indexer_quant_cache 入口 SetCtrlSpr<60>(0) 关 sat / 出口还原，A2A3 无此控制 |
| 索引宽度 | — | SIMT 支持 32/64-bit 索引双实例 | scatter_pa_kv_cache_with_k_scale THREADS<IDX_T> 自适应线程数 |
| Vector Reduce | 软件 Kahan 补偿 | SIMD 单指令 Reduce<SUM> | mhc arch22 kahanCustom vs arch35 Reduce，决定是否需补偿算法 |

> L0C/L0A/L0B 的精确字节数以 `AscendC_platform/*.ini` 的 `l0_[abc]_size` 字段为准（A2A3 见 `a2a3硬件规格.md`：L0C=128KB / L0A/L0B=64KB；A5 见 `a5硬件规格.md`：L0C=256KB）。`ub_size` 直接读 ini 整数。
