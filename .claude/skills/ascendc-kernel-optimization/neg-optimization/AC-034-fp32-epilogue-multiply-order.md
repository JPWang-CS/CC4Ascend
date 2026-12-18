# AC-034 fp32_epilogue_multiply_order_relative_error（AC-034）

## pattern 本质

fused epilogue 里有多个 fp32 因子串行乘一个累加值（典型形态 `int32_acc * scale[g,n] * perTokenScale[row] * logit[row]`，或 PFA softmax 端 `scale_value * QK^T / sqrt(d) * deq_scale * pertoken`）。FP32 乘法**不满足严格结合律**，下面两种数学等价的写法舍入路径不同：

```text
(int32 * scale) * (perTokenScale * logit)      // kernel 为少一次标量乘，预合并因子
((int32 * scale) * perTokenScale) * logit      // golden 逐步乘
```

两者每个元素绝对差只有 `1e-6` 量级，但在 reference 接近 0 的元素上，`max_rel = |cand - ref| / |ref|` 被分母放大到 `1e-2..1e-1`，触发 relative-error 判据 FAIL，即便 `mismatch = 0.00%`。

根因不是 layout、不是 atomic、不是 workspace、不是 DataCopy——是**乘序**。凡是为省一次标量 multiply 把多个 fp32 因子预先乘成标量再作用到向量、或把 golden 的逐步乘重排成更省寄存器的顺序，都可能踩。910B2/A2A3 与 A5 MicroAPI 上数值行为一致（同 IEEE-754 fp32 round-to-nearest-even），跨架构迁移不能作为换乘序的借口。

> golden-artifact 变体（重要边界）：大 K int8/quant GMM（int32 acc > 2^24）在 cancellation/near-zero 元素上，candidate 可能比 torch-golden **更精确**——`candidate == golden-on-CPU` 精确相等，而 `golden-on-NPU` 自身有 fp32 舍入偏差，`|cand − fp64exact| < |gold_npu − fp64exact|`。此时临界 MARE 是 golden-NPU-rounding artifact，不是 kernel bug。用 candidate / golden-CPU / golden-NPU / fp64-exact 四向对比识别，**不得放宽 tolerance 或改 reference**；deterministic-reduction 可消 atomic-order 方差作稳定器。

## 跨算子命中点

| 算子 | 类 | 命中分支 file:line | 失效模式 |
|---|---|---|---|
| grouped_matmul_activation_quant | gmm | epilogue `VFDoActivationAndQuantForMX`（GELU + 多步 fp32 量化乘 scale→perToken→cast 到 FP8）；scaleAlg=1 走 `ComputeScalecuBLAS`/`ComputeMaxExpcuBLAS` 多步 Sub/Select/ShiftRight，scaleAlg=0 走 `ComputeScale`/`ComputeMaxExp` | golden.py 乘序与 kernel 不一致时 near-zero 元素 `max_rel` 放大；scaleAlg 选错整体与 golden 不符（尤其 cuBLAS 指数向上取整边界） |
| attention_update | attention（AttentionUpdate / SP 域 logsumexp 合并） | `decode_update.h:422` Mul；A5 regbase `MulAddDst` 加权收敛 | 加权收敛 `lse_exp * v` 多因子乘序偏离 golden，near-zero 权重上 `max_rel` 放大 |
| chunk_gated_delta_rule | attention（chunked linear-attention / gated delta rule；CV-fusion，AIC+AIV 1:2 paired） | stage1 `QPrimeCompute` / `GBKCompute` 多因子乘（scale × gCumExp × q） | 多因子乘序与 golden 不齐，near-zero 放大 `rel_err` |
| dense_lightning_indexer_grad_kl_loss | attention | KL Loss epilogue（`loss = Σ KL` 内部乘法顺序） | loss 累加前 epilogue 乘序偏离 golden，near-zero 概率差上 `max_rel` 放大 |
| prompt_flash_attention（softmax 端） | attention | FA softmax `QK^T` epilogue：`scale_value * QK^T / sqrt(d) *（可选 deq / pertoken）` 多因子 | near-zero 参考上相对误差被放大，`mismatch 0%` 仍 FAIL |
| prompt_flash_attention（mm2 端） | attention | softmax-mm2 epilogue（`exp(score) * V` 输出端，arch22 高阶 API 写回）：`deq_scale2` / `quant_scale2` 多因子乘序 | 输出端多因子乘序与 golden 不一致，near-zero 放大 |
| recurrent_gated_delta_rule | attention | `recurrent_gated_delta_rule.h:270-308` arch22 MatVecMul + ReduceSum fused state update and attn output | state/attn 收敛多因子乘序偏离 golden |
| sparse_flash_mla_grad | attention | sparse_flash_mla_grad epilogue | 反传 epilogue 多因子乘序偏离 golden |
| dual_level_quant_batch_matmul | nn-matmul（二级量化 mxfp4 GEMM，CV-fusion 1C2V） | `vf.h:99-120` `MulDoubleAdd`（cTmp·cFp32 再 x1L0·x2L0 再 `MulAddDst`），乘序固定于 `vf.h:102-103`/`:145`；`vec_compute.h:306-322` 按 `isLastKLoop` 选 `<float>`/`<yType>` 路径 | cTmp（cube L0C fixpipe fp32 partial，MX 已 apply）+ cFp32（K 方向跨 group 累加）多因子串行乘累加；golden 预合并 `x1L0*x2L0` 而 kernel 逐步乘（或反之）即踩 |
| fused_quant_mat_mul | nn-matmul（quant batch matmul + epilogue activation） | 反量化 epilogue：`x1@x2 * x2Scale * x1Scale [+bias]` | `(int32*scale)*(pertoken*logit)` vs `((int32*scale)*pertoken)*logit`，`max_abs~1e-6` 但 `max_rel` 放大；epilogue 按 golden.py `scale→perTokenScale→(bias/logit)` 逐步乘，不预合并标量因子 |
| quant_batch_matmul_inplace_add（QBMMIA） | nn-matmul（quant matmul + inplace add fusion；A5-only cube basic-API / Blaze-Tensor-API） | HIF8 T-T 路径（per-tensor）与 MX 路径：cube 内 fixpipe 做 `scale1·scale2·acc` 三因子乘 | kernel 预合并 `(scale1*scale2)` 再乘 acc，golden 用 `(acc*scale1)*scale2`，near-zero yRef（inplace add 后尤其敏感）`max_abs~1e-6` 但 `max_rel` 放大；修：按 golden 逐步乘不预合并 |
| transpose_quant_batch_mat_mul | nn-matmul（FP8/MXFP8/HIFP8 quantized BMM with transpose-axes） | `asw_kernel_advanced.h:448-454` V 端 dequant `VFDoDequant`：`int32_acc * scale[N] * perTokenScale[M]` | 当前逐步乘（Mul scaleOut → Mul ptScale）未预合并，与 golden 顺序一致；风险：为省一次标量乘预合并 `scale*perTokenScale` 即 near-zero `max_rel` 放大；规避：保持逐步乘不重排 |
| mhc_post | mhc | `mhc_post.h:185-190` `DoMulAndAdd`/`ComputeCopyOut`：`Muls(hOut,hPost)` 在前、`Axpy(x_j,hRes_j)` 链累加在后；regbase `MulAddDst` 累加到 `outRegFloat`（`regbase.h:256-260`） | `out = Muls(hOut,hPost) + Σ Axpy(x_j,hRes_j)`，golden 先 Axpy 后 Mul 即 near-zero `max_rel` 放大；bf16 输入经 fp32 累加回写，临界 case 须对齐 golden 顺序 |
| mhc_pre_sinkhorn | mhc（fused RmsNorm + 3-way linear projection H_pre/H_post/H_res + sigmoid gating + h_in reduction + iterative Sinkhorn） | `base.h:508`/`:596` `ProcessPre`/`ProcessPost`：`Muls(mix,scale) → Add(bias) → Sigmoid → Adds(eps)`；`ProcessY` broadcast-mul 后 reduce；aclnn doc `:31-37` 定义 rmsnorm→`alpha*(x'@phi)+bias`→sigmoid→`+eps` | golden 把标量 `alpha` 乘重排到 rsqrt broadcast 之前/之后，near-zero hPre/hPost 绝对差微但 `max_rel` 放大；须 golden 乘序与 `MulABLastDimBrcInline(rsqrt)→Muls(scale)→Add(bias)` 严格对齐 |
| mhc_sinkhorn_backward | mhc | `simd.h:301-302` `CalcSoftmaxBackward` 末尾 `grad_input=(grad-dot_prod)·norm`，先 Sub 再 Mul | 与 forward softmax 反向 jacobian 一致；颠倒为 `norm·(grad-dot_prod)` 或合并成 FMA，fp32 大动态范围（norm→0 或 dot_prod→grad）末位 ULP 漂移；精度擦边 FAIL 按此 pattern 查 epilogue 顺序 |
| rotary_position_embedding（RoPE） | posembedding | `y = x*cos + x_rotate*sin` 两项乘加，bf16/half 提升到 fp32 计算；MicroAPI `BatchHalfAlignVF` 内部乘加 | golden `(x*cos)+(x_rotate*sin)`，kernel 预合并因子或换序，near-zero 输出 `max_rel` 放大；微 API 内部乘加顺序须对齐 golden |

## 判据/信号

识别特征（同时满足多条即高度怀疑本 pattern）：

- `basic` PASS，`all` 只剩部分 general case FAIL（碰撞/边界 case 已过）。
- 失败 case `mismatch: 0.00%`（逐元素完全相同集合，仅数值微差）。
- `max_abs` 极小，典型 `1.91e-6 .. 3.81e-6` 量级。
- `max_rel` 因 reference 接近 0 达 `1e-2 .. 1e-1`。
- 数学公式等价，但 kernel 把多个标量因子预先相乘后再作用到向量（或反向：golden 预合并、kernel 逐步乘）。
- 改 layout / DataCopy / workspace / tail 都不动 `max_abs`。

排除信号（不是本 pattern，转其他）：

- `mismatch` 非 0 或 `max_abs` 明显超容差 → 查 layout / DataCopy / workspace / tail。
- int8/round 边界 ±1 偏差 → AC-015 或对应量化 pattern。
- bf16 cast 垃圾值 → AC-011。
- 大 K int32 acc > 2^24 的 cancellation → 先做 candidate/golden-CPU/golden-NPU/fp64 四向对比，排除 golden-artifact。

## 规避

正向写 kernel 的纪律：

1. **核对 golden 顺序优先**：打开 golden.py（只读，已冻结），确认 reference 的实际运算顺序，AIV epilogue 按 reference 顺序**逐步乘**，不为省一次标量 multiply 预合并因子。
2. **不重排乘序换寄存器/指令数**：把 `a*b*c*d` 重排成 `(a*b)*(c*d)` 看似等价且省一次乘，但舍入路径变，near-zero 上 `max_rel` 放大。优化指令数走别处（融合 cast、消除冗余 CopyIn、L1 residency 等）。
3. **scaleAlg/算法路径分治对齐**：epilogue 有多算法路径时（如 GMM `scaleAlg=0` OCP vs `scaleAlg=1` cuBLAS，前者 `ComputeMaxExp`/`ComputeScale` bf16 直取 exp 掩码、后者 `ComputeMaxExpcuBLAS`/`ComputeScalecuBLAS` fp32 amax/dtypeMax 比例），每条路径**分别**向对应参考实现对齐，不要假设二者数值一致。
4. **修复回归顺序**：先回跑原 FAIL case，再回跑 all correctness；不要在 basic PASS 后直接收。
5. **不为 relative-only 失败上重武器**：不要为这种失败引入完整 contrib workspace、second finalize、降精度绕过、放宽 tolerance——这些都治不了乘序错。
6. **golden-artifact 变体不得改 reference**：若四向对比显示 candidate 比 golden-NPU 更精确，保持 reference，标 golden-NPU rounding artifact，可叠 deterministic-reduction 消 atomic-order 方差。

## 关联优化技巧

- **X15-fp32-accumulate-cast-roundmode** — fp32 累加 + cast round mode 选择。本 pattern 是其上游：先保证乘序对齐，再谈 cast 的 round mode（`CAST_RINT` / `CAST_NONE`）。attention_update `decode_update.h:448` 的 bf16/fp16 cast round mode 即 X15 的命中点。
- **X04-quant-fold-into-cube** — 量化折叠进 cube fixpipeline。当 scale 是标量/pertoken 时折叠可省一次 V 乘，但折叠改变了乘序，须核对 golden 是否同样折叠；不折叠时落到 V epilogue 多因子乘（即本 pattern 的典型现场）。
- **X13-online-softmax-streaming-lse** — online softmax 流式 LSE。PFA softmax 端的 scale_value 多因子乘与本 pattern 直接相交：LSE 流式合并的乘序须与 golden 一致。
- **AC-011 cast_bf16_roundmode**（负优化）— bf16 cast round mode。本 pattern 的 mm2/epilogue 输出 cast 落地时常与 AC-011 同点出现，先排乘序再排 round mode。
- **AC-016 dynamic_pergroup_b_quant**（负优化）— pergroup 动态量化。pergroup scale 的多因子乘序是本 pattern 在 quant GMM 上的高发子集。
