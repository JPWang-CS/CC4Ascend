# AC-027 fp16x2_double_fp16_matmul_precision（fp16 MARE 墙）

## pattern 本质（根因）

V220 `Mmad` 只接受 2-byte 操作数（fp16/bf16），L0C 以 fp32 累加。当算子语义里 **reference 把某个 matmul 操作数当 fp32 用**（典型：antiquant 反量化后的 `w_dq = (weight+offset)*scale` 在 reference 是 fp32；或 HF32 模式下 fp32 权重 round 到 bf16 尾数进 L0B），而 kernel 受硬件约束只能把它存成单个 fp16/bf16 时，**该操作数的 2-byte rounding 是唯一 kernel-引入误差源**，会在小幅/相消输出元素上把 MARE 推到物理上限。

判据：`ideal_fp16_MARE ≈ kernel_MARE >> 10·eps`，而 `fp16x2_MARE << 10·eps`（fp16 `eps≈0.000977`，10·eps≈0.00977；bf16 `eps≈0.0078`，10·eps≈0.078）。

**修复（已验证）= fp16×2 / double-single**：把高精度操作数拆成 hi（round-nearest）+ lo（residual）两个 fp16，做两次 Mmad 累加进同一 L0C(fp32)：

```cpp
// vector 侧拆分（fp32 操作数 → hi + lo）
Cast(wHi,  wF32, CAST_RINT);     // hi = round_to_fp16(w_dq)
Cast(wHiF, wHi,  CAST_NONE);     // hi 回 fp32
Sub (wF32, wF32, wHiF);          // residual = w_dq - hi
Cast(wLo,  wF32, CAST_RINT);     // lo = round_to_fp16(residual)
// cube 侧共享 l0a(x)，对 hi/lo 各做一次 Mmad 累加进同一 L0C
Mmad(l0c, l0a, l0b_hi, {... init=firstChunk});   // x @ w_hi
Mmad(l0c, l0a, l0b_lo, {... init=false});        // + x @ w_lo
```

`x@w_hi + x@w_lo = x@(w_hi+w_lo) ≈ x@w_dq_fp32`，每个 fp16×fp16 积在 L0C 精确累加 → 逼近 fp32。代价：cube matmul 翻倍 + workspace 2x（hi/lo）。**只对精度瓶颈操作数拆**；已是 fp16/bf16 且与 reference 同值的操作数（如输入 x）不必拆。bf16 输入经 pybind `x.to(at::kHalf)` 无损转 fp16（值域内 bf16 ⊂ fp16）统一走 fp16 kernel。

代表实证：`weight_quant_batch_matmul_v2_antiquant` MARE 0.039(=ideal-fp16) → ~5e-5，22/22 精度 PASS + 性能门 PASS（最差 1.26x）。当前 AC-027 命中的两个算子尚未实测触墙，属高危及理论命中点。

## 跨算子命中点

| 算子 | 类 | 命中分支 file:line | 失效模式 / 触发条件 |
|---|---|---|---|
| grouped_matmul_add | gmm | `op_kernel/grouped_matmul_add.cpp:393` `SetOverflow(1)`（L0C fp32 累加）；`op_host/grouped_matmul_add_def.cpp:46-53` 输出 `DT_FLOAT` | 当前非量化路径不触墙（L0C fp32 累加、输出 fp32）。若未来扩 antiquant/quant 变体引入 fp16 操作数，该操作数的 2-byte rounding 即成唯一误差源。同目录量化变体 `grouped_matmul_activation_quant` / `quant_grouped_matmul_dequant` / `grouped_matmul_swiglu_quant(_v2)` / `quant_grouped_matmul_inplace_add` 须按本 pattern 查证（weight 反量化 w_dq 进 L0B 时是否丢 fp32 精度） |
| mhc_pre_sinkhorn | mhc（fused RmsNorm + 3-way linear projection H_pre/H_post/H_res + sigmoid gating + h_in reduction + iterative Sinkhorn；CV-fused，AIC 算 x@phi、AIV 做 cast/rmsnorm/reduce/iterate） | cube matmul x@phi HF32 模式：`op_kernel/mhc_pre_sinkhorn_cube_compute.h:468` `SetHF32Mode(1)` / arch35 `op_kernel/arch35/mhc_pre_sinkhorn_cube_compute_arch35.h:86`；phi 经 `DataCopy` 进 L1B（`:215`），`Mmad` at `:438`；HF32 关闭 `:482` / arch35 `:240` | HF32 模式下 phi（fp32 权重）round 到 bf16 尾数进 L0B。Sinkhorn 迭代放大近零相消（`normOut = softmax/sum` 交替）。若 normOut/sumOut 上 MARE 失败且 `mismatch 0%` 但 `max_rel` 高，疑 HF32 L0B 舍入墙。诊断：golden 把 phi round 到 bf16 再 matmul，若 MARE 与 kernel 实测相等即 HF32 墙。修候选：phi 拆 fp16x2（hi+lo 两次 Mmad）。尚未实测触墙但 Sinkhorn 迭代相消属高危 |

## 判据信号

识别特征（同时满足多条即高度怀疑本 pattern）：

- `basic` PASS，`all` 仅剩部分 general case FAIL。
- 失败 case **`mismatch: 0.00%` 却 FAIL**：逐元素小值容差全过，MERE(mean) 远低于阈值，**MARE(max) 超 `10·dtype_eps`**。
- MARE 随 K 增大而增大（相消放大）。
- **ideal-fp16 隔离仿真相等**：把 reference 的 fp32 操作数主动 round 到 fp16 再 matmul，得到的 MARE 与 kernel 实测几乎相等 → kernel 已到 fp16 物理极限、不是 bug。同时算 `fp16x2` 仿真（hi=round-nearest、lo=residual、y=x@hi+x@lo）确认能过阈值再动手。

排除信号（不是本 pattern，转其他）：

- `mismatch` 非 0 或 `max_abs` 明显超容差 → 查 layout / DataCopy / workspace / tail。
- int8/round 边界 ±1 偏差 → 量化 round pattern。
- bf16 cast 出垃圾值 → AC-011 cast_bf16_roundmode。
- 多因子 fp32 乘序 near-zero `max_rel` 放大 → AC-034 fp32_epilogue_multiply_order（本 pattern 卡 MARE 绝对上限，AC-034 卡 relative-only）。
- 大 K int32 acc > 2^24 cancellation → 先做 candidate/golden-CPU/golden-NPU/fp64 四向对比，排除 golden-NPU rounding artifact。

## 规避

1. **先隔离仿真确认是 fp16 物理极限再上 fp16×2**：`ideal_fp16_MARE ≈ kernel_MARE` 才动手；不相等说明 kernel 另有 bug，翻倍 cube 治不了。
2. **只拆精度瓶颈操作数**：已是 fp16/bf16 且与 reference 同值的操作数（典型输入 x）不拆；只拆 reference 当 fp32、kernel 被压成 2-byte 的那个（antiquant w_dq / HF32 权重 phi）。
3. **不得借精度改语义**：fp16×2 是逼近 reference 的 fp32，不是改数学定义。
4. **核容量与性能门**：拆分后 Mmad 次数、L1/L0 buffer、workspace 都翻倍，须重核 UB/L1 容量与性能门（weight_quant 实测最差仍 1.26x，可接受）。
5. **统一走 fp16 kernel**：bf16 输入经 `x.to(at::kHalf)` 无损转 fp16（值域内 bf16 ⊂ fp16），避免维护 bf16 fp16×2 双路径。
6. **HF32 路径优先评估**：HF32 本身已是 round-to-bf16 尾数的精度压缩（A2A3 arch22 无 HF32 时等价于 fp32→bf16 强压），Sinkhorn 类迭代相消算子上 HF32 墙风险高于一般 matmul，立项前先做 ideal-bf16 仿真。

## 关联技巧互引

- **AC-024 cast_bf16_roundmode（负优化）/ bf16 路径 cube 中间量用 fp16** — 强一档的对照：AC-024 只换一档精度（bf16→fp16，~8× 误差），治 bf16 off-by-1；本条加一次 Mmad 换 ~fp32（~20+ 有效尾数位），治 fp16 MARE 墙。需要 near-fp32 上本条，跨一档用 AC-024。
- **AC-034 fp32_epilogue_multiply_order（负优化）** — 同为 `mismatch 0% 却 FAIL`，但 AC-034 是乘序导致的 relative-only 放大（`max_abs` 极小），本条是操作数 2-byte rounding 的绝对 MARE 墙。先排 AC-034（乘序对齐）再排本条（操作数精度）。
- **AC-011 cast_bf16_roundmode（负优化）** — cast round mode 选择。fp16×2 的 hi/lo 拆分用 `CAST_RINT`（round-nearest），与本 pattern 同点出现时先定 round mode 再定是否拆。
- **X15-fp32-accumulate-cast-roundmode** — fp32 累加 + cast round mode。fp16×2 的 hi 拆 `CAST_RINT`、lo 拆 residual 再 `CAST_RINT` 是 X15 在拆分场景的具体落地。
- **AC-016 dynamic_pergroup_b_quant（负优化）** — pergroup 动态量化。pergroup/antiquant weight 反量化 w_dq 进 L0B 是本 pattern 在 quant GMM/MoE 上的高发子集（weight_quant 即 antiquant 代表）。
