<!-- 生成物：由 scripts/apply_patches.py 从 vendor/ + patches/overlay/ 重建。
     直接改本文件会被下次重跑静默抹掉——build/ 每次都是 rmtree 后全量重建。
     要改就改 vendor/ 原文、patches/overlay/ 整文件替换，或 apply_patches.py 的变换规则。 -->
# AC-027：fp16×2(double-fp16) 拆分权重消除 weight-antiquant matmul 的精度墙

- 状态：已采纳
- 命中次数：1
- 有效修复次数：1
- 适用阶段：阶段三正确性（精度边界）

## 适用场景

V220 `Mmad` 仅接受 2-byte 输入（fp16/bf16），L0C 累加 fp32。当算子语义里 **reference 用 fp32 的某个 matmul 操作数**（如 antiquant 反量化后的 `w_dq = (weight+offset)*scale` 在 reference 里是 fp32），而 kernel 只能把它存成单个 fp16/bf16 时，**该操作数的 2-byte rounding 是唯一 kernel-引入误差源**，会在小幅/相消输出元素上触 MERE/MARE 上限。代表：`weight_quant_batch_matmul_v2_antiquant`。典型信号：

- **全部 case mismatch 0.00% 但 FAIL**：逐元素小值容差全过，MERE(mean) 远低于阈值，**MARE(max) 超 `10×dtype_eps`**（fp16 0.00977 / bf16 0.078）。
- MARE 随 K 增大而增大（相消放大）。
- 隔离仿真：把 reference 的 fp32 操作数**主动 round 到 fp16** 再 matmul，得到的 MARE **与 kernel 实测几乎相等** → 说明 kernel 已到 fp16 物理极限、不是 bug，需要更高有效精度。

判据：`ideal_fp16_MARE ≈ kernel_MARE >> 10·eps`，而 `fp16x2_MARE`（见下）`<< 10·eps`。

## 已验证修复（weight_quant，22/22 精度 PASS，MARE 0.039→~5e-5，真机）

**fp16×2 / double-single：把高精度操作数拆成 hi + lo 两个 fp16，做两次累加 matmul。**

反量化侧（vector），w_dq 的 f32 值拆 hi(round-nearest) + lo(residual)：
```cpp
Cast(wHi,  wF32, CAST_RINT);          // hi = round_to_fp16(w_dq)
Cast(wHiF, wHi,  CAST_NONE);          // hi 回 f32
Sub (wF32, wF32, wHiF);               // residual = w_dq - hi
Cast(wLo,  wF32, CAST_RINT);          // lo = round_to_fp16(residual)
// 写 wHi -> wDqGm_, wLo -> wDqLoGm_(workspace 2x)
```
cube 侧，**共享 l0a(x)，对 hi/lo 各做一次 Mmad 累加进同一 L0C(fp32)**：
```cpp
Mmad(l0c, l0a, l0b_hi, {... init=firstChunk});   // x @ w_hi
Mmad(l0c, l0a, l0b_lo, {... init=false});         // + x @ w_lo
```
另一操作数（x）保持 fp16 即可：x 本就是 fp16/bf16，与 reference 同值；**bf16 输入在 pybind `x.to(at::kHalf)` 无损转 fp16**（值域内 bf16 ⊂ fp16），统一走 fp16 kernel。`x@w_hi + x@w_lo = x@(w_hi+w_lo) ≈ x@w_dq_fp32`，每个 fp16×fp16 积在 L0C 精确累加 → **逼近 fp32**。

效果：MARE 从 0.039(=ideal-fp16) 降到 ~5e-5，**同时过 fp16(0.00977) 与 bf16(0.078) 阈值，留巨大余量**。代价：cube matmul 翻倍 + workspace 2x（hi/lo），实测性能门仍 PASS（weight_quant 最差 1.26x）。

## 与 AC-024 的区别（强一档）
AC-024「bf16 路径 cube 中间量用 fp16」只是**换一个精度档**（7→10 尾数位，~8× 误差），治 bf16 的 bit_exact off-by-1。本条 **fp16×2 加一次 matmul 换 ~fp32**（~20+ 有效尾数位），治的是 **fp16 路径本身的 MARE 墙**（连 2^-10 阈值都过不去的小值相消）。需要 near-fp32 时上 fp16×2；只需跨 bf16→fp16 一档时用 AC-024。

## 诊断方法（可复用）
- **mismatch 0% 却 FAIL** 是关键信号：先读 `PRECISION_SPEC §3/§4`（MERE<T ∧ MARE<10T，小值 §5 排除）确认卡的是 MARE。
- **ideal-fp16 仿真**：`(x.half().float() @ wf.half().float())` vs fp32 golden 的 MARE，与 kernel 实测对比；相等 = 物理极限、上 fp16×2；不等 = kernel 另有 bug。
- 同时算 `fp16x2` 仿真（hi=wf.half, lo=(wf-hi).half, y=x@hi+x@lo）确认能过阈值再动手。

## Guardrail
- 先用隔离仿真确认是 fp16 极限再上 fp16×2，别盲目翻倍 cube。
- 拆分只对**精度瓶颈操作数**做；已是 fp16/bf16 且与 reference 同值的操作数（如本例的 x）不必拆。
- workspace、L1/L0 buffer、Mmad 次数都翻倍，注意 UB/L1 容量与性能门。
- 不得借口精度去改算子数学语义；fp16×2 是逼近 reference 的 fp32，不是改语义。

## 证据来源
- `history_tasks/weight_quant_batch_matmul_v2_antiquant`（2026-06-08）：MARE 0.039→~5e-5，22/22 精度 PASS + 性能门 PASS（duration-only 22/22≥0.9x，最差 1.26x，最大 4.71x）。
- 关联：AC-024（bf16→fp16 中间量，本条强一档）、AC-025 / AC-026（同算子的归约截断与 int8 UB padding 修复）。
