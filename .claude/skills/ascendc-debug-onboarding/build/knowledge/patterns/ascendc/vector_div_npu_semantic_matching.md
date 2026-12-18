<!-- 生成物：由 scripts/apply_patches.py 从 vendor/ + patches/overlay/ 重建。
     直接改本文件会被下次重跑静默抹掉——build/ 每次都是 rmtree 后全量重建。
     要改就改 vendor/ 原文、patches/overlay/ 整文件替换，或 apply_patches.py 的变换规则。 -->
# AC-015：向量 Div 近似倒数与标量 IEEE 除法的语义差异

- 状态：候选
- 命中次数：2
- 有效修复次数：2
- 误用次数：0
- 适用阶段：AscendC

## 适用场景

AscendC kernel 实现 per-token dynamic quantization（absmax -> scale -> x/scale -> round -> int8）时，需要与 PyTorch torch NPU 参考实现的除法+舍入行为精确匹配。特别是当验证使用 max relative error 门限且 K 维度较大（K>=64）时，微小的除法精度差异会在 int8 matmul 后被放大。

## 典型现象

- fp16 case 在 half-tie 附近出现 int8 量化值 +/-1 偏差，最终 out 差异约 0.02~0.03
- bf16 case 出现 0.03~0.06 的 max relative error，虽在容差内但逼近阈值
- 或者在更严格的 bit-exact 验证下，int8 量化值出现 +/-1 偏差集中在 0.5 舍入边界
- 使用标量逐元素 IEEE fp32 除法反而精度更差（与直觉相反）

## 常见原因

AscendC 向量单元的 Div 指令使用 reciprocal approximation（近似倒数乘法）而非 IEEE 754 精确除法。PyTorch 在 NPU 上执行 `torch.round(x / scale)` 时同样使用 NPU 向量单元，因此 reference 输出本身就包含了 reciprocal approximation 的舍入特征。

如果 kernel 使用标量 GetValue/SetValue 逐元素 IEEE fp32 除法，其结果在 0.5 舍入边界附近会与 reference 产生 systematic offset，因为 IEEE 精确除法的结果可能落在 0.5 的不同侧。K 越大，int8 matmul 累加这些 +/-1 偏差越多，最终输出误差越大。

## 修复清单

1. 将标量逐元素除法替换为向量化 `Div(dst, src0, src1, count)` 或 `Div(dst, src, scalar, count)`
2. 使用 `Round` 或 `Cast(dst, src, CAST_RINT, count)` 执行 banker's rounding，而非手动实现 round
3. 使用 `Mins` / `Maxs` 执行标量 clamp 到 [-127, 127]，然后 `Cast` float->int8
4. 确保整条量化路径（div -> round -> clamp -> cast）全部在向量单元上执行，与 torch NPU 语义一致

## 反例和不适用场景

- 当 reference 是 CPU 计算（使用 IEEE fp32 精确除法）时，kernel 反而应该用标量精确除法或更高精度补偿
- 当验证门限足够宽松（如只检查 mismatch% 而不检查 max relative error）时，两种方式差异可能不影响 PASS
- fp16 输入场景下差异不一定可见；但如果输入和 scale 让 `x / scale` 落在 0.5 tie 附近，仍可能出现 +/-1 int8 偏差
- 不适用于非量化场景的普通除法（普通浮点计算通常不需要 bit-exact 匹配）

## 证据来源

- quant_grouped_matmul_dequant_dynamic_pertoken (2026-06-02): 初始使用标量逐元素 IEEE 除法，bf16 case 仍有 0.03~0.06 relative error；改为向量 Div + Cast(CAST_RINT) 后 22/22 全 PASS，fp16 zero error，bf16 max REL=0.06（远低于阈值 0.078）
- quant_batch_matmul_v4_gb_dynamic_pergroup (2026-06-03): 修复 stale workspace 后仍有 fp16 half-tie int8 +/-1 偏差；scale 计算和 quant 除法统一使用向量 Div/Round 后，最终 22/22 accuracy PASS
