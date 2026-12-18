<!-- 生成物：由 scripts/apply_patches.py 从 vendor/ + patches/overlay/ 重建。
     直接改本文件会被下次重跑静默抹掉——build/ 每次都是 rmtree 后全量重建。
     要改就改 vendor/ 原文、patches/overlay/ 整文件替换，或 apply_patches.py 的变换规则。 -->
# AC-011：Cast float 到 bfloat16 必须使用显式舍入模式

- 状态：候选
- 命中次数：1
- 有效修复次数：1
- 误用次数：0
- 适用阶段：AscendC

## 适用场景

AscendC kernel 中使用 `Cast` API 将 `float` / `fp32` UB 数据转换为 `bfloat16_t` 输出，常见于 Cube 输出 `int32/fp32` workspace 后接 Vector dequant、scale、cast 写回的 CV 融合路径。

## 典型现象

- `bfloat16` 输出 case 大面积 mismatch，`float16` 输出 case 正常。
- 错误值是极大垃圾值，而不是小幅 round 边界误差。
- 同一套模板里 `float -> half` 使用 `CAST_NONE` 可以通过，但 `float -> bfloat16_t` 使用 `CAST_NONE` 后失败。

## 常见原因

AscendC `Cast` API 对 `float -> bfloat16_t` 不支持 `CAST_NONE`。`CAST_NONE` 可用于 `float -> half`，但 `bfloat16_t` 目标类型必须选择显式舍入模式，例如 `CAST_RINT`、`CAST_FLOOR`、`CAST_CEIL`、`CAST_ROUND` 或 `CAST_TRUNC`。

## 修复清单

1. 在模板化 Cast 处按输出类型编译期选择 roundMode：
   ```cpp
   constexpr AscendC::RoundMode roundMode =
       std::is_same<outType, bfloat16_t>::value ? AscendC::CAST_RINT
                                                : AscendC::CAST_NONE;
   AscendC::Cast(dst, src, roundMode, count);
   ```
2. 默认优先使用 `CAST_RINT`，与常规最近偶数舍入语义一致。
3. 若源类型不是 `float`，不要套用本条，先查 Cast API 对应 dtype 组合的支持模式。

## 反例和不适用场景

- `float -> half` 可以继续使用 `CAST_NONE`。
- mismatch 比例很小、误差幅度接近阈值时，优先排查累加顺序、round 边界或 validator 阈值，不应直接归因于本 pattern。
- pybind dtype 分发失败、bf16 扩展未编译等运行错误属于 AC-003，不是本 pattern。

## 证据来源

- `history_tasks/quant_batch_matmul/kernel/dequant_scale.h`：bf16 输出 cast 使用 `CAST_RINT`，避免 `CAST_NONE` 垃圾值。
