<!-- 生成物：由 scripts/apply_patches.py 从 vendor/ + patches/overlay/ 重建。
     直接改本文件会被下次重跑静默抹掉——build/ 每次都是 rmtree 后全量重建。
     要改就改 vendor/ 原文、patches/overlay/ 整文件替换，或 apply_patches.py 的变换规则。 -->
# AC-044：动态 int8 量化经过 half bridge 前先在 fp32 中 RINT 到整数

- 状态：候选
- 命中次数：1
- 有效修复次数：1
- 误用次数：0
- 适用阶段：AscendC 精度调试

## 适用场景

Cube 产出 fp32 或 int32 partial，Vector 阶段执行动态 per-row / per-token int8 量化：

```text
scale = amax(abs(Y)) / 127
q = round(Y / scale)
q = clamp(q, -127, 127)
out = cast(q, int8)
```

并且当前平台没有可用的 `float -> int8` 直接 Cast，只能通过中间 dtype 完成 int8 写回。910B / dav_c220 上常见可行链路是 `float -> half -> int8`。

## 典型现象

- Cube 输出和 scale 都正确，最终 int8 `y` 出现约 1% off-by-1；
- fatal error 数为 0，所有错误都在 abs<=1，但 `bit_exact_ratio` 低于 0.99；
- 小 M 或 N==K 的 marginal shape 更容易触发；
- `float -> int16 -> int8` 编译可过或表面可写，但运行时结果是垃圾；
- `float -> half -> int8` basic 可过，general 在 `.5` round 边界附近失败。

## 根因

`float -> half -> int8` 若直接把小数 fp32 喂给 half，会在整数 `.5` 边界附近发生双重舍入：

```text
63.49  -> half 约 63.5 -> int8 RINT -> 64
golden -> round(63.49) -> 63
```

这个 off-by-1 单点误差看起来很小，但 int8 three-tier validator 往往要求 `bit_exact_ratio >= 0.99`。若约 1.1% 元素落在边界附近，就会真实 FAIL。

## 修复清单

1. 在 fp32 缩放结果后先做一次 fp32->fp32 RINT：

   ```cpp
   AscendC::Muls(yFp32, yFp32, invScale, count);
   AscendC::Cast(yFp32, yFp32, AscendC::CAST_RINT, count);
   ```

2. 再执行 `float -> half -> int8`：

   ```cpp
   AscendC::Cast(tmpHalf, yFp32, AscendC::CAST_RINT, count);
   AscendC::Cast(outI8, tmpHalf, AscendC::CAST_RINT, count);
   ```

3. 确保进入 half bridge 的值已经是整数且在 int8 合法范围内；`[-127,127]` 内整数可以被 half 精确表示。
4. 不要使用 `int16 -> int8` 作为替代路线，除非 API 文档和真机验证都证明该 dtype pair 在目标 SoC 支持。
5. kernel edit 后必须 clean rebuild 或验证 `.so mtime > source mtime`；`${VALIDATE_PRECHECK}` 直接导入已有 extension，不能替代构建。

## 反例和不适用场景

- 若 reference 是 CPU IEEE 精确除法，先核对 golden 语义，不要机械套用 NPU reciprocal 路径。
- 若错误是大面积垃圾值或 abs 远超 1，先用 DumpTensor 分层确认 Cube output、scale、cast chain 和 DataCopyPad 写回，不要直接归因于 double-round。
- 若平台支持可靠的 `float -> int8` 直接 Cast，可优先用直接 Cast 并做真机回归。

## 证据来源

- `history_tasks/rotate_quant`：DumpTensor 证明 Cube `Y_ws` 与 golden `Y_rot` 完全一致，scale 也 PASS，错误锁定在 Vector quant cast chain。`float -> int16 -> int8` 在 dav_c220 运行时产出垃圾；改成 `float -> half -> int8` 后 basic PASS，但 general 仍有约 1.1% off-by-1。加入 fp32 RINT 预舍入并 clean rebuild 后，general 16/16 连续两次 PASS。
- 关键文件：`history_tasks/rotate_quant/kernel/rotate_vector.h`、`history_tasks/rotate_quant/kernel/rotate_quant.h`。
