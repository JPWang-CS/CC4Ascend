<!-- 生成物：由 scripts/apply_patches.py 从 vendor/ + patches/overlay/ 重建。
     直接改本文件会被下次重跑静默抹掉——build/ 每次都是 rmtree 后全量重建。
     要改就改 vendor/ 原文、patches/overlay/ 整文件替换，或 apply_patches.py 的变换规则。 -->
# AC-021: INT8 Cube Matmul 的 N/K tiling 必须按 C0=32 对齐

- 状态：候选
- 命中次数：1
- 有效修复次数：1
- 误用次数：0
- 适用阶段：AscendC

## 适用场景

AscendC kernel 使用 Cube 做 int8 matmul，例如：

```cpp
MatmulCube<int8_t, int8_t, int32_t>
```

输入 B 矩阵存在非 32 对齐的 N 维，或 K/N tile 由 host 侧 `pybind11.cpp` 动态计算。典型 case 是 `N=16`、`N=48`、`N=80/96` 等非 32 整数倍或小 N shape。

## 典型现象

- 对齐 case 通过，非 32 对齐 N case 精度失败。
- 失败集中在小 N 或 N tail，例如 `N=16`、`N=48`。
- mismatch 比例可能很高，输出像 Cube/Fixpipe 读写了垃圾列或错位 workspace。
- 修 CrossCore timeout 后，仍有少量 N tail case 失败；这时不要再继续改同步。

## 根因

INT8 Cube 的 fractal 布局 C0 为 32。B 侧 `LoadNdGmToNzL1`、`LoadNzL1ToZnL0B`、`Mmad`、`Fixpipe` 的 N/K 相关参数必须满足对应的 C0 对齐约束。若 `baseN`、`padN` 或 `baseK` 只按 16 对齐，Cube 侧 L1/L0B/Fixpipe 会按 32 粒度解释数据，造成尾列读写错位。

常见错误：

```cpp
baseN = RoundUp(N, 16);  // wrong for int8 Cube B/N fractal
padN = RoundUp(N, baseN);
```

正确做法：

```cpp
baseN = RoundUp(N, 32);
baseK = RoundUp(K, 32);
baseN = max(baseN, 32);
baseK = max(baseK, 32);
padN = RoundUp(N, baseN);
padN = RoundUp(padN, 32);
```

`baseM` 仍按 Cube row granularity 处理，常见为 16 对齐。

## 排查顺序

1. 看失败 case 的 N/K 是否有非 32 对齐值。
2. 检查 host 侧 tiling/padding：`baseN`、`baseK`、`padN`、`padK` 是否按 32 对齐。
3. 检查 kernel 中 `LoadNzL1ToZnL0B` 是否使用 `repeatTimes = n / 32` 这类 C0=32 逻辑。
4. 检查 workspace slot size 是否使用 padded `baseM * baseN`，并与 Fixpipe 输出一致。
5. 如果全量 timeout 已修复但只剩 N tail 精度失败，优先查本 pattern。

## 修复清单

1. 在 pybind/tiling 阶段保证 int8 Cube 的 `baseN >= 32` 且 `baseN % 32 == 0`。
2. 保证 `baseK >= 32` 且 `baseK % 32 == 0`。
3. 对输入 B、scale、bias、输出 workspace 的 host padding 与 kernel `baseN` 保持一致。
4. 对输出写回只写逻辑 N，避免 padded columns 污染用户输出。
5. 修复后先跑触发失败的小 N case，再跑 all。

## 反例和不适用场景

- 纯 Vector 算子没有 Cube fractal 布局，不适用。
- fp16/bf16 matmul 的 C0 与 int8 不同，不能直接照搬 `C0=32`。
- 如果所有 N/K 都已 32 对齐但仍失败，应转查 workspace handoff、tail writeback 或 scale/bias 读取。

## 证据来源

- `history_tasks/fused_quant_mat_mul_gelu`（2026-06-03）：修复 CrossCore 后全量仍有 2 个精度失败 case：`general[4] N=48` mismatch 22.08%，`general[10] N=16` mismatch 87.50%。将 `baseN/padN/baseK` 按 int8 C0=32 对齐后，all 22/22 PASS，duration-only 性能门 22/22 PASS。
- 关键代码参考：`history_tasks/fused_quant_mat_mul_gelu/kernel/pybind11.cpp`。
