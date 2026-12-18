<!-- 生成物：由 scripts/apply_patches.py 从 vendor/ + patches/overlay/ 重建。
     直接改本文件会被下次重跑静默抹掉——build/ 每次都是 rmtree 后全量重建。
     要改就改 vendor/ 原文、patches/overlay/ 整文件替换，或 apply_patches.py 的变换规则。 -->
# AC-009：向量填充操作目标地址必须 32 字节对齐（从基地址操作）

- 状态：已采纳
- 命中次数：2
- 有效修复次数：2
- 误用次数：0
- 适用阶段：AscendC

## 适用场景

AIV 侧使用 `Duplicate` 对 UB 中的局部区域（非整块）进行填充，常见于：
- causal mask 的局部填充（partial row mask）：有效列前填 0，有效列后填 -inf
- 任意需要对 UB 缓冲区的某个偏移位置进行向量填充的场景

## 典型现象

运行时报错：
`EZ9999: The UB address accessed by the VEC instruction is not aligned. fixp_error0 info: 0x300009d`

代码中通常有形如：
```cpp
Duplicate(maskUb[validCols], static_cast<T>(-INFINITY), BLOCK_N - validCols);
```

## 常见原因

AscendC 的向量指令（Duplicate、Add、Mul 等）要求目标 UB 地址必须 32 字节对齐（对 float16/bfloat16 即 16 个元素的倍数）。当 `validCols` 不是 16 的整数倍时，`maskUb[validCols]` 指向的地址未对齐，触发硬件异常。

## 修复清单

将"从偏移处填充局部区域"改为"先填充整块再覆盖有效区域"：

```cpp
// 错误写法：从偏移地址开始，可能不对齐
Duplicate(maskUb,              static_cast<T>(0.0f),    validCols);
Duplicate(maskUb[validCols],   static_cast<T>(-INF),    BLOCK_N - validCols);  // 危险！

// 正确写法：两次操作都从 maskUb 基地址开始
Duplicate(maskUb, static_cast<T>(-INF), BLOCK_N);      // 先全填 -inf
Duplicate(maskUb, static_cast<T>(0.0f), validCols);    // 再覆盖前 validCols 个为 0
```

注意：`validCols` 不必是对齐数，因为写入从基地址（对齐）开始，AscendC 会按最小 32 字节粒度处理实际写入范围，不影响正确性。

## 反例和不适用场景

- 如果 `validCols` 保证是 16 的整数倍（float16 场景下 32 字节 = 16 个元素），从偏移处填充不会触发对齐错误；但仍建议使用从基地址操作的写法以提高可移植性。
- 本规则只适用于向量填充指令（Duplicate、Fill 等）。标量写入 `maskUb.SetValue(i, val)` 无此约束。

## 证据来源

- sink_paged_attention（2026-05-15）：causal mask 局部填充 `Duplicate(maskUb[validCols], NEG_INF, ...)` 触发 EZ9999 UB 地址未对齐错误；改为先 `Duplicate(maskUb, NEG_INF, BLOCK_N)` 再 `Duplicate(maskUb, 0.0f, validCols)` 后通过验证。
