<!-- 生成物：由 scripts/apply_patches.py 从 vendor/ + patches/overlay/ 重建。
     直接改本文件会被下次重跑静默抹掉——build/ 每次都是 rmtree 后全量重建。
     要改就改 vendor/ 原文、patches/overlay/ 整文件替换，或 apply_patches.py 的变换规则。 -->
# AC-018：动态 per-group B scale/quant 要用 UB tile 化替代标量 GM 路径

- 状态：已采纳
- 命中次数：4
- 有效修复次数：2
- 误用次数：0
- 适用阶段：AscendC 性能优化

## 适用场景

动态量化 matmul 中，B 矩阵需要按 group 或按列计算 scale，例如：

```text
s2[n] = max(abs(B[k_group, n])) / 127
Bq[k, n] = round(B[k, n] / s2[n])
```

并且 kernel 为了先保证精度，使用大量 `x2Gm.GetValue(...)`、逐列循环、逐 K/N 元素标量处理，再把结果交给 Cube。

## 典型现象

- accuracy 已经 22/22 PASS。
- profiler 口径因为 `Task Wait Time` 可能看起来不差，但 duration-only 正式性能门失败。
- `base 串联耗时 us / custom Task Duration(us)` 全面低于 0.9x，甚至大部分 case 低于 0.5x。
- 慢 case 随 N、K 或 K-group 数增大而显著恶化。
- kernel 内能看到 `for col` / `for ki` 嵌套循环和 `x2Gm_.GetValue(rowBase + ki * N)` 这类标量 GM 读取。

## 常见原因

标量 GM 读取让 B scale 和 B quant 成为 `K * N` 级别的串行 Vector 前处理。即使 Cube matmul 本身存在，custom kernel 的设备时间也会被 B 侧动态量化吞没。

这种实现常作为 correctness-first fallback 合理存在：它便于修通 V->C->V handoff、scale 语义和 half-tie 精度。但它不是可接受的最终性能结构。

## 诊断方法

1. 先确认性能数据来自 msprof `mindstudio_profiler_output/op_summary_*.csv`，不要用 host wall-clock。
2. 读取 `perf_gate_with_duration_only.md`，以 duration-only speedup 为准。
3. 对慢 case 观察 M/N/K：
   - 若 M 小而 N/K 大，先怀疑并行维度和 B 侧串行路径；
   - 若所有 K group 都重复计算 B scale，检查是否有复用机会。
4. 搜索 kernel 中是否存在高频 `GetValue` 读取 B 或 scale。
5. 在尝试性能优化前，用 debug pybind 保留 A/B/S/P/out 分层一致性检查。

## 已验证修复范式

对于 `N x K_group` 规模较小但需要重复处理的 B 动态量化，不要按列从 GM 标量读取 B。可使用以下结构：

1. B scale `s2` 以 N tile 为单位维护在 UB 中，先 `Duplicate(ubS2, 0.0f, baseN)` 初始化 max accumulator。
2. 对 K group 内每一行 B，使用一次连续 `DataCopy(x2[row, n:n+baseN] -> UB)`，tail 用 vector `Duplicate` 补零。
3. 对搬入的 B row 做 `Cast -> Abs -> Max(ubS2, ubS2, rowAbs)`，形成每列 absmax。
4. 使用向量 `Div(absmax, qmax)` 得到 `s2`。基础稳妥版可先把有效列 materialize 到真正要 `DataCopy` 的 `ubS2`，再写 `wsS2Gm`。性能冲刺版可保留 `s2` 在独立 UB buffer（例如 `ubColFp32`）中，直接 `DataCopy(wsS2Gm, ubColFp32, baseN)`，并让后续 B quant 复用同一个 scale buffer，避免 `GetValue/SetValue` 的 N 维标量搬运。
5. B quant 同样按 B row 连续 `DataCopy` 到 UB，然后向量化 `Div -> Cast(CAST_RINT) -> Mins/Maxs -> Cast(int8)`，最后 `DataCopy` 到 Bq workspace。
6. 对 `validN < baseN` 的 tail padding 使用 vector `Duplicate(rawRow[validN], 0, baseN-validN)`，避免小 N case 被标量补零循环拖慢。

进一步冲刺小 shape 时，可在 host tiling 中对 `M <= 16` 使用 `baseM=16`、对 `N <= 64` 使用 `baseN=64`，但 workspace 常量仍按最大 tile 预留，kernel 内 stride 全部从 `tiling_.baseM/baseN` 读取。`baseM=8` 在本案例 basic 直接失败，不能作为默认小 tile。

在 V->C->V workspace 结构中，如果刚写完 `wsS1Gm` 就复用同一块 UB buffer 做 `ubS2` 或 B scale，需要在 `DataCopy(wsS1Gm, ubS1)` 后保护 MTE3 写入完成，例如使用 `PipeBarrier<PIPE_MTE3>()` 加 `MTE3_V` event，再复用该 UB buffer。否则 host dump 可能看到 workspace 正确，但后续 Vector/Cube 消费到 stale scale。

## 仍然可扩展的优化方向

1. 如果 B 在多个 M block 间复用，考虑将 Bq/S2 workspace 按 K group/N tile 缓存，不要每个 M task 重算。
2. 小 M 大 N 时，参考 AC-014 的 split-N/group 思路提升并行度，但必须处理全行或全 group scale 的一致性。
3. 如果单算子内存在多个 K group，优先保证每个 group 的 B scale/Bq 只生成一次，再复用给多个 M block。

## 验证顺序

每次性能结构调整后，先验证：

1. `B_ws == b_ref`
2. `S2_ws == s2_ref`
3. `P_ws == A_ws @ B_ws`
4. `out == P_ws * S1 * S2 + bias`
5. 22 case accuracy
6. msprof duration-only performance gate

不要只看最终输出。`S1/S2/Bq/P/out` 分层 dump 能把“scale 语义错误”“workspace 可见性错误”“Cube 消费 stale 数据”“dequant 公式错误”拆开。

## 从慢基线到 PASS 的典型收益

在 `quant_batch_matmul_v4_gb_dynamic_pergroup` 中，correctness-first 标量 B path 的性能门结果为：

- accuracy：22/22 PASS
- duration-only speedup：0.02x..0.34x
- 达标 case：0/22
- 性能门：NEEDS_OPTIMIZE

按上述范式重构 B scale/B quant 后，最终结果为：

- accuracy：22/22 PASS
- duration-only speedup：最差 0.80x，平均 1.26x，最好 1.88x
- 达标 case：18/22=82%
- 性能门：PASS

继续去掉 S2 的 `GetValue/SetValue` 标量 materialize，并对小 shape 使用 `baseM=16/baseN=64` 后，安全“差点版本”结果为：

- accuracy：22/22 PASS
- duration-only speedup：最差 0.86x，平均 1.34x，最好 2.00x
- 达标 case：18/22=82%
- 性能门：PASS
- 仍未过线的主要是 `M=1/4, K=128, N=64/128` 小 case，说明剩余瓶颈主要是 V->C->V 单 tile 固定链路，而不是 B 侧标量路径。

这说明动态 B quant 的主要瓶颈不是“是否使用 Cube matmul”，而是 B 侧量化前处理是否仍在 K*N 维度上串行标量访问 GM。

## Guardrail

不要为了性能直接绕过动态量化语义：

- 不能把 B scale 固定为常数；
- 不能把 per-group scale 改成 per-tensor scale；
- 不能为速度牺牲 `round(x / scale)` 的 NPU 语义匹配；
- 不能把 matmul 退回 torch 或 host 计算。

如果暂时无法完成上述重构，标量 GM path 可以作为 accuracy-first fallback，但必须在 trace/perf report 中明确标注为性能待优化，不能当成最终范式。

对 MatMul/GMM/BMM 类 CV 融合算子，批量 `GetValue` / `SetValue` 热路径应视为 hard-stop review item。只有调试、少量 scalar 控制或无法规避的边界元数据允许保留，并且必须在验证事件或阶段报告中说明原因。

## 证据来源

- `history_tasks/quant_batch_matmul_v4_gb_dynamic_pergroup`（2026-06-03）：先达到 22/22 accuracy PASS，但 duration-only 性能门 NEEDS_OPTIMIZE，0/22 case 达到 0.9x，speedup 范围 0.02x..0.34x。随后按 UB tile 化 B scale/B quant、scale workspace materialize、S1 MTE3_V 同步和 vector padding 修复，最终 22/22 accuracy PASS，duration-only 性能门 PASS，18/22 case >0.9x，最差 0.80x，平均 1.26x，最好 1.88x。
- 同任务后续性能冲刺：S2 direct workspace 写回 + B quant 复用 scale buffer + 小 shape host tiling（`baseM=16/baseN=64`）保持 22/22 accuracy PASS，duration-only 最差提升到 0.86x，平均 1.34x，最好 2.00x，但仍为 18/22 case >0.9x。
- `grouped_matmul_swiglu_quant_a8w8_tiling0`（2026-06-15）：skill 约束升级，把 scalar `GetValue/SetValue` 热路径从“尽量避免”提升为 hard-stop，避免 correctness-first 标量路径被误当最终实现。
