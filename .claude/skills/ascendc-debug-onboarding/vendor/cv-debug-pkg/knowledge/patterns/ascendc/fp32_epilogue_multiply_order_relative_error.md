# AC-034: fused fp32 epilogue must preserve golden multiply order near zero

- 状态：候选
- 创建时间：2026-06-10
- 最近更新：2026-06-24
- 命中次数：2
- 有效修复次数：2
- 误用次数：0
- 适用阶段：AscendC 精度调试

## 适用场景

AscendC fused epilogue 中有多个 FP32 因子乘法，例如：

```text
int32_acc * scale[group, n] * perTokenScale[row] * logit[row]
```

全量验证出现少量 FAIL，但实际 mismatch 为 0%，最大绝对误差只有 `1e-6` 量级，最大相对误差在 near-zero reference 上被放大。basic 或 collision case 可能已经 PASS。

## 典型现象

- `basic` PASS，`all` 只剩部分 general case FAIL。
- 失败 case 的 `mismatch: 0.00%`。
- `max_abs` 很小，例如 `1.91e-6..3.81e-6`。
- `max_rel` 因 reference 接近 0 达到 `1e-2..1e-1`。
- 数学公式看起来等价，但 kernel 把多个标量因子预先相乘后再作用到向量。

## 根因

FP32 乘法不满足严格结合律。下面两种写法数学等价，但舍入路径不同：

```text
(int32 * scale) * (perTokenScale * logit)
((int32 * scale) * perTokenScale) * logit
```

如果 golden.py / torch reference 用后一种顺序，kernel 采用前一种顺序，near-zero 输出可能出现很小绝对误差但较大相对误差。此类误差不是 layout、atomic、workspace 或 DataCopy 问题。

## 修复清单

1. 打开 golden.py 或 current_task/model.py，确认 reference 的实际运算顺序。
2. 在 AIV epilogue 中按 reference 顺序逐步乘，不要为了少一次 scalar multiply 预合并因子。
3. 修复后优先回跑原 FAIL case，再回跑 all correctness。
4. 不要为这种 relative-only 失败引入完整 contrib workspace、second finalize 或降精度绕过。

## 不适用场景

- mismatch 非 0 或 max_abs 已明显超容差，优先查 layout / DataCopy / workspace / tail。
- int8/round 边界的 +/-1 偏差优先看 AC-015 或对应量化 pattern。
- bf16 cast 垃圾值优先看 AC-011。
- （golden-artifact 变体）大 K int8/quant GMM（int32 acc > 2^24）在 cancellation/near-zero 元素上，可能 candidate 比 torch-golden **更精确**：candidate == golden-on-CPU EXACT，而 golden-on-NPU 自身有 fp32 舍入偏差（`|cand−fp64exact| < |gold_npu−fp64exact|`）。此时临界 MARE 是 golden-NPU-rounding artifact，不是 kernel bug——用 candidate / golden-CPU / golden-NPU / fp64-exact 四向对比识别，**不得放宽 tolerance 或改 reference**；deterministic-reduction 可消 atomic-order 方差作稳定器。

## 证据来源

- `history_tasks/grouped_matmul_finalize_routing_a8w8_pertoken/kernel/vector_finalize.h`
- `knowledge/reports/grouped_matmul_finalize_routing_a8w8_pertoken_ops_design_20260610_curation.md`
- 本次初次 all correctness 为 `14/22 PASS`，失败 case 均为 near-zero relative-only 误差。
- 将 epilogue 从合并 `(perTokenScale * logit)` 改为 golden 顺序 `scale -> perTokenScale -> logit` 后，`basic 2/2 PASS`、`all 22/22 PASS`。
- `knowledge/reports/grouped_matmul_finalize_routing_a8w8_pertoken_v1.2_20260623_curation.md`（候选 5，2026-06-23）：v1.2（大 K）general case 10 临界 MARE 1.0e-1 经四向对比判定为 golden-NPU-rounding artifact（candidate 比 NPU golden 更准），属 precision 21/22 非完全成功，而非 kernel bug。
