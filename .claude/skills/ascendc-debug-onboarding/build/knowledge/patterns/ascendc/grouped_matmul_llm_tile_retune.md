<!-- 生成物：由 scripts/apply_patches.py 从 vendor/ + patches/overlay/ 重建。
     直接改本文件会被下次重跑静默抹掉——build/ 每次都是 rmtree 后全量重建。
     要改就改 vendor/ 原文、patches/overlay/ 整文件替换，或 apply_patches.py 的变换规则。 -->
# AC-022：Grouped Matmul 面向 LLM 大 shape 时先做 tile 粒度扫参

- 状态：候选
- 命中次数：2
- 有效修复次数：2
- 误用次数：0
- 适用阶段：AscendC 性能优化

## 适用场景

Grouped Matmul / MoE 类 CV 融合算子已经 correctness PASS，但新增 LLM 大 shape 后 duration-only 性能明显变差。典型信号：

- shape 从小 M/N/K benchmark 转向 `M=512/1024`、`K=1024/2560`、`N=2560/4096` 这类大矩阵；
- 旧 tiling 如 `baseM=16, baseN=128, baseK=64` 在大 shape 上产生过多 M/N/K tile 循环；
- kernel 固定开销、V/C 交接、workspace queue、每 tile dequant/output 的循环次数放大；
- 官方 22 case 可能已经 PASS，但 LLM 附加 shape 的 duration-only 加速比低于 0.5x。

这里的 `E` 是 expert/group 数，来自 `weight.shape[0]`，不是 batch。报告和扫参表必须显式展示 `E`，否则 grouped matmul 的并行粒度会被误读。

## 初版策略

先不要直接重构数学或改 pipeline。若 correctness 已稳定，第一轮性能优化应做粗粒度 tile 扫参：

1. 保留当前正确版本作为 archive。
2. 增加 1-2 个 LLM 代表 shape 做附加性能验证，单独保存结果；不要覆盖原始 22 case 性能门。
3. 扫描 `baseM/baseN/baseK` 的少量候选，优先减少大 shape 下的 tile 循环次数。
4. 每个候选都先跑 LLM shape correctness，再跑 duration-only 性能。
5. 选中参数后，必须回跑原始 22 case correctness + performance gate，确认没有牺牲小 shape 稳定性。

`grouped_matmul_a8w8o16_pertoken_cv` 的有效候选序列：

| candidate | baseM | baseN | baseK | LLM-1 speedup | LLM-2 speedup | 结论 |
|---|---:|---:|---:|---:|---:|---|
| old stable | 16 | 128 | 64 | 0.19x | 0.20x | 大 shape 明显慢 |
| A | 32 | 256 | 128 | 0.80x | 0.86x | 仍未达标 |
| B | 32 | 512 | 128 | 1.15x | 1.23x | 可用 |
| C | 64 | 256 | 128 | 1.33x | 1.58x | 可用 |
| D | 64 | 512 | 128 | 1.96x | 2.16x | 采用 |

## 关键观察

在该 kernel 中，`DEFAULT_VEC_BLOCK_M/N` 基本只是写入 tiling；实际 Vector 后处理 tile 由 `baseM/baseN` 派生：

```cpp
subTileM_ = tiling_.baseM / AscendC::GetSubBlockNum();
dequantKernel_.Init((uint32_t)subTileM_, (uint32_t)tiling_.baseN, pipe);
```

因此从 `16/128/64` 调到 `64/512/128`，不仅减少 Cube tile 数，也把实际 Vector tile 从约 `8 x 128` 放大到约 `32 x 512`，降低大 shape 下的固定开销占比。

## 验收口径

采用新 tile 后必须同时满足：

- LLM 附加 shape correctness PASS；
- LLM 附加 shape duration-only 不再弱区间；
- 原始 22 case correctness PASS；
- 原始 22 case performance gate 仍 PASS；
- 报告中区分“正式 22 case 门控”和“附加 LLM shape 验证”。

`grouped_matmul_a8w8o16_pertoken_cv` 稳定结果：

| scope | correctness | duration-only 结果 |
|---|---|---|
| 原始 22 case | 22/22 PASS | PASS，22/22 >0.9x，最差 1.26x，平均 3.97x |
| LLM-1 `E4 M512 K1024 N2560` | PASS | 1.96x |
| LLM-2 `E8 M1024 K2560 N4096` | PASS | 2.16x |

`grouped_matmul_swiglu_quant_a8w8_tiling0` 的复用证据：

| scope | correctness | duration-only 结果 |
|---|---|---|
| 原始 22 case | 22/22 PASS | PASS，22/22 positive speedup，最差 0.90x，平均 7.02x，最大 39.24x |
| targeted `general[8]` / `general[9]` | PASS 后测性能 | profiler trace 修复后 targeted average 3.51x |

该任务采用 `baseM=64, baseNH=256, baseK=128, workspaceDepth=2`。调优时必须先证明 measured binary 和 profiler trace 是当前版本；否则 stale trace 会把真实 159/315 us 误报成旧的 590/1034 us，误导 tile 判断。测量完整性见 AC-041。

## Guardrail

- 不要只看原始小 M case 判断 LLM 性能收益；benchmark 权重变化后必须补目标 shape。
- 不要把探索用 LLM shape 混入原始 22 case 的正式门控统计，除非 benchmark 规范已明确改版。
- 不要为了 LLM 性能把 A/B/scale 预处理移到 Python、torch、aclnn 或 host。
- 不要无限增大 `baseM/baseN/baseK`；每次调整都要检查 UB、workspace slot、tail 写回和 CrossCore 协议。
- 若调大 tile 后出现 TIMEOUT，先按 AC-016 检查 MIX AIC/AIV coreIdx、flag 配对和 workspace offset，再回退到上一稳定参数。

## 证据来源

- `history_tasks/grouped_matmul_a8w8o16_pertoken_cv/kernel/grouped_matmul_tiling.h`
- `history_tasks/grouped_matmul_a8w8o16_pertoken_cv/kernel/grouped_matmul.h`
- `reports/grouped_matmul_swiglu_quant_a8w8_tiling0_20260615_curation.md`
- `references/perf_roofline_evaluator/references/cases/grouped_matmul_swiglu_quant_a8w8_tiling0.md`
