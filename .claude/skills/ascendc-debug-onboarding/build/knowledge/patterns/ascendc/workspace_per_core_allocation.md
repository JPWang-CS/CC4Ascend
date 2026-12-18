<!-- 生成物：由 scripts/apply_patches.py 从 vendor/ + patches/overlay/ 重建。
     直接改本文件会被下次重跑静默抹掉——build/ 每次都是 rmtree 后全量重建。
     要改就改 vendor/ 原文、patches/overlay/ 整文件替换，或 apply_patches.py 的变换规则。 -->
# AC-001：AscendC Flash Attention Workspace 必须按物理核数分配

- 状态：已采纳
- 命中次数：1
- 有效修复次数：1
- 误用次数：0
- 适用阶段：AscendC

## 适用场景

所有使用 ring-buffer workspace 的 AscendC Flash Attention 算子，包括标准 flash attention、sink attention、GQA 等变体。

## 典型现象

- 精度错误：mismatch 极高（如 98.91%），误差分布集中在 `>=e-1` 区间（如 87.8%）
- 误差绝对值极大（如 `[ABS] 1.86e+01`），远超正常浮点误差范围
- 不同 batch/head 之间结果混乱，无规律

## 常见原因

workspace 按 `totalBlocks`（总任务块数）分配，而 AIC 和 AIV 是按 `coreIdx`（物理核索引）调度的。当 `totalBlocks > usedCoreNum` 时，多个逻辑 block 会映射到同一个物理核，共享同一段 workspace，导致 AIC 和 AIV 之间发生数据竞争，写入结果互相覆盖。

## 修复清单

1. 将 workspace 大小从 `totalBlocks * perBlockSize` 改为 `usedCoreNum * perBlockSize`。
2. 每个物理核通过 `coreIdx * perBlockSize` 偏移访问自己的 workspace 区域。
3. 参考 flash_attention 的 workspace 布局：AIC workspace 和 AIV workspace 分别独立，均按 `usedCoreNum` 分配。

## 反例和不适用场景

- 如果 `totalBlocks == usedCoreNum`（每个物理核恰好处理一个 block），按 totalBlocks 分配不会出错，但仍建议统一使用 usedCoreNum 以保持一致性。
- 不适用于不使用 ring-buffer workspace 的算子（如纯向量算子，每个核独立输出）。

## 证据来源

- 任务：sink_attention（2026-05-12），首次验证 FAIL mismatch 98.91%，修复 workspace 布局后 PASS mismatch 0.00%
- 事件文件：已归档的 events 记录（第 1、2 条）
