<!-- 生成物：由 scripts/apply_patches.py 从 vendor/ + patches/overlay/ 重建。
     直接改本文件会被下次重跑静默抹掉——build/ 每次都是 rmtree 后全量重建。
     要改就改 vendor/ 原文、patches/overlay/ 整文件替换，或 apply_patches.py 的变换规则。 -->
# AC-014: 小 M 大 N 的 split-N/group 全行归约优化

## 适用场景

AscendC CV 融合算子满足以下特征时，优先考虑本模式：

- Cube 先生成 `workspace[M, N]` 或类似二维中间结果；
- Vector 后处理需要按行统计全行信息，例如 `row absmax`、`row sum`、`row norm` 或 per-token scale；
- 当前任务只按 M 维分核；
- 慢 case 呈现 `M` 很小、`N` 或 group 数很大；
- profiler gate 可能通过，但 duration-only 口径显示 custom kernel 设备时间仍不占优。

典型例子是 `rotate_quant`：`M<=16` 时只有一个 row block，旧实现把所有 group/N 串行放进一个 C->V task，导致大 N case AIC/AIV 并行度不足。

## 主要症状

- `usedCoreNum` 或 `totalTasks` 基本由 `ceil(M / baseM)` 决定；
- `M <= baseM` 时只有 1 个有效 task；
- kernel 内部对 `numGroups`、`N` 或 `K` 做长循环；
- duration-only 慢 case 多集中在小 M、大 N、大 K；
- 单纯调大 `BASE_K`、`BASE_N` 只能改善常数，不能根治并行度不足。

## 修复策略

将并行维度从只按 M 分核扩展为按 group/N tile 分发：

```text
AIC:
  每个 core 只计算自己的 group/N segment
  写 workspace[row, segment]

AIV:
  读取自己的 workspace segment
  计算 partial row statistic
  写 partialStat[core, row]

SyncAll

core0:
  汇聚 partialStat -> global statistic / scale

SyncAll

AIV:
  每个 core 用 global statistic 处理自己的 segment
  写最终 output segment
```

关键不变量：

- workspace segment 不重叠；
- partialStat 按 core 分区，不重叠；
- global statistic 只有一个 writer；
- final output segment 不重叠；
- 所有参与 `SyncAll` 的 AIV 必须走到相同同步点。

## 正确性 guardrail

启用 split-N/group 前必须检查输出 segment 写回是否安全：

- int8 输出常见写回粒度是 32B；
- 如果 `segmentN * sizeof(int8)` 不是 32B 对齐，直接 `DataCopy` 可能覆盖相邻 segment；
- 非对齐 K/N 优先回退原安全路径，或实现 byte-granular 尾部写回、padded output workspace + compact、多 kernel compact 等安全方案。

对于 row-wise dynamic quantization，不能每个 segment 独立计算 scale。必须先 local reduce，再 global reduce，最后用 global scale 分段量化，否则结果不等价。

## 验证顺序

1. 先跑 accuracy basic/all。
2. 若失败集中在非对齐 K 或小 K，优先检查 segment 写回对齐。
3. 加 guardrail 收窄 split 条件，直到 accuracy 全量通过。
4. 再跑 performance gate。
5. 重新生成 duration-only 报告，区分 split 生效 case 与回退 case。

## 反例和边界

不要机械套用本模式：

- M 已足够大，M 维 task 能填满 core；
- N 很小，拆 N 的同步成本大于收益；
- 后处理不依赖全行统计量，直接分段输出即可；
- 输出 segment 非对齐且没有安全尾处理；
- 当前问题是 correctness bug，不是性能瓶颈。

## 来源

- `history_tasks/rotate_quant`
