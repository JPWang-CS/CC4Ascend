<!-- 生成物：由 scripts/apply_patches.py 从 vendor/ + patches/overlay/ 重建。
     直接改本文件会被下次重跑静默抹掉——build/ 每次都是 rmtree 后全量重建。
     要改就改 vendor/ 原文、patches/overlay/ 整文件替换，或 apply_patches.py 的变换规则。 -->
# AC-006：GQA 按 kv_group 分任务时，padding 出来的 head 行不能写回到下一个 group

- 状态：候选
- 命中次数：1
- 有效修复次数：1
- 误用次数：0
- 适用阶段：AscendC

## 适用场景

GQA Attention 或类似 grouped-head 算子中，task 按 `(batch, seq, kv_group)` 分解，但每个 task 内部为了 Cube/CV 1:2 对齐，把 q head block 补齐到 16 或 64 行；实际每个 `kv_group` 只拥有 `groups = nheads_q / nheads_kv` 个真实 q heads。

## 典型现象

- `nheads_kv=1` 的 case 全通过，`nheads_kv>1` 的 case 才失败。
- 大部分元素完全正确，只有少量 head/token 被污染，误差分位通常表现为 `p50=0`、`p90` 很小，但 `p99`、`p99.9` 明显抬高。
- `groups < hPerBlock` 或 `groups` 不是完整对齐块时更容易失败。

## 常见原因

写回输出时使用了物理块大小 `hPerBlock` 或全局 `nheadsQ` 计算 `validRows`，没有按当前 `kv_group` 的真实 head 边界截断。这样 padding 出来的多余行会写到下一个 group 的输出区间，造成相邻 group 互相污染。

## 修复清单

1. 在写回前先算当前 group 的真实结束位置，例如 `groupHeadEnd = (curKVGroup_ + 1) * groups`。
2. 用 `groupHeadEnd - globalHeadStart` 计算 `maxValidRows`，不要直接用 `nheadsQ - globalHeadStart`。
3. 若 `globalHeadStart >= groupHeadEnd`，说明当前物理子块完全落在 padding 区域，直接跳过写回。
4. 最终输出和会跨 task 复用的中间 workspace，都应使用相同的逻辑边界约束。
5. 修复后优先复验 `nheads_kv>1` 且 `groups < hPerBlock` 的 case。

## 反例和不适用场景

- 如果 task 本来就是按真实 q head block 分解，没有额外 padding，本条不适用。
- 如果所有 `nheads_kv` 配置都失败，应优先检查矩阵布局或数学公式。
- 如果错误只与 tail block 或 mask 相关，而与 `kv_group` 无关，应回到尾块路径排查。

## 证据来源

- current_task（sparse_flash_attention），2026-05-13：在“单组通过、多组失败”的场景中，将写回有效范围从全局边界改为当前逻辑组边界后，全量恢复正确。
