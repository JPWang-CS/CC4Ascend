<!-- 生成物：由 scripts/apply_patches.py 从 vendor/ + patches/overlay/ 重建。
     直接改本文件会被下次重跑静默抹掉——build/ 每次都是 rmtree 后全量重建。
     要改就改 vendor/ 原文、patches/overlay/ 整文件替换，或 apply_patches.py 的变换规则。 -->
# AC-007：TND 变长序列中 q_len 非 BLOCK_M 对齐时输出写回必须按有效行截断

- 状态：候选
- 命中次数：1
- 有效修复次数：1
- 误用次数：0
- 适用阶段：AscendC

## 适用场景

TND 格式（Tensor with Nested Dimensions，即 [T, H, D] 布局，T 为所有 batch 的 token 总数）的 Flash Attention，支持变长序列（每个 batch 的 q_len 不同），且 kernel 按 BLOCK_M 为单位分块处理 Q 行。

## 典型现象

- 基础用例（所有 batch 的 q_len 恰好是 BLOCK_M 的倍数）通过。
- 全量用例中，当某个 batch 的 q_len < BLOCK_M 时，该 batch 对应的输出区域被下一个 batch 的数据污染。
- 特别是当 q_lens 包含较小值（如 [32, 64, 64, 96]，其中 32 < BLOCK_M=64）时失败。

## 常见原因

kernel 按 BLOCK_M 分块处理 Q 行时，Vec 侧的 FinalizeOutputChunk 按物理块大小（BLOCK_M 行）写回输出。当某个 batch 的 q_len 不是 BLOCK_M 的倍数时，该 batch 最后一个 Q block 内的有效行数少于 BLOCK_M，多余行实际属于下一个 batch 的数据区域。如果不对有效行数做截断，就会将中间结果写入下一个 batch 的存储空间。

## 修复清单

1. 在 kernel Process 中，对每个 Q block 计算有效行数：`qBlockValidRows = min(q_len - localBx * BLOCK_M, BLOCK_M)`，其中 `localBx` 是当前 batch 内的 block 序号。
2. 将 `qBlockValidRows` 保存为成员变量，供 Vec 侧 FinalizeOutputChunk 使用。
3. Vec 侧 FinalizeOutputChunk 中，用 `qBlockValidRows` 截断 DataCopy 的行数，避免写入超出当前 batch 有效行的数据。
4. LoadQ 时使用 `qRowStart`（当前 batch 在全局 T 维度的起始行号）而非 `bx * BLOCK_M`，正确处理变长序列的全局行偏移。
5. 修复后必须跑包含 q_len 非 BLOCK_M 倍数的全量验证用例。

## 反例和不适用场景

- 如果所有 batch 的 q_len 都是 BLOCK_M 的整数倍，不需要此截断逻辑。
- 如果 TND 格式的 Q 按 batch 顺序紧密排列且没有 padding，仍需此截断以防止跨 batch 污染。
- 标准四维布局 [B, H, S, D] 的 Flash Attention 不存在此问题，因为每个 batch 的输出空间独立。

## 证据来源

- current_task（flash_attention_tnd），2026-05-14：basic 验证通过后全量验证失败，general[14] 用例 q_lens=[32,64,64,96] 中 q_len=32 < BLOCK_M=64 导致跨 batch 数据污染。添加 per-block 有效行截断后 16/16 PASS。
