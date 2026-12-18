<!-- 生成物：由 scripts/apply_patches.py 从 vendor/ + patches/overlay/ 重建。
     直接改本文件会被下次重跑静默抹掉——build/ 每次都是 rmtree 后全量重建。
     要改就改 vendor/ 原文、patches/overlay/ 整文件替换，或 apply_patches.py 的变换规则。 -->
# AC-010：Paged Attention KV tile 大小应为 min(blockSize, BLOCK_N)

- 状态：候选
- 命中次数：1
- 有效修复次数：1
- 误用次数：0
- 适用阶段：AscendC

## 适用场景

AscendC 实现 Paged Attention（含 sink PA、sparse PA 等变体）时，paged KV cache 中每个物理 block 的大小（`blockSize`）可能小于算子的矩阵分块 `BLOCK_N`。在计算 `kvLoops`、`kvTailValid` 以及每次 DataCopy/LoadData2D 的行数时，必须使用 `kvTileN = min(blockSize, BLOCK_N)`，而非硬编码 `BLOCK_N`。

## 典型现象

- `blockSize == BLOCK_N`（如均为 64）的用例通过；`blockSize < BLOCK_N`（如 32 或 16）的用例精度失败（mismatch 约 35%~40%）或运行错误。
- 失败用例的 `mismatch` 分布通常均匀或整体偏移，而非只有尾块错误。

## 常见原因

若在 tiling 中将 `kvLoops = seqKV / BLOCK_N`、`kvTailValid = seqKV % BLOCK_N`，当 `blockSize=32` 而 `BLOCK_N=64` 时：
- 每个物理 block 只有 32 行 KV，但 `kvLoops` 按 64 行步进，会跳过一半的 KV block 或读到越界数据；
- DataCopy 的 `nBurst` 按 `BLOCK_N` 发起，超出单个物理 block 范围，读到下一个 block 或无效内存。

## 修复清单

1. 在 tiling 结构体中新增 `kvTileN = min(blockSize, BLOCK_N)` 字段，并从 host 侧赋值后传入 device：
   ```cpp
   tiling.kvTileN = std::min(blockSize, (int32_t)BLOCK_N);
   ```
2. `kvLoops` 和 `kvTailValid` 计算全部使用 `kvTileN`：
   ```cpp
   kvLoops     = seqKV / kvTileN;
   kvTailValid = seqKV % kvTileN;
   ```
3. Cube 侧 paged KV 的 `LoadData2DParams.nBurst` 和 Vec 侧 GatherKV 的 `DataCopy count` 均使用 `kvTileN * dimAlign`，不再硬编码 `BLOCK_N * dimAlign`。
4. 同步修改 causal mask 相关的 `tileN` 变量（若有）。

## 反例和不适用场景

- 若算子通过设计保证 `blockSize >= BLOCK_N`（如 blockSize 固定为 256 而 BLOCK_N=64），则 `kvTileN = BLOCK_N` 恒成立，此优化无需引入。
- 本条针对 **paged KV** 路径的分块逻辑；连续 KV（非 paged）不涉及 blockSize 概念，不适用。

## 证据来源

- sink_paged_attention_v2（2026-05-15）：`general[4]`（blockSize=32）、`general[10]`（blockSize=16）精度失败 mismatch≈37%；在 tiling 新增 `kvTileN=min(blockSize,BLOCK_N)` 并更新 cube/vec 侧所有 paged KV 路径后，全量 16/16 PASS。
