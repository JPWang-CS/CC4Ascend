<!-- 生成物：由 scripts/apply_patches.py 从 vendor/ + patches/overlay/ 重建。
     直接改本文件会被下次重跑静默抹掉——build/ 每次都是 rmtree 后全量重建。
     要改就改 vendor/ 原文、patches/overlay/ 整文件替换，或 apply_patches.py 的变换规则。 -->
# AC-023：INT8 Cube B 从 L1 NZ 到 L0B 的 stride 必须匹配当前 K tile

- 状态：候选
- 命中次数：2
- 有效修复次数：2
- 误用次数：0
- 适用阶段：AscendC 精度调试
- 来源备注：任务内候选曾记为 AC-022；长期知识库中 AC-022 已用于 LLM tile retune，因此本条提升为 AC-023。

## 适用场景

AscendC 手写 INT8 Cube matmul，B 侧手动经过以下路径：

```cpp
LoadNdGmToNzL1(b1Local, B, kLen, baseN, bDValue);
LoadNzL1ToZnL0B(b2Local, b1Local[offset], kLen, baseN, colC0Stride);
Mmad(c1Local, a2Local, b2Local, ...);
```

常见于 grouped matmul、quant matmul、C->V dequant fusion。尤其在固定 `baseK`、多 K tile 累加、K tail 清理或 B split 重构后容易触发。

## 典型现象

- `K=64` 单 K tile case 通过，`K=128/160/192/320/512` 多 tile 或 tail-K case 失败。
- 失败是数值 mismatch，不是编译错误或 TIMEOUT。
- N/K 已经按 INT8 C0=32 对齐，AC-021 不能解释问题。
- 某次 K-tail 或 B split edit 后，原本正确的 kernel 发生回归。
- （baseK 变体）int8 Cube int32 acc 仅 tile 边界行（如 0,63）EXACT、内部行（8/16/32/38/48）错 ≈15。根因是 `LoadNzL1ToZzL0A channelSize = kExtension = baseK`：baseK=256 时单次 LoadData3D 的 K-extension 跨 int8 k0=32 fractal 破坏内部 m0=16 sub-block 行。边界行正确有欺骗性 → 用 row0-only DumpTensor 自检会误判 Cube 已正确，必须全行/多行差分；修复为 baseK 256→128（K 改在 L0C 上跨 `ceil(K/128)` 个 K-tile 累加）。

## 根因

`LoadNdGmToNzL1` 将 B tile 以 `m=kLen, n=baseN` 搬到 L1 NZ。此时 L1 NZ 的 column-C0 stride 语义是当前 tile 的 M 维，也就是 `kLen`。如果给 `LoadNzL1ToZnL0B` 传 `baseN` 作为 `colC0Stride`，L0B 会按错误源维度跨步读取。

错误写法：

```cpp
LoadNdGmToNzL1(b1Local, B, kLen, baseN_, bDValue_);
LoadNzL1ToZnL0B(b2Local, b1Local[offset], kLen, baseN_, baseN_);
```

正确写法：

```cpp
LoadNdGmToNzL1(b1Local, B, kLen, baseN_, bDValue_);
LoadNzL1ToZnL0B(b2Local, b1Local[offset], kLen, baseN_, kLen);
```

如果旧代码把第三个 SplitB 参数命名为 `colC0Stride`，K-tail 清理时不要把它改成 `baseN_`。它的语义仍是 B L1 NZ 的 K-tile stride。

## 修复清单

1. 检查 B 侧 `LoadNdGmToNzL1` 参数。如果 `m=kLen`，L0B split 的 `colC0Stride` 通常也应为 `kLen`。
2. 检查 `LoadNzL1ToZnL0B` 是否内部计算 `srcStride = colC0Stride / 32`。若是，传 `baseN` 往往会跨错维度。
3. 用一个 `K=64` 单 tile case 和一个 `K=128` 两 tile case 做最小复现。
4. 最小 case 通过后再跑 full correctness gate。
5. 若仍失败，再看 `cmatrixInitVal`、L0C 累加生命周期、workspace stride、Fixpipe stride。

## 不适用场景

- 纯 Vector kernel。
- 完全使用高阶 Matmul API 管理 B 搬运的 kernel。
- N/K 未按 C0=32 对齐时，先读 AC-021；本条处理的是已经对齐但 L1 NZ stride 参数错误的情况。

## 证据来源

- `history_tasks/grouped_matmul_a8w8o16_pertoken_cv`：接手时 `basic[0] K=64` 通过，`basic[1] K=128` 失败，mismatch 约 39.26%。对照历史 edit 后发现 `SplitB` 中 `LoadNzL1ToZnL0B(..., kLen, baseN_, kLen)` 被改成 `LoadNzL1ToZnL0B(..., kLen, baseN_, baseN_)`。恢复 `colC0Stride=kLen` 后，basic 2/2、general 20/20、all 22/22 PASS。
- 关键代码：`history_tasks/grouped_matmul_a8w8o16_pertoken_cv/kernel/matmul.h` 的 `SplitB`，以及 `kernel/matmul_tile.h` 的 `LoadNzL1ToZnL0B`。
- `history_tasks/grouped_matmul_finalize_routing_a8w8_pertoken`（v1.2 设计注入穿刺，2026-06-23）：baseK=256 时内部行错 ≈15、边界行 EXACT，对照 reference 唯一差异是 baseK=128；baseK 256→128（+ l1Prefetch 2→4）后 run_cube_dbg 读回 64/64 行 EXACT。详见 已归档的 curation 记录（候选 1）。
