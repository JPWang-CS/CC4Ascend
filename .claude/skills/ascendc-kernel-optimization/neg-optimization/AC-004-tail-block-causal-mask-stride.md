# tail_block_causal_mask（AC-004）

> Causal / Flash Attention 类流水 kernel，`seq_len` 非 `BLOCK_N` 整数倍时，尾块 Cube↔workspace↔Vector 的 `S=QK^T`/`P=softmax(S)` 在 workspace 上的行 pitch 写错。整 `64×64` 块不暴露，尾块（`tailValid < BLOCK_N`）行/列错位，softmax 与 `P@V` 吃到错误数据。本质是 **Cube 写 workspace 的 Fixpipe stride 与 Vector/Cube 读 workspace 的源 stride 维度约定不一致**，不是数据搬运同步问题、不是 mask 值表示问题、不是 dtype 问题。

## pattern 本质（什么失效、为什么——硬件/算法根因）

Causal Attention / Flash Attention 流水里，`S=QK^T` 由 Cube 算出并经 Fixpipe 写回 workspace（GM），Vector 读出做 softmax 得 `P`，再由 Cube 读回 `P` 做 `P@V`。workspace 的逻辑布局在尾块必须保持 **每行 `BLOCK_N` 列的行 pitch**，即使该尾块实际有效 KV 行数为 `tailValid`：

- Fixpipe 写 `S` 时，Cube 的有效计算列是 `kvRowsAlign = AlignUp(tailValid, C0)`（按硬件 fractal C0 对齐），但**写回 workspace 的行宽（`dstStride`）必须是 `BLOCK_N`**，因为下游 softmax 是按 `BLOCK_N` 列的行去读的。
- 反过来 Vector/Cube 从 workspace 读 `P` 时，源 ND 行长（`LoadNdGmToNzL1` 的 `ld`）也必须是 `BLOCK_N`，**不能改成 `kvRowsAlign`**。

失效发生在两处维度混淆：

1. **Fixpipe 参数传反**：`mSize` 应为 `BLOCK_M`、`nSize` 应为 `kvRowsAlign`，把两者传反，或把 `dstStride` 写成 `kvRowsAlign`，尾块写入的行布局就不再按 `BLOCK_N` 排列。
2. **LoadNd 源 stride 跟成对齐值**：`ComputeMM2` 读 `P` workspace 入 L1 时 `ld` 写成 `kvRowsAlign` 而非 `BLOCK_N`，`dstNzC0Stride` 写错维度，尾块读出错位。

整 `BLOCK_N×BLOCK_N` 块（`tailValid == BLOCK_N`）时，`kvRowsAlign == BLOCK_N`，两种写法数值相同不暴露；一旦 `tailValid < BLOCK_N`（典型 `seq_len=97/200/3`），`kvRowsAlign < BLOCK_N`，行/列布局错位立刻显现——这是它只在非对齐 `seq_len` 用例爆发的硬件根因。

关键判别：**根因不在 mask 值**（causal 把上三角置 -INF，但 mask 值写对、`sparseMode` 也对，尾块仍错）；**根因不在 dtype**（fp16/bf16 同 shape 同错，不是 fp16→bf16 mask 值表示差异）；**根因不在搬运同步**（不是缺 `MTE2_MTE3` 类 fence 的首拍全 0，而是稳态数值错位）。

## 跨算子命中点

| 算子 | 类 | 命中分支 file:line | 失效模式 |
| --- | --- | --- | --- |
| dense_lightning_indexer_softmax_lse | attention | Cube Fixp Fixpipe stride 路径 | Fixpipe 写 `S` workspace 时 m/n/stride 维度约定与尾块有效行不匹配，尾块 softmax/lse 错 |
| flash_attention_score | attention | 尾块 P@V 路径（所有模板） | 非对齐 `seq_len` 尾块 workspace stride 错位，softmax 或 P@V 用错误数据 |
| flash_attn | attention（FlashAttention, non-quant GQA, A5-only Regbase） | FA ComputeMM1/MM2 尾块 Fixpipe stride | A5 Regbase FA 尾块 Fixpipe 行 pitch 与读回 stride 不一致 |
| quant_sparse_flash_mla | attention | IterateBmm1CSA Fixpipe `cube_block_cube.h:320`（`dstStride=s2BaseSize=128`）；ComputeBmm1Tail s2RealSize tail `csa_kernel.h:700` | 尾块 S2 实际 `s2RealSize<128` 但 Fixpipe `dstStride` 须保持 `BLOCK_N(=s2BaseSize=128)` 行 pitch；m/n 传反或源 stride 写成 `kvRowsAlign` 整块 64×64 不暴露，尾块（非 128 倍 S2）行列错位致 softmax/P@V 错。当前 `dstStride=s2BaseSize` 写死 128 正确，改 cube 路径时是高危点 |
| sparse_flash_mla | attention（sparse / shared-KV MLA / Flash-Attention-V2 family） | SWA/CSA tail s2 块（`s2BaseSize=512` 切分尾块，`kvRowsAlign`） | s2 切分出尾块（`tailValid<s2BaseSize`），尾块 workspace 行 pitch 错位致尾块 softmax/P@V 错 |
| causal_attention（pattern 源算子 / 验证基线） | attention | `causal_attention_cube.h`：`S` workspace `Fixpipe` 参数（mSize/nSize/dstStride）+ `P` workspace `LoadNd` 读取 stride | 非对齐 `seq_len` 用例（97/200/3）FAIL；修复 Fixpipe 参数与 P 读 stride 后 `19/19 PASS (100%)`（current_task 2026-05-12）。本 pattern 的首例验证基线，trace 尾块路径时以此为对照 |

覆盖：6 算子，全部属 attention 类。5 条来自 `_negopt_v2_AC-004.json` manifestations，末条 `causal_attention` 为 pattern 源算子的已验证基线（debug pattern 源 `tail_block_causal_mask.md:48`，`19/19 PASS`）。

## 判据/信号（怎么识别——错误码/现象/精度特征）

精度特征（强信号）：

- **`seq_len` 对齐用例 PASS、非对齐用例 FAIL**，典型失败 case `seq_len=97/200/3`。对齐/非对齐的二元分裂是本 pattern 的指纹。
- `head_dim % BASE_K == 0`（`D` 尾维已排除），失败仍集中在 `seq_len % BLOCK_N != 0`——锁定 N 维尾块。
- 数值错位是稳态系统性错位（行/列串行），不是首拍全 0、不是随机噪声、不是慢一拍。
- `DumpTensor` 在 `S` workspace 写后 / `P` workspace 读前取点：producer dump 正确，consumer 读出串行错位。

排除信号（不是本 pattern）：

- 失败只发生在 `head_dim % BASE_K != 0` 的 case → 先查 `D` 尾维路径（baseK/C0 对齐与 Fixpipe 尾 D）。
- `S/P` workspace 本来就是压缩尾块布局，且 Vector/Cube 两侧**都按相同压缩 stride** 读写 → 不适用本条。
- 只有 bfloat16 失败、float16 同 shape 通过 → 同时查 dtype 分发与 mask 值表示（bf16 -INF 表示）。
- 第一次写回的 workspace 全 0 / 慢一拍 → AC-005（GM→UB→GM 转发缺 fence）。
- kernel hang / 等 flag 超时 → AC-016（跨核 flag 配对）。
- sparse 写回点集中在 `validRows*sizeof(dtype)` 非 32B 对齐 → AC-008。

误用信号（修复方向错误）：

- 把 Fixpipe `dstStride` 改成 `kvRowsAlign` 想"省点空间" → 尾块读回整块错位（当前 quant_sparse_flash_mla `dstStride=s2BaseSize=128` 写死是正确的，不要改）。
- 把 `LoadNdGmToNzL1` 的 `ld` 改成 `kvRowsAlign` 想"只读有效行" → 下游按 `BLOCK_N` 列读，尾块错位。
- 只验 basic 对齐用例（`seq_len=64/128`）就放过 → 整块 64×64 不暴露，回归在尾块用例爆发。

## 规避（怎么写 kernel 不踩——正向建议）

### 对照可工作的尾块路径

1. 改 attention 类尾块路径前，先 trace 一遍已验证的 `flash_attention/kernel` 尾块路径（`ComputeMM1` 写 S、`ComputeMM2` 读 P），把维度约定作为基线。

### Fixpipe 写 S workspace（ComputeMM1）

显式设置并保持尾块行 pitch：

- `mSize = BLOCK_M`
- `nSize = kvRowsAlign`（= `AlignUp(tailValid, C0)`，按硬件 fractal C0 对齐的有效列）
- `srcStride = AlignUp(BLOCK_M, C0)`
- `dstStride = BLOCK_N`（**写死块宽，不跟尾块有效列**）

### LoadNd 读 P workspace 入 L1（ComputeMM2）

- `LoadNdGmToNzL1` 的 `ld` 参数 = `BLOCK_N`（**不写成 `kvRowsAlign`**）。
- `dstNzC0Stride` = `BLOCK_M`。

### 验证纪律

2. 修复后必须跑**包含非对齐 `seq_len` 的全量验证**（`seq_len=97/200/3` 等典型尾块 case），不只跑 basic 对齐用例。最小复现双 case：一个 `seq_len=BLOCK_N`（整块）+ 一个 `seq_len=BLOCK_N+1` 或明显非对齐值（尾块），通过后再跑 full correctness gate。已验证基线：pattern 源算子 `causal_attention` 修 `causal_attention_cube.h` Fixpipe 参数 + P 读 stride 后 `19/19 PASS (100%)`（2026-05-12，含非对齐 case）。
3. `DumpTensor` 在 workspace 写后、读前双向取点，确认 producer 行 pitch 与 consumer 读 stride 一致。

### 不要这样改

4. **不要为了"省 workspace"把尾块压缩成 `kvRowsAlign` 列行 pitch**：除非 Vector/Cube 两侧都按相同压缩 stride 读写（此时不适用本 pattern），否则尾块必错。
5. **不要把 m/n 传反**：Fixpipe `mSize/nSize` 传反在整 64×64 块数值碰巧对、尾块立刻暴露，回归不可见。
6. 改 cube 路径时（如 quant_sparse_flash_mla 改 cube 分支）须重新核对此处的 `dstStride=s2BaseSize` 约定——这是已知高危点，不要顺手"优化"成 `kvRowsAlign`。

## 关联优化技巧（与哪些 techniques/ 技巧相关，互引）

- **AC-005 gm_forward_fence_sparse_attention**：姊妹 pattern。AC-005 是 GM→UB→GM 转发链**缺同步**致首拍全 0/慢一拍（搬运依赖），AC-004 是 workspace **行 pitch 维度约定错**致稳态数值错位（布局契约）。attention 类共享 workspace 中转结构，两者常需先后排查：首拍全 0 先查 AC-005，对齐 PASS/非对齐 FAIL 先查 AC-004。
- **AC-008 datacopypad_blocklen_byte_alignment**：同属 workspace / 搬运布局契约失效。AC-008 是 `blockLen` 非 32B 字节对齐，AC-004 是行 pitch 跟错维度。sparse 写回点若同时非对齐 + 尾块，两者叠加。
- **AC-023 l1_nz_l0b_stride_match_ktile**：手写 fractal 路径的 stride 维度错配（L1 NZ→L0B `colC0Stride` 跟 K tile 而非 N）。AC-023 是 B 侧 L1→L0B stride，AC-004 是 S/P workspace Fixpipe/LoadNd 行 pitch，同属"stride 跟错维度"家族，逐路核对方式相通。
- **X18 direct-mmad-handwritten-fractal**：本 pattern 是手写 Cube fractal + Fixpipe 路径的精确性代价之一。不熟悉 fractal/stride 约定强行手写，尾块行 pitch 错（AC-004）与 B macro-fractal 排布错（AC-046/AC-023）是同类 debug 成本，优先用高阶 `Matmul<>` / FA 模板自管 stride。
- **X11 static-kernel-tilingkey-bitfield**：尾块路径常由 TilingKey 分支区分（尾块 vs 整块、SWA vs CSA vs full mask），TilingKey 分支越多，每分支的 Fixpipe/LoadNd stride 系数越要逐路核对，照抄整块系数到尾块分支即触本 pattern。
- **techniques/ attention 流水技巧**（X02 cube-vector handshake / X03 pingpong / X13 online-softmax-streaming-lse）：attention 类 workspace 中转 + softmax + P@V 是本 pattern 的高发结构，设计 cube↔vec workspace 行 pitch 契约时即应固定 `BLOCK_N` pitch，不要事后在尾块分支补。
