<!-- 生成物：由 scripts/apply_patches.py 从 vendor/ + patches/overlay/ 重建。
     直接改本文件会被下次重跑静默抹掉——build/ 每次都是 rmtree 后全量重建。
     要改就改 vendor/ 原文、patches/overlay/ 整文件替换，或 apply_patches.py 的变换规则。 -->
# AC-004：非对齐 seq_len 的 tail block workspace stride 错位

- 状态：候选
- 命中次数：2
- 有效修复次数：2
- 误用次数：0
- 适用阶段：AscendC

## 适用场景

Causal Attention 或 Flash Attention 类流水 kernel，`seq_len` 不是 `BLOCK_N` 的整数倍，Cube 侧把 `S=QK^T` 写入 workspace，Vector 侧写 `P` 后再由 Cube 侧读取 `P` 做 `P@V`。

## 典型现象

`seq_len` 对齐用例通过，非对齐用例失败；`head_dim` 本身是 `BASE_K` 对齐的，排除 `D` 尾维问题后仍然失败。常见失败 case 包括 `seq_len=97`、`seq_len=200`、`seq_len=3`。

## 常见原因

尾块实际 KV 行数为 `tailValid`，Cube 计算时会使用 `kvRowsAlign=AlignUp(tailValid, C0)`。但 workspace 的逻辑布局仍然是每行 `BLOCK_N` 列：

- `S` 写入 workspace 时，`Fixpipe` 的 `mSize` 应为 `BLOCK_M`，`nSize` 应为 `kvRowsAlign`，`dstStride` 应保持 `BLOCK_N`。
- `P` 从 workspace 读入 L1 时，源 ND 行长应保持 `BLOCK_N`，不能改成 `kvRowsAlign`。

如果写入时把 `mSize/nSize` 传反，或读取时把源 stride 写成 `kvRowsAlign`，整块 `64x64` 时不暴露，尾块会发生行列布局错位，导致 softmax 或 `P@V` 使用错误数据。

## 修复清单

1. 对照可工作的 `flash_attention/kernel` 尾块路径，检查当前算子的 `ComputeMM1` 和 `ComputeMM2`。
2. `ComputeMM1` 的 `Fixpipe` 写 `S` workspace 时显式设置：
   - `mSize = BLOCK_M`
   - `nSize = kvRowsAlign`
   - `srcStride = AlignUp(BLOCK_M, C0)`
   - `dstStride = BLOCK_N`
3. `ComputeMM2` 从 `P` workspace 读入 L1 时，`LoadNdGmToNzL1` 的 `ld` 参数使用 `BLOCK_N`，`dstNzC0Stride` 使用 `BLOCK_M`。
4. 修复后必须跑包含非对齐 `seq_len` 的全量验证，不只跑 basic 对齐用例。

## 反例和不适用场景

- 如果所有失败都只发生在 `head_dim % BASE_K != 0` 的 case，应优先检查 `D` 尾维路径。
- 如果 `S/P` workspace 本来就是压缩尾块布局，且 Vector/Cube 两侧都按相同压缩 stride 读写，则不适用本条。
- 如果只有 bfloat16 失败而 float16 同 shape 通过，还需要同时检查 dtype 分发和 mask 值表示。

## 证据来源

- current_task（causal_attention），2026-05-12：`bash ${VALIDATE_all}` 中非对齐 `seq_len` 用例失败；修复 `causal_attention_cube.h` 中 `S` workspace `Fixpipe` 参数和 `P` workspace 读取 stride 后，验证 `19/19 PASS (100%)`。
