# AC-023 int8_cube_b_l1_l0b_stride_contract（AC-023）

## pattern 本质

手写 INT8 Cube matmul 中，B 侧 L1→L0B 的搬运走 `LoadNdGmToNzL1` → `LoadNzL1ToZnL0B` 两段。失效的硬件根因在两段的**语义错位**：

`LoadNdGmToNzL1(b1Local, B, kLen, baseN, bDValue)` 把 B 的一个 tile 以 `m=kLen, n=baseN` 的形状摆进 L1 的 NZ fractal。NZ fractal 的 column-C0 stride 语义此刻是**当前 tile 的 M 维，即 `kLen`**（B 矩阵转置后 K 落在 M 位）。

随后的 `LoadNzL1ToZnL0B(b2Local, b1Local[offset], kLen, baseN, colC0Stride)` 第三段 `colC0Stride` 内部被换算成 `srcStride = colC0Stride / 32`，决定 L0B 从 L1 NZ 上跨多少 C0 单元取步。若误传 `baseN` 作 `colC0Stride`，L0B 会按 N 维跨步读 L1，而 L1 里实际是 K 维跨步排布——`k0=32` fractal 的 K 行被错位读取，Cube 拿到的 B 不是预期矩阵。

INT8 Cube 的 fractal C0=32（fp16 C0=16、FP8 c0=16/last=32 不同），故此 pattern 与 AC-021（N/K 按 C0=32 对齐）正交：AC-021 解决"对不对齐"，AC-023 解决"已对齐但 stride 参数传错维度"。失效的算法层面表现是：单 K tile（K=64）正确，多 K tile 累加（K=128/160/192/320/512）或 K tail 清理时跨步错位，数值 mismatch 但不报编译错、不 TIMEOUT。

baseK 变体：int32 acc 仅 tile 边界行（0, 63）EXACT、内部行（8/16/32/38/48）错约 15。根因是 `LoadNzL1ToZzL0A channelSize = kExtension = baseK`，baseK=256 时单次 LoadData3D 的 K-extension 跨 int8 k0=32 fractal 破坏内部 m0=16 sub-block 行。边界行正确具有欺骗性——用 row0-only DumpTensor 自检会误判 Cube 已正确。

## 跨算子命中点

| 算子 | 类 | 命中分支 / file:line | 失效模式 |
|---|---|---|---|
| grouped_matmul | gmm | GMM antiquant NZ 路径 `SetGlobalBufferW`（grouped_matmul.h:511，`wOffset=tailN×AlignUp<16>(k)`）；A8W4 MSD NZ pre-process（`isA8W4MSDPreNZ=1`，grouped_matmul.cpp:271） | 固定 baseK + 多 K tile 累加 / K tail 清理时，B 侧 L1 NZ stride 与当前 K tile 不匹配致精度错；K=64 单 tile 过、K=128 多 tile 错的典型回归 |
| grouped_matmul_activation_quant | gmm | `block_mmad_mx.h:431-571`（CopyInL0A/CopyInL0B 用 `LoadData2DParamsV2` + `LoadData2DMxParams` 手动 L1→L0B，`srcStride/dstStride/mStep` 对 transB/NZ/FP8 分情况设值） | MX scale 沿 K 每 64 一组，`loadData2DMxParams.srcStride=mxScaleKL1B16_`；K-tail/baseK 调整时 srcStride 与当前 tile K 不匹配出现回归。FP8 c0=16/last=32 与 int8 c0=32 不同，照抄 int8 系数即错 |
| prompt_flash_attention | attention | arch22 KV-int8 antiquant 路径：`LoadNdGmToNzL1` → `LoadNzL1ToZnL0B`（MSD / KV antiquant 路径） | 固定 baseK 多 K tile 累加或 K tail 时 stride 不匹配，KV antiquant 结果错 |
| dual_level_quant_batch_matmul | nn-matmul（二级量化 mxfp4 GEMM，CV-fusion 1C2V） | NZ weight L1→L0B：`cube_compute_tools.h:116-144`（`LoadBAndScaleL1ToL0`，`bL0Load2dParams.srcStride=CeilAlign(nL1Align*ONE_BLK_SIZE, L0AB_OPERATE_UNIT=512)` 须匹配 baseK tile）；NZ B 入 L1：`cube_compute.h:168-180`（DataCopyPad2D blockCount×blockLen 直接读 NZ）；scale Dn2Nz：`cube_compute.h:182-205` / `cube_compute.h:208-222`（`DataCopyScaleGmToL1` + `ConfigScaleDn2NzParams dstNzC0Stride=ceilDiv(scaleKL1GroupNum,2)`）；A Nd2Nz：`cube_compute.h:149-165`；fp4 C0：GetC0Size fp4=128（cube_compute.h:71） | NZ weight 在 L1→L0B 搬运时 srcStride 与 K tile 不匹配；MX scale Dn2Nz dstNzC0Stride 与 group 数错位；多 K-tile 累加 / K-tail 清理后数值错 |
| quant_batch_matmul_inplace_add (QBMMIA) | nn-matmul（quant matmul + inplace add fusion；A5-only cube basic-API / Blaze-Tensor-API family） | MX/HIF8 cube 路径 B 侧 L1 NZ 搬运；调 QBMM 内部 Blaze/Cmct `BlockMmad` 的 B split 参数 | 多 K-tile 累加或 K-tail 清理后，K=64 单 tile 过但 K=128/160/320 多 tile mismatch 约 15-39%；调 B split 参数时 `colC0Stride` 语义须是当前 tile 的 K（stride）非 baseN |

## 判据/信号

- **精度特征**：`K=64` 单 K tile case 通过，`K=128/160/192/320/512` 多 tile 或 tail-K case 失败；mismatch 是数值差异，非编译错非 TIMEOUT。
- **回归特征**：某次 K-tail / B split edit 后，原本正确的 kernel 突然出现精度回归——优先怀疑本 pattern。
- **baseK 变体特征**：int32 acc 仅 tile 边界行（如 0, 63）EXACT、内部行（8/16/32/38/48）错约 15。**row0-only DumpTensor 自检会假阳性 PASS**——必须全行 / 多行差分。
- **前置排除**：N/K 已按 INT8 C0=32 对齐（AC-021 已排除）；纯 Vector kernel / 完全用高阶 `Matmul<>` 自管 B 搬运的 kernel 不适用。
- **Dn2Nz scale 变体特征**（dual_level_quant_batch_matmul）：MX scale dstNzC0Stride 与 group 数错位时，单 group（K=64）正确、多 group（K=128/160）错。

判别示例（debug 源）：接手时 `basic[0] K=64` 通过、`basic[1] K=128` 失败、mismatch 约 39.26%；对照历史 edit 发现 `SplitB` 中 `LoadNzL1ToZnL0B(..., kLen, baseN_, kLen)` 被改成 `LoadNzL1ToZnL0B(..., kLen, baseN_, baseN_)`，恢复 `colC0Stride=kLen` 后 basic 2/2、general 20/20、all 22/22 PASS。

## 规避

错误写法（第三段误传 baseN）：

```cpp
LoadNdGmToNzL1(b1Local, B, kLen, baseN_, bDValue_);
LoadNzL1ToZnL0B(b2Local, b1Local[offset], kLen, baseN_, baseN_);
```

正确写法（colC0Stride 跟当前 K tile）：

```cpp
LoadNdGmToNzL1(b1Local, B, kLen, baseN_, bDValue_);
LoadNzL1ToZnL0B(b2Local, b1Local[offset], kLen, baseN_, kLen);
```

落地规则：

1. **colC0Stride / srcStride 跟 K-tile，不跟 N**：B 侧 `LoadNdGmToNzL1` 若 `m=kLen`，L0B split 的 `colC0Stride` 通常应为 `kLen`。若旧 SplitB 参数名为 `colC0Stride`，K-tail 清理时不要改成 `baseN_`——它的语义仍是 B L1 NZ 的 K-tile stride。NZ weight 直读路径（dual_level_quant）的 `LoadBAndScaleL1ToL0` 的 `bL0Load2dParams.srcStride` 同理须匹配 baseK tile。
2. **内层 srcStride 核对**：检查 `LoadNzL1ToZnL0B` 是否内部算 `srcStride = colC0Stride / 32`；若是，传 `baseN` 会跨错维度。A5 Blaze/Cmct 路径调 `BlockMmad` B split 参数时，确认其 `colC0Stride` 语义是当前 tile K 非 baseN。
3. **MX scale Dn2Nz 单独核对**（dual_level_quant）：`ConfigScaleDn2NzParams dstNzC0Stride=ceilDiv(scaleKL1GroupNum,2)` 与 group 数绑定，K-tile 调整须同步重算；勿与 int8 weight 的 srcStride 系数混用。
4. **baseK 变体修复方向是降 baseK + L0C 累加**：baseK 256→128，K 改在 L0C 上跨 `ceil(K/128)` 个 K-tile 累加（baseK=256 时 LoadData3D K-extension 跨 int8 k0=32 fractal 破坏 m0=16 sub-block 行）。
5. **最小复现双 case 验证**：一个 `K=64` 单 tile case + 一个 `K=128` 两 tile case 做最小复现；通过后再跑 full correctness gate。仍失败再看 `cmatrixInitVal`、L0C 累加生命周期、workspace stride、Fixpipe stride。
6. **DumpTensor 必须全行 / 多行差分**，不可只看 row0。

## 关联技巧互引

- **X18 direct-mmad-handwritten-fractal**：本 pattern 是 X18「绕过高阶 Matmul<> 手写 fractal」路径的主要 debug 失效模式之一。X18 的负优化条件明确写明"不熟悉 fractal 布局强行手写 → B 的 macro-fractal 排布错（AC-046），debug 成本远超性能收益"。AC-023 是 L1 NZ→L0B stride 维度的具体排布错，与 AC-046（L1/L0C pingpong reverse dep + K-tail 对齐）同属手写 fractal 的精确性代价。优先用高阶 `Matmul<>` 模板（X18 shape 驱动选择：不熟悉 fractal 布局应优先高阶）。
- **X11 static-kernel-tilingkey-bitfield**：手写 fractal 路径常配合 TilingKey 区分 transB/NZ/FP8 等子路径（grouped_matmul_activation_quant `block_mmad_mx.h:431-571` 即按 transB/NZ/FP8 分情况设 srcStride）；TilingKey 分支越多，每分支的 stride 系数越要逐路核对，照抄 int8 系数到 FP8 路径即触本 pattern。
- **AC-021 int8_cube_n_c0_alignment**：前置 pattern。本 pattern 处理"N/K 已按 C0=32 对齐但 L1 NZ stride 参数错"的情况；先排 AC-021（对齐），再排 AC-023（stride 维度）。
- **AC-022 grouped_matmul_llm_tile_retune**：同属 GMM 类负优化，关注 baseM/baseN/baseK tile 选择；本 pattern 的 baseK 变体（256→128）即 tile retune 的一种具体修复方向，但动机是正确性（fractal 行破坏）而非 duration。
