# AC-021 int8_cube_n_c0_alignment + AC-023 int8_cube_b_l1_l0b_stride_contract + AC-043 int8_cube_n_static_baseN_load_tail_in_vector（AC-021）

## pattern 本质

本簇是手写 INT8 Cube matmul 在 B/N/K fractal 装载上的三类精确性失效，常以"对齐、stride、尾块静态化"三连失效的姿态联合出现，根因同源：**INT8 Cube fractal C0=32 是硬件基本块，B 侧 L1 NZ → L0B 的所有 stride/形状参数必须落在 C0=32 的静态分形语义上，validN/padN/colC0Stride 任何一处偏离都让 L0B 按错维度跨步取数**。

三条 sub-pattern 互为前置/正交，排查有顺序：

- **AC-021（对齐层）**：INT8 Cube fractal C0=32（fp16 C0=16、FP8 c0=16/last=32 不同）。B 侧 `LoadNdGmToNzL1`、`LoadNzL1ToZnL0B`、`Mmad`、`Fixpipe` 的 N/K 相关参数必须满足 C0=32 对齐。若 `baseN`/`padN`/`baseK` 只按 16 对齐（Cube row granularity），L1/L0B/Fixpipe 会按 32 粒度解释数据，尾列读写错位。失效表现是 N tail / 小 N case（N=16/48/80/96）精度失败，输出像 Cube/Fixpipe 读到垃圾列。arch22（A2A3）ND 模式仍受 C0=16 约束（与 fp16 C0=16 一致），N 非整除对应 C0 → 确定性大面积错（非竞态）。

- **AC-023（stride 维度层）**：已对齐后，B 侧 `LoadNdGmToNzL1(b1Local, B, kLen, baseN, bDValue)` 把 B tile 以 `m=kLen, n=baseN` 摆进 L1 NZ，**此时 L1 NZ 的 column-C0 stride 语义是当前 tile 的 K 维（即 `kLen`）**——B 转置后 K 落在 M 位。若 `LoadNzL1ToZnL0B(..., kLen, baseN, colC0Stride)` 误传 `baseN` 作 `colC0Stride`（内部换算 `srcStride = colC0Stride / 32`），L0B 按 N 维跨步读 L1，而 L1 实际是 K 维跨步排布，k0=32 fractal 的 K 行错位。单 K tile（K=64）正确，多 K tile（K=128/160/192/320/512）累加或 K tail 清理时数值 mismatch，非编译错非 TIMEOUT。

- **AC-043（尾块静态化层）**：同一个 kernel 处理 `N < baseN` 或 N tail 时，INT8 B 侧 L0B 的 NZ/Zn fractal 装载按 C0=32 与**静态 tile 形状**组织，`validN` 是逻辑尾块宽度，不是低阶 L0B 装载的稳定 tile 宽度。若把 `validN` 传进 `LoadNzL1ToZnL0B`/`Mmad`，L0B repeat/split 只填部分 N-fractal，Fixpipe/Vector 仍按 workspace tile 读，半列正确半列错误。正确策略是 **Cube 全程静态 `baseN`，只在 Vector epilogue/writeback 用 `validN` clamp 逻辑列**。

**baseK 变体（欺骗性极强）**：int32 acc 在 `baseK=256` 时仅 tile 边界行（0/63）EXACT、内部行（8/16/32/38/48）错约 15。根因是 `LoadNzL1ToZzL0A channelSize = kExtension = baseK`，baseK=256 时单次 LoadData3D 的 K-extension 跨 int8 k0=32 fractal 破坏内部 m0=16 sub-block 行。边界行正确有欺骗性——row0-only DumpTensor 自检会假阳性 PASS。修复方向是降 baseK 256→128，K 改在 L0C 上跨 `ceil(K/128)` 个 K-tile 累加。

## 跨算子命中点

### GMM 类（手写 Cube fractal，A2A3 NZ 路径）

| 算子 | 命中分支 file:line | 失效模式 |
|---|---|---|
| grouped_matmul_finalize_routing_a8w8_pertoken | `grouped_matmul_finalize_routing_antiquant_a8w4_msd_l1_opt.h:329`（`nd2nzParams.dstNzC0Stride = Ceil(row, 16) * 16`，按 16 row 粒度）；W4A8L1Opt SMALLM baseN=128，n_<128 走 `CeilAlign(n_, 32)` 兜底 | n_<32 极小场景需核 16→32 粒度（与本 pattern 32 对齐精神一致）；best baseN=256/512/128 均 32 对齐通过 |
| grouped_matmul_swiglu_quant_v2 | `gmmsq_weight_quant_resplit_controller.h:89`（`KB_L1_SIZE=256` 固定）；`gmmsq_weight_quant_resplit_controller.h:168`（`kAlign = CeilAlign(kSize, BLOCK_CUBE)`）；`gmmsq_weight_quant_cube_compute.h:291`（`dstNzC0Stride = CeilAlign(nValue, BLOCK_CUBE)`）；`gmmsq_weight_quant_cube_compute.h:352-357`（`DoMmadCompute`，`k=CeilAlign(kL0,64)`，`unitFlag=3` update / `2` check-only） | 改 cube baseN 或 K tile 时须保 64/C0 对齐，否则 B 侧 fractal 错位；baseK=256 单次 LoadData3D K-extension 破坏 m0=16 sub-block 行 |
| grouped_matmul_a8w8o16_pertoken_cv | `kernel/matmul.h` SplitB `LoadNzL1ToZnL0B(..., kLen, baseN_, colC0Stride)`；`kernel/matmul_tile.h`；`kernel/dequant_scale.h`（Vector 尾块 validN 处理） | colC0Stride 误改 baseN_（应 kLen）→ K=128 多 tile 错 39.26%；validN 污染 L0B → N=32 半列正确半列错 |
| fused_quant_mat_mul_gelu | `kernel/pybind11.cpp`（host 侧 baseN/padN/baseK padding） | general[4] N=48 mismatch 22.08%、general[10] N=16 mismatch 87.50%；baseN/padN/baseK 按 32 对齐后 all 22/22 PASS |
| grouped_matmul_activation_quant | `block_mmad_mx.h:431-571`（CopyInL0A/CopyInL0B，`LoadData2DParamsV2`/`LoadData2DMxParams`，srcStride 按 transB/NZ/FP8 分情况） | MX scale 沿 K 每 64 一组，srcStride 与当前 tile K 不匹配回归；FP8 c0=16/last=32 与 int8 c0=32 不同，照抄 int8 系数即错 |

### NN-matmul 类（量化 GEMM / fusion，多 dtype 路径）

| 算子 | 命中分支 file:line | 失效模式 |
|---|---|---|
| dual_level_quant_batch_matmul（二级量化 mxfp4 GEMM，CV-fusion 1C2V） | `vec_compute.h:254`（`kGmOffset==0` 才搬 bias）；`vec_compute.h:264-283`（InitUb：`hasBias` 走 `InitUbToBias`，否则 `InitUbToZero`）；`vf.h:38-54`（`InitUbToBias` 把 bias 广播到 `cFp32Ub` 两块 64×128，配合 `MulAddDst` 累加） | bias FP32 直进 UB（`biasB32Gm_`），C2V handoff 须保 bias UB 可见性；非本簇 N/K fractal 对齐失效，但属 CV handoff 尾块静态化姊妹：bias 预转后只在 AIV 可见，跨核消费需同步 |
| quant_batch_matmul_inplace_add（QBMMIA，A5-only cube basic-API / Blaze-Tensor-API） | `helper.h:307`（`CheckParamsForMxQuant` 只校验 scale shape，不校验 baseN/baseK 对齐）；baseN/baseK 对齐在 v3 基类 `CalcBasicBlock` 做 | MX 路径 FP8 cube（E4M3/E5M2 C0=32 fractal）baseN/baseK 必须 32 对齐，否则尾列读写错位 → 小 N（N=16/48）shape 精度失败；调试小 N 失败先查对齐再查 scale |
| quant_batch_matmul_v3（量化批量矩阵乘 + dequant epilogue） | `qbmm UpdateSmallMTbeTiling`（baseN 走 64 步进，已规避 C0=32 问题）；自定义变体若改 baseN 对齐粒度即触 | W8A8 int8 cube 路径（cube_basic / BmmDequant）baseN/baseK 只按 16 对齐会致尾列错位，失败集中在小 N（N=16/48） |
| rotate_quant（rotation matmul + dynamic quant fusion） | `tiling.cpp`（`N_MIN=128`）；arch22 cube ND 模式受 C0=16 约束 | arch22 N 必须整除 8（C0=16 粒度），N 非 16 倍数（如 N=24）若不补 alignedN → 确定性大面积错（非竞态）；负优化：若放宽 N 约束支持非对齐而不补 alignedN，cube 输出错 |

## 判据/信号

同时满足多条即高度怀疑本簇（按 sub-pattern 分）：

**AC-021（对齐层）**：
- 对齐 case 通过，非 32 对齐 N（N=16/48/80/96）精度失败；失败集中在小 N 或 N tail。
- mismatch 比例可能很高（N=16 时 87.50%），输出像 Cube/Fixpipe 读写了垃圾列或错位 workspace。
- host 侧 `baseN = RoundUp(N, 16)`（wrong）而非 `RoundUp(N, 32)`（right）。
- 修 CrossCore timeout 后仍有少量 N tail 失败 → 优先查本 pattern，不要再继续改同步。
- arch22（A2A3）N 非整除 C0=16 → 确定性大面积错（非竞态、非 timeout），区别于随机失效。

**AC-023（stride 维度层）**：
- `K=64` 单 K tile case 通过，`K=128/160/192/320/512` 多 tile 或 tail-K case 失败；数值 mismatch 非编译错非 TIMEOUT。
- N/K 已按 C0=32 对齐，AC-021 不能解释 → 转查 colC0Stride 维度。
- 某次 K-tail / B split edit 后原本正确的 kernel 突然回归。
- **baseK 变体**：int32 acc 仅 tile 边界行（0/63）EXACT、内部行（8/16/32/38/48）错约 15。**row0-only DumpTensor 假阳性 PASS**——必须全行 / 多行差分。

**AC-043（尾块静态化层）**：
- kernel 编译运行无错，basic case 一部分元素 bit-exact、一部分列大面积错误。
- `N=32` 这类看似已按 C0 对齐的 case 仍失败。
- DumpTensor 发现 Cube workspace 后半段 N 列为 0/旧值/错列。
- 把 validN 传进 INT8 B 侧 L0B 装载后失败，撤回静态 baseN 后通过。

**排除信号**（不是本簇，转其他）：
- 纯 Vector kernel 无 Cube fractal 布局，不适用。
- 完全用高阶 `Matmul<>` 自管 B 搬运的 kernel，不适用。
- fp16/bf16 matmul 的 C0 与 int8 不同（fp16 C0=16），不能照搬 C0=32。

## 规避

正向写 INT8 Cube kernel 的纪律：

1. **host 侧 baseN/baseK/padN 强制 C0=32 对齐**（AC-021）：

```cpp
baseN = RoundUp(N, 32);          // not 16 for int8 Cube B/N fractal
baseK = RoundUp(K, 32);
baseN = max(baseN, 32);
baseK = max(baseK, 32);
padN = RoundUp(N, baseN);
padN = RoundUp(padN, 32);
```

`baseM` 仍按 Cube row granularity（常见 16 对齐）。host padding 与 kernel baseN 必须一致，输出写回只写逻辑 N 避免污染用户输出。arch22 ND 路径按 C0=16 对齐（N 必须整除 8）。

2. **colC0Stride 跟 K-tile，不跟 N**（AC-023）：B 侧 `LoadNdGmToNzL1` 若 `m=kLen`，L0B split 的 `colC0Stride` 通常应为 `kLen`：

```cpp
LoadNdGmToNzL1(b1Local, B, kLen, baseN_, bDValue_);
LoadNzL1ToZnL0B(b2Local, b1Local[offset], kLen, baseN_, kLen);  // not baseN_
```

K-tail 清理时不要把 SplitB 的 `colC0Stride` 改成 `baseN_`，它的语义仍是 B L1 NZ 的 K-tile stride。

3. **Cube 全程静态 baseN/baseM/baseK，validN 只在 Vector 端用**（AC-043）：

```cpp
// Cube: static fractal tile
LoadNzL1ToZnL0B(bL0, bL1, kLen, baseN, ...);
Mmad(cL0, aL0, bL0, baseM, baseN, kLen, ...);
// Vector: clamp logical validM/validN, DataCopyPad only valid output
```

workspace slot stride 仍按 baseN，不要因尾块改 validN。CV-fusion 路径的 bias 预转同理：bias 在 AIV 预处理进 UB 后，C2V handoff 须保 UB 可见性（只在 `kGmOffset==0` 搬一次）。

4. **baseK 变体修复方向是降 baseK + L0C 累加**：baseK 256→128，K 改在 L0C 上跨 `ceil(K/128)` 个 K-tile 累加（baseK=256 时 LoadData3D K-extension 跨 int8 k0=32 fractal 破坏 m0=16 sub-block 行）。

5. **量化 matmul 校验先对齐再查 scale/bias**：QBMMIA `CheckParamsForMxQuant`（`helper.h:307`）只校 scale shape，baseN/baseK 对齐在 v3 基类 `CalcBasicBlock` 做；调试小 N 失败先查对齐再查 scale，再查 bias UB 可见性。

6. **最小复现双 case 验证**：`K=64` 单 tile + `K=128` 两 tile；`N=32` + `N<baseN`；`baseM` 非 16 对齐 + 多 expert ragged groupList。通过后再跑 full correctness gate。仍失败再看 `cmatrixInitVal`、L0C 累加生命周期、workspace stride、Fixpipe stride。

7. **DumpTensor 必须全行 / 多行差分**，不可只看 row0——baseK 变体的边界行 EXACT 会假阳性 PASS。

8. **修复回归顺序**：先回跑原 FAIL case，再回跑 all correctness；不在 basic PASS 后直接收。

## 关联优化技巧

- **X18-direct-mmad-handwritten-fractal**：本簇是 X18「绕过高阶 `Matmul<>` 手写 fractal」路径的核心 debug 失效模式。X18 负优化条件明确写明"不熟悉 fractal 布局强行手写 → B 的 macro-fractal 排布错（AC-046），debug 成本远超性能收益"。AC-021/023/043 是手写 fractal 在对齐、stride 维度、尾块静态化三个具体落点的精确性代价。优先用高阶 `Matmul<>` 模板（X18 shape 驱动选择：不熟悉 fractal 布局应优先高阶）。
- **X11-static-kernel-tilingkey-bitfield**：手写 fractal 路径常配合 TilingKey 区分 transB/NZ/FP8 子路径（`grouped_matmul_activation_quant` `block_mmad_mx.h:431-571` 即按 transB/NZ/FP8 分情况设 srcStride）。TilingKey 分支越多，每分支的对齐系数/stride 系数越要逐路核对，照抄 int8 C0=32 系数到 FP8 c0=16 路径即触本簇。
- **X22-narrow-special-case-basem-basen**：小 N / N tail / 窄 shape 区间的 baseM/baseN 切换。本簇 AC-021 的"n_<32 极小场景需核"与 AC-043 的"N<baseN 尾块静态化"正是 X22 narrow special-case 在 INT8 Cube 上的正确性约束（X22 关注性能榨取，本簇是其前置正确性边界：narrow baseN 切换前必须先满足 C0=32 对齐 + 尾块静态装载）。
- **X06-l1-matrix-residency-reuse**：L1 矩阵驻留复用。本簇 AC-023 的 colC0Stride 错位发生在 L1 NZ→L0B 这一跳，正是 L1 residency 的出口；改 L1 复用策略（depthA1/stepKa）时若动到 K tile 边界，须同步核 colC0Stride 是否仍跟当前 kLen。
- **X07-l1-depth-stepk-stagger**：depthA1/stepKa 错峰。本簇 baseK 变体（256→128 + L0C 累加）即 stepKa/depthA1 调整的正确性约束：错峰可降 baseK，但降后须保 K 在 L0C 跨 tile 累加而非依赖单次 LoadData3D 的 K-extension。
- **AC-046 direct_mmad_fractal_layout_l1_reuse**（负优化，debug 源）：direct MMAD 的 fractal 映射与 L1/CO1 复用依赖，与 AC-023 同属手写 fractal 的精确性代价（L1/L0C pingpong reverse dep + K-tail 对齐），命中 6 次、有效修复 6 次，是本簇在高频手写路径上的姊妹 pattern。
