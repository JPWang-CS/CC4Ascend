# k_padded_65536_a_stride_limit（AC-031）

## pattern 本质

INT8 / 量化 Cube 路径上，A 矩阵从 GM/L1 经 `LoadData2D` / `LoadData` 装入 L0A 时，**A 侧 srcStride / dstStride 是 16 位无符号字段**（uint16），单步最大 `65535`。当 K 方向 padding 后 `K_padded` 把单 tile 的 A 物理行 stride 推到 ≥ 65536，stride 字段发生**回绕或被硬件判为 illegal config**，结果分两类失效：

1. **AICore illegal config**：硬件拒绝该 stride，单核直接报非法配置（典型出现在 `baseM=1` 极窄 tile，A 单行物理跨度大、stride 字段先到顶）。源 pattern 的证据：`K=65528 failed on the second row with baseM=16`，`baseM=1 caused an AICore illegal config`。
2. **逐行失配**：stride 回绕后第一行（K 起始为 0）仍对，第二行起 L0A 读到的 A 行起点偏移错位，输出只在 `M>1` 的后续行出现数值错（小 K / tail K / tail N 因 tile 小、stride 远未达上限故 PASS）。

硬件根因：L0A/L0B 是片上 SRAM，`LoadData2DParamsV2.srcStride` / `dstStride` 以 **L0AB_OPERATE_UNIT（=512 Byte）为单位**计数（`gmm_fr_weight_quant_cube_compute_tools.h:31,99-100`）。stride 字段是 16 位，故理论上限 `65535 * 512B`，但部分 Cube 微架构的 ND2NZ / LoadNdGmToNzL1 通路把行 stride 限到更紧的 `65536`（IFA `CheckDataCopyNd2Nz` 注释：`DataCopy ND2NZ 指令不支持行 Stride 大于等于 65536`，`incre_flash_attention_tiling_check.cpp:1089-1092`）。两条通路叠加，K_padded 接近 65536 即触碰同一片 16 位字段墙。

算法根因：C0 padding（INT8 的 C0=32 / FP16 的 C0=16）会把逻辑 K 向上对齐到分形倍数，再叠加 tile 切分与 L1 全载（`A_FULL_LOAD_MODE`），单 tile 的 `curPadAKL1` 可被放大到接近上限。这不是单点 bug，而是"K 大 + A 全载 + 量化分形 padding"三者叠加的结构性约束。

## 跨算子命中点

| 算子 | 类 | 命中分支 file:line | 失效模式 |
|---|---|---|---|
| grouped_matmul_activation_quant | gmm | `ops-transformer_AI/gmm/common/cgmct/block/block_mmad_mx.h:450-499`（transA 路径，m1 奇数退化为 MIN_STEP 逐次 LoadData+PipeBarrier）；transA 在本算子恒 false（`op_host/op_tiling/arch35/grouped_matmul_activation_quant_tiling.cpp:116`） | 当前不走该路径（tiling 钉死 transA=false）；A 全载（`A_FULL_LOAD_MODE`）与 transA 互斥，`CanEnableThreeL1Buffer` 亦拒绝 transA。若未来放开 transA，需重审 stride 上限——transA 时 `srcStride=CeilDiv(curPadAKL1, BLOCK_CUBE)`（`:458`），K_padded 大时触碰上限 |
| grouped_matmul_swiglu_quant_v2 | gmm | fusion key=3（`A8W8_FUSION_KEY_MODE=3`，`op_host/op_tiling/grouped_matmul_swiglu_quant_v2_tiling.h:148`；tiling 置位 `op_host/op_tiling/grouped_matmul_swiglu_quant_v2_fusion_tiling.cpp:131`）；stride 公式 `srcStride=CeilDiv(mL1AlignSize*ONE_BLK_SIZE, L0AB_OPERATE_UNIT=512)`（`gmm/grouped_matmul_finalize_routing/op_kernel/arch35/weight_quant_basic_block/gmm_fr_weight_quant_cube_compute_tools.h:99-100`） | a8w8 A2A3 路径，K 接近 65536 时 A 侧 stride 溢出/非法配置风险；`baseM=1` 触发 AICore illegal config（与源 pattern 同源） |
| incre_flash_attention | attention | KV INT8 antiquant Cube（`MM_OUT_T=int32_t`，`op_kernel/arch22/incre_flash_attention_preload.h:145`）；ND2NZ stride 硬限守卫（`op_host/incre_flash_attention_tiling_check.cpp:1089-1092`，`headDim_*numKvHeads_ >= 65536` 时拒绝 `CheckDataCopyNd2Nz`）；`EnableCubeViewMM` 入口（`op_host/incre_flash_attention_tiling.cpp:715`） | ND2NZ 行 stride ≥ 65536 时 CubeViewMM 路径被 tiling 显式拒绝，回退 Vec；若守卫漏放即触发 illegal config |
| quant_batch_matmul_inplace_add（QBMMIA） | nn-matmul（quant matmul + inplace add 融合；A5-only Cube basic-API / Blaze-Tensor-API 族） | MX basic-API tiling（`op_host/op_tiling/quant_batch_matmul_inplace_add_mx_basic_api_tiling.cpp:103,107`，`k=uint32(kSize)`、`baseK=uint16`）；MX/HIF8 Cube kernel 入口（`op_kernel/arch35/qbmmia_mx_basic_api_cmct.h:76`，baseM/baseN/baseK 经 QBMMTiling 下发）；L0A 物理墙守卫（`tests/ut/op_host/test_quant_batch_matmul_inplace_add_tiling.cpp:209`，`L0A_SIZE=65536`） | MX/HIF8 大 K（K 接近 65536）场景：本算子走 Matmul 高阶 API（L0A stride 由模板托管非裸 LoadData2D），无显式 srcStride 公式可自查，但仍受 L0A=64KB 物理墙与 baseK 字段位宽约束；极端大 K 时 baseM=1 可能触发 AICore illegal config（与源 pattern 同源），M>1 仅后续行失配。K 由 tiling 自动分 stepKa，常规 K 安全，极端大 K 需关注 |
| ai_infra_matmul | omni-matmul（ops-nn omni-ops AiInfraOps:: 命名空间，对应 ops-transformer GemmV3 系移植物；target A2A3=ascend910b / A3=ascend910_93） | K 维 stride 上界（`op_host/ai_infra_matmul_common.h:60`，`ND2NZ_ON_THE_FLY_LIMIT=65535`）；nd2nzA/nd2nzB 分发判定（`op_host/ai_infra_matmul_base_tiling.cpp:487-493`，`innerSize > ND2NZ_ON_THE_FLY_LIMIT` 置 nd2nz flag）；nd2nz vector tiling 入口 `DoNd2NzVectorTiling`（`op_host/ai_infra_matmul_base_tiling.cpp:1100`） | 大 K（K 接近 65536）场景：`innerSize > 65535` 时 host 强制走 ND2NZ vector tiling 路径（非 on-the-fly），从源头规避 A-side multi-row stride 越界；若守卫漏放即触碰 ND2NZ/DataCopy2L1 行 stride ≥ 65536，与 IFA `CheckDataCopyNd2Nz` 同源墙 |

## 判据 / 信号

- **K 接近上限（65528~65535 实测、65536 理论墙）**：源 pattern `K=65528 failed on the second row with baseM=16`。`MATRIX_INNER_DIM_LIMIT_SIZE=65536`（`gmm/common/cgmct/utils/common_utils.h:28`）是 host 侧 K 维硬上限守卫（`kernel_grouped_matmul.h:326`）。ai_infra_matmul 用更紧的 `ND2NZ_ON_THE_FLY_LIMIT=65535`（`common.h:60`）作 ND2NZ 触发阈值。
- **baseM=1 触发 AICore illegal config**：单行物理跨度最大，stride 字段先到顶；M>1 时第一行对、后续行错（逐行失配，非全错）。
- **现象分层**：小 K / tail K / tail N PASS，只有 M>1 且 K 大的行失配 → 典型 stride 越界特征，区别于全错（搬运起点错）与随机错（精度/数值溢出）。
- **硬件报错**：AICore illegal config（Cube 微架构拒绝非法 stride 配置），msprof / plog 可见；非 timeout、非 OOM。
- **tiling 守卫信号**：IFA 在 `CheckDataCopyNd2Nz` 显式判 `>= 65536` 即 return false（`tiling_check.cpp:1090`）；ai_infra_matmul 在 `base_tiling.cpp:487-493` 判 `innerSize > 65535` 置 nd2nz flag——出现该回退即说明命中此约束。

## 规避

1. **优先 segmented-K / packing 设计**：K 大时沿 K 切分多段累加（SplitK），单段 `curPadAKL1` 远低于 65536，stride 字段安全。源 pattern 建议 `Prefer segmented-K/packing design`。对应技巧 X25。
2. **baseM 不取 1**：`baseM=1` 是 illegal config 的最易触发点；M 维有余量时取 `baseM>=16`，让 stride 字段有冗余。源 pattern `baseM=1 caused an AICore illegal config`。对应技巧 X22（窄 shape 特例调 baseM/baseN）。
3. **A 全载与 transA 二选一**：`A_FULL_LOAD_MODE` 与 transA 互斥（block_mmad_mx.h），全载把整 K 装进 L1 直接推高 `curPadAKL1`；K 大时禁全载、改分批 LoadData，从源头压住 stride。对应技巧 X26（全载小 shape）/ X07（L1 depth / stepK 错峰）。
4. **窄上界 fallback 必须显式标注**：benchmark-only 的回退路径要在 trace / perf 报告里写明，不得静默走。源 pattern `benchmark-only fallback must be explicit`。
5. **tiling 守卫前置**：IFA 在 host tiling 直接判 `headDim_*numKvHeads_ >= 65536` 拒绝 ND2NZ（`tiling_check.cpp:1090`）；ai_infra_matmul 在 `base_tiling.cpp:487-493` 判 `innerSize > ND2NZ_ON_THE_FLY_LIMIT` 切 ND2NZ vector 路径——量化/Cube 路径写新算子时，host 侧应同步加 65536 守卫，kernel 不裸奔。
6. **stride 公式自查**：写 `LoadData2D` 时若 `srcStride` / `dstStride` 用 `CeilDiv(物理行字节数, 512)`（如 `gmm_fr_weight_quant_cube_compute_tools.h:99-100`），必须反算该值是否 < 65536；超限即切更小 tile。走 Matmul 高阶 API（QBMMIA）时无裸公式可查，须以 L0A=64KB 物理墙反推 baseK 上限。

## 关联优化技巧

- **X25（SplitK/SplitN/SplitG 凑满核）**：K 切分是本 pattern 的首选规避，二者同向——切 K 既凑满核又压 stride。
- **X22（narrow special-case baseM/baseN）**：规避第 2 条直接对应——K 大时显式避开 `baseM=1` 特例。
- **X26（FULL_LOAD 小 shape）**：互斥面——全载是本 pattern 的诱因之一，K 大时全载须让位于 SplitK。
- **X07（L1 depth / stepK 错峰）**：替代面——不做全载时用 stepK + depthA1 双缓冲管理 L1，单 stepK 的 `curPadAKL1` 天然受控。
- **X06（L1 matrix residency reuse）**：L1 复用设计同样受 stride 上限约束，K 大时复用窗口须配合 SplitK 收缩。

## 硬件约束（ini 真值）

L0A/L0B 容量与 stride 字段位宽源自 `AscendC_platform/*.ini`：910B1 / 910B / 950 的 `l0_a_size` / `l0_b_size` 均 `65536`（64KB）。stride 字段 16 位上限与 L0 容量同源（64KB=65536B），故 K_padded 触碰 65536 既是 stride 字段墙也是 L0 物理墙，二者不可分。
