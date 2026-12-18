# AC-036 datacopy_transport_contract_units（AC-036）

> DataCopy 族参数的单位契约随 API / 结构体 / 操作数位置（UB 侧 vs GM 侧 vs L0C 侧）三轴变化：同一 `blockLen`/`stride` 字段名在 `DataCopy` 下是 32B datablock、在 `DataCopyPad`/`DataCopyExtParams` 下是 byte、在 L1→L0 `LoadData2DParamsV2` 下是 32B 块数、在 Fixpipe `srcStride` 下是 CO1 NZ 物理 fractal pitch。开发者按字段名一律当字节或一律当块数，触发静默行错位 / 尾块丢失 / Fixpipe 首 16 列对后 112 列错的稳定签名。负优化典型是"看着对、单位错"。

## pattern 本质（根因）

失效根因是 DataCopy / Fixpipe 族的**单位契约不统一**，而开发者依赖字段名而非（API × 结构体 × 操作数位置）三元组判单位：

1. **blockLen 单位随 API 切换**。`DataCopyParams.blockLen` 配 `DataCopy` 时按 32B datablock；配 `DataCopyPad` 时按 byte；`DataCopyExtParams.blockLen` 始终按 byte。同一结构体字段名跨 API 切单位是最高频误判入口。
2. **stride 单位随操作数位置切换**。UB 侧 stride 常按 32B datablock（sub-32B 行天然 padding 到 32B 槽）；GM 侧 stride 按 byte；L0AB 侧 `LoadData2DParamsV2.srcStride/dstStride` 按 32B 块数（`CeilDiv(bytes, L0AB_OPERATE_UNIT=512)`）。把 UB 侧 stride 当字节填小数（如 28），或把 GM 侧 stride 当 32B 块填，直接行间错位。
3. **validBytes 与 alignedBytes 混用**。GM 读写须用 valid（实际行字节）；UB 布局 / Vector 计算可用 aligned（32B 向上取整）。GM→UB 搬入时若 `blockLen` 误填 aligned bytes，尾块越界读 GM padding 区。
4. **Fixpipe srcStride 匹配当前 CO1 M pitch 非 baseM 容量**。`SetSingleShape(validM, validN, K)` 生成的尾块，CO1 NZ 物理 M pitch 以 C0_Size 为单位，须 `AlignUp(validM, 16)`。误填静态 tile 容量 `baseM=128`，出现"每个 N tile 首 16 列正确 / 后 112 列读错 CO1 位置"稳定签名。
5. **uint16_t 参数上限**。`DataCopyExtParams` 部分字段为 `uint16_t`，大 shape（310P S×D×N stride）可能溢出，触发 `CheckStrideSupport` 失败或静默截断；超出须拆 burst 或换结构体。
6. **srcStride=0 / 负 stride 不一定错**。UB 侧 `blockLen ≤ 32B` 且按 32B datablock 排布时连续 block stride 自然为 0；`srcStride = -blockLen` 可能是重复读同一 scale/offset 的有意技巧。机械改零 stride 或负 stride 会引入回归。

算法层面表现：整齐 shape（32B 倍数）case 全过、非整齐 case 失败；或 Cube M-tail 只错最后一行；或每个 N tile 首 16 列对后 112 列错而 N-tail 本身对；或 FP32 strided column 搬入 UB 后每值占独立 32B 槽、消费者按紧凑 LocalTensor 读到 padding。

## 跨算子命中点

| 算子 | 类 | 命中分支 / file:line | 单位契约 / 失效模式 |
|---|---|---|---|
| grouped_matmul_swiglu_quant_v2 | gmm（A5 arch35 weight-quant cube+vec basic-block） | ResplitController cacheline 对齐判断（`gmmsq_weight_quant_resplit_controller.h:126-131`，b8 查 `kSize%128`、int4/fp4 查 `kSize%256`）；非对齐触发 `weightL2Cacheable=true` → `UpdateGlobalAddr(weight, weightL2Cacheable)`（`gmmsq_weight_quant_vec_compute.h:176-179` 第 7 参）影响 weight 预取行为；Cube L1→L0 stride：`gmmsq_weight_quant_cube_compute_tools.h:96-99`（`mStep=kL0AlignSize/BLOCK_CUBE`、`kStep=CeilDiv(...)`、`srcStride/dstStride=CeilAlign(mL1AlignSize*ONE_BLK_SIZE, L0AB_OPERATE_UNIT=512)` 单位 32B 块数非元素）；Fixpipe `FixL0CToDst`（`gmmsq_weight_quant_cube_compute_tools.h:191-199`，`srcStride=CeilAlign(mL0Size, BLOCK_CUBE)` 匹配 CO1 M fractal pitch 非 baseM） | L0AB `srcStride/dstStride` 单位是 32B 块数（除 `L0AB_OPERATE_UNIT=512`），改 tail 搬运须核单位；Fixpipe `srcStride` 必须随当前 `mL0Size` 重算不能填静态 baseM。MX scale `LoadData2DMxParams.srcStride=CeilDiv(scaleKL1Size, 64)`（:109-110/:150-151）单位是 64-element group 数。误把任一当字节或当元素 → 多 K-tile 累加 / K-tail 清理后行错位 |
| ffn_to_attention | mc2（FFN→Attention 跨卡 token 分发，本质 HcclWindow 远端写非 compute kernel） | `DataCopyExtParams` 双用：写 UB→win tokenInfoTable（`ffn_to_attention.h:198` `dataCopyParams.blockLen=sizeof(int32_t)=4B`，stride=0）；读 GM x→UB（`:199` `xCopyParams.blockLen=axisH_*sizeof(xType)`，stride=0）；pad 关闭（`:200` `DataCopyPadExtParams{false,0,0,0}`）；GM 侧 offset/stride 全字节（`:220` `tokenDataOffset=...*sizeof(xType)`、`:225` `(tokenInfoTableOffset+...)*sizeof(int32_t)`、`:227` win addr 偏移） | blockLen 全用 byte（DataCopyPad 语义正确）。负优化风险：把 `tokenInfoTable.blockLen=4B` 当 32B 块数算（4/32=0）写 0 字节，或把 `H*sizeof(xType)` 当块数。GM 侧 offset 必须字节单位（HcclWindow 远端写按字节寻址）。当前写法已规避，单位错误只在误改时触发 |
| rotary_position_embedding | posembedding（RoPE BSND/SBND/全载多 layout） | membase strided 路径（`ai_infra_rotate_half.h:258` BSND `srcStride=(bcSecondDim-1)*dBytes` byte、`:260` SBND `srcStride=(bnSize-1)*dBytes` byte；UB 侧写回 `:326/:333` `dstStride=(2*bcSecondDim-1)*halfDBytes` byte、`:325` `srcStride=halfDPadBlocks` 32B datablock）；arch35 AB `SetLoopModePara` loop stride（`rotary_position_embedding_aba_and_ba.h:259/261/263` `loop2SrcStride=0`、`loop1SrcStride=S*D*sizeof(T)` byte、`DataCopyMVType::OUT_TO_UB`；`:291/293` BSND `loop2SrcStride=nTotalSize*S*D*sizeof(T)`；`:324/326` UB→OUT `loop2SrcStride=ubFactorN_*ubFactorS_*dAlign_*sizeof(T)`、`loop1SrcStride=ubFactorS_*dAlign_*sizeof(T)`） | UB 侧 stride 是 32B datablock（`halfDPadBlocks`），GM 侧 byte（`dBytes`），混用致行错位：把 UB 侧 stride 当字节填 → 偶数行对奇数行读 padding；把 GM 侧 stride 当 32B 块 → stride 缩 32 倍行重叠。`loop1SrcStride/loop2SrcStride` 随 `DataCopyMVType` 切单位（OUT_TO_UB / UB_TO_OUT 均 byte）。`uint16_t` 上限致 310P 大 shape（S×D）触发 `CheckStrideSupport`，须拆 burst |

## 判据/信号

精度特征（强信号）：

- **整齐 shape 全过、非 32B 对齐 shape 失败**：行数 / 列数 / D 维为 8/16/32 倍数 case PASS，余数 case FAIL。
- **Cube M-tail 只错最后一行**：单 K tile（K=64）对，多 K tile / tail 累加错；int32 acc 仅 tile 边界行（0, 63）EXACT、内部行（8/16/32/38/48）错约 15，**row0-only DumpTensor 自检假阳性**。
- **每个 N tile 首 16 列对、后 112 列错**（N-tail 本身对）：Fixpipe `srcStride` 误填静态 baseM 容量的稳定签名。
- **FP32 strided column 搬入 UB 后每值占独立 32B 槽**：消费者按紧凑 LocalTensor 读到 padding，错误集中在 mirror/tail 行列。
- **GM 搬入尾块读 padding 区**：随机输入失败，构造（常量/均匀）输入难复现。

排除信号（不是本 pattern）：

- 多 task / 多 group / 多 pingpong 边界出**不规则稀疏 mismatch** → AC-012（多 task pipeline drain）。
- GM→UB 后立刻 Vector 消费首行读到旧 UB → AC-028（MTE2_V 正向合同）。
- 同址 UB 先 Duplicate 后 MTE2 覆写 PIPE_ALL 部分收敛 → AC-049（同址 V→MTE2 writer race）。
- 写回侧整数除截断丢尾行（非单位错位）→ AC-008（blockLen 字节对齐截断，本 pattern 在写回维度的具体化）。
- 读入侧 sub-32B 行 UB padding（偶数行对奇数行读 0/垃圾）→ AC-026（本 pattern 读入对偶面）。
- workspace stale scale 残留（host dump 对 Cube 消费 stale）→ AC-017（V→C→V workspace handoff）。
- INT8 Cube B 侧 L1→L0B 已对齐但 stride 参数传错维度 → AC-023（与本 pattern L0AB stride 维度重叠，AC-023 聚焦 transB/NZ/FP8 维度错传，本 pattern 聚焦 32B 块数 vs 字节单位错判）。

判别要点：先按"是否非 32B 对齐 shape 才失败 + 误差是否集中在尾行 / 首 16 列"判本 pattern；不规则稀疏 mismatch 优先 AC-012。

## 规避

DataCopy 传输审计清单（逐调用标注三元组）：

| 调用 | API | 结构体 | blockLen 单位 | stride 单位 |
|---|---|---|---|---|
| UB→GM 写回 | DataCopyPad | DataCopyExtParams | byte | byte（GM 侧）/ 32B block（UB 侧） |
| GM→UB 读入 | DataCopyPad | DataCopyExtParams | byte（valid） | byte（GM 侧） |
| GM↔UB 紧凑 | DataCopy | DataCopyParams | 32B datablock | 32B datablock |
| L1→L0AB | LoadData2D | LoadData2DParamsV2 | mStep/kStep = 元素/16 | srcStride/dstStride = 32B 块数（CeilDiv(bytes, 512)） |
| CO1→CO2→GM | Fixpipe | FixpipeParamsC310 | mSize/nSize = 元素 | srcStride = AlignUp(validM, 16) fractal pitch |
| arch35 循环搬 | SetLoopModePara | DataCopyLoopParams | — | loop1/loop2SrcStride 随 DataCopyMVType 切（OUT_TO_UB/UB_TO_OUT = byte） |

落地规则：

1. **逐调用写单位契约**：对每个 DataCopy / Fixpipe / LoadData2D 调用写出方向（UB↔GM / L1→L0 / CO1→GM）、API、结构体、blockLen 单位（块/字节）、stride 单位（32B block / byte）。配 `DataCopy` 按 32B datablock，配 `DataCopyPad` 按 byte。
2. **GM 读写用 valid、UB 布局用 aligned**：GM→UB `blockLen` 表达实际 valid bytes，不填 UB 对齐后的 bytes，否则尾块越界读 GM padding。
3. **Fixpipe srcStride 随当前 validM 重算**：`srcStride = AlignUp(validM, 16)`，不能机械用静态 tile 容量 baseM。`mSize/nSize` 控可见区，`srcStride` 匹配 CO1 NZ 物理 M pitch，`dstStride` 匹配 GM N pitch，三者分开审计。
4. **UB strided sub-32B 读入压紧**：若 GM strided sub-32B 读在 UB 形成 32B 槽而消费者需紧凑向量，不能把 Local stride 猜成字节；用 `CreateVecIndex + Muls` 生成 `[0,32,...]` byte offsets，`Gather` 压紧，再以单个 valid-byte block 写回。
5. **大 shape 查 uint16_t 上限**：对 blockLen / srcGap / dstGap / stride 检查是否超 `uint16_t`（310P S×D×N stride 高危），超出拆 burst 或换结构体。
6. **路径切换条件全覆盖**：在 `DataCopy` / `DataCopyPad` 间切换时，条件必须同时覆盖 blockLen 对齐、stride 对齐、参数上限，不能只查一项。
7. **srcStride=0 / 负 stride 慎改**：UB 侧 `blockLen ≤ 32B` 自然 stride=0、`srcStride=-blockLen` 重复读 scale 技巧，均为有意，机械修引入回归。

边界识别（何时本 pattern 不触发）：

- 整齐 shape 路径（`validBytes ≡ 0 (mod 32)` 且 stride 单位正确）不触发。
- 完全用高阶 `Matmul<>` / `SoftMax<>` 自管搬运的 kernel，搬运参数由模板封装，不适用。
- 生产端 dump 正确、消费端 dump stale 且搬运参数已证正确 → 优先 AC-017 / AC-028（pipeline stale-read）。

## 关联技巧互引

- **AC-008 datacopypad_blocklen_byte_alignment**：本 pattern 在「写回 blockLen 字节对齐截断」维度的具体化。AC-036 是上位 pattern（统一覆盖单位 + valid/aligned extent），AC-008 聚焦写回侧整数除截断丢尾行。排查写回丢字节走 AC-008，排查单位混用行错位走 AC-036。
- **AC-026 int8_sub32b_datacopypad_ub_row_padding**：本 pattern 的读入对偶面。AC-036 覆盖 GM→UB sub-32B 行 UB dst 32B-datablock padding（偶数行对奇数行读 0/垃圾）。读入隔行错走 AC-026，单位混用走 AC-036，二者同源（32B 对齐家族）。
- **AC-023 int8_cube_b_l1_l0b_stride_contract**：L0AB stride 维度重叠。AC-023 聚焦 INT8 Cube transB/NZ/FP8 下 `colC0Stride` 传错维度（baseN vs baseK），AC-036 聚焦 L0AB `srcStride/dstStride` 单位（32B 块数 vs 字节 vs 元素）。多 K-tile 累加 / K-tail 清理回归两者皆须查。
- **AC-017 vcv_workspace_datacopy_handoff**：workspace handoff 侧的 stale-read。本 pattern 是搬运参数单位错，AC-017 是生产端对消费端可见性合同错。host dump 对但 Cube 消费 stale → AC-017。
- **AC-028 gm_to_ub_tbuf_mte2_v_event**：相反搬运方向的正向合同。本 pattern 是单位契约，AC-028 是 GM→UB→Vector 可见性合同，二者分别覆盖 DataCopy 的两个失效维度。
- **AC-031 k_padded_65536_a_stride_limit**：uint16 上限家族的特化（K-padded 65536 A stride 溢出）。本 pattern 第 5 条 uint16_t 上限是其泛化，AC-031 是具体数值边界。
- **common/general-techniques**：DataCopy / DataCopyPad / LoadData2D / Fixpipe 的通用搬运参数单位规则在此归纳；本 pattern 是跨 API 单位混用的负优化，与通用规则互为正反例。
