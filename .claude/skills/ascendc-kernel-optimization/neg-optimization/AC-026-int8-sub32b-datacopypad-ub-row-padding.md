# int8_sub32b_datacopypad_ub_row_padding（AC-026）

> DataCopyPad 把多行 int8（或任意 <32B 行宽）张量从 GM 读入 UB 时，dst 的 `dstStride` 单位是 32B datablock，`blockLen<32B` 时每行落在下一个 32B 边界，行 r 在 UB 的 `r*32` 字节而非 `r*validN`。若后续 bulk Cast/Compute 按 `r*validCols` 连续步长读这块 UB，偶数行命中真值、奇数行命中 padding（读 0/垃圾），表现为"隔行丢一行"。常量/均匀输入因 padding 区与真值难分而假 PASS，列内变值才暴露。

## pattern 本质（什么失效、为什么——硬件/算法根因）

失效根因在 MTE2 读入路径 UB 目的端的 **32B datablock 对齐契约**与开发者对 `dstStride` 的**单位误解**叠加：

1. **dstStride 单位是 32B datablock，不是元素/字节**。`DataCopyPad`（`DataCopyParams` / `DataCopyExtParams.dstStride`）写 UB 时，目的端每行起始按 `dstStride * 32B` 跳跃。`dstStride=0` 不是"行紧密相邻 16B 相接"，而是**每行落在下一个 32B datablock 边界**：行 r 在 UB 的 `r*32` 字节、`r*32/sizeof(int8)=r*32` 个元素处。把 dstStride 当成元素步长或字节步长，是隔行错位的入口。
2. **blockLen<32B 触发每行 32B padding**。`blockLen=validCols*sizeof(dtype)<32B`（int8 validN=16 → 16B）时，每行实际占用 `ceil(16/32)*32=32B`，前 16B 真值、后 16B padding。即便开发者没显式设 dstStride，硬件按 32B datablock 写入，行距仍被强制成 32B。
3. **bulk Cast 步长错配**。随后 `Cast(wHalf, wInt8, cnt)` 或 `Add/Mul/Broadcast` 假定 UB 内行距 `r*validCols`（=r*16）连续 → 偶数"计算行"命中真值区、奇数"计算行"落入上一真值行的 padding 区。均匀权重时 padding 区恰好等于真值（或被均匀值掩盖），列内随行变值才暴露"每隔一行丢一行"。
4. **blockCount=1 单行读入无此问题**。只读一行时无行距概念，padding 在行尾不影响后续 per-row 访问；本 pattern 仅在**多行（blockCount>=2）sub-32B 行宽读入后做 bulk/连续访问**时触发。

算法层面表现：反量化/读 scale 读多行 int8/fp16 sub-32B 行进 UB，后续 bulk Cast 或连续步长 Mul/Add 时偶数行数值对、奇数行读 0/垃圾；行段定位常见 rows[0:16] 对、rows[16:32] 读 0（"16"对应 32B/sizeof(int8)=32 元素的物理行界）。

这是 AC-008（"写回 32B 对齐截断"）的对偶面：AC-008 是**写回**（UB→GM）sub-32B 行的字节截断；本条是**读入**（GM→UB）sub-32B 行时 UB 目的端的 32B-datablock padding。

## 跨算子命中点（算子|类|命中分支 file:line|失效模式）

> 表按 cls 聚合。命中分两类：「会触发」指当前写法在 sub-32B 行宽 + 多行 + bulk 访问组合下确实隔行错位（负优化真实风险点）；「已规避」指代码用单行 DataCopyParams、中转 Copy 校正偏移、或 N 维强制对齐规避了 padding 错配，负优化仅在误改时触发。

### nn-matmul

| 算子 | 命中分支 file:line | 状态 / 失效模式 |
|---|---|---|
| quant_batch_matmul_v3 | pertoken 路径 `ScaleGm2Ub`（`quant_batch_matmul_v3_pertoken_opt.h:410-417`，scale2UbParams blockLen=curAivN*sizeof(scaleType)）、`BiasGm2Ub`（:419-435，bias2UbParams blockLen=curAivN*biasDtypeSize） | 已规避：scale/bias 用 `DataCopyParams{1, curAivN*sizeof(scaleType), 0, 0}` 即 **blockCount=1 单行**读入，无行距概念，规避 sub-32B 行 padding 错配；curAivN*sizeof(scaleType)<32B（curAivN<8 for fp32 scale）时虽每行尾补 32B，但因只读 1 行后续 per-row Cast 不受影响。负优化：误改成 blockCount=multi-row 多行读入 + bulk Cast 会触发隔行错位 |
| quant_batch_matmul_v3 | pertoken 读 pertoken scale `pertoken2UbParams`（`quant_batch_matmul_v3_pertoken_opt.h:403-405`，DataCopyParams{1, singleM*sizeof(float), 0, 0}） | 已规避：blockCount=1 单行读 singleM 个 fp32 scale，无行距问题。负优化：multi-token 批读 + bulk Cast 触发 |

### mc2（集合通信+计算融合）

| 算子 | 命中分支 file:line | 状态 / 失效模式 |
|---|---|---|
| moe_distribute_combine | `bskParams` 读 expandIdx/expertIds/expandScales（`moe_distribute_combine.h:601-607`，DataCopyExtParams{1, bsKNum_*sizeof(uint32_t), 0,0,0} → :605-607 DataCopyPad indexCountsLocal/expertIdsLocal/expandScalesLocal） | 已规避：`bsKParams` blockCount=1 单行读 bsKNum_ 个 int32（blockLen=bsKNum_*4B），无行距；后续 `GetValue(expertIdx*epWorldSize_+ep)` 按 bsKNum_ 紧凑索引（:384-386）正确。负优化：若误把 expandIdx/expertIds 改成 blockCount=expertNum 多行读 + 紧凑步长 GetValue，bsKNum_*4<32B（bsKNum_<8）时隔行错位。另：tokenData 走 axisH_(=7168) 对齐长度 DataCopy（:115 axisH_、:324 tokenBuf axisH_*sizeof(ExpandXType)）天然 32B 对齐，无 sub-32B 风险 |

### posembedding

| 算子 | 命中分支 file:line | 状态 / 失效模式 |
|---|---|---|
| rope_with_sin_cos_cache | mrope 模式 `GetCosSinCache` 多段 DataCopyPad sub-32B 行进 inCosSin/copyBuf0Local（`rope_with_sin_cos_cache_fp32.h:159-214`，padding1/2/3 = (sectionSum*sizeof(T)%BLOCK_SIZE)/sizeof(T) 显式算 padding；:159-170 section2/section3 段、:175-186 section2 中转 copyBuf0Local、:192-203 section1 中转、:206-213 section0 中转） | 已规避：sub-32B 段通过 `copyBuf0Local` 中转 + `Copy(inCosSin[...], copyBuf0Local, sectionN+paddingN, 1, {1,1,0,0})` 按元素 Copy 校正偏移（:185-186、:202-203、:213），把 padding 区一起搬走再以紧凑布局落 inCosSin，避免后续 Mul/Broadcast 读 padding 错位；sectionN % MROPE_SECTION_BASE_SIZE==0 时直接 DataCopyPad 落 inCosSin（:175、:192、:206）因已 32B 对齐。负优化：padding1/2/3 计算错误（BLOCK_SIZE=32 单位混淆）致中转偏移错；或去掉 copyBuf0Local 中转、把多段 sub-32B DataCopyPad 直落 inCosSin 后做 bulk Mul，奇数段读 padding |

## 判据/信号（怎么识别——错误码/现象/精度特征）

精度特征（强信号）：

- **偶数行（r=0,2,4…）数值对、奇数行读到 0/垃圾**：等价的"每隔一行丢一行"。行段定位常见 rows[0:16] 对、rows[16:32] 读 0（"16/32"对应 32B/sizeof(int8)=32 个 int8 的物理行界）。
- **常量/均匀输入假 PASS，列内随行变值才暴露**：均匀权重时 padding 区恰好等于真值（或被均匀值掩盖），golden 用全 1/全 0 输入会掩盖 padding 错配。
- **同一搬运点：单行读 PASS、多行批读 FAIL**：blockCount=1 不触发，blockCount>=2 + 后续 bulk 访问触发——搬运 API 单一参数差异决定正确性。
- **GM 源数据正确（host dump 对）、UB 落地后奇数行错**：MTE2 写 UB 的 padding 只影响 UB 物理布局，GM 源不变；用 DumpTensor 看 UB 落地内容可定位本 pattern。

排除信号（不是本 pattern）：

- **写回方向** GM 末尾几行残留旧值/初始 0（计算对、写回错）→ AC-008（写回 32B 对齐截断，本 pattern 的对偶面）。
- 同一 cube 算子 K 方向归约尾部 K 截断（K 非 baseK 整数倍时 cube 侧少算 K）→ AC-025（K-reduction truncation，同算子 cube 侧，症状相似需区分：本条是反量化读 weight/scale 隔行错，AC-025 是 cube 读 w_dq 的 K-sweep）。
- TBuf/UB 物理布局越界（reinterpretCast 跨 dtype 改变元素数致越界写相邻 buffer）→ AC-013。
- 多 task 边界不规则稀疏 mismatch（MTE3_V 反向依赖缺失）→ AC-012。
- GM→UB 后 Vector 首拍读到旧 UB（MTE2_V 正向合同缺失）→ AC-028。

判别要点：先按"是否隔行丢（偶对奇错）+ 是否 sub-32B 行宽读入 + 是否常量输入掩盖"判本 pattern；尾行集中丢失走 AC-008，cube K 尾截断走 AC-025，不规则稀疏走 AC-012。本 pattern 与 AC-008/AC-025 可在同算子叠加（反量化读 weight 错=AC-026 + 写 w_dq 错=AC-008 + cube 读 w_dq K 截断=AC-025），用 import .so + DumpTensor 逐段分清。

## 规避（怎么写 kernel 不踩——正向建议）

错误写法（多行 sub-32B 读入 + bulk Cast 连续步长）：

```cpp
// 错：blockCount=rowCount 多行 sub-32B 读入，dstStride=0 被 32B datablock 强制成每行 32B
DataCopyParams params;
params.blockCount = rowCount;                          // 多行
params.blockLen   = validN * sizeof(int8);             // <32B，每行补到 32B
params.srcStride  = 0;
params.dstStride  = 0;                                  // 不是紧密相邻！每行落 32B 边界
DataCopyPad(wInt8, weightGm, params, padParams);
// 错：bulk Cast 假定 UB 内行距 r*validN 连续
Cast(wHalf, wInt8, rowCount * validN, RoundMode::CAST_NONE);  // 奇数行命中 padding
```

正确写法一（按 32B 对齐真实行距做 per-row Cast 去 padding，写入连续 wHalf）：

```cpp
// 对：先按 32B 行距多行读入，再 per-row Cast 跳过 padding
int32_t int8Row = ((validN_ + 31) / 32) * 32;           // 每行在 UB 的真实步长(int8 elems)
for (int32_t r = 0; r < rowCount; ++r) {
    Cast(wHalf[r * validN_], wInt8[r * int8Row], RoundMode::CAST_NONE, validN_);
}
// 之后的 f32 cast / per-row Add·Mul / 写回都在连续的 wHalf/wF32（行距 validN）上做
```

正确写法二（blockCount=1 单行读入，无行距概念——qbmm/rope/moe 已用）：

```cpp
// 对：scale/bias 单行读，blockCount=1，无 sub-32B 行 padding 错配
DataCopyParams scale2UbParams{1, static_cast<uint16_t>(curAivN * sizeof(scaleType)), 0, 0};
DataCopyPad(scaleLocal, scaleGm[offset], scale2UbParams, padParams);
```

正确写法三（中转 buffer + 按元素 Copy 校正偏移——rope mrope 已用）：

```cpp
// 对：sub-32B 段先 DataCopyPad 进 copyBuf0Local（含 padding），MTE2ToVSync 后按元素 Copy
//     把 padding 区一起搬走，紧凑落 inCosSin
DataCopyPad(copyBuf0Local, srcGm, {1, sectionN * sizeof(T), 0, 0}, {true, paddingN, 0, 0});
MTE2ToVSync();
Copy(inCosSin[base - paddingN], copyBuf0Local, sectionN + paddingN, 1, {1, 1, 0, 0});
```

落地规则：

1. **多行 sub-32B 读入后禁止 bulk Cast/连续步长访问**：要么 per-row 处理（写法一，按 `ceil(blockLen/32)*32` 字节行距访问），要么改单行读入（写法二），要么中转 Copy 校正（写法三）。
2. **dstStride 单位逐调用标注**：对每个 DataCopyPad 调用写出方向（GM→UB）、blockCount、blockLen 单位（字节）、dstStride 单位（32B datablock）。配置 DataCopyPad 时 dstStride 按 32B datablock，不是元素/字节。
3. **N 维强制对齐规避**：若 tiling 能保证 N（validCols）恒为 32B/sizeof(dtype) 倍数（如 axisH_=7168 天然对齐），主体读入天然 32B 对齐，无 padding 错配——但需确认 tile 切分后尾块仍对齐。
4. **padding 量显式算并校验**：`padding = (sectionSum*sizeof(T) % BLOCK_SIZE) / sizeof(T)`（rope fp32.h:157/165/173/190），单位混淆（BLOCK_SIZE=32 当字节/当元素）是 padding 计算错误入口；写后 dump 中转 buffer 确认 padding 区与真值布局。
5. **验证**：用列内变值输入（如 `weight[k,n]=n` 或非零只放在 rows[16:32]）验收，常量/均匀输入会掩盖 padding 区错误；对每个多行 sub-32B 读入点 DumpTensor 看 UB 落地是否每行补到 32B。

边界识别（何时本 pattern 不触发，避免误改）：

- **blockCount=1 单行读入**不触发（无行距概念），即使 blockLen<32B 也只影响行尾 padding，不影响后续 per-row 访问——qbmm scale/bias、moe bskParams 均属此类。
- **validCols*sizeof(dtype) >= 32B**（行宽天然对齐）不触发，dstStride=0 即紧密相邻——如 axisH_=7168 的 tokenData DataCopy。
- **sectionN % MROPE_SECTION_BASE_SIZE==0**（rope section 已 32B 对齐）可省略中转 Copy 直接落 inCosSin。
- **单行处理循环里每行独立 Cast/Add**（写法一）天然规避，无需改单行读入。

## 关联优化技巧（与哪些 techniques/ 技巧相关，互引）

- **AC-008 datacopypad_blocklen_byte_alignment**：本 pattern 的对偶面。AC-008 是**写回**（UB→GM）sub-32B 行的字节截断（blockLen 整数除丢尾行）；AC-026 是**读入**（GM→UB）sub-32B 行时 UB dst 的 32B-datablock padding（隔行错位）。排查写回丢字节走 AC-008，排查读入隔行错走 AC-026，二者可同算子叠加。
- **AC-025 half_zn_b_load_channelsize_k_reduction_truncation**：同算子（weight_quant 反量化）cube 侧的对偶失效。AC-025 是 cube 读 w_dq 的 K-sweep 尾部 K 截断；AC-026 是反量化读 weight int8 的 UB padding。症状相似（都"减半/隔行丢"），用 DumpTensor 分清是反量化读 weight 错（AC-026）还是 cube 读 w_dq K 截断（AC-025）。
- **AC-013 tbuf_veccalc_buffer_corruption**：同属 UB 物理布局家族，但 AC-013 是 reinterpretCast 跨 dtype 改变元素数致越界写相邻 buffer；本 pattern 是 32B datablock padding 致行距错配。规避手法相通（按物理布局而非逻辑布局访问 UB）。
- **AC-036 datacopy_transport_contract_units**：上位 pattern，统一覆盖 DataCopy/Fixpipe 参数单位（块/字节/元素）与 valid/aligned extent 混用。本 pattern 是 AC-036 在「读入 dstStride 32B datablock 单位」维度的具体化；写 DataCopy 传输审计清单时按 AC-036 逐调用标注单位。
- **AC-028 gm_to_ub_tbuf_mte2_v_event**：同搬运方向（GM→UB→Vector）但失效维度不同。AC-028 是 MTE2_V 正向合同缺失致 Vector 首拍读旧 UB（可见性）；本 pattern 是 UB 落地布局 padding（正确性）。两者可叠加（先修可见性再修布局）。
- **common/general-techniques**：DataCopy/DataCopyPad 的通用搬运参数单位规则在此归纳；本 pattern 是读入维度 32B padding 的具体负优化，与通用规则互为正反例。
