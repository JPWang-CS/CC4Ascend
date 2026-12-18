# ub_duplicate_alignment（AC-009）

> AIV 侧 `Duplicate` 等向量填充指令对 UB 缓冲的**局部偏移区域**填充时，目标 UB 地址必须 32 字节对齐（fp16/bf16 即 16 元素倍数，fp32/int32 即 8 元素倍数）。从偏移地址 `Duplicate(buf[off], ...)` 起手、`off` 非 32B 倍数时触发硬件异常 `EZ9999 fixp_error0 0x300009d`（VEC UB address not aligned）。规避手法的核心不是"算对偏移"，而是**改从基地址操作**：先全填后段值再覆盖前段，或先全填前段值再用 mask 只写尾部不满 32B 的部分。本 pattern 是结构性约束失效，不是数值精度问题、不是搬运同步问题。

## pattern 本质（什么失效、为什么——硬件/算法根因）

失效的硬件根因在 **AIV 向量指令的目标地址 32 字节对齐契约**：

1. **向量填充指令的 dst 粒度是 32B**。`Duplicate`、`Add`、`Mul`、`Cast` 等向量指令派发到 PIPE_V，硬件按 32B datablock（`BLOCK_SIZE_32B`）粒度访存 UB。目标地址必须是 32B 整数倍，否则 `VEC UB address not aligned` 立即触发硬件异常 `EZ9999` / `fixp_error0 0x300009d`。
2. **偏移下标易破坏对齐**。`Duplicate(buf[offset], val, count)` 看似从逻辑偏移起手，但 `offset * sizeof(dtype)` 非 32B 倍数时即触异常。常见错误动机是「只填 buf 中段/尾段的有效区，省一次全填」——但向量指令不能任意起点写，只有标量 `SetValue` 不受此约束。
3. **mask 是治标不是治本**。`Duplicate(buf[offset], val, mask, ...)` 的 mask 只能筛 64-bit element 粒度的写入掩码，**不能放宽 dst 地址的对齐要求**。若 `offset` 本身未对齐，mask 也救不回来。mask 的正确用途是「从对齐地址起手、只写尾部不满一拍的部分」，不是「从任意地址起手、靠 mask 跳过前段」。
4. **元素对齐数随 dtype 变**。32B / sizeof(dtype)：fp16/bf16 = 16，fp32/int32 = 8，int8 = 32，fp8 = 32。把 fp16 的"16 元素倍数"硬搬到 fp32 写法会算偏——fp32 下 8 元素即对齐。

算法层面表现：典型命中是 causal mask 局部填充（有效列前填 0、有效列后填 -inf）、top-k 尾部 pad -inf、状态缓冲按行 stride 预清零。整 32B 倍数边界全过、`validCols % alignElems != 0` 的尾块用例爆 EZ9999，是本 pattern 的二元分裂指纹。

关键判别：**根因不在 mask 值**（-inf 表示对、sparseMode 对，仍崩）；**根因不在 dtype**（fp16/bf16 同 shape 同崩）；**根因不在搬运同步**（是 VEC 指令访存契约，不是 fence 缺失）。是确定性的硬件异常，不是稀疏零值或慢一拍。

## 跨算子命中点（算子|类|命中分支 file:line|状态 / 失效模式）

> 表按 cls 聚合。状态分两类：「正向范例（已规避）」指代码用从基地址操作 / mask 写尾部 / 强制对齐元素数已规避异常，负优化风险仅在误改时触发；「条件命中」指特定 dtype/shape 路径下若实现改动会触发的结构性脆弱点。

### attention

| 算子 | 命中分支 file:line | 状态 / 失效模式 |
|---|---|---|
| recurrent_gated_delta_rule | arch35 `CopyInGamaK`（`recurrent_gated_delta_rule.h:269-272`）：`DK_ != alignDK_` 时 `Duplicate(gamaUb_, 0, (tIdxEnd-tIdxStart)*alignDK_)` 从基地址预清零对齐 padding 区，后 `PipeBarrier<PIPE_V>` 再 `DataCopy(gamaUb_, ...)` | 正向范例。从基地址 `gamaUb_` 起手（无偏移下标）写整块对齐区，规避 AC-009。负优化：若改成 `Duplicate(gamaUb_[DK_], 0, alignDK_-DK_)` 从偏移填 padding → `DK_*4` 非 32B 倍数（DK_ 非 8 倍数）即触 EZ9999。arch22 同路径 `Duplicate<float>(gamaKLocal, 0, alignK_*seqLen)`（arch22:198）同理从基地址，安全 |
| sink_paged_attention（pattern 源算子 / 验证基线） | causal mask 局部填充 `Duplicate(maskUb[validCols], NEG_INF, BLOCK_N-validCols)` | 会触发（已修）：`validCols` 非 16 倍数（fp16）时偏移地址不对齐 → EZ9999 0x300009d。修：先 `Duplicate(maskUb, NEG_INF, BLOCK_N)` 全填、再 `Duplicate(maskUb, 0.0f, validCols)` 从基地址覆盖前段。本 pattern 的首例验证基线（debug 源 `ub_duplicate_alignment.md:55`，2026-05-15） |

### mc2（集合通信+计算融合）

| 算子 | 命中分支 file:line | 状态 / 失效模式 |
|---|---|---|
| moe_distribute_dispatch_v3 | arch35 `Init` statusBuf 初始化（`moe_distribute_dispatch_v2.h:452/457/462`）：`statusBufCntAlign = Ceil(Ceil(totalExpertNum_,aivNum_),8)*8` 已 Ceil 到 8 元素对齐（UB_ALIGN/sizeof(int32_t)=8）；`:457` `Duplicate<int32_t>(statusTensor_, 0, statusBufCntAlign*8)` 从基地址清零；`:462` `Duplicate<int32_t>(statusTensor_, 0x3F800000, mask, statusBufCntAlign/8, 1, 8)` 从基地址 + mask `0x101010101010101` 每 8 元素首填 1.0f | 正向范例。`statusTensor_` 从基地址起手、statusBufCntAlign 已 Ceil 对齐、mask 仅筛尾部不满 8 的部分，三层规避 AC-009。InitBuffer 也按 `Ceil(..., UB_ALIGN)` 对齐。负优化：若改 mask 算法或从 `statusTensor_[off]` 起手填、`off*4` 非 32B 倍数即触 EZ9999。debug EZ9999 fixp_error0 0x300009d 时优先查偏移 Duplicate |

### moe（routing/permutation）

| 算子 | 命中分支 file:line | 状态 / 失效模式 |
|---|---|---|
| moe_gating_top_k | A2A3 尾部 pad -inf 路径：`without_group.h:179` `Duplicate(xNormWithBiasTensor.ReinterpretCast<int32_t>()[duplicateIndex], FLOAT32_NEG_INF, mask, 1, 1, 1)`；`generalized.h:124` biasTensor 尾部、`:173` xInLocalTensor 尾部、`:219` xNormWithBiasTensor 尾部同模式 | 正向范例（结构性对齐保证）。`duplicateIndex = perGroupExpertCount_ - duplicateNum`，`duplicateNum = perGroupExpertCount_ % ONE_REPEAT_SORT_NUM(32)`，故 `duplicateIndex` 恒为 32 倍数 → 32B 对齐（int32 时 32 元素=128B），安全。mask 计算 `mask0 = (UINT64_MAX<<duplicateNum)` 保证只 pad 尾部不满 32 的部分。负优化：若改 pad 逻辑使 `duplicateIndex` 非 32 倍数（如换成 perGroupExpertCount - K），或 expertCount 不再是 32 对齐起点 → 触 EZ9999 |
| moe_token_unpermute_with_routing_map_grad | A2A3 `prob_not_none_drop_pad_false.h:192`（manifestation 标 :190 区域）`Duplicate(tmpBufferProbGradReduceSumFp32, float(0), indicesReserveNumAlign)` 从基地址写；`indicesReserveNumAlign` 已 AlignUp 到 `inputBlockAlign`（tiling.cpp:295） | 正向范例。从基地址 `tmpBufferProbGradReduceSumFp32` 起手、`indicesReserveNumAlign` 已对齐，规避 AC-009。同函数 `probGradLineLocal.SetValue` 是标量写（:334 区域）无此约束。负优化：若改成 `Duplicate(tmpBufferProbGradFp32[indicesOffset], ...)` 这种偏移写法、`indicesOffset*4` 非 32B 倍数即触 EZ9999 |

### posembedding

| 算子 | 命中分支 file:line | 状态 / 失效模式 |
|---|---|---|
| inplace_partial_rotary_mul_grad | A5 arch35 VF 直接操作 `__local_mem__` 指针 + MicroAPI RegTensor（`inplace_partial_rotary_mul_grad_common.h:54-57/129-132`）不用 Duplicate 填充，故 AC-009 不直接命中；`dAlignDy_`/`dAlignCos_` 强制 `CeilAlign` 到 `BLOCK_TYPE_SIZE/sizeof(dtype)`（`inplace_partial_rotary_mul_grad_aba_and_ba.h:94-99`）正是为满足向量 load/store 32B 对齐 | 条件命中（结构性规避 + 负优化假设）。本算子是 inplace slice 场景，slice 外 dy 原值须保留**不能清零**。负优化风险：误以为 slice 外区域需 `Duplicate(0)` 清零 → 破坏 inplace 语义且偏移地址若非 32B 对齐触 AC-009。正确做法是 `DataCopyExtParams.dstGap=(D-sliceLen)*sizeof` 跳过 slice 外（aba_and_ba.h:198-199），不写不动 |
| rotary_position_embedding | membase `RotateHalf` SinCompute `Muls(sinLocal, sinLocal, (T)(-1.0))`（rotate_half_base.h 内）同 PIPE_V 内同 UB 操作不涉偏移 Duplicate；arch35 全 DataCopyPad 路径（rotary_position_embedding_bab.h:131 等）pad 用 `DataCopyPadExtParams` 而非 Duplicate | 条件命中（不直接触发）。本算子 pad 走 DataCopyPad 而非 Duplicate 预清零，故 AC-009 当前不触发。负优化风险：若改 arch35 实现引入 `Duplicate(padUb[off], 0, padLen)` 预清零 pad 区、`off*sizeof(dtype)` 非 32B 倍数 → 触 EZ9999 0x300009d。修法：从基地址填再覆盖，或保留 DataCopyPadExtParams pad 语义 |

覆盖：6 算子（attention 2 含 pattern 源基线 sink_paged_attention、mc2 1、moe 2、posembedding 2），全部来自 `_negopt_v2_AC-009.json` 6 manifestations + pattern 源算子 sink_paged_attention 验证基线（debug 源 `ub_duplicate_alignment.md:55`）。命中分支 file:line 全部经源码 trace 核对（ops-transformer_AI 仓 + debug 源），未补编。

## 判据/信号（怎么识别——错误码/现象/精度特征）

强信号：

- **runtime error `EZ9999: The UB address accessed by the VEC instruction is not aligned. fixp_error0 info: 0x300009d`**：本 pattern 的指纹性错误码，确定性崩溃（非偶发）。
- **代码签名 `Duplicate(buf[off], val, count)` 或 `Duplicate(buf.ReinterpretCast<T>()[off], val, ...)` 带偏移下标**：直接命中点，off*sizeof(dtype) 是否 32B 倍数决定崩不崩。
- **整 32B 倍数边界 PASS、非倍数边界崩**：fp16 validCols∈16 倍数过、validCols%16≠0 崩；fp32 expertCount∈8 倍数过、%8≠0 崩。二元分裂是结构性失效特征。
- **崩溃发生在 VEC 指令派发点（Duplicate 行），不是写回 GM 点**：区分于 AC-008（写回 GM 字节截断静默丢字节不报错）。

排除信号（不是本 pattern）：

- `DataCopyPad` 写回 GM 尾行静默丢失（无错误码、末尾几行残留旧值）→ AC-008（blockLen 字节对齐截断）。
- 同址 UB 先 `Duplicate` 预清零、后 MTE2 `DataCopyPad` 覆写致稀疏零值 → AC-049（V→MTE2 writer race）。
- workspace 行 pitch 维度约定错致稳态数值错位（不崩、softmax/P@V 串行）→ AC-004（tail block causal mask stride）。
- kernel hang / 等 flag 超时 → AC-016（跨核 flag 配对）。
- 标量 `SetValue(buf[i], val)` 偏移写 → 无此约束（AC-037 的 scalar 同步才相关，不是地址对齐）。

误用信号（修复反推错误）：

- 把 `Duplicate(buf[off], val, count)` 改成 `Duplicate(buf[off], val, count, mask)` 加 mask 想"放宽对齐" → mask 不能放宽 dst 对齐要求，仍崩。mask 只能从对齐地址筛尾部不满 32B 的元素。
- 把 fp16 的"16 元素对齐"硬搬到 fp32 写法 → fp32 对齐数是 8 不是 16，算偏致漏判。
- 把 mask `0x101010101010101`（每 8 int32 首填 1.0f 的模式）当通用对齐兜底 → 该 mask 是 moe_distribute_dispatch_v3 statusTensor 的特定模式（每 8 元素首填 1.0），不是通用对齐修复，照搬到别的场景会写错值。

## 规避（怎么写 kernel 不踩——正向建议）

### 对照可工作的写法（sink_paged_attention 验证基线）

1. 改任何 `Duplicate(buf[off], ...)` 偏移填充前，先 trace sink_paged_attention 的已验证修复路径（先全填后段值再覆盖前段），作为基线对照。

### 写法一：从基地址全填再覆盖（适用于段值不同）

```cpp
// 错：从偏移地址起手，validCols*sizeof(T) 非 32B 倍数即崩
Duplicate(maskUb[validCols],    static_cast<T>(-INF), BLOCK_N - validCols);  // 危险！
Duplicate(maskUb,               static_cast<T>(0.0f), validCols);

// 对：两次都从 maskUb 基地址起手
Duplicate(maskUb, static_cast<T>(-INF), BLOCK_N);     // 先全填 -inf
Duplicate(maskUb, static_cast<T>(0.0f),  validCols);  // 再从基地址覆盖前 validCols 为 0
```

`validCols` 不必是对齐数——写入从基地址（对齐）开始，AscendC 按 32B 粒度处理实际写入范围，多写的尾部元素是已知值（-inf），不影响正确性。

### 写法二：mask 写尾部不满 32B 的部分（适用于"从对齐起点 pad 尾部"）

```cpp
// 对：duplicateIndex 恒为 32 倍数（perGroupExpertCount - perGroupExpertCount%32），
//     从对齐地址起手 + mask 只 pad 尾部不满 32 的部分
int64_t duplicateNum   = perGroupExpertCount_ % ONE_REPEAT_SORT_NUM;  // 32
int     duplicateIndex = perGroupExpertCount_ - duplicateNum;          // 恒 32 倍数
if (duplicateNum > 0) {
    uint64_t mask0 = UINT64_MAX << duplicateNum;                       // 只 pad 尾部
    uint64_t mask[2] = {mask0, 0};
    Duplicate(buf.ReinterpretCast<int32_t>()[duplicateIndex],
              FLOAT32_NEG_INF, mask, 1, 1, 1);
}
```

关键：`duplicateIndex` 必须是 32 倍数（或 dtype 对应的 32B/sizeof 元素倍数），mask 仅筛尾部——这是 moe_gating_top_k 的结构性规避。

### 写法三：tiling 强制对齐元素数（适用于可保证对齐的场景）

```cpp
// 对：statusBufCntAlign 已 Ceil 到 8 元素（int32 时 32B 对齐），
//     Duplicate 从基地址起手写整块对齐区
uint32_t statusBufCntAlign = Ceil(Ceil(totalExpertNum_, aivNum_), 8) * 8;
Duplicate<int32_t>(statusTensor_, 0, statusBufCntAlign * 8);
```

moe_distribute_dispatch_v3 statusBuf 即此范式：tiling 保证元素数对齐 + 从基地址操作，双层规避。

### 落地规则

2. **逐调用标注偏移**：对每个 `Duplicate`/向量填充指令写出 dst 起手地址（基地址 / `buf[off]`）、dtype、对齐元素数（32B/sizeof(dtype)）、`off*4`（或对应 dtype）是否 32B 倍数。带偏移下标的即是高危点。
3. **优先从基地址操作**：能从基地址起手就别从偏移起手。先全填后段值再覆盖前段，或先全填前段值再用 mask 只写尾部——两种写法都从对齐地址起手。
4. **mask 用途限定**：mask 只用于「从对齐地址起手、只写尾部不满 32B 的部分」，不能用于「从任意地址起手、跳过前段」。照搬 `0x101010101010101` 这类特定模式 mask 到别的场景会写错值。
5. **inplace 场景不要清零**：inplace_partial_rotary_mul_grad 类 slice 外原值须保留的算子，正确做法是 `dstGap` 跳过 slice 外，不是 `Duplicate(0)` 清零——清零既破坏 inplace 语义又可能触 AC-009。
6. **验证纪律**：构造 case 必须包含 `validCols % alignElems != 0` 的非对齐用例（fp16 validCols=97、fp32 expertCount=9 等），不只验 16/8 倍数的对齐用例。整 32B 倍数边界不暴露，回归在尾块用例爆发。已验证基线：sink_paged_attention 改从基地址操作后通过验证（2026-05-15）。

### 不要这样改

7. **不要为了"省一次全填"从偏移起手**：偏移非对齐即崩；从基地址全填的代价是一次额外 Duplicate，远小于崩 kernel 的代价。
8. **不要把对齐元素数算错**：fp16=16、fp32/int32=8、int8/fp8=32，逐 dtype 核对，不照搬。
9. **不要把 mask 当对齐兜底**：mask 筛的是 64-bit element 粒度的写入掩码，不放宽 dst 地址对齐要求。

## 关联优化技巧（与哪些 techniques/ 技巧相关，互引）

- **AC-008 datacopypad_blocklen_byte_alignment**：同属 32B 对齐家族。AC-009 是 `Duplicate(buf[off], ...)` 偏移地址未对齐触发 `EZ9999` 硬件异常（确定性崩溃），AC-008 是 `DataCopyPad` 写回 GM 的 `blockLen` 字节截断致尾行静默丢失（无错误码）。规避手法相通（从基地址操作 / 字节粒度 API），判据看「崩 EZ9999」还是「静默丢字节」。
- **AC-049 vector_preclear_mte2_same_ub_race**：同址 UB 先 `Duplicate` 预清零后被 MTE2 覆写的 writer race。AC-009 是 Duplicate 的**地址对齐**问题，AC-049 是 Duplicate 与 DataCopyPad 的**跨流水线时序**问题——同一 `Duplicate` 调用可能两维都触（地址不对齐崩 AC-009、跨流水无 flag 触 AC-049），先看错误码区分。
- **AC-004 tail_block_causal_mask**：causal mask 路径的高频姊妹 pattern。AC-004 是 workspace 行 pitch 维度约定错（稳态数值错位不崩），AC-009 是 mask 局部填充的偏移地址未对齐（EZ9999 崩）。改 attention mask 路径时两者常需先后排查：稳态错位先查 AC-004，崩 EZ9999 先查 AC-009。
- **AC-016 mixed_aic_aiv_coreidx_crosscore_hang**：跨核 flag 配对失配致 hang/507014。AC-009 是核内 VEC 指令地址对齐（确定性崩），AC-016 是核间 flag；通信类（mc2/moe）同 kernel 内可能两维都出，崩错误码走 AC-009，hang 走 AC-016。
- **AC-037 scalar_setvalue_cross_pipeline_sync**：标量 `SetValue(buf[i], val)` 偏移写无 AC-009 地址对齐约束（标量不受 32B datablock 粒度限制），但跨流水消费须配 HardEvent（AC-037）。判据：偏移写崩→AC-009（向量 Duplicate），偏移写不崩但 stale→AC-037（标量 SetValue）。
- **techniques/X16-ub-workspace-formulaic-budget-bank-conflict-avoidance**：UB 预算与 bank conflict。本 pattern 的 Duplicate 全填再覆盖会多用 UB 区间，须算 UB 预算与 bank 分布，避免引入 bank conflict。
- **techniques/X11-static-kernel-tilingkey-bitfield**：尾部 pad 路径常由 TilingKey 分支区分（对齐 / 尾块、generalized / without_group），TilingKey 分支越多，每分支的 Duplicate 偏移计算越要逐路核对，照搬对齐分支写法到尾块分支即触本 pattern。
- **ascendc-debug/ub_duplicate_alignment.md**：本 pattern 的 debug 原始正源（适用场景、典型现象、修复清单、反例、证据来源 sink_paged_attention 2026-05-15），本篇为其跨算子工程化展开。
