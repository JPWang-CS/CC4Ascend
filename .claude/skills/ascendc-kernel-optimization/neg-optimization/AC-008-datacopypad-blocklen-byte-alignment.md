# datacopypad_blocklen_byte_alignment（AC-008）

> DataCopyPad / DataCopy 写回任意 dtype 连续小张量（per-row scale fp32、量化 int8 输出、per-row 标量、sub-32B 行宽张量）时，`blockLen` 按 32B 字节对齐截断导致尾行/尾列丢失。整齐 shape 全过、非 32B 对齐 shape 失败的高频写回负优化。

## pattern 本质（什么失效、为什么——硬件/算法根因）

失效的硬件根因在 MTE3/Vector 写回路径的**字节粒度对齐契约**与开发者对 `blockLen` 的**单位误解**叠加：

1. **blockLen 单位混淆**。`DataCopyParams.blockLen` 配合 `DataCopy` 时按 32B datablock；配合 `DataCopyPad` 时按 byte；`DataCopyExtParams.blockLen` 始终按 byte。把三者当同一种单位，或把 blockLen 当「逻辑行数」，是非整齐写回出错的入口。
2. **整数除截断**。常见错误写法 `blockLen = validRows * sizeof(dtype) / 32`：当 `validRows*sizeof(dtype)` 不是 32 整数倍时小数部分被截断，末尾 `(validRows % (32B/sizeof(dtype)))` 个行**完全不写入 GM**，残留旧值或初始 0。
3. **padding 语义误解**。`DataCopyPad` 的 padding 只作用于 dst 越界保护，**不会自动补齐 blockLen 到 32B 边界并写出剩余字节**——实际仍按 blockLen 指定的字节/块数写出。误以为"Pad 会兜底"是主要陷阱。
4. **sub-32B 行宽对偶面**。读入方向（GM→UB）存在对偶 pattern AC-026：`blockLen < 32B` 时 UB dst 的 `dstStride` 单位是 32B datablock，`dstStride=0` 不等于紧密相邻而是每行落在下一个 32B 边界。本 pattern（AC-008）是**写回**的字节截断，AC-026 是**读入**的 UB padding，二者机制不同但同源。

算法层面表现：cube+vector 融合算子的 vector 末段写回 per-row scale / 量化 y 时尾块行被丢弃；rowMax、Muls 等列方向归约已按 validRows 截断，唯独 GM 写回点丢字节——同一 task 内"计算对、写回错"是典型签名。

## 跨算子命中点（算子|类|命中分支 file:line|失效模式）

> 表按 cls 聚合（gmm / attention / mc2 / moe / nn-matmul / mhc / posembedding）。命中分两类：「已规避（写法正确）」指代码用字节粒度 DataCopyExtParams 已规避截断，负优化风险仅在误改时触发；「会触发」指当前写法在非对齐 shape 下确实丢字节。

### gmm

| 算子 | 命中分支 file:line | 状态 / 失效模式 |
|---|---|---|
| grouped_matmul_activation_quant | epilogue `CopyOutputFromUb2Gm` / `CopyScaleFromUb2Gm`（`block_epilogue...:269-298`），blockLen=singleN_/blockScaleN 字节、dstStride 补齐到 n_/scaleN | 已规避：N 强制 64 倍数（tiling.cpp:338）使 singleN 通常对齐，blockCount=singleMInVec 逐行 DataCopyPad 规避块截断；singleMInVec 经 subBlock 切分后尾块 M 可能非 32B/sizeof(int8)=32 对齐——改批量写回须复核 |
| grouped_matmul_add | A2A3 `MmCompute:352-355`，`copyParams.blockLen = curSingleN*sizeof(CT) = curSingleN*4` | 会触发：curSingleN*4 非 32B 对齐时 DataCopyPad 按 blockLen 写出，padding 不补齐；baseN=256 固定但 curSingleN=n-tailN 可为任意值，tail N 块命中时 yGm 末列丢字节 |
| grouped_matmul_finalize_routing | `vector_finalize.h:269/282`、`msd_pre.h:148/210` 动态 blockLen=curCount*sizeof(T)；`VectorAtomicProcess` per-row DataCopyPad（blockLen=curVecBaseN*sizeof(float)，.h:394） | 已规避：全用 DataCopyPad+DataCopyExtParams 按字节；PreProcess/FRDeterministic 多处动态构造 tail 行须确保 32B 边界；per-row burst 靠 DataCopyPad 字节粒度兜底，属 pattern 推荐写法 |

### attention

| 算子 | 命中分支 file:line | 状态 / 失效模式 |
|---|---|---|
| dense_lightning_indexer_grad_kl_loss | DW/DK/DQ cast-out 尾块写回（Vector 多路径） | 会触发：validRows*sizeof(dtype) 非 32 倍数时尾行丢弃（manifestation 仅给分支名，具体行须在 CopyOut DataCopyPad 调用点定位） |
| fused_causal_conv1d | BH no-state path（convMode==1 partial-fill 写回） | 会触发：partial-fill 尾块非 32B 对齐时丢字节（具体行须在 no-state CopyOut 定位） |
| gather_pa_kv_cache | NZ `RestoreFromCache`/`DataCopyFromeCache` 写回 + ND `GatherKvCache` | 会触发：KV cache 重排 blockLen 32B 对齐截断，尾块丢字节 |
| kv_quant_sparse_flash_attention | arch35 `CopyInSingleKv:228` padParams（KV dequant DataCopyPad 读入） | 会触发：读入侧 padParams 配置错致尾块行错位（读入对偶见 AC-026） |
| masked_causal_conv1d | `CopyIn`/`CopyOut` DataCopyPad（masked_causal_conv1d.h:305-314、428-429） | 会触发：validCols*sizeof(dtype) 非 32 倍数时尾列丢字节 |
| masked_causal_conv1d_backward | `ReduceBTileAndCopyOut`（masked_causal_conv1d_backward.h:468-472）、`CopyOutGradX:570-572`、`CopyInGradY:492-495` | 会触发：gradX/gradY 尾块丢字节 |
| recurrent_gated_delta_rule | arch22 `CopyInState`/`CopyOutState`/`CopyInQKV`（DataCopyPad） | 已规避：blockLen 按 dtype 字节对齐；MAX_MTP=8 全载下 token 循环写回点对齐边界（与 X26 全载模板互锁） |
| scatter_pa_kv_cache | all DataCopyPad 写回路径（normal/nz/non-contiguous/nhsd/rope 各分支 CopyOut） | 会触发：scatter 写回按 slot 决定 offset，多为非 32B 对齐——slot offset 非 32B 倍数时尾块丢字节 |
| sparse_lightning_indexer_kl_loss_grad | P 写回 `dwOutTensor`/`dWeight` DataCopyPad（vector.h:1522、1674） | 会触发：kl_loss grad 尾行丢字节 |
| stem_oam_prep_varlen_q | `CopyInQBlock` + `CopyOutBlock` DataCopyPad | 会触发：varlen de-page + weighted group sum 尾块丢字节 |

### mc2（集合通信+计算融合）

| 算子 | 命中分支 file:line | 状态 / 失效模式 |
|---|---|---|
| allto_all_all_gather_batch_mat_mul | `TransposeBefore/AfterBMM` DataCopyPad+DataCopyExtParams（h:859-860/923-924 等），blockLen=dataCnt*dataLen1；切列分支 dataCnt=ubCapacityForAct（h:956-961） | 会触发：非整齐 case（H*M 或 M 不整除）dataCnt 非 16 倍数时末尾行残留；负优化典型——误把 blockLen 当行数而非字节 |
| attention_to_ffn | DataCopyPad+DataCopyExtParams 多处（h:285/332/445-446/501-502/549/621）；`activeMaskParams`（h:285）blockLen=Bs*sizeof(bool) | 已规避：字节直传规避整数除截断；若误改 `activeMaskParams.blockLen=Bs*sizeof(bool)/32` 整数除，Bs%32≠0 时尾 token mask 写丢 |
| engraph_fetch | TRAIN 写 sendCount(4B)/sdispl(8B)/perm(batchCount*4B)/numRecv(4B)（`ComputeSdispls:1174`/`GatherRecvCounts:526,533`/`CountAndScatter:1143`/`ReorderAndSaveCtx:980,983`） | 已规避：全程 DataCopyPad+DataCopyExtParams 字节 blockLen；误改 DataCopy 整数除会触发 |
| ffn_to_attention | 两处 DataCopyPad 写 win GM：tokenData（blockLen=H*sizeof(xType)，`xCopyParams.blockLen` ffn_to_attention.h:199）、tokenInfoTable（blockLen=sizeof(int32_t)=4B，`dataCopyParams.blockLen`:198） | 已规避：H∈[1024,8192] 故 H*sizeof(fp16)∈[2048,16384]B 恒 32B 对齐；tokenInfoTable 写仅 4B 用字节单位非除法截断。负优化：误把 tokenInfoTable.blockLen 当 32B 块数算（4/32=0）会写 0 字节 |
| moe_distribute_dispatch_teardown | `CopyScalesToOut`（arch35.h:313）写 scale fp32/e8m0 与 expandXOut；expandXCopyParams_/hCommuCopyOutParams_/scaleOutParams_ 字节粒度 blockLen | 已规避：字节粒度 API 已规避整数除截断；scaleOutBytes_ 按 quantMode 算（MX=Align2(Ceil32(H))*1B）须与 dst 偏移 currentTokenIndex*scaleOutBytes_ 严格一致。负优化：误把 blockLen 当行数/32B 块数 → fp8 末尾 token 丢失 |
| moe_distribute_dispatch_v3 | `LocalWindowCopy` 写 expandX（expandXOutGlobal v2.h:1449）、scale、expandIdx、expertScales、`performanceInfoCopyOut`（v2.h:1208）；blockLen 取 hOutSize_/scaleOutBytes_/expandIdxSize 整字节数（v2.h:1448/1452/1459） | 会触发：非 32B 整数倍时尾块丢弃；调试 expandX 末尾行残留时按此查 |

### moe

| 算子 | 命中分支 file:line | 状态 / 失效模式 |
|---|---|---|
| moe_finalize_routing_v2 | DataCopyPadCustom 按字节 blockLen（fp_db.h:201 blockLen=H*sizeof(T)，:215 K*sizeof(T)，:224 K*sizeof(int32_t)）；isPadH_/rightPaddingH_ + DataCopyPadParams 显式 padding（fp_db.h:110-123/202） | 已规避：显式 padding 规避；调试末尾几行错值时应先查这里 |
| moe_gating_top_k | 所有 CopyOut 路径 DataCopyPad（`yGm_[row*k_]`，`{1, k_*sizeof(T),0,0,0}`；expertIdx `{1, k_*sizeof(int32_t),0,0,0}`）（e_k_fullload.h:325-328、without_group.h:296-299、generalized.h:582-585、regbase.h:1351-1355） | 已规避：DataCopyExtParams.blockLen=字节数（非整数除），k_ 非 8 倍数(fp16)/4 倍数(fp32) 时不截断。负优化：误改成 blockLen=k_/32 整数除会丢尾 |
| moe_init_routing | `gather_out` CopyOut intriParams.blockLen=colsTileLength*sizeof(T)（gather_out.h:120）/ small_activate_row:151；`src_to_dst` CopyOut blockLen=sizeof(int32)（src_to_dst_op.h:109） | 会触发：colsTileLength*sizeof(T) 非 32B 整数倍（H 非 8(fp32)/16(fp16) 倍数）时尾块行/scale 被丢弃——expandedXOut 尾行残留旧值；须保证 pad 填 0 或对齐 |
| moe_token_unpermute_with_routing_map_grad | 写回 DataCopyExtParams{1,blockLen,0,0,0}，blockLen=hiddenLoopNum*inputTypeSize 字节（pad_false.h:75/82） | 已规避：字节单位；非 32B 整数倍尾块（hiddenSizeTail）依赖 DataCopyPad 字节粒度正确写出 |

### nn-matmul

| 算子 | 命中分支 file:line | 状态 / 失效模式 |
|---|---|---|
| dual_level_quant_batch_matmul | DataCopyPad2D（tool_arch35.h:50-94）字节粒度 + fp4 分支全除2；`CopyUbToGm`（vec_compute.h:326-371）尾块 realML0Size<128 单独算 mOutSize；`CopyX1Level0ScaleToUb`（:151-176）、`CopyX2Level0ScaleAndBiasToUb`（:242-262） | 会触发：fp4/fp32 写回尾块（realNL0Size/realMOutSize 非 16/32 倍数）须 DataCopyPad2D 字节粒度，blockLen 字节向上取整 |
| mat_mul_v3（MatMulV3） | fixpipe/VecNZ2ND 非对齐 N 输出路径（VEC_NZ2ND_UNALIGNOUT）：vector 端 DataCopyPad 写回 GM | 会触发：blockLen 按 32B 整数除截断，非对齐 N 末尾行被丢弃；修：blockLen 按 32B 向上取整或拆主体+tail 两段 burst |
| sparse_tensor_dense_mat_mul | B16 `CopyOutY`（b16.h:206-212）DataCopyPad blockLen=processNumPerLoop*sizeof(T_VAL) 字节（b16.h:175）；`CopyInYWorkspace` 同（:174）；UbFactor 对齐 ALIGNED_B32_ELEM_NUM=8（tiling_arch35.cpp:692-693） | 已规避：字节粒度 DataCopyExtParams 正确用法；尾块 tailFactor 可能非对齐——靠 DataCopyPad padding 兜底 |
| transpose_quant_batch_mat_mul | `CopyX1ScaleFromGm2Ub`（asw_kernel_advanced.h:369-376 blockLen=singleMInVec*sizeof(ptScale)）、`CopyX2ScaleFromGm2Ub`（:379-386 blockLen=singleCoreN*sizeof(scale)）、`CopyDequantResFromUb2Gm`（:389-399 blockLen=singleCoreN*sizeof(cType)） | 会触发：blockLen 需字节对齐，非对齐尾块（singleCoreN 非 32B 对齐）致稀疏失败；规避：tiling 保证 baseN 对齐或尾块单独 pad |

### mhc

| 算子 | 命中分支 file:line | 状态 / 失效模式 |
|---|---|---|
| mhc_post | `CopyOutTile`（arch22/35-base）DataCopyExtParams{1, dNum*sizeof(T),0,0,0}（mhc_post.h:265）；regbase `CopyOutY`（regbase.h:370-371）blockLen=nNum 行 + dstGap stride | 会触发：dNum 非 32B 对齐时 DataCopyPad padding 仅 dst 越界保护，尾块字节是否真正写出需验证；regbase 2D 写回非整齐 nNum 同理 |
| mhc_sinkhorn_backward | `CalcRow.CopyInNormAndSumPad`（simd.h:312-333）对 sum 用 DataCopyPadExtParams{1,0,padNum,0} 行间 pad；CopyOut/CopyInGradY/CopyInNorm 用 DataCopyExtParams{1, byteLen, ...} 字节粒度 | 已规避：字节 blockLen（validRows·sizeof(float)）避免截断；调试尾块丢失时按此排查 |

### posembedding

| 算子 | 命中分支 file:line | 状态 / 失效模式 |
|---|---|---|
| inplace_partial_rotary_mul_grad | 各分支 CopyInDy/CopyOutDx/CopyInCosAndSin DataCopyExtParams{blockLen=dSplitSizeDy_/dSplitSizeCos_}（aba_and_ba.h:139/169/198、ab.h:126/159/178、bab.h:137/165/177、a_and_b.h:170/190/207）；dSplitSizeCos=sliceLen*sizeof(COS)/dSplitCoef | 已规避：字节单位；非 32B 整数倍尾块若误把 blockLen 当块数/行数会截断。调整 slice 跳跃/尾块写回须复查，否则末尾几行（slice 外 inplace 区）写不回 → inplace 残留旧 dy |
| kv_rms_norm_rope_cache | `ScatterUpdateK/V` DataCopyPad+DataCopyExtParams blockLen=dk*sizeof(T)/dv*sizeof(T) 字节写 k_cache/ckv_cache（full_load.h:59/69 copyOutK/VParams.blockLen）；量化 int8 cache dkB8Align/dvB8Align 已 CeilAlign 到 32B（full_load_tiling.cpp:310/318） | 已规避：字节粒度；debug 尾块非 32B 对齐写回丢行时验 copyOutParams.blockLen 是否字节粒度而非整数除截断 |
| rotary_position_embedding | arch35 全 DataCopyPad 路径（bab.h:134/136/166/174、ab.h:106/109/139/158、a_and_b.h:214/235/249、aba_and_ba.h:274/275/306/333）；membase RotateHalf 非对齐 D 路径（rotate_half.h:233/273/285/291/351/357） | 已规避：DataCopyExtParams.blockLen=D*sizeof(T)/dSplitCoef 字节粒度；非对齐 D（D/2 % (32/bytePerData)!=0）尾块若用整数除算 32B 块数会截断丢尾行 |

## 判据/信号（怎么识别——错误码/现象/精度特征）

精度特征（强信号）：

- **整齐 shape 全过、非整齐 shape 失败**：行数为 8/16/32 倍数，或写回字节数为 32B 整数倍的 case PASS；`validRows % (32B/sizeof(dtype)) != 0` 的 case FAIL，bit_exact_ratio 跌破阈值。
- **误差集中在最后几行**：末尾 `(validRows % (32B/sizeof(dtype)))` 个行未写入 GM，scale/y 末尾几行残留旧值或初始 0。
- **同一 task 内计算路径无异常**：rowMax、Muls、归约等列方向计算已按 validRows 截断，唯独 GM 写回点丢字节——"计算对、写回错"。

排除信号（不是本 pattern）：

- 多 task / 多 group / 多 pingpong 边界出**稀疏 mismatch**（比例低、分布不规则）→ AC-012（多 task pipeline drain，MTE3_V 反向依赖缺失）。
- GM→UB 后立刻 Vector 消费，首行/首拍读到旧 UB → AC-028（MTE2_V 正向合同）。
- 同址 UB 先 Duplicate 预清零、后 MTE2 覆写，PIPE_ALL 只让部分收敛 → AC-049（同址 V→MTE2 writer race）。
- runtime error `VEC UB address not aligned` / `507015`（row 0 正常、row 1 及之后异常）→ AC-009（Duplicate 偏移地址未对齐）或 AC-047（C→V ring 行物理 UB pitch 与逻辑宽度分离）。
- 读入方向 sub-32B 行 UB padding（偶数行对、奇数行读 0/垃圾）→ AC-026（本 pattern 的对偶面）。
- workspace stale scale 残留（host dump 正确但 Cube 消费 stale）→ AC-017（V→C→V workspace handoff）。

判别要点：先按"是否非 32B 对齐 shape 才失败 + 误差是否集中在尾行"判本 pattern；不规则稀疏 mismatch 优先判 AC-012。

## 规避（怎么写 kernel 不踩——正向建议）

错误写法（整数除截断 + 误信 padding 兜底）：

```cpp
// 错：整数除截断，validRows*sizeof(dtype) 非 32 倍数时丢尾行
DataCopyParams copyParams;
copyParams.blockLen = validRows * sizeof(float) / 32;  // 截断！
DataCopy(yGm[offset], yUb, copyParams);
```

正确写法一（DataCopyPad + DataCopyExtParams，字节粒度）：

```cpp
// 对：blockLen 直接表达实际行字节数，padding 防 dst 越界
DataCopyExtParams params;
params.blockCount = validRows;
params.blockLen   = validCols * sizeof(dtype);   // 字节，非块数、非行数
params.srcStride  = 0;
params.dstStride  = AlignUp(validCols * sizeof(dtype), 32) / 32;  // 按 dst 侧单位
params.rsv        = 0;
DataCopyPad(yGm[offset], yUb, params);
```

正确写法二（主体 32B burst + tail 单独 burst 两段）：

```cpp
// 对：整齐主体一次 burst，非对齐 tail 单独 per-row burst
auto mainRows = validRows & ~(32 / sizeof(dtype) - 1);  // 32B 对齐部分
auto tailRows = validRows - mainRows;
if (mainRows > 0) {
    DataCopy(yGm[offset], yUb, mainRows * rowElems);   // 32B burst
}
for (uint32_t r = 0; r < tailRows; ++r) {
    DataCopyPad(yGm[offset + (mainRows + r) * rowElems],
                yUb[mainRows + r], rowBytesTail);      // per-row tail
}
```

落地规则：

1. **blockLen 单位逐调用标注**：对每个 DataCopy/DataCopyPad 调用写出方向（UB→GM / GM→UB）、API、参数结构体、blockLen 单位（块/字节）、stride 单位。配置 DataCopy 时按 32B datablock，配置 DataCopyPad 时按 byte。
2. **尾块/非整齐写回用字节粒度 API**：优先 `DataCopyPad + DataCopyExtParams`，以 blockLen 字节为单位直接表达实际行字节数，规避整数除截断；padding 语义仅用于 dst 越界保护，不能依赖它补写。
3. **写回前显式清 padding**：`Duplicate(buf, 0, padCount)` 使 32B 对齐多写出的字节是已知值，配合 GM 端预留 padding 区或确保下游不读那几个 byte。
4. **per-row burst 兜底尾块**：blockCount=validRows、逐行 DataCopyPad（blockLen=validCols*sizeof(dtype)）是 pattern 推荐写法，tail N 正确性靠 DataCopyPad 字节粒度本身保证（参见 grouped_matmul_finalize_routing `VectorAtomicProcess` vector.h:394）。
5. **N 维强制对齐规避**：若 tiling 能保证 N 恒为 32B/sizeof(dtype) 倍数（如 grouped_matmul_activation_quant 强制 N 64 倍数 tiling.cpp:338），主体写回天然安全；但 M 维经 subBlock 切分后尾块仍须复核，改批量写回时必须重审。
6. **验证**：对每个写回点 dump `GM[lastRow-2 : lastRow+2]` 与上一 task 同位置的差值，确认无脏数据残留；用列内变值输入（非均匀/常量）验收，常量输入会掩盖 padding 区错误。

边界识别（何时本 pattern 不触发，避免误改）：

- 整齐 shape 路径（`validRows * sizeof(dtype) ≡ 0 (mod 32)`）不触发，无需引入 DataCopyPad。
- 普通 `DataCopy`（不带 Pad）下整数除截断同样存在，但修复改用 DataCopyPad 需评估硬件/PIPE 支持；不支持 Pad 时用"主体 burst + tail per-row burst"两段策略。

## 关联优化技巧（与哪些 techniques/ 技巧相关，互引）

- **AC-026 int8_sub32b_datacopypad_ub_row_padding**：本 pattern 的对偶面。AC-008 是**写回**（UB→GM）sub-32B 行的字节截断；AC-026 是**读入**（GM→UB）sub-32B 行时 UB dst 的 32B-datablock padding（偶数行对、奇数行读 0/垃圾）。排查写回丢字节走 AC-008，排查读入隔行错走 AC-026。
- **AC-009 ub_duplicate_alignment**：同属 32B 对齐家族，但 AC-009 是 `Duplicate(maskUb[validCols], ...)` 偏移地址未对齐触发 `EZ9999` 硬件异常；本 pattern 是静默丢字节不报错。规避手法相通（从基地址操作 / 字节粒度 API）。
- **AC-012 multi_task_pipeline_drain**：最高频误判对。AC-012 是多 task 边界 MTE3_V 反向依赖缺失致不规则稀疏 mismatch；本 pattern 是非 32B 对齐 shape 尾行静默丢失。判别：尾行集中丢失→AC-008，不规则稀疏→AC-012。两者可叠加（多 task 写回尾块），先按对齐修，再查 pipeline drain。
- **AC-036 datacopy_transport_contract_units**：上位 pattern，统一覆盖 DataCopy/Fixpipe 参数单位（块/字节）与 valid/aligned extent 混用。本 pattern 是 AC-036 在「blockLen 字节对齐截断」维度的具体化；写 DataCopy 传输审计清单时按 AC-036 第 1-2 条逐调用标注单位。
- **AC-028 gm_to_ub_tbuf_mte2_v_event**：相反搬运方向（GM→UB→Vector）的正向合同。本 pattern 是写回侧字节对齐，AC-028 是读入侧可见性合同，二者分别覆盖 DataCopy 的两个失效维度。
- **X26 full-load-small-shape**：recurrent_gated_delta_rule 的全载模板（MAX_MTP=8）依赖 CopyInQKV 一次性搬 seqLen 行进 UB，其 DataCopyPad blockLen 须按 dtype 字节对齐——本 pattern 是 X26 全载写回正确性的前置约束。X26 文档已将 AC-008 列为 recurrent_gated_delta_rule arch22 的 debug 失效模式之一。
- **common/general-techniques**：DataCopy/DataCopyPad 的通用搬运参数单位规则在此归纳；本 pattern 是写回维度对齐失败的具体负优化，与通用规则互为正反例。
