# vector_preclear_mte2_same_ub_race（AC-049）

同一 UB（VECIN/TBuf local tensor）上先用 `Duplicate` 等 PIPE_V 指令预清零、紧接着用 PIPE_MTE2 `DataCopyPad`/`DataCopy` 覆写，两条 writer 属不同流水线，C++ 源码顺序不构成执行顺序。仅靠 `PipeBarrier<PIPE_V>` 只约束 PIPE_V 内部，跨不过 V→MTE2 的流水线墙，MTE2 可能抢在 V 之前发起对同一 UB 的写、或 V 在 MTE2 之后才落盘，导致搬运行被零覆写、或零行被搬运覆写。结果随 task 序号/边界条件呈稀疏零值或随机大误差，单 task / 整齐 shape 常侥幸对。

本篇是跨算子专篇（覆盖 attention / mc2 / moe / nn-matmul / mhc / posembedding 六类共 11 个算子），与各算子类目录内同 pattern 条目同源不重复，此处补齐共性根因、判据与正向写法。

## pattern 本质（什么失效、为什么——硬件/算法根因）

### 两条 writer 在不同流水线，源码顺序不传递

`Duplicate`（标量广播填值）派发到 **PIPE_V**，`DataCopyPad`/`DataCopy`（GM→UB 搬运）派发到 **PIPE_MTE2**。两者写同一物理 UB 地址区间时，硬件按各自流水线独立排队执行，**C++ 语句先后不等于执行先后**。要让 V 写先于 MTE2 写落盘（或确保 MTE2 写不被 V 的零覆盖），必须显式建立 V→MTE2 的跨流水线依赖，否则二者是 writer race。

预清零的常见动机是「DataCopyPad 可能不填满整块 buffer，先清零兜底」。但 `DataCopyPadExtParams` 已经定义无效区填充值（`isPad=true` 或 `leftPadding/rightPadding`），全 buffer `Duplicate(0)` 在语义上是冗余 writer，反而引入第二条流水线竞争。

### 为什么 PipeBarrier<PIPE_V> 不修复

`PipeBarrier<PIPE_V>` 只在 PIPE_V 流水线内部插栅栏，约束前后两条 V 指令的顺序，**跨不过 V 与 MTE2 的流水线墙**。同理 `PipeBarrier<PIPE_MTE2>` 也只约束 MTE2 内部。要建立 V→MTE2 的依赖，必须用显式 event：

```cpp
event_t e = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE2));
SetFlag<HardEvent::V_MTE2>(e);   // V 端置位
WaitFlag<HardEvent::V_MTE2>(e);  // MTE2 端等待
// 此后 MTE2 DataCopyPad 才可发起
```

或等价的 `SetWaitFlag<HardEvent::V_MTE2>(HardEvent::V_MTE2)` 单边形式。

### 为什么稀疏、随 task 序号恶化

writer race 的胜出方取决于 V 与 MTE2 的派发延迟、UB bank 冲突、前序流水填充程度。单 task / 整齐 shape 下 V 与 MTE2 间隔稳定可能总是一方先完成；多 task / tail / 边界条件下间隔抖动，竞争结果翻转，表现为：

- 首个 task 或受控 affine path 正确，连续多 task 后出现稀疏零值或随机大误差。
- 同一行 candidate row 局部算术正确，tensor-wide 结果随 task 序号缺行/错行。
- 加 MTE3 drain 只部分改善（治错方向），盲加 event 可能进一步放大误差（建错方向的依赖）。

## 跨算子命中点

下表覆盖 11 个算子。标「直接命中」者为同 UB 上 V 预清零与 MTE2 搬运构成 writer race 或已显式建 V_MTE2 闭合（正向范例/隐患并存）；标「条件/变体」者为不同 UB 即无 race、但合并 buf 即触发的结构性脆弱点或负优化假设；标「正向范例」者为本算子已正确规避的写法。

| 算子 | 类 | 命中分支 file:line | 失效模式 |
|---|---|---|---|
| masked_causal_conv1d | attention | `masked_causal_conv1d.h:310/314`（s0==0：`Duplicate(ioBuf,0,2*rowElems)` 后 `DataCopyPad(ioBuf+PREFIX,rowElems)`）；`:317/321`（s0==1：`Duplicate(ioBuf,0,rowElems)` 后 `DataCopyPad(ioBuf+rowElems)`） | 直接命中。CopyIn 同 `ioBuf` 上 V 预清零前缀行 + MTE2 搬运后续行，缺 V→MTE2 依赖时 prefix 区被 MTE2 抢写或搬运行被 V 零覆盖；整齐 shape 侥幸对、tail/s0==0/1 边界稀疏零值 |
| fused_causal_conv1d | attention | BH `fused_causal_conv1d_cut_bh.h:372/373/375`（`Duplicate(acceptTokenLocal,1)` → `SetWaitFlag<V_MTE2>` → `DataCopyPad(acceptTokenLocal)`）；BH `:566` numComputed==0 `Duplicate(convStatesLocalIn,0)` 与 `:569` else 分支 `DataCopyPad` 同 buffer（跨迭代复用边界）；BSH `fused_causal_conv1d_cut_bsh.h:847/849`（`useZeroCache` ? `Duplicate(cacheLocal,0)` : `DataCopyPad(cacheLocal)`）、`:867` allZeroConv、`:877` `Duplicate(yLocal,0,dimSize)` | 直接命中 + 正向范例并存。BH acceptTokenLocal 是已正确规避的范例（显式 V_MTE2）；numComputed==0 路径与 BSH allZeroConv/Duplicate 路径缺依赖时多 task/tail 出稀疏零值，须按本 pattern 复查 V→MTE2 闭合 |
| recurrent_gated_delta_rule | attention | arch22 `recurrent_gated_delta_rule.h:198-206` CopyInQKV gamaK 路径：`Duplicate(gamaKLocal,0,alignK_*seqLen)` → `:199-201` `FetchEventID(V_MTE2)+SetFlag+WaitFlag` → `:202` `DataCopyPad(gamaKLocal)` → `:205` `Exp(gamaKLocal)` | 正向范例。同 `gamaKLocal` UB 上 V 预清零 + MTE2 搬运，已显式 V_MTE2 闭合；若误删该 event 或误改顺序即触发稀疏零/错值 |
| engram_fetch_grad | mc2 | arch35 `engram_fetch_grad_arch35.h:619` `Duplicate<uint8_t>(bitmap,0,bitmapAlignBytes)` → `:620` `PipeBarrier<PIPE_V>` → `:637` `DataCopyPad(entryUb,...)`；`:231` `Duplicate<int32_t>(cleanTensor,0,...)` → `:232` `V_MTE3` → `:235` `DataCopy(statusGM,cleanTensor,...)`；`:779` `Duplicate<float>(gradSumFp32,0,hiddenDim_)` → `:780` `PipeBarrier<PIPE_V>` → AccumulateGradForEntry 内 MTE2 `DataCopyPad(gradRaw,...)` 写 pongBuf | 条件/变体 + 正向范例。MarkBitmap 的 Duplicate(bitmap) 在 PIPE_V、DataCopyPad(entryUb) 在 PIPE_MTE2，二者写**不同 UB**（`bitmapBuf_` vs `indicesBuf_`）故无同 UB race；若误把 bitmap 与 entry 复用同一 TBuf 即触发 AC-049。ClearStatusFlags 用 `V_MTE3` 显式建依赖（:232）是正向范例。ScatterAddGrad 的 Duplicate(gradSumFp32) + MTE2 DataCopyPad(gradRaw) 写 pongBuf（不同 UB）无 race。debug 信号：稀疏零值/随机大误差随 task 序号恶化 → 核对 `bitmapBuf_`/`indicesBuf_`/`gradSumBuf_` 是否物理隔离（InitBuffer 各自独立 TBuf 是正向） |
| moe_distribute_combine_teardown | mc2 | arch35 `moe_distribute_combine_teardown_arch35.h:333` `Duplicate(sumFloatBufTensor,0.0f,h)` 清零累加 buf，后续在另一 `moeSumQueue_` 上 `DataCopyPad` 取行 | 条件/变体。每 token 先 Duplicate 清零累加 buf、再在独立 queue 上 MTE2 取行——清零 buf 与搬入 buf **不同 UB** 故无 race。若把累加 buf 与搬入 buf 合并到同一 UB 即触发 V→MTE2 race（`PipeBarrier<PIPE_V>` 不约束 MTE2） |
| moe_distribute_dispatch_v3 | mc2 | `moe_distribute_dispatch_v2.h:888` `DataCopyPad(expertIdsTensor_,...)` → `:889` `SyncFunc<MTE2_V>` → `:896` `Duplicate<uint32_t>(maskTensorInt32,0,...)`；`:858-865` ExpertActiveMaskCal 的 `DataCopyPad(maskStrideTensor,...)` 后 CalValidBSCnt | 条件/变体（已隔离）。MaskZeroComputeExpert 实际序列是 MTE2 搬入 expertIds 在先、V 端 Duplicate 清零 maskTensorInt32 在后，二者写不同 UB（`dstExpBuf_`/`subExpBuf_` vs `validExpertIndexBuf_`），并已用 `SyncFunc<MTE2_V>`（v2.h:889）建依赖。误删 MTE2_V 或假设语句顺序约束即触发首 task 对后续 task 稀疏零值。A5 MX 量化路径 Duplicate 填 0 后 DataCopyPad xInTensor 同理须 MTE2_V 闭合 |
| moe_token_unpermute_with_routing_map_grad | moe | A2A3 `moe_token_unpermute_with_routing_map_grad_prob_not_none_drop_pad_false.h:198` `Duplicate(tmpBufferProbGradFp32,0,indicesReserveNumAlign)` 预清零再被 V 写；A5 arch35 版特意删除该行 | 直接命中 + 跨代差异。A5 arch35 版识别到此 race 主动移除冗余预清零。A2A3 若也删须验证 probGradFp32 是否全被覆盖——本路径 Muls/Mul 只写 hiddensizeLoopNum 个，未覆盖区域依赖预清零，故 A2A3 保留是必要非冗余 |
| rotate_quant | nn-matmul | arch22 `rotate_quant.h` AllocateLocalBuffers 后 CopyInVector 的 `DataCopyPad(inLocal,...)` | 负优化假设（条件）。UB 单 TBuf 手工分区，若在 `DataCopyPad(inLocal)` 前误加 `Duplicate` 清零同一 UB → 首 task 正确、后续 task 稀疏零值。`DataCopyPadExtParams` 已配 padding，全 buffer 预清零冗余且触发 race；修法是删冗余 `Duplicate` 或加正确 `V_MTE2` event |
| mhc_post | mhc | arch22 `mhc_post.h:222-226` `ComputeCopyOutAllX` 内 `Muls`→`for{PipeBarrier<PIPE_V>;Axpy;PipeBarrier<PIPE_V>;}`；arch35 `mhc_post.h:209-215` 同函数去掉 barrier | 跨代差异（untraced）。arch22 用 `PipeBarrier<PIPE_V>` 包 Axpy 防 V 内依赖；arch35 去掉该 barrier。若 A5 上 Axpy 间存在同 UB 读后写竞争，去 barrier 是潜在精度隐患——但 A5 MicroAPI 调度通常不需，未上板验证列为 untraced |
| qkv_rms_norm_rope_cache_with_k_scale | posembedding | `vec.h:60-64` `InitIntraCoreEvents` 预置 `EVT_PIPE_V_TO_MTE2_INPUT_UB_BASE` 系列 credit；`:114` 每 tile `SetFlag<V_MTE2>` | 正向范例。本算子大量 DataCopyPad GM→UB 后立即 VF_CALL 消费。任何 UB 池（inputDbPool/outputDbPool/cosSin/slotMapping）若被 Vector Duplicate 预清零后立即 MTE2 覆写而无 V_MTE2 event 即 race。本算子用预置 credit + 每 tile SetFlag 管理。NTD qScale 写回用 `AlignUp(tokenSize,8)`（QK_SCALE_MTE3_ALIGN_ELEMENTS=8）防 MTE3 不对齐 |
| rotary_position_embedding | posembedding | `rotate_half.h:124` RotateHalf `Muls(sinLocal,sinLocal,(T)(-1.0))`（V 指令）后接 DataCopy；arch35 `rotary_position_embedding_bab.h:131` ProcessNLoop `AllocTensor`→`:136` `DataCopyPad(sinTensor,sinGm[...])` | 条件/变体。若同 UB 先 Duplicate/Muls 再 DataCopyPad 仅 `PipeBarrier<V>` 不够，需 V→MTE2 跨流水依赖。本算子走 TQue（`sinInQue_`/`cosInQue_` Alloc→DataCopyPad→EnQue）由 TQue 生命周期强制排序，是结构性规避范例 |

覆盖：6 类 11 个算子。attention 类 3（masked_causal_conv1d、fused_causal_conv1d、recurrent_gated_delta_rule）的 file:line 取自 `_negopt_AC-049.json` manifestations 并经源码 trace 核对；mc2 类 3（engram_fetch_grad、moe_distribute_combine_teardown、moe_distribute_dispatch_v3）+ moe 类 1（moe_token_unpermute_with_routing_map_grad）+ nn-matmul 1（rotate_quant）+ mhc 1（mhc_post）+ posembedding 2（qkv_rms_norm_rope_cache_with_k_scale、rotary_position_embedding）的 file:line 经源码 trace 核对（ops-transformer_AI 仓），未补编。

## 判据/信号（怎么识别——错误码/现象/精度特征）

强信号：

- **首个 task / affine-only probe 正确，连续多 task 后出现稀疏零值或随机双位数最大误差**。V 与 MTE2 在单 task 内间隔稳定，多 task 累积抖动才翻转竞争结果。
- **某行 candidate row 的局部算术与 Cube/workspace 一致，但 tensor-wide 缺该行的 GM 输入贡献（如 yRef、scale、cache 前缀行）**。Cube 本身对，后续 V add/mul/cast 读到被零覆盖或未搬运完的 UB。
- **`DataCopyPad` 已配置右侧 padding（`isPad=true` / `rightPadding>0`），全 buffer `Duplicate(0)` 在语义上冗余**。这是结构性信号——预清零是兜底心理而非必要初始化。
- **`DataCopy` 后只加 `PipeBarrier<PIPE_MTE2>` / `PipeBarrier<PIPE_V>` 仍不稳**。pipe barrier 跨不过流水线墙。
- **加 MTE3 drain 只部分改善**（治错方向），**盲加 event 进一步放大误差**（建错方向依赖）。
- **跨代差异信号**：A2A3 保留的 `Duplicate` 预清零在 A5 arch35 版被主动删除（如 moe_token_unpermute_with_routing_map_grad）——A5 识别到 race 移除冗余写是反向排查线索。

排除信号（不是本 pattern）：

- 预清零与搬运使用**不同 UB buffer** → 无 writer race，本 pattern 不适用（engram_fetch_grad MarkBitmap、moe_distribute_combine_teardown、moe_distribute_dispatch_v3 默认配置均属此）。
- GM→UB 后立即被 V 指令消费（**读**竞争，非写竞争）→ 读 AC-028（gm_to_ub_tbuf_mte2_v_event，方向是 MTE2→V）。
- GM 写回后的 UB 重用（MTE3 异步读源 UB，Vector 抢先覆写）→ 读 AC-012（multi_task_pipeline_drain，方向是 MTE3→V 反向依赖）。
- 输出完全随机、大面积错位或偶奇行污染 → 先排查 UB layout / DataCopyPad 行 padding / workspace stride，再套本 pattern。

误用信号（修复反推错误）：

- 把宽泛 `PipeBarrier<PIPE_ALL>` 当通用修复贴在 `Duplicate` 与 `DataCopyPad` 之间 → 部分实现下 `PIPE_ALL` 不保证 V→MTE2 的 writer 顺序，稀疏零仍偶发。须显式 `HardEvent::V_MTE2` 建 V 端 Set / MTE2 端 Wait 的有向依赖。
- 在 invalid region 会被 Vector 按 physical pitch 读取的场景，直接删 `Duplicate` 初始化 → 必须先证明 `DataCopyPad` padding 覆盖该区域，否则删出独立 bug（moe_token_unpermute_with_routing_map_grad A2A3 即此类：保留是必要）。

## 规避（怎么写 kernel 不踩——正向建议）

### 优先删除冗余预清零，而非补 flag

1. 先确认 `DataCopyPadExtParams` 的 `isPad` / `leftPadding` / `rightPadding` 是否已覆盖 invalid region。若已覆盖，全 buffer `Duplicate(0)` 是冗余 writer，**删除预清零是首选修复**，从结构上消除第二条流水线竞争。正向范例：原始 debug 案例删除 `Duplicate` 后 FP16/BF16 最大误差从双位数收敛到 0.93/0.88，剩余 mismatch 是独立 Cube layout 问题；moe_token_unpermute_with_routing_map_grad A5 arch35 同理移除 `:198`。
2. 删除后先验证 corruption signature 是否**显著收敛**，再继续定位独立的 Cube/layout/数值问题；部分收敛不能写成 full fix。

### 必须保留预清零时，建显式 V→MTE2 依赖

3. 若 invalid region 后续会被 Vector 按 physical pitch 读取、且 `DataCopyPad` padding 不覆盖该区域，必须保留 `Duplicate` 初始化。此时在 `Duplicate` 之后、`DataCopyPad` 之前插入显式 `HardEvent::V_MTE2`：
   ```cpp
   event_t e = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE2));
   SetFlag<HardEvent::V_MTE2>(e);
   WaitFlag<HardEvent::V_MTE2>(e);
   ```
   或单边 `SetWaitFlag<HardEvent::V_MTE2>(HardEvent::V_MTE2)`。正向范例：`fused_causal_conv1d_cut_bh.h:373`、`recurrent_gated_delta_rule.h:199-201`。
4. event 放在 `Duplicate` 之后、第一条消费/覆写该 UB 的 MTE2 指令之前。用全局 `GetTPipePtr()->FetchEventID(...)`，不要写 `AscendC::GetTPipePtr()`（命名空间写法不一致）。
5. 多个独立 GM→UB 输入（如同时 scale2 + yRef、或同时 cache + x + weight）每个都要在自己的 MTE2 写之前保证 V→MTE2 可见性，不能复用同一 event。

### 区分 V→MTE2 与 MTE2→V 的方向

6. 本 pattern 是 **V 写先、MTE2 写后**（writer race），方向 `V_MTE2`（V 端 Set / MTE2 端 Wait）。
7. 若是 MTE2 搬运先、V 消费后（reader race），方向反过来是 `MTE2_V`（MTE2 端 Set / V 端 Wait），属 AC-028，不要混用（moe_distribute_dispatch_v2.h:889 的 `SyncFunc<MTE2_V>` 即 reader race 方向，与本篇相反）。
8. 若是 MTE3 异步读源 UB、Vector 抢先覆写，方向是 `MTE3_V`（MTE3 端 Set / V 端 Wait），属 AC-012（engram_fetch_grad ClearStatusFlags 的 `V_MTE3` engram_fetch_grad_arch35.h:232 是其镜像）。

### 循环复用变体走 TQue 而非裸 TBuf

9. 同一裸 `TBuf` 在内层循环每迭代复用、且只有单迭代内 V→MTE2 event 时，缺跨迭代排序：iter-(b+1) 的 `Duplicate`/`DataCopyPad` 会在 iter-b 的消费者还在读时覆写同 buffer。把该 GM→UB load 改走 `VECIN TQue`（depth 2）：`AllocTensor → DataCopyPad → EnQue → DeQue → 消费 → Free`，由 TQue 生命周期强制跨迭代 V↔MTE2 排序，结构上规避（rotary_position_embedding 的 `sinInQue_`/`cosInQue_` 即此范式，与 AC-038 固定 event-id 同源的「结构性优于事后补 flag」思路）。

### 结构性物理隔离

10. 多个 UB 写入路径若分属不同语义 buffer（bitmap / indices / gradSum），用 `InitBuffer` 各自独立 `TBuf` 物理隔离，从根上消除同 UB writer race。engram_fetch_grad 的 `bitmapBuf_`/`indicesBuf_`/`gradSumBuf_` 是正向范例。负优化是把它们合并到同一 TBuf 省空间——省下 UB 但引入 AC-049。

### debug 顺序

11. 定位顺序：用 affine-only / zero-input / 单 task probe 区分公式错误与多 task 生命周期错误 → 枚举同一 UB 的所有 writer 标注 pipeline → 确认 `DataCopyPad` padding 是否覆盖 invalid region（覆盖则删冗余 `Duplicate`）→ 必须保留则补显式 `V_MTE2` event → 验证 corruption signature 显著收敛 → 重跑多 task / tail / 边界 shape 完成全量 correctness。

## 关联优化技巧（与哪些 techniques/ 技巧相关，互引）

- **AC-028 gm_to_ub_tbuf_mte2_v_event**：方向相反的兄弟 pattern。AC-028 是 MTE2 搬运后 V 立即消费（**读**竞争，`MTE2_V`），本篇是 V 预清零后 MTE2 覆写（**写**竞争，`V_MTE2`）。二者都源于裸 TBuf + DataCopy 缺跨流水线依赖，TQue 完整协议（Alloc→DataCopy→EnQue→DeQue）天然建立依赖是共同的正向写法。排查时先分读还是写，方向不能混（moe_distribute_dispatch_v2.h:889 是 AC-028 方向）。
- **AC-012 multi_task_pipeline_drain**：MTE3 异步写回 UB 的反向依赖缺失（`MTE3_V`），与本篇同属「同 UB 多 writer/reader 跨流水线竞争」家族。三者按方向区分：V→MTE2 写（本篇）/ MTE2→V 读（AC-028）/ MTE3→V 反向读（AC-012）。事后补 `PipeBarrier<PIPE_ALL>` 对三者都不治本。engram_fetch_grad ClearStatusFlags 的 `V_MTE3`（arch35.h:232）是 AC-012 镜像范例。
- **AC-038 fetch_eventid_inner_loop_reuse**：本 pattern 用到 `FetchEventID(V_MTE2)` 时，若把 Fetch 放进内层循环反复取号，会触发 AC-038 的 event id 复用残留。本篇正向范例（`recurrent_gated_delta_rule.h:199-201`）Fetch 在 CopyIn 单次执行路径上不在长 loop 内，规避了 AC-038；循环复用变体建议改走 TQue 进一步降低 event 频次。
- **techniques/X03-multi-buffer-pingpong.md**：循环复用变体的结构性规避范式。ping-pong 多 slot 把预清零与搬运物理隔离到不同 buffer，使 V→MTE2 event 频次天然下降，与本篇推荐的「TQue depth 2 替代裸 TBuf」「InitBuffer 多 TBuf 物理隔离」同源。
- **techniques/X01-core-block-dispatch.md**：跨 task 多块处理的 UB 生命周期管理，与本文「多 task 累积抖动翻转竞争结果」同源——core-block 边界即 race 翻转点。
- **ascendc-debug/vector_preclear_mte2_same_ub_race.md**：本 pattern 的 debug 原始正源（候选状态、可复用判定链、反例边界、证据来源），本篇为其跨算子工程化展开。
