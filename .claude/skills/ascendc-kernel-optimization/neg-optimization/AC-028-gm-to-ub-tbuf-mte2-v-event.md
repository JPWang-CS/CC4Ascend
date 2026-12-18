# gm_to_ub_tbuf_mte2_v_event（AC-028）

> 绕过 `TQue` 队列协议、用直接 `TBuf<VECCALC>`/raw LocalTensor 做 GM→UB 搬运后立即被 Vector 指令（Cast/Mul/Add/Duplicate/Broadcast）消费，缺少 MTE2→V 显式事件合同，Vector 读到上一拍残留/0/旧 UB 内容。首行/首拍尤其明显，整齐 shape 侥幸通过、小 M / tail M / 循环内复用 raw buf 才暴露。

## pattern 本质（什么失效、为什么——硬件/算法根因）

失效根因在 MTE2（GM→UB DMA）与 Vector（V）之间的**可见性合同**缺失，叠加开发者对 `TQue` 队列协议的**隐式依赖幻觉**：

1. **队列协议是合同载体，TBuf 不是**。`TQue` 的 `AllocTensor → DataCopy → EnQue → DeQue` 生命周期由框架自动插入生产-消费排序（MTE2 完成后才让 DeQue 返回）；而直接 `TBuf.Get<>()` + `DataCopy` + 立即 Vector 消费跳过了 EnQue/DeQue，框架不会自动建依赖，必须开发者显式补 `HardEvent::MTE2_V` 的 `SetFlag/WaitFlag`。
2. **`PipeBarrier<PIPE_MTE2>` 不等于 MTE2_V**。`PipeBarrier` 只在同一 PIPE 内部排序，跨 PIPE（MTE2→V）必须用 `HardEvent::MTE2_V` 事件。只贴 `PipeBarrier<PIPE_MTE2>` 仍读到未完成搬运的数据，是常见误修。
3. **V 读旧 UB 不报错**。UB 是 SRAM，V 指令对地址发起读即返回，不校验该地址是否已被本轮 MTE2 写完。读到的是上一轮残留或初始 0，表现为静默精度失败，无 runtime error。
4. **循环复用 raw TBuf 的跨迭代竞争**。同一 raw `TBuf` 在循环内每轮 `DataCopyPad` 后被 Vector 消费，若只补**单迭代内** `SetFlag/WaitFlag<MTE2_V>`，缺少跨迭代排序：iter-(b+1) 的 `DataCopyPad` 会在 iter-b 的 `Cast` 还在读时覆写同一 buffer → 取到错行。典型征兆是**中间行错、边界行靠 lane warmup/drain 侥幸对**。正解是把该 GM→UB load 改走 `VECIN TQue`（depth 2）：`Alloc→DataCopyPad→EnQue→DeQue→Cast→Free`，由 TQue 生命周期强制跨迭代 MTE2↔V 排序。
5. **GM→UB 后立即 Duplicate(Vector) 填零变体**。同址 UB 先 `Duplicate(0)` 预清零（V 写）、后 MTE2 覆写，需 V→MTE2 反向合同（`HardEvent::V_MTE2`）；反之先 MTE3 写 GM、再读进 UB 做 V 填零的链路需 MTE3→V / V→MTE3 双向闭合。漏任一方向即数据竞争。

算法层面表现：cube+vector 融合算子的 vector 后处理（反量化、加 bias、scale mul、mask apply）少加了某段 GM 输入（scale/bias/yRef/mask），输出等于"前一段贡献值"而后续 GM 输入缺失——"Cube/workspace 对、Vector add/mul 用了旧 UB"是典型签名。

## 跨算子命中点（算子|类|命中分支 file:line|失效模式）

### attention 类

| 算子 | 类 | 命中分支 file:line | 失效模式 |
|---|---|---|---|
| fused_causal_conv1d | attention | BH/BSH arch35 VF 路径（`fused_causal_conv1d_cut_bh.h` / `fused_causal_conv1d_cut_bsh.h` no-state/partial-fill tail）GM→UB 后立即 V 卷积/mask mul | scale/state 直接 TBuf GM→UB 后立即被 VF 卷积消费，缺 MTE2_V 致首行读到旧 UB；partial-fill tail 尤甚 |
| gather_pa_kv_cache | attention（paged-attention KV gather / cache 重排） | arch35 ND `RestoreFromCache`/`GatherKvCache` Duplicate 填零路径 `gather_pa_kv_cache_nd.h:464-471`；NZ `DataCopyFromeCache` | GM→UB 后同址立即 `Duplicate(cacheLocal, 0)` 需 MTE3_V/V_MTE3 双向闭合；漏任一方向即 V 填零与 MTE3 写竞争 |
| masked_causal_conv1d | attention | arch35 `Compute` mask apply 路径 `masked_causal_conv1d.h:351-403`（DataCopyPad mask→Cast→Broadcast→Mul） | 循环复用变体：mask raw buf 循环内 GM→UB 后立即 Cast/Broadcast/Mul 消费，单迭代 MTE2_V 不足以保证跨迭代排序，应走 VECIN TQue depth2 |
| masked_causal_conv1d_backward | attention | mask 路径 `CopyInMask` `masked_causal_conv1d_backward.h:543-555`（DataCopyPad→Cast→Broadcast→Mul） | 直接 TBuf GM→UB 后立即 Vector 消费需 MTE2_V；maskQ AllocTensor 后 DataCopyPad mask 再 Cast，须确保 DeQue 前搬运完成 |
| scatter_pa_kv_cache | attention | all arch35 分支（rope/omni/alibi `ReduceMeanKey`/`ReduceMeanValue`）GM→UB→V 归约路径 | 直接 TBuf GM→UB 后立即 Vector 归约（ReduceMean）消费，缺 MTE2_V 致读到旧 cache 行 |
| scatter_pa_kv_cache | attention | not_fully_load / norm_non_contiguous 分支（`scatter_pa_kv_cache_norm_non_contiguous.h` 等）循环内 CopyIn/CopyOut | 循环复用 TBuf 变体：buffer 复用，理论跨迭代竞争风险，须改 VECIN TQue depth2 或每轮补 MTE2_V |
| stem_oam_prep_varlen_q | attention（Stem OAM block-sparse attention Q-side preprocessing，varlen de-page + weighted group sum） | `CopyInScalesBulk` + `AccumulateBlock` raw TBuf `scaleBulkBuf` `stem_oam_prep_varlen_q.h:258-291`（scaleBulkBuf `TBuf<VECCALC>` :406） | 直接 TBuf GM→UB（DataCopyPad scale）后立即 `WeightedBinaryReduceFull` Vector 消费，缺 MTE2_V；当前 validRows<B 时先 Duplicate(0) 补 V_MTE2（:261-263）但 full-row 路径缺 MTE2_V |
| ai_infra_recurrent_gated_delta_rule | attention（线性注意力/Recurrent RNN 类，循环门控 Delta 规则） | arch22 `CopyInQKV` hasGamaK_ 路径 `arch22/ai_infra_recurrent_gated_delta_rule.h:186-202`（Duplicate<float>(gamaKLocal,0)→SetFlag/WaitFlag<V_MTE2>→DataCopyPad(gamaKLocal)→Exp(Cast)） | V→MTE2 反向合同（先 V 写 0 后 MTE2 覆写同址 UB），当前已补 `HardEvent::V_MTE2`（:194-196）勿删；tmpBuff raw TBuf 承载的 qInUb/kInUb/stateInUb 走 TQue 生命周期（:203-217）已强制 MTE2↔V 排序，勿误改直接 TBuf DataCopy |

### mc2 类

| 算子 | 类 | 命中分支 file:line | 失效模式 |
|---|---|---|---|
| allto_all_matmul | mc2（AlltoAll 通信 + Permute + Matmul 融合，三段 Communication→Transpose/Quant→Matmul） | arch22 `QuantToken`/`SmoothQuantProc` `allto_all_matmul.h:396-403,417-423`（`CopyGmToUbufAlignB16` smoothScale/copyTensor 后 `Cast`，已 `SetFlag/WaitFlag<MTE2_V>`）；MX pipeline scale 搬运同理 | 已正确闭合；tail 小 M case 易漏——新增 Quant 分支须照搬 MTE2_V，漏致首拍读到旧 scale |
| attention_to_ffn | mc2（MoE distributed communication，Attention→FFN token dispatch over HCCL windows，pure-AIV vector kernel + Hccl window 跨卡写） | `QuantProcess` `attention_to_ffn.h:320-336`（`smoothScalesTensor_` `DataCopyPad`（:334）后立即 `Mul`（:336））；`ActiveMaskCalCnt` `:287-290`（activeMask `DataCopyPad`→`Cast`，已补 `:288`） | 直接 TBuf GM→UB→V 路径，已补 `SyncFunc<MTE2_V>`；漏任一 MTE2_V 致 scale/mask 首拍读旧值 |
| ffn_to_attention | mc2（集合通信 AllToAll 类，FFN→Attention 跨卡 token 分发，本质 HcclWindow 远端写而非 compute kernel） | `ffn_to_attention.h:205,233-234,236`（`xTmpTensor_` 走 `TQueBind` 完整 Alloc/EnQue/DeQue/Free）；`statusTensor_` 走 TBuf 写后只被 MTE3 `DataCopyPad` 读 | 本算子 **AC-028 MTE2_V 场景不直接命中**：`xTmpTensor_` 走 TQue 自动建 MTE2→MTE3 依赖；`statusBuf_` 写后非 Vector 消费（需 `S_MTE3` 非 `MTE2_V`）。风险在 TQue 协议正确性——误改 statusBuf_ 为 TQue 或漏 EnQue/DeQue 会破坏依赖 |
| moe_distribute_combine_teardown | mc2（Mixture-of-Experts Collect-Communication teardown，HCCl window-based AllToAll combine） | arch22 `LocalWindowCopy` 内 `moeSumQueue_`（TQue，安全）；arch35 `moe_distribute_combine_teardown_arch35.h:348-350`（`moeSumQueue_.EnQue/DeQue` + `SyncFunc<MTE2_V>`） | arch35 是本 pattern 的正解示范：TQue + 显式 `SyncFunc<MTE2_V>`；若有人把 `moeSumQueue_` 改 TBuf 直读 + 立即 Cast 会触发 |

### mc2 / moe 类（MoE 路由与分发）

| 算子 | 类 | 命中分支 file:line | 失效模式 |
|---|---|---|---|
| moe_distribute_combine_v2 | mc2（MoE Collect-and-Combine / AllToAllV 通信类） | A3/A5 各处 `DataCopyPad`（mask/scale/expertIds/gamma）后紧跟 Vector（Cast/Mul/Add）`v2.h:295,326,567,612`、`a5_mte.h:331,362,695`；A5 MTE 量化 `DeQuantProcess` 读 `winTpSendCountFloatTensor` | 每处必须有 `SyncFunc<MTE2_V>`；漏 → 小 K/tail case 精度失败 |
| moe_distribute_dispatch_v3 | mc2 | `ProcessToken` `v2.h:604`（`DataCopyPad` xInTensor 后量化）；`CalValidBSCnt` `v2.h:825`（`DataCopyPad` maskStride 后 Cast/Sum） | 均有 `SyncFunc<MTE2_V>`；误删致 Vector 读未就绪脏数据 |

### moe 类

| 算子 | 类 | 命中分支 file:line | 失效模式 |
|---|---|---|---|
| moe_finalize_routing_v2 | moe | membase `FpDb`/`FpCuthK2Optimized` raw TBuf `Db0`/`Db1` 装 expandedPermutedRows/bias `fp_db.h:52-55`、`optimized.h:57-61`；`Compute` 内 `DataCopyPad` 后立即 Mul/Add；`optimized.h:277`（PrepareData rowIdx `MTE2_S` 同模式） | 已用 `SetFlag<MTE2_V>` 显式同步（`fp_db.h:359,372`）；循环复用 raw TBuf 跨迭代覆写变体用 4 EVENT_ID ping-pong 缓解，单迭代 MTE2_V 不足时须改 VECIN TQue depth2 |
| moe_finalize_routing_v2_grad | moe（finalize-routing 反向） | `base.h:191`（`WaitMte2ToVec` 在 `ComputeWithBias`/`Out` 内 `DataCopyPad`(expandedX) 后）；`base.h:183`（`Mte3ToMte2` 在 CopyOut 后建 `MTE3_MTE2`） | 两处正是 AC-028 要求的 handoff 同步；为"优化"删 `WaitMte2ToVec` 致 expandedX 读旧值（中间行错、边界行侥幸对）；regbase path 用 TQue EnQue/DeQue 自动建依赖，arch35 不需手动 MTE2_V |
| moe_gating_top_k | moe | A2A3 三 kernel `e_k_fullload.h:84-101`、`without_group.h:80-103`、`generalized.h:88-130`（`CopyInBias`/`CopyInBiasAndInitExpertId`，TBuf `biasBuf_` 存 bias，`DataCopyPad` 后紧跟 Cast/Add） | 已正确加 MTE2_V SetFlag/WaitFlag（`e_k_fullload.h:91-93/96-98`）；新增 bias 消费路径若漏 MTE2_V 会读旧 UB 残留，首拍/小 shape 失败 |
| moe_init_routing | moe | `MoeSrcToDstOp::AssistInit` `src_to_dst_op.h:69-73`（`DataCopy`(assist)→`SetFlag<MTE2_V>`→`Adds`，正确示范）；`MoeFullLoad` `SortCompute` `fullload.h:95-100`（DeQue→Cast→Muls，靠 queue EnQue/DeQue 自带 MTE2_V） | `src_to_dst` 是正确范本；新增直接 TBuf GM→UB 不走 queue 再 Cast/Muls 会读到旧值，须照搬 SetFlag<MTE2_V> |

### posembedding 类

| 算子 | 类 | 命中分支 file:line | 失效模式 |
|---|---|---|---|
| inplace_partial_rotary_mul_grad | posembedding（rotary position embedding backward / partial-slice inplace grad） | 用 TQue（非 raw TBuf）走完整 `Alloc→DataCopyPad→EnQue→DeQue→Compute` | TQue 协议隐式建 MTE2↔V 依赖，AC-028 默认规避；风险：人为"优化"把 cos/sin 的 TQue 改成 raw TBuf+DataCopy（省 queue 开销），在 `BatchInterleaveModeGradVF` 内立即用 `__local_mem__` 指针读 cos/sin 会缺 MTE2_V→首行/首拍读到旧 UB。Regbase MicroAPI 的 `__local_mem__` 强转（`common.h:54`）不自带同步，必须靠 TQue 生命周期保证 |
| rope_with_sin_cos_cache | posembedding | BF16 路径 `inQQue`/`inQueueCosSinCache` 是 `TBuf<VECCALC>`（`f_bf16.h:63-65`）而非 TQue，`GetCosSinCache` 内 `DataCopyPad` GM→copyBuf0Local 后立即 Copy(V)（`fp32.h:179-186`） | arch22 用显式 `VToMTE2Sync`/`MTE2ToVSync`（`base.h:121-134`）满足约束；改造去同步会命中。arch35 用 `PipeBarrier<PIPE_ALL>` 替代（A5 event 模型不同） |
| rotary_position_embedding | posembedding（Rotary Position Embedding / RoPE） | FullLoadXD `rotate_half_rope_fullLoad_xd.h:54-56`（`xBufFp32`/`cosBufFp32`/`sinBufFp32` 是 `TBuf<VECCALC>` 而非 TQue），cos/sin `DataCopy` 到 TBuf 后立即 `BroadcastMul` 用 Vector 消费 | 缺 MTE2_V 事件读到旧值/0；循环复用变体：FullLoadXD 在 `Process` 多次循环复用同一 TBuf，需跨迭代排序或改走 VECIN TQue depth2 |

> 命中点说明：file:line 取自各算子 manifestation 与源码定位。`masked_causal_conv1d_backward.h:543-435` 为 manifestation 原文锚点（行号区间倒置，实际 mask CopyIn 在 543-555）。`ffn_to_attention` 为本 pattern 显式不命中项（route 到 `S_MTE3` 非 `MTE2_V`），列入以全 manifestations 不丢，标注排查边界。

## 判据/信号（怎么识别——错误码/现象/精度特征）

精度特征（强信号）：

- **首行/首拍错，后续行恢复**：iter-0 的 GM→UB load 缺 MTE2_V 合同，Vector 读到上一 task 残留或初始 0；后续行靠 lane warmup 侥幸对。
- **小 M / tail M case 失败、整齐 case 通过**：整齐 M 下 UB 残留恰好等于本拍期望值（常量输入或全 0 初始），掩盖缺失；非整齐 / 小 M 暴露。
- **循环中间行错、边界行对**：循环复用 raw TBuf 变体的最强特征——中间行被下一轮 `DataCopyPad` 覆写，边界行靠 drain 侥幸。
- **输出等于"前一段贡献值"，少加后续 GM 输入**：dump candidate row 与 matmul/Cube contribution 完全一致，缺 scale/bias/yRef/mask 的 add/mul 贡献。Cube/workspace 本身正确，Vector 后处理用了旧 UB。
- **只补 `PipeBarrier<PIPE_MTE2>` 仍不稳**：跨 PIPE（MTE2→V）须用 HardEvent，PipeBarrier 同 PIPE 内不跨 V。

排除信号（不是本 pattern）：

- 多 task / 多 group / pingpong 边界出**不规则稀疏 mismatch**（比例低、分布不规则）→ AC-012（MTE3_V 反向依赖缺失，buffer 反向合同）。
- 写回方向 sub-32B 行字节截断（尾行集中丢失、非 32B 对齐 shape 才失败）→ AC-008（DataCopyPad blockLen 字节对齐）。
- 读入方向 sub-32B 行 UB padding（偶数行对、奇数行读 0）→ AC-026（本 pattern 的对偶面，单位是 32B datablock padding 而非可见性合同）。
- 同址 UB 先 V 清零、后 MTE2 覆写，PIPE_ALL 只让部分收敛 → AC-049（vector_preclear_mte2_same_ub_race，writer race）。
- 卡死 / 507014 / timeout → AC-038（FetchEventID 内层循环复用，event 状态机污染）。本 pattern 是精度失败不挂死。
- workspace stale scale 残留（host dump 正确但 Cube 消费 stale）→ AC-017（V→C→V workspace handoff）。
- HcclWindow 远端写后 status flag 轮询（非 Vector 消费）→ AC-039/AC-030 类 cache line flush，本 pattern 只处理 GM→UB 后立即被 V 消费。

判别要点：先按"首行/首拍错 + 输出少加某段 GM 输入 + Cube/workspace 自身正确"判本 pattern；不规则稀疏 mismatch 优先判 AC-012；尾行集中丢失优先判 AC-008；HcclWindow 远端写后非 V 消费不判本 pattern。

## 规避（怎么写 kernel 不踩——正向建议）

### 优先走 TQue 队列协议

1. 凡 GM→UB 后被 Vector 消费的 load，优先走 `TQue<VECIN, depth>`：`AllocTensor → DataCopy(Pad) → EnQue → DeQue → V 消费 → FreeTensor`。队列生命周期自动建 MTE2→V 依赖，无需手补事件。
2. **循环复用 raw TBuf 一律改 VECIN TQue depth2**。raw `TBuf` 在循环内复用是 AC-028 高发结构，单迭代 MTE2_V 不足以保证跨迭代排序；depth2 的 ping-pong 让每轮 buffer 物理隔离，TQue 强制跨迭代 MTE2↔V 排序。正向范例见 grouped_matmul_finalize_routing prologue 改 VECIN TQue depth2 后全行 EXACT（debug 源候选 3）；moe_finalize_routing_v2 用 4 EVENT_ID ping-pong 是 raw TBuf 保留时的等价正解。

### 直接 TBuf 必须手补 MTE2_V

3. 确需 raw `TBuf` 时，在每个 `DataCopy`/`DataCopyPad`（GM→UB）之后、第一条消费该 LocalTensor 的 V 指令之前，插入 `HardEvent::MTE2_V` 的 `SetFlag/WaitFlag`：

```cpp
// 正确：TBuf GM->UB 后立即 V 消费，显式 MTE2_V 合同
LocalTensor<T> scaleLocal = scaleBuf.Get<T>();
DataCopy(scaleLocal, scaleGm[offset], copyLen);

event_t e = static_cast<event_t>(
    GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE2_V));
AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(e);
AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(e);

Mul(outLocal, accLocal, scaleLocal, elemCount);  // V 消费
```

4. **每个独立 GM→UB 输入各补一份**。同一 kernel 多个独立 GM→UB 输入（如 scale2 与 yRef，或 moe_distribute_combine_v2 的 mask/scale/expertIds/gamma），每个在被消费前都要保证 MTE2_V 可见性，不能共用一个事件。
5. **事件 id 用全局 `GetTPipePtr()->FetchEventID`**，不要写 `AscendC::GetTPipePtr()`；event id 池小，长循环内反复 Fetch 见 AC-038。
6. **不要用 `PipeBarrier<PIPE_MTE2>` 替代**。PipeBarrier 同 PIPE 排序，跨 PIPE（MTE2→V）无效；同理 `PipeBarrier<PIPE_V>` 也不能替代 MTE2_V。
7. **regbase（arch35）path 用 TQue EnQue/DeQue 自动建依赖**，不需手动 MTE2_V；arch35 改造 membase→regbase 时手补的 MTE2_V 可删，但反过来 regbase→membase 必须补回（见 moe_finalize_routing_v2_grad）。

### GM→UB 后 Duplicate 填零变体（gather/scatter/recurrent）

8. 同址 UB 先 `Duplicate(0)`（V 写）、后 MTE2 覆写，需 V→MTE2 反向合同；先 MTE3 写 GM、再 MTE2 读进 UB、再 V 填零的链路需 MTE3_V 与 V_MTE3 双向闭合。正向范例：`gather_pa_kv_cache_nd.h:464-471` `Duplicate(cacheLocal, 0)` 前后分别 `MTE3_V` 与 `V_MTE3` 闭合；`ai_infra_recurrent_gated_delta_rule.h:194-196` hasGamaK_ 路径 V→MTE2 反向合同同模式。
9. tail / 边界行需预清零时（如 `stem_oam_prep_varlen_q.h:259-263` validRows<B 先 `Duplicate(0)` 再 V_MTE2 让 MTE2 覆写），确认每条 V→MTE2 / MTE2→V 方向都有对应 Set/Wait 配对。

### 落地校验

10. 修复后先复现最小失败 case（首行错的小 M shape），再跑 full correctness。
11. 对每个 GM→UB 后 V 消费点，dump UB 首拍内容与 GM 源对比，确认 V 读到的是本轮搬运而非残留。
12. 循环复用结构改 VECIN TQue depth2 后，dump 中间行（非首非尾）确认无跨迭代覆写。

边界识别（何时本 pattern 不触发，避免误改）：

- 走完整 `TQue` `AllocTensor → EnQue → DeQue` 传递的数据，框架自动建依赖，无需手补事件——优先检查队列使用是否正确而非加事件。
- HcclWindow 远端写 GM 后 status flag 轮询再 MTE3 读（非 Vector 消费），走 cache line flush / S_MTE3 合同，不是本 pattern。
- 纯 GM→UB→GM 转发（无 V 消费）走 AC-005（gm_forward_fence），本条只处理 GM→UB 后立即被 V 消费。
- 输出完全随机 / 大面积错位 / 偶奇行污染，先排查 UB layout / DataCopyPad 行 padding / workspace stride（AC-008/AC-026），不是可见性合同问题。

## 关联优化技巧（与哪些 techniques/ 技巧相关，互引）

- **AC-012 multi_task_pipeline_drain**：最高频判别对。AC-012 是 MTE3 异步写回期复用 UB/TBuf 的**反向**依赖缺失（MTE3_V），表现为不规则稀疏 mismatch；本 pattern 是 GM→UB 后 V 消费的**正向**依赖缺失（MTE2_V），表现为首行/首拍错。排查时按"首行错→AC-028 正向合同 / 不规则稀疏→AC-012 反向合同"分流。
- **AC-049 vector_preclear_mte2_same_ub_race**：同址 UB 先 V 预清零、后 MTE2 覆写的 writer race，是本 pattern Duplicate 填零变体的细分。AC-028 给出双向闭合（V_MTE2 + MTE2_V）的总原则，AC-049 详述 PIPE_ALL 只让部分收敛的失效细节。
- **AC-008 datacopypad_blocklen_byte_alignment**：相反搬运方向（UB→GM）的字节截断，与本 pattern 的 GM→UB 可见性合同互补。AC-008 是"写回丢字节"，AC-028 是"读入读到旧值"，分别覆盖 DataCopy 两个失效维度。
- **AC-026 int8_sub32b_datacopypad_ub_row_padding**：读入方向的对偶面。AC-026 是 GM→UB 时 UB dst 的 32B-datablock padding（偶数行对、奇数行读 0），属 layout 失效；本 pattern 是 GM→UB 后 V 消费的可见性合同，属同步失效。两者可叠加（GM→UB 既踩 padding 又缺 MTE2_V）。
- **AC-038 fetch_eventid_inner_loop_reuse**：补 MTE2_V 事件的正确姿势（固定 id / 移出循环 / AllocEventID 预置）见 AC-038。本 pattern 在循环内补 MTE2_V 时若用 FetchEventID 反复取号，会触发 AC-038 的状态机污染；正确做法是固定 event id 取模轮转（moe_finalize_routing_v2 的 4 EVENT_ID ping-pong），或直接走 VECIN TQue depth2 由队列管依赖。
- **AC-017 vcv_workspace_datacopy_handoff**：C→V workspace 接力（Cube 写 workspace、Vector 读）的可见性合同，与本 pattern 同源（生产-消费跨 PIPE 排序），但 AC-017 是 GM workspace 中转，本 pattern 是直接 GM→UB。
- **techniques/X03-multi-buffer-pingpong.md**：循环复用 raw TBuf 改 VECIN TQue depth2 的本质就是 ping-pong，X03 给出固定 event-id 取模轮转的正向范式，与本 pattern 的循环变体规避同源。moe_finalize_routing_v2 raw TBuf + 4 EVENT_ID ping-pong 是同范式落地。
- **common/general-techniques.md**：DataCopy/DataCopyPad 与 TQue/TBuf 的通用搬运/同步规则在此归纳；本 pattern 是"绕过 TQue 协议致可见性合同缺失"的具体负优化，与通用规则互为正反例。
- **ascendc-debug/gm_to_ub_tbuf_mte2_v_event.md**：本 pattern 的 debug 原始正源（候选状态、命中 2 次 / 修复 2 次、修复清单、不适用场景），本篇为其跨算子工程化展开，覆盖 attention/mc2/moe/posembedding 四类共 20 个 manifestations 的具体命中分支。
