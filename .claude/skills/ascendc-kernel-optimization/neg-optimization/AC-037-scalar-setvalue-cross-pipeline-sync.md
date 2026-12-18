# scalar_setvalue_cross_pipeline_sync (mask 构建 InitMask 内 SetValue↔MTE3↔S 循环)（AC-037）

> Scalar pipe 用 `SetValue`/`GetValue` 读写 UB/GM，该值随后被 MTE3 写回、Vector 消费，或在 MTE2 搬入后由 scalar 读取——但 producer↔consumer 之间缺匹配 `HardEvent` 的 `SetFlag/WaitFlag`，导致跨流水可见性靠不住。典型命中：attention mask 构建（`InitMask` 内 SetValue 循环）、varlen metadata GetValue、scale 标量 SetValue 参与 CopyOut 交接、MC2/MoE 通信类 status flag 与 doorbell scalar 写、scalar reduce 标量广播。现象是偶发 stale/慢一拍/首轮失败第二轮过，加普通 `PipeBarrier` 仍不稳。

## pattern 本质（什么失效、为什么——硬件/算法根因）

失效根因在 **Scalar pipe 与 MTE/Vector pipe 是不同执行序列**，硬件不按程序顺序自动保证跨流水可见性。Scalar 写入 UB 的字节，MTE3/Vector 可能读到旧值、0、或上一 task 残留；同理 MTE2 搬入的字节，Scalar `GetValue` 可能读到搬入前的脏值。这是架构级契约，约束在 `HardEvent` 显式同步，不在 `AscendC_platform/*.ini` 的某字段——故本 pattern 无 ini 数值门槛，全部落在「标量↔MTE/Vector 边界是否建了依赖」。

常见数据路径与必须的同步（缺一即触发）：

| 数据路径 | 需要的同步 |
| --- | --- |
| Scalar 写 UB → MTE3 写 GM | `HardEvent::S_MTE3` |
| Scalar 写 UB → Vector 读取 | `HardEvent::S_V` |
| MTE2 搬入 UB → Scalar 读取 | `HardEvent::MTE2_S` |
| Vector reduce → Scalar GetValue → 再广播 | `V_S` 取回 + `S_V` 广播（pair） |
| GM scalar 写 → 对端核 poll | MTE3 写回前 `S_MTE3`，对端 `MTE2_S`/cache invalid |

第二层根因在 ** SetValue 循环的逐拍 handoff 易漏 flag**。`InitMask` 类循环每拍 SetValue 一个标量到 UB（写 sink、写 FD combine、写 learnable sink），下一拍 MTE3 把该 UB 区 CopyOut 到 GM——若只在循环外建一次 `S_MTE3`，循环内每拍复用同一 UB slot，则第 N 拍的 MTE3 可能读到第 N-1 拍 SetValue 之前的旧值（MTE3 与 Scalar 异步，未配对 flag 即无顺序保证）。正确做法是循环内每拍 Set/Wait 闭合，或让每拍落不同 UB slot 后循环外统一一次 Set/Wait（两段式，flag id 与槽位一一对应）。

第三层根因是 **PipeBarrier ≠ HardEvent 依赖**。`PipeBarrier<PIPE_ALL>` 只保证各流水排空到当前点，**不建立** producer-consumer 的可见性契约（它 flush，不 order）。开发者误以为"加 PipeBarrier 就稳了"是本 pattern 高频误判——PipeBarrier 后 stale 仍存，即指向需要显式 `SetFlag/WaitFlag<HardEvent>`。

第四层根因是 **flag 闭合状态**。同一 event id 的 entry/exit 状态必须配平：函数返回时 flag 不能仍是 SET，否则下一拍 `WaitFlag` 立即返回（不阻塞）拿到的是上一拍的旧值，制造"偶尔对、偶尔错"的随机签名。

第五层根因（通信类独有）是 **跨核/跨卡 scalar 写的可见性依赖 cache invalid**。MC2 类算子用 `GlobalTensor.SetValue` 写 GM status/doorbell/tokenInfoTable，对端核经 `GetValue` poll——producer 侧除 `S_MTE3` 外，consumer 侧还须 `DataCacheCleanAndInvalid(CACHELINE_OUT/IN)` 保障 cache 一致，否则对端读到半写值/旧 cacheline（典型 hang：teardown 永久 poll、对端 tokenInfoTable 错值）。

## 跨算子命中点（表：算子|类|命中分支 file:line|失效模式）

### attention 类

| 算子 | 命中分支 file:line | 失效模式 |
| --- | --- | --- |
| chunk_gated_delta_rule | 全路径 scalar SetValue/GetValue 参与流水交接（CV-fusion, AIC+AIV 1:2 paired） | 标量写 UB 后被 MTE3/Vector 消费缺 `S_MTE3`/`S_V`；GetValue 读 MTE2 搬入数据缺 `MTE2_S`；偶发 stale/慢一拍 |
| common (attention) | arch22 learnable-sink / FD combine 标量 SetValue 写 UB（shared FIA/FA/PFA/MLA framework，下游 fused_infer_attention_score/flash_attention_score/prompt_flash_attention/*_mla/sparse/quant 变体均受影响） | learnable sink 标量先 SetValue 写 UB 再参与 Vector epilogue 缺 `S_V`；FD combine 标量写 UB 后 CopyOut 缺 `S_MTE3`；首轮失败第二轮过的典型签名 |
| fused_causal_conv1d | BH/BSH metadata GetValue after DataCopyPad | MTE2 搬入 UB → scalar GetValue 读 metadata 缺 `MTE2_S`；GetValue 读到搬入前脏值致 metadata 错位 → conv 滑窗越界/输出错位 |
| lightning_indexer | SetValue(paramBuf) 参与流水交接（需 `S_MTE3` / `MTE3_V`） | paramBuf SetValue 后被 Vector/MTE3 消费缺 `S_V`/`S_MTE3`；arch22 ProcessVec 与 arch35 ProcessTopK 两路 paramBuf 写读都须配对 flag |
| lightning_indexer_v2 | arch22 ProcessVec LD param write (vec1ParamGm) / arch35 ProcessTopK paramBuf | scalar 写 paramBuf/GM 后跨核/跨流水消费缺 `S_MTE3`；GetValue 读 MTE2 搬入的 param 区缺 `MTE2_S` |
| recurrent_gated_delta_rule | both arch Process/ProcessHead loop over B_ and T via GetValue on cuSeqlensGm_/ssmStateIndicesGm_/betaGm_/gamaGm_ | 主循环逐拍 GetValue 读 MTE2 搬入的 cuSeqlens/ssmStateIndices 缺 `MTE2_S`；beta/gama 标量 SetValue 写 UB 参与 Vector 缺 `S_V`；随机/general case 少量错位（构造 case 不复现） |
| ai_infra_recurrent_gated_delta_rule | arch22:340-352 最内层 seq_i 循环：ssmStateIndicesGm_.GetValue(seq_i)(:345, GM 标量读→MTE3 域)、gamaInUb.GetValue(gbOffset)(:347, UB 标量读→V 域)、betaInUb.GetValue(gbOffset)(:348, UB 标量读→V 域) | gama_/beta_ 标量从 UB GetValue 后立即喂 Compute 的 Muls，同 PIPE(V) 一般无跨 PIPE 问题；ssmStateIndicesGm_ GetValue 是 GM 读(MTE3)，offsetDim0 用于 CopyOutState 的 GM 写地址（host side scalar）。shape 风险点：numAcceptedTokens 且 batch 边界时 ssmStateIndices 偏移 seq0+numAcceptedTokens-1(:162) 越界(-1 下溢)，host 只校验 shape 不校验数值（aclnn doc 注明算子不查 ssmStateIndices[i]<BlockNum）；state 写错槽先查 numAcceptedTokens/ssmStateIndices 数值而非本 pattern |
| stem_oam_prep_paged_kv | CopyInKVCache GetValue/SetValue, kScaleCache scalar, vScale scalar | scalar 写 kScaleCache/vScale 后 Vector 消费缺 `S_V`；GetValue 读 CopyInKVCache 搬入数据缺 `MTE2_S`；block-sparse KV cache 预处理路径偶发 stale |
| stem_oam_prep_varlen_q | DecodeTaskId scalar GetValue 读 MTE2 搬入的 cuSeqLensQBuf（varlen de-page + weighted group sum） | scalar GetValue 读 MTE2 搬入的 cuSeqLensQBuf 缺 `MTE2_S`；varlen de-page 偶发读到旧 cuSeqLens 致 task 分配错位 |

### mc2 类（集合通信/通算融合）

| 算子 | 命中分支 file:line | 失效模式 |
| --- | --- | --- |
| allto_all_matmul | 910B 动态量化路径 `allto_all_matmul.h:323-330` QuantPerToken 内 `reduceMaxTensor.GetValue(0)` 后 SetValue quantScale（V_S/S_V 已配对，325-330 是正例） | 新增 scalar 参与流水交接漏 HardEvent 会偶发 stale；本算子为正例 |
| attention_to_ffn | sessionId_/microBatchId_/layerId_ GetValue 读 GM(h:235-239，前置 DataCacheCleanAndInvalid)；statusTensor_.SetValue(h:408,546-547)；ffnStatusTensor_.SetValue(h:413)；ffnFlagTensor_.GetValue(h:434)；每 SetValue 后到 MTE3/DataCopy 前显式 SyncFunc<S_MTE3>(h:436,592)/MTE2_S(h:400-401,433) | SetExpertAndRank(h:409-413) 中 ffnStatusTensor SetValue 后若漏 SyncFunc，异步 ReduceSum 汇总读到未写完 status → 漏通知 FFN rank → 对端 hang |
| distribute_barrier | statusSumOutTensor GetValue(h:336)、finishTensor scalar 写 1.0(h:345)、selfDataStatusTensor GetValue/SetValue(h:195/197/199)；已显式插 SyncFunc<MTE2_V>/<V_S>/<S_V>/<V_MTE3>/<MTE3_S>(h:128-131,329,333,345,351,353,356) | 本算子是 AC-037 正面案例（每处 scalar↔Vector/MTE 交接都覆盖）；负优化风险：新增 flag 读写漏插对应 S_V/V_S/MTE2_S → stale flag → WaitStatus 假命中或 CleanStatus 漏生效 |
| engra_fetch | TRAIN 大量 scalar GetValue 读 GM counter/flag（ReadLocalCounter:547/:664/:726/:839/:902）+ SetValue 写 statusBuf(:559/:464/:978)；每处后接 S_MTE3 或 MTE2_S EngraphFetchTrainSyncFunc(:548/:560/:567 等) 正向闭合 | 漏任一处 → stale read（counter 读旧值致流控误判 timeout，或 flag 慢一拍） |
| ffn_to_attention | statusTensor_(0)=1 由 scalar 写 UB(ffn_to_attention.h:129)，随后 MTE3 DataCopyPad 写进 win GM tokenInfoTable(:238)；Init 写、Process 首 token 用 SyncFunc<S_MTE3>(:231) 建依赖（已正确）；ReadTokenMetaData 中 scalar GetValue 读 GM 索引表(:157-176)，每读前 DataCacheCleanAndInvalid(CACHELINE_OUT) | 若重构把 statusTensor_(0)=1 移进循环或删首 token 的 S_MTE3 → 读未刷新状态位(stale/0) → 对端 tokenInfoTable 错值；ReadTokenMetaData 路径负优化点是不可删 cache invalid |
| inplace_matmul_all_reduce_add_rms_norm | single_n.h:123-129 用 V_S 把 reduce 结果 GetValue 到 scalar，再 S_V 广播 Muls（已正确配对） | scalar pipe 与 V/MTE pipe 不同序列，V_S/S_V HardEvent 必须配对 SetFlag/WaitFlag，否则首轮失败第二轮通过/stale data |
| moe_distribute_combine_setup | arch35.h:238/275-281/368 大量 GlobalTensor.SetValue(写 GM 状态/SQE 字段/piCi) 后紧跟 MTE3/DataCopy 或被对端 poll；arch35.h:282-285 的 S_MTE3/MTE3_MTE2/S_MTE2；base.h:337-348 SendJFSDoorBell/SendJFCDoorBell 用 st_dev 敲 bell 前须有 sqInfo/cqInfo 的 MTE2_S | 去掉 arch35.h:282-285 任一 → piCiU32/sqInfoU8 被下一轮 MTE2 覆盖 → doorbell 值错 → hang；漏 SyncFunc<S_MTE3> 让对端读到半写值（状态未达 0x3f800000 → teardown 永久 poll 超时） |
| moe_distribute_combine_teardown | arch22.h:345-346 expertIds/scales/indexCounts GetValue（MTE2_S 之后）；arch22.h:289 状态轮询 GetValue（V_S 之后）；arch22.h:268-284 gatherTmpTensor.SetValue(0,1) 后 Gather Mask（需 S_V） | 每处都已配 SyncFunc 对应 HardEvent；漏配任一会读旧值/早退/死等 |
| moe_distribute_combine_v2 | A3 MTE LocalWindowCopy(v2.h:1387 dataStateLocalTensor_.SetValue 写 statePos 后 MTE3 DataCopyPad 写 GM)；A2 SingleServerDispatch(a2.h:391 tokenNumTensor SetValue 后 S_MTE3 再 CopyUb2Gm) | statePos 递增的 scalar 写必须在 MTE3 消费前有 S_MTE3 屏障，否则 stale state → 通信死锁或错位；误删这些 SyncFunc 偶发首轮通过/后轮失败 |
| moe_distribute_combine_v3 | ExpertAlltoAllDispatchCopyAdd 写 state flag 用 dataStateLocalTensor_.SetValue(0,statePos)(v2.h:1387) 后须 SyncFunc<S_MTE3>(v2.h:1388) 再 DataCopyPad 到 GM(:1389)；LocalWindowCopy WaitDispatch 用 GetValue 读 state(v2.h:1380 附近) 前 SyncFunc<MTE2_S> | 少一个 HardEvent 即 stale flag/慢一拍/首轮 FAIL 二轮 PASS；调试命中现象=偶发 token 错位或 dispatch 未完成即 combine |
| moe_distribute_dispatch_teardown | gatherTmpTensor.SetValue(0,2)→Gather Mask；statusSumOutTensor.GetValue(0)→sumOfFlag；outLocal.SetValue/GetValue→beginIdx；已用 SyncFunc<MTE2_V/S_V/V_S/MTE3_S> 显式配对(arch35.h:404-411 等) | 改 polling 逻辑或加新 scalar 交接点漏插 SetFlag/WaitFlag → stale data/慢一拍/首轮失败二轮通过；负优化：凭感觉加 PipeBarrier<PIPE_ALL> 不替代精确 HardEvent（flag id 闭合要求见 pattern） |
| moe_distribute_dispatch_v3 | statusTensor_(cntPosIndex)=curExpertCnt(v2.h:1018)、outCountLocal.SetValue(v2.h:1420)、GetValue 读 status(v2.h:1419)；后续 MTE3 写回窗口/读 status；每处 SetValue 后均有 SyncFunc<S_V>/<V_S>/<MTE3_S> 包裹(v2.h:1018-1042) | 调试时删同步或合并 SetValue 与后续 Vector 指令 → 偶发 stale data/慢一拍（首轮失败第二轮通过） |

### moe 类（routing/permutation）

| 算子 | 命中分支 file:line | 失效模式 |
| --- | --- | --- |
| moe_finalize_routing_v2_grad | base.h:224-226 expertIdx_/expandedRowIdx_/scale_=LocalTensor.GetValue(0)（scalar 从 MTE2 搬入的 UB 读）；后续标量参与 offset 计算(srcOffset_=expertIdx_*hidden base.h:228)与 scale 乘；CopyIn 内 GetValue 后 offset 计算同函数内 | 实测 PASS 说明 --cce-auto-sync=on(CMakeLists:19)兜底；负优化风险：手动关 auto-sync → expertIdx 读旧值 |
| moe_gating_top_k | e_k_fullload.h:169-170 indexTensor.SetValue(0,5) 后 GatherMask（已加 V_S/S_V，165-173）；e_k_fullload.h:252-255 topKGroupIndexTensor.GetValue(3/2/1/0) 算 listOffset（已加 V_S/S_V，249-258）；generalized.h:392-395 sortedGroupIndex.GetValue 算 offset（已加 V_S，384-386）；without_group.h:145 maxValue=reduceValueTensor.GetValue(0)（已加 V_S/S_V，142-148） | 改排序/归并逻辑时新增 scalar 读写且漏对应 HardEvent → 偶发 stale data/慢一拍/首轮失败二轮通过 |
| moe_init_routing_v2 | fullload.h:204-231 ComputeExpertTokenCountOrCumsum 逐元素 GetValue/SetValue 写 expertTokensCount 后 DataCopy 写 GM 需 S_MTE3；gather_out.h:115 indicesLocal.GetValue 后散写，前有 SetWaitFlag<MTE2_S>(gather_out.h:90) 防御；A2A3 expert_token_out.h:154-184 scalar 循环 GetValue 后 SetValue；已用 SetWaitFlag<MTE2_S>(common.h:104-110 封装) | 漏 S_MTE3 → expertTokensCount 写回旧值；漏 MTE2_S → indicesLocal GetValue 读 stale |
| moe_token_unpermute_with_routing_map_grad | sortedTwiceIndexGm/Indices.GetValue、probGm.GetValue、routingMap.GetValue（大量 GM scalar）；pad_false/pad_true Process 在 GetValue 后都接 SToMTE2Sync(base.h:123) 或 MTE3ToSSync(:163)；prob_not_none_drop_pad_false.h:163 MTE3ToSSync 在 routingMap DataCopyPad 后、scalar GetValue(isChoose) 前 | 漏 SToMTE2Sync → scalar 读到 stale GM 值致索引错位 |

### nn-matmul / mhc / posembedding 类

| 算子 | 命中分支 file:line | 失效模式 |
| --- | --- | --- |
| transpose_quant_batch_mat_mul | 当前 scaleFactor 经 mxTypePara 打包进 tCubeTiling(asw_tiling.cpp:242-253) 不走 scalar | 规避此 pattern；若后续改动引入 GM scalar SetValue/GetValue 传 tiling 参数(如 scaleFactor)，跨 V/MTE3 流水消费需同步 |
| mhc_sinkhorn | maskBuffer_ 用 Duplicate(maskLocal,...) 写(mhc_sinkhorn.h:459) 后被 VEC 的 LoadAlign(maskAddr) 读；Duplicate 走 VEC pipe 写 UB、LoadAlign 同 VEC 读，同 pipe 一般无碍；rowIndexReg/indexReg 是寄存器内算术不落 UB | 若 maskBuffer_ 被其他 pipe 消费须核验跨 pipe 同步；本算子当前不触发 |
| qkv_rms_norm_rope_cache_with_k_scale | BuildCacheOffsetsFromSlotMapping(vec.h:200-212) 用 scalar slotMapping.GetValue(tokenIdx) 读 UB 内 slotMapping，再 scalar 写 tile.cacheBaseOffset/scaleCacheBaseOffset；slotMapping 是 MTE2 刚搬入的(vec.h:196 CopyPreprocessInputs 内 DataCopy)；已正确放置 SetAndWaitMte2ToSSlotMappingReady(vec.h:163-167, EVT_MTE2_TO_S_SLOT_MAPPING_READY=5) 在 GetValue 前（vec.h:93 在 BuildCacheOffsetsFromSlotMapping 前） | 漏 SetAndWaitMte2ToSSlotMappingReady → GetValue 读到搬入前脏值 → cacheBaseOffset 错 → KV cache 写错槽 |

覆盖：28 个 manifestations——attention 9（含 attention-common 框架，下游 FIA/FA/PFA/MLA/sparse/quant 变体均受影响）、mc2 12、moe 4、nn-matmul 1、mhc 1、posembedding 1。命中分支 file:line 全部来自 v2/manifestations JSON 真值，已逐条标注正例（已正确配对）与负优化风险点（漏配/可被误删的同步）。

## 判据/信号（怎么识别——错误码/现象/精度特征）

精度特征（强信号）：

- **偶发 stale data / 慢一拍 / 首轮失败第二轮通过**：跨流水可见性靠程序顺序假设，task 间残留或流水未排空导致首轮读旧值、第二轮流水已 warm 后过。
- **构造输入或小 shape 通过，随机/general case 出现少量错位**：构造 case 流水深浅固定，恰好踩对拍序；general case 拍序漂移暴露缺 flag。
- **DumpTensor 显示 producer 端值正确，consumer 端读到旧值/0/上一 task 残留**：producer-consumer 分离的典型签名，证明问题在交接不在计算。
- **加普通 `PipeBarrier<PIPE_ALL>` 后仍不稳定**：PipeBarrier flush 不 order，无 HardEvent 可见性契约——这是区分本 pattern 与普通流水未排空的关键。
- **通信类 hang / 永久 poll 超时**：MC2/MoE 对端核读到半写 status/doorbell（状态未达约定值如 0x3f800000），teardown/WaitDispatch 永久轮询——指向 producer 侧缺 `S_MTE3` 或 consumer 侧缺 cache invalid。
- **reduce 标量广播后首轮错、二轮对**：V_S 取回 + S_V 广播未配对，rstd/scale/sum 广播到全 tile 时首轮读到未完成 reduce 的脏值。

排除信号（不是本 pattern）：

- 纯 Vector/MTE 数据路径无 scalar 读写 → AC-028 / AC-005（GM→UB→GM 连续搬运缺 fence）。
- CrossCore collective hang → AC-016（跨核 flag 配对）/ AC-019 / AC-024。
- MTE3 异步写回 UB 复用缺反向依赖（多 task 边界稀疏 mismatch）→ AC-012。
- 同址 UB 先 `Duplicate` 预清零后被 MTE2 覆写 race → AC-049。
- 写回点非 32B 对齐的尾行丢失 → AC-008（blockLen 字节对齐）。
- Div/除零 nan（divisor 是 reduce sum）→ AC vector_div_npu_semantic_matching（先 dump divisor；若 divisor stale 才回 AC-037）。
- shape/越界（如 ssmStateIndices[i]<BlockNum 下溢）→ host 不校验数值，先查输入数值而非同步。

误用信号（修复反推错误）：

- 加 `PipeBarrier` 当万能补丁 → 不建立可见性契约，stale 不消失。
- 把 `InitMask` 循环内 SetValue 改成 GM SetValue 绕过 UB → 退回大量 scalar GM 访问，duration 大幅劣化，且若 SetValue 后紧跟 CopyOut 仍缺 `S_MTE3`，根因未除。
- 手动关 `--cce-auto-sync` 兜底（moe_finalize_routing_v2_grad 类）→ 之前靠 auto-sync 掩盖的 GetValue 读 stale 全部暴露。
- 凭感觉合并 SetValue 与后续 Vector 指令、删"看起来多余"的 SyncFunc → 偶发首轮过/后轮失败。

## 规避（怎么写 kernel 不踩——正向建议）

同步建立顺序（producer 完成后、consumer 之前）：

1. **找出所有 scalar `SetValue/GetValue` 与后续 MTE/Vector/Scalar 消费关系**，按下表配 HardEvent：

   ```cpp
   // Scalar 写 UB → MTE3 写 GM
   SetValue(maskLocal, val);
   AscendC::SetFlag<HardEvent::S_MTE3>(eventID);
   AscendC::WaitFlag<HardEvent::S_MTE3>(eventID);
   DataCopyPad(maskGm[offset], maskLocal, params);

   // Scalar 写 UB → Vector 读取
   SetValue(sinkLocal, sinkVal);
   AscendC::SetFlag<HardEvent::S_V>(eventID);
   AscendC::WaitFlag<HardEvent::S_V>(eventID);
   // Vector 消费 sinkLocal

   // MTE2 搬入 UB → Scalar 读取
   DataCopyPad(metaLocal, metaGm, params);
   AscendC::SetFlag<HardEvent::MTE2_S>(eventID);
   AscendC::WaitFlag<HardEvent::MTE2_S>(eventID);
   auto bh = GetValue(metaLocal[idx]);

   // Vector reduce → Scalar 取回 → 再广播（inplace_matmul_all_reduce_add_rms_norm 范式）
   AscendC::SetFlag<HardEvent::V_S>(eventID);
   AscendC::WaitFlag<HardEvent::V_S>(eventID);
   auto rstd = reduceTensor.GetValue(0);
   AscendC::SetFlag<HardEvent::S_V>(eventID2);
   AscendC::WaitFlag<HardEvent::S_V>(eventID2);
   // Muls 广播 rstd
   ```

2. **循环内 handoff 逐拍闭合**。`InitMask` 类 SetValue↔MTE3 循环，若复用同一 UB slot，每拍 Set/Wait 闭合（或翻倍 event id 区分奇偶拍）；若每拍落不同 slot，可循环外统一一次 Set/Wait，但 event id 与槽位一一对应，不可复用 id。
3. **flag 闭合状态**。同一 event id 的 Set↔Wait 严格配平，函数返回时 flag 不能仍是 SET；tail/early-return 分支执行相同数量的 Set/Wait（与 AC-016 同纪律）。
4. **优先批量 DataCopy/DataCopyPad 替代大量 scalar GM 访问**。若该标量是主 handoff 数据（如 paramBuf、cuSeqLens、expertTokensCount），改为批量搬运 + 明确同步，从根上消除 scalar↔MTE 边界，不留给 SetValue 循环。transpose_quant_batch_mat_mul 把 scaleFactor 打包进 tCubeTiling 即此范式。
5. **通信类跨核/跨卡 scalar 写必须配 cache invalid**。producer 侧 SetValue(GM) 前后建 `S_MTE3`，consumer 侧 GetValue(GM) 前 `DataCacheCleanAndInvalid(CACHELINE_IN/OUT)`（ffn_to_attention/attention_to_ffn 范式）；不可删。
6. **auto-sync 兜底不可作长期依赖**。`--cce-auto-sync=on` 能掩盖部分 GetValue 读 stale（moe_finalize_routing_v2_grad 实测 PASS 即此），但任何手动改同步、关 auto-sync、或新增 scalar 交接点都需重新核验 HardEvent 配对。

验证纪律：

7. **最小失败 case + repeated run 验证确定性**。构造 case 不复现不代表修好，必须 random/general case 多次跑确认 stale 不再偶发。
8. **DumpTensor 双端比对**。producer 端值正确、consumer 端错 → 本 pattern；两端都错 → 计算错（先修计算）。
9. **去掉 PipeBarrier 测试**。若去掉 PipeBarrier 后 stale 立刻出现、加上后稳定 → 说明真正起作用的是排空不是 order，仍缺 HardEvent；正确修复应是去掉 PipeBarrier 加 HardEvent 仍稳定。

边界识别（何时本 pattern 不触发）：

- 标量值同拍内只被 Scalar 自身消费（无 MTE/Vector 跨流水） → 不需 HardEvent。
- 标量写入的 UB 区在 task 间不复用、且 task 边界有 `SyncAll` 兜底 → 跨 task 可见性由 SyncAll 保证，task 内仍需 HardEvent。
- 标量经 tiling 参数打包进 tCubeTiling/tilingData 而非走 GM/UB SetValue（transpose_quant_batch_mat_mul） → 不涉此 pattern。
- 同 pipe 内 Duplicate 写 UB 后同 pipe LoadAlign 读（mhc_sinkhorn maskBuffer_） → 同 pipe 无跨 pipe race，不触发。

## 关联优化技巧（与哪些 techniques/ 技巧相关，互引）

- **techniques/X02-cube-vector-crosscore-handshake**：CrossCore flag 四元组与 ping-pong 双槽。AC-037 是单核内 Scalar↔MTE/Vector 的 HardEvent 同步，X02 是跨核 AIC↔AIV 的 CrossCore flag——两者机制不同但纪律同（flag id 配对、tail 配平、闭合状态），改任一边都要遵守。
- **techniques/X03-multi-buffer-pingpong**：多槽 UB ping-pong。AC-037 规避 §2「循环内每拍落不同 slot 后统一 Set/Wait」即 X03 的多槽范式；slot id 与 event id 一一对应是落地点。
- **techniques/X16-ub-workspace-formulaic-budget-bank-conflict-avoidance**：UB 槽位预算与 bank conflict。AC-037 的 SetValue 循环若每拍落不同 slot，须算 UB 预算与 bank 分布，避免标量写引入 bank conflict。
- **AC-012 multi_task_pipeline_drain**：MTE3 异步写回 UB 复用缺反向依赖。AC-037 是 Scalar→MTE3 正向缺 `S_MTE3`，AC-012 是 MTE3→Vector 反向缺 `MTE3_V`；二者在 attention mask 构建/写回路径常共发，先判方向再配 flag。
- **AC-016 mixed_aic_aiv_coreidx_crosscore_hang**：跨核 flag 配对失配致 hang/507014。AC-037 是核内 Scalar↔MTE/Vector，AC-016 是核间 AIC↔AIV；通信类（MC2/MoE）同 kernel 内可能两维都缺，hang 走 AC-016，stale 走 AC-037。
- **AC-005 gm_forward_fence_sparse_attention**：GM→UB→GM 连续搬运缺 fence。AC-037 的「MTE2 搬入后 scalar GetValue」与 AC-005 的「GM→UB→GM 首 fence」同源，前者是 scalar 读、后者是 MTE3 读，缺的都是 MTE2→consumer 的可见性。
- **AC-049 vector_preclear_mte2_same_ub_race**：同址 UB 先 Duplicate 预清零后被 MTE2 覆写 race。AC-037 的 SetValue 写 UB 与 AC-049 的 Duplicate 写 UB 都是 scalar/Vector 预写后被 MTE2 覆写，race 方向相同，判据看预写是 SetValue（AC-037）还是 Duplicate（AC-049）。
- **AC-008 datacopypad_blocklen_byte_alignment**：DataCopyPad blockLen 字节对齐。AC-037 的「MTE2 搬入后 GetValue」若同时 stale + 尾字节丢失，先按 AC-008 判字节对齐，再按 AC-037 配 `MTE2_S`。
- **vector_div_npu_semantic_matching**：Div by reduce sum。mhc_sinkhorn 类若 Div 结果 nan/全错，先 dump divisor（reduce sum）；若 divisor stale 才回 AC-037，否则按 div 语义排查。
