# FetchEventID 内层循环复用（AC-038）

核内 event 是有限的状态机，`SetFlag/WaitFlag` 的 HardEvent 类型与 event id 必须严格配对闭合。把 `FetchEventID` 挪进 K/tile/row 等内层循环反复获取、或同一 id 跨不同业务语义复用，触发 WAIT-on-UNSET / 状态残留 → kernel hang / 507014 / 300s timeout。

本篇是跨算子专篇（覆盖 attention 类），与各算子类目录内（如 `attention/neg-optimization.md`）的同 pattern 条目同源不重复，此处补齐共性根因、判据与正向写法。

## pattern 本质（什么失效、为什么——硬件/算法根因）

### event 是状态机不是计数器

核内同步 flag 是 `UNSET → SET → WAIT consumes → UNSET` 的状态机，不是无状态计数器。`FetchEventID` 只是从一个很小的可用 id 池里取号，本身不维护语义。正确同步依赖四元组 `(HardEvent 类型, event id, Set 顺序, Wait 顺序)` 全程一致，且函数 entry/exit 状态闭合。

四种典型状态污染：

1. **WAIT on UNSET**：长内层循环每轮 `FetchEventID`，池子小易取到已被某分支遗留 SET 但本路径期望 UNSET 的 id；或同一 id 上一轮 SET 后该分支 early-return 没消费，下轮 Wait 命中残留 SET 误通过、再下一轮 WAIT on UNSET 永挂。
2. **SET 未被 WAIT 消费**：tail / inactive-core / early-return 分支跳过了消费者 WaitFlag，残留 SET 进入下一个 task / 下一个算子，污染整条 launch。
3. **HardEvent 类型不一致**：`SetFlag<HardEvent::A_B>(id)` 与 `WaitFlag<HardEvent::A_B>(id)` 模板参数必须完全一致；两个看似同 id 的 flag 若类型不同，实际不是同一个同步对象，配对永远不上钩。
4. **同 id 跨语义复用**：同一 event id 在 K loop 不同阶段（fill / compute / drain）反复赋义，长序列/大 Nv 下累积延迟使前后语义交叠。

### 为什么内层循环是高发结构

K tile loop、SInner loop、hTile loop、rowInner loop 这类**频次随 shape 放大**的循环，每轮一次 `SetFlag/WaitFlag` 在小 shape 下 event 表勉强闭合（残留 SET 还来不及与下一轮 Wait 错配），大 shape / 长序列 / 大 Nv 下累积的状态污染才暴露成 timeout/hang。故本 pattern 强信号是"小 shape PASS、shape 放大后 hang"。

### FetchEventID 池约束

`FetchEventID` 的可用池很小（数十量级），且 AllocEventID/FreeEventID 是 kernel 级资源。在长 inner loop 内持续 Fetch 而不 Free，池耗尽或取到已被预留 id 的概率随循环次数上升。正确范式是 **kernel 始末 AllocEventID 一次预置全 flag、FreeEventID 一次收尾**，循环内只用固定常量 id 取模轮转。

## 跨算子命中点

| 算子 | 类 | 命中分支 file:line | 失效模式 |
|---|---|---|---|
| bsa_select_block_mask | attention | `bsa_radix_topk_service.h:550,598` 等大量 V_S/MTE2_S FetchEventID | 长 topk 内层循环反复 Fetch，池耗尽 / 同 id 复用残留 → timeout |
| chunk_gated_delta_rule | attention（chunked linear-attention / gated delta rule；CV-fusion，AIC+AIV 1:2 paired） | stage1 InverseAIV 求逆内层循环；stage2/3 CrossCore flag 循环 | tile/cId loop 内反复 Fetch 复用，长序列/大 Nv 易 timeout/hang |
| compressor | attention | arch22 `compressor_kernel_perf.h:457-482` / arch35 `compressor_kernel.h:438-464`；cube `block_perf.h:178-211` | 核内 Set/Wait/HardEvent 类型必须配对闭合，early-return/tail/inactive-core 分支漏维护 event table 即残留 |
| flash_attention_score_grad | attention | FAG AIV 后处理内层 s1/s2 tile loop | 内层 tile loop 多次 Set/Wait 用 FetchEventID 动态分配，event id 复用或状态残留 → timeout/507014 |
| fused_causal_conv1d | attention | BH/BSH Compute 内 SetFlag/WaitFlag | 内层循环同步 Fetch event id 复用残留 |
| indexer_quant_cache | attention（KV-cache in-place dynamic quantization + scatter） | `multi_row.h:81-83`、`multi_row_mx_fp4.h:83-85` rowInner 内层每轮 FetchEventID(HardEvent::S_MTE3) 做 Scalar-read-slot → MTE3-CopyIn 同步 | 长 rowInner 持续 Fetch 可能 id 复用/残留；本算子 Set/Wait 配对完整且类型一致(S_MTE3)状态闭合，但 rowFactor 调大或加 early-return 须保持每轮闭合；`multi_row_mx_fp8.h` 刻意移除此内层同步(优化1+3)规避性能/状态风险 |
| kv_quant_sparse_flash_attention | attention（1C2V，aicIdx/aivIdx 双核 id） | CrossCore flag event id | 跨核 flag event id 在内层循环复用残留 |
| lightning_indexer | attention | lightning_indexer 全程核内同步 | 长内层循环 FetchEventID / event id 复用残留 |
| lightning_indexer_v2 | attention | arch22 ProcessBaseBlock service_cube 5-buffer event dance（KEY_MTE1_MTE2 ×3 / QUERY ×2 / M_MTE1 ×2） | 多 buffer event 编舞在内层循环 Fetch 易复用残留 |
| masked_causal_conv1d | attention | `masked_causal_conv1d.h:477` Process | FetchEventID 放内层循环致 event id 复用/残留，timeout/hang |
| masked_causal_conv1d_backward | attention | `masked_causal_conv1d_backward.h:212` SetWaitFlag<S_MTE2> hTile 内层循环；`:466` V_MTE3 hTile 外层 | hTile 内层循环 event id 复用/状态残留 → hang；内层 vs 外层混用致闭合错位 |
| prompt_flash_attention | attention | arch22 PromptFlashAttentionBase multiSmaxsInnerLoopTimes 内层 | PFA 内层 SInner loop 反复 AllocTensor/SetFlag/WaitFlag，event id 内层 fetch 易复用残留，须放外层 wrap |
| quant_compressor | attention（cube 路径 L1/L0/L0C 手动多缓冲） | `block_cube_full_load.h:95-112` X_EVENT0..1/W_EVENT0..3/L0AB_EVENT0..1/L0C_EVENT0..3；`block_cube.h:172-209` AllocEventID/FreeEventID | 每轮内层循环须严格配对且按 bufId%N 轮转；L0C 4 份 buf 对应 4 个独立 EVENT_ID，l0cBufId 复合索引 `mL0/M_L0_BASE*2 + nL0/N_L0_BASE + coffId`；挪进内层循环或漏 tail buf 的 Set→Wait 致 MTE1_M/M_FIX 永等；AllocEventID/FreeEventID 在 kernel 始末预置/收尾全 flag 是正确范式 |
| quant_lightning_indexer | attention | arch22 cube:579-595 / arch35 cube:476-491 AllocEventID 一次预置全 flag；vec:227-239 基于 FetchEventID 的 SetWaitFlag helper | 长 inner loop 内反复 FetchEventID 或同一 id 跨语义复用致 WAIT-on-UNSET/状态残留 hang；本算子 vec 用固定 EVENT_ID 常量 + AllocEventID 预置规避了 loop 内 Fetch，符合推荐的固定分配法（正向范例） |
| sparse_flash_mla_grad | attention | sparse_flash_mla_grad 全程同步 | fetch_eventid_inner_loop_wrap |
| stem_oam_prep_paged_kv | attention | EventMsg in inner loop + ComputTotalStemBlockIndex | 内层循环 EventMsg event id 复用残留 |
| stem_oam_prep_varlen_q | attention（Stem OAM block-sparse attention Q-side preprocessing，varlen de-page + weighted group sum） | `Pipe.AllocEventID<MTE2_S>` 两个 event 全局固定 | AllocEventID 放内层循环致 id 复用/残留；本算子 event 全局固定（正向写法） |
| ai_infra_sparse_flash_attention_pioneer | attention（稀疏 MLA-absorb / sparse KV-cache / FlashDecoding；ns `ops::AiInfraSparseFlashAttentionPioneer`） | `service_cube_mla.h:178-188` 6 个 L1 eventId + 2 个 L0AB eventId；`kernel_mla.h:1240/1248` vec AllocEventID/FreeEventID | PreloadPipeline 每轮重复用固定 eventId，状态不闭合（Mmad 未消费完又 SetFlag）→ WAIT on UNSET hang |
| ai_infra_recurrent_gated_delta_rule | attention（线性注意力 / Recurrent RNN 门控 Delta 规则；与 recurrent_gated_delta_rule 同族） | `arch22:194` CopyInQKV hasGamaK_ 路径 FetchEventID 一次，`:195-196` Set+Wait 立即闭合；CopyInQKV 在 head_i/batch 双层循环（Process `:155/:150`）内被调 | 频次=Nv*B 累积 FetchEventID；当前每次立即 Set+Wait 闭合、HardEvent 类型固定(V_MTE2)未触发 WAIT-on-UNSET；开 hasGamaK_+大 Nv 调试 hang 时查 event id 池耗尽 |
| allto_all_all_gather_batch_mat_mul | mc2（AllToAll+AllGather+BatchMatMul 集合通信+计算融合） | `shard_c.h:865-873` TransposeBeforeBMMShardC / `shard_h.h:761-769` ShardH / `:988-992` TransposeAfterBMM 内 while(curDataOffset<endDataOffset) 循环每轮 GetTPipePtr()->FetchEventID(MTE3_MTE2/MTE2_MTE3/MTE2_V/V_MTE3) | loop 次数随 tileCnt×tileLen 增长；长 inner loop 反复 Fetch 易 event id 复用/状态残留→timeout；小 shape 过、大 shape hang 时优先查 event table；负优化：把 FetchEventID 提到循环外固定分配可能改变 overlap 语义需谨慎 |
| engram_fetch | mc2 | DEFAULT `engrave_fetch_arch35.h:374-385` relayQue TQueBind 双缓冲 tile 循环；TRAIN `engrave_fetch_train_arch35.h:1063-1090` ping-pong event 对 LocalCopySlice tileIdx 循环 | 两处都在内层 tile 循环用 Set/WaitFlag，event id 复用残留 |
| engram_fetch_grad | mc2 | arch35.h:350-353 Init 一次 FetchEventID(ppEvtMte2ToMte3_[2]/ppEvtMte3ToMte2_[2])；`:255-264` LocalCopySlice while 循环内 bufIdx%2 轮转；`:27-32` EngramFetchGradSyncFunc 同 event 自同步 helper；`:976/979/981` 5 处 SyncAll<true>；`:591` numRecv==0 早返回 | 全程固定 eventId（符合 AC-038 正向范式）；block 计数=numBlocks（非 MIX 故无 AC-016 ×GetSubBlockNum 坑）；shape 放大 hang → 先核固定 eventId 是否被误挪进内层循环 Fetch → 再核 SyncAll 是否每分支都走到 |
| engram_fetch_wait | mc2 | `arch35.h:88` 分支 B（totalBlocks<numRanks_）for 循环内 Drain | Hcomm::Drain 内部实现闭源/未 trace，若用 FetchEventID/Set/Wait 且循环复用 event id，长 numRanks（最多 1024）下可能 event 池耗尽或状态污染 hang；列为 untraced 风险点，大 rankSize 训练 drain hang 优先怀疑此 |
| ffn_to_attention | mc2（集合通信 AllToAll 类，FFN→Attention 跨卡 token 分发，本质 HcclWindow 远端写非 compute kernel） | `mc2_kernel_utils.h:22-27` SyncFunc<S_MTE3> = FetchEventID+SetFlag+WaitFlag；`ffn_to_attention.h:230-232` 仅 tokenCnt==0 调一次；`:237` PipeBarrier<PIPE_MTE3> 每 token 调 | 已外提到循环外（首 token），正确规避 AC-038；负优化风险：移进 for 循环每 token Fetch 一次，Y 大时 event 池耗尽/状态污染 hang；PipeBarrier<PIPE_MTE3> 是同 pipe 序化不占 event id，安全 |
| inplace_matmul_all_reduce_add_rms_norm | mc2（matmul-allreduce + add + rmsnorm fusion） | single_n ProcessFp16 内 FetchEventID 多次(MTE2_V/V_MTE2/V_MTE3/MTE3_V/V_S/S_V) | event id 池小，长循环内重复 Fetch 或同 id 未消费干净复用→WAIT on UNSET/SET 未消费；single_n 单次 Process 不在长循环内安全，改造多行循环须注意 |
| matmul_all_reduce_add_rms_norm | mc2（MatMul + AllReduce + Add + RmsNorm fusion） | `add_rms_norm.h:189-196` Compute / `split_d.h:247-253` / multi_n.h / single_n.h 的 V_S/S_V/V_MTE2/MTE3_V event 每次 reduce 都 FetchEventID+Set+Wait | 单行 reduce 必要（rstd 是 scalar）；误移到 SubProcess 循环外破坏 rstd 时序，反之 MergeN/MultiN 多行批里仍每行取 scalar 退化为串行 |
| moe_distribute_combine_setup | MC2（MoE AlltoAllV dispatch/combine setup 四件套中的 combine-setup） | arch35 用硬 st_dev/SyncFunc<HardEvent> 非 FetchEventID（arch35.h 全程无 FetchEventID）；`arch22.h:34-39` SyncFunc<event> 模板内部 FetchEventID | arch35 规避 event id 复用坑；arch22 SyncFunc 若在 Dispatch/Communication 多层 expert/rank 循环内被反复调用需注意；负优化：塞进 ep 循环最内层触发 event id 池耗尽 |
| moe_distribute_combine_teardown | MC2（HCCl window-based AllToAll combine teardown） | `arch22.h:34/38` SyncFunc<HardEvent> 内部 FetchEventID+Set+Wait；`:344-362` per k 调 MTE3_V/MTE2_V 在 K 内层循环 + token 外层循环 | early-continue/return 不闭合 Set/Wait 导致后续 token hang；当前每轮 Set/Wait 成对闭合 |
| moe_distribute_combine_v2 | MC2（AllToAllV 通信类） | `a2.h:348-371` GetRankTokenNumAndDataCopy2WindowOut 在 expert/token 双层循环反复 Set/WaitFlag<MTE3_MTE2> EVENT_ID0/1 并 eventId^=1；`:370-371` 函数末尾双 WaitFlag<MTE3_MTE2>(EVENT_ID0/1) | 循环次数大时 event 状态机不闭合(SET 未被 WAIT 消费)→timeout/507014/hang；末尾双 WaitFlag 是必须的状态收尾，删除即 hang |
| moe_finalize_routing_v2 | moe | `fp_db.h:283-379` K 内循环用固定 EVENT_ID0-3 反复 Set/Wait；`optimized.h:277` FpCuthK2Optimized PrepareData GetTPipePtr()->FetchEventID(HardEvent::MTE2_S) | membase DB 路径状态机闭合依赖每轮 V_S→S_MTE2→MTE2_V 完整消费；rowIdx 大或 K 循环深，event 池小易残留；timeout/507014 优先建 event table 验闭合 |
| moe_init_routing | moe | `gather_out.h:141` MoeGatherOut::CopyOut 每行循环内 GetTPipePtr()->FetchEventID(HardEvent::S_MTE3)+Set/Wait；`small_activate_row.h:146/147` S_MTE2 在 colsLoop 内 FetchEventID；`src_to_dst_op.h:114` MoeSrcToDstOp CopyOut 同 | currentLoopRows / cols 大时 event id 池耗尽→timeout/507014；大 K/大 cols shape 易 hang |
| moe_token_unpermute_with_routing_map_grad | moe（routing/permutation 反向梯度算子） | `prob_not_none_drop_pad_false.h:65-69` 8 个 hardcoded event id(0-7) 管理 4 类 buffer ping-pong；`:346-353` Process 末尾 WaitFlag 全部 8 个收尾；`:234` permuteTokenId<0 early continue | 固定 id 非 Fetch 缓解；负优化风险：改 hiddenLoop 嵌套层而忘同步每个 early continue 的 event 状态→污染；末尾 8 个 WaitFlag 必须闭合否则跨 task 残留致 hang |
| dual_level_quant_batch_matmul | nn-matmul（二级量化 mxfp4 GEMM，CV-fusion 1C2V） | `cube_compute.h:75-79` 静态 constexpr EVENT_MTE1_MTE2_ID=2/SCALE=4/M_MTE1_ID=3；`vec_compute.h:84-88` V_MTE2_X1=3/X2=0/MTE3_V=0；`:257-276` SetMte1ToMte2 按 kGmOffset%level1ScaleKL1Size==0；`vec_compute.h:194-199` SetVToMte2ForX1 按 level0ScaleKUbSize 边界 | flag id 均静态 constexpr 在 K loop 内按 %level 条件 Set/Wait，无 FetchEventID 动态分配故不触发；改 K loop 边界时须保证条件 Set/Wait 数量配对（正向规避范例） |
| quant_batch_matmul_v3 | nn-matmul（量化批量矩阵乘 + dequant epilogue） | `pertoken_opt.h:423-424` SetFlag/WaitFlag MTE2_V EVENT_ID5 在循环内 | entry/exit 状态须闭合；A2A3 SetFlag/WaitFlag epilogue |
| mhc_pre_sinkhorn_backward | mhc（Manifold-constrained Hyper-Connections 融合反向算子，Sinkhorn 变换梯度） | `one_stage.h:358-390` ComputeGradXVector 多 flag(MTE3_V/V_MTE3/V_MTE2/MTE3_MTE2) 在 n_ 内层循环 ping-pong；`deterministic.h:834` SinkhornGradAndExpGrad 内 eventIdVMte2 局部 Fetch；`mhc_pre_grad_kernel.h:277/1075` V_MTE3 AllocEventID/ReleaseEventID | eventIdVToMTE3XCast 固定 Alloc 一次 Process 末 Release；deterministic 路局部 Fetch；改 tile 切分或加 early return 漏 Release/event 未消费→timeout/507014，小 shape 过大 shape hang |
| mhc_sinkhorn | mhc（Sinkhorn-Knopp 双随机矩阵投影；A5 Regbase/MicroAPI 纯 Vector） | `mhc_sinkhorn.h:483-485/503-504/506-508/526-527` 多处 SetFlag/WaitFlag<MTE3_V>；Process 外层 loopIdx 与内层 iter 循环(`:505-527`)均 FetchEventID(HardEvent::MTE3_V) | iter 循环每轮重新 FetchEventID+Set+Wait 同 MTE3_V 类型；OUT_FLAG=0 时这些 fence 仍在(out_flag=0 无 MTE3 落盘，fence 成无意义 Set/Wait→若 event 状态机未闭合可能 WAIT on UNSET)；timeout/小 shape 过大 shape hang 先建 event table 确认 OUT_FLAG=false 分支的 MTE3_V fence 是否多余 |
| rope_with_sin_cos_cache | posembedding | `fp32.h:325-329` GetCosSinCache 在 Compute 的 per-token 循环内被调；`base.h:121-134` 每次 FetchEventID 做 VToMTE2Sync/MTE2ToVSync | loopN 大时 event id 反复获取，潜在状态残留/hang 风险；arch35 改 PipeBarrier<PIPE_ALL> 部分规避；当前未报告 hang 但属适用面 |
| ai_infra_matmul | omni-matmul（dense matmul；ops-nn omni-ops AiInfraOps::，对应 ops-transformer GemmV3 系移植物，A2A3=ascend910b / A3=ascend910_93） | `base_kernel.h:206-209`（A2A3 arch）Process 双 tile 循环内 SetFlag/WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID7) | 固定 EVENT_ID7 在 realRound 内层循环，状态须闭合 |

覆盖：38 个算子（attention 19 / mc2 10 / moe 3 / nn-matmul 2 / mhc 2 / posembedding 1 / omni-matmul 1）。file:line 均取自 `_negopt_v2_AC-038.json` manifestations，未补编。

## 判据/信号（怎么识别——错误码/现象/精度特征）

强信号：

- **错误码 507014** / NPU 侧报 AIV 超时 / cross-core barrier mismatch。
- **现象：accuracy 运行阶段长时间无输出 / 被 watchdog kill（300s timeout）**。build 完成、Python 入口能 import，卡在 kernel 实际执行。
- **shape 放大后才 hang**：小 shape / 小 loop 次数 PASS，长序列 / 大 Nv / 多 K tile 出现 timeout。这是"内层循环 FetchEventID"的最强特征——频次随 shape 放大才暴露状态污染。mc2 类的频次随 **rankSize / numRanks（最多 1024）/ tileCnt×tileLen** 放大，moe 类随 **expert loop / currentLoopRows / cols** 放大，posembedding 随 **per-token loopN** 放大。
- **静态看 Set/Wait 数量大致平衡，运行仍卡住**。状态机闭合不能靠数量配平判断，须逐分支核对 entry/exit 状态。
- **改动 unrelated 数学代码后 hang 位置变化**：实际是 event 状态污染被不同执行路径触发，不是改动的代码本身有 bug。
- **drain/通信阶段 hang**：mc2 `engram_fetch_wait` 类大 rankSize 训练 drain 阶段 hang（Hcomm::Drain 闭源），优先怀疑 drain 循环内 event id 池耗尽。

排除信号（不是本 pattern）：

- 命令能返回、只是精度 mismatch → 优先 precision pipeline stale-read（AC-012 类）。
- 卡在 build / Python import → 非 kernel 运行阶段，不优先套本 pattern。
- 使用 CrossCoreSetFlag/CrossCoreWaitFlag 的 AIC/AIV collective hang → 优先读 AC-016（crosscore cluster / coreIdx 折算 / SyncAll 栅栏），本 pattern 仅限**核内** event。
- 纯 AIC / 纯 AIV 无核内 SetFlag/WaitFlag 的不适用。

误用信号（修复反推错误）：

- 把宽泛 `PipeBarrier<PIPE_ALL>` 当通用修复贴在循环边界 → 不消除 event id 复用根源，长 shape 仍 hang。须先建 event table 定位是哪条 Set/Wait 复用了同一 id，再决定固定分配 / 移出循环 / pingpong 隔离。

## 规避（怎么写 kernel 不踩——正向建议）

### event table 先行

1. 改任何核内 flag 同步前，先建 event table：event id、HardEvent 类型、分配位置、每个函数内 Set/Wait 顺序、entry/exit 状态。状态闭合不能靠数量配平，须逐分支核对。
2. `SetFlag<HardEvent::A_B>(id)` 与 `WaitFlag<HardEvent::A_B>(id)` 模板参数必须完全一致，HardEvent 类型不同的同 id 不是同一同步对象。

### 固定分配优先于循环内 Fetch

3. **禁止在长内层循环中持续 FetchEventID**。能固定分配就固定分配：用固定 EVENT_ID 常量 + `bufIter % N` 取模轮转。正向范例：`quant_lightning_indexer` arch22 cube:579-595 / arch35 cube:476-491（固定 EVENT_ID 常量 + AllocEventID 一次预置全 flag）；`dense_lightning_indexer_softmax_lse` service_cube.h:44-54（固定 EVENT_ID2/3/5 + idx%NUM，注释明示禁止内层循环 FetchEventID）；`stem_oam_prep_varlen_q`（`Pipe.AllocEventID<MTE2_S>` 两个 event 全局固定）；`engram_fetch_grad` arch35.h:350-353（Init 一次 FetchEventID，循环内 bufIdx%2 轮转）；`dual_level_quant_batch_matmul` cube_compute.h:75-79 / vec_compute.h:84-88（静态 constexpr EVENT_ID，K loop 内按 %level 边界条件 Set/Wait 无动态 Fetch）；`moe_token_unpermute_with_routing_map_grad` prob_not_none_drop_pad_false.h:65-69（8 个 hardcoded id 管理乒乓）。
4. **kernel 始末预置/收尾**：`AllocEventID` 在 kernel 入口一次预置所有 flag，`FreeEventID` 在 kernel 末尾一次收尾，循环内只用常量 id 取模。正向范例：`quant_compressor` `block_cube.h:172-209`；`ai_infra_sparse_flash_attention_pioneer` kernel_mla.h:1240/1248（vec AllocEventID/FreeEventID 配对）。
5. 能把同步移出循环就移出。`prompt_flash_attention` SInner loop 的 AllocTensor/SetFlag/WaitFlag 应 wrap 到外层，不在内层 fetch event id。`ffn_to_attention` 把 SyncFunc<S_MTE3> 外提到首 token（ffn_to_attention.h:230-232，Y 大时 event 池不耗尽）是正向范例。
6. mc2 通信类优先用硬 st_dev / 同 pipe 序化替代 FetchEventID。正向范例：`moe_distribute_combine_setup` arch35.h 全程用硬 st_dev/SyncFunc<HardEvent> 无 FetchEventID；`ffn_to_attention` PipeBarrier<PIPE_MTE3>（同 pipe 序化不占 event id，安全）。但 AC-038 提示：把 FetchEventID 外提固定分配可能改变 overlap 语义需谨慎（allto_all_all_gather_batch_mat_mul）。

### 多 buffer 用独立 id + 复合索引

7. 多 buffer ping-pong 每份 buf 用独立 EVENT_ID，按 `bufId % N` 轮转，不要让两份 buf 复用同一 id。正向范例：`quant_compressor` `block_cube_full_load.h:95-112`（X_EVENT0..1 / W_EVENT0..3 / L0AB_EVENT0..1 / L0C_EVENT0..3 全独立，L0C 4 份 buf 对应 4 个独立 EVENT_ID，l0cBufId 复合索引 `mL0/M_L0_BASE*2 + nL0/N_L0_BASE + coffId`）；`moe_distribute_combine_v2` a2.h:348-371（EVENT_ID0/1 双缓冲 + eventId^=1 轮转，末尾双 WaitFlag 收尾）。

### 同 id 不跨语义复用

8. 同一 event id 不要跨不同业务语义（fill / compute / drain）复用；必须复用时确保上一语义已 WAIT 消费干净再赋新义。

### tail / early-return / inactive-core 全分支闭合

9. 每个 early return、tail 分支、inactive core 分支都要维护**相同数量**的 Set/Wait，状态闭合与主路径一致。tail 跳过生产者 Set 而消费者仍 Wait、或 early-return 漏 Free 残留 SET 污染下一个 task，是经典死锁。
10. `indexer_quant_cache` 类 rowInner 内层 Fetch 的写法（`multi_row.h:81-83` / `multi_row_mx_fp4.h:83-85`）：当前 Set/Wait 配对完整且 HardEvent 类型一致(S_MTE3)状态闭合可放行，但调大 rowFactor 或新增 early-return 分支时必须逐分支核对每轮闭合；更稳的做法参照 `multi_row_mx_fp8.h` 刻意移除内层同步从结构上规避。

### 结构性规避优于事后补 flag

11. 用 ping-pong / 多 slot TBuf 把生产与消费 buffer 物理隔离，使 event 频次天然下降，结构上规避比事后补 flag 更稳（与 AC-012 同理）。
12. 修复后重跑触发长序列 / 大 Nv / 多 K tile / `rowFactor` 放大 / `tasksPerCore > 1` / mc2 大 rankSize（最多 1024）/ moe 大 expert+cols 的 shape 完成全量 correctness，不能只验小 shape。

### debug 顺序

13. 卡死定位顺序：先确认卡死阶段（只有 accuracy kernel 运行阶段才优先套本 pattern）→ 核对是否纯核内 flag（CrossCore 的转 AC-016）→ 建 event table 逐分支核对 entry/exit 状态 → 找内层循环内的 FetchEventID / 同 id 复用点 → 改固定分配 + 移出循环 → tail/early-return 补闭合 → 重跑放大 shape。

## 关联优化技巧（与哪些 techniques/ 技巧相关，互引）

- **techniques/X03-multi-buffer-pingpong.md**：本 pattern 的最高频命中结构。ping-pong 依赖固定 event-id 取模轮转，把 FetchEventID 挪进内层循环或同 id 跨语义复用即触发。X03 §"AC-038 FetchEventID 内层循环复用"给出 dense_lightning_indexer_softmax_lse / quant_compressor 的正向规避范式，本篇与之互为正反参照。
- **techniques/X06-l1-matrix-residency-reuse.md**：L1 驻留的内层复用循环天然 event 频繁，是 AC-038 的高发结构。X06 §指出 quant_lightning_indexer arch22 cube:579-595 用固定 EVENT_ID 常量 + AllocEventID 一次预置规避，与本篇判据一致。
- **AC-016 mixed_aic_aiv_coreidx_crosscore_hang**：跨核 flag 配对问题表现为 hang/timeout，与本 pattern 症状重叠。区分关键：AC-016 是 **CrossCore** flag（mode 0x2 per-AICore / SyncAll 栅栏 / coreIdx 折算），AC-038 是**核内** event（SetFlag/WaitFlag/FetchEventID）。排查时先分核内还是跨核，核内才套本 pattern。
- **AC-012 multi_task_pipeline_drain**：MTE3 异步写回期复用 UB/TBuf 的反向依赖缺失，表现为稀疏精度 mismatch 而非 hang；与本 pattern 都涉及"内层循环/多边界 buffer ownership"，但 AC-012 是 buffer 反向依赖（MTE3_V），AC-038 是 event 状态机，根因不同。事后补 `PipeBarrier<PIPE_ALL>` 对二者都不治本。
- **techniques/X21-multi-slot-task-level-pingpong-runinfos-rolling.md**：多槽 task 级 ping-pong，flag id 固定分配 + 轮转的正面范式，与本 pattern 推荐的固定分配法同源。
- **ascendc-debug/fetch_eventid_inner_loop_wrap.md**：本 pattern 的 debug 原始正源（候选状态、修复清单、不适用场景），本篇为其跨算子工程化展开。
