# gm_forward_fence_sparse_attention（AC-005）

> GM→UB→GM 连续转发路径（attention 类 workspace 中转、lse combine、kvMerge、cube→vec handoff）上，前后两段有数据依赖的搬运之间缺 `MTE2_MTE3` / `MTE3_MTE2` / `FIX_MTE2` fence，导致**首拍错位**：第一次写回的 GM/workspace 全 0、中间结果慢一拍。本质是搬运依赖同步缺失，不是跨核问题、不是搬运方向问题。

## pattern 本质（什么失效、为什么——硬件/算法根因）

AscendC 中 `GM → UB`（MTE2 搬入）与 `UB → GM`（MTE3 写回）是**异步流水操作**，由不同执行单元发起。程序顺序只表达"指令发射顺序"，**不证明前一段结果对后一段已可见**。当 kernel 内存在两段前后明确存在数据依赖的连续搬运，典型形态：

```
DataCopy(ubX, gmSrc, ...)   // MTE2: GM → UB
DataCopy(gmWs, ubX, ...)    // MTE3: UB → GM（workspace 中转）
// 下游阶段再从 gmWs 读
```

若两段之间没有建立 HardEvent 同步，会出现两种竞争：

1. **GM→UB 未完成，UB→GM 就开始读这块 UB**：MTE3 读到的是 UB 旧值 / 上一轮残留 / 零值，写回 GM 的首拍是错的。
2. **UB→GM 未真正写完，下游阶段就把这块 GM/workspace 当可用数据继续消费**：下游读到的首拍慢一拍，表现为"前一行/前一列残留"或"首元素为 0"。

关键判别：**根因不是跨核**。AC-005 全程发生在单核内，是两次有依赖的搬运之间缺少单向 HardEvent。`CrossCoreSetFlag/WaitFlag`、`SyncAll` 都不是它的修复手段；`PipeBarrier<PIPE_ALL>` 也不能稳定覆盖"前一段结果被后一段消费"的定向依赖（它在某些偶然流水排布下碰巧收敛，但不是合同）。

需要补的是单向 HardEvent，对应三类典型搬运交接：

| 数据路径 | 需要的同步 |
| --- | --- |
| `GM→UB` 完成后、`UB→GM` 发起前 | `HardEvent::MTE2_MTE3` |
| `UB→GM` 完成后、下游 MTE2 再读这块 GM 前 | `HardEvent::MTE3_MTE2` |
| 下游消费的是 `Fixpipe` 写出的结果 | `HardEvent::FIX_MTE2` |

attention 类高发，是因为 FA / FIA / PFA / MLA / sparse / quant 变体普遍走 `GM→UB→GM` workspace 中转结构（lse combine、kvMerge、cube→vec handoff、FlashDecode reduce staging、mm1Res pingpong DB），共享同一 attention-common tiling+kernel 框架。mc2 类（MoE token dispatch、跨 rank barrier）则把转发链扩到 GM window↔UB↔GM window，且 scalar/SetValue 介入交接，cache fence（`DataCacheCleanAndInvalid`）成为同源问题的另一面；核型分支错配（AIC 上调 vector reduce）虽非转发依赖，但同样表现为"该走 vector 通道的搬运/计算落到了 cube core"，归入 AC-005 类。

## 跨算子命中点

| 算子 | 类 | 命中分支 file:line | 失效模式 |
| --- | --- | --- | --- |
| common (attention) | attention-common（共享 FIA/FA/PFA/MLA tiling+kernel 框架，被 fused_infer_attention_score / flash_attention_score / prompt_flash_attention / *_mla / sparse / quant 变体复用） | GM→UB→GM 连续转发；arch22 FD lse combine：GM→UB 读 lseMax/Sum → UB→GM 写合并后 lseOut；cache/load-back workspace 中转 | 共享转发路径缺 MTE2_MTE3/MTE3_MTE2，首拍全 0/慢一拍 |
| compressor | attention | arch22 cube→vec workspace handoff `compressor_kernel_perf.h:421-423`（Vec1InputKvGm 复用 mm1 偏移） | GM→UB→GM 等有依赖连续搬运间缺 MTE2_MTE3/MTE3_MTE2/FIX_MTE2 fence 致首拍错位 |
| flash_attention_score | attention | dropMask adapter / atten_mask 转发 | GM→UB→GM 有依赖连续搬运缺同步致首拍错位 |
| flash_attention_score_grad | attention | FAG Pre→Base→Post 三阶段经 workspace 交接（FAG 类共享） | 三阶段 workspace handoff 缺 fence，共享 workspace 首拍读错/慢一拍 |
| fused_infer_attention_score | attention | GM→UB→GM 中间转发路径 | 转发链缺 fence，首拍错位 |
| kv_quant_sparse_flash_attention | attention | V_TEMPLATE 路径 GM→UB→GM 的 kvMerge 转发 | kvMerge 转发缺 fence，首拍错位 |
| lightning_indexer | attention | GM→UB→GM 转发路径 | 缺 MTE2_MTE3/MTE3_MTE2 同步致首拍错位 |
| lightning_indexer_v2 | attention | arch22 mm1Res workspace double-buffer + LD vec1ResGm staging `service_vector.cpp:438`（needCopyWsGm） | mm1Res DB pingpong + LD staging 转发缺 fence |
| mixed_quant_sparse_flash_mla | attention | sparse_attention 同源（GM→UB→GM fence 缺失） | 与 sparse_flash_mla 同源，转发缺 fence |
| prompt_flash_attention | attention | arch22 `bmm1ResGmDb` pingpong DB `x910.h:466`（`mm.IterateAll<false>(bmm1ResGmDb...)`）；VarLen TND workspace 转发 | MTE2_V 与后续消费间 SetFlag/WaitFlag 缺失，首写回 GM 全 0/慢一拍 |
| quant_sparse_flash_mla | attention | sparse/not-sparse KV 路径 GM→UB（cast nd2nz）→GM（`v0ResGm` workspace）经典转发依赖链 `tiling.cpp:660-664`（vectorizeFlag 预计算分支） | 误用/漏 fence 表现为首拍全 0/慢一拍；修复须补 MTE2_MTE3/MTE3_MTE2/FIX_MTE2，不能用 PIPE_ALL 凑 |
| sparse_flash_attention | attention | GM→UB→GM forward-fence 缺失（sparse_flash_attention 命名源 pattern） | 首拍全 0/慢一拍（本 pattern 的命名源算子） |
| sparse_flash_attention_grad | attention | AIC/AIV 全部分支 | GM→UB→GM 连续搬运间缺 MTE2_MTE3/MTE3_MTE2/FIX_MTE2 fence 致首拍错位 |
| sparse_flash_mla | attention（sparse / shared-KV MLA / Flash-Attention-V2 family） | A5 CSA path GM→UB→GM handoff + FlashDecode reduce staging | GM→UB→GM handoff + reduce staging 缺 fence |
| sparse_flash_mla_grad | attention | GM→UB→GM forward-fence | 同 sparse 类 grad 共享转发缺 fence |
| sparse_lightning_indexer_kl_loss_grad | attention | CopyInKv / ProcessVector2 GATHER 路径 `vector.h:538-541`、`:1092-1095` | GM→UB→GM 连续搬运缺 fence，首拍错位 |
| ai_infra_sparse_flash_attention_pioneer | attention / 稀疏注意力（MLA-absorb、sparse KV-cache、FlashDecoding），`ops::AiInfraSparseFlashAttentionPioneer`，omni-attention 类 | V_TEMPLATE 路径 V0 MergeKv 写 GM→cube 读 GM→Fixpipe 写 GM→Vec1 读，多段 GM↔UB 转发（证据直接来自 sparse_flash_attention 2026-05-13） | 共享 workspace 首拍全 0/慢一拍，补 `MTE2_MTE3`/`MTE3_MTE2`/`FIX_MTE2` fence，勿用 `PipeBarrier<PIPE_ALL>` 替代 |
| attention_to_ffn | mc2（MoE 分布式通信，Attention→FFN token dispatch over HCCL windows，纯 AIV vector kernel + Hccl window 跨 rank 写） | `SendTokenToFFNByTokenIdx` `h:440` 典型 GM(x)→UB(xInTensor)→GM（对端 window tokenData）转发；statusTensor 经 scalar `SetValue` 后 `DataCopyPad` 写 tokenInfoTable（UB→GM）；`SyncFunc<HardEvent::MTE2_S/V_S/S_MTE3>` `h:400,411,436,592` 显式补 fence 覆盖每段依赖 | 若误删任一 `SyncFunc` 首拍错位/慢一拍；正向写法即 AC-005 推荐 |
| distribute_barrier_extend | mc2 | 状态位写（windowIn/finishGm）与读跨 rank，依赖 `DataCacheCleanAndInvalid` `:193,201,346`（AC-005 gm_forward_fence 变体：GM 窗口内存跨 rank 读写缺 cache fence） | 为"优化性能"删 InitStatus/CleanStatus cache 刷→对端 rank `WaitStatus` `:336` GetValue 永读不到 1.0→ReduceSum 不达 compareTarget→死循环→timeout（watchdog kill，非 507014）；debug：在 `:336` 插 PRINTF 看 sumOfFlag 是否增长 |
| matmul_all_reduce_add_rms_norm | mc2（MatMul + AllReduce + Add + RmsNorm 融合） | `rms_norm_base.h:66-72` / `reduce_common.h:49-55` 强制 `__CCE_AICORE__==220` 且 `g_coreType==AIV` 才调 `WholeReduceSum`（AC-005 类核型分支错配） | 误把 AIC 也调→cube core 无 vector reduce 单元→挂死或结果错误；本算子 ARN 全在 AIV 故正确 |

覆盖：20 算子（1 共享框架 + 16 attention 变体 + 3 mc2 变体）。前 17 条属 attention 类转发依赖，attention_to_ffn / distribute_barrier_extend 属 mc2 类 GM↔UB↔GM（含跨 rank window）转发/cache fence，matmul_all_reduce_add_rms_norm 是同源核型分支错配（AC-005 类，非纯转发）。file:line 均取自 `_negopt_v2_AC-005.json` manifestations，未补编。

## 判据/信号（怎么识别——错误码/现象/精度特征）

精度特征（强信号）：

- **第一次写回的 GM/workspace 数据全 0**，后续轮次正常——首拍错位的指纹。
- dump 结果不是随机噪声，而是"慢一拍""首元素为 0""前一行/前一列残留"的**系统性错位**。
- 单独看源数据（GM 输入）正确，经过 `GM→UB→GM` 两段连续搬运后才出现错位——错位是转发链引入的，不是上游算的。
- attention 类 lse combine / reduce staging 路径：lseOut 首拍为 0 或 softmaxMax/Sum 慢一拍。
- `DumpTensor` 观察到共享 workspace 首拍读错，与中间结果"慢一拍"并存。

排除信号（不是本 pattern）：

- 错误发生在 tail 块 / 非对齐 shape / mask 边界 → 通常不是本 pattern 第一嫌疑（先查对齐、mask 边界）。
- 源数据在第一段搬运前就错了 → 先回上游索引/布局/数学逻辑。
- 两段操作之间**没有数据依赖**，只是顺序相邻 → 不适用。
- 表现为 kernel hang / 等 flag 超时 → 跨核 flag 配对问题（AC-016 类），不是缺 fence。
- 稀疏 mismatch 集中在 `validRows*sizeof(dtype)` 非 32B 对齐的写回点 → AC-008（blockLen 字节对齐）。
- GM→UB 后立刻由 **Vector 指令**消费（相反搬运方向，UB 不再写回 GM）→ AC-028（MTE2_V 合同），不是 AC-005。

误用信号（修复方向错误）：

- 用 `PipeBarrier<PIPE_ALL>()` 当通用修复凑过去 → 不能稳定覆盖定向依赖，换 shape/换 task 数会复发。
- 用跨核 `CrossCoreSetFlag/WaitFlag` 或 `SyncAll` 修 → 对单核搬运依赖无效。
- 把 sparse 与 not-sparse KV 路径只补一边 → 另一路径仍首拍错位（quant_sparse_flash_mla 两路径都走 GM→UB→GM）。

## 规避（怎么写 kernel 不踩——正向建议）

### 定位与补 fence

1. 先找出前后**有数据依赖**（后段消费前段结果）的两段搬运，不要只看"谁读谁写"，要确认后段是否真的消费了前段的结果。无依赖只是顺序相邻的，不补 fence。
2. 对 `GM→UB→GM` 转发路径，在 `GM→UB` 完成后、发起 `UB→GM` 前补 `SetFlag/WaitFlag<HardEvent::MTE2_MTE3>()`。
3. 在 `UB→GM` 完成后、下游阶段再读这块 GM 前，补 `SetFlag/WaitFlag<HardEvent::MTE3_MTE2>()`。
4. 若下游消费的是 `Fixpipe` 写出的结果（cube→vec 经 L0A/L0B/L0C→L1→UB 路径），在继续消费前补 `SetFlag/WaitFlag<HardEvent::FIX_MTE2>()`。
5. event id 取 `GetTPipePtr()->FetchEventID(HardEvent::XXX)`，不要写死、不要写 `AscendC::GetTPipePtr()` 全限定形（避免与 namespace 冲突）。

### 不要这样修

6. **不要只用 `PipeBarrier<PIPE_ALL>()` 代替定向 HardEvent**：它不能稳定覆盖"前一段结果被后一段消费"的依赖。
7. **不要用跨核 flag / SyncAll 修单核搬运依赖**：跨核同步对单核内 MTE2/MTE3 顺序无作用。
8. 出现修复回退（错位反而更严重）必须撤销，重新做 producer/consumer 边界定位——方向错时 fence 会放大竞争。

### 结构性规避

9. 能用 `TQue`（`AllocTensor→DataCopy→EnQue→DeQue→Compute→Free`）走队列协议的，优先用队列，由 TQue 生命周期强制 MTE2↔V/MTE3 排序，不靠手补 fence。
10. attention 类共享转发路径（lse combine、kvMerge、cube→vec handoff）改一处须全变体回归——common 框架改了不等于各变体都安全（quant_sparse_flash_mla 的 sparse/not-sparse 两路径要分别验证）。
11. 复验时优先验**第一次写回结果**与**第一次消费者读数**是否恢复正常——首拍错位的指纹一旦消失，通常即修复。

### debug 顺序

12. `DumpTensor` 在转发链中段（UB 写回前、GM 读后）取点，区分是 MTE2 段错（GM→UB 未完成）还是 MTE3 段错（UB→GM 未完成或被下游抢读）；producer dump 正确而 consumer 读旧值/零值，是本 pattern 的典型证据。

## 关联优化技巧（与哪些 techniques/ 技巧相关，互引）

- **AC-028 gm_to_ub_tbuf_mte2_v_event**：相反消费方向的姊妹 pattern。AC-028 是 GM→UB 后**立即被 V 指令消费**（UB 不再写回 GM），需要 `MTE2_V`；AC-005 是 GM→UB→**GM 转发**（UB 还要写回 GM 供下游），需要 `MTE2_MTE3`/`MTE3_MTE2`。排查时按"UB 是否还要写回 GM"分流。
- **AC-012 multi_task_pipeline_drain**：MTE3 异步写回期间**复用 UB/TBuf** 的反向依赖（`MTE3_V`）。AC-012 关注"UB 写回 GM 后 UB 被下一轮复用"，AC-005 关注"两次搬运之间下游可见性"。多 task 边界 + 转发链常叠加。
- **AC-049 vector_preclear_mte2_same_ub_race**：同址 UB 先 PIPE_V 预清零、后 MTE2 覆写的 writer race。AC-049 是同址 V→MTE2 写竞争，AC-005 是连续搬运的定向依赖缺失，症状相近（都表现为部分收敛/首拍异常）、根因不同，是高频误判对。
- **AC-037 scalar_setvalue_cross_pipeline_sync**：scalar `SetValue/GetValue` 参与 MTE/V 交接时缺 `S_MTE3`/`S_V`/`MTE2_S`。AC-005 是纯 MTE 链（MTE2/MTE3），AC-037 是 scalar 介入的链，混用时分别补。
- **AC-016 mixed_aic_aiv_crosscore_hang**：跨核 hang 类，与 AC-005 在 sparse_attention_grad 类共发（一个跨核 flag 配对错挂死、一个单核转发缺 fence 首拍错位），但根因不同、修复手段互不替代。
- **techniques/ attention 流水技巧**（pipeline.md / cube-vector handshake 类）：attention 类 `GM→UB→GM` workspace 中转、lse combine、FlashDecode reduce staging 是本 pattern 的高发结构，设计转发链时即应规划 fence，不要事后补。
