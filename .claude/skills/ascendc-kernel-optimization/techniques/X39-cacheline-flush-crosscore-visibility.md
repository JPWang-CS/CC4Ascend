# Cache line 显式刷 (DataCacheCleanAndInvalid) / 跨核跨 rank 可见性 fence（X39）

## 本质

### 硬件为什么需要
Ascend AI Core 的 L1/L2 cache 在 A2A3(Ascend031) 与 A5(Ascend035) 上模型不同（权威源 `AscendC_platform/*.ini`）：

| SoC | ini | l1_size | l2_size | cache 模型 |
|---|---|---|---|---|
| A2A3(910B) | Ascend031.ini:37 | 65536 (64KB) | 4194304 (4MB) | L2 全片共享，跨核天然有一致性缓冲 |
| A5(950) | Ascend035.ini:37/21 | 0 | 0 | L1/L2 私有化模型，跨核/跨 rank 写后**不自动可见** |

A5 把 L1/L2 收敛进每核私有域（ini 字段全 0 是因为 A5 的 L1/L2 走统一内存视图而非传统分立 SRAM 计数）。直接后果：核 A 在 GM 写一个标量，数据可能滞留核 A 的 cache line，核 B（或对端 rank 的核）重读同一 GM 地址会读到**旧 cache 行 / 复用脏值**。`DataCacheCleanAndInvalid<T, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>` 就是显式把单个 cache line 刷出（clean+invalidate），强制数据落 GM 并让本地 cache 行失效，使读方下一次读必须从 GM 重新加载最新值。

三类读方触发需要 fence：
1. **跨 rank 读**（HcclWindow 远端写后对端 rank 读）——`distribute_barrier` 的 status flag、`ffn_to_attention` 的 token 元数据。
2. **跨核读**（同卡其他核 atomic-add 读 core0 预清 GM）——`ffn_worker_batching` sort 多核 rsvdCnt。
3. **跨 producer 读**（HCCL/aicpu/host 在算子之外改写 GM）——`ffn_to_attention` 的 actualTokenNum 与索引表。

### 数学/算法原理
本簇不是数值计算优化，而是**分布式同步原语的正确性保障**。其"算法"是 cache 一致性协议下的可见性契约：

```
写方:  GM[addr] = value
       DataCacheCleanAndInvalid<T, SINGLE_CACHE_LINE, CACHELINE_OUT|CACHELINE_ALL>(GM[addr])  // 落 GM + 失效
       (可选) SyncAll  // 全核栅栏，等所有写方刷完
读方:  DataCacheCleanAndInvalid<..., CACHELINE_OUT|CACHELINE_ALL>(GM[addr])  // 强制重读 GM
       v = GM[addr]   // 拿到最新值
```

`CACHELINE_OUT`（写后刷出，clean+writeback）用于写侧让数据落 GM；`CACHELINE_ALL`（读前失效，invalidate）用于读侧丢弃可能 stale 的本地 cache 行。`SINGLE_CACHE_LINE` 指令只刷一个 cache line（A5 cache line 通常 64B / 32B 对齐区），比全核 `PipeBarrier<PIPE_ALL>` 精确、便宜。

### 为什么有效（深挖）
1. **保证跨核/跨 rank 数据可见性，而非靠"自然时序"**。朴素假设"写完下一拍读就读得到"在私有 cache 模型下不成立。显式刷把可见性从概率变成确定性契约。`distribute_barrier` 的窗口 status 区（`windowIn`/`finishGm`）跨 rank 写读，少刷一次对端 rank 的 `WaitStatus` ReduceSum 永不达 target → 死等 → watchdog timeout。
2. **cache line 一次性刷新比逐字节高效**。`SINGLE_CACHE_LINE` 是单指令刷一个对齐行（覆盖多个 int32/int64 标量），比逐元素 `SetValue` 后 `PipeBarrier` 全清更精确、更省 cycle。状态位区通常按 32B(`UB_ALIGN`) 排布，一个 cache line 正好覆盖多个 rank 的 flag。
3. **修复多核 atomic-add 的脏基 bug**。`ffn_worker_batching` 多核 sort 的 core0 在 `InitGlobalMemory` 清零 rsvdCnt 后，若清零值滞留 core0 cache，`SyncAll` 放行后其他核 atomic-add 到该 GM 会累加到**复用脏值**（上一轮连跑残留），导致 actual_token_num 偶发变负/减半（高频非确定）。arch35 多核路径补 `DataCacheCleanAndInvalid<CACHELINE_ALL>` 后才正确（`ffn_wb_sort_multi_core_arch35.h:406-407`），A2 路径（`ffn_wb_sort_multi_core.h:377-385`）漏这步是已知 bug。
4. **跨 producer 强制重读**。`ffn_to_attention` 读 actualTokenNum 与每 token 的索引值前各刷一次 cache line。HCCL/aicpu/host 可能在算子执行前改写这些 GM 区，若读方走 cache 命中会读到上一轮算子残留的脏 cache 行。每读一个标量刷一次是必需的正确性保障，非可选优化。

## 跨算子呈现

| 算子 | 类 | arch | 呈现/变体 | 触发条件 | file:line |
|---|---|---|---|---|---|
| distribute_barrier_extend | mc2 (全卡同步屏障, 复用 distribute_barrier kernel) | A2A3/A5 | 写 status flag 前/后刷 cache line (CACHELINE_OUT) | InitStatus 读 `dataState_` 前 + 翻转写后；CleanStatus 写 `finishGm` 后 | `op_kernel/distribute_barrier.h:193` 读前刷、`:201` 翻转写后刷（InitStatus）；`:346-347` 写 finishGm 后刷（CleanStatus） |
| distribute_barrier_extend | mc2 | A2A3/A5 | flag 区 32B 对齐排布 + 每 cache line 覆盖多 rank flag | 状态区按 `UB_ALIGN=32B` (`distribute_barrier.h:37`) 排布，rank flag 间隔 `STATE_OFFSET=512B`(`:38`)、win 双区 `WIN_STATE_OFFSET=512KB`(`:42`) | `op_kernel/distribute_barrier.h:37-43` 常量定义；`:194` 索引 `aivId_*UB_ALIGN` 落 cache line |
| distribute_barrier_extend | mc2 | A2A3/A5 | 超时轮询 TimeOutTest 读 finishGm 标量 | aivId_==0 核轮询 `finishTensor` ReduceSum 到 targetNum | `op_kernel/distribute_barrier.h:125-149` TimeOutTest 循环（读 finishGm，依赖 CleanStatus 已刷） |
| distribute_barrier_extend | mc2 | A2A3/A5 | host blockDim/aivNum 契约 + BATCH_MODE 全核同启 | numBlocks=CalcTschBlockDim(aivNum,0,aivNum)、SetScheduleMode(1) BATCH_MODE | `op_host/op_tiling/distribute_barrier_tiling.cpp:275` numBlocks、`:277` SetScheduleMode(1)、`:279` 写回 aivNum |
| ffn_to_attention | mc2 (集合通信 AllToAll 类, FFN→Attention 跨卡 token 分发, HcclWindow 远端写非 compute kernel) | A2A3/A5 | 读 actualTokenNum(INT64) 标量前强刷 (CACHELINE_OUT) | Init 读 actualTokenNum 前，防 HCCL/aicpu/host 改写后读脏 cache | `op_kernel/ffn_to_attention.h:123` DataCacheCleanAndInvalid<int64_t,...CACHELINE_OUT>(actualTokenNumGMTensor_)、`:124` GetValue(0) |
| ffn_to_attention | mc2 (同上) | A2A3/A5 | 读每 token 的索引值(INT32) 前逐标量刷 cache line | ReadTokenMetaData 读 sessionIds/microBatchIds/tokenIds/expertOffsets 与 attnRankTable 前，每个 GM 标量读前各刷一次 | `op_kernel/ffn_to_attention.h:155-156` sessionIds、`:161-162` attnRankTable(isInputRankTable)、`:167-168` microBatchIds、`:171` tokenIds、`:174-175` expertOffsets |
| ffn_to_attention | mc2 (同上) | A2A3/A5 | status 位 scalar 写 UB 后 MTE3 DataCopyPad 进 win GM + 首 token S_MTE3 同步 | tokenCnt==0 首 token 建依赖，避免读到未刷新状态位 | `op_kernel/ffn_to_attention.h:129` statusTensor_(0)=1（UB scalar 写）、`:230-232` 首 token SyncFunc<S_MTE3>、`:238` DataCopyPad 写 tokenInfoTable |
| ffn_worker_batching | ffn (sort MultiCore.Init core0 清 rsvdCnt/groupListTmp) | A5(arch35) | core0 InitGlobalMemory 后追加 DataCacheCleanAndInvalid flush (CACHELINE_ALL) | arch35 多核 + core0 清 GM 后其他核 atomic-add 读该 GM 的场景 | `op_kernel/arch35/ffn_wb_sort_multi_core_arch35.h:396` InitGlobalMemory(rsvdCntGm)、`:400` InitGlobalMemory(groupListTmpGm)、`:406-407` DataCacheCleanAndInvalid<CACHELINE_ALL>(rsvdCntGm)、`:409` SyncAll |
| ffn_worker_batching | ffn (sort MultiCore.Init, A2 baseline 漏 flush = 已知 bug) | A2A3(arch22) | core0 InitGlobalMemory 后**无** cache flush → 多核 atomic-add 脏基 | A2 sort 多核路径（baseline 缺失，与 arch35 对照） | `op_kernel/ffn_wb_sort_multi_core.h:378` InitGlobalMemory(rsvdCntGm)、`:382` InitGlobalMemory(groupListTmpGm)、`:383` SetWaitFlag<MTE3_MTE2>、`:385` SyncAll —— **无 DataCacheCleanAndInvalid** |
| ffn_worker_batching | ffn (sort OneCore CopyOut 写 rsvdCnt 后刷) | A2A3/A5 | 单核路径写 rsvdCnt 后 DataCacheCleanAndInvalid (CACHELINE_ALL) | 单核 CopyOut 写计数后刷出，供后续算子读 | `op_kernel/ffn_wb_sort_one_core.h:146-147` SetValue+DataCacheCleanAndInvalid(rsvdCntGm)；`:175-177` needCoreNum==0 兜底清零+刷 |
| ffn_worker_batching | ffn (scan_sort OneCore 同模式) | A2A3/A5 | scan_sort 单核写 rsvdCnt 后刷 | scan_sort CopyOut 后刷 rsvdCnt | `op_kernel/ffn_wb_scan_sort_one_core.h:176` DataCacheCleanAndInvalid(rsvdCntGm)、`:200`（同文件兜底刷） |
| ffn_worker_batching | ffn (ValidGatherIdxLengthCompute 跨算子公共函数) | A2A3/A5 | 读 workSpace[0] 前 + 写 actualTokenNum 后双刷 (CACHELINE_ALL) | 求有效 gather 长度，workspace 跨阶段传递 | `op_kernel/ffn_wb_common.h:328-329` 读 workSpace.GetValue(0) 前刷、`:333-335` core0 写 actualTokenNum 后刷 |
| ffn_worker_batching | ffn (sort_mrgsort/sort_mrgsort_out 多核归并计数) | A2A3/A5 | 写 gmActualSortNum 计数后刷 (CACHELINE_ALL) | 多核归并排序每路写实际计数供下游读 | `op_kernel/ffn_wb_sort_mrgsort.h:202`、`op_kernel/ffn_wb_sort_mrgsort_out.h:223` DataCacheCleanAndInvalid(gmActualSortNum_[...]) |
| ffn_worker_batching | ffn (scan_get_valid_experts/scan_token_info) | A2A3/A5 | 读 validExperts/tokenInfo 标量前刷 (CACHELINE_ALL) | scan 阶段跨 producer 读 GM 标量 | `op_kernel/ffn_wb_scan_get_valid_experts.h:217`、`op_kernel/ffn_wb_scan_token_info.h:126` DataCacheCleanAndInvalid |

共 3 算子 / 3 manifestations（distribute_barrier_extend、ffn_to_attention、ffn_worker_batching；ffn_worker_batching 内部多文件多调用点是同一 manifestation 的展开）。

## shape 驱动选择（阈值+为什么）

本簇不是 shape 驱动而是**拓扑/执行模型驱动**。决策阈值如下：

- **arch35 多核 + core0 预清 GM + 其他核 atomic-add 读 → 必刷**。`ffn_wb_sort_multi_core_arch35.h:395-407` 仅 core0 清 rsvdCnt，其他核在 SyncAll 后 CopyOutValidCount 做 `SetAtomicAdd + DataCopy(rsvdCntGm,...)`（`:360-361`）。若 core0 清零滞留 cache，其他核 atomic-add 到脏基。这是 arch35 独有（A2 baseline `ffn_wb_sort_multi_core.h:377-385` 漏这步 = bug）。
- **GM 标量被算子外 producer 改写 → 每读必刷**。`ffn_to_attention.h:123`（actualTokenNum，HCCL/aicpu 写）、`:155-176`（每 token 5 个索引标量，逐个刷）。无 shape 阈值，跨 producer 读恒刷。
- **跨 rank 写 win 区 status flag → 写后必刷 + 读前必刷**。`distribute_barrier.h:193/201`（InitStatus 双刷）、`:346`（CleanStatus 写 finishGm 后刷）。flag 区 32B 对齐排布让一个 cache line 覆盖多个 flag。
- **单核路径写 GM 计数 → 写后刷**。`ffn_wb_sort_one_core.h:147` 写 rsvdCnt 后刷。单核无跨核问题但防后续算子读脏 cache。
- **过度刷 → 性能下降**。每条 `DataCacheCleanAndInvalid` 是一条 cache 指令 cycle 成本。在极小负载/无跨核场景下重复刷是浪费，但本簇所有调用点都是正确性必需，不可省。

## 实现变体对比

### CACHELINE_OUT vs CACHELINE_ALL（DcciDst 语义）
| 维度 | CACHELINE_OUT | CACHELINE_ALL |
|---|---|---|
| 语义 | 写后刷出（clean+writeback 到 GM），让读方可见 | 读前失效（invalidate 本地 cache 行），强制重读 GM |
| 用途 | 写侧：写完要让别人看到的场景 | 读侧：怕读到 stale cache 的场景 |
| 本簇用法 | distribute_barrier/ffn_to_attention 的跨 rank 写后刷 | ffn_worker_batching 全部用 CACHELINE_ALL（既有写后刷也有读前刷，统一用 ALL） |
| 备注 | API 签名 `DataCacheCleanAndInvalid<T, CacheLine, DcciDst>`（`kernel_operator_cache_intf.h:42-43`），CACHELINE_ALL 在写侧等价 OUT+INV |

### A2A3(arch22) vs A5(arch35)
| 维度 | A2A3 (Ascend910B) | A5 (Ascend950) |
|---|---|---|
| L2 cache | 4MB 共享（Ascend031.ini:22 l2_size=4194304），跨核天然有缓冲 | l2_size=0（Ascend035.ini:21），私有化模型，跨核必刷 |
| distribute_barrier | 共享 kernel `distribute_barrier.h`，A2A3 与 A5 都调同一段 DataCacheCleanAndInvalid | 同左 |
| ffn_worker_batching sort 多核 | `ffn_wb_sort_multi_core.h:377-385` core0 清 GM 后**无** cache flush = 已知 bug（actual_token_num 高频非确定） | `ffn_wb_sort_multi_core_arch35.h:406-407` core0 清 GM 后**有** DataCacheCleanAndInvalid<CACHELINE_ALL> = 修复 |
| ffn_to_attention | 同 kernel，cache flush 行为一致（跨 producer 读必需） | 同左 |

### 算子间对比
| 变体 | distribute_barrier_extend | ffn_to_attention | ffn_worker_batching |
|---|---|---|---|
| fence 触发源 | 跨 rank（HcclWindow 状态区读写） | 跨 producer（HCCL/aicpu/host 改 GM）+ 跨 rank win 写 | 跨核（core0 清 GM + 其他核 atomic-add） |
| DcciDst | CACHELINE_OUT（写侧刷出） | CACHELINE_OUT（读侧强失效，语义等同读前 invalidate） | CACHELINE_ALL（读写统一） |
| 调用密度 | 每核 InitStatus 2 次 + CleanStatus 1 次 = 低频 | 每 token 5 标量 + actualTokenNum 1 次 = 高频（随 tokenNum 线性） | core0 Init 1 次 + CopyOut 每次 1 次 = 中频 |
| 正确性 vs 性能 | 正确性必需，不可省（省则 WaitStatus 死等） | 正确性必需，非可选优化（省则读脏 cache 错值） | 正确性必需（省则 atomic-add 脏基） |

## 收益

- **跨 rank 可见性从概率变契约**：distribute_barrier 的 status flag、ffn_to_attention 的 token 元数据跨 rank/producer 读写，刷后对端读到的值确定性 = 1。
- **修复高频非确定性 bug**：ffn_worker_batching 多核 atomic-add 脏基导致 actual_token_num 偶发变负/减半，arch35 补 flush 后根除（注释明确见 `ffn_wb_sort_multi_core_arch35.h:402-405`）。
- **比 PipeBarrier<PIPE_ALL> 精确**：SINGLE_CACHE_LINE 只刷一个对齐行，不全核全 pipe 阻塞，cycle 成本低。
- **无性能收益（正确性类）**：本簇是正确性 fence 不是 perf 优化。删它不加速、只引入静默错误。

## 负优化条件

本簇所有调用点都是正确性必需，**删除/省略即负优化**：

1. **删 distribute_barrier 的 InitStatus/CleanStatus cache 刷** → 对端 rank WaitStatus 永读不到 1.0 → ReduceSum 不达 compareTarget → 死循环 → watchdog timeout（非 507014，是 host 侧超时 kill）。
2. **删 ffn_to_attention 的 actualTokenNum/索引 cache 刷** → 读到上轮算子残留脏 cache → token 元数据错值 → win 区写到错误 offset → 下游 attention 取错 token（静默精度错或越界）。
3. **删 ffn_worker_batching arch35 多核 Init cache flush**（即把 arch35 改回 A2 baseline 的无 flush）→ core0 清零滞留 cache → 其他核 atomic-add 脏基 → actual_token_num 高频非确定（A2 已知 bug 在 arch35 被修复，删等于回退 bug）。
4. **为"优化性能"合并/减少 cache 指令**：如把 ffn_to_attention 每 token 5 标量刷合并成一次（假设地址连续）→ 标量地址不保证同一 cache line → 漏刷 → 读脏。
5. **过度刷（非本簇调用点的冗余刷）**：在无跨核/跨 producer 场景重复刷是纯浪费 cycle，但本簇代码无此情况。

## debug 失效模式（related_negopt）

### AC-005 变体: gm_forward_fence（distribute_barrier_extend）
状态位写（windowIn/finishGm）与读跨 rank，依赖 `DataCacheCleanAndInvalid`（`distribute_barrier.h:193/201/346`）。

- **负优化表现**：若为"优化性能"删 InitStatus/CleanStatus 的 cache 刷，对端 rank `WaitStatus`（`:336` GetValue）永读不到 1.0，ReduceSum 不增 → 死循环 → watchdog timeout（非 507014）。
- **debug 入口**：在 `WaitStatus`（`:336` `sumOfFlag = statusSumOutTensor.GetValue(0)`）插 PRINTF，看 `sumOfFlag` 是否随时间增长。不增长 → 查写侧 cache fence 是否被删。
- **相关 negopt**：JSON `related_negopt` 第 2 条（AC-005 gm_forward_fence 变体）。

### AC-016: mixed_aic_aiv_crosscore_hang（distribute_barrier_extend）
本算子 `Process` 末尾 `SyncAll<true>`（`distribute_barrier.h:382`）是全核强屏障，且 `SetScheduleMode(1)` BATCH_MODE（`distribute_barrier_tiling.cpp:277`）强制全核同启。

- **负优化表现**：若 host blockDim 与 kernel 内 aivNum_（来自 TilingData.aivNum）不一致，或部分核早退（TimeOutTest 超时 assert `:138` 触发后其余核仍在 WaitStatus 轮询），SyncAll 永不满足 → 507014 hang。`numBlocks=CalcTschBlockDim(aivNum,0,aivNum)`（`:275`）。
- **debug 顺序**：先核 blockDim==aivNum_、再查是否有核跳过 SyncAll（本算子 Process 全核都到 `:382` 无早退分支，相对安全）、最后查超时阈值是否过小导致误 assert。
- **相关 negopt**：JSON `related_negopt` 第 1 条（AC-016）。

### 窗口内存复用 race（distribute_barrier_extend）
README:93 明示可连续调用，靠 `dataState_` 0/1 翻转（`:196-200`）+ `WIN_STATE_OFFSET` 512KB（`:42`）双区隔离。

- **负优化表现**：若误把 `dataState_` 固定为 0 或把 `WIN_STATE_OFFSET` 改小，连续两次 barrier 第二次 SetStatus 会覆盖第一次未消费完的状态 → WaitStatus 提前满足（假同步）或死等。
- **debug**：连续调用场景下查 `GeWindowAddr`（`:156/159`）的 `dataState_` 是否每次翻转。
- **相关 negopt**：JSON `related_negopt` 第 3 条。

### 超时 assert 误触（distribute_barrier_extend）
TimeOutTest `:137-139` PipeBarrier<PIPE_ALL> + assert(duration<timeOut_)。

- **负优化/误判**：timeOut 单位 us（`CYCLES_PER_US=50` `:44` 换算 cycle），A5 建议 5000000us（README:84）。若误配过小（如 5000）→ 误判超时 assert 退出 → 其余核 SyncAll 失配 → hang。
- **debug**：查 `timeOut_` 值（`:261` GetValue）与 `CYCLES_PER_US` 换算，确认 A5 用 us、A2A3 单位可能不同。
- **相关 negopt**：JSON `related_negopt` 第 4 条。

### ffn_to_attention 跨 negopt 命中（cache invalid 不可删）
- **AC-037**：`statusTensor_(0)=1` 由 scalar 写 UB（`ffn_to_attention.h:129`）随后 MTE3 写 win GM tokenInfoTable（`:238`），首 token `SyncFunc<S_MTE3>`（`:231`）建依赖——已正确处理。负优化：若删首 token 的 S_MTE3 或 ReadTokenMetaData 的 cache invalid，会读到未刷新状态位/索引表脏值。
- **AC-008**：DataCopyPad 写 tokenInfoTable blockLen=4B（`:198`），非 32B 截断，正确。负优化：若误把 blockLen 当 32B 块数算（4/32=0）会写 0 字节。
- **AC-036**：blockLen 全用字节单位（`:198/199`），负优化风险是把 status 写 blockLen 当 32B 块或 H*sizeof 当块数。
- **AC-038**：`SyncFunc<S_MTE3>`（首 token `:230-232`）已外提到循环外，不在长 inner loop 反复 Fetch——正确规避。
- **AC-028**：statusTensor_ 走 TBuf 写后被 MTE3（非 Vector）读，需 S_MTE3 非 MTE2_V，本算子不直接命中。
- **相关 negopt**：JSON `related_negopt` 第 5-9 条。

### ffn_worker_batching 脏数据族（与本 cache flush 同根因）
- **UB AllocTensor 脏数据复用**：aclnn 长 batch 连跑 UB/workspace 不初始化，残留脏值污染 GatherMask 计数/排序尾块。修法：VBSCopyIn 整块 Duplicate 预置 sentinel（MIN_FP32/0）再 DataCopyPad 覆盖。trace `ffn_wb_scan_sort_multi_core_arch35.h:104-106/156-157`。
- **32B 粒度 atomic-add 脏字节累加**：CopyOutValidCount（`ffn_wb_sort_multi_core_arch35.h:348-364`）DataCopy(rsvdCntGm, outLocal, CNT_BLK_ELEM=8) 把 8 个 int32 一起 atomic-add，outLocal 先 Duplicate<int32>(0,8) 整块清零再 SetValue[0]。
- **token_info 重复消费**：RECV 扫描消费 expertIds 后不回写清零会下次 poll 重消（`ffn_wb_scan_sort_multi_core_arch35.h:127-138` VBSCopyInAndClear）。
- **相关 negopt**：JSON `related_negopt` 第 10-13 条。

## 硬件约束（ini 真值）

| 约束 | A2A3(910B) | A5(950) | 源 |
|---|---|---|---|
| l1_size | 65536 (64KB) | 0（私有化模型） | Ascend031.ini:37 / Ascend035.ini:37 |
| l2_size | 4194304 (4MB, 共享) | 0（私有化模型） | Ascend031.ini:22 / Ascend035.ini:21 |
| cache line 对齐 | 32B(UB_ALIGN) / cache line 粒度 | 32B(UB_ALIGN) / cache line 粒度 | distribute_barrier.h:37 UB_ALIGN=32；ffn_to_attention.h:37 同 |
| aivNum（blockDim） | host `GetCoreNumAiv` + `CalcTschBlockDim` | 同左 | distribute_barrier_tiling.cpp:272/275 |
| 调度模式 | SetScheduleMode(1) BATCH_MODE 全核同启 | 同左 | distribute_barrier_tiling.cpp:277 |
| 超时单位 | us（CYCLES_PER_US=50 换算 cycle） | us（README:84 建议 5000000us） | distribute_barrier.h:44、README:84 |
| DataCacheCleanAndInvalid API | 模板 `<T, CacheLine entireType, DcciDst dcciDst>`，Global/LocalTensor 双重载 | 同左 | `kernel_operator_cache_intf.h:42-46` |
| CacheLine 取值 | SINGLE_CACHE_LINE（单行）/ FULL_CACHE_LINE（全核） | 同左 | （AscendC 内部枚举，本簇全用 SINGLE_CACHE_LINE） |
| DcciDst 取值 | CACHELINE_OUT（写后刷出）/ CACHELINE_ALL（读写通用失效） | 同左 | （AscendC 内部枚举；matmul_client.h:134 示范 CACHELINE_OUT 用法） |

**关键差异**：A2A3 有 4MB 共享 L2，跨核写读有缓冲但仍需刷（distribute_barrier 同 kernel 跨代共用，故 A2A3 也刷）；A5 L2 私有化，跨核必刷，ffn_worker_batching 多核 atomic-add 脏基 bug 在 A5（arch35）暴露并修复，A2 baseline 仍漏。
