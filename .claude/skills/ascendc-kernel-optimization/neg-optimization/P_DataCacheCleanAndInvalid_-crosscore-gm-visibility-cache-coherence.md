# DataCacheCleanAndInvalid 跨核 GM 可见性（cache coherence）（P_DataCacheCleanAndInvalid_）

> 跨核 / 跨 producer 共享 GM 标量（counter / flag / 计数 / displacement）读写的"可见性硬契约"。A5（Ascend035）L1/L2 私有化，核 A 写 GM 后数据滞留核 A 的 cache line，核 B 同地址重读拿到 stale 旧值。`DataCacheCleanAndInvalid<T, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT|CACHELINE_ALL>` 显式 clean+invalidate 单个 cache line 强制数据落 GM 并令本地 cache 行失效，把跨核可见性从概率变成确定。漏刷（写侧）或漏失效（读侧）→ 读方流控计数错乱 / 漏处理 tile / busy-loop / 假超时或死锁。本文件覆盖 2 个真实算子的全部命中形态，与 X39（cacheline-flush 正向技巧簇，讲"什么时候要刷、刷哪里、CACHELINE_OUT vs ALL 怎么选"）互补：X39 是"怎么用对"，本文件是"漏用 / 误删 / 错向怎么挂、怎么分诊"。

## pattern 本质（根因）

`DataCacheCleanAndInvalid` 是 AscendC 提供的**单 cache line 显式维护指令**，签名 `DataCacheCleanAndInvalid<T, CacheLine LINE, DcciDst DST>(GlobalTensor)`（A5 `kernel_operator_cache_intf.h:42-43`）。两个模板参数决定语义：

- **`CacheLine::SINGLE_CACHE_LINE`**：只刷一个对齐 cache line（A5 通常 64B/32B 区），不全核全 pipe 阻塞，比 `PipeBarrier<PIPE_ALL>` 精确、便宜。
- **`DcciDst`**：
  - `CACHELINE_OUT`（clean+writeback）：写侧用，把本地 cache 行的脏值落 GM，让读方可见。
  - `CACHELINE_ALL`（invalidate）：读侧用，丢弃本地可能 stale 的 cache 行，强制下一次读从 GM 重新加载。写侧用 ALL 等价 OUT+INV。

**硬件为什么需要**（权威源 `AscendC_platform/*.ini`）：A2A3（Ascend031.ini:37 l2_size=4194304）L2 全片共享，跨核天然有缓冲；A5（Ascend035.ini:21 l2_size=0）L1/L2 私有化，跨核写后**不自动可见**。朴素假设"核 A 写完下一拍核 B 读就读得到"在 A5 私有 cache 模型下不成立。

**负优化 / 失效根因有三层**：

1. **写侧漏刷（CACHELINE_OUT 缺失）**：写方 `GM[addr] = value` 或 SetValue 后直接 SyncAll / 继续下游，未调 `DataCacheCleanAndInvalid<CACHELINE_OUT>` 把脏 cache 行落 GM。读方 SyncAll 放行后从 GM 读，拿到的仍是写方 cache 滞留前的旧值（上一轮残留 / 初始零 / 半更新）。`engram_fetch` 的 counter / sSlot / rSlot / sdispl / rdispl、`matmul_all_reduce_add_rms_norm` 的 rcvCnt 全属此列。
2. **读侧漏失效（CACHELINE_ALL 缺失）**：读方 SyncAll 后直接 `GM.GetValue(0)`，未先 invalidate 本地 cache 行。若该核先前读过同地址（如循环轮询场景），cache 命中返回**本核上一拍的旧值**而非对端刚写入的新值。`add_rms_norm_kernel.h:68-69` 的 SyncAll 后读侧二次 `DataCacheCleanAndInvalid` 即是堵这个洞——写侧 block0 刷一次（`:64-65`），SyncAll 后读侧（含 block0 自己）再刷一次（`:68-69`），双刷才闭合。
3. **错向 / 错 DcciDst**：写侧误用 `CACHELINE_ALL`（只失效不 writeback，脏值未落 GM 就被丢弃 → 读方读 GM 仍是旧值）、或读侧误用 `CACHELINE_OUT`（本核 cache 没该地址的脏值，clean 无意义，stale 仍在）。两类都"调了 DataCacheCleanAndInvalid"但语义失效，编译不报错、运行静默错。

**与跨核 flag（CrossCoreSetFlag）的边界**：CrossCore flag 解决"通知对端可以消费"的时序，`DataCacheCleanAndInvalid` 解决"被消费的数据对端真的看得到"。二者正交：有 flag 无 cache flush → flag 到了数据没到（读 stale）；有 cache flush 无 flag → 数据落了 GM 但对端不知道何时该读（轮询或时序冒险）。`engram_fetch` 用 status flag（`WaitAllStatusFlags` 轮询 `:419`）+ 每 slot 读前 DCCI（`:429`）双重保障。

## 跨算子命中点（算子|类|命中分支 file:line|失效模式）

| 算子 | 类 | 命中分支 file:line | 失效模式 |
|---|---|---|---|
| engram_fetch | mc2（多 rank token gather，A5 arch35 train 贯穿 CountAndScatter / GatherAndSort 全阶段） | `op_kernel/arch35/engram_fetch_train_arch35.h:429`（`WaitAllStatusFlags` 轮询 statusWinBase 各 rank slot，读 flagVal 前 DCCI `<int32_t,...,CACHELINE_OUT>(slotGM)`，漏则 sumOfFlag 不增→`WaitAllStatusFlags` 死等→TimeoutCheck 触发假超时）；`:463`（`SendCountToPeers` 读 sSlot 取 countVal 前刷）；`:515`（`GatherRecvCounts` 读 countAddr 取 recvCount 前刷）；`:603`（`SendIndicesToPeers` 读 sSlot 取 sendCount 前刷）、`:609`（同函数读 sDisplSlot 取 sdispl 前刷 `<int64_t>`）；`:626`（`RecvIndicesFromPeers` 读 rDisplSlot 取 rdispl 前刷）；`:712`（同函数读 rSlot 取 recvCount）、`:718`（读 rDisplSlot 取 rdispl）；`:778`（`SendTokensToPeers` 读 rSlot 取 sendCount）、`:784`（读 rDisplSlot 取 rdispl）；`:801`（`SendTokensLocal` 读 sDisplSlot）；`:888`（`RecvTokensFromPeers` 读 sSlot）、`:894`（读 sDisplSlot）；`:971`（`ReorderAndSaveCtx` 读 lastRDisplSlot）、`:975`（读 lastRecvSlot——双刷汇总 totalRecv）；`:997`（尾段读 lastRDisplSlot）、`:1001`（读 lastRecvSlot）；`:1195`（读 sdisplSlot） | 写侧漏刷：rank A 写 counter/slot 后未 `CACHELINE_OUT` 落 GM，对端 rank 轮询该 slot 读到上一轮残留 → 流控 counter（sendCount/recvCount/sdispl/rdispl）错乱 → 索引 / token 搬运 offset 越界或漏块 → 假超时（`TimeoutCheck :178` kill）或死锁；读侧漏失效：循环轮询 status flag 时本核 cache 命中返回旧 flag → `sumOfFlag` 永不达 expectCount（`:419` WaitAllStatusFlags）；错 DcciDst：把 `CACHELINE_OUT` 误删改 `PipeBarrier<PIPE_ALL>` 替代——后者不保证单 cache line writeback，A5 下不可靠 |
| inplace_matmul_all_reduce_add_rms_norm | mc2（matmul-allreduce + add + rmsnorm 通算融合，dispatch 进 `matmul_all_reduce_add_rms_norm/op_kernel/add_rms_norm_kernel.h`，A2A3 arch22 kernel） | `op_kernel/arch22/inplace_matmul_all_reduce_add_rms_norm.cpp:36-38`（kernel 顶层 include `mm_allreduce_add_rms_norm_910_general.h`，由此调 `AddRmsNormKernel.ComputeAddRmsNorm`）；实际命中 `matmul_all_reduce_add_rms_norm/op_kernel/add_rms_norm_kernel.h:64-65`（block0 `GetCurFinishedCnt` 写 rcvCntGM 后 `DataCacheCleanAndInvalid<int64_t,...,CACHELINE_OUT>(rcvCntGMTensor)`——写侧刷出，漏则其他核 SyncAll 后读 rcvCnt 拿到 0/旧值→AddRmsNorm 漏处理 tile）；`:68-69`（`SyncAll()` 后**所有核**读前再 `DataCacheCleanAndInvalid<int64_t,...,CACHELINE_OUT>(rcvCntGMTensor)`——读侧失效，堵轮询 cache 命中旧值；此处用 `CACHELINE_OUT` 兼读兼写语义，与 X39 簇 `CACHELINE_ALL` 写法等价）；`:70`（`lastCnt = *rcvCntGM` 取最新计数驱动 ComputeAddRmsNormInner） | 写侧漏刷（block0 `:64-65` 缺）：其他核 SyncAll 放行读 rcvCnt 拿到 0 → `lastCnt >= addRmsNormCount` 永不成立（`:71`）→ AddRmsNorm 漏处理 tile / busy-loop；读侧漏失效（`:68-69` 缺）：循环轮询（`:56 while(true)`）本核 cache 命中上一轮 rcvCnt → lastCnt 不增长 → 死循环 busy-loop → watchdog kill；删双刷中任一：写侧有读侧无→读到 GM 旧值（写方未刷），读侧有写侧无→写方 cache 滞留脏值未落，二者必须成对（block0 侧写刷 + 全核读前刷） |

> 命中点说明：engram_fetch 覆盖 A5 arch35 train 路径（16 处 DCCI 调用，贯穿 status flag 轮询、sendcount/recvcount/sdispl/rdispl 跨 rank counter 读写、reorder 汇总）；inplace_matmul_all_reduce_add_rms_norm 覆盖 A2A3 arch22 路径（kernel 顶层 dispatch 在 `inplace_matmul_all_reduce_add_rms_norm.cpp:36-38`，实际 cache fence 逻辑在共享头 `matmul_all_reduce_add_rms_norm/op_kernel/add_rms_norm_kernel.h:64-69`，是 block0 写 + 全核读的双刷闭合范式）。共 2 算子，mc2 一类。两算子的 counter 都是 int32/int64 标量跨核 / 跨 rank 共享，A5 必刷、A2A3 共享 L2 下仍刷（防 aicpu/host/HCCL 等 producer 改写）。

## 判据信号（怎么识别——错误码 / 现象 / 精度特征）

**强信号（命中本 pattern）**：

- kernel 长时间无输出被 host 侧 watchdog / TimeoutCheck 超时 kill（`engram_fetch` 的 `TimeoutCheck :178`），无 507014、无 Python exception，卡在轮询循环。
- DumpTensor 显示 producer（写侧核 / 写方 rank）写出的 counter / slot / flag 值正确，consumer（读侧核 / 读方 rank）GetValue 拿到的是 0 / 上一轮残留 / 半更新值——典型 stale cache。
- counter "卡住不动"：`engram_fetch` 的 `sumOfFlag`（`WaitAllStatusFlags :419`）、`inplace_matmul_all_reduce_add_rms_norm` 的 `lastCnt`（`:70`）在循环里不增长，Printf 打点确认。
- 改了某处 `DataCacheCleanAndInvalid`（删 / 换 DcciDst / 改 CacheLine）后从 PASS 变 hang，或从 hang 变数值错。
- 同代码 A2A3（910B）PASS、A5（950）hang / 数值错——A5 私有 cache 暴露了 A2A3 共享 L2 掩盖的漏刷（X39 §A2A3-vs-A5 对照）。

**弱信号（需结合源码复核）**：

- 多 rank / 多核场景偶发、高频非确定（同输入多次跑结果不一致）：跨核 counter 读脏 cache 致流控计数偶发错乱（X39 §"修复多核 atomic-add 脏基 bug"）。
- 第一轮 PASS、第二轮起错：cache 残留跨轮污染（写方上一轮脏值未刷，本轮读方命中）。
- 部分 tile 漏处理 / offset 越界：counter 读小 → 循环早退（`lastCnt >= addRmsNormCount` 提前假满足）或 sdispl/rdispl 读旧值致 DataCopy 偏移错。

**精度信号**：

- counter / flag 类标量错不直接表现为数值精度，而是**流控 / 寻址错**：token 漏搬、索引越界、AddRmsNorm 漏 tile。下游 attention / norm 拿到的 shape 不符或值全 0。
- 若读到 stale 但合法的旧 counter（恰好非零），可能表现为"慢一拍"——首轮用上一轮计数，后续轮追平，类似 AC-005 gm_forward_fence 的首拍错位。

## 规避（怎么不破契约）

1. **写侧写完必刷 CACHELINE_OUT**：`engram_fetch` 各 SendCount/SendIndices/SendTokens/WriteRemoteCounter 函数在对 GM counter SetValue / DataCopy 后、SyncAll / 通知对端前，必须 `DataCacheCleanAndInvalid<T, SINGLE_CACHE_LINE, CACHELINE_OUT>` 落 GM。`inplace_matmul_all_reduce_add_rms_norm` 的 block0 写 rcvCntGM 后 `add_rms_norm_kernel.h:64-65` 同理。删任一处 → 对端读 stale。
2. **读侧读前必失效（CACHELINE_ALL 或读前再 OUT）**：`add_rms_norm_kernel.h:68-69` 的 SyncAll 后全核读前二次刷是范式——轮询场景本核 cache 会命中上一拍值，必须 invalidate。`engram_fetch` 的 `WaitAllStatusFlags :429` 轮询每 slot 读前刷同此。改循环体时这步不可省。
3. **写侧 / 读侧双刷成对**：`add_rms_norm_kernel.h:64-65`（block0 写刷）+ `:68-69`（全核读刷）是闭合对，删其一即破。`engram_fetch` 跨 rank counter 是写方 rank 刷 + 读方 rank 刷的对，迁移 / 重构时逐对核。
4. **DcciDst 不可错向**：写侧用 `CACHELINE_OUT`（clean+writeback），读侧用 `CACHELINE_ALL`（invalidate）。`add_rms_norm_kernel.h` 全用 `CACHELINE_OUT` 兼读写是有效等价（OUT 不含 INV 但写侧无脏值需丢、读侧 OUT 也能触发重读），但若改成纯 `CACHELINE_ALL` 写侧漏 writeback → 读方读 GM 仍旧。错向编译不报错运行静默错，须人工核。
5. **CacheLine 维度选 SINGLE_CACHE_LINE**：counter / flag 是标量，刷整行（`SINGLE_CACHE_LINE`）足够且最便宜。状态区按 32B（`UB_ALIGN`）排布让一行覆盖多 rank flag（X39 `distribute_barrier.h:37-43` 范式）。除非整段连续区一致刷新，不用 `CACHELINE_ALL` 全核刷。
6. **不得用 PipeBarrier<PIPE_ALL> 替代**：`PipeBarrier` 阻塞全 pipe 但不保证单 cache line writeback / invalidate，A5 私有 cache 下不可靠。`DataCacheCleanAndInvalid` 是精确的单行维护指令，二者不可互换。
7. **不得用 SyncAll 替代 cache flush**：`SyncAll` 只同步核间执行时序，不同步 cache 可见性。`add_rms_norm_kernel.h:67` 的 SyncAll 在两次 DCCI 之间，是"先刷再同步再刷"的范式——SyncAll 不能省 DCCI。
8. **跨代迁移须补刷**：A2A3（共享 L2）下漏刷可能侥幸 PASS（L2 缓冲掩盖），迁 A5 必显式补 `DataCacheCleanAndInvalid`。`inplace_matmul_all_reduce_add_rms_norm` 的 arch22 路径已有刷（共享头被两代共用），新增 counter 跨核读写时 A5 路径必核刷是否存在。
9. **轮询循环体每次读都刷**：`engram_fetch WaitAllStatusFlags` / `add_rms_norm_kernel ComputeAddRmsNorm` 的 while 循环里，每次 GetValue 前都须刷，不能只首轮刷——后续轮 cache 命中前一轮值。

## 关联技巧互引

- **X39（cacheline-flush-crosscore-visibility，正向技巧簇）**：本 pattern 的正向母簇。讲 cache coherence 硬件模型（A2A3 共享 L2 vs A5 私有，权威 `AscendC_platform/*.ini`）、`CACHELINE_OUT vs CACHELINE_ALL` 语义对照、shape / 拓扑驱动选择阈值、3 算子（distribute_barrier_extend / ffn_to_attention / ffn_worker_batching）的刷点矩阵、A2 baseline 漏刷 = 已知 bug 的对照。本文件聚焦"漏刷 / 错向怎么挂、怎么分诊"，X39 聚焦"何时刷、刷哪、怎么选 DcciDst"。两文件合看覆盖 cache coherence 的正向用法与负向失效面。engram_fetch / inplace_matmul_all_reduce_add_rms_norm 在 X39 簇外，是本 pattern 独有的 2 个 mc2 命中点（X39 簇覆盖 mc2 distribute_barrier + ffn 两类，本文件补 mc2 通信 / 融合 norm 两类）。
- **AC-005（gm-forward-fence-sparse-attention，GM→UB→GM 首拍错位）**：同为"前后段数据依赖缺同步"的失效模式，但 AC-005 是**核内 pipe 间 flag（MTE2_MTE3 / MTE3_MTE2 / FIX_MTE2）缺失**致同核内搬运首拍错位，本文件是**跨核 / 跨 rank cache 可见性缺失**致对端读 stale。前者用 `SetWaitFlag<HardEvent::*>` 解，后者用 `DataCacheCleanAndInvalid` 解，作用域不同（核内 pipe vs 核间 cache）。`engram_fetch` 的 `EngramFetchTrainSyncFunc<HardEvent::MTE2_S>`（`:548`）属 AC-005 域，同行的 `:547 DataCopy` 跨核读依赖本文件的 cache fence（虽然 `:547` 本身是 DataCopy 非 DCCI，但其上下游 `:463/:515` 等 DCCI 保 counter 可见性）。
- **P_CrossCoreSetFlag_WaitFlag-mode-eventid-pairing（跨核 flag 三元组配平）**：cache coherence 与跨核 flag 是**正交**的两个 handoff 维度——flag 管"何时可消费"，cache 管"被消费的数据可见不可见"。`engram_fetch` 同时用 status flag 轮询（`WaitAllStatusFlags`）+ 每 slot 读前 DCCI，是两 pattern 共存的算子。改 flag 协议时须同时核 cache fence 是否仍闭合，反之亦然。`inplace_matmul_all_reduce_add_rms_norm` 用 SyncAll（轻量 flag 替代）+ DCCI 双刷，是 SyncAll + cache fence 组合的范式。
- **X30（mc2-arn-fusion，matmul-allreduce-norm 融合）**：inplace_matmul_all_reduce_add_rms_norm 的母技巧簇。X30 讲 mc2 通算融合的 tile 流水 / allreduce 通信 / norm 计算怎么拼，本文件讲融合后跨核 rcvCnt 计数的 cache fence 怎么不挂。融合引入的"block0 写计数 + 全核读"范式是 cache coherence 的高发区，新增融合算子须按本 pattern 核刷点。
