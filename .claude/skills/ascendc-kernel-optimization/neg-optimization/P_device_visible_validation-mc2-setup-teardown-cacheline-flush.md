# device_visible_validation_drift / cache 一致性（MC2 setup/teardown 跨 rank 状态字）（P_device_visible_validation）

> MC2 AlltoAll combine 四件套中的 setup/teardown 节点经 HcclWindow 把状态字 / SQE 写入跨 rank 可见的 GM（不在 L2 一致域），写后必须 `DataCacheCleanAndInvalid<..., SINGLE_CACHE_LINE, CACHELINE_OUT>` 强制刷出，否则对端 teardown poll 永远读旧 cache 行 → teardown 超时假死。本 pattern 是「正确性 fence 不可省」类负优化：删它不加速、只制造静默 hang。

## pattern 本质（根因）

失效根因在 **HcclWindow 的状态区 / SQE 区是 URMA 跨卡写入的 GM，不进本卡 L2 一致域**。A2A3 的 4MB 共享 L2（`Ascend031.ini:22` l2_size=4194304）对普通跨核写读有缓冲，但 window 区由 RDMA 引擎直写 GM，cache 行可能滞留 producer 核私有 cache；A5（`Ascend035.ini:21` l2_size=0）私有化模型更甚，跨核 / 跨 rank 写后**不自动可见**。状态字 `0x3f800000`（setup arch35.h:206/238、arch22.h:206）由本卡 scalar SetValue 写入 GM，对端 rank teardown 经 `GetValue` poll 该地址翻转（teardown arch35.h:146-148、arch22.h:171-177），跨 rank 可见性完全靠显式 cache line flush——HW 不按程序顺序自动保证。

第二层根因在 **`SINGLE_CACHE_LINE` 是状态字落 cache line 的精确契约**。状态区按 `STATE_SIZE_PER_CORE` / `STATE_WIN_OFFSET` / `WIN_STATE_OFFSET`（512B / 512KB 量级，teardown arch35.h:144 / arch22.h:169）排布，每核独占一段，`DataCacheCleanAndInvalid<int32_t, SINGLE_CACHE_LINE, CACHELINE_OUT>` 只刷该核那一行（覆盖 status flag + 邻接标量），比 `PipeBarrier<PIPE_ALL>` 精确、便宜。删一行 → 该核 status 滞留私有 cache → 对端 poll 读旧值。

第三层根因在 **setup 与 teardown 的状态字是 ping-pong 翻转契约**。teardown 读 `dataState_`（0/1 区标识）后写 `1U - dataState_` 翻转区（teardown arch35.h:146-147、arch22.h:171-176），setup 下次读翻转后的值定位目标 flag。读前刷（拉入对端最新值）+ 翻转写后刷（让对端 setup 可见）是双 fence，缺任一即 setup/teardown 帧错位、轮询死等。

第四层根因（setup 独有）在 **HCCL BatchWrite 的 SQE 区也是跨引擎消费的 GM**。setup 用 `hccl_.BatchWrite<true>` 触发 URMA 发送（arch22.h:290/384），SQE 字段（`BatchWriteItem`）由 host/kernel scalar 写入 GM 后被 URMA 引擎读——producer（scalar）与 consumer（URMA）跨执行单元，写后必须刷 cache line 让 URMA 读到完整 SQE，否则 doorbell 敲下后 URMA 读半写 SQE → 发送错位 / hang。setup arch22.h:287/383 的 `DataCacheCleanAndInvalid<int64_t, ..., CACHELINE_OUT>(tempTensor)` 即此契约（`tempTensor` 绑到 `sendInfo` 的 GM 地址）。

第五层根因在 **`SetValue` 走 Scalar pipe，落 GM 靠 MTE3 / cache flush**。状态字 `0x3f800000` 由 `selfStatusTensor.SetValue(0, 0x3f800000)`（setup arch35.h:238）或 `sdmaStatusGlobal_.SetValue(0, epStateValue_)`（setup arch22.h:207）写入，SetValue 本身不保证落 GM 时序——紧随的 `DataCacheCleanAndInvalid` 才把该 cache 行强制 writeback+invalidate，对端 poll 才确定性读到目标值。这与 AC-037「Scalar↔MTE 跨 pipe 可见性」同源，本 pattern 聚焦 cache line flush 这一具体落地点。

## 跨算子命中点（表：算子|类|命中分支 file:line|失效模式）

### mc2 类（MC2 AlltoAll combine 四件套）

| 算子 | 命中分支 file:line | 失效模式 |
| --- | --- | --- |
| moe_distribute_combine_setup | arch35.h:238-239 本卡回环写状态 `selfStatusTensor.SetValue(0, 0x3f800000)` 后 `DataCacheCleanAndInvalid<int32_t, SINGLE_CACHE_LINE, CACHELINE_OUT>(selfStatusTensor)` | 删 :239 flush → 本卡写的 0x3f800000 滞留私有 cache → 对端 teardown poll 该 win 状态位永读旧值（0 或上轮残留）→ teardown 永久轮询超时假死 |
| moe_distribute_combine_setup | arch22.h:206-208 `InitStatusTargetSum` 内 `sdmaStatusGlobal_.SetValue(0, 0x3f800000)` 后 `DataCacheCleanAndInvalid<int32_t, SINGLE_CACHE_LINE, CACHELINE_OUT>(sdmaStatusGlobal_)` | 删 :208 flush → sdma status 滞留 cache → SDMA 引擎 / 对端读不到目标状态 → setup 自身状态确认失败或 teardown 帧错位 |
| moe_distribute_combine_setup | arch22.h:287 `ExpertAlltoAllDispatch` 内 `tempTensor.SetGlobalBuffer((__gm__ int64_t *)sendInfo)` 后 `DataCacheCleanAndInvalid<int64_t, SINGLE_CACHE_LINE, CACHELINE_OUT>(tempTensor)`（`sendInfo` 是 BatchWriteItem SQE 区，紧随 `hccl_.BatchWrite<true>` :290） | 删 :287 flush → SQE 字段滞留 cache → URMA 引擎读半写 BatchWriteItem → doorbell 敲下后发送内容错位 / 通信 hang |
| moe_distribute_combine_setup | arch22.h:383 `Process` 循环内每 rank `tempTensor.SetGlobalBuffer((__gm__ int64_t *)(batchWriteItemAddr + i*sizeof(BatchWriteItem)))` 后 `DataCacheCleanAndInvalid<int64_t, SINGLE_CACHE_LINE, CACHELINE_OUT>(tempTensor)`（紧随 `hccl_.BatchWrite<true>` :384） | 删 :383 flush → 循环内逐 rank SQE 滞留 cache → 多 rank BatchWrite 读半写 → 部分 rank 发送错位；典型签名=部分 token 到达、部分丢失 |
| moe_distribute_combine_teardown | arch35.h:144-148 `Init` 读 `selfDataStatusTensor` 前 `DataCacheCleanAndInvalid<int32_t, SINGLE_CACHE_LINE, CACHELINE_OUT>(selfDataStatusTensor)`（:144）拉入对端 setup 写的 state，读 `dataState_ = selfDataStatusTensor(0)`（:146）后翻转写 `selfDataStatusTensor(0) = 1U - dataState_`（:147），再 `DataCacheCleanAndInvalid<...>(selfDataStatusTensor)`（:148）让对端 setup 下次可见 | 删 :144 读前刷 → teardown 读到上轮翻转前旧 state → 选错 win 区（0/1 区混淆）→ 读到上轮数据；删 :148 写后刷 → 对端 setup 下次 poll 读不到翻转 → 帧错位 / setup 永久等目标 flag |
| moe_distribute_combine_teardown | arch22.h:170-177 `Init` 读 `selfDataStatusTensor` 前 `DataCacheCleanAndInvalid<...>(selfDataStatusTensor)`（:170），读 `dataState_ = selfDataStatusTensor(0)`（:171）后 if/else 翻转 `selfDataStatusTensor(0) = 1U/0U`（:173/175），再 `DataCacheCleanAndInvalid<...>(selfDataStatusTensor)`（:177） | 删 :170 → 读旧 state 选错 win 区；删 :177 → 对端 setup 读不到翻转 → ping-pong 失配，连续两帧第二帧 setup 写覆盖 teardown 未消费完的状态 → 假同步或死等 |

覆盖：2 算子（moe_distribute_combine_setup、moe_distribute_combine_teardown），共 6 manifestations（setup arch35 1 处 + arch22 3 处；teardown arch35 1 处双刷 + arch22 1 处双刷）。两 arch 共性：状态字 0x3f800000 + SINGLE_CACHE_LINE + CACHELINE_OUT 模板四元组在 A2A3/A5 都必需（A2A3 有共享 L2 但 window 区走 RDMA 不进一致域，仍必刷）。命中分支 file:line 全部逐条核对源码，路径 prefix `../lm/Debug_transfer_agent/projects/<op>/mc2/`。

## 判据信号

精度 / 行为特征（强信号）：

- **teardown 永久轮询 / 超时假死**：对端 teardown poll win 状态位永读不到 0x3f800000（setup arch35.h:238-239 删 flush）或读不到翻转后的 flag（teardown 写后刷被删），表现为 host 侧 watchdog timeout kill，非 507014。
- **setup/teardown 帧错位**：连续两帧 AlltoAll 第二帧 setup 写的 win 区被 teardown 当作未消费区读取（ping-pong 失配，teardown 读前刷或写后刷缺一），表现为 combine 输出偶发整批错位 / token 串帧。
- **部分 rank token 丢失 / 发送错位**：setup arch22.h:287/383 的 SQE cache flush 被删，URMA 读半写 BatchWriteItem，doorbell 敲下后部分 rank 发送内容错误，表现为对端 combine 收到的 expert 向量数与 dispatch 不符。
- **首轮通过 / 后轮失败 或反之**：首轮 cache 行恰好未命中读到对的值，后续轮次 cache 命中读到滞留旧值——典型 cache 一致性漂移签名。
- **DumpTensor 显示 producer 端 SetValue 后 GM 地址值正确，consumer 端 GetValue 读旧值**：producer-consumer 分离签名，证明问题在 cache flush 不在 SetValue 本身。

排除信号（不是本 pattern）：

- CrossCore collective hang（AIC↔AIV 跨核 flag 配对失配）→ AC-016。
- 核内 Scalar↔MTE/Vector 跨 pipe 缺 HardEvent（ SetValue 后 MTE3 写回缺 `S_MTE3`）→ AC-037；本 pattern 是 AC-037 在 cache line flush 这一具体落地的特化，若同时缺 `S_MTE3` 与 cache flush 先按 AC-037 配 pipe flag，再按本 pattern 配 cache flush。
- GM→UB→GM 连续搬运缺 fence → AC-005。
- 窗口内存复用 race（`dataState_` 翻转逻辑本身错 / `WIN_STATE_OFFSET` 改小）→ X39「窗口内存复用 race」调试段，非 cache flush 删除类负优化。
- 超时阈值误配（timeOut 单位 / 数值）→ X39「超时 assert 误触」段。

误用信号（修复反推错误）：

- 把 `DataCacheCleanAndInvalid` 当冗余 cache 指令「优化性能」删除 → 静默 hang，正确性 fence 不可省。
- 把多 rank 的逐 SQE flush（arch22.h:383 循环内）合并成循环外一次（假设地址连续）→ BatchWriteItem 地址不保证同一 cache line → 漏刷 → 读半写。
- 用 `PipeBarrier<PIPE_ALL>` 替代 `DataCacheCleanAndInvalid` → PipeBarrier flush 不 writeback，跨 rank window 区仍不可见，stale 不消失。
- 把 setup/teardown 双 fence（读前 + 写后）删成单边 → ping-pong 失配，连续帧第二帧错位。

## 规避

写 cache 一致性 fence 的顺序与纪律：

1. **所有跨 rank / 跨引擎消费的 GM 写后必刷**。SetValue / DataCopy 写 window 状态区、SQE 区后，紧随 `DataCacheCleanAndInvalid<T, SINGLE_CACHE_LINE, CACHELINE_OUT>(tensor)`，T 与写方 dtype 一致（int32 状态字、int64 SQE）。setup arch35.h:239 / arch22.h:208/287/383 即此范式，不可省。
2. **跨 rank 读 GM 状态前必刷（拉入对端最新值）**。teardown arch35.h:144 / arch22.h:170 读 `selfDataStatusTensor` 前的 `DataCacheCleanAndInvalid<..., CACHELINE_OUT>` 是 invalidate 本地 stale cache 行强制重读 GM——与写后刷同一 API（CACHELINE_OUT 在读侧等价失效），但语义是读前清。
3. **ping-pong 翻转契约用双 fence**。读前刷 + 翻转写后刷（teardown arch35.h:144+148 / arch22.h:170+177），缺一即帧错位；翻转逻辑 `1U - dataState_`（arch35）或 if/else（arch22）两 arch 写法不同但 fence 纪律同。
4. **`SINGLE_CACHE_LINE` 而非 `FULL_CACHE_LINE`**。状态区每核独占一段，刷单行精确覆盖 status flag + 邻接标量，不全核全 pipe 阻塞。改 `FULL_CACHE_LINE` 是过度刷（cycle 浪费），本 pattern 代码无此情况。
5. **不可用 `PipeBarrier<PIPE_ALL>` 替代**。PipeBarrier flush 不 writeback cache 行，跨 rank window 区仍不可见；正确修复是保留 `DataCacheCleanAndInvalid`。
6. **循环内逐 rank SQE 写逐次刷**。setup arch22.h:383 在 `for rankId` 循环内每 rank 写 BatchWriteItem 后各刷一次——不可外提到循环外一次，因 BatchWriteItem 地址 `batchWriteItemAddr + i*sizeof(BatchWriteItem)` 不保证连续落同一 cache line。

验证纪律：

7. **连续多帧 AlltoAll 验证 ping-pong**。单帧通过不代表 fence 正确，须连跑 ≥2 帧（覆盖 dataState_ 0→1→0 翻转）确认无帧错位。
8. **多 rank / 多卡验证**。单 rank 回环（setup arch35.h:231 本卡分支）通过不代表跨 rank 路径 fence 正确，须全覆盖 rankId 循环（arch22.h:283/379）。
9. **DumpTensor 双端比对**。producer SetValue 后 GM 地址值正确、consumer GetValue 读旧值 → 本 pattern；两端都错 → SetValue 值本身错或翻转逻辑错。

边界识别（何时本 pattern 不触发）：

- 状态字经 tiling 参数打包进 TilingData 而非走 GM SetValue → 不涉此 pattern。
- 纯本卡内跨核写读（不跨 rank、不走 window）且 A2A3 共享 L2 域 → 跨核天然有缓冲，但仍建议刷（distribute_barrier 同 kernel 跨代共用故也刷）。
- SetValue 写 UB 后只被本核同 pipe 消费 → 走 AC-037 配 HardEvent，不走 cache flush。

## 关联技巧互引

- **techniques/X39-cacheline-flush-crosscore-visibility**：本 pattern 的母簇。X39 系统归纳 `DataCacheCleanAndInvalid` 的 CACHELINE_OUT / CACHELINE_ALL 语义、A2A3-vs-A5 cache 模型差异（`Ascend031.ini:22` l2_size=4194304 共享 vs `Ascend035.ini:21` l2_size=0 私有化）、跨核 / 跨 rank / 跨 producer 三类触发源，覆盖 distribute_barrier / ffn_to_attention / ffn_worker_batching。本文件是 X39 在 MC2 setup/teardown 这一具体算子对上的 manifestations 展开。
- **neg-optimization/AC-037-scalar-setvalue-cross-pipeline-sync**：Scalar↔MTE/Vector 跨 pipe 可见性。本 pattern 的 SetValue（状态字 0x3f800000）走 Scalar pipe，落 GM 靠 cache flush——若 SetValue 后还紧跟 MTE3 写回（非纯 cache flush 落地），需先按 AC-037 配 `S_MTE3`，再按本 pattern 配 cache flush。AC-037 第五层根因（通信类跨核 scalar 写依赖 cache invalid）即本 pattern 的同源表述。
- **neg-optimization/AC-005-gm-forward-fence-sparse-attention**：GM→UB→GM 连续搬运缺 fence。本 pattern 的「读前刷拉入对端值」与 AC-005 的「首 fence」同源，前者是跨 rank cache invalid、后者是跨 task MTE2 fence。
- **neg-optimization/AC-016-mixed-aic-aiv-crosscore-hang**：跨核 flag 配对失配致 507014 hang。本 pattern 是跨 rank（window RDMA）cache 一致性，AC-016 是跨核（AIC↔AIV）flag 配对；MC2 类同 kernel 内可能两维都缺，hang 走 AC-016，cache 漂移走本 pattern。
- **techniques/X29（HCCL Window/RDMA）**：window 区内存布局与 RDMA 发送契约。本 pattern 的状态区 / SQE 区排布（STATE_WIN_OFFSET / WIN_STATE_OFFSET / STATE_SIZE_PER_CORE）属 X29 的 window 内存模型，cache flush 是该模型正确性保障的最后一环。
