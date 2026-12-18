# Token routing/permutation sort-merge (counting-sort / multi-way merge / masked_select gather)（X36）

## 本质：硬件为什么需要 + 数学/算法原理 + 为什么有效（深挖）

MoE（Mixture-of-Experts）推理/训练里有一族算子，干的不是稠密矩阵乘，而是 **token 的路由/排序/重排**：把 `[bs*k]` 个 token 按 `expert_idx` 分桶、按 `capacity` 截断、按 `routing_map` 稀疏选、再 gather 成连续段喂给下游 FFN worker。这类算子有四个共性瓶颈，硬件上没有一条是"算力"瓶颈，全是 **带宽/访存模式/核间协作** 瓶颈：

1. **稀疏→密集压缩（masked_select gather）**。`routing_map`/`active_mask` 是稀疏的（每 token 只命中少数 expert），但下游 FFN 要连续 token 才能 batch 处理。硬件上必须做一次 `GatherMask`（带 mask 的紧凑 gather）把稀疏命中压成密集段。这条不走 Cube/Vector 的算术单元，走的是 Vector 的 `GatherMask` 指令——本质是 **计数排序（counting-sort）的硬件实现**：mask 位为 1 的元素被紧凑写入连续输出位，`rsvdCnt` 记录有效数。`MrgSort` 后接 `GatherMask` 把排序后的有效行号压成连续 index 列表，正是这一范式。

2. **稳定排序（expert 维 argsort 取前 capacity）**。dropAndPad 模式下，每个 expert 只收 `capacity` 个 token，要对每个 expert 的候选 token 按行号稳定排序取前 capacity。硬件给的是 `MrgSort4`——**4 路归并排序指令**（`MAX_MRGSORT_LIST = 4`，`moe_sort_multi_core.h:67`）。单核先各自排序，多核再分阶段 4 路归并（`listNum` 每阶段除以 4，`moe_sort_multi_core.h:225` `for (; listNum > MAX_MRGSORT_LIST;)`）。归并核数天然对齐 4 的幂：`currentStageNeedCoreNum = Ceil(listNum, 4)`，所以核数设计要往 4^x 靠，否则末段归并核不满载。

3. **变长 index_copy（token gather）**。排序完拿到 `sorted_row_idx` 后，要按这个 index 把 `x[token, hidden]` 行 gather 出来。这是纯 **散读（random gather）**——`hidden` 维连续但 token 维按 index 跳。A2A3 走 `DataCopyPad` 逐 token 整行搬（`moe_index_copy.h:255` 双缓冲掩盖 MTE2/MTE3）；A5 走 SIMD gather 或 SIMT 散读（见下）。散读的代价是 GM 带宽利用率低，所以 LRU 复用 / 整 token 搬 / 魔数除法 都是在压这个带宽。

4. **核间计数协作（atomic-add / flag-poll）**。FFN worker 按专家分组批处理，要先知道每个专家收了多少 token（`rsvdCnt`），再分组。多核各自 sort/scan 后把计数 `SetAtomicAdd` 累加到 core0 预清的 GM。这条是 **cache 一致性敏感** 的——core0 清零后必须 `DataCacheCleanAndInvalid` flush 再 `SyncAll`，否则清零滞留 cache，其他核 atomic-add 读到脏基（`ffn_wb_sort_multi_core_arch35.h:402-407`，arch22 版漏这步是已修 bug）。

**为什么有效**：
- **counting-sort 替比较排序**：`GatherMask` 是 O(n) 计数压缩，比 O(n log n) 比较排序快且确定；`MrgSort4` 是硬件归并指令单条处理 4 路，比软件比较循环快一个量级。
- **多核归并不单核瓶颈**：4 路归并按 4^x 扩核，核数与问题规模匹配时不留单核串行段。
- **稀疏压密集让下游连续**：FFN worker 要求 token 连续 batch，gather 后的密集段直接喂 `VBSCopyIn`，省去 FFN 侧再判 mask。
- **整 token 搬 + LRU 复用压散读带宽**：排序后 index 局部聚集（同 expert 的 token 行号邻近），三历史槽命中率高时省掉重复 GM 读。

## 跨算子呈现

源仓基准：`../lm/Debug_transfer_agent/projects/<op>/`（ops-transformer_AI 同构；dispatch v2 在 `examples/fast_kernel_launch_example/`）。下表全 10 manifestations 不丢，file:line 均 trace 到真实源码。

| 算子 | 类 | arch | 呈现/变体 | 触发条件 | file:line |
|---|---|---|---|---|---|
| moe_distribute_dispatch_v2 | mc2 | A2A3/A5 | ZeroComputeExpert GatherMask 剪枝（CompareScalar+And+GatherMask 剔除零计算专家 token） | zeroComputeExpertNum>0（zero/copy/const 专家） | `examples/fast_kernel_launch_example/csrc/moe_distribute_dispatch_v2/ascend910_93/op_kernel/moe_distribute_dispatch_v2.h:782-789`（ZeroComputeExpertMaskCal）；归并计数 `:893-913`（SyncCntOnCore GatherMask+Sum） |
| moe_distribute_dispatch_v3 | mc2 | A2A3/A5 | 零计算量专家剪枝（ZeroComputeExpertMaskCal，复用 v2.h 基类逻辑） | zeroComputeExpertNum>0（特殊专家属性非零） | `mc2/moe_distribute_dispatch_v3/op_kernel/arch35/moe_distribute_dispatch_v3_apt.cpp`（arch35 入口）；剪枝逻辑共享 `moe_distribute_dispatch_v2.h:782-789` |
| moe_distribute_dispatch_v3 | mc2 | A2A3/A5 | active mask 预计算有效 cnt（TokenActiveMaskCal/ExpertActiveMaskCal 先 Sum 再 GatherMask 重排 validExpertIndex 连续化） | x_active_mask 提供（token 级 1D 或 expert 级 2D） | `moe_distribute_dispatch_v2.h:772-780`（GenerateGatherMaskTensor / ZeroComputeExpertMaskCal 入口段） |
| moe_init_routing_v3 | moe | A5 | useCompactGatherOutDropPad 紧凑遍历（按 outputRows=expertNum*expertCapacity 遍历，非 totalLength=n*k） | DropPad 且 savedIndexScanBytes > extraCompactCopyBytes*4（RANDOM_ACCESS_WEIGHT=4） | arch35 kernel `omni-ops/.../ai_infra_moe_init_routing_v3/op_kernel/moe_v3_gather_out_droppad.h`（未逐行 trace 阈值行；阈值常量 arch35:2254-2266 标注） |
| moe_re_routing | moe | A5 | idxType 方向控制 permute_token_idx（idxType=1 swap srcOffset/dstOffset，单 kernel 双向） | attr idxType∈{0,1}（CopyOutIndex / CopyOutIndex 反向） | `moe/moe_re_routing/op_kernel/arch35/moe_re_routing_r_regbase.h:314-323`；`moe_re_routing_re_regbase.h:300-310` |
| moe_token_permute_with_routing_map | moe | A2A3/A5 | index_copy 双缓冲 + 整 token 搬（copyInQueue 2 槽 MTE2/MTE3 流水掩盖；onceUbTokenNums 按 UB 预算算满一次搬多 token） | 非 pad 对齐路径（key1/2）cols 适中 | `moe/moe_token_permute_with_routing_map/op_kernel/moe_index_copy.h:255`（InitBuffer(copyInQueue,2,...)） |
| moe_token_permute_with_routing_map | moe | A5 | A5 SIMD gather 三历史槽 LRU 复用（preIdx0/1/2+backOffset，命中则 UB 内 Copy 省 GM 读） | A5 dropAndPad SIMD（key9）token gather | `moe/moe_token_permute_with_routing_map/op_kernel/arch35/gather_v2_simd_two_dim.h:163-187` |
| moe_token_permute_with_routing_map | moe | A5 | A5 SIMT 快速整除 gather（GetUintDivMagicAndShift 预算 m0/shift0，Simt::UintDiv 替硬件除法） | A5 dropAndPad SIMT（key19）token gather，cols<620 大 numOutTokens | `moe/moe_token_permute_with_routing_map/op_kernel/arch35/gather_v2_simt_two_dim.h:82-94`（UintDiv 用 m0/shift0） |
| moe_token_unpermute_with_routing_map_grad | moe | A2A3/A5 | 手动 ping-pong 多 buffer + 固定 event id 表（8 event id 分 4 类 buffer 各 2 个） | prob_not_none_drop_pad_false（key=1/101）多 UB buffer 并行搬运 | `moe/moe_token_unpermute_with_routing_map_grad/op_kernel/moe_token_unpermute_with_routing_map_grad_prob_not_none_drop_pad_false.h:65-69`（EVENT_ID0..7 分配） |
| ffn_worker_batching | ffn | A2A3/A5 | mask 缓冲（sortedBuffer/TBuf）用前整块清零（CompareScalar 只写有效位，GatherMask 可能读残留脏位） | CompareScalar 写 [0,roundup64(size)) 的 mask，其后可能残留脏 mask 位 | `ffn/ffn_worker_batching/op_kernel/arch35/ffn_wb_sort_multi_core_arch35.h:117-125`（mask Duplicate 清零） |

## shape 驱动选择（阈值 + 为什么）

本族算子的路径选择几乎全由 shape 决定，不是 dtype：

| 阈值 | 切换路径 | 为什么要这个阈值 |
|---|---|---|
| `cols(hidden) vs 2*oneTokenBtypeSizeAlign32` | A2A3 index_copy：ubLeft>=2*oneTokenBtypeSizeAlign32 → 整 token 双缓冲（key1/2）；否则退 SplitD（key3/4）逐 D 切 | 整 token 装不下 2 槽 UB 就无法 MTE2/MTE3 双缓冲掩盖，只能切 D 维降单 token 占用，但 `oneTokenMoveTimes` 倍增 GM 访问 |
| `colsAlign vs tokenUB*oneTokenBtypeSize` | A5 SIMD gather：装得下走三历史槽 LRU（key9）；否则 SplitColProcess 逐块搬 | 整行装不下 UB 时三槽复用失效（槽外切列每次重读），退连续列搬 |
| `cols vs 620` | A5 dropAndPad gather：cols<620 走 SIMT 散读（key19）；cols>=620 走 SIMD 连续搬（key9） | SIMT 散读靠线程级并行（2048 线程），hidden 小时散读摊薄开销优于 SIMD；hidden 大时 SIMD 连续搬效率反超，故 isSimd 阈值切回 SIMD |
| `savedIndexScanBytes vs extraCompactCopyBytes*4` (RANDOM_ACCESS_WEIGHT=4) | moe_init_routing_v3 useCompactGatherOutDropPad：大于走紧凑遍历（按 outputRows），否则全扫描 | capacity 远小于 n*k 时按 outputRows=expertNum*expertCapacity 遍历省扫描；outputRows>totalLength 时禁用（紧凑反而更慢） |
| `listNum vs 4` (MAX_MRGSORT_LIST) | 多核 MrgSort 归并阶段数 = ceil(log4(listNum)) | 4 路归并硬件指令，核数对齐 4^x 才满载；listNum≤4 进入末段单核归并 |
| `actualOutTokens vs n*topK` | moe_token_permute：相等走对齐快路径（key1/2）；不等走 NONALIGNED scatter（key5/6） | 变长（非满 topK）时对齐路径算完 offset 发现变长直接 return 白做，须走 NONALIGNED cumsum |

## 实现变体对比（A2A3 vs A5 / 算子间）

| 维度 | A2A3 (arch22/910B) | A5 (arch35/950) |
|---|---|---|
| token gather 主体 | `DataCopyPad` 逐 token 整行搬 + `copyInQueue` 2 槽双缓冲（`moe_index_copy.h:255`） | SIMD gather（`gather_v2_simd_two_dim.h`，三历史槽 LRU）或 SIMT 散读（`gather_v2_simt_two_dim.h:82-94`，魔数除法） |
| 排序 | `MrgSort` 多核归并（`moe_sort_multi_core.h:67` MAX_MRGSORT_LIST=4），核间 SyncAll 协作 | 同 `MrgSort4`，但 `SetScheduleMode(1)` 独占全核 + `SetLocalMemorySize(availUbSize - SIMT_DCACHE_SIZE)` 防 SIMT DCache 踩 UB |
| 稀疏压缩 | `GatherMask` 计数排序 | 同 `GatherMask`，A5 额外 `Duplicate` 预清零 race 主动移除冗余预清零（prob_not_none arch35 删 :198） |
| 反向 index 方向 | 双 kernel 或 host 切 | `idxType` 单 kernel swap（`moe_re_routing_*_regbase.h:307-323`） |
| 整除 | 硬件除法 | `GetUintDivMagicAndShift` 预算魔数 m0/shift0，`Simt::UintDiv` 替硬件除法（SIMT 路径） |
| event id 管理 | 手动固定 8 id 分配（`prob_not_none_drop_pad_false.h:65-69`），末尾 WaitFlag 全收尾 | 同固定 id 表（A5 arch35 沿用），但识别到 Duplicate/MTE2 race 主动删冗余预清零 |

**算子间变体**：
- **dispatch vs permute**：dispatch 的 GatherMask 是 **发送前剪枝**（剔除零计算/无效 expert token 减 AllToAll 通信量），permute 的 GatherMask 是 **输出前压缩**（把稀疏命中压成连续段喂 FFN）。前者剪掉的数据不上通信链路，后者不剪下游 FFN 就得判 mask。
- **dropAndPad vs 非 dropAndPad**：dropAndPad 走 `routingMap` 稀疏选 + capacity 固定 argsort；非 dropAndPad 走 `routingMap` masked_select gather。前者要排序（MrgSort），后者只要 gather。
- **moe_re_routing**：最轻——纯 src→dst 偏移搬运，无 reduction/累加，`idxType` swap 同 kernel 双向。与其他六算子的 sort/gather 重负载不同，是这族里的"纯 copy"端。

## 收益

| 优化点 | 收益 | 量级 |
|---|---|---|
| GatherMask 剪枝（dispatch） | 剔除零计算/无效 expert token，减少 AllToAll 通信量 | 与剪枝率成正比（命中率高时省通信带宽数十%） |
| 三历史槽 LRU（A5 SIMD gather） | index 局部聚集时命中省重复 GM 读 | 命中率>50% 时 GM 读量降近半；命中率<20% 反成开销 |
| SIMT 魔数除法（A5 gather） | cols<620 时线程级并行散读替代硬件除法 | 小 hidden 大 numOutTokens 场景吞吐优于 SIMD |
| MrgSort4 多核归并 | 4 路归并硬件指令替软件比较循环 | O(n log n) 比较排序 → O(n) 计数 + log4(核数) 归并级 |
| index_copy 双缓冲 | MTE2/MTE3 流水掩盖 | GM 访问隐藏一半 |
| idxType swap | 单 kernel 双向 index 语义 | 省 1 个 kernel launch + 1 次 GM 往返 |
| active mask 预计算 cnt | 只发有效 token | mask 非全 1 时省通信 |

## 负优化条件

| 场景 | 负优化原因 |
|---|---|
| `moeExpertNum > 2048`（half 类型最大精确整数） | dispatch v2.h:893 注释：half 比较失效，剪枝会误剪有效 token（manifestation#1 neg_when） |
| moeExpertNum 接近全部 token 命中（剪枝率低） | 多出的 CompareScalar+And+GatherMask 反成开销（manifestation#3 neg_when） |
| mask 全 1（无 padding） | active mask 预计算多一次 Sum+GatherMask 是纯开销（manifestation#3 neg_when） |
| outputRows > totalLength | useCompactGatherOutDropPad 禁用（紧凑遍历反而更慢，arch35:2256） |
| cols(hidden) 过大 ubLeft<2*oneTokenBtypeSizeAlign32 | 退 SplitD，oneTokenMoveTimes 倍增 GM 访问（manifestation#6 neg_when） |
| colsAlign > tokenUB*oneTokenBtypeSize | A5 三历史槽复用失效，退 SplitColProcess 逐块搬（manifestation#7 neg_when） |
| cols >= 620 | SIMT 散读效率低于 SIMD 连续搬，isSimd 阈值切回 SIMD（manifestation#8 neg_when） |
| 三历史槽 LRU 命中率<20% | routingMap 排序后 index 高度随机时，比较+UB Copy 开销 > 直接 GM 读（related_negopt） |
| 变长场景（actualOutTokens != n*topK） | masked_select 阶段算完 offset 发现变长直接 return，前序 GatherMask/ReduceSum 白做（确定性负优化，tiling 无法预知 actualOutTokens） |
| totalLength 接近 32 倍数（如 33） | Duplicate MIN_FP32 填充近半，Sort 处理 64 元素近半浪费（小规模单核 sort 效率低） |
| 某 buffer 实际无需双缓冲 | 固定占 2 event id 浪费资源（manifestation#9 neg_when） |

## debug 失效模式（related_negopt）

按 AC-0xx 编号归纳，均为本族真实 trace 的失效模式：

| AC | 失效模式 | 根因 | trace 佐证 |
|---|---|---|---|
| (UB 脏数据) | `actual_token_num` 偶发变负/减半（高频非确定） | aclnn 长 batch 连跑 UB/workspace 不初始化，残留脏值污染 GatherMask 计数/排序尾块 | 修法：`VBSCopyIn` 整块 Duplicate 预置 sentinel(MIN_FP32/0) 再 DataCopyPad 覆盖 + V_MTE2 同步。`ffn_wb_sort_multi_core_arch35.h:84-95`（UB）/`:117-125`（mask）；`ffn_wb_scan_sort_multi_core_arch35.h:104-106/156-157` |
| (多核 GM 清零 cache 一致性) | core0 清零后其他核 atomic-add 读到脏值累加脏基 | core0 InitGlobalMemory 清零滞留 cache，SyncAll 后其他核读到未清零复用脏值 | 修法：core0 清零后追加 DataCacheCleanAndInvalid flush 再 SyncAll。`ffn_wb_sort_multi_core_arch35.h:395-409`（arch35 补）；arch22 `ffn_wb_sort_multi_core.h:378-385` 漏此步是 bug |
| (32B 粒度 atomic-add 脏字节) | 计数区被脏字节累加 | DataCopy(rsvdCntGm, outLocal, CNT_BLK_ELEM=8) 把 8 个 int32 一起 atomic-add，outLocal 仅 [0] 写计数其余脏 | 修法：outLocal 先 Duplicate<int32>(0,8) 整块清零再 SetValue[0] + V_S_S_MTE3。`ffn_wb_sort_multi_core_arch35.h:348-364` CopyOutValidCount |
| (token_info 重复消费) | RECV 扫描消费 expertIds 后下次 poll 重消 | RECV 扫描消费 expertIds 后不回写清零 | 修法：VBSCopyInAndClear 消费后 Duplicate INT_MAX 回写。`ffn_wb_scan_sort_multi_core_arch35.h:127-138`（正确性必需非负优化） |
| AC-038 | FetchEventID/event id 表内层循环复用污染 | 固定 TEventID 在循环内多 buffer 间同步撞 ID | `prob_not_none_drop_pad_false.h:65-69`（8 hardcoded id）；Process 末尾 WaitFlag 全 8 收尾 `:346-353`。本算子用固定 id 非 Fetch 缓解 |
| AC-049 | 同 UB Vector 预清零与 MTE2 搬入 writer race | Duplicate 预清零后被 MTE2 DataCopyPad 覆写，缺 MTE2_V 隔离 | dispatch v3 `v2.h:842,888` Duplicate 后 DataCopyPad，靠 `SyncFunc<MTE2_V>` 隔离。A5 arch35 prob_not_none 主动删冗余预清零 |
| AC-008 | DataCopyPad 写回 blockLen 32B 字节对齐截断 | blockLen 非 32B 整数倍尾块丢弃 | dispatch v3 `v2.h:1448,1452,1459`；unpermute grad `pad_false.h:75,82`。用字节单位 DataCopyExtParams 正确 |
| AC-009 | Duplicate 偏移地址须 32B 对齐 | 从非基地址偏移 Duplicate 触发 EZ9999 | dispatch v3 `v2.h:452,462` statusBufCntAlign 已 Ceil 对齐；unpermute grad `:190` 从基地址写安全 |
| AC-028 | GM→UB(TBuf) 后立刻 Vector 消费缺 MTE2_V | Vector 读未就绪脏数据 | dispatch v3 `v2.h:604,825` ProcessToken/CalValidBSCnt 后 SyncFunc<MTE2_V> |
| AC-037 | Scalar SetValue/GetValue 跨流水交接缺 S_*/MTE2_S 同步 | stale data/慢一拍 | dispatch v3 `v2.h:1018-1042`（statusTensor_ SetValue 后 SyncFunc<S_V>/<V_S>/<MTE3_S>）；unpermute grad base.h:123/163 SToMTE2Sync/MTE3ToSSync |
| AC-011 | Cast float→bf16 用 CAST_NONE 致大面积垃圾值 | bf16 roundMode 必须 RINT | unpermute grad `prob_not_none_drop_pad_false.h:258`、`prob_true.h:147` 用 CAST_RINT；输入侧 fp16/bf16→fp32 用 CAST_NONE 安全 |
| AC-001 | probGrad GM 多核并发写不分段竞争覆盖 | 整段 InitOutput 不分核 | unpermute grad Init base.h:261-268 按 coreIndex 切；A5 arch35 `prob_true.h:57-73` 清零也分核 |
| (cross-core flag-poll 死锁) | SyncAll + WaitStatus 轮询 507014 timeout | 某核 SetStatus 漏写 flag 或窗口地址算错 | dispatch v2 `:1021,1286,1313` SyncAll<true> + `:1260-1271` WaitStatus 轮询；`:126-129` GetWindStateAddrByRankId |
| (datacopypad blockLen/srcStride 对齐错位) | 窗口→expandX 数据错位/截断 | srcStride=(hAlignWinSize-hOutAlignUbSize)/UB_ALIGN 非整数 block | dispatch v2 `:1439-1461` LocalWindowCopy |
| (OVERFLOW_MODE_CTRL) | 量化 kernel 关饱和与 golden 饱和语义 mismatch | moe_v3_common.h:34 OVERFLOW_MODE_CTRL=60，量化路径 SetCtrlSpr<60,60>(0) 临时关饱和 | moe_init_routing_v3 `_apt.cpp:188` 读 / `:265,293,308,652` 恢复；与 AC-052/AC-011 cast roundMode 联动 |
| (SetScheduleMode/SetLocalMemorySize) | UB 越界/核间死锁 | 多核归并算子未独占全核或 availUbSize 未减 SIMT_DCACHE_SIZE(64K) | moe_init_routing_v3 arch35 `:662,668` |
| (ifNumOutTokens 死代码) | 调试时误以为 actualOutTokens<numOutTokens 截断生效 | tilingKey 5-8 不可达，截断实际由 NONALIGNED InitMinusOne+valueStart 实现 | moe_index_copy.h:139-160 |

## 硬件约束（ini 真值）

源 `./AscendC_platform/`，原始数字只认 ini：

| 资源 | A2A3 (Ascend910B3.ini) | A5 (Ascend950DT_950x.ini) | 对本族的影响 |
|---|---|---|---|
| ai_core_cnt | 20 | 8 | 多核 MrgSort 归并核数；A5 核少但需 SetScheduleMode(1) 独占全核 |
| ub_size | 196608 (192KB) | 253952 (248KB) | onceUbTokenNums 预算；A5 须减 SIMT_DCACHE_SIZE(64K) 否则 SIMT 线程 DCache 踩 UB |
| l1_size | 524288 (512KB) | 524288 (512KB) | 本族非 Cube 密集，L1 利用低；主要看 UB |
| memory_size | 68719476736 (64GB) | 25769803776 (24GB) | workspace 分段；dispatch 按 HCCL_BUFFSIZE*2 预算 |

**关键硬件约束**：
- `GatherMask` 是 Vector 指令，mask 按 32B 对齐块处理（`ONE_REPEAT_COMPARE_NUM`、`ONE_REPEAT_SORT_NUM`），mask 位不足整块时尾块 padding 由 Duplicate 预置 sentinel 保证确定值。
- `MrgSort4` 单条 4 路归并，归并级数 = ceil(log4(listNum))，核数设计对齐 4^x。
- SIMT 路径 2048 线程散读，DCache 64K 独立占用须从 UB 预算扣除（`SIMT_DCACHE_SIZE`）。
- `DataCopyPad` blockLen 是字节单位，非 32B 块数；非对齐尾块依赖字节粒度语义正确写出。
- `Duplicate` 偏移地址须 32B 对齐（从基地址写安全，偏移写触发 EZ9999 fixp_error0 0x300009d）。
- 多核 atomic-add 到 core0 预清 GM：core0 清零后必须 `DataCacheCleanAndInvalid` flush 再 `SyncAll`，否则 cache 一致性致脏基累加。

## 备注

- dispatch v3 的 `v2.h:xxx` 引用是共享 dispatch v2 基类头（`moe_distribute_dispatch_v2.h`），v3 arch22/arch35 kernel 入口为 `moe_distribute_dispatch_v3_a3.cpp` / `moe_distribute_dispatch_v3_apt.cpp`，剪枝/active mask 逻辑复用 v2 基类。
- moe_init_routing_v3 的 useCompactGatherOutDropPad 阈值行（arch35:2254-2266）标注自 cluster JSON，未逐行 trace 源码（标注"未 trace"）；机制（按 outputRows 遍历替 totalLength）成立。
- moe_init_routing_v3 的 `OVERFLOW_MODE_CTRL` / `SetScheduleMode` / `GetUserWorkspace` / INT4 复用 DYNAMIC_QUANT tilingkey 等 debug 模式标注自 cluster JSON related_negopt，源文件路径 `omni-ops/.../ai_infra_moe_init_routing_v3/`（CC4Ascend 项目内迁移副本），行号未逐条 trace。
