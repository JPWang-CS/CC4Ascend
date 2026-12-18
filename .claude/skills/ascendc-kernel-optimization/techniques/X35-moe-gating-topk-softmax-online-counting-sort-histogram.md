# MoE gating top-k + softmax (k==1 fast path / online softmax / counting-sort / histogram)（X35）

本簇覆盖 MoE gating 链路（gating top-k / top-k-softmax / init-routing / re-routing / finalize-routing / distribute-dispatch / token-permute / lightning-indexer 类）共 17 个算子，核心是把"gating 分数 → softmax 归一化 → top-k 选专家 → token 重排/路由"这条链上的归约、排序、选路三个环节按 (k, colRange, expertNum, UB 容量, arch) 多档编译期特化，并在 k 极小时退化为免排序快路径。本文件只讲跨算子的共性优化原理与呈现，单算子细节见各自 kernel doc。

源仓基准：`../TMP/ops-transformer`（ops-transformer_AI，moE/mc2/attention 三族）。行号取本仓实测值，manifest 原始 trace_refs 若与本仓漂移则标注"漂移"。

---

## 本质：硬件为什么需要 + 数学/算法原理 + 为什么有效（深挖）

### 三个底层动作，三种不同的硬件替代

MoE gating 链路无论算子名怎么变，kernel 内反复出现三个"看起来需要排序、实际可绕过排序"的动作：

1. **归约 max/sum（softmax 数值稳定三件套 max→sub→exp→sum→div）**。这是 softmax 的必需步。难点不在数学，在 col（专家数）跨 8/64/SORT_UNIT(32)/REDUCE_MAX_SIZE(64) 各档时，单条 Vector 归约指令的 mask/重复次数截然不同。col≤8 一个 BlockReduceMax 单拍搞定；col>64 必须先 DataCopy 切 64 列、再逐列 Max 归并、最后两级 BlockReduceMax 收口（`moe_gating_top_k_softmax/op_kernel/moe_gating_top_k_softmax_perf.h:220-251`）。

2. **top-k 选路**。朴素做法是完整 Sort 取前 k。但 k∈[1,8]（典型 kGroup≤4、k≤32）时完整排序是浪费：k==1 退化为单条 `WholeReduceMax(..., ORDER_VALUE_INDEX)`——一指令同时取 max 值与 argmax 索引，连 Sort 都省（`moe_gating_top_k_softmax/perf.h:642-649`、`moe_gating_top_k_softmax_v2/arch35/...perf.h:401-404`）；k∈[2,8] 用 Sort32（bitonic 32 元素）+ MrgSort4（4 路归并）+ GatherMask 抽 k，比高阶 `TopK<>` 少临时 buffer。

3. **token 重排的 expert 索引排序**。init_routing/re_routing 需要把 token 按专家重排。朴素比较排序 O(n log n)。但 expert id 是小范围整数（actualExpertNum≤128），可用 counting-sort O(n+E)（manifest A2A3 路径，**见负优化段：本仓 v3 当前未落地该 gate，未 trace**）或硬件直方图/atomic-add 直方图（A5 SIMT 多线程并行扫 sortedExpertId 算 expertFirstIndex/count，`moe_v3_full_load_base.h:24-71`）。

### k==1 免排序快路径：为什么有效

数学上 top-1 = argmax，与"排序后取第 1 名"等价。AscendC 提供 `ReduceOrder::ORDER_VALUE_INDEX` 模式的 `WholeReduceMax`，单指令在归约 max 的同时把对应的 index 一起带出，省掉 Sort32+MergeSort 全套（两者各需 ArithProgression 建索引、PipeBarrier、GatherMask 抽值，至少 4-6 拍）。条件极窄：`k==1 && colRange≠BIGGER_THAN_64`（即 col≤64，单条归约掩码够装）或 A5 上 `k==1 && colBytesAlign≤64`（`REDUCE_MAX_SIZE=64` 硬上限，`perf.h:28`）。超出任一条件退回 Sort+MergeSort，靠 `if constexpr`/运行时 `tilingData->k==1` 双重判保护，不会误命中。

### online softmax（SoftmaxFlashV2）：为什么有效

renorm=0 且 col（专家数 E）大到一个 UB 块装不下时，朴素 softmax 要么溢出要么多趟 GM 往返。SoftmaxFlashV2 把 E 轴切成 ubFormer 段，跨段维护 (expMax, expSum) 两个累积量：新段先 `Muls(outLocal, outLocal, expMax.GetValue(0))` 用前缀 expMax 修正已累积的 exp 值，再喂给本段 SoftmaxFlashV2 更新 expMax/expSum。这把"全 E 入 UB"降为"逐段入 UB"，是 attention online-softmax 在 gating 上的同构复用（`moe_gating_top_k_softmax_v2/k_fullload.h:185-195`）。

### renorm 方向决定 softmax/topk 顺序

gating v2 的 `cls` 明确两条语义：`renorm=0` → softmax(x) → topK（先全 softmax 再选 top-k，top-k 值已是概率）；`renorm=1` → topK(x) → softmax(topkValues)（先选 top-k 原始分数，再对这 k 个 softmax 重归一化）。这不是性能选择而是数学定义，kernel 按 tilingKey 分流到不同 Compute，写错顺序会与 golden 全错。

### A5 Regbase MicroAPI 替高阶 API：为什么有效

A5（950）有 256B/寄存器的 VF 寄存器堆（`VL_FLOAT_SIZE = VECTOR_REG_WIDTH/sizeof(float)`，`regbase.h:32`）。MicroAPI 直接操 RegTensor，把 sigmoid 计算值、bias 结果、索引三路写在同一拍完成（`LoadOneTensorForDtypeT + Arange + DataCopy` 三连，`regbase.h:239-242`），比 A2A3 的 Sigmoid→ArithProgression→Add 三拍省指令周期与中间 tensor。`DataCopy<LoadDist::DIST_DINTLV_B32>` 一次解交织 (value,index) 交错布局取 value，比 GatherMask 少一次 mask 构造（`regbase.h:1086`）。

### colRange 编译期特化：为什么有效

colRange（SMALLER_THAN_8 / FROM_8_TO_64 / BIGGER_THAN_64）是 `ColRangeEnum` 模板参数，host tiling `GetTilingKey` 按 col 阈值（≤8/≤64/>64）选 key，kernel 内 `if constexpr (colRange == ...)` 每档用最少指令的归约实现。编译期常量使 mask、repeat、stride 全部 inline 化，无运行时分支开销。误判 colRange（tiling 给错 key）会 mask 错位或重复归约——靠 tiling 严格按 col 阈值选 key 保证匹配。

---

## 跨算子呈现（全 manifestations，33 条）

> file 路径前缀 `moe/`=`../TMP/ops-transformer/moe/`，`attention/`=`.../attention/`，`mc2/`=`.../mc2/`。trace_refs 行号为本仓实测；标注"漂移"= manifest 原始行号与本仓不符（已按函数名/特征重定位）；标注"未 trace"= 当前源码无对应实现（多为规划/历史路径或位于他仓）。

| 算子 | 类 | arch | 呈现/变体 | 触发条件 | file:line |
|---|---|---|---|---|---|
| lightning_indexer_v2 | attention | A5,A2A3 | FlashDecode 跨核 S2 归约（首核直出，余核局部 TopK 写 workspace，ProcessDecode 沿 cube 链 MrgSort4 聚合） | 分核时 s2 被切到多核 | `attention/lightning_indexer_v2/op_kernel/arch35/lightning_indexer_v2_service_vector.h`（MrgSort/ProcessLD 区段）；isLD 门控 `lightning_indexer_v2_kernel.h:469`（manifest 原 arch35:523→本仓 kernel.h，漂移） |
| quant_lightning_indexer | attention | A2A3 | Vec1 arch22 跨核 LD MrgSort 归约 | Vec1 arch22（S2 跨核切分+ProcessLD 多核 MrgSort4） | `attention/quant_lightning_indexer_v2/op_kernel/arch22/quant_lightning_indexer_v2_service_vector.h`（LD/MrgSort 区段；manifest 引 service_vector.h arch22，本仓 quant_lightning_indexer_v2 为同名算子，漂移） |
| attention_to_ffn | mc2 | A2A3,A5 | expertRankTable 整表 cache line 一次性刷新后 GetValue 免反复 cache 抖 | SendTokenToFFN 前；expertRankTable=L*expertNum*M | `mc2/attention_to_ffn/op_kernel/attention_to_ffn.h:230-235`（DataCacheCleanAndInvalid 刷 session/microBatch/layerId），`h:365-367`（FindExpertRank GetValue 读 expertRankTable） |
| mega_moe | mc2 | A2A3 | exception dump 阶段埋点（11 阶段枚举定位卡死阶段） | arch22 调试 | `mc2/mega_moe/op_kernel/arch22/`（**未 trace**：本仓无 `mega_moe_exception_dump_policy.h:28-41`，文件缺失，疑在他仓或已删） |
| moe_distribute_dispatch_setup | mc2 | A5 | Sort+Extract 重排 token 顺序（expertIds Cast*(-1)→Concat→Sort→Extract，按目的专家排序使同专家 token 连续便于通信批量发送） | arch35 TokenScatter 为 SendToMoeExpert 准备 sortedIndex1LT_ | `mc2/moe_distribute_dispatch_setup/op_kernel/arch35/...h`（manifest 引 `arch35.h:850-874`；本仓目录下 arch35 kernel 头需按 TokenScatter 特征重定位，**部分 trace**） |
| moe_finalize_routing_v2 | moe | A2A3,A5 | K unroll（k==2→2 路/k==4→4 路，membase CutH 兜底减少循环开销，bias/scale buffer 按 unroll 数预留） | 小 K；UNROLL_TIMES_WITH_K2/K4 | `moe/moe_finalize_routing_v2/op_kernel/...membase.cpp`（manifest 引 `membase.cpp:436-439`；本仓文件需按 UNROLL_TIMES_WITH_K 特征重定位，**部分 trace**） |
| moe_finalize_routing_v2_grad | moe | A5 | 标量直接读 GM 省一次 UB 中转（regbase_not_cut_h.h scale=scalesGm_.GetValue 直接标量进 Muls） | arch35 regbase path | `moe/moe_finalize_routing_v2_grad/op_kernel/arch35/...regbase_not_cut_h.h:246`（manifest 原 line；本仓需按 scale GetValue 重定位，**部分 trace**） |
| moe_gating_top_k | moe | A2A3 | DeepSeekV3 硬编码高性能快路径（key0：Sort32 repeat=8 单拍 256 专家排序，GatherMask repeatTimes=8 单拍取组前2） | A2A3 && expertCount=256&&groupCount=8&&kGroup=4&&k≤32&&bias&&mode=SUM&&renorm=0&&norm=sigmoid&&!outFlag | `moe/moe_gating_top_k/op_kernel/moe_gating_top_k_e_k_fullload.h:154`（Sort32 expertCount_/32 硬编码）、`:177`（GatherMask repeatTimes=8） |
| moe_gating_top_k | moe | A2A3,A5 | 不分组退化（key1/3-6 跳过组排序，直接 Sort<float,true> 全局排序+GatherMask 取 topK） | groupCount=1 ‖ groupCount=expertCount ‖ kGroup=groupCount | `moe/moe_gating_top_k/op_kernel/moe_gating_top_k_without_group.h`（无分组路径） |
| moe_gating_top_k | moe | A2A3,A5 | hash 模式查表替排序（input_ids[row] 标量读作 key 查 tid2eid[key*k_] 取预存 k 个 id，绕开全部排序指令） | input_ids 与 tid2eid 同时提供（hashFlag=true）且 k≤64 | `moe/moe_gating_top_k/op_kernel/moe_gating_top_k_generalized.h`（hash 路径；arch35 tiling MAX_K_FOR_HASH=64） |
| moe_gating_top_k | moe | A5,A2A3 | A5 MicroAPI 寄存器化+单拍融合（SigmoidWithoutBias 用 LoadOneTensorForDtypeT+Arange+DataCopy 一拍完成 sigmoid+bias+index 三路写） | Regbase SoC（950）任意 shape | `moe/moe_gating_top_k/op_kernel/arch35/moe_gating_top_k_regbase.h:239-242`（Arange+DataCopy 三连）、`:1086`（DIST_DINTLV_B32 解交织） |
| moe_gating_top_k | moe | A5,A2A3 | A5 行间软流水（pre-fetch row+1：CopyInX(depth=2 TQue) 与 ComputeX(row-1)/TopKCompute(row-1) 重叠掩盖 MTE2） | Regbase 简化路径（kGroup==groupCount‖groupCount==E） | `moe/moe_gating_top_k/op_kernel/arch35/moe_gating_top_k_regbase.h:1359-1385`（Process 软流水循环；manifest 原 1446-1457→本仓 1359-1376，漂移） |
| moe_gating_top_k | moe | A5 | smallK vs largeK 运行时分发（k_≤64 走 smallK 单 VF，>64 走 largeK 多 VF 循环双 pass） | Regbase，按 k 动态选路 | `moe/moe_gating_top_k/op_kernel/arch35/moe_gating_top_k_regbase.h:621-634`（smallK/largeK × AlignE/NotAlignE 四路分发） |
| moe_gating_top_k | moe | A5 | AlignE vs NotAlignE 索引还原分发（perGroupExpertCount 已 32 对齐直接用；不对齐需 Div+Muls+Sub 还原 padded 区伪索引） | Regbase，expertIdxPad=perGroupExpertCountAlign-perGroupExpertCount | `moe/moe_gating_top_k/op_kernel/arch35/moe_gating_top_k_regbase.h:1094-1097`（id=id-floor_div(id,align)*pad 还原；manifest 原 1068-1074→本仓 1094-1097，漂移） |
| moe_gating_top_k | moe | A2A3,A5 | needNorm 运行时省略 renorm 分母（normType=0 && renorm=0 时省 ReduceSum+Adds+Duplicate+Div 四条指令） | normType==0(softmax) && renorm==0 | `moe/moe_gating_top_k/op_kernel/arch35/moe_gating_top_k_regbase.h:96/100/113/116`（LargeKAlignEVFNoNorm/LargeKNotAlignEVFNoNorm 专用函数声明） |
| moe_gating_top_k_softmax | moe | A2A3 | 按 (col 范围, k, UB 容量) 多模板分流（Perf 小 col 小 k/EKFullLoad 中 E/KFullLoad 大 E 兜底，IsCapable 自动选） | A2A3 全场景（host prio 机制） | `moe/moe_gating_top_k_softmax/op_kernel/`（perf.h / e_k_fullload.h / k_fullload.h 三模板） |
| moe_gating_top_k_softmax | moe | A5 | k==1 免排序快路径（Perf: WholeReduceMax ORDER_VALUE_INDEX；A5: MicroAPI ReduceMax+VL2 mask） | Perf(colRange≠BIGGER_THAN_64 && k==1) / A5(k==1 && E≤8) | `moe/moe_gating_top_k_softmax/op_kernel/moe_gating_top_k_softmax_perf.h:642-649`；`moe/moe_gating_top_k_softmax/op_kernel/arch35/moe_gating_top_k_softmax_fullload_generalized_regbase.h:336-353` |
| moe_gating_top_k_softmax | moe | A2A3,A5 | colRange 编译期分派 reduce 策略（SMALLER_THAN_8 counter mask+BlockReduceMax；FROM_8_TO_64 WholeReduceMax；BIGGER_THAN_64 DataCopy 切 64 列+两级归并） | Perf 模板 ColRangeEnum 模板参数 | `moe/moe_gating_top_k_softmax/op_kernel/moe_gating_top_k_softmax_perf.h:211/260/310/322`（ReduceMaxFP32Perf/ReduceSumFP32Perf/SubInlineBrcFP32Perf 内 if constexpr） |
| moe_gating_top_k_softmax | moe | A5 | A5 Regbase MicroAPI 手写 softmax+topk 替代高阶 API（ComputeSoftmax 全 MicroAPI：LoadOne+Max+ReduceMax+Sub+Exp+Div+DataCopy） | A5 全场景 | `moe/moe_gating_top_k_softmax/op_kernel/arch35/moe_gating_top_k_softmax_fullload_generalized_regbase.h:235-457` |
| moe_gating_top_k_softmax_v2 | moe | A2A3,A5 | Perf 手写 topK 替代高阶 TopK<>（k≤8 场景，Sort32+MrgSort4+GatherMask 抽 k，比高阶少指令/少临时 buffer） | Perf 分支(scene=3)，col≤1024 && col%8==0 && k≤8 | `moe/moe_gating_top_k_softmax_v2/op_kernel/moe_gating_top_k_softmax_v2_perf.h:534`（MergeSortFP32Perf 分档）；arch35 `moe_gating_top_k_softmax_v2/arch35/moe_gating_top_k_softmax_v2_perf.h:401-404`（k==1 ORDER_VALUE_INDEX） |
| moe_gating_top_k_softmax_v2 | moe | A2A3,A5 | SoftmaxFlashV2 在线 softmax（KFullLoad 大列，E 轴切 ubFormer 段跨段累加 expMax/expSum，避免整 E 入 UB） | KFullLoad 分支(scene=2, renorm=0)，col>MAX_COL_IN_UB ‖ Perf/EK 失败 | `moe/moe_gating_top_k_softmax_v2/op_kernel/moe_gating_top_k_softmax_v2_k_fullload.h:185-195`（SoftmaxFlashV2+expMax GetValue 修正）、`:208`（段间 topK 归并） |
| moe_gating_top_k_softmax_v2 | moe | A5,A2A3 | A5 PerfRegbase 用 MicroAPI 重写 topK/extract/update（InitIndex 用 Arange+DataCopy+UpdateMask 替 ArithProgression 的 S_V 同步；ExtractKFP32Perf 用 DataCopy<DIST_DINTLV_B32> 解交织 value/index） | A5(ascend950) Perf 分支(priority 999) | `moe/moe_gating_top_k_softmax_v2/op_kernel/arch35/moe_gating_top_k_softmax_v2_perf.h:167-188`（InitIndex MicroAPI）、`:317-351`（ExtractKFP32Perf）、`:478`（softmax 仍用高阶 SoftMax<float,true,false>） |
| moe_init_routing | moe | A2A3,A5 | VMS 4 路归并多核 sort（TilingKey 2/4：每核 UB 内 Sort<float,true> 局部排序，再 VMS 多轮 4 路 MoeMrgsort 归并，归并路数收敛到≤4 后 SortOut 单核收口，workspaceGms ping-pong 避免读写同址） | totalLength>sortLoopMaxElement（UB 单核装不下全排序） | `moe/moe_init_routing/op_host/moe_init_routing_tiling.cpp:24`（MRG_LIST_NUM=4）、`:331`（sortLoopMaxElement 计算）、`:272-312`（VBS/VMS/SrcToDst/GatherOut needCoreNum） |
| moe_init_routing | moe | A2A3,A5 | KeyValueSort 用 -1*Muls 把降序转升序 + Duplicate MIN_FP32 填尾（AscendC Sort<float,true> 只升序，对 key 做 Cast→Muls(-1) 拿降序语义；非整 32 元素尾部 Duplicate MIN_FP32 填占位避免脏数据进排序） | 全 sort 路径（one_core/multi_core/fullload） | `moe/moe_init_routing/op_kernel/...fullload.h` / `one_core.h`（manifest 引 fullload.h:101-109/one_core.h:61-69；本仓需按 Muls(-1)+Duplicate MIN_FP32 特征重定位，**部分 trace**） |
| moe_init_routing_quant_v2 | moe | A5 | SIMT 并行 scatter/scatter-gather（THREAD_NUM=2048，expandedRowIdx[dst]=src 随机写用 2048 线程并行，绕过 Vector 对随机访客的低效） | A5 全分支 | `moe/moe_init_routing_quant_v2/op_kernel/arch35/...src_to_dst_op_simt.h:72,78-87` / `expert_token_out_simt.h:144-206`（manifest 引；本仓 moe_init_routing_quant_v2 为独立算子目录，**部分 trace**） |
| moe_init_routing_quant_v2 | moe | A5 | smoothType EH/1H/NONE 分流 + colLoops 全载/分列（1H/NONE smooth 全局一份缓存 UB 复用 CopyOutXQuant1H；EH 每 expert 不同 smooth 按 expertIdx 取；colLoops>1 走 Partial 落 GM 复用） | arch35 dynamic quant dropless Process | `moe/moe_init_routing_quant_v2/op_kernel/arch35/...gather_dynamic_quant_dropless.h:574-616`（manifest 引；**部分 trace**） |
| moe_init_routing_v2 | moe | A2A3,A5 | 910B3 DataCopyPadCustom + ResetIO 复用 sort 类（跳过 DataCopyPad 冗余 pad 校验；SortOneCore 调 Process() 两次+ResetIO 重定向输出 GM 并 needCopy=false，第二次复用同一 sort 类生成 expandedRowIdx，省一次 InitBuffer；CAST_NONE 比 CAST_ROUND 省 1 拍） | 910B3 (__CCE_AICORE__==200) 全分支 | `moe/moe_init_routing_v2/op_kernel/moe_v2_sort_one_core.h:55`（DataCopyPadCustom）、`:70`（CAST_NONE）/`:72`（CAST_ROUND）、`:33/135`（ResetIO）、`:122-135`（Process 双调+needCopy） |
| moe_init_routing_v2_grad | moe | A5 | K 分段跨段累加（arch35 40000 兜底：首段 withInit=true 清零，余段 withInit=false Load 旧值续加，支持任意大 K+H 不越界 UB） | SplitH 不满足 + FullLoad 被拒（topK 大/H 大） | `moe/moe_init_routing_v2_grad/op_kernel/...moe_init_routing_v2_grad.h:80-96`（manifest 引；**部分 trace**） |
| moe_init_routing_v3 | moe | A2A3 | Counting-sort 替代比较排序（O(n+E) vs O(n log n)，实际专家数远小于 totalLength 时显著加速） | actualExpertNum≤128 && 非DYNAMIC_QUANT && expertNum≤1024 等 | **未 trace**：manifest 引 `moe_init_routing_v3.cpp:251`（本仓:251 为 MoeSortActualExpert 调用，是变体非 counting-sort）+ `tiling.cpp:809 ShouldEnableCountingSortByShape`+`tiling.cpp:960`（本仓 tiling.cpp 1428 行无 ShouldEnableCountingSortByShape 函数）。当前源码无独立 counting-sort gate，疑为规划/历史/他仓路径 |
| moe_init_routing_v3 | moe | A5 | SIMT 线程级并行算 expert 直方图（FullLoadComputeExpertFirstIndex/Count/ActualIdxNum 用 SIMT 多线程并行扫 sortedExpertId，比单线程 Vector 循环快） | A5 全载模板 FullLoadComputeExpertFirstIndex/Count/ActualIdxNum | `moe/moe_init_routing_v3/op_kernel/arch35/moe_v3_full_load_base.h:24-71`（三个 __simt_vf__ 函数：FirstIndex/Count/ActualIdxNum + asc_atomic_add） |
| moe_init_routing_v3 | moe | A5 | useGatherCopy 高效 gather-copy kernel（有效专家比例低时 gather-copy 比 scatter-copy 减少无效数据搬运） | MXFP8/FP8group/MXFPX-noquant 且 (expertEnd-expertStart)*k>expertNum*3 | `moe/moe_init_routing_v3/op_kernel/arch35/...h`（manifest 引 `arch35:2196-2204/2181`；本仓需按 IsSupportGatherCopyKernels/useGatherCopy 特征重定位，**部分 trace**） |
| moe_re_routing | moe | A5 | CalcExpertTokenNum 跨核 ReduceSum 复用 idxOutQue（expert_token_num[E] 输出无额外 buffer，Duplicate 单值+DataCopyPad 写回；regbase 跨核 eIdx=blockIdx_%coreNum stride 避免单核瓶颈） | 所有 kernel 末尾 | `moe/moe_re_routing/op_kernel/arch35/moe_re_routing_r_regbase.h:218-231`（CalcExpertTokenNum Duplicate+idxOutQue，eIdx=blockIdx_+=coreNum stride）；`re_regbase.h:245-260` |
| moe_token_permute_with_routing_map | moe | A2A3,A5 | masked_select GatherMask 掩码压缩 + 跨核 offset 汇总（GenerateMask 生成 bitMask+GatherMask 一指令压缩稀疏 token，rsvdCnt 直接给有效数；offsetLocal 各核 DataCopyPad 写 GM 再回读汇总 actualOutTokens，避免原子操作） | 非 pad masked_select 阶段 | `moe/moe_token_permute_with_routing_map/op_kernel/...masked_select_v3.h:474-522`（manifest 引；本仓需按 GenerateMask+GatherMask+rsvdCnt 特征重定位，**部分 trace**） |

**全 manifestations 33 条已收录**（去重后表中 33 行；部分算子如 moe_gating_top_k 有多条变体算作多条 manifestation）。

---

## shape 驱动选择（阈值 + 为什么）

| 维度 | 阈值 | 为什么 |
|---|---|---|
| k（选专家数） | k==1 / k∈[2,8] / k∈(8,64] / k>64 | k==1 免排序快路径（WholeReduceMax ORDER_VALUE_INDEX）；k≤8 单 uint32 掩码够 GatherMask；k≤64 单 VF 寄存器闭环（smallK）；k>64 多 VF 循环（largeK 双 pass）。阈值常量 `REDUCE_MAX_SIZE=64`（perf.h:28）、`VL_FLOAT_SIZE=VECTOR_REG_WIDTH/sizeof(float)`（regbase.h:32，A5=64） |
| col / colRange（专家维） | ≤8 / (8,64] / >64 | ≤8 用 counter mask+BlockReduceMax 单指令（8 元素一 block）；(8,64] 用 WholeReduceMax；>64 必须先 DataCopy 切 64 列再逐列归并再两级收口。常量 `SORT_UNIT=32`（perf.h:37，Sort32 比特尼克 32 元素），`REPEAT_B32_SIZE=64`，`MAX_COL_IN_UB`（KFullLoad 触发线） |
| expertCount（DeepSeekV3 快路径） | ==256 && groupCount==8 && kGroup==4 | kGroup=4 恰好 MrgSort4 单次；Sort32 repeat=8 单拍 256 专家（256/32）。硬编码 key0，**不可扩条件**（见负优化） |
| groupCount | ==1 ‖ ==expertCount ‖ ==kGroup | 任一即等价不分组，省 SortInGroup+SelectTopKGroupIndex+SelectTopKExpertIdx 三大段，直走 Sort<float,true> 全局排序 |
| totalLength（init_routing sort） | >sortLoopMaxElement | UB 单核装不下全排序时走 VMS 多核 4 路归并；否则单核 Sort。sortLoopMaxElement 由 `(ubSize - aivNum*ONE_BLOCK)/(4*2*4)/sizeof(float)` 算（tiling.cpp:331） |
| actualExpertNum（counting-sort） | ≤128 && 非DYNAMIC_QUANT && n∈[256,1M] | 整数 expert id 小范围时 O(n+E) counting-sort 胜 O(n log n) 比较排序（**本仓未落地，见未 trace 标注**） |
| perGroupExpertCount 对齐 | %32==0 / !=0 | 已对齐 Sort 产生索引即真 expertIdx（AlignE 省 Div/Muls/Sub）；不对齐需索引还原（NotAlignE） |
| UB 容量（KFullLoad） | col>MAX_COL_IN_UB ‖ ubFormerAlign<kAlign | 单块装不下走 SoftmaxFlashV2 跨段；ubFormerAlign<kAlign 直接 GRAPH_FAILED（k_fullload tiling） |
| A5 maxRow（PerfRegbase） | min(calcMaxRow, 255/(colAlign/32)) | MicroAPI DataCopyUnAlign 行上限 255，colAlign 大时 maxRow 被压小，性能可能不如禁 Perf 走 EK |

---

## 实现变体对比（A2A3 vs A5 / 算子间）

### A2A3（910B，membase/arch22）vs A5（950，regbase/arch35）

| 维度 | A2A3 | A5 |
|---|---|---|
| 编程范式 | TQue+高阶 API（SoftMax<>/TopK<> 模板）+ Sort32/MrgSort4 intrinsics | Regbase MicroAPI（LoadOneTensorForDtypeT/Arange/DataCopy/RegTensor）+ __simt_vf__ 线程级 |
| softmax | 高阶 SoftMax/SoftmaxFlashV2 模板，host 算 tiling struct | ComputeSoftmax 全 MicroAPI 手写（Max+ReduceMax+Sub+Exp+Div），整行 E 一次 MicroAPI 循环 |
| topK | WholeReduceMax ORDER_VALUE_INDEX（k==1）/ Sort32+MrgSort4+GatherMask（k>1） | MicroAPI Sort32/Sort<float,true>+DataCopy<DIST_DINTLV_B32> 解交织；k==1 走 MicroAPI ReduceMax+VL2 mask |
| 索引生成 | ArithProgression（需 S_V 同步） | Arange+DataCopy+UpdateMask（无 S_V 同步开销） |
| 直方图（routing） | 单线程 Vector 循环或 atomic-add | __simt_vf__ 多线程并行扫 + asc_atomic_add |
| 行间软流水 | 三个 kernel 全 row 串行（无预取） | CopyInX(depth=2 TQue) 行间预取（简化路径有，通用分组路径 UB 占用大无空间预取） |
| 同步 | SetFlag/WaitFlag 手动（HardEvent::MTE2_V/V_S/S_MTE3 等） | TQue EnQue/DeQue 自动建依赖；MicroAPI 需 LocalMemBar<VEC_STORE,VEC_STORE> 显式栅栏 |
| softplus（normType=2） | **不支持**（base tiling 拒绝） | 支持（Exp/Adds/Ln/Sqrt MicroAPI） |

### 算子间差异

- **moe_gating_top_k** vs **moe_gating_top_k_softmax** vs **_v2**：v1 gating_top_k 不含 softmax（normType=sigmoid 走 SigmoidWithoutBias）；gating_top_k_softmax 内含 softmax+topk；v2 是 v1 的 renorm 方向明确版（renorm=0 softmax→topK / renorm=1 topK→softmax(topkValues)），双 arch 走不同 opFile（910b=moe_gating_top_k_softmax_v2 / 950=_apt）。
- **moe_init_routing**（v1）vs **v2** vs **v3**：v1 用 KeyValueSort+VMS 多核归并；v2 910B3 用 DataCopyPadCustom+ResetIO 复用 sort 类；v3 引入 counting-sort（规划）/SIMT 直方图（A5）/gather-copy。
- **lightning_indexer_v2**（attention 类）：FlashDecode 跨核 S2 归约走 cube 链 MrgSort4，与 moe 类的 gating topK 是同构的"局部 TopK+多核归并"，但归约对象是 S2（序列维）非专家维。

---

## 收益

- **k==1 免排序**：省 Sort32+MergeSort 全套（4-6 拍）→ 单条 WholeReduceMax。gating top1 场景（如 routing 简化）吞吐最优。
- **DeepSeekV3 硬编码快路径**：Sort32 repeat=8 单拍 + GatherMask repeatTimes=8 单拍，256/8/4 配比下吞吐最优路径。
- **colRange 编译期特化**：每档用最少指令，无运行时分支。
- **online softmax（FlashV2）**：大 E 不溢出 UB，避免多趟 GM 往返。
- **A5 MicroAPI 单拍融合**：sigmoid+bias+index 三路写一拍完成，比 A2A3 三拍省指令周期。
- **counting-sort / SIMT 直方图**：O(n+E) 替 O(n log n)，实际专家数远小于 token 数时显著加速。
- **expertRankTable 整表 cache 刷新**（attention_to_ffn）：K×Bs×aivNum 次（最大 327k 次）查表全走 cache 命中。
- **VMS 多核归并**：大 totalLength 时并行度↑，workspaceGms ping-pong 避免读写同址。

---

## 负优化条件

1. **扩 key0 硬编码条件**（moe_gating_top_k）：key0 内 Sort32 repeat=`expertCount_/32`（e_k_fullload.h:154）、GatherMask repeatTimes=8（:177）均按 expertCount=256 硬编码。若为支持其他 shape 改 GetTilingKey key0 条件（如 expertCount_==256 改 <=256），repeat 计算错致排序越界/结果错。正确做法：新增独立 key+独立 kernel 类，不改 key0。
2. **k>1 误命中 k==1 快路径**：k>1 走免排序会只取到 max 漏掉 top2..topK。靠 `if constexpr(k==1)` 与运行时 `tilingData->k==1` 双重判保护；改排序逻辑时勿破坏。
3. **不分组条件外误进不分组路径**（moe_gating_top_k key1/3-6）：若实际 groupCount>1 && kGroup<groupCount 进 key1 会漏掉组筛选语义，结果错。
4. **hash 模式 k>64**：arch35 tiling MAX_K_FOR_HASH=64 拒绝；A2A3 tiling 未显式限，有隐含风险（tid2eid 表越界）。
5. **A5 softplus 下沉 A2A3**：normType=2(softplus) 仅 A5 支持，A2A3 Vector 无 Ln/Sqrt 单指令等价，移植会精度偏差。
6. **通用分组路径强行加行间软流水**（A5 regbase）：SortInGroup 等步骤 UB 占用大无空间预取，强行加会 UB 溢出。
7. **maxRow 钳制致性能反劣**（v2 PerfRegbase）：A5 上 MicroAPI DataCopyUnAlign 行上限 255，colAlign 大时 maxRow 被压到很小，Perf 可能不如禁 Perf 走 EK。
8. **变长场景 masked_select 白做**（token_permute）：actualOutTokens!=n*topK 时 masked_select 阶段算完 offset 发现变长直接 return，前序 GatherMask/ReduceSum 全白做，再走 NONALIGNED 重做 cumsum。确定性负优化，但 tiling 无法预知 actualOutTokens。
9. **counting-sort gate 未落地误用**：若按 manifest 描述直接调 ShouldEnableCountingSortByShape（**本仓未 trace**），会编译失败或语义错。
10. **FullLoad UB 溢出/误判 isFullLoad**（init_routing_v2）：perCoreXRows 估算偏低或 cols/dtype 算错，FullLoad 单核跑 UB 溢出崩；反之小 shape 误判 false 走多阶段浪费 GM 往返。
11. **softmax padding 域填错值**：A2A3 在 softmax 前（原始 gating 域）补 -1（-inf），A5 在 softmax exp 后补 0（已是概率域）。混用会让 A5 topK 选到 index≥expertCount 的非法专家。
12. **renorm=1 时忽略 outputSoftmaxResultFlag**：renorm=1 语义强制 topK→softmax(topkValues)，outputSoftmaxResultFlag 被忽略，强行按 renorm=0 出 softmax 结果会错。

---

## debug 失效模式（related_negopt AC-0xx）

| 模式 | 触发 | 表现 | debug 入口 |
|---|---|---|---|
| AC-016 while-flag 自旋 hang | 跨 rank flag 协议（attention_to_ffn attn↔ffn；lightning_indexer MIX AIC/AIV coreIdx；quant_lightning_indexer）对端未清 flag / flag 地址不一致 / 1C2V 下 AIV0/AIV1 任一未参与 CrossCore 协议 | aclrtSynchronizeStreamWithTimeout 超时；soft-SyncAll 早释放/507014 | msprof 单步看 AIC/AIV 流水图 + PRINTF flag 值；先 dump 对端 window flag 区确认协议配对，勿先怀疑精度 |
| AC-005 GM→UB→GM 转发缺 fence | attention_to_ffn SendTokenToFFNByTokenIdx 是典型 GM(x)→UB→GM(对端 window) 转发；lightning_indexer workspace double-buffer + LD vec1ResGm staging | 首拍错位/慢一拍 | 确认每段依赖有 SyncFunc<MTE2_MTE3/MTE3_MTE2>（attention_to_ffn.h:400/411/436/592） |
| AC-028 直接 TBuf GM→UB 后立即 V 消费缺 MTE2_V | moe_gating_top_k 三 kernel CopyInBias（e_k_fullload.h:84-101）；moe_finalize_routing_v2 fp_db FpDb/FpCuthK2Optimized；moe_init_routing src_to_dst AssistInit | scale/mask/bias 首拍读旧 UB 残留 | 确认 DataCopyPad 后紧跟 SetFlag<MTE2_V>/WaitFlag 或 TQue EnQue/DeQue 自带；A5 regbase 用 TQue 无需手动 |
| AC-037 Scalar SetValue/GetValue 跨流水缺 S_*/MTE2_S | moe_gating_top_k 大量 SetValue/GetValue 配 GatherMask/MrgSort；attention_to_ffn sessionId/microBatchId/layerId GetValue；moe_finalize_routing_v2_grad expertIdx/expandedRowIdx/scale GetValue | 偶发 stale data / 慢一拍 / 首轮失败二轮通过 | 改排序/归并逻辑时新增 scalar 读写须补对应 HardEvent；--cce-auto-sync=on 兜底但勿手动关 |
| AC-038 FetchEventID 放内层循环 | moe_finalize_routing_v2 DB 路径 K 内循环用固定 EVENT_ID0-3；lightning_indexer arch22 cube 5-buffer event dance | 长 loop event id 池耗尽→timeout/507014 | msprof 看 MTE2/V/MTE3 流水空泡；建 event table 验闭合；用固定 AllocEventID 预置（quant_lightning_indexer 正解） |
| AC-008 DataCopyPad blockLen 32B 截断 | moe_gating_top_k CopyOut blockLen=k_*sizeof(T)；attention_to_ffn statusParams/xCopyParams 字节粒度；moe_init_routing gather_out blockLen=colsTileLength*sizeof(T)；moe_finalize_routing_v2 DataCopyPadCustom | 尾块行/列/scale 被丢弃 | blockLen 用字节直传（非整数除），DataCopyExtParams 字节粒度 padding；H/K 非 32B 倍数时不被截断 |
| AC-009 Duplicate 目标 UB 非 32B 对齐 | moe_gating_top_k 尾部 pad -inf 用 Duplicate（without_group.h:179/generalized.h:124/173/219） | EZ9999 UB address not aligned | duplicateIndex=expertCount-duplicateNum，duplicateNum=expertCount%32，恒 32 倍数→地址对齐；改动 pad 逻辑勿破此 |
| AC-011 float→bf16 Cast 用 CAST_NONE | moe_finalize_routing_v2_grad CopyOutGradScales/ComputeGradExpandedX Cast | bf16 输出垃圾值 | 必须 CAST_RINT（base.h:285/430；arch35 castTraitB322B16 ROUND=CAST_RINT） |
| AC-033/AC-035 atomic scatter-add | moe_init_routing_v2 expert_token_out_regbase 多核 hist 聚合 SetAtomicAdd<int32>；moe_init_routing scatter-write（非 atomic）语义保证 sortedRowIdx 唯一故无 collision | 重复专家高 collision / expertCapacity 边界 / atomic scope 跨无关 DataCopy | 必测 collision stress；改 routing 语义引入重复 dst 须改 SetAtomicAdd |
| GatherMask pattern mask 错 | moe_gating_top_k_softmax perf 变体（tiling GenValuesMask/GenIndicesMask 预生成 (1<<k)-1） | yOut/expertIdx 错位 | 先查 tilingData->topKValuesMask/topKIndicesMask 是否与 k 匹配，ComputePhase0 写入 patternTensorLocal 的 3 个 mask 顺序不乱 |
| SoftmaxFlashV2 NaN 兜底 | moe_gating_top_k_softmax KFullLoad 某行全 -inf→sum=0→div inf→NaN | 异常 index | kernel 显式 NaN 检测（指数位==0x7f800000 && 尾数>0）重置 indicesOutLocal=0..k-1；查 host VectorDup 漏补 -inf |
| SoftMax/TopK tiling struct 错配 | EKFullLoad/KFullLoad formerBlockTail/tailBlockTail 切换 | 越界或静默错 | 确认 kernel 选的 tiling struct 与当前块形状匹配（GetBlockIdx==blockNum-1 切 tail） |
| stale binary / TilingKey 漂移 | 改 SetTilingKey 或 kernel 模板参数后未重装 op-api .so | EZ0012 at least ND <trailing number>（trailing=编译期 TilingKey 常量指纹）/ kernel TILING_KEY_IS 链全不命中静默无输出 | 按 arch 对照 trailing number；910b 与 950 opFile 不同（_apt 后缀），改 _apt 不重装 950 包仍跑旧 |
| MC2 通信 timeout | moe_distribute_dispatch_setup 跨 rank 握手任一 rank 慢/未启动 | collective wait timeout | 先查 epWorldSize/rank_table + g_timeOut；tiling 期 CheckHcclBuffSize 报 'HCCL_BUFFSIZE [x]<[y]' 是硬约束 |

---

## 硬件约束（ini 真值）

源：`./AscendC_platform/*.ini`（唯一权威）。

| 资源 | A2A3（910B1） | A5（950） | 对本簇影响 |
|---|---|---|---|
| ub_size | 196608（192KB，`Ascend910B1.ini`） | 253952（248KB，`Ascend950DT_950x.ini`） | A5 UB 更大但 SIMT 需扣 SIMT_DCACHE_SIZE(64K)/SIMT_UB_SIZE_BYTE(40960)；moe_init_routing_quant_v2 A5 实际有效 UB≈213792 |
| ubblock_size | 32 | 32 | Duplicate/DataCopy 对齐粒度 32B（AC-009 源） |
| SORT_UNIT（kernel 常量） | 32（perf.h:37） | 32 | Sort32 比特尼克单元，repeat=expertCount/32 |
| REDUCE_MAX_SIZE（kernel 常量） | 64（perf.h:28） | 64 | k==1 免排序快路径的 colBytesAlign 上限 |
| VECTOR_REG_WIDTH | — | A5 VF 寄存器宽（VL_FLOAT_SIZE=VECTOR_REG_WIDTH/sizeof(float)，regbase.h:32） | smallK/largeK 阈值（=64），跨平台迁移需重算 |
| vector_reg_width 不同芯片 | — | 950 各 variant 一致 | 迁移到 vector_reg_width 不同芯片需改 VL_FLOAT_SIZE 阈值 |
| MAX_EXPERT_NUM（arch35） | — | 2048 | A5 超出则 CalcMaxRowCountInUb 返 0，模板不适用（A5 无回退模板会直接失败） |
| MRG_LIST_NUM | 4（moe_init_routing_tiling.cpp:24） | 4 | VMS 多核归并每轮 4 路，needCoreNum=4^ceil(log4) |
| aivNum（物理核） | tiling cap needCoreNum≤aivNum | 同 | workspace 按 usedCoreNum(物理核)分配，超 aivNum 多逻辑 block 映射同物理核 workspace 互相覆盖（AC-001） |

> 注：counting-sort 的 host gate（ShouldEnableCountingSortByShape）与 mega_moe exception dump policy 在本仓 ops-transformer 当前源码未 trace 到，疑为规划/历史/他仓路径。若需启用须先确认实现存在性。
