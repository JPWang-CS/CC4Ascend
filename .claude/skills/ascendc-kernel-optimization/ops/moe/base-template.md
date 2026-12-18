# MoE 类 base 模板（深度版）

以 `moe_init_routing_v2` 为骨架基准，整合 13 个 MoE 类算子的 per_branch_trace：`moe_init_routing` / `moe_init_routing_v2` / `moe_init_routing_v3` / `moe_init_routing_quant_v2` / `moe_init_routing_v2_grad` / `moe_finalize_routing_v2` / `moe_finalize_routing_v2_grad` / `moe_gating_top_k` / `moe_gating_top_k_softmax` / `moe_gating_top_k_softmax_v2` / `moe_re_routing` / `moe_token_permute_with_routing_map` / `moe_token_unpermute_with_routing_map_grad`。

trace 真源：`ops-transformer_AI/moe/${op}/op_kernel/` 与 `op_host/op_tiling/`。

选 `moe_init_routing_v2` 作基准理由：它最完整地体现 MoE 类「sort + scatter/gather + 多核归并 + UB 装载分级」四段范式，A2A3/A5 双轨齐全，是 `init_routing` / `init_routing_v3` / `quant_v2` 的母算子；其 FullLoad→OneCore→MultiCore→RegBase+Simt 分级是 MoE 类的核心分流骨架。

## 数学本质（优化出发点）

MoE 类算子围绕「路由索引计算 + token 行重排」展开，按计算负载分三族：

| 族 | 代表算子 | 数学本质 |
|---|---|---|
| routing sort+gather | init_routing(_v2/_v3/_quant_v2) | 按 expertIdx 升序 keyValueSort → srcToDst 反演（expandedRowIdx[sortedRowIdx[i]]=i）→ 按 rowIdx gather x 行 |
| routing 反向 grad | init_routing_v2_grad / finalize_routing_v2_grad | 按变长路由索引做带条件归零的 K 路 ReduceSum（gradX_i=Σ_{t=0..topK} gradExpandedX[expandedRowIdx[i*topK+t]]）|
| gating top-k | gating_top_k(_softmax/_softmax_v2) | 逐行 reduce（softmax/sigmoid/softplus）+ 逐行排序/选择（Sort32+MrgSort4+GatherMask）|
| finalize/re-routing | finalize_routing_v2 / re_routing | gather + elementwise 累加 + scatter（finalize）；二维前缀和算偏移 + gather/copy（re-routing）|
| token permute | token_permute / token_unpermute_grad | masked_select(Gather) + 多路归并排序 + index_copy |

核心矛盾：
1. **随机访存主导**——sort/gather/scatter 全是按索引随机读写 GM，cube 用不上，瓶颈在 MTE2/MTE3 带宽与 UB 复用，而非算力。
2. **UB 容量分级**——能否整行/整 E/整 K 一次入 UB 决定模板形态：全载（FullLoad/FullLoadQuant）省 GM 往返；放不下退化到分轴（CutH / SplitK / SplitH / 多 K 分块）。
3. **A2A3 与 A5 异构**——A2A3（membase，TQue/TBuf + Sort/MrgSort4 高阶 API + scalar 循环反演）；A5（regbase，MicroAPI RegTensor + SIMT `__simt_vf__` 线程级 scatter + `dhistv2/chistv2` 硬件直方图指令），两套范式并存且互斥。
4. **稀疏度/容量分流**——activeNum（active 模式）、expertCapacity（dropPad 模式）、numOutTokens（变长 masked_select）让索引维度从「连续可批量」退化为「带条件跳过/归零」，触发 SmallActiveRow / WithCapacity / NONALIGNED 子分支。

## A2A3 base pipeline 结构（membase）

### 四段串行范式（init_routing_v2 为代表）

```
SortPipe  →  ExpertTokenPipe  →  SrcToDstPipe  →  GatherPipe
(TQue<TPosition::VECIN/OUT,1>)  (scalar GetValue/SetValue 循环)
```
每段独立 TPipe + Destroy，段间靠 workspace GM 传递中间结果（expandedExpertIdx/expandDstToSrcRow/sortedRowIdx 全在 workspace），非流水（init_routing_v2.cpp:206-265 generic / :153-205 910B3）。

- **Sort 段**：KeyValueSort 用 float 作 key——expertIdx int32→Cast float→Muls(-1) 把降序转升序（Sort<float,true> 仅升序），尾部非整 32 用 `Duplicate MIN_FP32` 填占位（moe_common.h）。
- **ExpertToken 段**：scalar GetValue 逐元素循环统计/cumsum 专家 token 数（A2A3 expert_token_out.h:154-184）。
- **SrcToDst 段**：反索引 expandedRowIdx[dst]=src 用 `assist[256]` GM 常量表 + Adds offset 生成基址，比 ArithProgression 标量循环省指令（src_to_dst_op.h:63-74）。
- **Gather 段**：按 indicesLocal.GetValue(row) 散读 x 行散写 expandedX，`BUFFER_NUM=2` 双缓冲（gather_out.h:24）。

### 多核 4 路归并（VBS+VMS+SortOut）

`totalLength > sortLoopMaxElement` 时切多核（init_routing_v2 tiling.cpp:599/607）：
- **VBS**：每核先 UB 内 `Sort<float,true>` 局部排序，结果写 workspaceGms[2] ping-pong（read-after-write 消除）。
- **VMS**：多核 4 路 `MoeMrgsort` 归并，`needCoreNum=4^ceil(log4)` 对齐 MRG_LIST_NUM=4（multi_core.h:226-261，SyncAll 每轮）。
- **SortOut**：单核 `MoeMrgsortOut` 收口（multi_core.h:263-276）。

### 事件驱动三段（finalize/gating/grad 类）

`MTE2(DataCopyPad)→V(Cast/Add/Muls/ReduceSum)→MTE3(DataCopyPad)` 显式 `SetFlag/WaitFlag<HardEvent::MTE2_V/V_MTE2/V_MTE3/MTE3_V/MTE3_S>`（finalize_routing_v2_grad base.h:161-210）。finalize 用 `PARALLEL_NUM=2` + 4 个 EVENT_ID(0-3) 跑 K 内 ping-pong（V_S→S_MTE2→MTE2_V）掩盖 gather 延迟（fp_db.h:283-379）。

## A5 base pipeline 结构（regbase）

### AIV-only + MicroAPI/SIMT 双范式

A5 全 MoE 算子 `if (g_coreType == AIC) return`（AIV-only），任务类型恒 MIX_AIV_1_0。A2A3 无 cube 亦同。

- **MicroAPI 范式**：`__VEC_SCOPE__` + `RegTensor<float>` + `LoadOneTensorForDtypeT/StoreOneTensorForDtypeT/DataCopy/Arange/UpdateMask`，`LocalMemBar<VEC_STORE,VEC_LOAD>` 显式栅栏（finalize_routing_v2 base.h:312；gating regbase.h）。
- **SIMT 范式**：`__simt_vf__` + `asc_vf_call<ComputeSimt>` + `LAUNCH_BOUND(THREAD_NUM=2048)`，每线程 `stride=blockDim.x` 遍历，专攻 scatter/scatter-gather（src_to_dst_op_simt.h:78-88）。

### 硬件直方图（A5 独有，dhistv2/chistv2）

expertNum<=256 时用 MicroAPI 硬件直方图指令单条统计 256 bin：
- `DHist`（count）替代 scalar 计数循环
- `CHist`（cumsum）替代 scalar 累加循环
- `EXPERT_NUM=256` 是 dhistv2 reg 容量上限（regbase.h:24/25），超 256 退回 Simt scalar
- 配合 `SetAtomicAdd<int32_t>` 多核聚合（expert_token_out_regbase.h:117-218）

### 三级 UB 全载判定（finalize_routing_v2 arch35.cpp:987-1005 为典型）

`IsCapable` 由粗到细试三级粒度：
```
IsRowKHFullLoad:924  totalSize <= ubSize            # row×K×H 全载
IsKHFullLoad:948      DOUBLE_BUFFER*(kHAligned+...)  # K×H 全载, row 分块
IsHFullLoad:971       DOUBLE_BUFFER*(hAligned*...)   # 仅 H 全载, K 切块
都不满足 → SPLIT_H(H 也切)
```
Key = base(10000/20000/30000/40000) + dropPadMode offset(0/10/20/30) + scaleDtypeKey(0/1/2)（arch35.cpp:1007-1029）。gating 用 CalcMaxRowCountInUb 减每 loop 行数而非换 kernel。

### A5 Sort/MrgSort 容量翻倍

```
mrgSortListMaxElement: A2A3 = 2040 → A5 = 2048
SIMT_UB_SIZE_BYTE     : A5 = 40960（40KB 预留 SIMT 线程 local mem）
availUbSize_          : ubSize - 40960 ≈ 213792B
```
init_routing tiling.cpp:127-130：regbase 时 `ubSize -= SIMT_UB_SIZE_BYTE`。

### A5 二维分核（re_routing 独有）

`rankNums < MIN_RANK_NUM(5) && expertNum != 1` 时 2D 分核：
```
blockNumR = ceil(rankNums, coreNum)
blockNumE = min(coreNum/blockNumR, expertNum)
总核 = blockNumR * blockNumE
```
（re_tiling.cpp:39-55）。rank 多或 expert=1 退回单轴按 rank（r_tiling.cpp:38-49）。

## buffer 约定

### UB 全载预算公式（跨算子）

```
sortLoopMaxElement = (ubSize - aivNum*32) / (4*2*4) / 32*32   # 单核 sort 容量
  A2A3(910B): ubSize=196608, aivNum=48 → ≈6000 elem
  A5(950):    ubSize=253952-40960, aivNum=16 → ≈6656 elem
hiddenPrePart   = (ubSize - reserve) / elementTotalSize / 32*32   # 单行 H 切片
```

### 双缓冲/三缓冲/手工 Db

- **真 TQue DOUBLE_BUFFER=2**：A5 regbase 全类、A2A3 gather_out、gating EKFullLoad（一行 E 进 UB/2 时）、Perf（恒 DB_BUFFER_NUM=2）。
- **手工 TBuf ping-pong（A2A3 finalize）**：skip1/skip2/scales/expert/out 走 TQue depth=1；expandedPermutedRows/bias 走 raw TBuf Db0/Db1 手工双缓冲（fp_db.h:46-56）。
- **BF16 triple buffer**：BF16 因升 FP32 计算乘 `TRIPLE_BUFFER_V2=3`（finalize membase.cpp:25,484-488）。
- **fixed event id 表（grad 类）**：finalize_routing_v2_grad 不分 key 用 4 个 EVENT_ID(0-3)；init_routing_v2_grad prob_not_none_drop_pad_false 用 8 个 event id(0-7) 分配给 4 类 buffer 各 2 个 ping-pong（:65-69）。

### workspace GM ping-pong（多核归并）

`workspaceGms[2]` 双 GM ping-pong，`srcWsIndex` 在 [0]/[1] 间翻转消除 read-after-write 停顿（init_routing multi_core.h:47/195/255；token_permute moe_sort_multi_core.h:228/299）。

### 二分树 K 路归约 buffer（init_routing_v2_grad arch22）

`binaryAddBufferNum` 随 K 自适应：
- K>=128：64 槽满二分树（exp=6）
- K<128：`2^(floor(log2 K)-1)`
- baseStride=2 偶奇两路交错预取（base.h:94,131-145）

## 硬件规格参考（已 trace ini）

| SoC | ai_core_cnt | AIV | L1 | UB | 用途 |
|---|---|---|---|---|---|
| Ascend910B1（A2A3 arch22） | 24 | 48 | 512KB | 196608B(192KB) | membase 母算子基准 |
| Ascend910B3（A2A3 arch22，`__CCE_AICORE__==200`） | — | 40 | — | 196608B | DataCopyPadCustom + ResetIO 子分支 |
| Ascend910_93（A2A3 arch22） | — | — | — | 196608B | 同 membaseCfg |
| Ascend310P3（arch22 `__NPU_ARCH__==2002`） | 8 | 8（无独立 AIV） | — | 262144B（kernel 用 245760） | gating_softmax FP16-only 子分支 |
| Ascend950DT_950x（A5 arch35/DAV_3510） | 8 | 16 | 512KB | 253952B(248KB) | regbase 母算子基准；effective UB≈213792（减 SIMT 40KB）|
| Ascend950PR_9599（A5 arch35） | 36 | — | — | — | finalize_routing_v2 支持 |

关键常量（trace 自源）：
- `vector_reg_width=256B`（950x.ini）→ `VL_FLOAT32_SIZE = 256/4 = 64`（regbase.h:32）
- `ONE_REPEAT_SORT_NUM=32`（gating Sort32 repeat 单位）
- `ONE_BLK_SIZE=32B`（A2A3 对齐粒度）/ `GetUbBlockSize()=32`（A5）
- `BATCH_COPY_EXPERT_NUM=4`（finalize KHFullLoad K 全载上限，arch35.cpp:63）
- `BOUND_K_V2=256`（finalize K 分块阈值，membase.cpp:426）
- `NETWORKSIZE2_V2=5120`（finalize OptimizedCutH 硬编码 LLM hidden，membase.cpp:645）
- `HIST_REGBASE_MAX_EXPERT_NUM=256`（dhistv2 reg 容量上限）
- `SCATTER_MODE_MAX_K=6`（init_routing_v2 scatter 分支 K 上限，tiling.cpp:63）
- `THREAD_NUM=2048`（A5 SIMT LAUNCH_BOUND，common.h:21）
- `SIMT_UB_SIZE_BYTE=40960`（A5 SIMT 预留，tiling.cpp:53）

## A2A3 vs A5 本质差异

| | A2A3（membase） | A5（regbase） |
|---|---|---|
| 任务类型 | MIX_AIV_1_0 / AIV_ONLY（AIC 早退） | 同（AIC 早退） |
| 编程范式 | TQue/TBuf + Sort/MrgSort4/SoftMax 高阶 API | MicroAPI RegTensor + SIMT `__simt_vf__` |
| scatter 实现 | assist[256] 表 + Adds + DataCopyPad 逐元素 | SIMT 2048 线程并行 asc_vf_call |
| 直方图 | scalar GetValue/SetValue 循环 | dhistv2/chistv2 硬件指令（expertNum<=256）|
| 等差数列 | 库 ArithProgression | 自写 ArithProgressionPerf（8 种子 + Adds 倍增）|
| UB 预算 | 全 UB 可用 | ubSize - 40960（SIMT 预留）|
| Sort 容量 | mrgSortListMaxElement=2040 | =2048（翻倍）|
| 多核数 | aivNum=48（910B1）| aivNum=16（核少，单核 UB 大，FullLoad 命中率高）|
| 分核策略 | 4 路 MrgSort 4^x 核数对齐 | 同 + 2D（re_routing R×E）+ ScatterOutBatchRow |
| BF16 reduce | 升 FP32 + PipeBarrier + Cast | 升 FP32 + SequenceReduceSum 内联 castTraitB162B32 |
| dtype 分支 | 运行期 hasBias flag / `if constexpr` | 模板 bool 编译期特化（IsBiasExist）|

迁移要点：A2A3→A5 时，sort/srcToDst/直方图全部换范式（Vector+scalar→SIMT+硬件指令），UB 预算要扣 40KB SIMT；FullLoad 因 A5 aivNum 少（16）但单核 UB 大命中率反而更高；910B3 子分支用 DataCopyPadCustom + ResetIO 复用 sort 类是 A2A3 内特化，A5 不需要。

## 类层次（已 trace）

```
MoeSortBase<...>                  # 排序基类（Cast fp32+Muls(-1)+Duplicate MIN_FP32 填尾）
  └── MoeSortOneCore              # 单核（init_routing one_core.h）
  └── MoeSortMultiCore            # 多核（VBS+VMS+SortOut，workspaceGms[2] ping-pong）
  └── MoeFullLoad / MoeV2FullLoad / MoeV3FullLoad  # 单核全量融合（sort+srcToDst+gather 一体）
MoeSrcToDstOp                     # A2A3 反演（assist[256] 表）
  └── MoeSrcToDstSimtOp           # A5 SIMT 反演（src_to_dst_op_simt.h:66-84）
MoeGatherOut                      # 按 indicesLocal.GetValue 散读散写
  └── MoeGatherOutSmallActiveRow  # 小 activeNum 逐行 gather（gather_out_small_activate_row.h）
  └── MoeV2ScatterOutBatchRow     # A5 批量散写（scatterMode=1）
MoeExpertTokenOut                 # A2A3 scalar 统计
  └── MoeExpertTokenOutRegBase     # A5 dhistv2/chistv2
  └── MoeExpertTokenOutSimt        # A5 SIMT 兜底（expertNum>256）
MoeInitRoutingV2GradCompute       # A2A3 二分树 K 路归约
  └── MoeInitRoutingV2GradSplitHCompute / FullLoadCompute / Compute  # A5 三模板 prio 20000/30000/40000
```

gating 类独立：A2A3 `MoeGatingTopKEKFullload/WithoutGroup/Generlized` 三 kernel；A5 `MoeGatingTopKRegbase` 单 kernel 内运行时分发（isSimplifiedPath/k_<=VL/k>VL/expertIdxPad 四态）。

## 相关
- [分支总表](branches.md)
- 通用优化技巧见 common/ 目录
- 负优化专篇（debug_neg_optimization 字段中的 AC-016/028/038/049）
