# FFN-worker 类 base 模板（深度版）

以 `ffn_worker_batching` 为基准算子。trace 真源：`ops-transformer_AI/ffn/ffn_worker_batching/op_kernel/` 与 `op_host/op_tiling/`，1 算子 7 点 trace（2 TilingKey × 2 arch + 1 kernel-internal 分核 + shape/optim/negopt 附属）。

注：本类 trace 当前仅 `ffn_worker_batching` 一算子，属 Attn/FFN 分离架构的 worker 侧调度算子（index/sort/gather/scan 组合），**非 MatMul 类**。传统 FFN（MatMul1→Act→MatMul2）base 模板见旧占位版（基于 ffn_base.h，未在本 trace 矩阵内）。

## 数学本质（优化出发点）

FFN-worker-batching = Attention 把 token 按专家路由发到 FFN worker 预分配数据区后，worker 侧从 ScheduleContext（1×1024 INT8 结构体内存）扫描调度信息，按 expert_id 维做 argsort 生成 gather_idx，再按 gather_idx 从 token_data 抽 hidden states/dynamic scale + 查表回填 session_id/micro_batch_id/token_id，最后单遍扫已排序 expert_id 找跳变点生成 group_list（每专家 [expert_id, token_num]）。

数学链：

```
sort(expert_ids_in) → gather(token_data, sort_idx) → group_list = scan_boundaries(sorted_expert_ids)
actual_token_num = sum(token_num)
```

本质是 MoE dispatch 的 worker 侧 grouping：变长 expert 分桶 + 重排。输出上限 Y = A × BS × (topK+1) × H。

### 核心矛盾

1. **变长 expert 分桶 + 排序主导** — sort 是全序操作，需单核或多核归并，决定 gather/group_listing 的下界；expert 数 E 大（DeepSeek 级 128/256）时长尾在 group_listing。
2. **忙等同步与单次消费** — RECV 路径 block0 自旋等当前 micro batch 全部 A 个 ready flag，消费后须 INT_MAX 回写清零防重消；正确性必需非可选。
3. **UB/workspace 复用脏数据** — aclnn 长 batch 连跑时 UB AllocTensor / core0 预清 GM 不刷 cache 会带偏 sort 的 rsvdCnt → actual_token_num 偶发变负/减半（高频非确定）。
4. **A2 flat-32 限核 vs A5 增式限核** — gather 带宽 bound，A5（64 核 + 4T 带宽）放开满核吃带宽，A2 flat-32 会把 gather 腰斩。

## aclnn 契约（已 trace aclnnFfnWorkerBatching.md）

- 两段式：GetWorkspaceSize(scheduleContext[INT8,1D(1024)], expertNum, maxOutShape{A,BS,topK+1,H}, tokenDtype, needSchedule, layerNum, 8 输出) → aclnn(workspace,workspaceSize,executor,stream)
- 输入仅 1 个 GM tensor（schedule_context），其余为标量属性；8 个输出 tensor
- supported：950PR/950DT、A3 训练/推理、A2 训练/推理；不支持 310B/310P/910A
- 不建议单独使用，配合 FfnWorkerScheduler 形成工作流
- tokenDtype：0=FP16 / 1=BF16 / 2=INT8 动态量化（int8 数据与 fp32 dynamic_scale 连续排布，须输出 dynamic_scale）。tokenDtype=0/1 时 dynamicScale 为空 tensor。tokenDtype 与 TilingKey **正交**（arch35 GetTilingKey:251-253 注释明示）
- 硬约束：A<=1024、M(micro_batch_num)<=64、K<=64（kernel ASSERT_MSG 强制 ffn_wb_get_schedule_context.h:51/56/65）；BS/Y/H 泛化
- workspace 公式 = 128×sizeof(int32) + Y×sizeof(int32) + Y×sizeof(int32)×8 + expertNum×sizeof(int32) + sysWorkspace（ffn_worker_batching_tiling.cpp:57-58 / _arch35.cpp:258-259）

## A2A3 base pipeline 结构

### NORM（key=100，need_schedule=0）

仅 batching，不扫 token_info，直接对 FfnArea.expert_ids_buf 做 sort→gather→group_listing。

```
ScheduleContextInfoCompute<false>   // DataCopy(1024B ctx→UB) → Reset      ffn_worker_batching.cpp:49
TilingSort                           // 算单/多核 :53
  *SortMaskOneCore / *SortMaskMultiCore.Process
ValidGatherIdxLengthCompute          // 读 workspace[0] 有效长 + block0 写 actual_token_num :69
KernelFfnWBGatherOutAll<false>       // 核间分工 gather :82
KernelFfnWBGroupListing              // group_listing :97
```

三阶段串行（TPipe.Reset 分隔），每阶段 VBS（VBSCopyIn→Compute→CopyOut）三级流水；sort 多核加 VMS+SortOut 归并。AIC 核直接 return（ffn_worker_batching.cpp:224 g_coreType==AIC）。

### RECV（key=101，need_schedule=1）

先 KernelScanTokenInfo 扫接收 token_info 再 scan-sort→gather→group_listing。

```
KernelScanTokenInfo.Process          // block0 忙等 readyNum==A ffn_wb_scan_token_info.h:94-128
  CopyInFlag → Cast → ReduceSum → GetValue==A break  // 等当前 micro batch 全部 A 个 flag==1
  curMicroBatchID=(+1)%M 回写 pollIdx(offset52) + DataCacheClean
  SyncAll
TilingScanSort                       // 三分 :128
  scan-sort (ONECORE / Bsk / NormalBsK)
ValidGatherIdxLengthCompute
KernelFfnWBGatherOutAll<true>        // 偏移用 totalLengthWithPad
KernelFfnWBScanGroupListingOneCore   // group_listing 单核 O(E×Y)
```

## A5 base pipeline 结构（arch35 / DAV_3510）

op_def 经 ExtendCfgInfo opFile.value=ffn_worker_batching_apt 重定向入口（ffn_worker_batching_def.cpp:84）。

### 复用桥（arch35 → A2）

arch35 经 `arch35/ffn_wb_arch35_reuse.h` 复用 11 个 A2 头（ScheduleContextInfoCompute / sort_one_core / scan_token_info / scan_sort_one_core / gather / sort_mrgsort 等），arch35 独立实现 sort_multi_core / scan_sort_multi_core / group_listing。

### NORM（key=100）

```
ScheduleContextInfoCompute<false>    // 复用 A2 ffn_wb_get_schedule_context.h
TilingSort                            // tilingKey==ONECORE→KernelSortMaskOneCore(复用)
                                      // 否则 FfnWbSortMultiCoreArch35(arch35 独立)
GatherAndGroupListing<false>          // FfnWbGroupListingArch35(arch35 独立) :119
```

### RECV（key=101）

```
KernelScanTokenInfo                   // 复用 A2 ffn_wb_scan_token_info.h block0 忙等
SyncAll
TilingScanSort                        // 三分 :147
  ONECORE → KernelScanSortMaskOneCore(复用)
  !=NORMAL_BSK → FfnWbScanSortMultiCoreBskArch35(arch35 独立 _bsk_arch35.h)
  ==NORMAL_BSK → FfnWbScanSortMultiCoreArch35(arch35 独立 _arch35.h)
ValidGatherIdxLengthCompute
GatherAndGroupListing<true>           // 偏移用 totalLengthWithPad :171
```

## sort 实现核心技巧（已 trace）

1. **float 视图 + Muls(-1) + CompareScalar(GT,-expertStart) + GatherMask** — 把无效 token 当大值剔除并得 rsvdCnt（有效计数）
2. **Sort<float,true>** 对 (负 expert, rowId) 排序得按 expert 升序的 gather_idx
3. **多核 MrgSort 4 路归并**（MAX_MRGSORT_LIST=4）树形缩减 listNum 到 <=4 再 MrgsortOut 输出
4. **group_listing 单核 O(Y)** 扫排序后 expert_id 找跳变（Tiling4SrcToDstCompute ffn_wb_common.h:339）

## UB / workspace 约定

### UB 派生 sortLoopMaxElement

A2：`ubSize/(int32*2*4)/32*32`（ffn_worker_batching_tiling.cpp:198-199）。标称 ubSize=196608B（192KB）。

arch35：同公式但用运行时 ubSize_ 重算，**先扣 32KB 系统预留**（UB_SYS_RESERVED_SIZE=32KB，_tiling_arch35.cpp:59）。标称 ubSize=262144B（256KB Ascend035B.ini）− 32KB = 216KB 实际可用（注释 _tiling_arch35.cpp:55-58 实测 UBUF_PER_VECTOR_CORE=216KB）。

### sort MultiCore 双缓冲

用 2 个 workspaceGms ping-pong 做归并（workspaceGms[0/1]）。

### gather 双缓冲队列

inQueX_ / outQueALL_ / expertIdxQue_ BUFFER_NUM 双缓冲（ffn_wb_gather_out_all.h:103-109）。

### tiling struct 平铺 ABI

arch35 tiling struct 平铺 host/kernel 共用 ABI（ffn_worker_batching_arch35_tiling_def.h:27），kernel 经 GET_TILING_DATA_WITH_STRUCT 读取（_apt.cpp:196）。

## 分核阈值（已 trace）

### host TilingKey 100/101

由 attr need_schedule 决定（**与 shape 无关**）。arch35 GetTilingKey 注释明示 tokenDtype 正交（_tiling_arch35.cpp:251-253）。

### host RECV 限核

| arch | 阈值 | 行为 | trace |
|---|---|---|---|
| A2 | Y<=TH_RECV_Y_NUM=200000 | blockDim 压到 min(coreNum,TH_RECV_CORE_NUM=32)，flat-32 全覆盖 | ffn_worker_batching_tiling.cpp:205-209 |
| arch35 | Y < aivNum×TH_RECV_MIN_ROWS_PER_CORE(64) | 压到 min(aivNum,32)；否则放开满核 | _tiling_arch35.cpp:225-227 |

差异理由：A2 flat-32 在 A5（64 核 + 4T 带宽）下会把带宽 bound 的 gather 腰斩，故 A5「只增不减」：Y 大到每核可分满 64 行放开满核，Y 小保留 32 核避免 SyncAll 空耗。

### kernel 内 sort 单/多核（tilingdataSort.tilingKey）

| 路径 | 单核条件 | trace |
|---|---|---|
| NORM | totalLength=outNum×BS×K <= sortLoopMaxElement | ffn_wb_common.h:291-293 |
| RECV | totalLengthWithPad=A×(BS×K+pad) <= sortLoopMaxElement | ffn_wb_common.h:307-309 |
| RECV 多核再分 | (BS×K+pad) <= sortLoopMaxElement → NormalBsK(整行进 UB) 否则 Bsk(分 session 块) | ffn_wb_common.h:313-315 |

多核核数 PowerOfFourCeil 向上取到 4^x 且 <= coreNum（TilingMultiCoreSort:209）；needCoreNum<=4 免 MrgSort（:248）。

### group_listing 二分

validGatherIdxLength > GROUP_LISTING_MULTI_CORE_LENGTH=512 → 4 核多核，否则 1 核（ffn_wb_common.h:57-58 / _apt.cpp:61-64）。gather 用 usedCore=coreNum-1（NORM）/ coreNum-1（RECV，GROUP_LISTING_SCAN_AIV_NUM=1）核间分工，留 1 核给 group_listing（ffn_wb_common.h:60）。

## 硬件规格参考（已 trace ini）

| SoC | ai_core_cnt | vector_core_cnt | UB | cube_vector_combine | trace |
|---|---|---|---|---|---|
| Ascend910B1（A2A3） | 24 | 48 | 192KB（196608B） | split | ffn_worker_batching_tiling.cpp |
| Ascend035B（A5/950 DAV_3510） | 1（片上子系统视图） | 0（融合核） | 256KB（262144B，实际 216KB 扣 32KB 预留） | split=0（融合核） | Ascend035B.ini / _tiling_arch35.cpp:55-59 |

注：A5 标称 UB 256KB > A2 192KB；A5 实际可用 216KB（扣 32KB 系统预留）。A5 满核数（注释 64 AIV + 4T 带宽）来自 trace 注释，Ascend035B.ini 给的是片上子系统视图（ai_core_cnt=1）。

## A2A3 vs A5 base 差异

| 维度 | A2A3 | A5（arch35） |
|---|---|---|
| 入口 | ffn_worker_batching.cpp:218 | _apt.cpp:178（op_def 重定向） |
| 复用 | 全部独立实现 | arch35_reuse.h 复用 11 个 A2 头 + 独立 sort_multi_core/scan_sort/group_listing |
| RECV 限核 | flat-32（Y<=200000） | 增式（Y<aivNum×64 才限核，否则满核） |
| RECV group_listing | O(E×Y) 单核 | O(Y) 多核（复用 NORM 实现，_apt.cpp:168-170） |
| sort 脏数据修复 | 缺（sort_multi_core.h:382-385 无 DataCacheClean flush） | 全套（sentinel 预置 + mask 清零 + atomic 清零 + GM cache flush） |
| GM 初始化 | DataCacheClean | InitGlobalMemory + DataCacheCleanAndInvalid |
| UB 实际 | 192KB | 216KB（扣 32KB 预留） |

迁移要点：A2→A5 复用桥（arch35_reuse.h）复用单核/小函数，arch35 独立重写多核 sort/scan_sort/group_listing 修脏数据 bug + 增式限核 + O(Y) group_listing。新写 arch35 类算子时须照搬脏数据修复（sentinel/mask 清零/atomic 清零/GM cache flush），否则 aclnn 长 batch 连跑高频非确定。

## 相关
- [分支总表](branches.md)
- 旧占位 base（传统 FFN，基于 ffn_base.h，未在本 trace 矩阵）：见 git 历史
