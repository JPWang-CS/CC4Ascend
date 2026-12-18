# FFN-worker 类 TilingKey 分支总表

当前 trace 矩阵仅 `ffn_worker_batching` 1 算子（2 host TilingKey × 2 arch + kernel-internal 分核）。trace 真源：`ops-transformer_AI/ffn/ffn_worker_batching/op_host/op_tiling/` 设 key，`op_kernel/*.cpp` 与 `arch35/*_apt.cpp` 读 key。

约定：
- `key 设：file:line` 指 host tiling 调 SetTilingKey 或三元表达式落 key
- `key 读：file:line` 指 kernel 入口 TILING_KEY_IS(...)
- "未 trace 到" = trace JSON 明确标 untraced 的项
- 102（RECV_GATHER）= A2 保留死分支，host 两 arch 从不分发，不算实走 TilingKey

---

## ffn_worker_batching

### host TilingKey（need_schedule 驱动，与 shape 正交）

| 分支 | TilingKey | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| NORM（仅 batching） | 100（TILING_KEY_NORM） | need_schedule attr==0。host: SetBatchingTilingKey needSchedule_==0 | A2A3 monolithic: `FfnWorkerBatchingProcess`。arch35 Regbase: `FfnWorkerBatchingProcess`（复用桥） | 设 ffn_worker_batching_tiling.cpp:175-178；arch35 _tiling_arch35.cpp:252。读 ffn_worker_batching.cpp:236-238 / _apt.cpp:199-201 |
| RECV（scan token_info 后 batching） | 101（TILING_KEY_RECV） | need_schedule attr==1。host: SetBatchingTilingKey needSchedule_!=0；arch35 三元 | A2A3: `FfnWorkerBatchingRecvProcess`。arch35: `FfnWorkerBatchingRecvProcess`（scan_sort arch35 独立） | 设 ffn_worker_batching_tiling.cpp:181；arch35 _tiling_arch35.cpp:252 三元。读 ffn_worker_batching.cpp:239-241 / _apt.cpp:202-204 |
| 102（RECV_GATHER，死分支） | 102（TILING_KEY_RECV_SPEC） | host 两 arch **从不** SetTilingKey(102) | A2 `FfnWorkerBatchingRecvSpecProcess`（ffn_worker_batching.cpp:177-216） | def 常量 ffn_worker_batching_tiling.cpp:36；kernel #define ffn_worker_batching.cpp:37 / _apt.cpp:42。注释 _apt.cpp:26 明示保留不分发 |

注：host SetBatchingTilingKey 形参 sortLoopMaxElement 未用（:173-182），sort 数据量不影响 TilingKey。tokenDtype 正交（arch35 GetTilingKey:251-253 注释明示），kernel 内处理。

### kernel-internal 分核（tilingdataSort.tilingKey，非 host TilingKey）

| 分支 | tilingKey 值 | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| NORM sort 单核 | TILINGKEY_ONECORE_SORT=0 | totalLength=outNum×BS×K <= sortLoopMaxElement | `*SortMaskOneCore` | ffn_wb_common.h:291-293 |
| NORM sort 多核 | TILINGKEY_MULTICORE_SORT=1 | totalLength > sortLoopMaxElement；needCoreNum<=4 免 MrgSort | `*SortMaskMultiCore` + MrgSort 4 路归并（listNum>4 时树形缩减） | ffn_wb_common.h:286-317 / TilingMultiCoreSort:209/248-253 |
| RECV scan-sort 单核 | ONECORE=0 | totalLengthWithPad=A×(BS×K+pad) <= sortLoopMaxElement | `KernelScanSortMaskOneCore`（复用 ffn_wb_scan_sort_one_core.h） | ffn_wb_common.h:307-309 |
| RECV scan-sort NormalBsK | !=NORMAL_BSK 判定前置（多核时） | 多核且 (BS×K+pad) <= sortLoopMaxElement → isNormalBsK=NORMAL_BSK=1，整行进 UB | A2 `KernelScanSortMultiCore` / arch35 `FfnWbScanSortMultiCoreArch35` | ffn_wb_common.h:313-315 |
| RECV scan-sort Bsk | — | 多核且 (BS×K+pad) > sortLoopMaxElement，分 session 块排序 | A2 按 A 分核 `TilingScanMultiCoreSort` / arch35 `FfnWbScanSortMultiCoreBskArch35` | ffn_wb_common.h:257-284（A2）/ arch35/ffn_wb_scan_sort_multi_core_bsk_arch35.h |

常量定义：ffn_wb_common.h:37-39（TILINGKEY_ONECORE_SORT=0 / TILINGKEY_MULTICORE_SORT=1 / NORMAL_BSK=1）。dispatcher：ffn_worker_batching.cpp:54/129 / _apt.cpp:101/148-153。

### group_listing 二分

| 分支 | 条件 | dispatch 模板 | trace |
|---|---|---|---|
| 多核 | validGatherIdxLength > GROUP_LISTING_MULTI_CORE_LENGTH=512 | 4 核并行（groupListingDealFlag 切） | ffn_wb_common.h:57-58 / _apt.cpp:61-64 |
| 单核 | <= 512 | `KernelFfnWBGroupListing`（NORM）/ `KernelFfnWBScanGroupListingOneCore`（RECV A2 O(E×Y)） | NORM ffn_wb_group_listing.h；RECV ffn_wb_scan_group_listing_one_core.h |

注：arch35 RECV group_listing 复用 NORM 的 O(Y) 多核实现替换 O(E×Y) 单核（_apt.cpp:168-170），高 expert 数消除串行长尾。

---

## shape→tile 关键阈值汇总

| 阈值 | 值 | 用途 | trace |
|---|---|---|---|
| TH_RECV_Y_NUM | 200000 | A2 RECV flat-32 限核 Y 上限 | ffn_worker_batching_tiling.cpp:43/205-209 |
| TH_RECV_CORE_NUM | 32 | A2 RECV flat-32 核数上限 | ffn_worker_batching_tiling.cpp:43 |
| TH_RECV_MIN_ROWS_PER_CORE | 64 | arch35 RECV 增式限核：每核最少 64 行才放开满核 | _tiling_arch35.cpp:52-53/225-227 |
| GROUP_LISTING_MULTI_CORE_LENGTH | 512 | group_listing 多核阈值（validGatherIdxLength） | ffn_wb_common.h:57 |
| GROUP_LISTING_SCAN_AIV_NUM | 1 | RECV group_listing 预留核数（gather 用 coreNum-1） | ffn_wb_common.h:60 |
| GROUP_LISTING_DEAL_FLAG | (派生) | 多核 group_listing 切块步长 | ffn_wb_common.h:57 |
| MAX_MRGSORT_LIST | 4 | sort 多核归并路数，listNum<=4 免归并 | TilingMultiCoreSort:248-253 |
| UB_SYS_RESERVED_SIZE | 32KB | arch35 UB 派生前扣系统预留 | _tiling_arch35.cpp:59 |
| sortLoopMaxElement | 派生 | A2: ubSize/(int32×2×4)/32×32；arch35: (ubSize−32KB) 同公式 | ffn_worker_batching_tiling.cpp:198-199 / _arch35.cpp:230 |
| BsKPaddingCount | Align(BS×K,4)−BS×K | RECV sort 对齐到 block | ffn_wb_get_schedule_context.h:120-121 |
| ASSERT 硬约束 | A<=1024 / M<=64 / K<=64 | kernel 强制 | ffn_wb_get_schedule_context.h:51/56/65 |
