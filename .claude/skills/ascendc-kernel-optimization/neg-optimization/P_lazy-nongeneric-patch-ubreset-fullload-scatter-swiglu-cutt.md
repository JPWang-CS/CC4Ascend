# 自承 lazy/非通用 patch 类负优化（P____：UB Reset 后引用旧 LocalTensor 等六 manifestation）

本簇不是单一硬件根因的跨算子展开，而是 **代码注释或 tiling gate 自承「temporary lazy design / 先不使用 / 仅白名单 LLM shape / 强制覆盖」类负优化点** 的工程化收口。共性：每条都是已知性能劣化、通用性损失、或条件触发的野指针/越界，代码自留 escape hatch 但未收敛——优化前须先确认是否落在自承的窄条件内，否则照搬触发 crash / 精度 FAIL / shape 拒收。

覆盖 4 算子 6 manifestation：`moe_distribute_dispatch`（UB Reset 后引用旧 LocalTensor）、`moe_init_routing_v2`（FullLoad UB 溢出/误判 + scatterMode 误开越界）、`fused_quant_mat_mul`（arch35 swiglu 白名单硬卡 + deqQuantScale 预加载模板禁用）、`ai_infra_kv_rms_norm_rope_cache`（isCutT_ 强制覆盖 lazy MTP tailcore 补丁）。

## pattern 本质（什么失效、为什么——根因）

### 1. UB Reset 后引用旧 LocalTensor（moe_distribute_dispatch）

`TPipe::Reset()`（`moe_distribute_dispatch.h:839`）会**清空此前 InitBuffer 建立的 TBuf 物理布局**，此前 `TBuf.Get<T>()` 返回的 `LocalTensor` 句柄随之失效（指向未初始化 UB）。本算子 `InitBufferWait`（`:837-855`）在 Reset 后仅重 Init 8 个 buffer（`statusBuf_/xQueue_/workLocalBuf_/gatherMaskOutBuf_/getTotalBuf_/scalarBuf_/gatherTmpBuf_`，`:840-852`）并仅重 Get `statusTensor_`/`workLocalTensor_`（`:853-854`）。但 Init 阶段的 `dstExpIdTensor_`/`subExpIdTensor_` 在非量化路径靠 `dstExpBuf_/subExpBuf_` 获取（`:308-309`，非量化分支 `:302-309`），这两个 TBuf **不在 Reset 后的重 Init 列表**；量化路径靠 `receiveDataCastFloatBuf_/smoothScalesBuf_` 获取（`CalTokenSendExpertCnt` 内 `:405-406`，量化分支 `:404`），同样不在重 Init 列表。

失效模式：Reset（`:839`）后若在量化路径的 `CalTokenSendExpertCnt`（`:400`，被 `:465`/`:546` 调用）内引用 `dstExpIdTensor_`/`subExpIdTensor_`，**必须先走 `:404-406` 重新 Get**，否则引用的是 Init 阶段（非量化）残留的旧句柄——野指针/脏 UB。当前代码靠 `isQuant_` 分支（`:404`）懒重 Get 兜住，但这是 fragile 设计：删 `:404-406` 或在该分支外引用即触发。

### 2. FullLoad UB 溢出 / 误判 isFullLoad（moe_init_routing_v2）

`IsFullLoad`（`moe_init_routing_v2_tiling.cpp:994-1015`）靠 `remainUbAfterSort = ubSize - sortSpace - otherSpace - expertSpace - gatherSpace > 0`（`:1013-1014`）判单核全载是否可行。`perCoreXRows` 估算（`:1007-1010`）按 `n/aivNum + (remainder<=1 ? 1 : 2)` 留余量，`gatherSpace` 按 `cols*dtypeSize` 32B 对齐后乘 `perCoreXRows`（`:1011-1012`）。

失效模式两向：(a) 若 `perCoreXRows` 估算偏低或 `cols/dtypeSize` 算错，FullLoad 单核跑实际 UB 装不下 → 崩。(b) 小 shape 误判 `isFullLoad=false` → 走多阶段路径，浪费 GM 往返、性能劣化。当前 gate 把 `sortSpace+otherSpace+expertSpace+gatherSpace` 全计（`:1013`），无独立冗余，边界 shape 易踩。

### 3. scatterMode 误开越界（moe_init_routing_v2）

scatterMode=1 需 `cols*dtypeSize % 32 == 0`（`colsAligned`，`moe_init_routing_v2_tiling.cpp:922`）且 `k <= SCATTER_MODE_MAX_K(=6)`（`:925`，常量 `:63`）才开（`:924-925` `useScatterMode`）。kernel 侧 `MoeV2ScatterOutBatchRow::ScatterOutOneBlock`（`moe_v2_scatter_out_batch_row.h:81`）整块搬出 `outRowsLocal → expandedXGm`（`:123` CopyOut），`copyOutParams.blockLen = cols*sizeof(T)`（`:121-122`）、`copyInParams.blockLen = cols*sizeof(T)`（`:95`）均按非 32B 算。

失效模式：若强制对非对齐 `cols` 开 scatter（绕 `:922` gate），`DataCopyPad`（`:115`/`:123`）按 `cols*sizeof(T)` 整块搬，非对齐 GM 写读越界/脏字节。`k>6` 须退回 gather（`:925`）。

### 4. arch35 swiglu 白名单硬卡 shape（fused_quant_mat_mul）

`shapeInputWhiteList[17][3]`（`fused_quant_matmul_swiglu_tiling.cpp:34-44`）写死 17 组 LLM shape（4×4 + 1 = 17），非白名单 `OP_TILING_CHECK(isInWhiteList != true, ..., return false)`（`:209-212`）直接拒收。这是为保 **L1 全载 A 性能**（`kSize*baseM*1 ≤ halfL1` 才 `isFullLoadA=1`，`:273-281`）而牺牲通用性——全载假设不成立的 shape 直接 `GRAPH_FAILED`（`:279-280`）。

失效模式：新 shape 不扩白名单即拒收；扩白名单必须重验 L1 全载预算（`:275`），否则 fail。

### 5. swiglu deqQuantScale 预加载模板被禁用（fused_quant_mat_mul）

`fused_quant_mat_mul_swiglu.h:29-30` 注释自承「预加载 deqQuantScale 模板，增量 case 性能会恶化，先不使用」，故 `cfgMode = CONFIG_NORM`（`:30`，非预加载）。

失效模式：对增量（非典型）case 预加载 scale 反而变慢。优化前须确认 case 在典型 shape 集合内（与 manifestation 4 白名单同源约束），否则启用预加载模板是负优化。

### 6. isCutT_ 强制覆盖 lazy MTP tailcore 补丁（ai_infra_kv_rms_norm_rope_cache）

DS 路径 `ai_infra_kv_rms_norm_rope_cache_ds_tiling.cpp:504-511`：先 `isCutT_ = isB1SD_`（`:504-505`），随后 `if (!isCutT_)` 时强制 `isCutT_ = (BATCHES_FOR_EACH_CORE(=4) * coreNum_ < batchSize)`（`:507-510`，常量 `tiling.h:197`）。`:508` 注释自承「temporary lazy design to accommodate MTP tiling defect that DOES NOT support tailcore」——为绕 MTP 无 tailcore 缺陷的临时设计。

失效模式：batch 多（`batchSize > 4*coreNum_`）但 `Skv != Srope`（MTP 路径 `:75 isMTP_ = (seqLen>1)`，`:64 sAligned=(seqLen==ropeSeqLength)`）时强制 CutT，每 token 重载 rope 致 MTE2 放大，已知性能劣化点。

## 跨算子命中点

| 算子 | 类 | 命中分支 file:line | 失效模式 |
|---|---|---|---|
| moe_distribute_dispatch | mc2（MoE EP-AllToAllV distribute，须与 moe_distribute_combine 配套） | `moe_distribute_dispatch.h:837-855`（`InitBufferWait`：`:839 tpipe_->Reset()`→`:840-852` 重 Init 8 buffer→`:853-854` 仅重 Get statusTensor_/workLocalTensor_）；Init 阶段 Get `dstExpIdTensor_/subExpIdTensor_` 在非量化路径 `:308-309`（量化路径不 Get）；懒重 Get 在 `CalTokenSendExpertCnt` `:404-406`（量化分支 `isQuant_` `:404`）；调用链 `Process:632 InitBufferWait`→`CalTokenSendExpertCnt :465/:546` | Reset 后旧句柄失效。量化路径靠 `:404-406` 懒重 Get 兜住；删该分支或在分支外引用 `dstExpIdTensor_/subExpIdTensor_` → 野指针/脏 UB。非量化路径 Reset 后无重 Get 入口（InitBufferWait 不重 Init `dstExpBuf_/subExpBuf_`），若后续引用即崩 |
| moe_init_routing_v2 | moe（MoE routing） | `moe_init_routing_v2_tiling.cpp:994-1015`（`IsFullLoad`：`:1002-1003 sortSpace` / `:1004-1005 otherSpace` / `:1006 expertSpace` / `:1007-1010 perCoreXRows`（`n/aivNum + (remainder<=1?1:2)`）/ `:1011-1012 gatherSpace` / `:1013-1014 remainUbAfterSort>0`）；调用 `:564 isFullLoad=IsFullLoad()`→`:592 if(isFullLoad)` | perCoreXRows 估算偏低或 cols/dtypeSize 算错 → FullLoad 单核跑 UB 装不下崩；小 shape 误判 false → 走多阶段浪费 GM 往返 |
| moe_init_routing_v2 | moe（MoE routing） | `moe_init_routing_v2_tiling.cpp:922`（`colsAligned = (cols*inuptXDtypeSize_ % ONE_BLOCK_BYTE==0)`）/`:924-925`（`useScatterMode = regBase && colsAligned && (ubRowsVal>=2) && (dropPadMode!=1) && (k<=SCATTER_MODE_MAX_K)`）/`:63 SCATTER_MODE_MAX_K=6`；kernel `moe_v2_scatter_out_batch_row.h:81 ScatterOutOneBlock`、`:95 copyInParams.blockLen=cols*sizeof(T)`、`:115 DataCopyPad CopyIn`、`:121-122 copyOutParams.blockLen=cols*sizeof(T)`、`:123 DataCopyPad CopyOut` | 强制对非对齐 cols 开 scatter（绕 `:922` gate）→ DataCopyPad 整块搬读写越界/脏字节；`k>6` 须退回 gather（`:925`） |
| fused_quant_mat_mul | nn-matmul（quant batch matmul 融合激活类：fused quant matmul + epilogue activation） | `fused_quant_matmul_swiglu_tiling.cpp:34-44`（`shapeInputWhiteList[17][3]` 17 组 LLM shape）/`:199-208`（白名单匹配）/`:209-212`（`OP_TILING_CHECK(isInWhiteList!=true, ..., return false)` 拒收）/`:253 halfL1=l1Size>>1`/`:273-281`（`if(kSize*baseM*1<=halfL1) isFullLoadA=1 else GRAPH_FAILED "L1 is not enough"`） | 非白名单 shape 直接拒收；扩白名单须重验 L1 全载预算（`:275`）否则 fail；为保 L1 全载 A 性能牺牲通用性 |
| fused_quant_mat_mul | nn-matmul（同上） | `fused_quant_mat_mul_swiglu.h:29-30`（注释「预加载 deqQuantScale 模板，增量 case 性能会恶化，先不使用」）/`:30 cfgMode=MatmulConfigMode::CONFIG_NORM`（非预加载）/`:31-32 SWIGLU_MM_CFG=GetMMConfig<cfgMode>(cfgParams)` | 增量（非典型）case 启用预加载模板反而变慢——负优化；优化前须确认 case 在典型 shape 集合内（与白名单 `:34-44` 同源约束） |
| ai_infra_kv_rms_norm_rope_cache | PoseEmbedding / fused normalize-rotate-cache（RMSNorm+RoPE+KV-cache write，融合算子，可选静态/动态量化写 INT8/FP8 cache） | `ai_infra_kv_rms_norm_rope_cache_ds_tiling.cpp:504-511`（`:504-505 isCutT_=isB1SD_`→`:507 if(!isCutT_)`→`:508 注释 temporary lazy design accommodate MTP tiling defect DOES NOT support tailcore`→`:510 isCutT_=(BATCHES_FOR_EACH_CORE(=4)*coreNum_<batchSize)`）；常量 `ai_infra_kv_rms_norm_rope_cache_tiling.h:197 BATCHES_FOR_EACH_CORE=4`；MTP 判定 `:64 sAligned=(seqLen==ropeSeqLength)`/`:75 isMTP_=(seqLen>1)` | batch 多（batchSize>4*coreNum_）但 Skv!=Srope（MTP 路径）时强制 CutT，每 token 重载 rope 致 MTE2 放大，已知性能劣化点（代码注释自承 temporary lazy design） |

覆盖：4 算子（mc2 1 + moe 1（2 manifestation）+ nn-matmul 1（2 manifestation）+ PoseEmbedding 1）6 manifestation。file:line 均经源码 trace 锚定：moe_distribute_dispatch 锚 `ops-transformer_A4W4/mc2/moe_distribute_dispatch/op_kernel/moe_distribute_dispatch.h`（902 行）、moe_init_routing_v2 锚 `ops-transformer_A4W4/moe/moe_init_routing_v2/op_host/moe_init_routing_v2_tiling.cpp`（1054 行）+ `op_kernel/arch35/moe_v2_scatter_out_batch_row.h`（228 行）、fused_quant_mat_mul 锚 `ops-nn/matmul/fused_quant_mat_mul/op_host/op_tiling/arch35/fused_quant_matmul_swiglu_tiling.cpp`（423 行）+ `op_kernel/fused_quant_mat_mul_swiglu.h`、ai_infra_kv_rms_norm_rope_cache 锚 `omni-ops/inference/ascendc/src/ops-transformer/posembedding/ai_infra_kv_rms_norm_rope_cache/op_host/ai_infra_kv_rms_norm_rope_cache_ds_tiling.cpp`（644 行）+ `..._tiling.h:197`。

## 判据/信号

精度/行为特征（强信号）：

- **UB Reset 后野指针**（moe_distribute_dispatch）：量化路径 `CalTokenSendExpertCnt` 内 `:404-406` 懒重 Get 被删或在分支外引用 `dstExpIdTensor_`/`subExpIdTensor_` → UB 脏值参与 `Duplicate`（`:408`）/`Sub`（`:410`）/`Abs`（`:414`）/`ReduceSum`（`:418`）→ `curExpertCnt` 算错 → token 分发计数错乱，对端 combine 收到的 expert 向量数不符。指纹：仅量化路径失败（非量化 `:302-309` Init 阶段已 Get）；多 task/多 expert 累积后稀疏脏值。
- **FullLoad UB 溢出**（moe_init_routing_v2）：FullLoad 单核跑直接硬件崩（UB 越界），非数值错。指纹：崩在 `IsFullLoad` 返回 true 的 shape 边界；改 `perCoreXRows`（`:1010`）或 `cols/dtypeSize` 估算后转不崩即本 pattern。
- **FullLoad 误判 false 性能劣化**：小 shape 走多阶段路径，GM 往返放大，profiling MTE2 占比异常高但数值全对。指纹：与典型 shape 同精度、duration 显著劣化。
- **scatterMode 误开越界**（moe_init_routing_v2）：非对齐 cols 开 scatter → `DataCopyPad`（`moe_v2_scatter_out_batch_row.h:115/123`）整块搬读写越界，硬件报错或 expandedX 邻行脏字节。指纹：仅 `cols*dtypeSize % 32 != 0` shape 失败；`k>6` 失败。
- **swiglu 白名单拒收**（fused_quant_mat_mul）：非白名单 shape host tiling 返 `GRAPH_FAILED`（`swiglu_tiling.cpp:212 return false` → `:280 GRAPH_FAILED`），aclnn 报 "shape is not in white list"（`:210-211` CUBE_INNER_ERR_REPORT）。指纹：拒收发生在 tiling 阶段非 kernel；白名单内 shape 全过。
- **swiglu 预加载模板负优化**：增量 case 启用预加载后 duration 反升（`:29-30` 注释自承「增量 case 性能会恶化」）。指纹：典型 shape 启用无差/微升、增量 shape 启用显著劣化。
- **isCutT_ 强制覆盖性能劣化**（ai_infra_kv_rms_norm_rope_cache）：MTP 路径（`Skv != Srope`，`:64 !sAligned`/`:75 isMTP_`）batch 多（`batchSize>4*coreNum_`，`:510`）时强制 CutT → 每 token 重载 rope → MTE2 放大。指纹：仅 `Skv!=Srope && batch>4*coreNum` shape 性能劣化，数值全对；`Skv==Srope` 或 `batch<=4*coreNum` 无影响。

排除信号（不是本 pattern）：

- moe_distribute_dispatch 通信 hang / poll 超时（cache 一致性 fence 缺失）→ P_device_visible_validation / AC-005，非 UB Reset 野指针。
- moe_init_routing_v2 sort 阶段数值错（非 FullLoad 崩/非 scatter 越界）→ sort kernel 本身或 dtype 实现，不属本 pattern。
- fused_quant_mat_mul 非 swiglu 激活路径（gelu 等）shape 拒收 → 查对应激活的 tiling gate，非 swiglu 白名单（`:34-44`）。
- ai_infra_kv_rms_norm_rope_cache Regbase full_load / recompute 路径（非 DS 路径）的 isCutT_ 逻辑 → 查 `kv_rms_norm_rope_cache_regbase_*_tiling.cpp`，非本 pattern 的 `ds_tiling.cpp:507-511`。

误用信号（修复反推错误）：

- 把 `moe_distribute_dispatch.h:404-406` 量化懒重 Get 当冗余删除 → 量化路径野指针；必须保留，或把 `dstExpBuf_/subExpBuf_`/`receiveDataCastFloatBuf_/smoothScalesBuf_` 加进 `InitBufferWait:840-852` 重 Init 列表后才能改写。
- 把 `IsFullLoad`（`:994-1015`）的 `remainUbAfterSort` 改宽松（减项或加冗余）绕过 UB 溢出 → 治标不治本，边界 shape 仍崩；正确是修 `perCoreXRows` 估算（`:1007-1010`）。
- 把 `colsAligned`（`:922`）gate 删掉让所有 cols 走 scatter → 非对齐 cols 越界；gate 是必要约束。
- 把 `shapeInputWhiteList`（`:34-44`）当可删配置项移除让全 shape 走全载 → `:275` L1 预算失败 shape 直接 `GRAPH_FAILED`；白名单是全载假设的护栏。
- 把 `cfgMode=CONFIG_NORM`（`:30`）改成预加载模板（`CONFIG_PRELOAD_*`）追求 scale 复用 → 增量 case 性能恶化（`:29` 注释自承）。
- 把 `ds_tiling.cpp:507-510` 强制覆盖删掉走原生 `isB1SD_` 判定 → MTP 无 tailcore 路径崩（注释 `:508` 自承绕 MTP defect）；删前须先补 MTP tailcore 支持。

## 规避

### 区分「自承 lazy/非通用 patch」与「真正通用优化」

1. **识别 escape hatch 标记**。代码注释含「temporary」「lazy design」「先不使用」「NOT support」「defect」「white list」「非通用」即 patch 标记（`moe_distribute_dispatch.h:404 注释 buffer 复用`、`fused_quant_mat_mul_swiglu.h:29 注释 先不使用`、`ds_tiling.cpp:508 注释 temporary lazy design`）。优化前先读注释，确认 patch 的窄条件。
2. **patch 的窄条件不满足时不要照搬**。fused_quant_mat_mul swiglu：新 shape 必须先扩白名单（`:34-44`）并重验 L1 全载预算（`:275`），否则拒收或 fail。moe_init_routing_v2 scatter：非对齐 cols / `k>6` 须退回 gather（`:925`），不要强开 scatter。

### UB Reset 后引用 LocalTensor 的纪律（moe_distribute_dispatch）

3. **Reset 后所有 LocalTensor 句柄视为失效**。`TPipe::Reset()`（`:839`）清空 TBuf 布局，此前 `Get<T>()` 返回句柄不可用。Reset 后须显式重 Init 相关 TBuf + 重 Get。
4. **重 Init 列表须覆盖所有后续引用的 TBuf**。`InitBufferWait:840-852` 仅重 Init 8 buffer，`dstExpBuf_/subExpBuf_`/`receiveDataCastFloatBuf_/smoothScalesBuf_` 不在内——靠 `CalTokenSendExpertCnt:404-406` 量化分支懒重 Get 兜底。若新增对 `dstExpIdTensor_`/`subExpIdTensor_` 的引用点，必须同步：(a) 加进 `:840-852` 重 Init 列表，或 (b) 在引用点前显式重 Get。
5. **懒重 Get（`:404-406`）不能删**。删后量化路径野指针。若要重构，把懒 Get 提到 `InitBufferWait` 末尾（Reset 后统一重 Get），消除分支内懒 Get 的 fragile 性。

### FullLoad / scatterMode gate 的纪律（moe_init_routing_v2）

6. **`perCoreXRows` 估算（`:1007-1010`）须覆盖边界**。`n%aivNum` 余数 0/1 加 1、余数≥2 加 2 是为吸收左右邻行；改估算逻辑须重跑 UB 溢出边界 shape（`remainUbAfterSort` 接近 0 的 shape）验证。
7. **`colsAligned`（`:922`）+ `k<=6`（`:925`）gate 不可绕**。非对齐 cols 必须退 gather；`k>6` 退 gather。kernel 侧 `moe_v2_scatter_out_batch_row.h:95/121-122` 按 `cols*sizeof(T)` 算 blockLen，依赖 tiling gate 保证 32B 对齐。

### 白名单 / 全载预算的纪律（fused_quant_mat_mul swiglu）

8. **扩白名单须重验 L1 全载预算**。`shapeInputWhiteList`（`:34-44`）每条 shape 都隐含 `kSize*baseM*1<=halfL1`（`:275`）成立。新 shape 须先验该不等式，否则 `:279-280 GRAPH_FAILED`。
9. **预加载 deqQuantScale 模板（`cfgMode` 改 `:30`）须先确认 case 在典型集合**。典型 shape 集合 = 白名单 `:34-44`；增量 case 启用预加载是负优化（`:29` 注释自承），不可无脑启用。

### isCutT_ 强制覆盖的纪律（ai_infra_kv_rms_norm_rope_cache）

10. **强制覆盖（`:507-510`）是 MTP tailcore 缺陷的临时补丁**。删前须先在 MTP 路径补 tailcore 支持（kernel 侧 CutT 模板 + tiling 侧 tail block 分配），否则 MTP batch 多场景崩。
11. **强制覆盖的性能代价须显式标注**。`Skv!=Srope && batch>4*coreNum_` 时每 token 重载 rope 致 MTE2 放大（注释 `:508` 自承 temporary lazy design）；若该 shape 是性能关键路径，须评估补 tailcore 支持的收益 vs 维持补丁的代价。

### debug 顺序

12. 定位顺序：读代码注释找 patch 标记 → 确认当前 shape/case 是否落在 patch 窄条件内 → 落在内即按规避章处理（保留 patch + 显式标注代价 / 扩白名单重验预算 / 补 tailcore 支持），落在外查是否触发 patch 的失效模式（野指针/越界/拒收/性能劣化）。

## 关联技巧互引

- **AC-013 tbuf_veccalc_buffer_corruption**：moe_distribute_dispatch 的「UB Reset 后引用旧 LocalTensor」与 AC-013「TBuf 物理越界覆盖」同属 UB/TBuf 生命周期错乱家族。AC-013 是相邻 buf 被越界写、本 pattern 是 Reset 后句柄失效（野指针），二者排查先分「相邻越界」还是「句柄失效」。
- **AC-009 ub_duplicate_alignment**：moe_init_routing_v2 scatterMode 的 `cols*sizeof(T)` blockLen（`moe_v2_scatter_out_batch_row.h:95/121-122`）与 AC-009 UB 内 32B 对齐同源。AC-009 讲 Duplicate/搬入 UB 的对齐约束，本 pattern 讲搬出 GM 的非对齐越界；scatter gate（`tiling.cpp:922 colsAligned`）是二者的共同护栏。
- **AC-008 datacopypad_blocklen_byte_alignment**：moe_init_routing_v2 scatter 的 `DataCopyPad` CopyIn（`:115`）/CopyOut（`:123`）blockLen 与 AC-008 的 32B 字节对齐同源。AC-008 讲 blockLen 截断致丢字节、本 pattern 讲非对齐整块搬读写越界，须分别定位。
- **AC-022 grouped_matmul_llm_tile_retune**：fused_quant_mat_mul swiglu 白名单（`:34-44`）与 AC-022「LLM 典型 shape tile retune」同源——都是为 LLM 典型 shape 调优、牺牲通用性。AC-022 讲 tile 重调优、本 pattern 讲白名单硬卡 + 全载预算护栏。
- **P_device_visible_validation-mc2-setup-teardown-cacheline-flush**：moe_distribute_dispatch 的通信路径与 MC2 setup/teardown 同属 mc2 类，但本 pattern 聚焦 UB Reset 野指针（kernel 内 TBuf 生命周期），P_device_visible 聚焦跨 rank cache 一致性 fence；同 kernel 内两维度可能都缺，hang/野指针分别走两条。
- **ascendc-debug/device_stage_tiling_snapshot_lifetime**：moe_distribute_dispatch 的「UB Reset 后引用旧 LocalTensor」本质是 device stage（kernel）tiling/buffer snapshot lifetime 错乱——Init 阶段的 buffer 布局经 Reset 失效，后续引用须显式重 snapshot（重 Init + 重 Get）。该 debug pattern 是本 manifestation 的原始正源。
