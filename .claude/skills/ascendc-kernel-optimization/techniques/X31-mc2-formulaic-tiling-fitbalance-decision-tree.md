# MC2 公式化 tiling / FitBalance 流水配平 / DecisionTree 查表（X31）

MC2（通信-计算融合）算子的 tiling 不能用通用启发式搜索，需要把通信时长与计算时长建模成 tile 尺寸的函数，**反解**出让两者配平的 longTileLen/shortTileLen（FitBalance 公式化），或把离线经验最优参数编码成 opaque int32 码、按 (M,K,N) 区间命中（DecisionTree 查表 / hash-code MKN table）。UB 侧另有一路公式化反解（按 buffer 占用解最大并行行数），与 X16 同源但此处服务于 MC2 通算配平的下游。三者同源——都是把"在线搜索 tiling"换成"离线建模 / 离线查表 + 在线零开销反解"。

## 本质：硬件为什么需要 + 数学/算法原理 + 为什么有效（深挖）

### 硬件为什么需要

MC2 算子（matmul + AlltoAll / ReduceScatter / AllGather / AllReduce）的 host tiling 若走通用切分（如纯按 baseM 均匀切 N 块），会出现两类浪费：

1. **通信 / 计算时长不配平 → 流水气泡**。AlltoAll 把 M 切成多块轮流发，第 i 块通信进行时 cube 算第 i+1 块。若通信时长 ≠ 计算时长，慢的一端会让快的一端空等。纯均分几乎不可能自然配平——通信时长随 tile 线性增长（带宽主导，含 RDMA 往返固定项），计算时长随 tile×K×N 三次项增长（cube 算力主导），两条曲线斜率不同，必须**反解交点**。
2. **tiling 在线搜索耗时**。host tiling 跑在 CPU 上，对每 shape 在线跑启发式搜索（分核 / baseM / tileCnt 多维组合）会显著拉长首 run。LLM 训练 / 推理 shape 高度集中在若干离散档（M∈{1024,2048,4096,8192,...}），离线把每档经验最优参数压进查表，在线零开销命中。

硬件层面对通信时长的影响：A5 (950) `ub_size=253952` (248KB)、`l2_size=33554432` (32MB)、`ai_core_cnt=8`；A2A3 (910B1) `ub_size=196608` (192KB)、`l2_size=201326592` (192MB)、`ai_core_cnt=24`（源 AscendC_platform/*.ini）。两代平台 HCCL 走不同物理通路：A5 可走 CCU（`HCCL_SERVER_TYPE_CCU`，单机 UB 域低延迟）或 AICPU（可跨机 UB 域），A2A3 通信跑在 AICPU 上。通信通路的固定开销项（b 截距）不同，故拟合系数 (k,b) 必须分 rankDim / 分 commMode / 分 quantType 各测一组。

### 数学 / 算法原理

**1. FitBalance 公式化 tiling（A5 arch35）**：把 matmul / all2all / permute / dynamicPerToken 时长都建模成线性函数 `y(us) = k·x(MB) + b`，系数离线实测拟合后写死成 `map` 表（`allto_all_matmul_fit_balance_tiling.cpp:26-44`：matmul/all2all/permute/dynamicPertoken 各有 KMap/BMap，按 QuantType∈{FP/KC/MXFP8/MXFP4} 和 rankDim∈{4,8} 分档）。

- **配平交点反解**：求 `T_matmul(M*) = T_all2all(M*)` 的 M*。两式相减：
  `(all2allK·coreNum·dtypeSize - matmulK·N)·M* = (matmulB - all2allB)·coreNum·ONE_MBYTE / K`
  解出 `M* = (matmulB-all2allB)·coreNum·ONE_MBYTE / (K·(all2allK·coreNum·dtypeSize - matmulK·N))`（`CalcMWhenT1EqualT2`，`fit_balance_tiling.cpp:185-199`）。分母含 N 与 dtypeSize，体现"通信随 tile 字节线性、计算随 tile×K×N 线性"的斜率差。
- **长短块设计**：M 不一定是 M* 的整数倍。配平后构造一块短块 + 若干长块。短块位置由"哪段总时长更大"决定：总通信时长 > 总计算时长则短块在后（短块通信需掩盖长块计算，`cutRes.shortTileAtBack=true`，`fit_balance_tiling.cpp:54-58`）；反之短块在前（通信无数据依赖，短块越短越好，`fit_balance_tiling.cpp:91-94`）。
- **长块反解**：短块定下后反解长块 `longTileLen = CalcMByTime(T_comm(shortTileLen))`（通信主时）或 `InverseCommTime(T_matmul(shortTileLen))`（计算主时），最后 `longTileLen = longTileLen > ALIGN_M ? longTileLen : 256`，并对齐到 ALIGN_M=256（`fit_balance_tiling.cpp:126-127`，`ALIGN_M` 在 :45 定义）。
- **maxTileCnt 上限**：受 HCCL ffts 队列大小约束，`MAX_TILE_CNT=16`（`hccl_formulaic_tiling.h:38`，`OneCalcOneCommBase` 构造时 `SetMaxTileCnt(MAX_TILE_CNT)`，`hccl_formulaic_tiling.h:132`）。AICPU 模式额外有 `AICPU_TILING_COST=100` / `CCU_TILING_COST=10`（`fit_balance_tiling.cpp:46-47`）与 `aicpuTimeRate=1.5`（:61），按 `totalTpTime / COST` 算最大切分轮次并下取整（:63-72），AICPU 切分上限更小（通信开销更贵，切多反被吃掉）。
- **离散整除回退**：长块切不整时 `ReTilingByFactor`（`fit_balance_tiling.cpp:216-253`）用最小素因数分解找能整除的长块数，尽量切大减少轮次膨胀；都不行再退 `FitTileLengthDiscrete`。

**2. DecisionTree 查表 / hash-code MKN table（A2A3）**：把 (M,K,N) 离散区间 → 经验最优 tiling 参数组（m0/k0/n0/pValue/sendCoreNum/recvCoreNum）压进 `std::map<int, vector<vector<int>>>`，key 是 opaque int32 码（如 `59785264`、`160442416`），value 是 `(M_st,M_end,K_st,K_end,N_st,N_end)` 区间六元组列表（`aiv_mode_tiling.cpp:67-485` `g_matmulReduceScatterA2FourRankINT8CodeMap` 等多张表 / `tiling_910b.cpp:486-821` `g_alltoAllMatmulNPU910B*tilingCodeMap`）。

- **位域解码**：opaque 码一次性带多个参数。`DecodeTilingData(code, ...)` 按位段拆：`allto_all_matmul` 910B 拆 `5|5|4|高位` 三段掩码 `(code & 31)`×2 + `(code & 15)`（`tiling_910b.cpp:1255-1264`），分别取 `allToAllRecvCoreNum/allToAllSendCoreNum/pValue/m0`；`matmul_reduce_scatter_v2` 的 `ReduceScatterV2DecodeTilingData`（`aiv_mode_tiling.cpp:735`）同理。位域紧凑、无树遍历开销。
- **区间命中**：`GetValueFromMKNConditionMap(m,k,n,defaultValue,conditionMap)`（`aiv_mode_tiling.cpp:685-700` / `tiling_910b.cpp:1214-1229`）线性扫表，`m>M_st && m<=M_end && k>... && k<=... && n>... && n<=...` 半开半闭区间命中即返 key（opaque 码），全 miss 返 `defaultValue`。
- **packFactor 折半通信（fp4）**：`gmmX==gmmWeight==FLOAT4_E2M1` 时 `PACK_FACTOR=2`（`a2av_gmm_utils.h:42-46`），HCCL 用 INT8 通信（`HCCL_DATA_TYPE_INT8`，`a2av_quant_tiling_common.cpp:273`），`commOutLen/permuteOutSize` 均除 packFactor，通信量减半。

**3. UB 公式化反解（MC2 下游 / 与 X16 同源）**：通算配平后，每 tile 内 UB 能装多少行还需反解。grouped_matmul_swiglu_quant_v2 用 `8.5·row·n + 4·alignUp(row,8) + 6n + 64 <= ubSize`（A8W4，WEIGHT_FACTOR=8.5；A4W4=4.5）二次/线性混合不等式反解 maxProcessRowNum（`grouped_matmul_swiglu_quant_v2_base_tiling.cpp:56-97`）。quant_batch_matmul_v4 arch35 pergroup 用 `ubCalcM = elesize / (4·ubCalcN + 1.5·groupSizeK)` 反解（`NUM_GROUP_SIZE_K_FACTOR=1.5`，`quant_batch_matmul_v4_pergroup_arch35_tiling.cpp:64-65`），elesize 先扣 `aivM·baseN` + 多个 `alignUp(aivM,8)` 对齐项 + `3.5·ubCalcN`（:55-61）。

**4. 公式化切块平衡 AIC/AIV（batch_mat_mul_reduce_scatter_allto_all）**：按 `epGroupSize/tpGroupSize/EOverEp` 与 AIC 核数算 `localTileE/domesticTileE/localTileC`，使 4 套 BMM tiling（local/localTail/domestic/domesticTail）各自适应 M/N（`batch_matmul_reduce_scatter_all_to_all_tiling.cpp:364-408` `SetMatmulTilingBatchMatMulReduceScatterAlltoAll`，tailLen==0 时跳过 tail tiling，:385/:400）。

**5. 空 tiling + 恒 TilingKey=0（drain-only 算子）**：engram_fetch_wait 无数据计算无分块，`EngramFetchWaitTilingData` 为空结构体（`engram_fetch_wait_tiling_data.h:22` `struct EngramFetchWaitTilingData {};`），TilingFunc 只做 dtype 校验 + `SetBlockDim` + 固定 workspace（`engram_fetch_wait_tiling.cpp:59-89`），host/kernel 间零 tiling 字段传递。

### 为什么有效

1. **省 host tiling 搜索时间**。查表是 O(表项数) 线性扫，公式化是 O(1) 解析解，比多维启发式搜索快数个量级。LLM shape 集中，离线压表覆盖率高。
2. **通算精确配平无气泡**。长短块由实测拟合系数反解，通信时长与计算时长逐 tile 对齐，cube 与网络都不空转。ALIGN_M=256 让 M 对齐通信边界（HCCL 按 256B 块传输），避免跨块拆包。
3. **CCU / AICPU mode 自适应**。A5 单机走 CCU（低延迟、不限 tileCnt），跨机走 AICPU（tileCnt 收紧到 6 避免通信展开开销超过计算）。commMode 影响 TilingKey（COMMMODE 维）与 maxTileCnt。
4. **opaque 码紧凑**。一个 int32 带 4-8 个参数，省 tilingdata 字段数与反序列化开销，kernel 侧位域解码比 switch-case 快。

## 跨算子呈现

| 算子 | 类 | arch | 本算子呈现/变体 | 触发条件 | file:line |
|---|---|---|---|---|---|
| allto_all_matmul | mc2 | A5 | arch35 FitBalance 拟合公式化 tiling（4/8 卡）：`y=k·MB+b` 模型分拟 matmul/all2all/permute/dynPertoken 时间，`CalcMWhenT1EqualT2` 反解配平交点 M*，M 对齐 ALIGN_M=256 求最优长短块 | arch35 rankDim∈{4,8}，FitBalance tiling 路径 | allto_all_matmul_fit_balance_tiling.cpp:26-44（拟合系数表）；:45（ALIGN_M=256）；:46-47（AICPU/CCU TILING_COST）；:103-128（CalcLongTileLen）；:185-199（CalcMWhenT1EqualT2）；hccl_formulaic_tiling.h:38（MAX_TILE_CNT=16）；:132（SetMaxTileCnt） |
| allto_all_matmul | mc2 | A2A3 | arch22 910B 查表 tiling：opaque code 一次性带 m0/pValue/sendCoreNum/recvCoreNum，`DecodeTilingData` 拆 `5\|5\|4` 位（掩码 31/31/15） | 910B 全部 (rankDim,quantType) 组合 | allto_all_matmul_tiling_910b.cpp:486-821（g_*tilingCodeMap 多张）；:1214-1229（GetValueFromMKNConditionMap，defaultValue 回退）；:1255-1264（DecodeTilingData 5/5/4 位解码） |
| allto_allv_quant_grouped_mat_mul | MC2 | A2A3/A5 | fp4 半字节通信：gmmX=gmmWeight=FLOAT4_E2M1 时 PACK_FACTOR=2，HCCL 用 INT8 通信，commOutLen/permuteOutSize 除 packFactor，通信量减半 | gmmX=gmmWeight=FLOAT4_E2M1（fp4 量化） | a2av_gmm_utils.h:42-46（PACK_FACTOR）；a2av_quant_tiling_common.cpp:264-273（SetHcclTiling + HCCL_DATA_TYPE_INT8）；（mx_tiling.cpp:531-534 / scheduler.h:51-54 在同仓 arch35 路径，packFactor 除法 — trace 至 a2av_gmm_utils.h 确认 PACK_FACTOR 定义点） |
| batch_mat_mul_reduce_scatter_allto_all | MC2 | A2A3/A5 | 公式化切块平衡 AIC/AIV：按 epGroupSize/tpGroupSize/EOverEp 与核数算 localTileE/domesticTileE/localTileC，4 套 BMM tiling（local/localTail/domestic/domesticTail）各自适应 M/N；tailLen==0 跳过 tail tiling 避免空 BMM | 任意 shape（公式化路径） | batch_matmul_reduce_scatter_all_to_all_tiling.cpp:364-408（SetMatmulTilingBatchMatMulReduceScatterAlltoAll）；:385（localTileC.tailLen==0 跳过）；:400（domesticTileC.tailLen==0 跳过） |
| engram_fetch_wait | mc2 | A2A3/A5 | 空 tiling + 恒 TilingKey=0 去 tiling 反序列化开销：`EngramFetchWaitTilingData` 为空结构体，TilingFunc 只做 dtype 校验 + SetBlockDim + 固定 workspace | drain-only 同步算子（fetched 透传，无数据计算无分块） | engram_fetch_wait_tiling_data.h:22（`struct EngramFetchWaitTilingData {};`）；engram_fetch_wait_tiling.cpp:59-89（EngramFetchWaitTilingFunc：dtype 校验 + CalcTschBlockDim + SetWorkSpace + SetTilingKey） |
| matmul_allto_all | mc2 | A5 | COMM_MODE CCU vs AICPU 选择：comm_mode attr（默认 "ai_cpu"），A5 模板参数 COMMMODE 选 `HCCL_SERVER_TYPE_CCU` 或 `HCCL_SERVER_TYPE_AICPU`，影响 TilingKey（COMMMODE 维）与 maxTileCnt（AICPU 受限，CCU 不限） | arch35（A5）仅，comm_mode attr | matmul_allto_all_def.cpp:115（`Attr("comm_mode").Optional().String("ai_cpu")`）；matmul_allto_all_apt.cpp:111-112（constexpr HcclServerType COMMMODE 选择）；allto_all_matmul_fit_balance_tiling.cpp:46-47,63-65（AICPU/CCU TILING_COST 与 maxTileCnt） |
| matmul_reduce_scatter_v2 | MC2 | A2A3 | Hash-code MKN tuning tables（largeM）：opaque int32 code 编码 8 个 tiling 参数位域，key 是 code，value 是 (M,K,N) 区间六元组列表，线性扫表命中 | A2A3，not smallM | matmul_reduce_scatter_v2_aiv_mode_tiling.cpp:67-485（g_*CodeMap 多张表，opaque code 如 59785264/160442416）；:685-700（GetValueFromMKNConditionMap，:699 defaultValue 回退）；:735（ReduceScatterV2DecodeTilingData 位域解码）；:43（CCL_BUFFER_MIN_BYTES=200MB） |
| matmul_reduce_scatter_v2 | MC2 | A5 | ScheduleMode(1) exclusive full-core：PostTiling 强制所有核 idle 再 launch，因多核同步指令（SyncAll/CrossCore）否则会死锁 HCCL 网络 | 全 A5 路径（PostTiling） | matmul_reduce_scatter_v2_tiling.cpp:205（PostTiling SetScheduleMode(1)）；quant_bmm_reduce_scatter_tiling.cpp:665（quant 路径同设） |
| quant_batch_matmul_v4 (aclnnQuantMatmulV5) | nn-matmul / quant-batch-matmul | A2A3/A5 | UB 工作区公式化预算（CalcDequantTiling）：`ubCalcM = elesize / (4·ubCalcN + 1.5·groupSizeK)`，elesize 先扣 aivM·baseN + 多个 alignUp(aivM,8) + 3.5·ubCalcN | A2A3 Pergroup / arch35 PERGROUP | quant_batch_matmul_v4_pergroup_arch35_tiling.cpp:47-70（CalcDequantTiling）；:55-61（elesize 减项）；:64-65（NUM_GROUP_SIZE_K_FACTOR=1.5 与 ubCalcM 公式）；:130（DoOpTiling 调用点） |
| grouped_matmul_swiglu_quant_v2 | gmm | A2A3 | UB 反解 maxProcessRowNum 公式化预算：`8.5·row·n + 4·alignUp(row,8) + 6n + 64 <= ubSize`（A8W4）或 `4.5·...`（A4W4），初估后 while 递减补偿对齐 | A2A3 base tiling，按 A8W4/A4W4 选 WEIGHT_FACTOR | grouped_matmul_swiglu_quant_v2_base_tiling.cpp:56-97（CalMaxRowInUbA8W4，:65 公式注释）；:99-126（CalMaxRowInUb pertoken 路径，:120-121 maxRowInUb<1 报错）；:243/:245（调用点选 A8W4/pertoken） |
| ai_infra_matmul | omni-matmul | A2A3/A5 | DoSmallShapeTiling + FormulaicBaseBlockTiling：小 shape 压 baseN/baseM 到 128 避免 L0C 浪费，按 trans 4 组合 + 256B 对齐分派 baseMNK；supportL12BtBf16 时不进小 shape 走 FormulateBasicBlockDavid | m<256 ∨ n<256（!supportL12BtBf16）或 smallBlockNum（baseBlock 数<usedCoreNum） | matmul_v3_base_tiling.cpp:619（isNZNZ + supportL12BtBf16 门）；:678-682（smallBlockNum/smallShape + !supportL12BtBf16 → DoSmallShapeTiling）；:1380-1383（DoSmallShapeTiling 调 FormulaicBaseBlockTiling）；:1501（FormulaicBaseBlockTiling 定义） |

## shape 驱动选择（阈值 + 为什么）

- **rankDim∈{4,8}（A5 FitBalance）**：拟合系数表只覆盖 4/8 卡（`all2allKMap/all2allBMap` key 只有 4/8，`fit_balance_tiling.cpp:38-39`）。其它 rankDim `GetRank()` 强制 clamp 到 4（`fit_balance_tiling.cpp:291-296`）。为什么 4/8：单机 8 卡 / 半机 4 卡是 TP 主流档，离线拟合只覆盖这两个就够。
- **CALC_COMM_RATIO（A5 配平阈值）**：`ratioCalcComm_ = max(T_comm,T_calc)/min(...)`（`fit_balance_tiling.cpp:52`），`ratioCalcComm_ < CALC_COMM_RATIO` 时才尝试反解交点（:77 `isCalcCommBalance`），否则直接用 ALIGN_M 短块。为什么：差距太大时反解出的 M* 会让长块极长 / 短块极短，反不如固定对齐。
- **minCutTime=100us / 总长度<两倍短块（A5）**：`(T_calc+T_comm)<100us` 或 M<2·shortTileLen 不切（`FitTileLengthDiscrete`，`fit_balance_tiling.cpp:258-265`）。为什么：太小切片通信展开开销（每轮 RDMA 往返）超过计算节省。
- **AICPU TILING_COST=100us/CCU=10us**：每轮 tiling 固定开销（`fit_balance_tiling.cpp:46-47`），AICPU 比 CCU 贵 10 倍，故 AICPU 模式 maxTileCnt 自然收紧。`tempMaxTilingNum = T_comm/COST`（:63-65），下界 3.0（:67-68，至少 3 轮）。
- **m<256 ∨ n<256 → 小 shape tiling（ai_infra_matmul）**：`baseM/baseN=128` 比 256 更小，避免 L0C 浪费。门是 `!supportL12BtBf16`（`matmul_v3_base_tiling.cpp:681`），supportL12BtBf16（910B1/A5）时小 shape 也走正常 FormulateBasicBlockDavid。
- **opaque 码区间半开半闭**：`m>M_st && m<=M_end`（`aiv_mode_tiling.cpp:691-693` / `tiling_910b.cpp:1220-1222`）。为什么半开半闭：相邻区间无重叠无空隙，避免边界 shape 双命中或漏命中。

## 实现变体对比（A2A3 vs A5 / 算子间）

| 维度 | A2A3（910B） | A5（950 / arch35） |
|---|---|---|
| 通算配平路径 | 查表（hash-code MKN table）为主 | FitBalance 公式化反解为主 |
| 通信通路 | AICPU（固定跑 AI CPU） | CCU（单机 UB 域）/ AICPU（跨机）可选，comm_mode attr |
| 拟合系数 | 无（查表） | 离线实测 (k,b)，按 quantType×rankDim 分档 |
| maxTileCnt | 受 HCCL window 与 ffts 队列约束 | MAX_TILE_CNT=16（CCU），AICPU 按 T_comm/100 收紧 |
| opaque 码 | int32 位域，5\|5\|4 解码 sendCore/recvCore/pValue/m0（allto_all_matmul 910B） | 不用 opaque 码（公式化直接产 tilingdata 字段） |
| 同步 | GM flag 轮询（peer-mem window） | CrossCore flag + ScheduleMode(1) exclusive（多核同步需全核 idle） |

**算子间变体**：

- **allto_all_matmul** 是 FitBalance（A5）/ 查表（A2A3）双路径最完整的样本，两代平台各走一条。
- **matmul_reduce_scatter_v2** A2A3 用 opaque hash-code 表（`59785264` 这种大数是 8 参数位域拼装），A5 用 ScheduleMode(1) 保证多核同步安全（不是优化是必需）。
- **allto_allv_quant_grouped_mat_mul** 额外有 fp4 packFactor=2 通信量减半，是查表 + 公式化之外的 shape 驱动变体。
- **batch_mat_mul_reduce_scatter_allto_all** 用公式化切块（不查表不拟合时长），按 epGroupSize/tpGroupSize 算 4 套 BMM tiling，是"公式化"但不"配平"的中间形态。
- **grouped_matmul_swiglu_quant_v2 / quant_batch_matmul_v4** 是 UB 侧公式化反解（非通算配平），服务单算子内部 UB 预算，与 X16 同源。
- **engram_fetch_wait** 极端变体：drain-only 算子 tiling 完全空，是"不需要 tiling 也是 tiling 策略"的退化情形。

## 收益

1. **省 host tiling 时间**：查表 O(表项) / 公式化 O(1) vs 通用搜索多维组合，首 run 与 shape 变化时收益最明显。
2. **通算配平无气泡**：FitBalance 反解让 cube 与网络逐 tile 对齐，ALIGN_M=256 对齐通信边界避免拆包。
3. **跨机自适应**：A5 comm_mode 让单机走 CCU 低延迟、跨机走 AICPU，TilingKey 自动分流。
4. **fp4 通信量减半**：PACK_FACTOR=2 + HCCL INT8，AlltoAllv 类算子通信带宽压力降一半。
5. **UB 榨干不越界**：公式化反解 maxRowInUb/ubCalcM，n 大时直接报错而非写穿 UB。

## 负优化条件

- **查表全 miss 回退 defaultValue**：`GetValueFromMKNConditionMap` 未命中返 defaultValue（`aiv_mode_tiling.cpp:699` / `tiling_910b.cpp:1217`），可能不是该 shape 最优。LLM 新增 shape 档（如 M=14336）未离线压表会静默走次优。
- **AICPU 模式切分过多**：`maxTileCnt` 受 AICPU_TILING_COST=100 限制（`fit_balance_tiling.cpp:46,63`），切多反而被通信展开开销吃掉。误把 AICPU 当 CCU 用（跨机强制 CCU）会通信失败。
- **小 shape 用 AICPU 通信展开开销超计算**：`fit_balance_tiling.cpp:69` NoCutTiling 阈值 ~80us，小 shape 强切反劣化。
- **maxRowInUb<1 无回退**：`grouped_matmul_swiglu_quant_v2_base_tiling.cpp:120-121` n>(ubSize-72)/19≈10330 时 maxRowInUb<1 直接报错，无降级路径。
- **dbL0C=1 性能退化**：`allto_allv_quant_grouped_mat_mul` 的 `tt_tiling.cpp:132-133` l0cRequired>l0cSize 时 dbL0C 由 2 降 1（关双缓冲 L0C），为正确性牺牲性能。
- **expertNum 盲目加大撑爆 L1/L0C**：`CalcExpertNum` perRankTotalMN≥20MB 强返 4（`common.h:74-102`），误加大 expertNum 减 loop 数会撑爆 L1/L0C。
- **comm_mode attr 路径误配**：A3（910_93）强制 `comm_mode=='ai_cpu'`（`fp_matmul_allto_all_tiling_910_93.cpp:255`），传 ccu 报错；A5 CCU 仅单机 UB 域，跨机用 CCU 通信失败但可能无早期校验。
- **恒 TilingKey=0 的隐性风险**：engram_fetch_wait 当前安全，但若未来该算子需按 shape/dtype/channels 分流，恒 0 会变"所有 shape 挤一条路径"的性能负优化或正确性隐患。

## debug 失效模式（related_negopt AC-0xx）

- **AC-016 mixed_aic_aiv_coreidx_crosscore_hang**：MIX AIC/AIV 配置（KERNEL_TYPE_MIX_AIC_1_2）+ CrossCoreSetFlag/WaitFlag + coreIdx 配对。coreIdx 必须用 `GetBlockIdx()/GetSubBlockNum()` 不能裸用 GetBlockIdx。SyncAll 需 `SetScheduleMode(1)`（batch_mode=1）。误配 → 507014 / hang。本簇高频：allto_all_matmul（arch35 pipeline CrossCore flag）、batch_mat_mul_reduce_scatter_allto_all（1C2V + 大量 SyncAll）、grouped_matmul_swiglu_quant_v2（arch35 MxA8W4 MIX）、matmul_reduce_scatter_v2（A5 A2A path）。debug 先核 `CalcTschBlockDim` 与 SyncAll count 配对，不要在 ring flag 上叠补丁。
- **AC-012 multi_task_pipeline_drain**：MTE3 异步写回期间复用 UB/TBuf 需反向依赖（`PipeBarrier<PIPE_ALL>` 或显式 SetFlag/WaitFlag）。batch_mat_mul_reduce_scatter_allto_all 的 Shard0 ReshapeAfterBmm 内层循环 DataCopyPad 写 GM 后复用 bmmOutTmp（`shard_zero.h:735-738,880-893`）是正例（已显式 MTE2_MTE3/MTE3_MTE2 配对）；engram_fetch_wait 无 MTE3 写回不触发，但生产端 fetch relay buffer 若解耦不彻底会在 wait 端表现为 drain 永不返回（伪 hang），根因在 fetch 端 UB 生命周期。
- **AC-038 fetch_eventid_inner_loop_wrap**：核内 event id 内层循环复用致状态残留。engram_fetch_wait 分支B（totalBlocks<numRanks_）有 for 循环（`arch35.h:88`），每轮 Drain 内部若 Hcomm 用 FetchEventID/SetFlag/WaitFlag 且循环复用 event id，长 numRanks（最多 1024）下可能 event 池耗尽。当前 Hcomm::Drain 内部未 trace（闭源 adv_api/hcomm），列为 untraced 风险点。大 rankSize 训练 drain hang 优先怀疑此。
- **stale op-api .so / 二进制指纹**：matmul_allto_all `DynamicCompileStaticFlag(true)+jitCompile static_false`（`def.cpp:119/192/253`），改 tiling 后未重装 .so 运行时复用旧二进制 tiling，表现为"tiling 改了但行为没变"。EZ 报错码尾随编译期常量检测（见 build-errors skill）。
- **HCCL_BUFFSIZE / CCL buffer 不足致通信截断（假 pass）**：`CCL_BUFFER_MIN_BYTES=200MB`（`aiv_mode_tiling.cpp:43`），env 配小了 `GetCclBufferSize` 失败仅 OP_LOGW skip（`tiling_910b.cpp:831`），上板可能通信数据截断但无报错。
- **L2 真假值不一致致 tiling 误算**：quant_batch_matmul_v4 B4 平台 L2 物理是 168MB、上层报 96MB，`SetPlatformInfoForTiling` 反纠正回 L2_REAL_SIZE=168（`pergroup_arch35_tiling.cpp:289`，L2_FAKE_SIZE=96/L2_REAL_SIZE=168 在 :31-32）。不纠正 → DoL2CacheTiling 过度切分性能劣化。debug 见 mTileCntl2/nTileCntl2 异常多先查 L2 size。
- **supportMmadS8S4 探测路径依赖 compileInfo 初始化**：quant_batch_matmul_v4 顶层 dispatch（`tiling_registry.cpp:46-61`）compileInfoPtr==nullptr 走 runtime platformInfo 探测，否则用 compileInfo。若 TilingParseForQuantBatchMatmulV4（:102-104）未正确填 supportMmadS8S4 → 950 误走 arch35 默认路径而非 LUT → 查表能力丢失。
- **TilingKey≠量化模式选择源**：allto_allv_quant_grouped_mat_mul 量化模式由编译期 `ORIG_DTYPE_GMM_X_SCALE` 宏选（`a2av_gmm_utils.h:36-52`），TilingKey 只编码 transGmmWeight/transMmWeight/commMode 三项。误以为改 TilingKey 能切 quant 模式 = 负优化方向。
- **AC-031 k_padded_65536_a_stride_limit**：大 K（ND2NZ_ON_THE_FLY_LIMIT=65535）A-side stride 风险。ai_infra_matmul / grouped_matmul_swiglu_quant_v2 a8w8 A2A3 K 大时 LoadData2D srcStride/dstStride 接近溢出，baseM=1 可能触发 AICore illegal config。

## 硬件约束（ini 真值）

源 `AscendC_platform/*.ini`（权威，本 skill 不维护第二份平行真值表）：

| SoC | ub_size | l1_size | l2_size | ai_core_cnt | 备注 |
|---|---|---|---|---|---|
| Ascend910B1 (A2A3) | 196608 (192KB) | 524288 (512KB) | 201326592 (192MB) | 24 | MC2 A2A3 查表路径主力平台；UB 是 CalMaxRowInUb/ubCalcM 反解的上界 |
| Ascend950DT_950x (A5) | 253952 (248KB) | 524288 (512KB) | 33554432 (32MB) | 8 | MC2 A5 FitBalance 公式化路径主力平台；CCU/AICPU comm_mode 自适应 |

相关常量（源码定义，非 ini）：

- `MAX_TILE_CNT=16`（`hccl_formulaic_tiling.h:38`）— OneCalcOneCommBase 构造时 SetMaxTileCnt 上限，受 HCCL ffts 队列大小约束。
- `ALIGN_M=256`（`fit_balance_tiling.cpp:45`）— M 对齐通信边界，HCCL 按 256B 块传输。
- `AICPU_TILING_COST=100` / `CCU_TILING_COST=10`（`fit_balance_tiling.cpp:46-47`）— 每轮 tiling 固定开销（us），AICPU 比 CCU 贵 10 倍。
- `CCL_BUFFER_MIN_BYTES=200MB`（`aiv_mode_tiling.cpp:43`）— HCCL buffer 下限校验。
- `ND2NZ_ON_THE_FLY_LIMIT=65535`（`common.h:60`）— K 维 stride 上界，接近 65536 时 A-side multi-row stride 风险（AC-031）。
- `L2_REAL_SIZE=168 / L2_FAKE_SIZE=96`（`pergroup_arch35_tiling.cpp:31-32`）— B4 平台 L2 真假值纠正常量。

> 注：`packFactor` 在 fp4 (FLOAT4_E2M1) 时为 2（`a2av_gmm_utils.h:42-46`），通信量减半；非 fp4 为 1。`aicpuTimeRate=1.5`（`fit_balance_tiling.cpp:61`）是 AICPU 相对 CCU 的时长比率。`CALC_COMM_RATIO`（`fit_balance_tiling.cpp:77`，定义在同头文件）是通算配平阈值，超此值不反解交点。
