# L1/L0 depth 与 stepKa/stepKb 错峰深度调优（X07）

本簇覆盖 7 个算子，跨 gmm / mc2 / nn-matmul / omni-matmul 四类。核心是 Cube 通路 K 方向搬运节奏的三个旋钮——L1 内 depthA1/depthB1 决定 K 复用深度、L0 内 stepKa/stepKb 决定 MTE1 两路搬运是否错峰、dbL0c 决定 L0C ping/pong 双缓冲——外加多核 K-shuffle 错峰（gemm_v3 enShuffleK）与 NZ 分形 baseN 对齐补偿（weight_quant_batch_matmul_v2）。共性触发条件：Cube GEMM 且 K 维可切，L1/L0 容量预算允许 depth 调整。

## 本质

### 硬件为什么需要

Cube 计算通路有三层片上存储，K 方向数据在它们之间接力：

- GM → L1（MTE2 搬运）：A/B 矩阵切块驻留 L1
- L1 → L0A/L0B（MTE1 搬运）：Cube 前的最后一次缓冲
- L0C（Mmad 写）→ UB（Fixpipe 搬运）：结果落回

K 方向有三个独立旋钮：

- **depthA1 / depthB1**：L1 内 K 方向驻留的 baseK 数（A 侧 depthA1、B 侧 depthB1）。depth 越大，同一块 A/B 在 L1 被多次复用，减少 GM→L1 往返；L1 容量固定（910B1/B3 512KB、950 512KB），depth 越大单 tile 占满 L1，挤压另一侧。
- **stepKa / stepKb**：L0 单缓冲槽的 baseK 数，等于 `depthA1 / DB_SIZE`（`DB_SIZE=2` 即 L0A/L0B 双缓冲）。这是 L1→L0 的搬运粒度，也是错峰节拍。
- **dbL0c**：L0C 双缓冲（=2 ping/pong / =1 单缓冲），让 Cube 写 L0C 与 Fixpipe→UB 重叠。

### 数学/算法原理

**depth 由 L1 容量反推**。ai_infra_matmul `CalL1Tiling`（`ai_infra_matmul_base_tiling.cpp:583-584`）是范式写法：

```
depthA1 = totalL1Size / 2 / baseM / baseK / aDtypeSize
depthB1 = totalL1Size / 2 / baseN / baseK / bDtypeSize
```

两路各占 L1 一半，再校验 `depthA1*baseM + depthB1*baseN` 是否超 L1，超则把较窄一侧（baseM<=baseN 砍 A，否则砍 B）折半（:588-594）。gmm arch35 WeightNz 路径（`grouped_matmul_swiglu_quant_v2_basic_tiling.cpp:751-776`）按 MTE2 单次有效载荷（64KB）反算 depth 再向上取整到 2 的幂以匹配 L0 双缓冲。

**stepKa/stepKb 错峰对齐**。算出 depth 后，`stepKa = depthA1/DB_SIZE`、`stepKb = depthB1/DB_SIZE`（ai_infra :595-596），再强制一个为另一个的整数倍（ai_infra :601-605）——把较大 stepK 向下对齐到较小 stepK 的整数倍，让 A/B 两路 MTE1 搬运节拍嵌套而非碰撞。gmm arch35 `CalStepKs`（`grouped_quant_matmul_tiling.cpp:1502-1529`）同思路，G-B 量化路径额外把 stepKa/stepKb 封顶 4（量化每步 K 还要搬 scale，issue 项翻倍，>4 阻塞 issue queue）。

**dbL0c 条件双缓冲**。gmm arch35 `InitCommonL1TilingFields`（`grouped_quant_matmul_tiling.cpp:1349-1350`）：

```
dbL0c = (baseM * baseN * DATA_SIZE_L0C * DB_SIZE <= l0cSize) ? DB_SIZE : 1
```

`DATA_SIZE_L0C=4`（fp32 累加），910B l0cSize=128KB、950 l0cSize=256KB。baseM*baseN*8 超 l0cSize 即关双缓冲，防 L0C 溢出。

### 为什么有效（深挖）

**depth 大 → K 复用多**：depthA1=N 意味着 A 矩阵同一段 K 在 L1 被 N 次（Mmad 沿 N 方向推进时）复用，GM→L1 的 A 搬运次数降为 1/N。代价是 L1 占用 ×N。

**stepK 错峰 → MTE1 两路不撞**：L0A/L0B 是独立 buffer（各 64KB），但共享 MTE1 issue 通道。stepK 不对齐会引发 issue 排队，对齐后两路搬运节拍嵌套、issue 通道无空泡。

**dtype 调深 → L1 K 自适应**：低比特 dtype（int4/int8）cube 吞吐高、单元素字节少，同 L1 容量可装更多 baseK。mega_moe arch22（`mega_moe.h:232-236`）与 allto_all_matmul arch22（`allto_all_matmul.h:248-255`）按 BType 静态切换 L1/L0 K tile——W4A8 L1=1024/L0=256、INT8 L1=512/L0=128、BF16 L1=256/L0=64——让低比特 dtype 充分利用 L1/L0 减 GM 取数次数。

**dbL0c=2 ping/pong**：Cube 写 L0C ping/pong 双槽，与 Fixpipe→UB 重叠，掩盖 L0C→UB 搬运延迟。

## 跨算子呈现

| 算子 | 类 | arch | 本算子呈现/变体 | 触发条件 | file:line |
|------|----|----|----------------|---------|-----------|
| grouped_matmul_swiglu_quant_v2 | gmm | A5(arch35) | L1 K 配置动态切换 256/512：`mL1Size<=256 && nL1Size<=128` 时 kbL1Size 用 512，否则 256 | MxA8W4 ResplitController.SplitNByMultiCore 每个 basic block | `gmmsq_weight_quant_resplit_controller.h:205-209` |
| grouped_matmul_swiglu_quant_v2 | gmm | A5(arch35) | WeightNz depth 按 64KB 反算 + scaleFactorA/B 双向 cap[1,127] | arch35 MX 全量化 WeightNz basic_tiling | `grouped_matmul_swiglu_quant_v2_basic_tiling.cpp:751-776,819-887` |
| quant_grouped_matmul_inplace_add | gmm | A2A3+A5 | dbL0c 条件双缓冲：`baseM*baseN*4*DB_SIZE<=l0cSize` 开 2 否则 1 | arch35 InitCommonL1TilingFields 全路径 | `grouped_quant_matmul_tiling.cpp:1349-1350` |
| allto_all_matmul | mc2 | A2A3(arch22) | L1TileShapeK/L0TileShapeK 按 BType 自适应（int4=1024/256、int8=512/128、fp16=256/64） | 910B CatlassMatmul constexpr 静态分发 | `allto_all_matmul.h:248-255` |
| mega_moe | mc2 | A2A3(arch22) | GMM1/GMM2 L1/L0 tile 按 dtype 调深（W4A8 1024/256、INT8 512/128、BF16 256/64） | arch22 GMM 全路径 conditional_t | `mega_moe.h:232-236` |
| gemm_v3 | nn-matmul | A2A3 | K 维 shuffle（enShuffleK）：`(coreIdx+k)%tileDim.k` 重排 K 处理顺序错峰多核 | A2A3 多核 + tiling 算出 enShuffleK==1 | `gemm_v3_base_kernel.h:317,393` |
| weight_quant_batch_matmul_v2 | nn-matmul | A2A3+A5 | NZ baseN 对齐补偿：baseN 不整除 minCubeBaseN 时缩 baseK/stepKb/stepN/depthB1/depthA1 | CUSTOM + NZ + !transB + baseN*cubeBlockDimN 不整除 32(int4 64) | `weight_quant_batch_matmul_v2_tiling_custom.cpp:228-299` |
| ai_infra_matmul | omni-matmul | A2A3+A5 | CalL1Tiling 范式：depthA1=totalL1Size/2/baseM/baseK/dtype + stepKa/stepKb 错峰对齐 + dbL0c；NeedSolveFixBound 分支 baseM 派生自 l0CSize | supportL0c2out 全路径（base_tiling.cpp:575-607）/ NeedSolveFixBound N 非对齐（:1562-1598） | `ai_infra_matmul_base_tiling.cpp:583-607,1562-1598` |

注：quant_grouped_matmul_inplace_add 复用 gmm arch35 公共 `grouped_quant_matmul_tiling.cpp`（同 base_tiling 基类），manifest arches 标 `["A2A3","A5"]` 但 dbL0c 条件双缓冲仅在 arch35 basic_tiling 路径命中（A2A3 走传统 Mmad，dbL0c 由 V200 tiling 另算）。

## shape 驱动选择

### GMM arch35：mL1/nL1 双阈值（256/128）

`gmmsq_weight_quant_resplit_controller.h:205-209`：

```c
kbL1Size = (mL1Size <= L1K_DYNAMIC_CONFIG_M_THRESHOLD &&
            nL1Size <= MX_A8W4_L1_K_DYNAMIC_CONFIG_N_THRESHOLD) ?
               MX_A8W4_L1_K_CONFIG_512 : MX_A8W4_L1_K_CONFIG_256;
```

阈值来源（常量定义同文件 :84-91）：`L1K_DYNAMIC_CONFIG_M_THRESHOLD=256`、`MX_A8W4_L1_K_DYNAMIC_CONFIG_N_THRESHOLD=128`。

**为什么是这两个值**：M×N 块小（M≤256 且 N≤128）时单块 A/B 占 L1 小，K 方向可加倍（512 baseK）让更多 K 驻 L1，减少 GM→L1 次数。M 或 N 任一超阈值则单块已占满 L1 余量，K 退回 256 防溢出。这是按 L1 容量（950 512KB）反推的经验阈值，依赖 baseM/baseN/baseK 与 dtype。

### GMM arch35 WeightNz：64KB 反算 depth

`GetWeightNzDepthWithHighBW`（`grouped_matmul_swiglu_quant_v2_basic_tiling.cpp:765-776`）按 `MTE2_MIN_LOAD_SIZE_V120 / mnL1` 反算（`MTE2_MIN_LOAD_SIZE_V120=64KB`，`grouped_quant_matmul_tiling.h:46`）。大 M/N → mnL1 大 → depth 小；小 M/N → depth 大。再 2 的幂对齐（:771-774）匹配 L0 双缓冲。

### dbL0c：baseM*baseN*8 ≤ l0cSize

`grouped_quant_matmul_tiling.cpp:1349-1350`。910B l0cSize=128KB：baseM*baseN*8≤131072 → baseM*baseN≤16384 才开双缓冲（如 128×128=16384 刚好、256×128=32768 超→关）。950 l0cSize=256KB：阈值翻倍到 baseM*baseN≤32768。关双缓冲是 fallback 防溢出，非优化。

### allto_all_matmul / mega_moe arch22：BType 三档

`allto_all_matmul.h:248-255` 与 `mega_moe.h:232-236`（mega_moe 用 conditional_t、allto_all 用三元 `?:`，等价）：L1TileShapeK = int4→1024 / int8→512 / else→256；L0TileShapeK = int4→256 / int8→128 / else→64。三档按 `sizeof(BType)` 线性放大 L1 K 配置——dtype 字节减半则 K 容量翻倍。静态 constexpr，编译期定，无 shape 条件（所有 m0==128 的 GEMM tile 共用）。

### gemm_v3 enShuffleK：多核 + tileDim.k>1

`gemm_v3_base_kernel.h:317`：`shuffleK = enShuffleK_ ? (coreIdx_ % tileDim_.k) : 0`。tiling 阶段算出 `enShuffleK==1`（多核 + K 可切多块）后，每个核处理 K 块的起始偏移 = coreIdx % kLoop，让相邻核同一时刻访问不同 K 段。单核或 kLoop==1 时无收益。

### weight_quant_batch_matmul_v2 NZ：minCubeBaseN 整除

`tiling_custom.cpp:228-233`：`baseN*cubeBlockDimN % minCubeBaseN != 0` 触发补偿（minCubeBaseN=32，int4 时左移 1 即 64，:230-231）。补偿链（:234-272）：baseN 向下取整 → 若被向上对齐则 baseK 缩半向下取整到 16(BLOCK_CUBE) → 若 kL0 没缩则缩 stepKb/stepN + depthB1 → 超 L1 再缩 stepM/depthA1（AdjustL1Size :277-294）。

## 实现变体对比

### A2A3（arch22）vs A5（arch35）

**arch35 独有 depth 动态切换**（gmm 256/512、ai_infra CalL1Tiling 运行期按 totalL1Size 反推）。arch22 走固定 K 配置（gmm `KB_L1_SIZE=256`、allto_all/mega_moe constexpr 三档）。原因：arch35 basic_block 重写了 WeightNz 量化通路（`op_kernel/arch35/weight_quant_basic_block/`），引入 ResplitController + VCV basic block 架构，才有 shape 驱动 depth 调优；arch22 走传统 Mmad + L1Opt 路径。

**dbL0c 双缓冲 arch 间靠 l0cSize 自适应**：910B l0cSize=128KB（baseM*baseN≤16384）、950 l0cSize=256KB（≤32768），同一 `InitCommonL1TilingFields` 公式跨 arch 自动适配，无需 arch 分支。

**enShuffleK 仅 A2A3**（gemm_v3_base_kernel.h:317,393）：A5 Regbase 路径单核 SuperKernel，无多核 K-shuffle 需求。

### GMM WeightNz vs ND 路径

WeightNz 路径（`CalWeightNzL1Tiling`）才用 64KB 反算 depth + scaleFactor；ND 路径走 `CalL1Tiling`（`grouped_matmul_swiglu_quant_v2_basic_tiling.cpp:685` 三元选择），depth 由 `GetDepthA1B1` 按 L1 容量直接算，不涉及 scale 复用。本质区别：NZ 权重驻 L1 复用度高（depth 拉满），ND 权重每步重搬（depth 受 L1 余量直接约束）。

### gmm vs mc2 vs nn-matmul vs omni

- **gmm**（grouped_matmul_swiglu_quant_v2 / quant_grouped_matmul_inplace_add）：L1 depth 反算 + stepK 错峰 + dbL0c 条件双缓冲，最完整的三旋钮组合，且有 scaleFactor K 复用度约束（量化独有）。
- **mc2**（allto_all_matmul / mega_moe）：dtype 驱动 L1/L0 K 静态三档，编译期定，无运行期 shape 调优；depth/stepK 由 CatlassMatmul 模板内部按 l1Stages/l0AStages/l0BStages 常量（mega_moe.h:239-242 全=2）决定。
- **nn-matmul**（gemm_v3 / weight_quant_batch_matmul_v2）：gemm_v3 用多核 K-shuffle 错峰（cross-core 维度）；weight_quant 用 NZ baseN 对齐补偿（保证分形对齐不浪费 cube），目的不同于 L0 错峰。
- **omni-matmul**（ai_infra_matmul）：`CalL1Tiling` 是 depth/stepK/dbL0c 范式最清晰的实现（base_tiling.cpp:575-607），同仓 GemmV3 移植物。

## 收益

- **GMM arch35 256/512 动态切换**：小 M 小 N 块（M≤256, N≤128）时 L1 K 容量翻倍，GM→L1 A/B 搬运次数减半。具体收益依赖 K 总长与 dtype，未在本仓实测定量（未 trace 到 benchmark）。
- **WeightNz 64KB depth 反算**：保证 L1 单次搬运达 64KB，对齐 MTE2 burst 长度，带宽利用率最大化。
- **allto_all/mega_moe dtype 三档**：低比特 dtype L1 K 翻倍（int4=1024 vs bf16=256，4×），GM 取数次数相应下降 4×。compile 期常量无运行期开销。
- **stepK 错峰**（gmm/ai_infra）：定性收益是 MTE1 两路不撞，无量化实测数据（未 trace）。
- **gemm_v3 enShuffleK**：多核对 L2 cache line / DDR bank 错峰访问，降低 bank 冲突提升有效带宽。单核无收益。
- **weight_quant_batch_matmul_v2 NZ 补偿**：保证 NZ 分形对齐不浪费 cube 周期（非性能增益而是正确性/利用率保障）。

## 负优化条件

- **大 M/N 块退回 256**（gmm `gmmsq_weight_quant_resplit_controller.h:209`）：M>256 或 N>128 时 K 退回 256，不增加深度——此时强行 512 会 L1 溢出。
- **dbL0c=1 fallback**（`grouped_quant_matmul_tiling.cpp:1350`）：baseM*baseN*8>l0cSize 时关双缓冲。大 tile 时关双缓冲是 fallback 而非优化——L0C→UB 串行，可能反而是性能损失点。
- **depthInit 回退**（gmm `basic_tiling.cpp:754-759`）：64KB 反算出的 depth 超 L1 容量时回退相等 depth（depthA1=depthB1=depthInit），scaleFactor 复用度下降。
- **K 不足时 stepK 缩**（gmm `grouped_quant_matmul_tiling.cpp:1508-1514`）：`stepKa*baseK > kSize` 时 stepKa 降为 `CeilDiv(kSize, baseK)`，depthA1 也随之缩（:1528），L0 双缓冲槽位利用不充分。
- **gemm_v3 单核/kLoop==1 无 enShuffleK 收益**：多核多余取模开销。
- **weight_quant int4 minCubeBaseN 漏 ×2**（`tiling_custom.cpp:230-231`）：int4 时 minCubeBaseN 必须 `<<1`（=64），漏乘则 int4 NZ baseN 错位。负优化典型：baseN 被向上对齐（原 baseN<32）但忘了同步缩 baseK → L1 越界。
- **ai_infra_matmul depthA1==0 报错退出**（`base_tiling.cpp:1592`）：NeedSolveFixBound 分支若 l0CSize/baseN 算出 baseM=0 传导致 depthA1=0，直接 `CUBE_INNER_ERR_REPORT` 退出。属硬约束。
- **scaleFactor 超 [1,127]**（gmm `basic_tiling.cpp:878-885`）：直接报错返回失败，属硬约束非劣化。

## debug 失效模式

本簇算子相关的负优化 pattern（来自 cluster related_neg_optimization），改造 depth/stepK 时须同步核对：

- **AC-036 datacopy_transport_contract_units**（gmm）：ResplitController cacheline 对齐判断（`gmmsq_weight_quant_resplit_controller.h:127-131`）—— int4/fp4 检查 `kSize%256`，b8 检查 `kSize%128`，非对齐触发 `weightL2Cacheable` 路径（`UpdateGlobalAddr` 第 7 参），影响 weight 预取。改 depth/stepK 时若动了 kSize 对齐性，cacheline 判定跟着变。
- **AC-021/AC-023 int8_cube_b_l1_l0b_stride_contract**（gmm / weight_quant）：gmm ResplitController 用 `KB_L1_SIZE=256` 固定，MmadCompute 中 `k=CeilAlign(kL0,64)` 且 `unitFlag=3/2`；weight_quant NZ baseN 对齐（tiling_custom.cpp:228-299）与 int4 minCubeBaseN×2 是该系列约束的落地。改 cube baseN 或 K tile 须保 64/C0 对齐。
- **AC-031 k_padded_65536_a_stride_limit**（gmm / ai_infra_matmul）：gmm fusion key=3（a8w8 A2A3）K 较大时 LoadData2D 的 `srcStride/dstStride` 用 `CeilDiv(mL1AlignSize*ONE_BLK_SIZE, L0AB_OPERATE_UNIT=512)`，K 接近 65536 时 A 侧 stride 溢出风险；ai_infra_matmul `ND2NZ_ON_THE_FLY_LIMIT=65535`（`common.h:60`）同理。depth 调大时若同时大 K 须核 stride 上限。
- **AC-016 mixed_aic_aiv_coreidx_crosscore_hang**（gmm arch35 / allto_all / mega_moe / weight_quant / ai_infra）：gmm arch35 MxA8W4/MX 全量化路径是 MIX_AIC_1_2，`Process()` 用 `cubeBlockIdx>>1`（AIV）折算（`gmmsq_weight_quant_resplit_controller.h:119-121`），VCV 内 SetAicToAiv/SetAivToAic + WaitFlag 须严格成对；allto_all arch22 `allto_all_matmul.h:796` AlltoAll + pipeline `:85-92` 重度用 CrossCoreSetFlag/WaitFlag，910B tiling 强制 `SetScheduleMode(1)`；mega_moe arch22 `mega_moe_kernel_a3.hpp:280` CrossCoreWaitFlag 串 GMM1→GMM2；ai_infra_matmul MIXND2NZ 分支 host 恒 `SetScheduleMode(0)`（base_tiling.cpp:2059）安全，但若误触 split-K/V_HEAD_ND2NZ 而忘改 ScheduleMode 即挂死。改 depth/stepK 若触及 VCV/MIX flag dance 须逐分支（tail/首 cvLoopIdx=0）核对 Set/Wait 配对。
- **AC-019 vcv_1c2v_tile_split_dynamic_quant**（gmm arch35）：arch35 MX/pertoken 全量化路径正是 V→C→V 一轮多次跨核交接。per-token absmax 归约不可跨 AIV partial split（冗余算同 scale），elementwise 段按行切。
- **AC-022 grouped_matmul_llm_tile_retune**（gmm / quant_grouped_matmul_inplace_add）：大 M/K/N（LLM shape）时 baseM/baseN/baseK 固定开销与 tile 循环放大。CalL1Tiling 只按 L1 预算二分 depthA1，不做 duration 扫参。LLM shape duration 差先粗粒度扫 baseM/baseN/baseK 候选。
- **AC-038 fetch_eventid_inner_loop_wrap**（ai_infra_matmul）：`ai_infra_matmul_common.h:270-314` 双 tile 循环内 SetFlag/WaitFlag<HardEvent::MTE3_MTE2> 用 pingpong event id（0/1）复用，realRound 内层循环状态需闭合。漏闭合 → flag 错位 stale。
- **AC-012 multi_task_pipeline_drain**（weight_quant / ai_infra_matmul）：ai_infra_matmul NeedSolveFixBound ALIGNOUT/UNALIGNOUT 分支 C 先写 workspace 再 DataCopyPad 回 GM，多 tile 复用 workspace UB 需 drain；weight_quant CUSTOM 分支多 task（tasksPerCore>1）Process() 末尾须 `PipeBarrier<PIPE_ALL>()` 否则稀疏 mismatch 0.26%-0.7%。
- **AC-025 half Zn B-load K 归约截断**（weight_quant）：WeightNz 分支 + 反量化后 fp16/bf16 + reduction K > free N（小 N）时，LoadNzL1ToZnL0B_2B 的 channelSize=N 会导致只归约前 16 行 K-fractal。NZ perChannel/perGroup 小 N 需警惕。
- **AC-045 mix_multi_entry_function_key_metadata_mismatch**（quant_grouped_matmul_inplace_add / weight_quant）：单 cpp 多 constexpr if-else 分发到不同 kernel 类但同一 __global__ entry → 不触发。若未来按 dtype 拆多 entry，host stub func_key 须与 AIC/AIV metadata 一一对应。
- **确定性计算禁用 SplitK**（weight_quant）：`GetDeterministic()==1` 时 SPLIT_K / CUSTOM_NZ_SPLITK / MSD_GROUP 全 IsCapable 拒。K 切分改变累加顺序→结果不可复现。
- **fp8_overflow_set_ctrl_spr**（gmm arch35，未归档）：`apt.cpp:76-90/94-96` 显式 `GetCtrlSpr<60>→SetCtrlSpr<60>(0)` 关闭 fp8 overflow mode 防 nan/inf，Process 后恢复。MX/MxA8W4 必要步骤，漏设或恢复时机错（FIXPIPE 后）出 nan。属未归档新失效模式。

## 硬件约束

ini 真值（`AscendC_platform/*.ini`）：

| 资源 | Ascend910B1（A2A3/arch22） | Ascend910B（全核 die） | Ascend910B3（A2A3） | Ascend950DT_950x（A5/arch35） |
|------|---------------------------|------------------------|---------------------|-------------------------------|
| ai_core_cnt | 24 | 30 | 20 | 8（cube）+ 16（vector） |
| cube_core_cnt | 24 | — | 20 | 8 |
| vector_core_cnt | 48 | 0 | 40 | 16 |
| l1_size | 524288（512KB） | 1048576（1MB） | 524288 | 524288（512KB） |
| l0_a_size | 65536（64KB） | 65536 | 65536 | 65536 |
| l0_b_size | 65536 | 65536 | 65536 | 65536 |
| l0_c_size | 131072（128KB） | 262144（256KB） | 131072 | 262144（256KB） |
| ub_size | 196608（192KB） | 262144 | 196608 | 253952（≈248KB） |
| l2_size | — | — | — | 33554432（32MB） |

注：Ascend910B（无后缀全核 die）`ai_core_cnt=30`、`l1_size=1MB`、`l0_c_size=256KB`，属全规格 die——本簇 gmm arch35 路径不跑该 die，仅作对照。Ascend035.ini / 035A / 035B 为单核 part 文件（`ai_core_cnt=1`、l0/l1=0），非全芯片规格，不作为 depth 反推依据。

depth/stepK/dbL0c 调优的硬约束：

- **depthA1/depthB1 上限**：受 `leftL1Size = l1Size - (depthA1*baseASize + depthB1*baseBSize + baseBiasSize)` 约束，512KB L1 是天花板（ai_infra `base_tiling.cpp:588`、gmm `basic_tiling.cpp:838-839`）。
- **stepKa 上限**：受 `stepKa*baseK <= kSize` 与 G-B 量化下 `<=4` 双约束（gmm `grouped_quant_matmul_tiling.cpp:1508-1518`）。
- **dbL0c 开启条件**：`baseM*baseN*8 <= l0cSize`（gmm `grouped_quant_matmul_tiling.cpp:1349-1350`，910B l0cSize=128KB / 950=256KB）。
- **L0A/L0B 双缓冲 DB_SIZE=2**：`grouped_no_quant_matmul_tiling.h:29` 常量，stepKa=depthA1/DB_SIZE。
- **scaleFactor 上限 [1,127]**（gmm）：7 bit 硬约束（scaleFactor 打包进 32bit 字段，A/B 各 8bit 保留 1 bit 标志），超则报错。
- **MTE2_MIN_LOAD_SIZE_V120=64KB**（gmm WeightNz）：L1 单次搬运有效载荷下限，depth 反算依据。
- **ND2NZ_ON_THE_FLY_LIMIT=65535**（ai_infra_matmul `common.h:60`）：大 K 时 ND2NZ/DataCopy2L1 A-side multi-row stride 风险上限。
