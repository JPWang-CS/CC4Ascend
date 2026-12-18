# 通信-计算 overlap / AllGather-ReduceScatter 通算融合 (M-tile split + handle commit/wait)（X28）

## 本质：硬件为什么需要 + 数学/算法原理 + 为什么有效（深挖）

### 硬件为什么需要

MC2（multi-card communication-coupled compute / 集合通信 + 计算融合）类算子把一次矩阵乘与一次集合通信（AllReduce / AllGather / ReduceScatter / AlltoAll / AlltoAllV）绑进同一 kernel。两段代价不在一个量级：cube 矩阵乘受 L0A/L0B/L0C 与 fixpipe 带宽限制，跨卡通信受网络带宽 + RDMA 往返 + 集合算法（ring / recursive halving / fullmesh）的固有延迟限制。若两段**串行**执行（先算完整个 C 再做 AllReduce），总耗时 = 算 + 通信，网络空闲期 cube 空转、cube 空闲期网络空转。

硬件层面两代平台给出两条不同的 overlap 物理通路：

- **A5（950）HCCL 异步语义**：`Hccl::AllGather<true>` / `AlltoAll<true>` / `AlltoAllvWrite<true>` 的模板参数 `true` 表示"立即返回 handle，通信在后台进行"。调用方拿到 `hcclHandleId` 后，可在后续任意时刻 `Hccl::Commit(handle)` 提交、`Hccl::Wait(handle)` 阻塞到完成。这让 cube 在通信进行中继续算下一 tile，是 A5 MC2 的根本收益来源。HCCL 底层走 NIXI/PCIe/RoCE，通信核（AIV 或 CCU 通路）与计算核（AIC）物理分离。
- **A2A3（910B/910A）Cube↔AICPU turn 级重叠**：A2A3 无 A5 式的异步 handle 原语，集合通信跑在 AICPU（AI CPU）上。机制是把 M 轴切成多个 turn，Cube 算完第 i turn 立即 `TurnNotifyRun`（`CrossCoreSetFlag<0x0,PIPE_FIX>`）唤醒 AICPU 做第 i 的 AllReduce，Cube 自己继续算第 i+1 turn——Cube 与 AICPU 在 turn 粒度上交替。

无论哪条通路，都需要 GM 层面的 peer-mem window（跨卡 RDMA 共享区）做数据落点。window 大小受 `HCCL_BUFFSIZE` 环境变量约束（默认 200MB，A2A3 aiv_mode_tiling.cpp:43 `CCL_BUFFER_MIN_BYTES=200MB`），超限自动降级 OUTPUT buffer 多一次 GM 拷贝。A2A3 在 204MB window 内还划出 flag 区（`FLAG_OFFSET=180MB`，aiv_mode.h:61），跨卡同步靠 GM flag 轮询（`CheckBuffFlag` 自旋）。

### 数学/算法原理

核心思想是把输出沿 **M 轴**（AllReduce / ReduceScatter 场景）或 **E/C 轴**（AlltoAll 场景）切成"长 tile + 短 tile"两类，让一次通信时长与一次长 tile 计算时长配平。

**长 tile 配平（Fit Balance / Inverse Time 反解）**：
```
longTileLen = commPerf_.InverseCommTime(frontMMTime_)
```
（all_gather_matmul_v2 arch35 `all_gather_fit_balance_tiling.cpp:49-53`）含义：已知"一块长 tile 的 cube 计算时间 ≈ frontMMTime_*longTileLen"，反解出 longTileLen 使得该计算时间恰好等于一次 AllGather 通信时间。于是 cube 算第 i+1 长 tile 的整段时间，HCCL 在传第 i 长 tile 的结果，两段时间相等 → wait 时间趋零。

**短 tile 前置/后置吸收边界气泡**：流水永远有起泡（第一块没有前驱可掩盖）和收泡（最后一块没有后继可掩盖）。把 M 余量切成一个短 tile：
- 计算受限于计算（totalBmmTime > totalCommTime）→ **短 tile 前置**（`shortTileAtBack=false`）：让长尾块与最后一轮通信重叠，BMM 早完成衔接后续。
- 通信受限（totalCommTime > totalBmmTime）→ **短 tile 后置**（`shortTileAtBack=true`）：让长首块先垫满计算流水，短尾块收尾。

判定在 `formulaic_tiling.cpp`（all_gather_matmul_v2 `:112-124` / all_reduce `:83-87`），由 `ratioCalcComm_` 比值判 bound 方向，`ShortAtEndCalcBoundBalancing` / `ShortAtFrontCommBoundBalancing` 分别走两套反解。

**A2A_RS_AG 三段掩盖**（matmul_all_reduce A5 4P/8P，`matmul_all_reduce_based_a2a_rs_ag.h:205-246`）：把单段 AllReduce 拆成 AlltoAll + ReduceSum + AllGather 三段，三段分别落到不同核组：
```
AIV:  ReduceSum[0] ‖ A2A          AG[-]       AG[0]       AG[1] ...
                       ←掩盖→     ←掩盖→     ←掩盖→
```
- 第 0 块 ReduceSum 与 A2A 重叠（A2A 是第一段通信）；
- 第 i≥1 块 ReduceSum 与 AG[i-1] 重叠（AG 是第三段通信）。
比单段 AllReduce 更充分利用 A5 的 Cube + Vector 双核，前提是拓扑为 4P 或 8P（`IsUseA2APath(rankDim∈{4,8})`）。

### 为什么有效

1. **总耗时趋向 max(算, 通信) 而非 sum**：cube 第 i+1 tile 与通信第 i tile 物理并行，唯一不可消的是起泡 + 收泡，由短 tile 吸收。对通算均衡（`ratioCalcComm_≈1`）的 shape 收益最大；极端 bound 一侧时收益趋零但仍 ≥ 串行。
2. **A5 异步 handle 把"发起-提交-等待"三阶段解耦**：`AllGather<true>` 发起后立即返回，cube 不必等通信完成；`Commit` 决定何时真正推进，`Wait` 决定何时必须消费结果。这给了 tiling 完全自由度去安排 handle 顺序与 tile 顺序。
3. **A2A3 turn 粒度虽粗但够用**：AICPU 通信切片 `COMM_TILE=8`（grouped_mat_mul_all_reduce `tiling.cpp:312-314`），每 turn 一片，Cube 与 AICPU 在 turn 边界 `CrossCoreSetFlag` 握手。turn 数受 `MAX_TURN_NUM=16` 上限保护。
4. **短 tile 自适应归位**：`SetShortTilePositionFlag` 据 `totalBmmTime vs totalCommTime` 动态选前后置，避免硬编码一种归位在反 bound 方向 shape 上劣化。
5. **附加收益：scale/三元组随主通信一起发**：perblock/mx 量化的 scale1 用独立 handle（`SCALE1_HANDLE_IDX`）先于主数据 AllGather 发一次（all_gather_matmul_v2 `all_gather_matmul_base.h:90`），所有 remote tile 复用；moe dispatch v2 把 `epRankId/tokenIndex/k` 拼到 token 尾随 AllToAllV 一起发（FillTriple），combine 侧省一轮 AllToAll。

## 跨算子呈现

| 算子 | 类 | arch | 呈现/变体 | 触发条件 | file:line |
|---|---|---|---|---|---|
| all_gather_matmul_v2 | MC2 (AllGather-then-MatMul + 可选 quant/dequant) | A5/A2A3 | M 轴长 tile = 一次 AG 通信时长；A5 InverseCommTime 反解，A2A3 ShortAtEnd/ShortAtFront 自适应 | 全分支。noCutFlag 当 `Tp<frontMMTime_ && M<=maxTileLen`，但 K>32768 时强制切 | all_gather_fit_balance_tiling.cpp:49-53；all_gather_matmul_v2_formulaic_tiling.cpp:59-62/112-124 |
| all_gather_matmul_v2 | MC2 | A5 | scale1 通信融合 + workspace 同址（perblock/mx） | A5 perblock/mx 路径 | all_gather_matmul_base.h:90-101；common.h:40-41（SCALE1_MULTIPLE=4）；all_gather_quant_bmm.h |
| allto_all_all_gather_batch_mat_mul | mc2 (AllToAll+AllGather+BMM) | A2A3 | one-calc-two-comm 流式 overlap（Local/NonLocal 各发 N handle 入 list，第 N 块通信与第 N-1 块计算并行） | 全 shape。MIX_AIC_1_2 + InterHcclGroupSync 跨通信域依赖 | arch22/allto_all_all_gather_batch_mat_mul.cpp:67 |
| allto_all_all_gather_batch_mat_mul | mc2 | A2A3/A5 | epRankSize==2 fast path（AllGather<false> + TransposeAllGatherInput） | EP 域=2 | （trace_refs 为空，源码硬编码分流，未单独 trace 行号） |
| allto_all_all_gather_batch_mat_mul | mc2 | A2A3/A5 | 短块前置/后置自适应（SetShortTilePositionFlag） | 仅 xShard=0 的 ShardH 类。totalBMMTime>totalCommTime 前置，否则后置 | common/op_host/op_tiling/one_calc_two_comm_tiling.h:61（shortTileAtBack 默认 true）；formulaic_tiling.h:46-53（ShardH override） |
| allto_all_matmul | mc2 (AlltoAll+Permute+Matmul 三段) | A5 | 通信-转置-计算三段流水重叠（AIV 通信用 CrossCore flag 8/9 唤醒 AIC 计算） | arch35 全分支（FP/KC/MX） | allto_all_matmul_pipeline.h:75-93（FP）；arch35/allto_all_kc_quant_matmul_pipeline.h；arch35/allto_all_mx_quant_matmul_pipeline.h |
| allto_allv_quant_grouped_mat_mul | MC2 (AlltoAllv+Permute+QuantGroupedMatMul + 共享专家并行) | A2A3/A5 | expertNum 专家合并降通信 launch（e>4 且每批 MN 不撑爆 L1） | e>4 且 perRankTotalMN<20MB | allto_allv_quant_grouped_mat_mul_tiling_common.h:61（PER_RANK_TOTAL_MN_THRESHOLD=20MB）/:93-101（CalcExpertNum） |
| allto_allv_quant_grouped_mat_mul | MC2 | A2A3/A5 | MM(共享专家) ‖ AlltoAllv+GMM(路由专家) 并行 | hasSharedExpertFlag | mc2_templates/scheduler/a2av_gmm_scheduler.h:88-93（localComputeOp.Process(0) 先算共享专家） |
| batch_mat_mul_reduce_scatter_allto_all | MC2 (BMM→ReduceScatter→Add→AlltoAll) | A2A3/A5 | 计算-通信重叠（handle prepare/commit/wait 错峰；第 0 块仅 prepare RS，块 1 起 Wait 上轮 + Commit 当轮 + AddTranspose + Commit A2A） | Shard0 NonLocal 块循环 | shard_zero.h:300-505（NonLocalCommunication/Calculation）；:658-669（loopCnt==1 兜底 WaitAllAlltoAll） |
| batch_mat_mul_reduce_scatter_allto_all | MC2 | A2A3/A5 | short-tile-at-front 通信掩盖调度（totalBmmTime<totalCommTime 时短块前置） | ShardH(yShard1) formulaic | formulaic_tiling.h:46-54；tiling.cpp:269-303（GetBatchMatMulReduceScatterAlltoAllFormulateTileCnt） |
| engram_fetch_grad | mc2 | A2A3/A5 | 核间通信角色三分（sender/receiver/flag-core）掩盖跨 rank RDMA 往返 | ExchangeGrad 全场景。totalBlocks 核按 aivId 三分 | engram_fetch_grad_arch35.h:340-342（isSender/isReceiver/isFlagCore） |
| grouped_mat_mul_all_reduce | mc2 (GMM+AllReduce) | A2A3/A5 | Cube↔AICPU turn 级计算通信重叠（每完成一 M-tile turn 立即 TurnNotifyRun） | 恒开（唯一路径）。COMM_TILE=8，MAX_TURN_NUM=16 | grouped_mat_mul_all_reduce_tiling.cpp:42/312-314；grouped_mat_mul_all_reduce.h:134（TurnNotifyRun 无 if 守卫）；rac_server.h |
| matmul_all_reduce | mc2 (MatMul-Communication 融合) | A2A3/A5 | calc-comm overlap via tile M 切分 + Commit/Wait handle；ratioCalcComm_<2 时 minLen 减半鼓励多切 | 全 arch 全路径。mValue<shortTileLen*2 → NoCutTiling | all_reduce_formulaic_tiling.cpp:77-81（smallMPerRank NoCut）/83-87（ShortAt* 配平） |
| matmul_all_reduce | mc2 | A5 | A2A_RS_AG 三段掩盖（950 A5 4P/8P） | arch35 + IsUseA2APath(rankDim∈{4,8}) | matmul_all_reduce_based_a2a_rs_ag.h:205-246（ReduceSumAndAllGather） |
| matmul_all_reduce_add_rms_norm | mc2 (MM+AllReduce+Add+RmsNorm) | A2A3/A5 | 通算融合 ARN 不回 GM（reduce 完 SyncAll，AIV 直接读 normOutGM 做 AddRmsNorm，不另起 kernel） | 全 non-quant/quant/weight_quant 路径 | （trace_refs 为空，机制为 ARN 复用 reduce 输出 GM，未单独 trace 行号） |
| matmul_all_reduce_add_rms_norm | mc2 | A2A3/A5 | 按 tile 交错计算与通信（base MC2，每 turn PostProcEachTurn 触发该 tile 通信） | 固定 ON_CUBE_AND_VECTOR | （trace_refs 为空，机制属通用 MC2 base，未单独 trace 行号） |
| matmul_allto_all | mc2 (Matmul+AllToAll) | A5/A2A3 | 通算切分（arch35/A3 沿 M 轴切；A2 沿 m0×pValue 切）；主尾分离 tileM/tailM 各持独立 matmul tiling | 全 arch 全模式。极小 shape（M*N≤coreNum×baseM×baseN×2 或 mmTime<80us）强制不切 | arch35/matmul_allto_all.h（ProcessTile/ProcessTail）；matmul_allto_all_fit_balance_tiling.cpp:69-74（AICPU no-cut 阈值）/88 |
| matmul_allto_all | mc2 | A5 | Fit Balance 流水配平（Inverse Time 反解 longTileLen，按 ratioCalcComm 判 bound 方向） | arch35 | matmul_allto_all_fit_balance_tiling.cpp:106-117（配平）；:158（shortTileLen==longTileLen 合并单块） |
| matmul_reduce_scatter_v2 | MC2 (matmul-comm fusion, Cube+Vector) | A5/A2A3 | Cube-Vector cross-core overlap（A5 A2A path：Prologue/Loop/Epilogue，AIV reduceSum[i] ‖ AIC matmul[i+1]） | A5/950，fp16/bf16 或 fp8/hif8/fp4，4P/8P，commMode=CCU | matmul_a2a_vec_reduce_fp16_bf16.h:220-275（Prologue/Loop/Epilogue）；matmul_reduce_scatter_tiling_base.cpp:285（AICPU→isA2APath_=false） |
| moe_distribute_combine_v2 | MC2 (MoE Collect-Combine / AllToAllV) | A5 | 通信-计算重叠（AlltoAllvWrite 异步发起后立刻 CalculateInit，再 Wait） | A5 CCU 路径 | moe_distribute_combine_v2_a5_ccu.h:456（CalculateInit 注释"可以被通信开销掩盖"） |
| moe_distribute_dispatch | mc2 (MoE EP-AllToAllV) | A2A3 | isLayered 分层通信（HCCL_INTRA_PCIE_ENABLE=1/ROCE_ENABLE=0，PCIE 节点内 + RoCE 跨机分层） | 仅 A2，跨机场景 | tiling_a2a3.cpp:228（getenv 决定 MTE/AICPU） |
| moe_distribute_dispatch_v2 | mc2 | A2A3/A5 | FillTriple 三元组（epRankId/tokenIndex/k+expertScale）随 token 通信，Combine 侧省一轮 AllToAll | 全分支 | （trace_refs 为空，机制为 token 尾拼三元组，源码:588-601 未单独 trace 行号） |
| moe_distribute_dispatch_v3 | mc2 | A5/A2A3 | FullMesh CumSum 软同步替代 flag 轮询（CumSum + 核间 SYNC_OFFSET=3KB，减少 MTE2 往返） | comm_alg=fullmesh_v2，单机 fullmesh 拓扑 | （trace_refs 为空，机制在 full_mesh.h，未单独 trace 行号） |

## shape 驱动选择（阈值 + 为什么）

通算 overlap 的核心是 **tile 数与 tile 长度的配平**，所有阈值围绕"切了是否有足够计算量掩盖通信"展开。

| 阈值 / 标志 | 取值 | 触发动作 | 为什么 |
|---|---|---|---|
| noCutFlag（all_gather_matmul_v2） | `totalTpTime < frontMMTime_ && M <= maxTileLen` | 不切，整 M 一块 | 通信时间小于首块计算时间 + M 本就小，切了只会增加通信轮次而无计算可掩盖 |
| HUGE_K 覆盖 | `kValue > 32768`（HUGE_K_BOUNDARY） | 强制 noCutFlag_=false（必切） | 特大 K 下 cube 单块计算时间长，切分后每块仍够长，且 split 后 matmul L2 命中率改善 |
| smallMPerRank（matmul_all_reduce） | `mValue < shortTileLen*2` | NoCutTiling | M 连两个短 tile 都凑不齐，切了首尾两块都没东西算 |
| ratioCalcComm_（通算均衡比） | `< 2`（CALC_COMM_RATIO） | minLen 减半鼓励多切 | 通算接近均衡时多切几块能把 wait 压到更小；极度 bound 一侧时多切无益 |
| shortTileAtBack | totalBMMTime > totalCommTime → false（前置）；否则 true（后置） | 短块归位 | 计算慢则短块前置让长尾与末轮通信重叠；通信慢则短块后置让长首块先垫流水 |
| AICPU no-cut（matmul_allto_all） | `mmTime < 80us（AICPU_NO_CUT_TIME_THRESHOLD_US）` 或 `M*N <= coreNum*baseM*baseN*2` | 整块不切 | shape 极小时切分开销（turn 握手 + handle 发起）> overlap 收益 |
| AICPU maxTileCnt | 6（AICPU_MAX_TILE_CNT） | 超限反而劣化 | AICPU 通信 launch 开销大，tile 数>6 后 launch 开销累积 > overlap |
| needPad（matmul_all_reduce A2A） | `M % rankDim != 0` | 额外 GmUbGmCopy 去 pad | A2A 三段要求 M 整除卡数，否则 pad 后再搬一次 |
| perRankTotalMN（allto_allv expertNum） | `>= 20MB` | 强返 expertNum=4 | 合并专家后单批 MN 撑爆 L1/L0C，必须降合并度 |

## 实现变体对比（A2A3 vs A5 / 算子间）

### A5 vs A2A3 通路差异

| 维度 | A5（950） | A2A3（910B/910A） |
|---|---|---|
| 异步原语 | `AllGather<true>` / `AlltoAll<true>` 返回 handle，Commit/Wait 解耦 | 无 handle，靠 Cube↔AICPU turn + CrossCoreSetFlag 握手 |
| 通信执行核 | AIV（HCCL）或 CCU | AICPU |
| overlap 粒度 | tile 级（任意时刻可 Wait 任意已 Commit 的 handle） | turn 级（每 turn 边界一次 SetFlag） |
| 三段掩盖 | A2A_RS_AG（AlltoAll+ReduceSum+AllGather）支持 | 不支持（A2A3 单段 AllReduce） |
| commMode | CCU（TPL_COMMALG=ALL2ALL_VEC_REDUCE）/ AICPU | AICPU / MTE（window flag 轮询） |
| window | HCCL 管理，BUFFSIZE 默认 200MB | 204MB peer-mem，flag 区 FLAG_OFFSET=180MB |
| IsUseA2APath 失效条件 | commMode=AICPU → isA2APath_=false | N/A（A2A3 无此概念，恒走 turn） |

### 算子间变体

- **AllGather-then-MatMul 类**（all_gather_matmul_v2）：通信在前、计算在后，长 tile = 通信时长，cube 算第 i+1 时 AG 传第 i。scale1 独立 handle 先发一次复用。
- **MatMul-then-Reduce 类**（matmul_all_reduce / grouped_mat_mul_all_reduce / matmul_all_reduce_add_rms_norm）：计算在前、通信在后。A5 用 tile Commit/Wait；A2A3 用 turn TurnNotifyRun/TurnWait。grouped 变体额外把 group 维度也参与 turn 切分。
- **MatMul-then-ReduceScatter 类**（matmul_reduce_scatter_v2）：ReduceScatter 拆成 AlltoAll + Vec Reduce，AIV reduceSum[i] ‖ AIC matmul[i+1] 跨核 overlap。
- **AlltoAll + MatMul 类**（matmul_allto_all / allto_all_matmul / allto_all_all_gather_batch_mat_mul / batch_mat_mul_reduce_scatter_allto_all）：通信是 AlltoAll（双向），结构最复杂。allto_all_matmul 用三段流水（comm→transpose→compute，CrossCore flag 8/9 唤醒）；batch_mat_mul_reduce_scatter_allto_all 用 prepare/commit/wait 错峰（第 0 块只 prepare，块 1 起 Wait 上轮 + Commit 当轮）。
- **MoE AlltoAllV 类**（moe_distribute_dispatch/combine、allto_allv_quant_grouped_mat_mul）：通信是变长 AlltoAllV（每卡 token 数不同）。dispatch 发 + combine 收配套；v2 用 FillTriple 把元数据随 token 发省一轮；v3 用 FullMesh CumSum 替 flag 轮询；allto_allv_quant 额外做共享专家 MM 与路由专家通信并行。
- **engram_fetch_grad**：不用集合通信，用 peer-mem RDMA + 跨核角色三分（sender/receiver/flag-core）掩盖点对点往返，是 overlap 思想在 P2P 通信上的变体。

## 收益

1. **隐藏网络延迟**：总耗时从 sum(算, 通信) 降到 max(算, 通信) + 起泡/收泡。对通算均衡的大 shape（如 TP 下 GEMM + AllReduce）收益接近 2×。
2. **A5 三段优于单段**：A2A_RS_AG 在 4P/8P 拓扑下比单段 AllReduce 多利用一组核，wait 时间更短。
3. **附加数据免额外通信**：scale1 一次 gather 全 tile 复用；FillTriple 省一轮 AlltoAll；ARN 复用 reduce 输出 GM 省 round-trip。
4. **launch 次数下降**：expertNum 合并把 e 次 HCCL launch 降到 CeilDiv(e,expertNum) 次。
5. **跨核物理并行**：Cube 与 Vector / Cube 与 AICPU 在不同物理核上真正并行，仅付出 flag / handle 开销。

## 负优化条件

- **shape 太小硬切**：M<N 时 noCutFlag 应为 true 却被强切，turn 握手 + handle 发起开销 > overlap 收益（all_gather_matmul_v2 formulaic_tiling.cpp:59；matmul_all_reduce:77-81）。
- **极度 bound 一侧仍多切**：ratioCalcComm_>>2 时 minLen 减半会徒增 tile 数而无 wait 可压。
- **AICPU maxTileCnt 超限**：>6 后 launch 开销累积，AICPU 模式反而劣化（matmul_allto_all fit_balance_tiling.cpp:64）。
- **A2A 路径 M 非卡数倍**：needPad=true 触发额外全量 GmUbGmCopy 去 pad，比单段 AllReduce 还慢（matmul_all_reduce a2a_rs_ag.h:256-264）。
- **误开 debugMode**：MC2_DEBUG_ONLY_CUBE(1) / ONLY_AICPU(4) 会拆掉 overlap（只算不通信 / 只通信不算），生产环境开了静默性能崩塌（rac_server.h:40-46 枚举）。
- **expertNum 盲目加大**：perRankTotalMN≥20MB 时必须返 4，盲目加大撑爆 L1/L0C（allto_allv_quant_grouped_mat_mul_tiling_common.h:61）。
- **SetScheduleMode(1) 误删**：MC2 类因 SyncAll/HCCL 需全核同步强制独占全核，"优化"掉会网络挂死（matmul_all_reduce 950.cpp:228 / base.h:115）。
- **commTurn aclnn-vs-tiling 不一致**：aclnn 强制 commTurn==0，host tiling 内部改 COMM_TILE=8，若放松 aclnn 校验允许非 0 会致 AICPU 通信切片数与 device TurnNotifyRun 轮次失配（grouped_mat_mul_all_reduce tiling.cpp:312-314）。

## debug 失效模式（related_negopt AC-0xx）

| 模式 | 表现 | 根因 | 参考 |
|---|---|---|---|
| AC-016 MIX AIC/AIV coreIdx + CrossCore flag 不配对 | kernel 挂死 / 507014 timeout | GetBlockIdx 裸用作业务 core id 未 /GetSubBlockNum；tail 分支 flag Set 无对应 Wait | allto_all_matmul_pipeline.h:85-92；batch_mat_mul_reduce_scatter_allto_all shard_zero.h；matmul_reduce_scatter_v2 a2a_vec_reduce_fp16_bf16.h:295-310 |
| AC-016 变体 C↔AICPU（grouped_mat_mul_all_reduce） | core0 TurnWait 永挂 | tail/无效 group 分支若不调 TurnNotifyRun 会计数不配平；当前实现**所有核都通知**（含不计算的核）是正确设计，误改成"只有算的核才通知"会死锁 | grouped_mat_mul_all_reduce.h:134（TurnNotifyRun 无 if 守卫）+ rac_server.h:157-184 |
| AC-038 FetchEventID 内层循环复用 | 大 shape timeout / event id 残留 | Transpose/LocalWindowCopy while 循环内反复 Fetch+Set+Wait，循环次数随 tileCnt×tileLen 增长 | allto_all_all_gather_batch_mat_mul h:865-873/shard_h.h:761-769；moe_distribute_combine_v2 a2.h:348-371 |
| AC-012 MTE3 异步写回复用 UB/TBuf | 多 task 稀疏不规则 mismatch | MTE3 写回 GM 是异步，下一 token 复用 buf 须 V_MTE3 反向依赖；跨 task 边界须 PipeBarrier<PIPE_ALL> | allto_all_all_gather_batch_mat_mul h:870-873；moe_distribute_combine_v2 v2.h:1340-1342/1400-1401；batch_mat_mul_reduce_scatter_allto_all shard_zero.h:735-738 |
| AC-029 bias FP32 预转换 | 仅 with-bias case 首行 mismatch | bf16 bias 未正确 fp32 化或 MALIGN 与 biasCnt 不一致 | allto_all_all_gather_batch_mat_mul h:1010-1020；batch_mat_mul_reduce_scatter_allto_all h:890-903 |
| AC-037 Scalar SetValue/GetValue 跨流水缺同步 | 偶发 stale / 慢一拍（首轮过二轮挂） | SetValue 标量写后接 DataCopy，缺 S_MTE3 / V_S 屏障 | moe_distribute_combine_v2 v2.h:1387；moe_distribute_dispatch_v3 v2.h:1018-1042 |
| AC-028 GM→UB(TBuf) 后立刻 Vector 消费 | 小 K/tail case 精度失败 | DataCopyPad 后紧跟 Cast/Mul 无 MTE2_V 事件 | moe_distribute_combine_v2 v2.h:295/326/567/612；moe_distribute_dispatch_v3 v2.h:604/825 |
| AC-008 DataCopyPad blockLen 32B 对齐截断 | 末尾行丢失 | blockLen 当行数而非字节；非整齐 case 尾块非 32B 整数倍 | allto_all_all_gather_batch_mat_mul h:956-961；moe_distribute_dispatch_v3 v2.h:1448/1452/1459 |
| AC-049 同 UB 上 Vector 预清零与 MTE2 race | 首 task 对后续 task 稀疏零值 | Duplicate(0) 与 DataCopyPad 覆写同 UB，缺 MTE2_V 隔离 | moe_distribute_dispatch_v3 v2.h:842/888/614-618 |
| AC-009 Duplicate 目标非 32B 对齐 | EZ9999 fixp_error0 0x300009d | statusTensor_ 偏移 Duplicate 未 Ceil 对齐 | moe_distribute_dispatch_v3 v2.h:462 |
| busy-poll timeout assert（engram_fetch_grad） | 运行阶段卡死无输出 / 被 watchdog kill | counter 配对漏（sender 漏 WriteWithNotifyNbi 或 receiver 漏反压）→ busy-poll 永达上限 → 5s assert 崩 | engram_fetch_grad_arch35.h:159-164（TimeoutCheck）/483-518/548-569 |
| flag 区越界（A2A3 aiv_mode） | silent deadlock，kernel hang 无报错 | gather 数据量（m0*k_align*pValue*worldSize）越界侵入 FLAG_OFFSET=180MB flag 区 | all_gather_matmul_v2 aiv_mode.h:61 + aiv_mode_util.h:150（CheckBuffFlag 自旋） |
| HCCL_BUFFSIZE 不足 | 通信数据截断无报错（假 pass） | env < 200MB 强制多 tile 走 OUTPUT 增拷贝 | matmul_all_reduce base.cpp:224-231；matmul_reduce_scatter_v2 aiv_mode_tiling.cpp:43；moe_distribute_dispatch tiling_a2a3.cpp:261 |
| stale op-api .so | "tiling 改了但行为没变" | DynamicCompileStaticFlag(true)+jitCompile static_false，未重装 .so 复用旧二进制 tiling | matmul_allto_all def.cpp:119/192/253（EZ 报错码尾随编译期常量） |
| preCoreNum_ tail 未 reset | 越界写 workspace | perblock/pertensor debug patch 删了 tail 的 preCoreNum_ reset | all_gather_matmul_v2 quant_bmm.h:274 |
| accumWorkSpacePingPong 误开关 | 小 M 浪费 workspace / 大 M 溢入 scale 区 | int32 accum workspace 2*m0*pValue 滚动 buffer 闸门 M>=MAX_BLOCK_COUNT*2*m0*pValue 被改 | all_gather_matmul_v2 aiv_mode_tiling.cpp:448 |

## 硬件约束（真值源）

**规格真值源说明**：AscendC_platform/*.ini 只描述 AI Core 预算（ai_core_cnt / l0 / l1 / ub / l2 / memory_size），**不含 HCCL / 网络 / peer-mem 规格**。本簇的通信相关约束来自代码常量与 HCCL 文档，非 ini。

| 约束 | 值 | 来源 | 影响 |
|---|---|---|---|
| ai_core_cnt（A5 950x/y） | 8 | Ascend950DT_950x.ini / 950y.ini | SetScheduleMode(1) 独占时占用全部 8 核 |
| ai_core_cnt（A5 9571/9572） | 28 | Ascend950DT_9571.ini / 9572.ini | 大卡更多核，但 MC2 仍独占全核 |
| ai_core_cnt（A2A3 910B3） | 20 | Ascend910B3.ini | A2A3 MIX_AIC_1_2 → 1C2V 配比分核 |
| CCL_BUFFER_MIN_BYTES | 200MB | matmul_reduce_scatter_v2 aiv_mode_tiling.cpp:43 | HCCL_BUFFSIZE env 下限，不足静默降级 |
| HCCL_BUFFSIZE 默认 | 200MB | matmul_all_reduce base.cpp:224-231 | window 大小，超限自动降 OUTPUT buffer |
| FLAG_OFFSET | 180MB（int32 计数 = 180MB/sizeof(int32)） | all_gather_matmul_v2 aiv_mode.h:61 | A2A3 204MB window 内 flag 区起点，数据区不得越界 |
| peer-mem window（A2A3） | 204MB | all_gather_matmul_v2 aiv_mode.h:61 | 数据区 180MB + flag 区 24MB |
| SCALE1_MULTIPLE | 4 | all_gather_matmul_v2 common.h:41 | fp32 scale 4× 填充适配 HCCL dtype，scale 通信带宽 4× 浪费（scale 量小可接受） |
| SCALE1_HANDLE_IDX | MAX_HANDLE_WITH_SCALE1 - 1 | all_gather_matmul_v2 common.h:40 | scale1 独立 handle 位，先于主数据 AllGather 发 |
| MAX_TURN_NUM（grouped AR） | 16 | grouped_mat_mul_all_reduce tiling.cpp:40 | turn 数上限，>16 可能撞 AICPU 消息/窗口上限 |
| COMM_TILE（grouped AR） | 8 | grouped_mat_mul_all_reduce tiling.cpp:42 | 每卡数据分几次计算（commTurn==0 时的内部固定值） |
| AC_MAX_RANK_NUM（grouped AR） | 8 | rac_server.h:33 | windowsIn/windowsOut 数组上限，rankSize 限 1/2/4/8 |
| PER_RANK_TOTAL_MN_THRESHOLD | 20MB | allto_allv_quant_grouped_mat_mul_tiling_common.h:61 | expertNum 强返 4 的阈值 |
| AICPU_MAX_TILE_CNT（matmul_allto_all） | 6 | matmul_allto_all_fit_balance_tiling.cpp:64 | AICPU 模式 tile 数上限，超限劣化 |
| AICPU_NO_CUT_TIME_THRESHOLD_US | 80us | matmul_allto_all_fit_balance_tiling.cpp:69 | mmTime < 此值强制不切 |
| HUGE_K_BOUNDARY（all_gather） | 32768 | all_gather_matmul_v2_formulaic_tiling.cpp:60 | K 超此值强制切分（覆盖 noCutFlag） |
| SYNC_OFFSET（dispatch_v3 FullMesh） | 3KB | （full_mesh.h，未 trace 行号） | 核间软同步偏移 |
| CUMSUM_MAX_CORE_NUM | A5=8 / A3=16 | （full_mesh.h，未 trace 行号） | FullMesh CumSum 参与核数上限 |
| ENGRAM_GRAD_TIMEOUT_US | 5s | engram_fetch_grad_arch35.h:159-164 | busy-poll 超时 assert 阈值 |
