# MC2 类 base 模板（深度版）

以 `matmul_all_reduce` 为基准，整合 29 个 MC2 类算子的 per_branch_trace：Cube+集合通信融合（matmul_all_reduce / grouped_mat_mul_all_reduce / inplace_matmul_all_reduce_add_rms_norm / matmul_all_reduce_add_rms_norm / matmul_reduce_scatter_v2 / matmul_allto_all / batch_mat_mul_reduce_scatter_allto_all / all_gather_matmul_v2 / allto_allv_quant_grouped_mat_mul / mega_moe），以及纯通信/window 类（moe_distribute_dispatch 系 / moe_distribute_combine 系 / attention_to_ffn / ffn_to_attention / engrav_fetch 系 / distribute_barrier 系）。

trace 真源：`ops-transformer_AI/mc2/${op}/op_kernel/` 与 `op_host/op_tiling/`，平台真值取 `AscendC_platform/*.ini`。

## 数学本质（优化出发点）

MC2 = MatMul（或向量整合）+ 集合通信（AllReduce / AllToAll / AllToAllV / ReduceScatter / window RDMA）融合。

| 算子 | 数学 |
|---|---|
| matmul_all_reduce | y = AllReduce(x1[m,k]×x2[k,n] + bias)，按 M 切 tile 后逐 tile 立即下发通信 |
| grouped_mat_mul_all_reduce | 一组(≤64)变维 GMM，每组每 tile 立即 AllReduce-sum |
| inplace_matmul_all_reduce_add_rms_norm | AllReduce(mm) → inplace add residual → RmsNorm 三段融合 |
| matmul_reduce_scatter_v2 | y = ReduceScatter((x1Scale·x2Scale)·(x1×x2)+bias)，A5 拆成 AlltoAll+VecReduceSum |
| matmul_allto_all | C=x1×x2，再沿 N 轴 alltoall 重排为 (M·rankDim, N/rankDim) |
| all_gather_matmul_v2 | y = (AllGather(x1) over rankDim)[m·rankDim,k] × x2[k,n]，量化五形态 |
| batch_mat_mul_reduce_scatter_allto_all | y = AlltoAll(Add(ReduceScatter(BMM(x,w)), bias))，TP/EP 两段并行 |
| allto_allv_quant_grouped_mat_mul | 共享专家 MM ‖ AlltoAllv+Permute ‖ 路由专家 QuantGMM 三路并行 |
| mega_moe | dispatch → GMM1 → SwiGLU → GMM2 → combine 全流水，含跨 rank all-to-all |
| moe_distribute_dispatch_v2/v3 | 按 expert_ids 把 token 路由分发到各 EP rank 的 HCCL window |
| moe_distribute_combine_v2/v3 | AlltoAllV 收回 + 按 topk 加权求和（+AddRmsNorm），无 Cube |
| attention_to_ffn / ffn_to_attention | Attention↔FFN 跨 worker token 分发，window 远端写，无 Cube |
| engrav_fetch / engrav_fetch_grad | 分布式 embedding gather / 梯度反向 scatter-add，URMA 单边读 |
| distribute_barrier / _extend | 全卡 window 标志位 barrier，无计算 |

核心矛盾：
1. **Cube 与通信引擎的配平** → 若串行（先算完整 MatMul 写 GM，再 AllReduce 读回），Cube 与通信引擎互为空等，中间结果 C 要完整回 GM。base 优化的核心是**按 M tile 交错计算与通信**，让 Cube 与通信重叠，总耗时逼近 max(算力, 通信) 而非 sum（matmul_all_reduce base.h / a2a_rs_ag.h）。
2. **通信拓扑选择** → 单节点 ≤8 卡走 fullmesh/MTE 直传；>8 卡跨机走 hierarchy/AICPU 两跳压缩跨机带宽；A5（950）新增 CCU 硬件通信单元 + A2A+ReduceSum+AllGather 重通信路径，把通信完全下沉通信引擎（moe_distribute_combine_v2 arch22 tiling:87/255、arch35 tiling:683）。
3. **量化形态多档（unquant / A8W8 / A16W8 / A16W4 / A4W4 / MX-FP8 / MX-FP4 + pertoken/perchannel/perblock/MX）** → tiling 结构与 kernel 类按 dtype/format 拆，shape 数值多半只进 TilingData 不进 key。
4. **纯通信子类**（dispatch/combine/barrier/engr_fetch）→ 无 Cube，瓶颈在 window 轮询/flag 同步/UB ping-pong，优化重心是双缓冲 flag-pong、流控槽位、核间角色分工（SumToWindow / ServerDispatch / RDMADataSwitch）。

## base 实现：MatmulAllReduce910General（已 trace 910_general.h:32-81）

### Process（已 trace :44-54）
```
InnerProcess(false, tileCnt, tileInfo_)       # 主 tile 批
if (tailFlag_) InnerProcess(true, tailCnt, tailInfo_)  # 尾 tile 批
if (basedA2aRsAg) ReduceSumAndAllGather()     # A2A+RS+AG 融合的收尾（A5 4P/8P）
HcclFinalize()                                 # 通信资源释放
```

### InnerProcess（已 trace :57-77）
```
for (i < turnCnt) {
    if (block < usedCoreNum) {
        tPipe->Reset();
        mmOp.Init(aGM, bGM, cGM, biasGM, workspaceGM, tiling, tPipe);
        mmOp.Process();        # Cube: 算一个 MatMul tile
        mmOp.End();
    }
    PostProcEachTurn(hcclHandleId, aAddrOffset, cAddrOffset, index);  # 通信后处理
}
if (basedA2aRsAg) WaitAlltoAllEachTurn(tailFlag, turnCnt);
```

### 为什么按 turnCnt 交错
串行：算完 N 个 tile 的 MatMul（Cube 忙、通信闲）→ AllReduce 整个 C（通信忙、Cube 闲）。交错：每算完一个 tile 立即 PostProcEachTurn 触发该 tile 的通信，**Cube 算第 i+1 tile 时通信在传第 i tile**。两者重叠，总耗时逼近 max(算力, 通信)。

### basedA2aRsAg 模板参数（已 trace :50,:74，A5 only）
true：每 turn 后 `WaitAlltoAllEachTurn`（等 AllToAll），末尾 `ReduceSumAndAllGather`（ReduceSum 与 A2A/AG 掩盖：第一块 RS 与 A2A 掩盖，第 i≥1 块 RS 与 AG[i-1] 掩盖，a2a_rs_ag.h:205-246）。false：纯 AllReduce 单段路径。
启用条件 `IsUseA2APath = DAV_3510 && rankDim∈{4,8}`（mc2_tiling_utils.h:284，4P 标准/8P 卡）。

### tailFlag（已 trace :47-49,:71）
MatMul tile 数非整数倍时，主批 `tileCnt` + 尾批 `tailCnt` 分开处理，尾 tile 可能更小。`index = tailFlag ? i + tileCnt : i` 保证地址连续。shortTileAtBack 由 `(totalMatmulTime ≥ totalTpTime)` 决定（EstimateKernelTime base.cpp:52-54）：计算 bound 时短尾后置以与长块计算重叠。

## A2A3 vs A5 base pipeline 结构

### A2A3（arch22，910B1/B2/B3/910_93）
- **cube-only 路径（AIC_1_0，key=260）**：disableMixNd2nz==FALSE && !enableBiasConvert && !isAdd（910.cpp:64-67），纯 cube 计算 + AICPU 通信，vector 不参与，省 vector 开销。
- **cube+vector 路径（AIC_1_2，key=256）**：脱离 cube-only（MRN isAdd=true 或 bias 需 bf16→fp32 转换）触发，AIV0 cast bias（base.h:88-101）+ cube mm。
- **UnAligned 路径（key=0，MIXND2NZ=TRUE）**：B 内轴不对齐或超 ND2NZ_ON_THE_FLY_LIMIT，vector 头部做 ND2NZ。
- 通信引擎恒 AICPU（A2 comm_mode 只能 ai_cpu/nullptr，base.cpp:1586-1598）。
- 三段式 CopyIn-Compute-CopyOut 在 Mc2MatmulBaseBlock（3rd/mat_mul_v3）。

### A5（arch35，950/950DT，DAV_3510）
- **Mc2MatmulAswKernel（Regbase/ASW）**：高阶 API 直接产 GM，省 L0C→UB→GM（apt.cpp:77-83）。
- **两通信路径**：AllReduce 单段 vs A2A_RS_AG（AlltoAll+ReduceSum+AllGather，4P/8P）。A2A 需 4 块 GM 缓冲（all2allIn → all2allOut 512B 对齐 → reduceSumOut → allgatherOut，a2a_rs_ag.h:94-103），workspace = commWorkSpace·3 + commWorkSpace/rankDim（950.cpp:174-190）。
- **通信引擎**：CCU（A5_CCU_ENGINE）或 AICPU，由 commMode 选（SetMc2Hcomm）。CCU 是 A5 物理分配 HCCL_BUFFSIZE 的 2 倍（arch35 tiling:692），实现真正计算-通信重叠。
- **ReduceScatter 拆解**：native ReduceScatter=level0 fullmesh ReduceSum vs AlltoAll + 每核 Vector ReduceSum（A2A+VecReduce，matmul_reduce_scatter_v2 a2a_vec_reduce_fp16_bf16.h:196-275）。A2A 用 2-3× workspace 换 comm/compute overlap。
- determinism 默认开（md:279）；A2A3 默认关。

### 310P（arch31，DAV_2002）
AI CPU 风格，走 rac_server 软同步（workspaceMsg+notifyOff，InitSoftSync AC_MAX_AIV·DEFAULT_BLK_NUM）。强制 OUTPUT buffer（base.cpp:237-239）。L2 cache 双层切分（DoL2CacheTiling base.cpp:425-439）。

## 纯通信子类 base（dispatch/combine/barrier）

无 Cube，纯 AIV。两类实现范式：

**window + flag 轮询范式**（moe_distribute_dispatch/combine 系、attention_to_ffn、ffn_to_attention）
- 发送侧把数据写对端 rank 的 HCCL window GM 区（HCCL BatchWrite opType=18 / URMA write-with-notify），再写 status flag（float 1.0 位模式 0x3f800000）。
- 接收侧轮询 window 状态区，每 32B 一个 float slot，ReduceSum 到达 compareTarget（arch35 sumOfFlag==compareTarget·2；arch22 |sum-compareTarget|<EPSILON）确认到达。
- 双缓冲 flag-pong（eventId ^= 1，MTE3_MTE2/MTE2_MTE3 ping-pong，a2.h:343-373）掩盖 GM↔window 搬运延迟。
- fp32 中间累加（Cast→Muls→Add）避免 bf16/fp16 跨 topK 累加溢出。

**AICPU dataplane 范式**（hierarchy/layered 路径）
- AIV 核做 SumToWindow + 数据准备，AICPU 核做机内/跨机两次 AlltoAll（BatchWrite=level1 hierarchy，arch22 tiling:144）。
- GM2IPC/WaitIPC 在 AIV↔AICPU 间同步；core0 单核 RDMADataSwitch 处理跨机 RDMA。
- INT8/MXFP8 量化仅 AICPU+AIV dataplane 路径支持（a2.cpp:65-74 限定 dataplaneMode==AIV）。

## shape→tile 关键阈值（已 trace，跨算子）

| 阈值 | 值 | 用途 | trace |
|---|---|---|---|
| shortTileAtBack | totalMatmulTime ≥ totalTpTime | 计算bound时短尾后置 | matmul_all_reduce base.cpp:52-54 |
| ratioCalcComm | max/min(calc,comm) | isCalcCommBalance = ratio<2.0 鼓励切分 | base.cpp:57-63 |
| LARGE_NK_BAR | 32 MB | largeNK = N·K ≥ 阈值鼓励 M 切分 | formulaic.h:20-29 |
| COMM_TILE | 8 | commTurn 默认 | base.cpp:43-53 |
| CORE_THRESHOLD | 20 cubeCoreNum | L2 切分新参启用 | base.cpp:1080-1121 |
| LENGTH_SUM_THRESHOLD | 24576 | L2 cache totalSize 切分线 | base.cpp:43-53 |
| SMALL_M_OPTIMIZED | M≤2048 && N>512 && !is910C && !quant && M·N·2<180MB | matmul_reduce_scatter 小M专用 kernel | aiv_mode_tiling.cpp:642-654 |
| IsUseA2APath | DAV_3510 && rankDim∈{4,8} | A5 走 A2A+ReduceSum+AG / RS-via-AlltoAll | mc2_tiling_utils.h:284 |
| RANK_NUM_PER_NODE_A2 | 8 | A2 fullmesh 上限，>8 强制 hierarchy | moe_distribute arch22 tiling:87/141 |
| MAX_TURN_NUM | 16 | grouped_mm_all_reduce 单 group M 方向通信轮次上限 | tiling.cpp:421 |
| BEST_BASEN / MAX_BASE_K | 256 / 128 | grouped_mm_all_reduce baseN/baseK 起点 | tiling.cpp:538-555 |
| SPLIT_D 阈值 | numCol > 12288(b16) / 10240(fp32) | ARN RmsNorm UB 装不下切 D | common_add_rms_norm_tiling.cpp:216-246 |
| max_recv_token_num=0 自动推算 | = M·epWorldSize·min(topK,expertPerRank) | mega_moe 默认值 | arch22 mega_moe line 375-376 |

## TilingData 结构

matmul_all_reduce 三档独立 tiling：`unquant_matmul_all_reduce_tiling_data.h` / `quant_...` / `weight_quant_...`（量化多 scale 处理 / 反量化）。base TilingData 含 `tileInfo`(tileCnt/tailCnt/singleM/turnCnt) + `hcclInfo`(handleId/offset) + `mmTiling`(baseM/baseN/baseK)。grouped_mat_mul_all_reduce 在此上加 group 维偏移数组；inplace_matmul_all_reduce_add_rms_norm 嵌入 `ARNKeyTile/ARNKeyTail` 子键（kernel 内读，非顶层 TilingKey）；mega_moe 加 MegaMoeA2A3TilingData common + 量化/非量化 variant。

## A2A3 vs A5 通信本质差异

| | A2A3 | A5 |
|---|---|---|
| 通信引擎 | AICPU（comm_mode 必 ai_cpu/null） | CCU 硬件单元 或 AICPU |
| A2A 重通信 | 不支持 | 支持（4P/8P 标准/8 卡） |
| ReduceScatter | native ReduceScatter | native 或拆成 AlltoAll+VecReduceSum |
| 全互联 | fullmesh(MTE) / hierarchy(AICPU) | CCU 单元 + MTE，HALFALLTOALLV |
| 量化通信 | int8（仅 hierarchy+AIV dataplane） | int8 / MXFP8_E5M2 / MXFP8_E4M3 |
| workspace | 1× result | 2-3×（A2A 需 recvBuf / all2allOut / reduceSumOut） |
| determinism | 默认关 | 默认开 |
| L2 | 96 MB（910B4） | 32 MB（950DT） |

迁移要点：A2A3→A5 优先尝试 A2A 重通信路径（rankDim 4/8 时）；Cube 类从 AIC_1_2 升 Regbase/ASW；纯通信类从 AICPU hierarchy 升 CCU 单元。L2 容量 A5 远小于 A2A3，tile 预算要重估。

## 硬件规格参考（已 trace ini，与 gmm 同源）

| SoC | ai_core_cnt | L1 | UB | L0A/L0B | L0C | L2 |
|---|---|---|---|---|---|---|
| Ascend910B1（A2A3） | 24 | 512KB | 192KB | 64KB | 128KB | 96 MB |
| Ascend910B4（A2A3） | 24 | 512KB | 192KB | 64KB | 128KB | 96 MB |
| Ascend910B3 / 910_93（A3） | 24 | 512KB | 192KB | 64KB | 128KB | 96 MB |
| Ascend950DT_950x（A5） | 8（AIC:AIV=1:2，16 AIV） | 512KB | 248KB | 64KB | 256KB | 32 MB |

注：A5 L0C 比 A2A3 翻倍（128KB→256KB），UB 略增（192→248KB）；L2 反而缩小（96→32MB），是 MC2 tile 重新配平的主要约束。MC2 通信 buffer（HCCL_BUFFSIZE 默认 200MB）走 GM 不进 L2。

## base 设计理由总结
1. 按 M tile 交错计算与通信（Cube 与通信引擎重叠，逼近 max 而非 sum）
2. basedA2aRsAg 支持 A2A+ReduceSum+AllGather 重通信拓扑（A5 4P/8P）
3. tail 分批 + shortTileAtBack 处理非整数倍 tile，计算 bound 时短尾后置
4. A5 走 CCU / Regbase ASW（低时延、高阶 API 直产 GM）；A2A3 走 AICPU / Membase；310P 走 rac_server 软同步
5. 量化三档独立 tiling（unquant / quant / weight_quant）+ 编译期 ORIG_DTYPE 选模板
6. 纯通信子类用 window+flag 轮询 + 双缓冲 flag-pong 掩盖 window 搬运延迟；hierarchy 走 AIV+AICPU dataplane 分工

## 相关
- [分支总表](branches.md)
- ascendc-development §CCU（CCU Eager/Graph 适配代码）
- ascendc-api §CrossCoreSetFlag / Hccl（跨核同步、通信句柄）
