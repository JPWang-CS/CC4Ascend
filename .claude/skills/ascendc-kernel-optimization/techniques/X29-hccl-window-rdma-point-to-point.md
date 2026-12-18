# HCCL Window / RDMA 点对点通信 (window buffer 状态翻转 / poll-not-collective / WQE-SQE doorbell)（X29）

> 簇 X29。MoE 跨 rank token 分发（dispatch/combine）、Attention↔FFN token 传递、engram_fetch 远端取 token、matmul_all_reduce 通算融合等场景，跨 rank 数据交换不走 HCCL AllReduce/AllGather 集合通信原语，而是预先在 HCCL communicator 上为每 rank 建立一块可被对端 RDMA/URMA 直写的 window 内存（peer-mem），发送方 kernel 用 `DataCopyPad` / `WriteWithNotifyNbi` / `PutCommSQE`+`SendJFSDoorBell` 把 token 与状态字直接写进对端 window，接收方 kernel 自旋轮询（poll）状态字判完成——既不拉 AICPU 走集合通信栈，也不发 HCCL barrier。本簇把跨 rank AllToAllV 语义实现成“写远端 window data 区 + 翻转 status 区（dataState_ 0↔1）+ 接收方 poll 状态”，并用 window 前后两半区错位复用（double-buffer）免除帧间重初始化。共性是：一条跨 rank 点对点写通路，三种落地形态（MTE 直写 window / URMA WriteWithNotifyNbi counter 握手 / WQE-SQE doorbell），错判 window 偏移或漏刷状态 cache 会表现为稳定 hang 或首轮对后轮错。

## 本质：硬件为什么需要 + 数学/算法原理 + 为什么有效（深挖）

### 硬件为什么需要

跨 rank 点对点写依赖两类硬件能力，二者都区别于 HCCL 集合通信栈：

1. **A2A3（arch22，Ascend910B1/910_93）peer-mem 直写**：HCCL communicator 在初始化时为每 rank 预留一块可被对端卡 RDMA 直写的 GM（`HcclA2CombineOpParam` / `HcclOpResParam` 的 `windowsIn/windowsOut`，约 200MB 量级，受 `HCCL_BUFFSIZE` env 控制）。kernel 端拿到 `winContext_`（`(__gam__ Mc2Kernel::HcclOpParam *)AscendC::GetHcclContext<HCCL_GROUP_ID_0>()`）即可把对端 rank 的 window GM 当作普通 GM 用 `DataCopyPad` 写。A2A3 的 `MoveToOtherRankWithSkip`（`aiv_mode.h:662`）即用 `DataCopyPad` 经 UB ping-pong 直写对端 `stateAddrPerRank[dstRank]`。window 内部按 (rank, expert) 二维组织（`GetWinAddrByRankId`），同卡 window 物理连续，故按 rank 分核（dispatch 按 `sendRankNum_=epWorldSize/aivNum` 分）让每核写连续 window 区，减少 GM 随机写。

2. **A5（arch35，Ascend950DT）URMA 单边读/写 + WQE-SQE doorbell**：A5 砍掉 A2A3 的 peer-mem 直写模型，改用 URMA（Unidirectional RDMA-like Memory Access）+ 硬件队列（Send Queue / Completion Queue / Receive Queue）。发送方在本地 UB 组装 WQE（Work Queue Element，64B 模板），用 `PutCommSQE` 批量塞进对端 SQ，再 `SendJFSDoorBell` 用 `st_dev(sqPi, ...)` 敲硬件 doorbell 寄存器通知对端硬件搬送（`moe_distribute_base.h:315-321`）；对端硬件搬完后写 CQE，发送方 `PollCommCQUpdateSQCI` 轮询 CQE 的 status 字判完成（`moe_distribute_base.h:369`）。`WriteWithNotifyNbi`（engram_fetch_grad）是 URMA 的“写数据同时原子递增对端 counter 字段”变体，用于 credit-based 流控。A5 默认 `commType=2`（URMA）、`protocol=1`（`moe_distribute_combine_teardown_arch35.cpp:163/166/171`），SDMA（0）通路被砍（scope 收窄非负优化）。

两代硬件都不需要 AICPU 介入点对点写：`SetCommEngine(AIV_ENGINE)`（`distribute_barrier tiling.cpp:177`、`moe_distribute_dispatch tiling.cpp:615`）明确注释“通过不拉起 AICPU，提高算子退出性能”——latency-bound 的 barrier/点对点写省 AICPU 启动开销直接降尾延迟。

### 数学/算法原理

AllToAllV 语义可拆成三段在 window 内存上完成，无需集合通信原语：

1. **data 区写**：发送方把 token（fp16/bf16/int8/mxfp8）按 `(dstRank, expert)` 二维偏移写进对端 window data 区。data 区偏移 `winDataSizeOffsetEp_ = dataState_ * (totalWinSizeEp / 2) + dstRank*moeExpertPerRankNum*expertPerSizeOnWin_`（`moe_distribute_dispatch_v2.h:473`、`moe_distribute_combine_v2 arch22 v2.h:498-499`、`arch35 a5_mte.h:553`）。

2. **status 区翻转**：每 rank 在 window 的 `STATE_WIN_OFFSET`（910B distribute_barrier 是 900KB，A5 teardown 用 `STATE_SIZE`/`WIN_STATE_OFFSET` 各异）维护一个 `dataState_` ∈ {0,1} 状态字。发送方/接收方进入时 `dataState_ = selfDataStatusTensor(0); selfDataStatusTensor(0) = 1 - dataState_`（`distribute_barrier.h:195-200`、`moe_distribute_combine.h:207-212`、`moe_distribute_combine_teardown_arch35.h:146-147`），即每次调用翻转，下次读写落在 window 另一半物理区。完成状态字（`statusTensor_` 每 rank 一项 float/int32）由发送方在 data 写完后 `DataCopyPad` 写入对端 status 区，`DataCacheCleanAndInvalid<SINGLE_CACHE_LINE,CACHELINE_OUT>` 强制刷出保证对端可见（`moe_distribute_combine.h:213-214`、`moe_distribute_combine_teardown_arch35.h:144`）。

3. **完成判定（poll-not-collective）**：接收方 `WaitDispatch` 用 `DataCopy` 把对端 status 区搬 UB → `GatherMask` 取每 rank 标志 → `Sum` 求和 → scalar `GetValue(0)` 比 `sumTarget*n ± 0.5`（`moe_distribute_combine.h:516-525`、`moe_distribute_combine_teardown_arch35.h:274-285`），落入区间即跳出。容差 ±0.5 容忍 float 求和误差。这是“累加判达”替代“barrier 等齐”：各 rank 异步到达即累加，比硬等 HCCL AllToAll 完成更早返回，降尾延迟。

`dataState_` 0↔1 翻转的数学意义是**双 buffer 错位复用**：第 N 帧写前半区（dataState_=0），第 N+1 帧写后半区（dataState_=1），接收方读第 N 帧时发送方已在写第 N+1 帧，无读写冲突，省去帧间 window 清零/同步。`WIN_STATE_OFFSET=512KB`（`distribute_barrier.h:42`）即前后半区物理间距，`totalWinSize` 须 ≥ 2 × 单帧数据量才能容纳双 buffer。

### 为什么有效（且只在 window 预算/协议配对时有效）

- **省 HCCL barrier 与 AICPU 通信栈开销**：纯 AIV + window + poll 实现点对点语义，latency 比 collective 低一个数量级。barrier/distribute 类算子本质 latency-bound，省 AICPU 拉起开销直接降尾延迟。
- **双 buffer 状态错位免重初始化**：相邻两次调用天然隔离，吞吐直接翻倍，省一次 window 清零。
- **GatherMask+Sum 替代原子操作**：跨 rank 状态累加用向量 Sum + scalar 比较，避免 `SetAtomicAdd` 跨核原子（A2A3 原子开销大且易死锁），float 容差 ±0.5 兜底求和精度。
- **data-as-flag 同址嵌入**：部分实现把状态字嵌在 tokenInfoTable（`attention_to_ffn`）或 SQE CQE 字段（A5 WQE），省独立 flag 区。
- **WQE 模板复用**：A5 `GenerateCommWriteSQE(templateSqeU8,1)` 一次构造 opcode/owner 基模板（`dispatch_setup_arch35.h:983`），循环里只 `UpdateCommonSQE`+`SetCommWriteSQE` 改动态字段（srcAddr/rmtAddr/length），再 `PutCommSQE` 批量下发，最后单次 `SendJFSDoorBell`——减少逐条 WQE 的组装开销。

但 window 物理预算是硬约束：`HCCL_BUFFSIZE`（默认 200MB）封顶 window 内存，token 数 × H × worldSize 超 window 即降级或越界；A5 的 WQE/SQE 也受 SQ 深度（CQ_DEPTH_256）限制，每轮 notify 会让对端 CQ 溢出。错判 window 偏移或漏刷 cache 不会报精度错，而是表现为稳定 hang（poll 永不达标）或首轮对后轮错（双 buffer 串味）——这是本簇最典型的失效形态。

## 跨算子呈现

| 算子 | 类 | arch | 呈现/变体 | 触发条件 | file:line |
|------|------|------|----------|----------|-----------|
| all_gather_matmul_v2 | MC2 (AllGather-then-MatMul) | A5 | async HCCL AllGather<true> handle issue-then-wait（StartNotify 预发 tileCnt+tailCnt handle） | A5 fp16/bf16 / quant；HCCL_COMM_MODE 选 CCU vs AICPU server 编译期切 | `fp16_bf16.h:124`、`quant_bmm.h:157` |
| all_gather_matmul_v2 | MC2 | A2A3 | direct peer-mem 交换 bypass HCCL（aiv_mode MoveToOtherRankWithSkip 直写 stateAddrPerRank） | A2A3 only，HcclA2CombineOpParam windowsIn peer-mem | `aiv_mode.h:281`、`aiv_mode.h:61`、`aiv_mode.h:662` |
| all_gather_matmul_v2 | MC2 | A2A3 | 两 L1 tile 形状 128x256 vs 256x128 由 m0 bit 选 | m0=1bit CoC code（M0_MASK=0b1）；DealTilingParamByBuffSize peer-mem 预算超限时 flip | `aiv_mode.h:417`、`aiv_mode_tiling.cpp:127`、`tiling_func.h:99` |
| allto_all_matmul | mc2 (AlltoAll+Permute+Matmul 三段) | A2A3/A5 | 910B A4W4 peerMem 4 倍容量利用（pValue×4） | 910B A4W4，int4 占 fp16 1/4 空间 | `tiling_910b.cpp:1299` |
| attention_to_ffn | mc2 (Attn→FFN token dispatch via window) | A2A3/A5 | TQue depth=2 双缓冲掩盖 MTE2/V/MTE3 | 量化分支(xInQueue_/xOutQueue_)与非量化分支均 BUFFER_NUM=2 | `attention_to_ffn.h:172-173`、`:252` |
| attention_to_ffn | mc2 | A2A3/A5 | flag 轮询软同步（while ffnFlage==1 自旋等对端清零） | CheckFlagAndSetTableGM 读对端 window tokenInfoTable flag | `attention_to_ffn.h:431` |
| attention_to_ffn | mc2 | A2A3/A5 | 异步模式(syncFlag=1) ReduceSum 汇总后选择性发 flag | SetFlagToFFN isSync 分支先归约 ffnStatus 再只对非零 rank 写 layer flag | `attention_to_ffn.h:539`、`:558-575` |
| distribute_barrier | mc2 (collective barrier) | A2A3/A5 | AIV engine 旁路 AICPU（退出加速） | SetHcommCfg SetCommEngine(AIV_ENGINE)，恒适用 | `distribute_barrier tiling.cpp:177` |
| distribute_barrier_extend | mc2 | A2A3/A5 | flag 区 A/B 双区翻转（dataState_ 0↔1） | 连续调用同一 barrier；InitStatus 读 dataState_ 翻转，GeWindowAddr 用 dataState_*WIN_STATE_OFFSET 选区 | `distribute_barrier.h:188-203`、`:156/:159` |
| distribute_barrier_extend | mc2 | A2A3/A5 | aiv0 专职超时监控 + 其余 aiv 分担 rank | Process aiv0=TimeOutTest / else=BarrierProcess；sendAivNum_=aivNum-1 | `distribute_barrier.h:377-381`、`:268` |
| distribute_barrier_extend | mc2 | A2A3/A5 | 弹性缩容运行时改写 worldSize/rankId | isInputElasticInfo=true，InitElasticInfo 读弹性表重映射 rank | `distribute_barrier tiling.cpp:107-112`、`:243-245`、`:164-185` |
| engram_fetch | mc2 | A2A3/A5 | ReadNbi 批量 commit（pending-read 阈值 4/16） | DEFAULT RemoteFetchRank，URMA 单边读 commit 攒批摊薄往返 | `engram_fetch_utils.h:30-31` |
| engram_fetch | mc2 | A5 | NUM_SLOTS=4 环形流控 + WriteWithNotifyNbi counter 握手 | TRAIN SendIndicesRemote/RecvIndices/SendTokensRemote/RecvTokens | `engram_fetch_train_arch35.h:661-689`/`:724-746`/`:836-865`/`:900-921` |
| engram_fetch_grad | mc2 | A2A3/A5 | 通信窗生产者-消费者计数槽同步（替代 SetAtomicAdd） | 跨 rank all-to-all 梯度交换；WriteWithNotifyNbi 携递增 counter，receiver busy-poll ReadLocalCounter + WriteRemoteCounter 反压 | `engram_fetch_grad_arch35.h:484` |
| engram_fetch_wait | mc2 | A5 | Drain 返回值强校验 fail-fast（ascendc_assert ret==0） | URMA Drain 失败需立即定位故障通道 | `engram_fetch_wait arch35.h:84`、`:92` |
| ffn_to_attention | mc2 (FFN→Attn 跨卡 token dispatch via window) | A2A3 | 多 AIV 交错 + 余数均衡分 token | 910_93 A3(20 AIV)，actualTokenNum>1 且 aivNum>1 | `ffn_to_attention.h:184-202` |
| ffn_to_attention | mc2 | A2A3/A5 | TQue 双缓冲（BUFFER_NUM=2）掩盖搬运 | 恒开 InitBuffer(xQueue_,2,hSize_) | `ffn_to_attention.h:36`、`:126` |
| ffn_to_attention | mc2 | A2A3/A5 | 首 token 单次 S_MTE3 同步 + 状态位复用 | tokenCnt==0 插 SyncFunc<S_MTE3>；statusTensor_(0)=1 Init 写一次后续复用 | `ffn_to_attention.h:230-232`、`:129` |
| ffn_to_attention | mc2 | A2A3/A5 | win 区 info 表 512B 对齐 + info 在前 data 在后 | 恒开 winTokenInfoTableSize_=Ceil(...,512)*512；WIN_ADDR_ALIGN=512 | `ffn_to_attention.h:134-135`、`:39` |
| ffn_to_attention | mc2 | A2A3/A5 | NnopbaseSetHcclServerType(MTE) 强制 MTE 服务端 | aclnn 第二段 op_api | `aclnn_ffn_to_attention.cpp:90-92` |
| ffn_to_attention | mc2 | A2A3 | --cce-auto-sync=off + 显式同步 | ascend910_93 编译 CMakeLists | `ffn_to_attention.h:231/:237`、`CMakeLists.txt:30-33` |
| grouped_mat_mul_all_reduce | mc2 (GMM+AllReduce) | A2A3/A5 | OOM 预检 + bias 可空 | 恒开 OOMInit；bias 空时 hasBias=false 跳 SetBias | `grouped_mat_mul_all_reduce.h:186` |
| matmul_all_reduce | mc2 (通算融合) | A2A3/A5 | HCCL window-in buffer 复用 | useBufferType==WINDOW_IN 且非 determinism，sendOff+tailSendOff<maxWindowSize(200MB) | `matmul_all_reduce base.cpp:217`、`:234-253`、`base.h:55-58` |
| matmul_allto_all | mc2 (Matmul+AllToAll) | A2A3 | A2 查表 tiling（M,K,N→m0/pValue/ubMoveNum） | A2(910B) only，world_size∈{2,4,8}；表外走 default，TilingParamDeal clamp pValue | `tiling_910b.cpp:86`、`:96-387` |
| matmul_reduce_scatter_v2 | MC2 (matmul-comm fusion) | A2A3 | Decision-tree tiling（smallM） | A2A3, M<=2048 && N>512 && !910C && !quant && peermem fits；pValue auto-raise | `aiv_mode_tiling.cpp:993-997`、`smallm_tiling.h` |
| moe_distribute_combine | mc2 (AllToAllV+整合 window-based) | A5/A2A3 | window 双 buffer 状态错位（dataState_ 0/1 翻转） | 所有 arch 所有 MTE 路径；winDataSizeOffsetEp_=dataState_*moeSendNum_*expertPerSizeOnWin_ | `moe_distribute_combine.h:208-212`、`:239` |
| moe_distribute_combine | mc2 | A5/A2A3 | 状态轮询而非 SyncAll 等完成 | A3/A5 MTE WaitDispatch 用 GatherMask+Sum 轮询，sum 落 sumTarget*sendRankNum±0.5 即齐 | `moe_distribute_combine.h:495-528` |
| moe_distribute_combine | mc2 | A5/A2A3 | 两阶段 tpipe Reset 重排 UB 池 | 所有 MTE 路径（A3/A5 共用 .h）；BuffInit 与 AlltoAllBuffInit 各自 Reset 后重新 InitBuffer | `moe_distribute_combine.h:291-314`、`:316-341` |
| moe_distribute_combine | mc2 | A5/A2A3 | int8 per-32B-block 量化压缩通信量 | commQuantMode==2（A3/A5 MTE int8，A2 仅 layered int8）；QuantProcess BlockReduceMax+scale+cast | `moe_distribute_combine.h:399-424`、`:457/:560` |
| moe_distribute_combine | mc2 | A5/A2A3 | 按 rank 分核而非按 token 分核（dispatch） | dispatch 阶段所有路径；sendRankNum_=epWorldSize/aivNum | `moe_distribute_combine.h:344-357` |
| moe_distribute_combine | mc2 | A2A3 | A2 分层通信减少跨机数据量 | A2 且 HCCL_INTRA_PCIE_ENABLE=1 & HCCL_INTRA_ROCE_ENABLE=0；走 AICPU 分层路径 | `tiling_a2a3.cpp:72-87`、`:244-258` |
| moe_distribute_combine | mc2 | A2A3/A5 | DataCacheCleanAndInvalid 显式刷状态 cache line | 所有 MTE 路径 Init/SetStatus，保证跨核状态可见 | `moe_distribute_combine.h:205-214`、`:275-288` |
| moe_distribute_combine_add_rms_norm | MC2 (combine-ARN) | A5 | HAS_ADD_RMSNorm 编译期模板特化 | 本算子恒 true（_a3.cpp:49/_apt.cpp:47 硬编码）；GlobalBuffer/UB buffer 仅 HasAddRmsNorm=true 才 Set/Init | `_a3.cpp:49`、`_apt.cpp:47`、`moe_distribute_combine_v2.h:349-354` |
| moe_distribute_combine_add_rms_norm | MC2 | A2A3/A5 | 错位发送 + 双 token 循环展开 | ExpertAlltoAllDispatchCopyAdd，tkIndexFirst 各核错峰发不同 rank | `moe_distribute_combine_v2.h:751`、`:766-810` |
| moe_distribute_combine_add_rms_norm | MC2 | A2A3/A5 | UB buffer 复用（gamma reuse sqx, yLocal reuse rowTmpFloatBuf） | AddRmsNormRmsNormCompute | `moe_distribute_combine_v2.h:988/:993` |
| moe_distribute_combine_add_rms_norm | MC2 | A2A3/A5 | ReduceSum 单元素 rstd + Duplicate/Div 算 1/rstd | AddRmsNormRmsNormCompute，避免逐元素 Div | `moe_distribute_combine_v2.h:966-973` |
| moe_distribute_combine_add_rms_norm | MC2 | A5 | A5 SetCtrlSpr 单指令饱和模式 | BuffInit A5 专属（tpipe Reset 后 ctrl 复位需重设饱和防 RMSNorm 溢出） | `moe_distribute_combine_v2_a5_mte.h:595` |
| moe_distribute_combine_add_rms_norm | MC2 | A5 | A5 INT8/MXFP8 融合反量化 + 128-float 对齐 | arch35 + commQuantMode∈{2,3,4}；hFloatAlign 提升到 512B 对齐 | `moe_distribute_combine_v2_a5_mte.h:502-508`、`:832-836`、`:1150-1163` |
| moe_distribute_combine_add_rms_norm | MC2 | A5 | A5 动态 dispatch buffer 数计算（CalcDispatchBufferNum） | arch35 BuffInit，剩余 UB / perDispatchBufBytes 算 [1,8] | `moe_distribute_combine_v2_a5_mte.h:572-588` |
| moe_distribute_combine_add_rms_norm | MC2 | A5 | A5 HalfAllToAllV + CCU 引擎 + pairwise | arch35 tiling SetHcclTiling；A5 不支持 TP 固定 HalfAllToAllV | `moe_distribute_combine_tiling_arch35.cpp:672-686`、`:829-833` |
| moe_distribute_combine_setup | MC2 (combine-setup 四件套) | A5 | 双阶段分核 + SyncAll 屏障（arch35） | URMA 通路，先全核组装 SQE 再统一敲 DoorBell | 未 trace（trace_refs 为空，机制来自 base.h doorbell）
| moe_distribute_combine_setup | MC2 | A2A3/A5 | WQE 模板复用 + 字段增量更新 | 通信域内多 rank 多 expert SQE 高度同构 | `moe_distribute_base.h:315-321`（doorbell）/dispatch_setup arch35.h:983 GenerateCommWriteSQE
| moe_distribute_combine_setup | MC2 | A5/A2A3 | stateOffset 按 moeSendNum 动态折半 | moeSendNum>STATE_COUNT_THRESHOLD(512) 时 stateOffset=512/2 防 epStateOffsetOnWin 越界 | `moe_distribute_combine_setup arch22.h:178`、`arch35.h:165`
| moe_distribute_combine_setup | MC2 | A5 | 硬白名单 shape（950 A5） | URMA 对 shape 强相关，CheckTensorShapeSize 用 {BS,H,K} 白名单 + epWorldSize/moeExpertNum 单值 | 未 trace（trace_refs 为空）
| moe_distribute_combine_setup | MC2 | A5 | 末尾 expert 触发 notify（仅末轮写 notifyData+CQE） | 对端 teardown poll 状态标志确认完成；提前 notify 会让 CQ 溢出 | `moe_distribute_combine_setup arch35.h:367-371`
| moe_distribute_combine_teardown | MC2 (combine-teardown) | A5/A2A3 | 状态区 0/1 双 buffer 翻转（window 复用免重初始化） | setup→teardown 反复用同一 window；winDataSizeOffset_=dataState_*(totalWinSize/2) | `arch22.h:172-176/:201`、`arch35.h:147/:169`
| moe_distribute_combine_teardown | MC2 | A5/A2A3 | WaitDispatch 自旋轮询（GatherMask+Sum+scalar 比较循环） | 全 arch，等所有对端 rank 把数据写入本卡 window | `arch35.h:274-294`、`arch22.h:280-296`、`arch35.h:144`
| moe_distribute_combine_teardown | MC2 | A5 | A5 限定 URMA + protocol 强制 1 + AIV engine | A5(950DT) 首版仅 URMA；commType 仅 2 | `arch35.cpp:163/:166/:171`
| moe_distribute_combine_v2 | MC2 (combine-v2) | A5/A2A3 | A5 MTE 复用 A3 base tiling（代码复用） | A5 commAlg 非 'ccu' 时 arch35 tiling 直接调 A3 TilingFunc | `moe_distribute_combine_v2 tiling.cpp:1684`、`:838-839`
| moe_distribute_combine_v3 | mc2 (combine-v3) | A2A3/A5 | win 区前后半区 double-buffer | 所有路径连续两次 dispatch；winDataSizeOffsetEp_=dataState_*(totalWinSizeEp/2) | `a5_mte.h:553-555`、`arch22.cpp:147-200`
| moe_distribute_dispatch | mc2 (EP-AllToAllV dispatch) | A5/A2A3 | Window 内存双 buf 乒乓（dataState_ 0/1 切换） | A3/A5 所有路径，每次 dispatch 切换 winDataSizeOffsetEp_ | `moe_distribute_dispatch.h:241`
| moe_distribute_dispatch | mc2 | A5/A2A3 | status 空间 + GatherMask/Sum 轮询同步替代 HCCL | A3/A5 WaitDispatch sumOfFlag 轮询到 sumTarget*n±0.5 | `moe_distribute_dispatch.h:653-663`
| moe_distribute_dispatch | mc2 | A5/A2A3 | SetCommEngine(AIV_ENGINE) 不拉 AICPU | A3/A5 SetHcommCfg | `moe_distribute_dispatch tiling.cpp:615`
| moe_distribute_dispatch | mc2 | A5/A2A3 | stateOffset_ 按 recvWinBlockNum_>512 减半 | A3/A5 专家窗口块数大时状态空间分区减半 | `moe_distribute_dispatch.h:284`
| moe_distribute_dispatch_setup | mc2 (dispatch-setup) | A5 | URMA 通信：SQE 模板预生成 + 批量复制组装 | arch35 Communication() 阶段；GenerateCommWriteSQE 一次模板，循环 DataCopy 复制+SetCommWriteSQE 改字段，PutCommSQE 批量下发，SendJFSDoorBell 触发 | `arch35.h:974-1081`、`:983`、`:1042-1064`、`arch22.h:442-454`
| moe_distribute_dispatch_setup | mc2 | A5 | win 区前后分（dataState_ 轮次隔离） | 所有分支 Init，winDataSizeOffset_=dataState_*(totalWinSize/2) | `dispatch_setup arch35.h:333-354`
| moe_distribute_dispatch_teardown | MC2 (dispatch-teardown) | A5 | HCCL Window ping-pong 双 buffer（dataState_ 翻转） | 全 arch35/全 quantMode，Init 读 selfDataStatusTensor(0) 取反 | 未 trace（trace_refs 为空，机制同 teardown）
| moe_distribute_dispatch_teardown | MC2 | A5/A2A3 | tokGlobal SetL2CacheHint(CACHE_MODE_DISABLE) 关 L2 | LocalWindowCopy 读 Window 区 token 时 | `arch35.h:498`、`arch22.h:468`
| moe_distribute_dispatch_teardown | MC2 | A2A3/A5 | TQueBind 单 pos 双 buffer（BUFFER_NUM=2）token 搬运 | xQueue_ TQueBind<VECIN,VECOUT,1> BUFFER_NUM=2 | `arch35.h` LocalWindowCopy / `arch22.h`（未精确行）
| moe_distribute_dispatch_v2 | mc2 | A2A3/A5 | 双缓冲窗口 + 半区切换（dataState） | 所有 arch 所有分支 | `moe_distribute_dispatch_v2.h:459-473`
| moe_distribute_dispatch_v2 | mc2 | A2A3/A5 | 量化双 TQue 流水（AllocTensor→Quant→EnQue/DeQue→DataCopyPad） | QuantMode>UNQUANT 或 dtype 不匹配需 cast | `moe_distribute_dispatch_v2.h:525-540`、`:608-637`
| moe_distribute_dispatch_v2 | mc2 | A5/A2A3 | A5 跳过 SyncCntOnCore | A5 only（A3 需核间 recv cnt 同步防同址窗口竞争） | `moe_distribute_dispatch_v2.h:1307-1312`
| moe_distribute_dispatch_v2 | mc2 | A5 | overflow 饱和模式(SetCtrlSpr) save/restore | A5 全量化路径 | `apt.cpp:40/:146`、`moe_distribute_dispatch_v2.h:316`
| moe_finalize_routing_v2_grad | moe (finalize-routing 反向) | A5 | without_scale 退化为纯 scatter-copy（无计算） | isScalesExist_==false（key 10001/10002）；只 DataCopyPad(gradY→gradExpandedX[rowIdx*H]) | 未 trace（trace_refs 为空）

## shape 驱动选择（阈值 + 为什么）

本簇不是单点阈值，而是多阈值联合 gate，核心 5 个：

1. **HCCL_BUFFSIZE（window 总量，默认 200MB）**：`matmul_all_reduce` `CalcBufferTypeByWindowSize`（`base.cpp:217`）判 `sendOff+tailSendOff < maxWindowSize`，超限从 WINDOW_IN 降级 OUTPUT 多一次 GM→GM 拷贝（`base.cpp:234-253`）。`moe_distribute_dispatch_setup` tiling `CheckHcclBuffSize` 算 `hcclBuffSizeGolden=2*localExpertNum*maxBs*epWorldSize*Align512(...)+...`，不足直接 GRAPH_FAILED 硬约束。**A2 CheckWinSize 软失败**（`tiling_a2a3.cpp:224-274`，仅 OP_LOGW 不 fail），是已知 debug 盲区。

2. **moeSendNum > 512**（`STATE_COUNT_THRESHOLD`）：状态区地址布局压缩。`stateOffset_ = (moeSendNum_>512) ? 512/2 : 512`（`moe_distribute_combine.h:236`、`moe_distribute_dispatch.h:284`、`setup arch22.h:178/arch35.h:165`），防 `epStateOffsetOnWin_=epRankId*stateOffset` 越过 window 状态区（1M）写穿相邻窗口。**为什么 512**：单 rank 状态项 × worldSize 的累加须落在 `STATE_SIZE=1M` 状态区内，专家数 >512 时翻倍占用会越界，折半压缩刚好容纳。

3. **MAX_HANDLE=63 / MAX_HANDLE_WITH_SCALE1=64**（`all_gather_matmul_v2` async handle）：tileCnt 大时 async AllGather handle 上限，超 layout 溢出。受 pValue × m0 × worldSize 联合约束。

4. **dataState_ 0↔1 双 buffer**：`totalWinSize` 须 ≥ 2 × 单帧数据量（`moe_distribute_combine_teardown_arch35.h:170` 用 `totalWinSize/2`），不足触发 CheckWinSize 警告（A2 软失败/A3 硬 fail）。

5. **A5 CalcDispatchBufferNum [1,8]**（`moe_distribute_combine_v2_a5_mte.h:572-588`）：剩余 UB / perDispatchBufBytes 算 buffer 数，UB 紧张时退化单缓冲无负优化，上限 8 防过度分配。

**为什么这些阈值不可松**：window 状态区是跨 rank 共享 GM，不在 L2 一致域，靠 `DataCacheCleanAndInvalid<SINGLE_CACHE_LINE,CACHELINE_OUT>` 显式刷。阈值松了会越界写相邻 window，debug 表现为稳定 hang（对端 poll 永不达标）或偶发串味（双 buffer 半区错位）——不是精度错误。

## 实现变体对比

### A2A3 (arch22) vs A5 (arch35)

| 维度 | A2A3 (arch22) | A5 (arch35) |
|------|---------------|-------------|
| 跨 rank 写通路 | peer-mem 直写（DataCopyPad 经 UB ping-pong 写对端 window GM） | URMA：WQE 组装 + PutCommSQE + SendJFSDoorBell 敲 doorbell；或 WriteWithNotifyNbi counter 握手 |
| 通信引擎 | MTE 服务端（NnopbaseSetHcclServerType(MTE)）或 AICPU 分层（layered） | AIV_ENGINE + CCU（A5_CCU_ENGINE 专用通信核解耦 Vector）；protocol 强制 1（URMA） |
| 完成判定 | GatherMask+Sum+scalar 比较 sumTarget*n±0.5（同 A5） | 同左，但状态字经 URMA 写入需 PollCommCQUpdateSQCI 轮 CQE |
| window 双 buffer | dataState_ 翻转 + WIN_STATE_OFFSET 半区错位 | 同左，半区偏移 = dataState_ * (totalWinSize/2) |
| 状态可见性 | DataCacheCleanAndInvalid<SINGLE_CACHE_LINE,CACHELINE_OUT> 显式刷 | 同左（cache 一致性同等关键） |
| 分层通信 | 支持（HCCL_INTRA_PCIE_ENABLE + ROCE_ENABLE 触发 AICPU 分层减跨机量） | 不支持分层；A5 不支持 TP，固定 HalfAllToAllV |
| shape 灵活度 | 区间阈值 + 查表 tiling（matmul_allto_all M,K,N 表） | 硬白名单 shape（{BS,H,K} 单值），UB/WQE 模板地址固定 |
| SyncCntOnCore | A3 需核间 recv cnt 同步防同址窗口竞争 | A5 硬件保证，省一轮 workspace 写 + GetCumSum |
| UB 容量 | 196608 B（Ascend910B1）/ 248KB（910_93） | 253952 B（Ascend950DT_950x） |

### 算子间变体（三形态）

| 形态 | 代表算子 | 机制 | 适用 |
|------|----------|------|------|
| **MTE 直写 window** | attention_to_ffn / ffn_to_attention / moe_distribute_combine(A3) | DataCopyPad 把 token + status 写对端 window GM；接收方 DataCopy status→GatherMask+Sum poll | A2A3 全部、A5 MTE 路径（复用 A3 tiling） |
| **URMA counter 握手** | engram_fetch_grad / engram_fetch(TRAIN) | WriteWithNotifyNbi 写数据 + 原子递增对端 writeCnt；receiver busy-poll ReadLocalCounter(writeCnt>localReadCnt) + WriteRemoteCounter 反压；NUM_SLOTS=4 环形 | A5 TRAIN 大规模梯度/索引交换 |
| **WQE-SQE doorbell** | moe_distribute_dispatch_setup / combine_setup | GenerateCommWriteSQE 模板 + PutCommSQE 批量塞 SQ + SendJFSDoorBell(st_dev) 敲 doorbell；PollCommCQUpdateSQCI 轮 CQE status | A5 950DT 首版 setup 四件套 |

三形态都共享 `dataState_` 翻转 + 状态 cache 刷 + poll-not-collective 的核心，区别只在 data 区物理写法（DataCopyPad / WriteWithNotifyNbi / WQE 硬件搬送）。

### pure-AIV vs MIX AIC/AIV

本簇绝大部分算子是 **pure AIV**（`KERNEL_TYPE_AIV_ONLY`），`coreIdx_=GetBlockIdx()` 不需 `/GetSubBlockNum()` 折算（AC-016 的 1C2V coreIdx 坑不适用）。例外：`matmul_reduce_scatter_v2` A5 A2A 路径用 `KERNEL_TYPE_MIX_AIC_1_2` + CrossCore flag（`a2a_vec_reduce_fp16_bf16.h:295-310`），`grouped_mat_mul_all_reduce` 用 CrossCoreSetFlag/WaitFlag(mode=0x0) 做 AIC↔AICPU turn 握手——这两算子若改 coreIdx 须按 AC-016 折算。

## 收益

- **省 HCCL barrier 与 AICPU 通信栈**：纯 AIV + window + poll 实现点对点语义，latency 比 collective 低一个数量级。barrier/distribute 类算子本质 latency-bound，省 AICPU 拉起直接降尾延迟（`distribute_barrier tiling.cpp:177` 注释明示）。
- **双 buffer 状态错位免重初始化**：相邻两次调用天然隔离，吞吐直接翻倍，省一次 window 清零（`dataState_` 翻转 + `WIN_STATE_OFFSET`/`totalWinSize/2` 半区错位）。
- **GatherMask+Sum 替代原子操作**：跨 rank 状态累加用向量 Sum + scalar 比较（容差 ±0.5 兜底），避免 `SetAtomicAdd` 跨核原子（开销大且易死锁）。
- **WQE 模板复用**：A5 一次构造 64B 模板，循环里只改动态字段 + 批量 PutCommSQE + 单次 doorbell，减少逐条 WQE 组装开销。
- **data-as-flag 同址嵌入**：status 嵌 tokenInfoTable / SQE CQE，省独立 flag 区。
- **量化压缩通信量**：int8 per-32B-block 把 bf16/fp16(2B) 压成 int8(1B)+scale，通信量减半（`moe_distribute_combine.h:399-424`）。
- **错峰发送**：各核错峰发往不同 rank（`tkIndexFirst=startTokenId_+(loop+epRankId_)%sendCntNum_`），避免所有核同时写同一 rank window 造成 MTE3 拥塞。

## 负优化条件

- **window 双 buffer 偏移算错 / dataState_ 取错值**：dispatch/combine 未严格成对调用，或 `hcclContext_->windowsOut` 未按预期初始化，`dataState_` 取错 → `winDataSizeOffset_` 错 → 写穿到 combine 数据区（combine 读到脏数据）或越界相邻 window。A2 CheckWinSize 软失败（仅 OP_LOGW）时尤其隐蔽。
- **状态 cache 漏刷**：window 状态字跨核共享不在 L2 一致域，漏 `DataCacheCleanAndInvalid<SINGLE_CACHE_LINE,CACHELINE_OUT>`（`moe_distribute_combine.h:213-214`、`teardown_arch35.h:144`）→ 对端 poll 永读旧值 → WaitDispatch 死等 → watchdog timeout。删 InitStatus/CleanStatus 的 cache 刷是典型“优化性能”反例。
- **debugMode 门控 return 致空跑**：`debugMode==MC2_DEBUG_ONLY_AICPU(4)` kernel 入口直接 return（`grouped_mat_mul_all_reduce arch22 cpp:65-67`），算子不报错但 y 全未初始化值（精度全错但不 hang）。`MC2_DEBUG_ONLY_CUBE(1)` 跳通信只算 cube。生产环境误设 debugMode 是 silent perf killer / no-op kernel。
- **commTurn / rankSize 硬约束**：`grouped_mat_mul_all_reduce` aclnn 强制 commTurn==0 但 tiling 内部固定 8，改 tiling 不更新 aclnn 校验 → AICPU 通信切片数与 device TurnNotifyRun 轮次失配 → 通信 hang。rankSize ∉ {1,2,4,8} host 直接拒，强行放宽 `noIpcNotifys[AC_MAX_RANK_NUM*2]` 数组越界 memory corrupt。
- **SyncAll 计数失配**：`SyncAll<true>` 是全核强屏障，host blockDim 与 kernel `aivNum_` 不一致，或部分核早退（TimeOutTest 超时 assert 触发后其余核仍在 WaitStatus 轮询）→ SyncAll 永不满足 → 507014。`SetScheduleMode(1)` BATCH_MODE 必须在 SyncAll 前设。
- **轮询无超时上限 / 假达**：`WaitDispatch` while(sumOfFlag<minTarget || >maxTarget) 无退避 busy-spin（`moe_distribute_combine.h:516`），对端慢占满 AIV；`minTarget=sumTarget*recStatusNumPerCore_-0.5` 若 `recStatusNumPerCore_` 余数分配错会假达或永不达。
- **setScheduleMode 不独占**：MC2 类算子必须独占全核（`SetScheduleMode(1)`），不独占会网络挂死；独占下其他任务被阻塞吞吐降低，仅 MC2 类必须。
- **A5 reset 后 ctrl 寄存器复位须重设 SetCtrlSpr**：`tpipe_->Reset()` 后 ctrl 复位默认值，RMSNorm/量化中间 Mul/ReduceSum 数值溢出触发异常，须显式设饱和模式（`moe_distribute_combine_v2_a5_mte.h:595`），出口恢复防污染后续算子。
- **engram_fetch counter off-by-one**：NUM_SLOTS=4 环形流控 + counter 比较任一处 off-by-one 会触发假超时（5s watchdog assert），需逐握手点 trace counter 语义。

## debug 失效模式

### AC-016 MIX AIC/AIV coreIdx 跨核同步 hang（`mixed_aic_aiv_coreidx_crosscore_hang.md`）

本簇绝大部分 pure-AIV 不直接触发，但 `matmul_reduce_scatter_v2` A5 A2A（`KERNEL_TYPE_MIX_AIC_1_2`）、`grouped_mat_mul_all_reduce`（AIC↔AICPU CrossCore turn）命中。coreIdx 不能裸用 `GetBlockIdx`，须 `/GetSubBlockNum()`。tail 分支（tileCnt=0/tailCnt=0）若 CrossCore flag 不配对挂死。debug case：`fused_quant_mat_mul_gelu__mix_aic_aiv_collective_wait.md`（507014 集体等待超时）。

### AC-037 Scalar SetValue/GetValue 跨流水同步（`scalar_setvalue_cross_pipeline_sync.md`）

本簇高频命中。状态字、counter、SQE 字段经 scalar SetValue 写后 MTE3/DataCopy 消费前必须 `SyncFunc<S_MTE3>`；scalar GetValue 读 GM 状态前必须 `DataCacheCleanAndInvalid` + `SyncFunc<MTE2_S>`。命中点密集：
- `attention_to_ffn` `statusTensor_.SetValue`/`ffnStatusTensor_.SetValue`/`ffnFlagTensor_.GetValue`（h:408/413/434/546-547）+ `SyncFunc<S_MTE3>`（h:436/592）
- `distribute_barrier` GetValue 读 statusSumOutTensor/finishTensor/selfDataStatusTensor（h:195/199/336/345）+ 全套 SyncFunc<MTE2_V/V_S/S_V/V_MTE3/MTE3_S>（h:128-131/329/333/345/351/353/356）
- `engram_fetch_grad` ReadLocalCounter busy-poll + SetValue 写 statusBuf + EngramFetchGradSyncFunc
- `moe_distribute_combine_teardown` GetValue 读 expertIds/scales/indexCounts + gatherTmpTensor.SetValue(0,1)→GatherMask（需 S_V）
- `moe_distribute_combine_setup arch35` SetValue 写 GM 状态/SQE/piCi 后紧跟 MTE3/DataCopy（arch35.h:238/275-281/368 + SyncFunc<S_MTE3> arch35.h:282-285）

漏任一会 stale read → flag 慢一拍 / 首轮 FAIL 二轮 PASS / counter 读旧值致流控误判 timeout。负优化：凭感觉加 `PipeBarrier<PIPE_ALL>` 不替代精确 HardEvent。

### AC-005 GM→UB→GM 转发缺 fence（`gm_forward_fence_sparse_attention.md`）

`attention_to_ffn` `SendTokenToFFNByTokenIdx`（h:440）是典型 GM(x)→UB→GM(对端 window) 转发，`SyncFunc<HardEvent::MTE2_S/V_S/S_MTE3>` 显式补 fence 覆盖每段依赖。误删任一 SyncFunc 首拍错位/慢一拍。

### AC-012 multi_task pipeline drain（`multi_task_pipeline_drain.md`）

MTE3 异步写对端 window 期间复用 UB，下一 token 必须等 V_MTE3 完成才能复用 buf。`attention_to_ffn` Process 在 SendTokenToFFN 后插 `PipeBarrier<PIPE_ALL>`+`SyncAll<true>` 排空——改 `SyncAll<false>` 或移除会让多 token 间 MTE3 未读完 UB 被覆写 → 稀疏 mismatch。`moe_distribute_combine_v2` A3 token 循环每轮复用 tokenBuf_/rowTmpFloatBuf_/sumFloatBuf_，MTE3 回写 GM 是异步，误删 V_MTE3 SyncFunc → 多 token case 稀疏 mismatch。

### AC-008 DataCopyPad blockLen 32B 字节对齐截断（`datacopypad_blocklen_byte_alignment.md`）

本簇大量用 DataCopyPad+DataCopyExtParams 字节 blockLen 写 status(2*int32)/tokenInfoTable(int32)/scale(fp32/e8m0)，刻意规避整数除截断。负优化：把 status 写的 blockLen 当 32B 块数算（4/32=0）会写 0 字节；`CopyScalesToOut`（teardown arch35.h:313）的 `scaleOutBytes_` 按 quantMode 算（MX=Align2(Ceil32(H))*1B）必须与 dst 偏移严格一致。

### AC-038 FetchEventID 内层循环复用（`fetch_eventid_inner_loop_wrap.md`）

`SyncFunc<HardEvent>` 内部 FetchEventID+SetFlag+WaitFlag 在 K/token 内层循环反复调用会 event 池耗尽或状态污染 hang。`ffn_to_attention` SyncFunc<S_MTE3> 仅首 token 调（外提到循环外）正确规避；`moe_distribute_combine_v2 A2 fullmesh`（a2.h:348-371）在 expert/token 双层循环 SetFlag/WaitFlag<MTE3_MTE2> eventId^=1，循环末尾双 WaitFlag 是必须状态收尾，删即 hang。`engram_fetch_wait` Drain 分支B for 循环（arch35.h:88）长 numRanks（最多 1024）若 Hcomm::Drain 内部循环复用 event id 列为 untraced 风险点。

### AC-028 TBuf GM→UB 立即 V 消费缺 MTE2_V（`gm_to_ub_tbuf_mte2_v_event.md`）

`moe_distribute_combine_v2` A3/A5 MTE 各处 DataCopyPad(mask/scale/expertIds/gamma) 后紧跟 Vector(Cast/Mul/Add)，必须有 `SyncFunc<MTE2_V>`（v2.h:295/326/567/612；a5_mte.h:331/362/695）。`attention_to_ffn QuantProcess`（h:320）smoothScales DataCopyPad→Mul 已补 SyncFunc<MTE2_V>（h:335）。漏 → 小 K/tail case 精度失败。

### AC-011/AC-044 Cast roundmode / 双舍入

`moe_distribute_combine` int8 量化路径（QuantProcess h:419-422）Cast 链 float→half→int8 须双 CAST_RINT（fp32 预舍入过 half bridge）；整合输出 Cast(sumBufLocal,sumFloat,CAST_RINT)（h:676）bf16 输出必须 CAST_RINT 不能 CAST_NONE（否则垃圾值）。`moe_finalize_routing_v2_grad` CopyOutGradScales（base.h:430）CAST_RINT 正解。

### window / 状态区残留致跨调用串味（本簇特有）

状态区跨调用复用，靠 `dataState_` toggle + CleanStatus 防残留。误删 CleanStatus 或破坏 toggle（恒写 1）→ 第二次调用 WaitStatus 立即命中上一轮残留 flag，表现为“首轮对第二轮错”或偶发 stale。debug 须确认 `DataCacheCleanAndInvalid`（h:193/201/346）未被去掉。

### 507014 / collective wait timeout

`WaitDispatch` 轮询无超时上限，某卡 SetStatus 未写或 DataCacheClean 未做 → sumOfFlag 永不达标 → 全核 SyncAll<true> 卡死。debug 入口：`ascendc-debug-onboarding/build/debug/cases/timeout/fused_quant_mat_mul_gelu__mix_aic_aiv_collective_wait.md` + `quant_batch_matmul_v4_gb_dynamic_pergroup__coreidx_crosscore_hang.md`。先 PRINTF 打 statusTensor/sumOfFlag/minTarget/maxTarget，或 msprof 看是否停在 WaitDispatch。

### device_visible_validation_drift（tiling vs runtime winSize）

`CheckWindowSize`（check_winsize.h:27-39）比较 tilingWinSizeBytes vs realWinSizeBytes，不等时故意越界读 exceptionAddr[1] 触发 dump。debug：算子静默 hang 而非报错 → 看 exception dump。

## 硬件约束（ini 真值）

| SoC | arch | ai_core_cnt | vector_core_cnt | l1_size | ub_size | 跨 rank 写通路 | 来源 |
|-----|------|-------------|-----------------|---------|---------|---------------|------|
| Ascend910B1 | A2A3 (arch22) | 24 | 48 | 524288 | 196608 | peer-mem 直写（DataCopyPad 经 UB 写对端 window GM） | `AscendC_platform/Ascend910B1.ini` |
| Ascend910B2C (910_93) | A2A3 (arch22) | 24 | 48 | 524288 | 196608 | 同上（20 AIV 实际可用） | `AscendC_platform/Ascend910B2C.ini` |
| Ascend910B3 (9382) | A2A3 (arch22) | 24 | 48 | 524288 | 196608 | 同上 | `AscendC_platform/Ascend910_9382.ini` |
| Ascend310P3 | 310P (arch31) | 8 | 7 | 1048576 | 262144 | peer-mem（受限，MC2 多路径不支持） | `AscendC_platform/Ascend310P3.ini` |
| Ascend950DT_950x | A5 (arch35) | 8 | 16 | 524288 | 253952 | URMA：WQE+SQE doorbell / WriteWithNotifyNbi counter | `AscendC_platform/Ascend950DT_950x.ini` |

A5 关键架构特征（影响本簇形态选择）：
- `cube_vector_split`：A2A3=0（Cube/Vector 同核），A5 为 CV-paired（8 AIC + 16 AIV 分核）——但本簇绝大部分算子是 pure-AIV，不依赖 CV 配对，跨核同步仅在 setup/teardown WQE 组装与 Vector 计算之间。
- A5 不支持 TP 通信，固定 HalfAllToAllV；CCU 引擎（A5_CCU_ENGINE）专用通信核解耦 Vector。
- A5 砍掉 SDMA（commType=0）通路，仅 URMA（commType=2，protocol 强制 1）。

关键常量（源码 trace）：
- `WIN_STATE_OFFSET = 512 * 1024`（distribute_barrier.h:42，前后半区物理间距 512KB）
- `STATE_WIN_OFFSET = 900 * 1024`（distribute_barrier.h:43，flag 标记位偏移）
- `CYCLES_PER_US = 50`（distribute_barrier.h:44，超时 cycle↔us 换算）
- `READ_COMMIT_FIRST_THRESHOLD = 4` / `READ_COMMIT_THRESHOLD = 16`（engram_fetch_utils.h:30-31，URMA 单边读 commit 攒批阈值）
- `NUM_SLOTS = 4`（engram_fetch_grad counter 环形流控槽位数）
- `FLAG_OFFSET = 180MB` / `peer buffer 204MB`（all_gather_matmul_v2 aiv_mode.h:61，A2A3 flag 区在 peer-mem 内）
- `HCCL_BUFFSIZE` 默认 200MB（matmul_all_reduce window-in 判据）
- `STATE_COUNT_THRESHOLD = 512`（moeSendNum 状态区压缩阈值）
- `MAX_HANDLE = 63` / `MAX_HANDLE_WITH_SCALE1 = 64`（all_gather_matmul_v2 async handle 上限）

注：`moe_distribute_combine_setup`、`moe_distribute_dispatch_teardown`、`moe_finalize_routing_v2_grad without_scale` 三条 manifestations 的 trace_refs 在簇 JSON 中为空，其机制描述来自同族算子（teardown/setup 共用 base.h doorbell 与 dataState_ 翻转范式）推断，未 trace 到独立 file:line——列为 untraced，落地改动须先定位其专属 kernel 文件。A5 `Hcomm::Drain` 内部实现（在 adv_api/hcomm，闭源/未提供）亦为 untraced 风险点。
