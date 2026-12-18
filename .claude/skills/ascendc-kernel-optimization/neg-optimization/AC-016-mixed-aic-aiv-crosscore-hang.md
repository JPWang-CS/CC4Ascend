# mixed_aic_aiv_coreidx_crosscore_hang（AC-016）

V→C→V / 多阶段 Cube↔Vector 融合在一轮 task 内多次跨核交接，因业务 coreIdx 算错、CrossCore Set/Wait flag 不配对、或全局 soft `SyncAll` block 计数失配，导致一侧 Set 另一侧永远 Wait 不上 → kernel 挂死或 507014。

本篇是跨算子专篇，覆盖 GMM / Attention / MC2 / nn-matmul / mhc / posembedding / moe / omni-matmul 共 48 算子，与各算子类目录内同 pattern 条目同源、不重复。file:line 均取自 `_negopt_v2_AC-016.json` manifestations，未补编。

## pattern 本质（什么失效、为什么——硬件/算法根因）

### 硬件根因

MIX AIC/AIV（1C2V，`KERNEL_TYPE_MIX_AIC_1_2`）下一个物理 AI Core 内部固定 1 Cube + 2 Vector。`GetBlockIdx()` 在 1C2V 下返回的是**全局 block id**（AIC 与其 2 个 AIV 各占一个 block id），不是业务 task 的稳定 core id。若直接用：

```cpp
coreIdx_ = GetBlockIdx();            // 错：AIC 与 AIV 落到不同 block id
```

AIC 与 AIV 会算出不同 workspace offset、不同 flag slot、不同 task 分配——一侧 `CrossCoreSetFlag` 的是 slot X，另一侧 `CrossCoreWaitFlag` 等的是 slot Y，永不上钩。正确折算：

```cpp
coreIdx_ = GetBlockIdx() / GetSubBlockNum();   // AIC/AIV 收敛到同一业务核 id
// 或 AIV 侧 cubeBlockIdx >> 1（swiglu_quant_v2 ResplitController 风格）
// 或 if ASCEND_IS_AIV: blockIdx = blockIdx / GetTaskRation()（dual_level_quant_batch_matmul controller.h:52-55）
```

### CrossCore flag 配对根因

CrossCore flag 是 `(mode, flagId, pipeSrc, pipeDst)` 四元组。`mode 0x2` 是 **per-AICore（AIC↔AIV，core 内）作用域**，不是跨核 global——所以 AIC↔AIV 的 ring flag（如 `0x8`/`0x9`）本身**不是**跨 8 核死锁源。死锁发生在以下两种结构性失配：

1. **flag 不配对**：每个 active task / 每个 K group / 每个 tail 分支都必须严格 Set↔Wait 一一对应。tail 分支若让某些核跳过生产者 `SetFlag`，而消费者仍进 `WaitFlag`，消费者永等。
2. **mode 0x2 collective 语义**：AIC 侧一次 `SetFlag` 广播给同 core 的所有 AIV，AIC 侧 `WaitFlag` 要所有 AIV 都完成对应 `SetFlag` 才释放。即使只有 AIV0 做真实计算，AIV1 也不能直接退出整个协议——至少要参与队列初始化（`InitFreeSlots`）、acquire/release 中的 flag 通知。

### SyncAll 根因（更隐蔽的死锁源）

1C2V/MIX 真正的跨核死锁源往往是**全局 soft `SyncAll(..., usedCoreNum)` 的 block 计数**：实际 AIV block 数 = `usedCoreNum × GetSubBlockNum()`（×2）。

- 1 核时：block 计数对，barrier 早释放 → scatter 落到未同步的 out → 脏数据。
- 8 核时：物理 16 AIV vs `count=8` → SyncAll 永不满足 → 507014。
- 多阶段算子每阶段 `usedCoreNum` 来自不同 tiling 字段时（如 `rotary_position_embedding_grad` 的 rotaryX vs reduce），count 与 launch 不一致即 hang。

排查时务必把 **per-core ring flag**（mode 0x2）与 **global SyncAll**（soft barrier）分开，不要在 ring flag 上叠补丁；能用交换性 atomic 消掉 phase barrier 则从根上规避（见 AC-033）。

### 硬件后端适用性约束（已证伪项）

- arch2201（A2A3）的 `IBSet/IBWait` 在 AIC 侧**直接返回**（no-op），不能承担 AIC↔AIV handshake。timeout 变成"有数值输出"可能只是部分 MIX entry 启动，不能据此认定 IB 后端有效。
- 不能仅凭 object 中导入 `MatmulCrossCoreSync` / CrossCore 模板实例就推断当前配置执行了对应同步——必须查 CANN 源码编译期 position/config guard。已验证 CANN 9.0 GM/GM+CFG_MDL 路径中 A/B/Bias 都在 GM 时相关分支为空。

### resident-capacity 根因（hard all-role barrier）

若所有启动的 MIX role 最终都必须进一次 hard `SyncAll`，不能只查 flag 配平——还须保证 logical AIC group 数不超过目标可同时驻留的物理 Cube core 数。否则已驻留 group 全阻塞在 barrier，未调度的 group 拿不到 resident slot 到达同一 barrier → 稳定 hang。

### C↔AICPU 变体（MC2 通算融合）

部分 MC2 算子（如 `grouped_mat_mul_all_reduce`）用 `CrossCoreSetFlag<0x0,PIPE_FIX>` + `CrossCoreWaitFlag`（mode `0x0`）做 AIC↔AICPU 的 turn 握手，作用域与 mode 0x2 不同。计数配平逻辑相反：**不计算的核也必须发通知**（`grouped_mat_mul_all_reduce.h:134` 无 if 守卫，仅 MMCompute 被 coreIdx 守卫），改成"只有算的核才通知"会死锁。

## 跨算子命中点（全 manifestations，48 算子）

| 算子 | 类 | 命中分支 file:line | 失效模式 |
|---|---|---|---|
| grouped_matmul | gmm | antiquantPerformance 分支 `grouped_matmul_tiling.cpp:637`、A8W4 MSD/A8W4 NEW `grouped_matmul.cpp:399/401` | V→C→V 一轮内多次跨核交接，flag 配对错或 coreIdx 算错即挂死 |
| grouped_matmul_activation_quant | gmm | 1C2V MIX + CrossCore flag 协议 `kernel_mxquant.h:173-202`（NotifyCube:175 / WaitForVector:178-182 双 wait 含 +FLAG_ID_MAX / NotifyVector:184-188 双 set / End:195），mode=`SYNC_AIC_AIV_MODE=4` flag 4/6 | `End()` 仅 AIC 在 `isVecSetSyncCom_` 时 `WaitForVector`；若某 group `ProcessSingleGroup` 在 AIC 分支提前 return（`mxquant.h:318-319` GetTileIdx 失败 / `:324-326` singleShape<=0）而 AIV 仍进 epilogue，C2V/V2C 不配对→挂死；tail-split `UpdateTailTile` 在 AIV 不感知 AIC 的 `round_` 调整时仍可能错配 |
| grouped_matmul_finalize_routing | gmm | A2A3 A8W8/A8W4 整条 MIX 链，`KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2)` + `CrossCoreSetFlag/WaitFlag`（SYNC_AIV_TO_AIC/SYNC_AIC_TO_AIV）；coreIdx 在 Init 对 AIV 做 GetTaskRation 除法 `.h:172` | MIX 下 `GetBlockIdx()` 不是稳定业务 coreId，AIC 与 AIV 可能落到不同 workspace slot/flag task；`VectorAtomicProcess` 用 `SetAtomicAdd+DataCopyPad` per-row scatter，须保证 init 与 scatter 不竞争 |
| grouped_matmul_swiglu_quant_v2 | gmm | arch35 MxA8W4 与 MX 全量化/pertoken 路径（MIX_AIC_1_2）；`ResplitController.Process()` 已用 `cubeBlockIdx>>1`（AIV）折算 `:119-121`，VCV basic block 内 SetAicToAiv/SetAivToAic + WaitFlag 严格成对 | 改 AIC↔AIV flag 序列时须逐分支（tail/首 cvLoopIdx=0）核对 Set/Wait 配对，否则单 lane 漏 Set 导致 AIC 集体 `WaitFlag` 挂死 |
| quant_grouped_matmul_inplace_add | gmm | mix_online_dynamic（T-C）分支走 `GroupedMatmulAswtWithTailSplitScheduler` + MIX_AIC_1_2 | 历史 task `..._tc_perchannel`：valid-only AIV consumer patch（仅 subValidM>0 的 AIV acquire/release、仅 AIV0 InitFreeSlots）→ 300s timeout / cross-core barrier mismatch；恢复 1C2V all-AIV collective queue 规则后 basic 2/2 PASS |
| bsa_select_block_mask | attention | Process 主循环 V→C→V 协议；mode-2 CrossCore flag 配对 | MIX AIC/AIV coreIdx/counted flag；V2C/C2V flag 一一配对；hard all-role SyncAll resident capacity |
| compressor | attention | MIX_AIC_1_2 CrossCore handoff `compressor.cpp:51`；arch22 `compressor_kernel_perf.h:432-454` / arch35 `compressor_kernel.h:415-436` | MIX AIC/AIV 下 `GetBlockIdx()` 不是业务 core id，须 `aiCoreIdx=GetBlockIdx()/GetSubBlockNum()` |
| dense_lightning_indexer_grad_kl_loss | attention | MIX AIC/AIV 全程 | 1C2V coreIdx/subBlockIdx + SyncAll 栅栏失配 |
| dense_lightning_indexer_softmax_lse | attention | `KERNEL_TYPE_MIX_AIC_1_2` + `CrossCoreSet/WaitFlag` 全程 | 同上 coreIdx/flag 配对 |
| flash_attention_score_grad | attention | A5 regbase 全路径，大量 `SYNC_C4_TO_V3_FLAG` 等 `CrossCoreSet/WaitFlag` 配对 `kernel.h:57-121` | MIX AIC/AIV 下 `GetBlockIdx()` 不是稳定业务 core id，应 `GetBlockIdx()/GetSubBlockNum()`；CrossCore Set/Wait 须每 task/K group/tail 配对；mode 0x2 collective 语义下 inactive AIV 不能直接退出须参与 flag 协议；tail/无效行分支跳过 Set 导致另一侧 `WaitFlag` 永挂 |
| flash_attn | attention | MIX AIC/AIV CrossCore flag（FlashAttention, non-quant GQA, A5-only Regbase） | coreIdx 折算 + flag 配对 |
| fused_causal_conv1d | attention | BSH 模式 SyncAll-based deferred write ordering 变体 | deferred running-cache 写（post-SyncAll）+ APC prefix-fill 两次 SyncAll 屏障；跨 BS 核 batch 边界 / APC 同 slot read==write 致 hang 或脏数据 |
| fused_infer_attention_score | attention | MIX AIC/AIV 全模板 | coreIdx/flag 配对（antiquant V→C→V 典型命中） |
| incre_flash_attention | attention | IFA preload/allvec（C+V 分支） | allvec 整体绕过 Cube 时须确保无残留 CrossCore 期待 |
| kv_quant_sparse_flash_attention | attention | MIX_AIC_1_2 + `CrossCoreSetFlag/WaitFlag`，V_TEMPLATE 多次跨核握手 | flag 配对错 + tail/early-return 分支漏 Set |
| lightning_indexer | attention | MIX AIC/AIV 全程 | `GetBlockIdx()` 不是稳定业务 core id |
| lightning_indexer_v2 | attention | whole MIX AIC/AIV pipeline | 同上 |
| mixed_quant_sparse_flash_mla | attention | 及 MIX AIC/AIV 类 | coreIdx + flag 配对 |
| quant_compressor | attention | MIX_AIC_1_2 + CrossCore mode-2 `quant_compressor.cpp:39`；AIV 已按 `GetBlockIdx()/2` 折算 `kernel.h:120-124`；host 强制 `SetScheduleMode(BATCH_MODE)` `tiling.cpp:936`；末端 `CrossCoreWaitFlag` `kernel.h:462` 对 dbWorkspaceRatio 全 slot wait | mode 0x2 是 per-AICore（AIC↔AIV）作用域非跨核 global；改 blockDim/分核数时不维持 AIC-AIV 1:2 配对 + 全核启动会挂死；tail 分支（EMPTY_X/无效 batch）必须仍走 flag 协议否则消费者 WaitFlag 永等 |
| quant_lightning_indexer | attention | 全 arch MIX 路径 | 业务 coreIdx 须 `GetBlockIdx()/GetSubBlockNum()`；1C2V 下 AIV0/AIV1 都须参与 CrossCore flag（alloc/free 内逐 slot Set/Wait 全配对，tail/early-return 同数量）；`SyncAll(usedCoreNum)` 的 block 计数须匹配物理 AIV=`usedCoreNum*2` |
| sparse_flash_attention_grad | attention | arch22 MIX(1C2V) 与 arch35 MIX `kernel.cpp:124 KERNEL_TYPE_MIX_AIC_1_2` | MIX AIC/AIV coreIdx/sub-block 划分、CrossCore flag 配对与 SyncAll resident-capacity 失配致跨核 hang/507014 |
| sparse_flash_mla | attention | arch35 MIX_1_2（AIC cube + AIV vec CrossCore）与 arch22 cube/vector（sparse / shared-KV MLA / Flash-Attention-V2 family） | MIX AIC/AIV coreIdx/flag hang |
| sparse_lightning_indexer_grad_kl_loss | attention | 整个 kernel，MIX AIC/AIV + CrossCore flag + SyncAll | coreIdx + flag 配对 + SyncAll 栅栏 |
| sparse_lightning_indexer_kl_loss_grad | attention | MIX AIC/AIV，`base.h:625-628` 等大量 CrossCore flag；arch35 `kernel_base.h` 全程 CrossCore | MIX AIC/AIV coreIdx、counted flag 与同步后端适用性 |
| allto_all_all_gather_batch_mat_mul | mc2 | `KERNEL_TYPE_MIX_AIC_1_2` arch22/*.cpp:67 + 大量 `SyncAll<false>/<true>`（h:370/548/615...）+ HCCL collective；TransposeBefore/AfterBMM 用 `GetBlockIdx()` 分核 h:686/811/926 未做 /GetSubBlockNum() 归一 | 1C2V 业务 core id 应 `GetBlockIdx()/GetSubBlockNum()`；transpose 行切分与 HCCL handle 跨 sub-block 不配对 → timeout/507014/挂死；NonLocalCommunication h:470 `if(epRankSize!=2U)` InterHcclGroupSync 依赖 handleIdx-1 尾 allgather 跨轮次易漏；误改 SyncAll 数量或加 CrossCore flag 补丁会加剧 hang |
| allto_all_matmul | mc2 | arch35 pipeline `allto_all_matmul_pipeline.h:85-92`、mx pipeline `mx pipeline.h:94-99`；arch22 `allto_all_matmul.h AlltoAll:796` | 三段（Comm→Transpose/Quant→Matmul）重度 CrossCoreSet/WaitFlag + SyncAll + 1C2V；tail 分支（tileCnt=0 或 tailCnt=0 时跳过 ProcessTail）flag 不配对会挂死；coreIdx 不能裸用 GetBlockIdx 需 /GetSubBlockNum；SyncAll 需 batch_mode=1（910B `tiling_910b.cpp:1478` 强制 `SetScheduleMode(1)`） |
| attention_to_ffn | mc2 | `CheckFlagAndSetTableGM` h:431 `while ffnFlage==1` 自旋 + `SetFlagInAttn`/`SetFlagToFFN` 构成 attn↔ffn 跨 rank flag 协议；flag 地址 `winInfoTableOffset_` h:272 | pure-AIV vector kernel + Hccl window 跨 rank write；对端 FFN 算子未在收尾清 flag、或 flag 地址与对端不一致 → `aclrtSynchronizeStreamWithTimeout` 超时（aclnn doc 示例 :623 的 10s timeout）；debug 先 dump 对端 window flag 区确认协议配对，勿先怀疑精度 |
| batch_mat_mul_reduce_scatter_allto_all | mc2 | `KERNEL_TYPE_MIX_AIC_1_2` arch22/.cpp:56 1C2V；Process 内大量 `SyncAll<false>/<true>`（h:553/560/567/686/694/775；shard_zero.h:463/471/615/622/630/634/645/661/665） | 改 numBlocks/分核导致 AIV block 数（=usedCoreNum*GetSubBlockNum）与 SyncAll count 不一致会 507014/hang；debug 先核 `CalcTschBlockDim` tiling.cpp:770 与 SyncAll 配对，勿在 ring flag 上叠补丁 |
| distribute_barrier | mc2 | pure-AIV（`SetCommEngine=AIV_ENGINE` tiling.cpp:177）；`SyncAll<true>` h:382 + 多核窗口状态共享 | 不直接命中 MIX AIC/AIV；若改造成 AIC+AIV 融合（如 barrier+matmul），`GetBlockIdx()` 在 MIX 下不稳定问题复现 |
| distribute_barrier_extend | mc2 | Process 末尾 `SyncAll<true>` distribute_barrier.h:382 全核强屏障；`SetScheduleMode(1)` BATCH_MODE tiling.cpp:277 强制全核同启；`numBlocks=CalcTschBlockDim(aivNum,0,aivNum)` tiling.cpp:275 | host blockDim 与 kernel 内 aivId_/aivNum_（来自 TilingData.aivNum）不一致，或部分核早退（TimeOutTest 超时 assert :138 触发后其余核仍在 WaitStatus 轮询）→ SyncAll 永不满足 → 507014；debug 先核 blockDim==aivNum_、再查是否有核跳过 SyncAll、最后查超时阈值 |
| engraph_fetch_wait | mc2 | 当前纯 AIV（`KERNEL_TYPE_AIV_ONLY` + `ASCEND_IS_AIV`）；`globalChannelIdx` 由 `GetCoreAssignment` 推导 arch35.h:82/90，与生产端 engraph_fetch 共用同一 utils.h | 不直接触发；若将来融合 Cube（变 MIX）或 channelsPerRank>1 引入跨核 flag，core id 必须用 `GetBlockIdx()/GetSubBlockNum()`，Drain 通道映射不能错位；改动分核须 fetch/wait 同步改 |
| grouped_mat_mul_all_reduce | mc2 | `CrossCoreSetFlag<0x0,PIPE_FIX>`（HARD_SYNC_EVENT_ID=3）+ `CrossCoreWaitFlag(3)` rac_server.h:157-159/171-184 做 AIC↔AICPU turn 握手；Process `grouped_mat_mul_all_reduce.h:134` 无 if 守卫都进 TurnNotifyRun，仅 MMCompute 被 coreIdx 守卫 :130 | mode=0x0 非 0x2（per-AICore collective），作用域不同；tail/无效 group 分支（coreIdx >= splitM*numBlocksN）仍调 TurnNotifyRun 而 core0 在 TurnWait 轮询 rcvCnt，计数不配平→core0 永挂；改成"只有算的核才通知"会死锁（当前设计是维持计数配平） |
| inplace_matmul_all_reduce_add_rms_norm | mc2 | MIX AIC/AIV 1:2；`SetBlockDim=aicCoreNum` 且 `batch_mode=1` 父 tiling.cpp:174-178 满足 SyncAll；父 tiling.cpp:173 `aic*2>=numBlocksOfArn` 配平 | MIX AIC/AIV 下 `GetBlockIdx()` 非稳定业务 core id，需 `GetBlockIdx()/GetSubBlockNum()`；SyncAll 的 block 计数 = usedCoreNum*GetSubBlockNum()（1C2V 时 ×2），count 不匹配会 507014 timeout；改 tiling 的 numBlocks 不配平 `aic*2>=numBlocksOfArn` 会 hang |
| matmul_reduce_scatter_v2 | mc2 | A5 A2A path `KERNEL_TYPE_MIX_AIC_1_2` + `CrossCoreSetFlag/WaitFlag` SYNC_MODE2 PIPE_FIX/PIPE_S，a2a_vec_reduce_fp16_bf16.h:295-310 | `GetBlockIdx()` 非稳定业务 core id；AIC/AIV 可能 Set/Wait 不配对 flag → kernel hang 易误判为 accuracy-script 失败；修：coreIdx=`GetBlockIdx()/GetSubBlockNum()` |
| moe_distribute_combine_setup | mc2 | arch35 Phase1→Phase2 间 `SyncAll<true>` arch35.h:454 跨核 SQE 就位保证；arch22 SetStatus 与 Dispatch 共用 dataCmdInfoGM_ 偏移，arch22.h:397 `SyncAll<true>` 收尾 | 误用 `SyncAll<false>` 或漏掉，Phase2 敲 doorbell 时对端 SQ 未写完 → 硬件读空 WQE → 通信错乱/507014 超时 |
| moe_distribute_dispatch_teardown | mc2 | pure-AIV（无 AIC），Process 内 `SyncAll<true>` arch35.h:593 做全核 barrier；`GetBlockIdx()` 直接当 aivId_ arch35.h:181 | 若未来被包进 MIX AIC/AIV wrapper，`GetBlockIdx()/GetSubBlockNum()` 关系会变，SyncAll 计数=usedCoreNum*GetSubBlockNum() 可能永不满足（507014）；当前纯 AIV 下 `SyncAll<true>` 是 collective 语义安全；勿把 polling 超时当精度问题查——卡死先查 SyncAll 配平与 status flag |
| moe_init_routing | moe | kernel entry `KERNEL_TYPE_MIX_AIV_1_0` moe_init_routing.cpp:31；段间大量 SyncAll（one_core:138 / multi_core:223/259/275 / src_to_dst:181 / small:122） | 多核 sort 归并每轮 SyncAll（multi_core:259）；需确认 SyncAll 在 MIX_AIV_1_0 软同步下 block 计数正确，否则 soft-SyncAll 早释放/507014；coreNum==1 时 SyncAll 直接 return（sort_base.h:58-62 / src_to_dst:126-130）是正确短路 |
| dual_level_quant_batch_matmul | nn-matmul | 1C2V CV-fusion `KERNEL_TYPE_MIX_AIC_1_2` entry:45；CrossCore flag basic_block.h:148-156/181-184；controller.h:52-55 已正确折算（`if ASCEND_IS_AIV: blockIdx=blockIdx/GetTaskRation()`），双 lane flag AIV_TO_AIC_ID=2/AIC_TO_AIV_ID=3 + AIV_SYNC_FLAG_DIST=16 偏移避撞；controller.h:77/93 首/末 fence SetAivToAic/WaitAivToAic | tail/early-return（block.h:81 singleCoreM/N==0 continue）跳过 SetAivToAic 让对端 WaitFlag 永等；cvLoopIdx++ 必须每轮双 lane 同步递增 |
| rotate_quant | nn-matmul | arch22 1C2V，`CrossCoreSetFlag/WaitFlag` SYNC_C2V_0=0x1/SYNC_V2C_0=0x3 rotate_quant.h:243-256/365-389；MAX_REG_COUNT=15 周期约束 | AIC↔AIV 通过 workspace 交换，CrossCoreWaitFlag 不匹配或 flag 计数错 → watchdog kill/挂死；盲加 event flag 或漏 CrossCoreSetFlag 一侧 → 死等；stepLoop 与 MAX_REG_COUNT=15 周期错位 → flag 时序错 |
| transpose_quant_batch_mat_mul | nn-matmul | FP8 分支 MIX_AIC_1_2；asw_kernel_advanced.h:115-126 NotifyCube/WaitForVector/NotifyVector/WaitForCube 用 AIC_SYNC_AIV_MODE=4 + flag 6/8 + FLAG_ID_MAX=16 偏移；Init:181 已用 GetTaskRation 除法折算 coreIdx（正确） | Process :238-292 内某 round 的 AIC 分支（j>0 WaitForVector:270 / 末轮额外 WaitForVector:284）与 AIV 的 NotifyCube/WaitForCube 数量不配对即挂死；tail/round 边界所有分支 Set/Wait 同数量；mode 0x2 collective 下 inactive AIV 仍须参与 flag |
| weight_quant_batch_matmul_v2 | nn-matmul | arch22 全分支 `KERNEL_TYPE_MIX_AIC_1_2` cpp:145 + V→C→V 跨核交接；MSD/SplitK 用 SyncAll 时 910B 须 `SetScheduleMode(1)` msd.cpp:79 | coreIdx 必须用 `GetBlockIdx()/GetSubBlockNum()` 非裸 GetBlockIdx()；SetFlag/WaitFlag 在每个 active task/K group/tail 严格配对，tail 分支不能让某些 core 跳过 SetFlag 而消费者仍 WaitFlag；不凭 object 有 MatmulCrossCoreSync 符号就猜 flag 冲突（已撤回，pattern 内 2026-07-17 纠正），必须查 CANN 源码编译期 guard |
| mhc_post_backward | mhc | arch35 `KERNEL_TYPE_MIX_AIC_1_2` mhc_post_backward_apt.cpp:31，但 AIC 与 AIV 写完全独立 GM 输出（gradHResGm vs gradHOutGm/gradXGm/gradHPostGm），共享输入（gradOutputGm/xGm）只读 | **不踩 AC-016**：无 CrossCore Set/Wait flag、无 SyncAll，Process kernel.h:224-258 两侧各自 for 循环独立；若未来改造让 AIC 写的 grad_h_res 被 AIV 消费（或反之），必须引入 CrossCore 握手并核对 `GetBlockIdx()/GetSubBlockNum()` 折算，否则 507014 挂死 |
| mhc_pre_sinkhorn | mhc | `KERNEL_TYPE_MIX_AIC_1_2` mhc_pre_sinkhorn.cpp:32；arch22 SYNC_MODE2 flag 8/9；arch35 SYNC_MODE4 flag 8/9 + 10/11 + flag+16 pingpong；AIV `blockIdx/2` 折算 m_split_core_arch35.h:82-83 / m_k_split :91；arch22 Stage1 `CrossCoreSetFlag` 无条件 loop top :97-98 后接 per-task WaitFlag | 4-flag 协议（tiling_arch35 用 flag+FLAG_ID_MAX=16 pingpong）易错：AIC set flag k 而 AIV wait flag k+16（或反之）on tail round 即 hang；arch22 Stage1 tail task 跳过内层 block 打破 Set/Wait 配对；现象 kernel hang / watchdog kill / 无 exception |
| mhc_pre_sinkhorn_backward | mhc | 全程 `KERNEL_TYPE_MIX_AIC_1_2`；arch22 mhc_pre_grad_kernel.h:1030/1090，arch35 one_stage.h:460/495；deterministic 路用 AIV_AIC_MODE=0x2 + PIPE_MTE3_FLAG=0x5/PIPE_FIX_FLAG=0x6 两阶段交接 | V 侧算完 gradH2/gradXFromHin 落 WS 后 `CrossCoreSetFlag<0x2,PIPE_MTE3>`，AIC `CrossCoreWaitFlag<0x2>` 才进 mm1/mm2，AIC 写完 gradXFromMatmul 再 `CrossCoreSetFlag<0x2,PIPE_FIX>` 通知 V；flag tag（0x2/0x5/0x6）与 pipe 类型必须 AIC/AIV 两侧精确匹配，`ping=(ping+1)%10` 用 10 槽循环防 flag 复用污染；Reset 后 flag 状态必须闭合；hang 先查 CrossCoreSet/Wait tag 是否对称、ping 是否被跨 task 误重置 |
| qkv_rms_norm_rope_cache_with_k_scale | posembedding | `KERNEL_TYPE_MIX_AIC_1_2` + 4 路 CrossCoreSet/WaitFlag（A_ready/A_consumed/C_ready/C_consumed basic_block.h:183-229）；V→C→V 多次跨核交接（rope UB→L1 给 AIC，AIC Fixpipe→UB 给 AIV 后处理）；PrepareBeforeLoop 预热 set 初始 credit basic_block.h:48-50（AIC 设 2 个 AConsumed）/53-55（AIV 设 1 个 CConsumed） | tokenTile/coreGroupNum/credit 数量（QKV_K_SCALE_C_OUTPUT_BUFFER_CREDITS=1, AIV_OUTPUT_BUFFER_USES_PER_TILE=2 basic_block.h:231-232）配错或 flag 偏移（offset 16 区分 AIV0/AIV1）漏一处 → cross-core 挂死；预热 credit 须对齐 pipeline 启动 |
| rotary_position_embedding_grad | posembedding | arch35 regbase kernel rotary_position_embedding_grad_apt.cpp；apt.cpp:45 `g_coreType==AIC` 直接 return（KERNEL_TYPE_MIX_AIV_1_0，apt.cpp 隐含 MIX）；apt.cpp:98 DcosFlag 段内 `SyncAll()`；`SetScheduleMode(1)` base.cpp:657 全核同启 | dCosFlag=1 且 usedCoreNum（rotaryX 阶段）与 reduce 阶段核数不一致，或全核同启下 SyncAll 的 block 计数与实际启动 AIV block 不匹配（×GetSubBlockNum()）会 507014/timeout；各阶段 usedCoreNum 来自不同 tiling 字段（rotaryXParams.usedCoreNum vs reduceTiling），调试须核三者一致；业务 core id 用 `GetBlockIdx()/GetSubBlockNum()`；不得让某些核跳过 SyncAll |
| ai_infra_matmul | omni-matmul | CvpBase 分支（MIXND2NZ_TRUE_PARALLEL）`cvp_base_kernel.h CrossCoreWaitFlag(V_NOTIFY_C)` + 所有 MIX AIC_1_2 模板；base_tiling.cpp:2051-2058 注释明示 MIXND2NZ==V_HEAD_ND2NZ 与 SPLITCOREMODE!=BASE 含核间同步需 ScheduleMode=1 | host 恒 `SetScheduleMode(0)` base_tiling.cpp:2059（因 host 不产 V_HEAD_ND2NZ/非 BASE SPLIT，故安全）；若误触 split-K 或 V_HEAD_ND2NZ 而忘改 ScheduleMode 即挂死 |
| ai_infra_sparse_flash_attention_pioneer | omni-attention | `KERNEL_TYPE_MIX_AIC_1_2` kernel.cpp:174 1C2V；arch32 全程 CrossCoreSet/WaitFlag mode2（SFA_SYNC_MODE2=2 common.h:129），V_TEMPLATE 4×flag 头尾配对 kernel_mla.h:1277-1280/1344-1348；FD 二阶段 `SyncAll` kernel_mla.h arch35:642 受 resident capacity（8 核）约束 | `GetBlockIdx()` ≠ 业务 core id，需 /GetSubBlockNum()；V2C/C2V flag 每个 K group/tail 严格配对；mode-2 是 per-AICore 非 global；SyncAll block 计数 = usedCoreNum×GetSubBlockNum()×2；误判 core id 或 flag 漏配会 507014 timeout |

覆盖：5 gmm + 19 attention + 13 mc2（含 moe distribute 二件套）+ 4 nn-matmul + 3 mhc + 2 posembedding + 1 moe + 2 omni = 49 manifestations / 48 算子（bsa_select_block_mask 双 pattern 合并为一行）。file:line 均取自 `_negopt_v2_AC-016.json` manifestations，未补编。

## 判据/信号（怎么识别——错误码/现象/精度特征）

- **错误码 507014**：典型 SyncAll block 计数失配（多核 AIV block 数 vs count 不等）。NPU 侧报 AIV 超时 / cross-core barrier mismatch。
- **现象：accuracy 运行阶段长时间无输出 / 被 watchdog kill（300s timeout）**。build 已完成、Python 入口能 import、卡在 kernel 实际执行。
- **无明确 Python exception**，表现像 kernel 挂死。上一阶段 agent 易误判为"精度脚本坏了"或"模型无法构造"，实际是 kernel 内跨核等待无法完成。
- **变"有数值输出"≠修复**：arch2201 上部分 MIX entry 启动也能让 timeout 暂时变成数值输出，但 IB 后端 no-op。须确认完整 MIX entry 都已启动 + basic accuracy 稳定返回。
- **MC2 / 通算融合变体信号**：`aclrtSynchronizeStreamWithTimeout` 超时（典型 10s）；卡死在 `while flag==1` 自旋（attention_to_ffn）；polling window status 永不就位（moe_distribute_dispatch_teardown）；不要把 polling 超时当精度问题查。
- **范围排除**：卡在 build / Python import 的不是本 pattern 第一嫌疑；纯 AIC / 纯 AIV 无 CrossCore flag 的不适用（如 distribute_barrier / engraph_fetch_wait 当前纯 AIV 不直接触发）；某些 case 精度失败但命令能返回的先按精度 pattern 处理。

## 规避（怎么写 kernel 不踩——正向建议）

### coreIdx 折算

1. MIX kernel 的业务 core id 一律折算，不裸用 `GetBlockIdx()`：

   ```cpp
   coreIdx_ = GetBlockIdx() / GetSubBlockNum();           // AIC/AIV 收敛到同一业务核
   // 或 AIV 侧 cubeBlockIdx >> 1（swiglu_quant_v2 ResplitController:119-121）
   // 或 if ASCEND_IS_AIV: blockIdx = blockIdx / GetTaskRation()（dual_level_quant_batch_matmul controller.h:52-55）
   ```
2. workspace 按 `coreIdx_` 分区，AIC 与 AIV 用**同一** `wsBase = workspace + coreIdx_ * WS_PER_CORE`。

### flag 协议

3. 每个 V→C→V 阶段建明确闭环协议，逐 tile 走完整一轮：

   ```
   AIV:  生产 A/B/scale workspace → 必要 barrier（覆盖 MTE3 可见性）→ SetFlag(V2C)
   AIC:  WaitFlag(V2C) → MMAD 写 partial → SetFlag(C2V)
   AIV:  WaitFlag(C2V) → dequant/writeback
   ```
4. 每个 K group 都走完整协议，不要只在首尾组执行部分 flag；批量 drain 时用经验阈值（如 `VC_SYNC_MAX_TIMES=14`，swiglu_quant_v2 `spilit_fusion.h:32`）防 flag 队列累积阻塞，不要随意调小。
5. 两方向 flag id 分离池：`AIC→AIV` 与 `AIV→AIC` 用不同 base id（如 4 / 6），再以 `+FLAG_ID_MAX(16)` 偏移让"等上轮"与"等本轮"不撞（`kernel_gmm_activation_mxquant.h:54-56`）。two-slot C2V handoff 用四个独立 mode-2 flag：READY slot0/1 与 FREE slot0/1 不复用 ID，READY 用 `PIPE_FIX`、FREE 用 `PIPE_MTE2`。

### tail / early-return / inactive lane

6. 所有分支（tail / 首轮 cvLoopIdx=0 / 无效 batch / EMPTY_X / 无效行 / singleCoreM/N==0 continue）执行**相同数量**的 `SetFlag/WaitFlag`。tail 分支跳过生产者 Set 而消费者仍 Wait 是经典死锁。
7. mode 0x2 collective 语义下，只有 AIV0 做真实计算时 AIV1 仍须参与 `InitFreeSlots` / `ConsumerAcquire` / `ConsumerRelease` 队列信号——不可按 valid-only 裁剪参与核（`quant_grouped_matmul_inplace_add_tc_perchannel` 历史 300s timeout 即此）。
8. AIC/AIV 共用 `GetTileIdx` 时，AIC 提前 return 路径须在 AIV 同步对应 early-return（activation_quant `mxquant.h:318-319/324-326`）。
9. **C↔AICPU turn 协议反向**（grouped_mat_mul_all_reduce）：不计算的核也必须发通知（`:134` 无 if 守卫）维持计数配平，改成"只有算的核才通知"会死锁。

### SyncAll 计数与 resident capacity

10. 全局 soft `SyncAll(..., usedCoreNum)` 的 block 计数须覆盖 `usedCoreNum × GetSubBlockNum()`（1C2V 下 ×2）。多阶段算子各阶段 usedCoreNum 来自不同 tiling 字段时须核三者一致（rotary_position_embedding_grad）。
11. hard all-role barrier 场景下，active AIC group 数不得超过该 profile 的物理 Cube resident 容量。用 `activeAic=physicalCubeCores` 与 `+1` 的 `slotDepth=1` 控制核对；host launch 与 device tiling 必须用同一 target cap（不能把某 SoC core 数写成跨架构通用常量）。host 强制 `SetScheduleMode(BATCH_MODE)`（`quant_compressor tiling.cpp:936` / `inplace_matmul_all_reduce 父 tiling.cpp:174`）保证全核同时启动避免 SyncAll 卡死。
12. 能用交换性 atomic 消掉 phase barrier 则从根上规避（见 AC-033）。

### 后端适用性

13. arch2201 上不得用 AIC 侧 `IBSet/IBWait` 实现 AIC↔AIV handshake（AIC 侧 no-op）。
14. generated MIX wrapper 若要求 system workspace，host 分配完整 `system prefix + user suffix`（如 `16 MiB + user bytes`），kernel 接收已偏移 user pointer 时不得二次偏移。
15. 不凭导入符号推断 Matmul flag 冲突，查 CANN 源码编译期 guard。

### MC2 / 通算融合特化

16. HCCL window flag 协议（attention_to_ffn）：对端收尾清 flag、flag 地址 `winInfoTableOffset_` 与对端一致，否则 `aclrtSynchronizeStreamWithTimeout` 超时。
17. SQE/WQE 跨核就位（moe_distribute_combine_setup）：Phase1→Phase2 间须 `SyncAll<true>`，误用 `SyncAll<false>` 或漏掉会硬件读空 WQE → 通信错乱/507014。
18. 纯 AIV 通算算子（distribute_barrier / engraph_fetch_wait / moe_distribute_dispatch_teardown）当前不直接命中，但被包进 MIX wrapper 后 `GetBlockIdx()/GetSubBlockNum()` 关系会变，须预留折算合同。

### debug 顺序

19. 卡死定位顺序：先确认卡死阶段（build / import / Python 构造 / accuracy / profiler，只有 accuracy kernel 运行阶段才优先套本 pattern）→ coreIdx 折算 → workspace 分区 → V2C/C2V flag id 配对 → 各分支 flag 数量 → pipe 类型与数据路径（AIV 写 GM 后通知 AIC 消费不可缺覆盖 MTE3 可见性的 barrier）→ CANN 源码实际条件分支 → 替代同步后端核架构 → system/user workspace 分层 → hard barrier resident-capacity 控制核对 →（MC2）window flag / SQE 就位 / SyncAll 配平。
20. 修复后先跑 basic accuracy 确认完整 MIX 命令稳定返回，再处理精度误差；返回 FAIL 只证明 hang 已解除，不代表数值正确。

## 关联技巧互引

- **techniques/X02-cube-vector-crosscore-handshake.md**：本 pattern 的正向技巧正源。1C2V 核配比、CrossCore flag 四元组、ping-pong 双槽 + mod 翻转、`FLAG_ID_MAX` 偏移避免撞号、`VC_SYNC_MAX_TIMES=14` 批量 drain。改 AIC↔AIV flag 序列前必读。
- **techniques/X09-atomic-scatter-add-inplace.md**：finalize-routing / sparse_grad 类 scatter-add 路径常与 AC-016 共发——scatter-add prologue 初始化 + SyncAll 的 block 计数失配即触发本 pattern。
- **techniques/X10-deterministic-path-isolation-per-core-private-slot-two-stage-reduction.md**：确定性路径用 per-core private slot + 两段式归约，从根上消掉 phase barrier，规避 AC-016 的 SyncAll 死锁源（mhc_pre_sinkhorn_backward deterministic 路同源）。
- **techniques/X21-multi-slot-task-level-pingpong-runinfos-rolling.md**：多槽 task 级 ping-pong，flag id 复用/漏配对的正面范式。
- **techniques/X29-hccl-window-rdma-cross-rank-flag.md**：MC2 attention_to_ffn 等 HCCL window 跨 rank flag 协议的正向范式，`winInfoTableOffset_` 地址合同与对端清 flag 收尾。
- **techniques/X30-mc2-arn-fusion.md**：MC2 通算融合（allto_all_matmul / batch_mat_mul_reduce_scatter_allto_all / inplace_matmul_all_reduce）三段流水 + SyncAll + batch_mode 的正向结构。
- **AC-001 workspace_per_core_allocation**：workspace 按业务 core id 分区是 AC-016 的前置合同，coreIdx 折算错则 workspace 分区必错。
- **AC-017 vcv_workspace_datacopy_handoff**：V↔C 跨阶段 workspace 交接避免标量 GM SetValue/GetValue，与本 pattern 同源（V→C→V 多阶段）。
- **AC-012 multi_task_pipeline_drain**：MTE3 异步写回期复用 UB/TBuf 的反向依赖，常与 CrossCore flag 配对问题叠加。
- **AC-005 gm_forward_fence_sparse_attention**：GM→UB→GM 连续搬运间缺 fence，与 AC-016 在 sparse_attention_grad 类共发。
- **AC-035 atomic_scatter_add_datacopypad** / **AC-033 ops_guided_finalize_routing_atomic_scatter**：finalize-routing scatter 路径，确定性 second finalize 与本 pattern SyncAll 死锁源的取舍边界。
