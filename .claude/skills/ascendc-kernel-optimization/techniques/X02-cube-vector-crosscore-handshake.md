# Cube↔Vector 跨核握手同步 (1C2V / MIX_AIC_1_2 / cross-core handshake)（X02）

## 本质：硬件为什么需要 + 数学/算法原理 + 为什么有效（深挖）

### 硬件为什么需要

A2A3 / A5 的一个 AI Core 物理上固定为 **1 Cube (AIC) + 2 Vector (AIV)** 的配比（Cube:Vector=1:2，即 `MIX_AIC_1_2` 核型）。Cube 核只跑 MMAD（矩阵乘 + Fixpipe 出 L0C→L1/UB/GM），Vector 核跑 softmax / cast / reduce / 量化反量化 / scatter / RMSNorm / RoPE。两类核**不共享寄存器与流水**，唯一交接通道是 GM（或经 GM 中转的 UB workspace）。因此任何"先乘再软最大再乘"的两段式算子（attention 的 QK→softmax→PV），或 V→C→V 三段式算子（量化 GMM 的反量化→matmul→量化），都必然出现数据跨核流动。

数据流动本身异步：Cube 写完 GM 后，Vector 必须等到"写已落盘"才能读，否则读到未定义值。硬件不自动保证这点——需要 kernel 显式 `CrossCoreSetFlag` / `CrossCoreWaitFlag` 建立跨核 happens-before。一个 flag 是 (mode, flagId, pipeSrc, pipeDst) 四元组：mode=0x0 per-AICore 单向，mode=0x2 per-AICore 集合（per-AICore 域内 1C2V），flag id 数量有限且配对严格——`SetFlag` 必须有对侧的 `WaitFlag` 一一对应，否则 Set 侧队列满阻塞 / Wait 侧永远等不到 → hang（典型表现 NPU 报 507014）。

### 数学/算法原理

producer-consumer 模型，每轮 tile 流转走完整闭环：

```
Cube:   Compute(L0A@L0B→L0C) → Fixpipe(L0C→UB/GM) → SetFlag(C2V) → ... → WaitFlag(V2C) → 下一轮
Vector:                         WaitFlag(C2V) → Consume(softmax/cast/quant) → SetFlag(V2C)
```

为让 Cube 与 Vector 时间重叠（Cube 算第 k+1 块时 Vector 处理第 k 块），workspace 用 **ping-pong 双/三槽**（`loop%2` / `runInfo[taskId%3]`），flag id 用 **mod 翻转**（`taskIdMod2`/`cvLoopIdx`）让相邻两轮不抢同一 slot，否则第 k+1 轮 SetFlag 会覆盖第 k 轮尚未被 Wait 的 flag。多 AIV 共享一 AIC 时（1C2V），flag id 再加 `+FLAG_ID_MAX(16)` 或 `+AIV_SYNC_FLAG_DIST(16)` 偏移让"等 AIV0 上轮 / AIV1 上轮 / AIV0 本轮 / AIV1 本轮"四个语义不撞号（qkv_rms_norm_rope_cache_with_k_scale basic_block.h:190-193）。

### 为什么有效

1. **隐藏 GM 往返延迟**：Cube 的 MMAD 与 Vector 的 softmax 在不同核上物理并行，握手只付出 flag 指令开销（远小于 GM 读写）。
2. **双/三 slot 解阻塞**：单 slot 下 Cube 必须 Wait 完 Vector 才能进下一轮，Cube 大段时间空转；双槽让 Cube 提前一轮填下一槽，三槽（mixed_quant_sparse_flash_mla `PRELOAD_NUM=2`、dense_lightning_indexer_grad_kl_loss `runInfos[3]`）让 Cube(N)/Vec1(N-1)/Vec2(N-2) 三段流水交错。
3. **FLAG_ID_MAX 偏移避撞**：Cube→Vector 与 Vector→Cube 两个方向若共用 flag id 池会互相覆盖，故用 `AIC_SYNC_AIV_FLAG` / `AIV_SYNC_AIC_FLAG` 分离方向，再以 `+FLAG_ID_MAX(16)` 偏移让"等 vector 上轮"与"等 vector 本轮"不撞（grouped_matmul_activation_quant mxquant.h flag 4/6）。
4. **C0 预执行续算**：mhc_pre_backward ProcessC0C1Pipeline（kernel.h:936-959）让 C0 在 C1 算 phi_grad 时已开算下一块，workspace 双缓冲 `GetXRsGradOffset(coreId*2+buffId)` 保证不冲突。

## 跨算子呈现

| 算子 | 类 | arch | 呈现/变体 | 触发条件 | file:line |
|---|---|---|---|---|---|
| grouped_matmul_activation_quant | gmm | A2A3/A5 | MIX AIC_1_2 跨核 flag 配对（NotifyCube/WaitForVector/NotifyVector/WaitForCube，flag 4/6 + FLAG_ID_MAX=16 偏移） | 1C2V 配置硬约束 | mxquant.h:173-202 |
| grouped_matmul_swiglu_quant_v2 | gmm | A2A3/A5 | VC_SYNC_MAX_TIMES=14 批量 wait 防 CrossCore flag 队列累积阻塞 | A8W8 fusion key=3 | spilit_fusion.h:32 |
| quant_grouped_matmul_inplace_add | gmm | A2A3/A5 | dequant 融进 cube fixpipe（随路反量化，单 AIC-only kernel 无 CrossCore flag） | T-T 量化（scale2=(g) 或 (g,1)，HIFLOAT8），IsCapable=true 选 priority 0 | 未 trace（manifestations 无 file:line；IsCapable 在 host 选 priority 0） |
| quant_grouped_matmul_inplace_add | gmm | A2A3/A5 | MIX 1C2V V→C→V 动态反量化（BlockEpilogueDequant，perchannel scale2 按列乘） | T-C 量化（scale2=(g,N)）或 mix 路径，AIC:AIV=1:2 | 未 trace（manifestations 无 file:line） |
| chunk_gated_delta_rule | attention (chunked linear-attention / gated delta rule) | A2A3 | AIC:AIV=1:2 配对 + CrossCore 6 组同步原语（stage1 六段 0x9/0x8/0x7/0x6/0x5/0xA） | 总是（stage1+stage2+stage3 全程） | stage1.h:300-399（已 trace：363 WaitFlag 0x8 / 371 SetFlag 0x7 / 381 SetFlag 0x6 / 391 SetFlag 0x5 / 399 WaitFlag 0xA） |
| compressor | attention | A2A3/A5 | workspace 双缓冲 ping-pong 跨核交接（per-slot SYNC_C1_V1_FLAG+dbIdx） | vector 段全程 DB，host dbWorkspaceRatio=2 | 未 trace（manifestations 无 file:line；arch22 compressor_kernel_perf.h / arch35 compressor_kernel.h） |
| dense_lightning_indexer_grad_kl_loss | attention | A2A3/A5 | 三槽 runInfos[3] task 级乒乓 + CrossCore flag 双 slot（taskIdMod2） | 一轮内 AIC 产 P/SY → AIV 消费 → AIV 产 reluGrad → AIC 消费 两段跨核交接 | base.h:628-630 / 632-695 / common.h:29-33 |
| dense_lightning_indexer_kl_loss_grad | attention | A2A3/A5 | CV 三缓冲乒乓 + 跨核 flag 双向握手 | 常态（默认非确定性） | 未 trace（manifestations 无 file:line；MODE_NUM_3 与 flag[3] 须一致） |
| dense_lightning_indexer_softmax_lse | attention | A2A3/A5 | MIX 1C2V 跨核握手 + workspace loop%2 双缓冲（PIPE_FIX SetFlag syncC1V1 / PIPE_MTE3 反向 syncV1C1） | 1C2V，AIV_RATIO=2 | _lse.h:511-523 |
| dense_lightning_indexer_softmax_lse | attention | A2A3/A5 | 1 AIC 配 2 AIV 的 S1 切分（blockId%2）+ group 分批累加（groupInner=16，gSize>16 分批降 UB 峰值） | S1 base 块内 | half.h:184 |
| flash_attention_score | attention | A2A3 | MIX_AIC_1_2 核型（AIC:AIV=1:2，匹配算力配比） | A2A3 kernel 默认 | flash_attention_score.cpp:379（KERNEL_TASK_TYPE_DEFAULT MIX_AIC_1_2） |
| flash_attn | attention (non-quant GQA, A5-only Regbase) | A5 | FlashDecode S2 切核 + 跨核 reduce | MIX AIC/AIV 1C2V，恒启用（flashDecodeFlag_=true） | 未 trace（manifestations 无 file:line；arch35 tiling:129） |
| kv_quant_sparse_flash_attention | attention | A2A3/A5 | Cube+Vector 双核融合（1C:2V，bmm1/bmm2 跑 Cube，dequant/softmax/merge_kv/gather 跑 Vector） | 常态（V_TEMPLATE，tiling:285 恒设） | 未 trace（manifestations 无 file:line；kernel cpp:120 KERNEL_TYPE_MIX_AIC_1_2） |
| lightning_indexer | attention | A2A3 | MIX 1C2V 双 AIV 切 S1（cube 单块输出翻倍利用 2 vector 核并行 scale+reduce+TopK） | arch22 两 AIV/单 AIC 配对 | 未 trace（manifestations 无 file:line；依赖 ldS1Offset） |
| mixed_quant_sparse_flash_mla | attention | A2A3/A5 | 三任务三缓冲软流水（PRELOAD_NUM=2，IterateBmm1(T)/ProcessVec1(T-1)/ProcessVec2(T-2) 交错） | 所有 shape，S2=128 稳态块 | csa_kernel.h:474 / 539-579 |
| mixed_quant_sparse_flash_mla | attention | A2A3/A5 | SPLIT_G（gSize>64）vec0→cube KV 经 GM 中转（v0ResGm 三倍缓冲 + CrossCore flag 15） | gSize>64 单 L1 不够驻留多 G 反量化 KV（IS_SPLIT_G=true） | csa_block_cube.h:250-259 / csa_block_vector.h:857-862 / tiling.cpp:649-657 |
| mla_prolog | attention | A2A3/A5 | CV 1:2 流水掩盖（mmCq→CV:RmsNormCq→mmQcQr DAG，CrossCore flag 串联） | 量化全量/半量场景（INT8&N>=8 或 FP8/HIF8） | mla_prolog_tiling.cpp:443-450（已 trace）/ split_n.h:855-869（未 trace 至 ops-transformer_AI） |
| quant_compressor | attention | A2A3/A5 | CrossCore mode-2 双向 flag（SYNC_C1_V1_FLAG + SYNC_V1_C1_FLAG）+ dbWorkspaceRatio 双缓冲握手 | AIC↔AIV 经 workspace 交换 mm1 中间结果（每轮） | 未 trace（manifestations 无 file:line） |
| quant_flash_attn | attention | A2A3/A5 | CV 1:2 配对 + Cube/Vector 跨核流水（cube bmm1/bmm2，vector softmax/mask/写回） | MIX AIC/AIV 1:2 | quant_flash_attn.cpp:120（KERNEL_TASK_TYPE_DEFAULT MIX_AIC_1_2） |
| quant_lightning_indexer | attention | A5 | CV 1C2V pingpong 双 slot + CrossCore mode4 flag（loop%2 掩盖 C→V UB handoff） | Vec1 arch35（950 同核 1C2V） | 未 trace（manifestations 无 file:line） |
| quant_lightning_indexer_v2 | attention | A2A3/A5 | Cube+Vector 多核流水（Cube QK matmul+fixpipe，Vector weight×scale+TopK，loop 双 buffer 乒乓） | 始终（基础流水） | 未 trace（manifestations 无 file:line） |
| quant_lightning_indexer_v2 | attention | A2A3 | Vec0→Cube 反向同步（Vec0 先算 weight×qscale 写 GM，Cube wait 后做 W@S） | arch22 始终（需 Vec0 先产 weight*scale 落 GM 供 Cube MM2 读） | 未 trace（manifestations 无 file:line） |
| quant_sparse_flash_mla | attention | A2A3/A5 | Cube-Vector 双核融合（MIX_AIC_1_2，AIC bmm1/bmm2，AIV softmax+quant+gather；L1P 跨核 forward + bmm1Res UB both-direction sync 四拍流水） | KERNEL_TYPE_MIX_AIC_1_2 | csa_kernel.h:505-510 |
| sparse_flash_attention | attention | A2A3/A5 | AIC:AIV=1:2 混合核绑定（1 cube 配 2 vec，vec 侧 subBlockIdx 把 M 维再切半并行 Vec1/Vec2） | 全 arch，KERNEL_TYPE_MIX_AIC_1_2，CalcBlockDim aiv=2*aic | sparse_flash_attention.cpp:78 |
| sparse_flash_attention_grad | attention | A2A3/A5 | CrossCoreFlag 精细配对协议（V2C/C2V 双 slot） | 多 task 且 CV 交接频繁 | 未 trace（manifestations 无 file:line） |
| sparse_flash_mla_grad | attention | A5/A2A3 | Cube/Vec 双核 ping-pong + 跨核 flag（CUBE_WAIT_VEC_PING/PONG、VEC_WAIT_CUBE_PING/PONG、POST_WAIT_CUBE）；A2A3 cube12→vec→cube345 两段，A5 ProcessPreload→ProcessNotFirst 三段 runInfos[3] | always A2A3 | 未 trace（manifestations 无 file:line） |
| sparse_lightning_indexer_grad_kl_loss | attention | A5 | A5 CrossCore flag 分槽（SYNC_MM2_TO_V1 / SYNC_C3_TO_V7 / SYNC_GATHER_TO_MM12 各占独立 id）+ 双 buffer slot taskIdMod2 | MIX task 内 cube→vec 多次交接 | 未 trace（manifestations 无 file:line） |
| sparse_lightning_indexer_kl_loss_grad | attention | A2A3 | 三阶段（V0/C1-V1/C2-V2）软流水 + 3 槽 runInfos 循环缓冲（V0(N) / C1V1(N-1) / C2V2(N-2) 重叠掩盖 GM 访存） | A2A3 路径全程（1C2V MIX） | base.h:615-616 |
| allto_allv_quant_grouped_mat_mul | MC2 (AlltoAllv + Permute + Quant GMM，含共享专家 MatMul) | A2A3/A5 | AIV permute ‖ AIC GMM 跨核流水（AIV 完 AlltoAllV+Permute 后 CrossCoreSetFlag SYNC_MODE_AIV_TO_AIC 唤醒 AIC） | 始终 | a2av_gmm_scheduler.h:122-136（已 trace：123-124 SetFlag + AIV1_OFFSET / 130 AIC WaitFlag / 131-134 3510 子核额外 WaitFlag）/ scheduler.h:131-134 |
| distribute_barrier_extend | mc2 | A5 | AIV 通信引擎旁路 AICPU（SetCommEngine AIV_ENGINE=3，省 AICPU 调度降 barrier 退出延迟） | arch35 / A5（isMc2Context=true），SetHcommCfg 仅 !isMc2Context 调用 | mc2_tiling_utils.h:52-54 / tiling.cpp:177 / 264-268 |
| grouped_mat_mul_all_reduce | mc2 (GMM + AllReduce) | A2A3 | PRELOAD(4) 防启动死锁（mm.Init 与 HCCL context 初始化竞争） | __CCE_AICORE__==220 走 mm.Init 路径 | grouped_mat_mul_all_reduce.cpp:87 |
| matmul_allto_all | mc2 (Matmul + AllToAll) | A5 | A5 双向 CrossCore 同步（PIPE_FIX flag 8/9，cube:vec=1:2 混核精确握手避免数据竞争） | arch35 ProcessDefault | pipeline.h:99-112 / 118（KC 量化改 SyncAll<false> 全核栅栏，未 trace 至 ops-transformer_AI） |
| mega_moe | mc2 (MegaMoe) | A5 | AIV1 Dispatch/Combine 分阶段复用 UB（Dispatch cumsum 常驻 [0,64KB)，Combine row buffer [64,160KB)） | arch35 Combine 阶段 | wave.h:266-282（未 trace 至 ops-transformer_AI） |
| mega_moe | mc2 (MegaMoe) | A2A3/A5 | CrossCoreSet/WaitFlag AIC↔AIV 软同步（NotifyCube/WaitForVector/NotifyVector/WaitForCube，AIC GMM1→AIV SwiGLU→AIC GMM2 点对点） | 全 arch | mega_moe_base.h:143-161（已 trace：NotifyCube/CrossCoreSetFlag SYNC_AIC_AIV_MODE + AIV_SYNC_AIC_FLAG / WaitForVector 等） |
| moe_init_routing | moe | A2A3 | srcToDst 反索引用 assist[256] 常量表 + Adds offset | arch22 | moe_common.h:39 / src_to_dst_op.h:63-74 |
| dual_level_quant_batch_matmul | nn-matmul (二级量化 mxfp4 GEMM) | A2A3/A5 | 1C2V CrossCore flag 闭环（C2V/V2C 双 cvLoopIdx ping-pong；CV_LOOP_NUM=2 + C_TMP_FP32_UB_OFFSET=64*128 双 slot） | 恒适用（KERNEL_TYPE_MIX_AIC_1_2 强制，entry:45） | basic_block.h:83-85（AIV_TO_AIC_ID=2 / AIC_TO_AIV_ID=3 + AIV_SYNC_FLAG_DIST=16 偏移） |
| gemm_v3 | nn-matmul (GEMM / addmm / baddbmm 累加) | A2A3 | Cube+Vector 双核分离 + GM workspace 中转（cube fixpipe 出 L0C→GM 释放 L0C，vector 异步 beta*c+alpha*mm+y cast） | A2A3 MIX_AIC_1_2，c 累加场景（alpha/beta fused） | 未 trace（manifestations 无 file:line；base_kernel.h CrossCoreWaitFlag V_NOTIFY_C :514 / C_NOTIFY_V :598） |
| quant_batch_matmul_v4 (aclnnQuantMatmulV5) | nn-matmul / quant-batch-matmul | A5/A2A3 | X02 Cube-Vector 跨核握手 + 多缓冲 pingpong（AL1/BL1/wsPingpong 三重缓冲） | A2A3 MSD/Perblock，arch35 BASIC_BLOCK(CMCT)，MIX_AIC_1_2 模式 | 未 trace（manifestations 无 file:line；SYNC_AIC_TO_AIV / C2V_PING/PONG flag） |
| quant_batch_matmul_v4 (aclnnQuantMatmulV5) | nn-matmul / quant-batch-matmul | A2A3/A5 | X11 静态 TilingKey 位域模板实例化（编译期 5 bitfield 组合，AIC_ONLY vs MIX_AIC_1_2 按 __FIXED_POINT_ONLY_CUBE_TO_L0C__ 选） | 全部 arch，ASCENDC_TPL_ARGS_DECL/SEL 编译期组合 | 未 trace（manifestations 无 file:line；ASCENDC_TPL_ARGS_SEL） |
| rotate_quant | nn-matmul (rotation matmul + dynamic quant) | A2A3 | 1C2V 错峰 stepLoop（group-based 小 K / baseM-based 大 K 动态调，cube 产一批 vec 消一批） | A2A3，cube 产能与 vec 消能不匹配时 | tiling.cpp:300-320 |
| transpose_quant_batch_mat_mul | nn-matmul (FP8/MXFP8/HIFP8 量化 BMM) | A2A3/A5 | X02 cube-vector-crosscore-handshake 1C2V CV 融合（flag AIV_SYNC_AIC_FLAG=6 / AIC_SYNC_AIV_FLAG=8 + FLAG_ID_MAX=16 偏移，末轮 AIC 额外 WaitForVector 抵消 V 多发的 NotifyCube） | FP8 分支（PRECISION_MODE_FP8，MIX_AIC_1_2），AIC MMAD + 2 AIV dequant | asw_kernel_advanced.h:98-101 |
| transpose_quant_batch_mat_mul | nn-matmul (量化 BMM) | A2A3/A5 | X04 quant-fold-into-cube（MXFP8 E8M0 / HIFP8 折进 cube fixpipeline，纯 AIC_ONLY 省整段 V dequant） | MXFP8（MatmulWithScalePolicy）与 HIFP8（TQBmmCustomMatmulPolicy） | asw_kernel_advanced.h:89-95 / asw_tiling.cpp:242-253 / 249-252 |
| mhc_post_backward | mhc | A5 | AIC/AIV 任务正交分割（grad_h_res 给 Cube，grad_h_out/grad_h_post/grad_x 给 Vector，输出 GM 无交集天然避跨核握手） | arch35 MIX_AIC_1_2，IS_HRES=true | kernel.h:604（SetMMParaAndCompute 用 MatmulImpl 单核跑 grad_h_res，未 trace 至 ops-transformer_AI） |
| mhc_pre_backward | mhc (Manifold-Constrained Hyper-Connections 反向) | A2A3/A5 | C0 预执行下一块（BS 续算下一 SINGLE_M 块，BS 耗尽则预执行下一 ND 块的 C0） | ProcessC0C1Pipeline 恒用 | kernel.h:936-959（workspace 双缓冲 GetXRsGradOffset coreId*2+buffId，未 trace 至 ops-transformer_AI） |
| qkv_rms_norm_rope_cache_with_k_scale | posembedding (QKV-RMSNorm-RoPE-Quant-Cache fused) | A2A3/A5 | 1C2V MIX_AIC_1_2 混合核型（1 AIC rotation GEMM，2 AIV 并行前后 Vector 处理；cubeHalfTokenSize=tokenSize/2） | V→C→V 融合算子（RMSNorm/RoPE 在 V，rotation GEMM 在 C，quant/scatter 在 V），小 M 场景 | controller.h:97-102（未 trace 至 ops-transformer_AI） |
| qkv_rms_norm_rope_cache_with_k_scale | posembedding | A2A3/A5 | Cross-core flag offset=16 区分 AIV0/AIV1（AIC WaitAivMte3ToAicMte1AReady 同时 wait offset+0 和 offset+16） | 1C2V 模式下同一 AIC 要等 2 个 AIV 都 ready | basic_block.h:183-229 / 190-193（未 trace 至 ops-transformer_AI） |
| ai_infra_sparse_flash_attention_pioneer | Attention (MLA-absorb / sparse KV-cache / FlashDecoding) | A2A3/A5 | vec1Res/KV 经 GM workspace 跨核交接（V_TEMPLATE，V0 MergeKv 后 CrossCoreSetFlag PIPE_MTE3 syncV0C1 通知 cube） | V_TEMPLATE 模式 | 未 trace（manifestations 无 file:line；arch32 ProcessBalance:1377-1380） |

47 manifestations 全列。trace_refs 给了 file:line 的：a2av_gmm_scheduler.h:122-136、mega_moe_base.h:143-161、mla_prolog_tiling.cpp:443-450、stage1.h:300-399 已定点核实（确为 CrossCore 握手机制）；其余 trace_refs（split_n.h:855-869、pipeline.h、wave.h、kernel.h mhc、controller.h/basic_block.h posembedding、csa_kernel.h、basic_block.h dual_level、spilit_fusion.h、_lse.h、half.h、base.h lightning、tiling.cpp rotate_quant、asw_kernel_advanced.h、asw_tiling.cpp、flash_attention_score.cpp、sparse_flash_attention.cpp、quant_flash_attn.cpp、grouped_mat_mul_all_reduce.cpp、mc2_tiling_utils.h、moe_common.h/src_to_dst_op.h）引自 manifestations 标注，未逐一在本 skill 重新 trace（路径在 ops-transformer_AI 内部子目录），机制描述可信。

## shape 驱动选择

握手同步不是被 shape 触发，而是被**双核分工的存在**触发（一旦算子内既有 matmul 又有 softmax/cast/quant，就必然走 CV 握手）。但具体变体受 shape 门控：

- **grouped_matmul_swiglu_quant_v2 VC_SYNC_MAX_TIMES=14**：A8W8 fusion key=3。14 是 CrossCore flag 队列深度的经验上界——总同步次数 <14 时无差别，超长 group 序列才生效。
- **mixed_quant_sparse_flash_mla SPLIT_G**：gSize>64 时单 L1 不能同时驻留多 G 的反量化 KV，分流到 GM+三倍缓冲（v0ResGm）；gSize<=64 走 L1（VECTOR_IN_L1）。阈值依据 L1 容量。
- **rotate_quant 错峰 stepLoop**：K 小走 group-based（cube 切太碎 L1/L0 利用率崩），K 大走 baseM-based（vec 空等 cube 时 1C2V 退化）。tiling.cpp:300-320 按 K 动态选。
- **mla_prolog CV 切分**：INT8&N>=8 或 FP8/HIF8 才 enableDequantOpt_=true（mla_prolog_tiling.cpp:443-450）——N>=8 因为切 N 处理 MM3/MM4 才有足够列并行。
- **moe_init_routing srcToDst assist[256]**：arch22 专用（assist[256] 是 __gm__ 常量 0..255 基址），arch35 改走 SIMT 路径整体替代。

## 实现变体对比（A2A3 vs A5 / 算子间）

### A2A3 vs A5

- **核型**：A2A3 用 `KERNEL_TYPE_MIX_AIC_1_2`（flash_attention_score.cpp:379 / sparse_flash_attention.cpp:78 / quant_flash_attn.cpp:120 / dual_level_quant_batch_matmul entry:45），A5 同走 1:2（flash_attention_score_apt / arch35 BASIC_BLOCK）。
- **L1**：A2A3 无独立 L1（见 a2a3硬件规格.md），故 L1 交错布局（grouped_matmul_activation_quant block_mmad_mx.h）只出现在 A5/arch35 路径；A2A3 的"buffer"是 L0A/L0B 双缓冲。
- **同地址并行**：A2A3 不支持同地址并行，分核需错位；A5 支持同地址并行，分核简化。
- **L0C**：A2A3 128KB / A5 256KB，tile 粒度上限不同 → flag 配对次数不同。
- **通信旁路**：A5 distribute_barrier_extend 可 SetCommEngine AIV_ENGINE=3 旁路 AICPU（mc2_tiling_utils.h:52-54，A2A3 不支持）；A5 matmul_allto_all 用 PIPE_FIX flag 8/9 精确握手，A2A3 走 HCCL+AICPU 路径。
- **3510 子核**：allto_allv_quant_grouped_mat_mul 在 __NPU_ARCH__==3510 额外 CrossCoreWaitFlag SYNC_FLAG_AIV1_OFFSET 同步子核 1（a2av_gmm_scheduler.h:131-134），非 3510 不需要。

### 算子间本质区别

- **attention 两段式**（QK→softmax→PV）：Vec1/Vec2 用 subBlockIdx 切 M 维并行两个 softmax（sparse_flash_attention），或 P/S'Y 任务分割（dense/sparse_lightning_indexer）。
- **quant gmm V→C→V 三段**（反量化→matmul→量化）：单 tile 内多次跨核交接。activation_quant 用 NotifyCube/WaitForVector 配对（每 tile 一次 V2C + 一次 C2V），swiglu_quant_v2 用批量 wait（14 次 SetFlag 一次 WaitFlag）防 flag 累积。
- **CV 融合的"减法变体"**：quant_grouped_matmul_inplace_add T-T 把 dequant 融进 cube fixpipe，省整段 V epilogue 与 C2V handoff，单 AIC-only kernel 无 CrossCore flag（T-T 性能最优路径）；transpose_quant_batch_mat_mul MXFP8/HIFP8 把 scale 折进 cube fixpipeline（X04，纯 AIC_ONLY）；gemm_v3 A5 alpha==beta==1 退化 on-the-fly 无 c 加，A2A3 走双核分离。
- **任务正交分割的"无握手变体"**：mhc_post_backward AIC 写 grad_h_res、AIV 写 grad_h_out/grad_x/grad_h_post，输出 GM 无交集共享输入只读，天然避跨核握手（不踩 AC-016）。
- **MC2 类**：allto_allv_quant_grouped_mat_mul / mega_moe 把通信（AIV/HCCL）与计算（AIC GMM）跨核流水；distribute_barrier_extend A5 把屏障纯走 AIV engine 旁路 AICPU。

## 收益

- **CV 时间重叠**：Cube 与 Vector 并行，理论上把串行的 (matmul_time + softmax_time) 压到 max(matmul_time, softmax_time)。attention 类 softmax 占比 30-40%，重叠后端到端省 ~25-30%（标"未 trace 定量"）。
- **多 slot 解阻塞**：单 slot 下 Cube 空等 Vector 占比随 tile 数线性增长；双/三槽后 Cube 仅在最末一轮等。
- **C0 预执行续算**：mhc_pre_backward C0 在 C1 算 phi_grad 时已开算下一块，隐藏 Cube 内部两段 matmul 的串行（kernel.h:936-959）。
- **通信计算重叠**：MC2 类（allto_allv_quant_grouped_mat_mul / mega_moe / matmul_allto_all）AIV 通信与 AIC GMM 跨核并行，掩盖集合通信延迟。
- **CV 减法变体**：quant_grouped_matmul_inplace_add T-T / transpose_quant_batch_mat_mul MXFP8 折 cube，省一次独立 quant kernel 启动 + 一次 GM↔UB 往返 + 全部 CrossCore flag 开销。

## 负优化条件

- **flag id 复用 / 漏配对**：tail 分支跳过 SetFlag 而对侧仍 WaitFlag → 死锁（AC-016）。activation_quant 的 End() 仅 AIC 在 isVecSetSyncCom_ 时 WaitForVector；若某 group 的 AIC 分支提前 return 而 AIV 仍进 epilogue，C2V/V2C flag 不配对 → 挂死。quant_sparse_flash_mla 空核 hasLoad==0 仍须按 maxS2LoopCnt 补 set/wait 防对端 hang（csa_kernel.h:505-510）。
- **VC_SYNC_MAX_TIMES 调小**：超长 group 序列下若误把 14 调小，flag 队列提前满 → AIC 阻塞死锁。
- **flag id 撞号**：1C2V 下两 AIV 共用一 AIC，flag id 必须用 offset 区分（posembedding offset=16 / dual_level AIV_SYNC_FLAG_DIST=16 / activation_quant FLAG_ID_MAX=16）。漏 offset 让 AIC 在只有一个 AIV done 时推进 → 读半 token L1 → 数值错（AC-016/AC-019）。
- **coreIdx 折算错**：MIX 下 GetBlockIdx() 不是业务 core id，AIV 必须 GetBlockIdx()/GetSubBlockNum() 或 /GetTaskRation() 折算（quant_compressor kernel.h:120-124 / dual_level controller.h:52-55 已正确）。裸 GetBlockIdx 落错 flag slot。
- **mode 误用**：mode=0x0 单向 / mode=0x2 per-AICore 集合作用域不同。grouped_mat_mul_all_reduce 用 mode=0x0 做 AIC↔AICPU turn 握手（rac_server.h:157-159），误套用 0x2 集合语义会计数配平错。
- **task 循环漏 drain**：multi_task_pipeline_drain（AC-012）——MTE3 异步写回期复用 UB 需 MTE3_V 反向依赖，不得用 PipeBarrier<PIPE_ALL> 替代；多 task 边界 flag slot 复用须配对。
- **distribute_barrier_extend 超时阈值**：A5 建议 5000000us，误配过小（如 5000）误判超时 assert 退出 → 其余核 SyncAll 失配 hang。
- **gemm_v3 A5 alpha/beta 退化**：A5 强制 alpha==beta==1（gemmv3_tiling.cpp:232），golden 按 A2A3 任意 alpha/beta 写会被 tiling 拒（非数值错）。
- **quant_batch_matmul_v4 TilingKey 漏列**：改 TilingKey（新增 dtype/量化模式/WEIGHTNZ 组合）不同步 ASCENDC_TPL_ARGS_SEL → 静默走错模板或 kernel not found。
- **rotate_quant stepLoop 设错**：K>384 误用 group 路径 → cube 切太碎 L1/L0 崩；设过大 → vec 空等 cube，1C2V 退化。

## debug 失效模式

本簇负优化集中命中以下 AC pattern（详见 _all_negoptimization.json）：

- **AC-016 mixed_aic_aiv_coreidx_crosscore_hang**：最高频。本簇所有 MIX_AIC_1_2 算子都命中——coreIdx/subBlockIdx 算错、counted flag 配对错、SyncAll resident-capacity 失配、inactive AIV lane 不参与 collective flag。表现 NPU 报 507014 / 跨核 hang。
  - 规避：改 AIC↔AIV flag 序列时逐分支（tail / 首轮 cvLoopIdx=0 / curAivS1ProcNum==0 / realML0Size<128）核对 Set/Wait 配对；mode=0x2 collective 下 inactive AIV 仍须参与 flag。
  - 已 trace 点：activation_quant mxquant.h:173-202（NotifyCube/WaitForVector 双 wait 含 +FLAG_ID_MAX / NotifyVector 双 set / End AIC WaitForVector）；stage1.h:300-399（六段 0x8/0x7/0x6/0x5/0xA）。
- **AC-005 gm_forward_fence_sparse_attention**：GM→UB→GM 连续搬运间缺 MTE2_MTE3/MTE3_MTE2/FIX_MTE2 fence 致首拍错位（慢一拍 / 首元素 0）。compressor / sparse_flash_attention_grad / sparse_lightning_indexer_kl_loss_grad / kv_quant_sparse_flash_attention / mixed_quant_sparse_flash_mla / quant_sparse_flash_mla CopyInKv/ProcessVector2 GATHER 路径命中。修复补对应 fence，不得用 PipeBarrier<PIPE_ALL> 替代。
- **AC-012 multi_task_pipeline_drain**：MTE3 异步写回期间复用 UB/TBuf 需 MTE3_V 反向依赖。attention 类多 pingpong / quant_flash_attn ExecuteTask 跨轮复用 taskRunInfo UB 命中。
- **AC-038 fetch_eventid_inner_loop_wrap**：FetchEventID/AllocEventID 放内层循环致 event 复用 / 状态残留。compressor / lightning_indexer / kv_quant_sparse_flash_attention / moe_init_routing long loop 命中。规避用固定 constexpr EVENT_ID 常量 + 一次性 AllocEventID 预置全 flag（quant_lightning_indexer arch22 cube:579-595 范本）。
- **AC-019 vcv_1c2v_tile_split_dynamic_quant**：1C2V 切到 MIX_AIC_1_2 必须同步设计两 AIV 计算分工 + 握手协议，不能只改入口宏。per-token 归约不可跨 AIV partial split（transpose_quant_batch_mat_mul DequantCompute 按 M row 切不重叠）。
- **AC-034 fp32_epilogue_multiply_order_relative_error**：scale×perToken×acc 多因子 fp32 乘序与 golden 不一致，near-zero 元素 max_rel 放大。activation_quant / swiglu_quant_v2 / dual_level_quant_batch_matmul / transpose_quant_batch_mat_mul epilogue 命中。
- **AC-016 变体 C↔AICPU**（grouped_mat_mul_all_reduce）：mode=0x0 turn 握手，不计算的核也须 TurnNotifyRun 维持计数配平（grouped_mat_mul_all_reduce.h:134 无 if 守卫）；改成"只有算的核才通知"会死锁。
- **distribute_barrier_extend 专属**：GM 窗口跨 rank 读写缺 cache fence（DataCacheCleanAndInvalid）→ 对端 WaitStatus 永读不到 1.0 死循环（非 507014，watchdog kill）；连续调用同地址 race 靠 dataState_ 0/1 翻转 + WIN_STATE_OFFSET 512KB 双区隔离，误固定/改小致假同步。
- **mega_moe Wave flag 复用**：flag eventId 池有限，wave 多时须管理 flag 复用避免覆盖（mega_moe_base.h:143-161）。

## 硬件约束（ini 真值）

精确数字以 `AscendC_platform/*.ini` 为准，本节给代表性值与字段（不维护第二份真值表）。

- **核配比**：A2A3 Cube:Vector=1:2；A5 同（cube_core_cnt : vector_core_cnt，见 ini）。MIX_AIC_1_2 即对应此配比。1C2V 是 1 AIC 配 2 AIV 的物理事实。
- **L0C**：A2A3 128KB / A5 256KB。决定单 tile 的 M*N 上限 → 影响 CV 握手次数。
- **L0A/L0B**：A2A3 各 64KB。
- **UB**：A2A3 192KB / A5 ~248KB（253952B）。workspace 双/三槽在 UB 内，槽位数受 UB 限制；mega_moe AIV1 Dispatch/Combine 分阶段复用 UB（wave.h:266-282 [0,64KB)+[64,160KB)）即 UB 紧张的产物。
- **L1**：A2A3 无独立 L1 / A5 512KB。L1 交错布局（block_mmad_mx.h）只 A5/arch35 有意义；mixed_quant_sparse_flash_mla SPLIT_G 阈值（gSize>64）受 L1 容量驱动。
- **flag id 池**：CrossCore flag id 数量有限，受 mode 与硬件队列深度约束。FLAG_ID_MAX=16 / AIV_SYNC_FLAG_DIST=16 / QKV_K_SCALE_AIV1_FLAG_OFFSET=16 是常见方向偏移常量；VC_SYNC_MAX_TIMES=14 是批量 drain 的经验阈值（≤ 队列深度）。
- **HBM/L2**：A2A3 HBM 64GB / L2 192MB；A5 HBM 128GB / L2 128MB。workspace 落 GM，跨核交接的 GM 读写带宽决定握手能否被 Cube 计算掩盖。quant_batch_matmul_v4 注意 B4 平台 L2 物理 168MB 而上层报 96MB，tiling 须 SetPlatformInfoForTiling 反纠正（pergroup_tiling.cpp:410）。
