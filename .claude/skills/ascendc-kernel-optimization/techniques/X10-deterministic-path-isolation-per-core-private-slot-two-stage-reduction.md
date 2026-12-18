# 确定性路径隔离 (per-core 私有槽 + 二阶段归约)（X10）

## 本质：硬件为什么需要 + 数学/算法原理 + 为什么有效（深挖）

### 硬件根源：atomic add 跨核顺序非确定 + split-K 跨核归约顺序非确定

AIV/Cube 写回 GM 时，多核同时对同一地址做 `SetAtomicAdd` 浮点累加，硬件不保证参与核的抵达顺序。浮点加法不满足结合律（`(a+b)+c != a+(b+c)`，尾数对齐时低位吸收差异），因此**同一组输入、不同核调度顺序，得到不同累加结果**。对单 batch 内累加这是 ULP 级噪声；对反向梯度按 batch 一致性要求对拍的训练场景，跨 batch 浮点位级差异直接破坏可复现性。

split-K（StreamK）路径把同一输出的 K 维拆到多核分别累加，再归约——这又引入第二处顺序非确定源：归约顺序不同 → fp32 二进制累加结果不同。

A2A3 已知批次非确定源：MIX AIC/AIV 下 `GetBlockIdx()` 不是稳定业务 core id、`SetAtomicAdd` 多核抵达乱序、`DataCopyPad` per-row scatter 的写回时序。A5 regbase 进一步在 Cube/Vector 融合核间引入 `CrossCoreSetFlag` 配对失配风险（异常分支只 Set 不 Wait → 死锁，见 AC-016）。

### 数学原理：消除跨核 atomic 顺序非确定性

把原本「N 核直接 atomic add 到同一全局槽」改为两阶段：

1. **阶段一（per-core 私有写）**：每个核把局部累加结果写回自己专属的 GM 槽 `base + aicIdx * perCoreLen + ...`，互不竞争。
2. **阶段二（顺序归约）**：单个核（或按 `aicIdx` 固定顺序的核组）读全部私有槽，按确定顺序 `+=` 汇总到全局输出槽。

由于阶段二只在一处发生、顺序固定，浮点加法路径完全确定，跨 batch 同输入→同输出。

二叉树归约（stem_oam_prep_varlen_q 的 Weighted Group Sum）是同源思想的算子内变体：把 R 路顺序求和（7 步加法链）改成反向二叉树（log2(R) 步），既缩短 V 流水关键路径，又把累加顺序固化成树结构——树结构对给定 R 是确定的，等价于「确定性顺序」。

K_SHIFT（shuffleK）是矩阵乘类的确定性变体：NZ 路径下对 K 做一次重排，强制 batch 内 K 累加顺序固定，`deterministic==1` 时必需（代价是多一次 K 重排）。

### 为什么有效

- 私有槽消除竞争：阶段一零 atomic 竞争，阶段二原子操作退化为单写者，无跨核顺序问题。
- split-K 关掉换一致性：StreamK 把 K 拆核，`deterministic_level>1` 时跨核归约顺序破坏 batch 一致性，故强关 StreamK 退回 BASE/FullSplit（matmul determinism PR 的核心权衡：batch_invariant / deterministic 控制 K-split）。
- workspace 链式 offset 隔离多段逻辑 buffer：单 `aclrtMalloc` 连续切 8 段，每段间 `+WS_BUFFER_INTERVAL` 防 GM 边界 prefetch 越界（mhc_pre_sinkhorn_backward）。
- UB 二次切分（pipe_->Reset）：时序不重叠的两阶段复用同一块 UB，突破 UB 总量限制（Reset 须在 SyncAll 之后）。
- 代价明确：GM 占用 = `aicNum × perCoreLen × sizeof(float)`，duration 因二阶段额外搬运 + 归约而上涨；K_SHIFT 多一次重排；私有槽 workspace 可能撑爆 L2。这是**用空间 + 时间换 batch 一致性**的硬交易，不能为省 GM 退回非 deter 路径。

---

## 跨算子呈现

| 算子 | 类 | arch | 本算子呈现/变体 | 触发条件 | file:line |
|---|---|---|---|---|---|
| flash_attention_score_grad | attention | A2A3/A5 | 确定性计算 split：`GetDeterSparseTilingKey` 按 sparse 类型分 DETER_DENSE/CAUSAL/BAND 三种确定性 tiling key，dq/dk/dv offset 按 core 分配避免归约顺序非确定；`basic_det` prio=1002 < MLA prio=1001，命中条件是 MLA IsCapable false 才轮到 basic_det | deterType ∈ DETER_DENSE/CAUSAL/BAND | flash_attention_score_grad_tiling_normal_regbase.cpp:790（GetDeterSparseTilingKey 定义），:799 DETER_DENSE，:806 DETER_CAUSAL，:811 DETER_BAND（.h:77 声明） |
| sparse_flash_mla_grad | attention | A5/A2A3 | dtype/layout/KV-existence/sparse/deterministic 全编译期模板化：A5 用 `GET_TPL_TILING_KEY` 多维位域（template_tiling_key.h arch35），`isOriKVExist/isCmpKVExist/isOriKVSparse/isCmpKVSparse/isDeter` 全模板参数消除运行时 if 分支；A2A3 用 LAYOUT+MODE 2 维 + arch22 cube_op.h 的 SWA/CFA/SCFA MODE 分流 | GetDeterministic()==1 走 isDeter=true 模板 | sparse_flash_mla_grad_entry_regbase.h:31-32,88（A5 模板参数列）；arch22 sparse_flash_mla_grad_cube_op.h:295-300（SWA/CFA/SCFA MODE 分流，oriKv/cmpKv SetGlobalBuffer） |
| stem_oam_prep_varlen_q | attention（Stem OAM block-sparse Q 预处理，varlen de-page + weighted group sum） | A2A3/A5 | Binary-tree（反向）Weighted Group Sum：`WeightedBinaryReduceFull` 求 rMain（<=R 的最大 2 幂）与 rTail=R-rMain，外层 stride 从 rMain 反向右移到 1，首步（stride==rMain）只加 rTail 次、其余加 stride 次；R 路求和从顺序 R-1 步 → log2(rMain) 步 | 始终（Weighted Group Sum 是 AccumulateBlock 固定路径）；R 为 2 幂时 rTail=0 走完美二叉树，非 2 幂首步补偿 rTail | stem_oam_prep_varlen_q.h:38/44（注释 Weighted Group Sum 反向 binary reduce），:93 WeightedBinaryReduceFull 定义，:107-109 rMain 计算，:111 rTail，:113-114 反向 stride 循环，:282/290 AccumulateBlock 调用 |
| mega_moe | mc2（MegaMoe 分布式 MoE 融合 dispatch/FFN/combine + 跨 rank all-to-all） | A5 | combine_send scalar 可见性 preload 边界同步：bulk preload 后在边界保持 scalar 依赖（metaInfo 来自 MTE2 搬入，须 scalar 可见一次），避免每 token row 一次 MTE2_S round trip | arch35 combine 发送路径（CombineTokens） | mega_moe_combine_send.h:38-40（注释明确 caller owns GM-to-UB lifetime、preload 边界保持 scalar 依赖避免逐行 MTE2_S round trip），:41-54 取 lenTile/toRankId/tokenIdx/topkIdx |
| moe_init_routing_v2_grad | moe | A5/A2A3 | 非法索引就地归零 Duplicate 0：active（xRow>=activeNum）/ drop-pad（xRow==-1）场景对非法行整行 Duplicate 0，避免 GM 越界读非法行；单条 V 指令填零比条件搬运快 | active / drop-pad 场景 | arch35 moe_init_routing_v2_grad.h:111（Duplicate(inputUb[..],0)），moe_init_routing_v2_grad_full_load.h:89（Duplicate 0），split_h.h:100；arch22 moe_init_routing_v2_grad_with_activate.h:119/199（Duplicate<float> 0） |
| batch_mat_mul_v3 (BatchMatMulV3 / aclnnBatchMatMul / aclnnBatchMatMulWeightNz / aclnnAddbmm / aclnnBaddbmm / aclnnEinsum) | nn-matmul（BMM，batch matmul 带 bias/offset，broadcast-batch，多 output aclnn 面） | A5 | StreamK split-K：K 大 & tile 少时把 K 拆核均衡负载 | K >= max(8192, aicNum*256/dtypeSize) 且 batchC*mCnt*nCnt <= aicNum/2 | matmul_v3_basic_streamk_tiling.cpp:33-37（STREAM_K_MIN_K_THRESHOLD=8192，K 阈值判 `max(8192,aicNum*256)/dtypeSize`），:41-45（totalMNCnt 不足核数才用 StreamK）；注：原 cluster 标注 `basic_streamk_tiling.cpp:46/60/72`，实际文件名 `matmul_v3_basic_streamk_tiling.cpp`，行号偏移（K 阈值在 :33-37/:62-67，确定性 gate 在 :142） |
| transpose_batch_mat_mul | nn-matmul（BatchMatMul 系，transpose-fused BMM） | A2A3/A5 | `MM_CFG_K_SHIFT`（NZ 路径确定性 config）：K-shift（shuffleK）保证 batch 内 K 累加顺序确定；einsum 路径用 `enShuffleK = !GetCloseKShiftFlag` 控制 | WeightNZ 路径 / deterministic==1 | transpose_batch_mat_mul.cpp:81,88（MM_CFG_K_SHIFT，NZ BMM_TRANS / TRANS_BMM_TRANS 两个 BATCH_SPLIT×PERM_X1 组合）；transpose_batch_mat_mul_einsum_tiling.cpp:242（enShuffleK 赋值），:118 GetCloseKShiftFlag 定义，:120 GetDeterministicLevel==INT32_MAX failthrough 警告，:125 deterministic==1 && level>1 关 K_SHIFT，:129 环境变量 CLOSE_MATMUL_K_SHIFT；arch35 transpose_batch_mat_mul.cpp:71/76/81/86（ND ASW 用 MM_CFG_NO_PRELOAD 不开 K_SHIFT） |
| mhc_pre_sinkhorn_backward | mhc（Manifold-constrained Hyper-Connections，融合反向算子，Sinkhorn 变换梯度） | A5 | workspace 链式 offset + WS_BUFFER_INTERVAL 隔离（arch35 deterministic）：单 workspace 连续切 8 段，每段间 `+WS_BUFFER_INTERVAL/Fp32Byte` 防 GM 边界 prefetch 越界 | arch35 deterministic | mhc_pre_sinkhorn_backward_deterministic.h:73（`constexpr int64_t WS_BUFFER_INTERVAL = 1024`），:340-360（gradAlphaOffset/gradBiasOffset/gradXFromHinOffset/gradXFromRmsOffset/gradXFromMatmulOffset/gradHcBeforeNormOffset/gradNormOutOffset 八段链式 offset，每段 +WS_BUFFER_INTERVAL/FP32_BYTE_SIZE） |
| mhc_pre_sinkhorn_backward | mhc | A5 | `pipe_->Reset()` UB 二次切分（arch35 deterministic InitPhase2Buffers）：PhaseA/B 与 PhaseE/F 时序不重叠，Reset 释放 Phase1 UB 重建 Phase2 专用 que/buf，同一块 UB 两次用 | arch35 deterministic，InitPhase2Buffers 由 Process 在 Phase1 SyncAll 后调用 | mhc_pre_sinkhorn_backward_deterministic.h:160（InitPhase2Buffers 声明），:1398（InitPhase2Buffers 定义），:1400（pipe_->Reset()），:1431（Process 调 InitPhase2Buffers）；:34 注释 SyncAll → InitPhase2Buffers → CrossCoreSetFlag 时序 |

---

## shape 驱动选择（阈值 + 为什么）

| 维度 | 阈值/条件 | 选 deter 路径 | 选非 deter 路径 |
|---|---|---|---|
| `context->GetDeterministic()` | ==1 | **强制**（无 shape 例外） | 不允许 |
| `GetDeterministicLevel()` | >1（batch 一致性档） | 强关 StreamK（matmul_v3_basic_streamk_tiling.cpp:142 `if (GetDeterministicLevel() > 1) return false`） | K 大时启用 StreamK |
| StreamK K 阈值 | K < max(8192, aicNum*256)/dtypeSize | 不启用 StreamK（K 太小拆核无意义） | 满足才评估 StreamK |
| StreamK MN 阈值 | totalMNCnt > aicNum/2 | 不启用（已有足够并行度） | tile 少才拆 K 均衡负载 |
| K_SHIFT | deterministic==1 且 WeightNZ | 开 MM_CFG_K_SHIFT（必选） | ND 路径用 MM_CFG_NO_PRELOAD 不开 |
| fp32 大 K | K > 2,000,000 (STREAM_K_MAX_K_THRESHOLD) | 不启用 StreamK（fp32 二进制累加跨核丢精度） | hf32 bypass 此限 |
| GMM INT8 量化 | aDtype==INT8 且 bDtype==INT8 | deterministicFlag=1 可启用 second finalize | 非 INT8 强制 deterministicFlag=0 |
| deter workspace 容量 | < N*sizeof(float) 一行 | 报错 GRAPH_FAILED 拒绝 | 不可降级启用 |
| stem_oam R | R 非 2 幂（rTail>0） | 二叉树首步只加 rTail 次（stride==rMain 分支） | R 小且奇数（如 R=3）顺序加可能更优，但本算子 R 编译期固定 |

**为什么 GetDeterministic()==1 是硬开关**：deterministic 不是性能优化项，是 batch 一致性契约。shape 小时非 deter 的 SetAtomicAdd 直写更快，但快不等于对——一致性诉求下必须接受 GM 占用与 duration 上涨的代价。

**为什么 deterministic_level>1 关 StreamK**：StreamK 把同一输出 K 维拆多核累加，归约顺序由核调度决定；level>1 要求 batch 间位级一致，跨核 K 归约顺序无法满足，故强关退回 BASE/FullSplit（顺序固定）。

---

## 实现变体对比（A2A3 vs A5 / 算子间差异）

### A2A3 vs A5 路径隔离差异

| 维度 | A2A3 | A5 (regbase) |
|---|---|---|
| 分流机制 | TilingKey 2 维（LAYOUT+MODE），运行时 if（如 sparse_flash_mla_grad cube_op.h:295-300 的 SWA/CFA/SCFA MODE 分流） | `GET_TPL_TILING_KEY` 多维位域 + 编译期模板（isOriKVExist/isCmpKVExist/isOriKVSparse/isCmpKVSparse/isDeter 全模板参数，entry_regbase.h:31-32,88） |
| 私有槽写入 | SetAtomicAdd + DataCopyPad per-row（VectorAtomicProcess 范式） | FixOutAtomicAdd 写 per-AIC 槽，Vector 读私有槽顺序归约 |
| 跨核同步 | CrossCore Set/Wait + SyncAll（mode 0x2 集体语义） | CrossCoreSetFlag/WaitFlag（tag 0x2/0x5/0x6 + PIPE_MTE3_FLAG/PIPE_FIX_FLAG，ping=(ping+1)%10 用 10 槽循环防 flag 复用） |
| workspace 管理 | 多次 aclrtMalloc 或固定分段 | 单 aclrtMalloc + 链式 offset + WS_BUFFER_INTERVAL 隔离（mhc deterministic.h:340-360） |
| UB 复用 | 固定分配，阶段间不复用 | `pipe_->Reset()` 二次切分（InitPhase2Buffers），时序不重叠阶段复用同块 UB |

### 算子间变体差异

- **flash_attention_score_grad**：按 sparse 类型分 3 种确定性 tiling key（DETER_DENSE/CAUSAL/BAND，regbase cpp:799/806/811），dq/dk/dv offset 按 core 分配。注意 `basic_det` prio=1002 < MLA prio=1001，仅当 MLA IsCapable false 才命中 basic_det——这 IsCapable 时序坑易被误判为「deterministic 没生效」。
- **sparse_flash_mla_grad**：A5 编译期 `isDeter` 模板参数全程贯穿 Pre/Main/Post（entry_regbase.h:31-88），Deter 路径用强顺序同步（SCATTER_SYNC_FLAG/SCATTER_TO_FIX_SYNC_FLAG），UnDeter 用三缓冲异步。模板参数化降二进制体积（ORIG_DTYPE_QUERY 宏隔离 dtype），但 TilingKey 维度多 → 编译产物膨胀。
- **stem_oam_prep_varlen_q**：确定性靠二叉树 Weighted Group Sum 的树结构（树对给定 R 确定），不靠 per-core 私有槽；`WeightedBinaryReduceFull`（h:93）反向 stride 归约，log2(rMain) 步压缩 V 流水关键路径，原地 reduce 不需额外 buffer。
- **mega_moe**：combine_send 的确定性体现在 preload 边界 scalar 可见性（combine_send.h:38-40），避免逐行 MTE2_S round trip；跨 rank all-to-all 的 comm 顺序由网络拓扑（topo_type attr）决定。
- **moe_init_routing_v2_grad**：确定性靠非法索引就地归零（Duplicate 0，h:111）消除越界读非确定性 + active/drop-pad 路径隔离（arch35 与 arch22 entry 文件不同，def.cpp opFile 路由）。
- **batch_mat_mul_v3**：StreamK 是性能 + 均衡优化（K 大 tile 少时拆核），与确定性**互斥**——deterministic_level>1 强关（streamk_tiling.cpp:142）；fp32 大 K（>2M）精度上限也关。
- **transpose_batch_mat_mul**：确定性靠 K_SHIFT（MM_CFG_K_SHIFT）固定 K 累加顺序，NZ 路径必需；einsum 路径用 enShuffleK = !GetCloseKShiftFlag 控制，deterministic==1 且 level>1 或 env CLOSE_MATMUL_K_SHIFT=1 时关闭。
- **mhc_pre_sinkhorn_backward**：确定性路最复杂——8 段链式 workspace offset + WS_BUFFER_INTERVAL（h:73/340-360）+ pipe_->Reset UB 二次切分（h:1398/1400/1431）+ AIV_AIC_MODE=0x2 两阶段 CrossCore flag 交接（PIPE_MTE3_FLAG=0x5/PIPE_FIX_FLAG=0x6）。全程 KERNEL_TYPE_MIX_AIC_1_2，V 侧算完 gradH2/gradXFromHin 落 WS 后 CrossCoreSetFlag<0x2,PIPE_MTE3>，AIC Wait 后进 mm1/mm2。

---

## 收益

- **batch 一致性**（核心）：消除跨核 atomic 顺序非确定性，同输入跨 batch 浮点位级一致。
- **二叉树 reduce 缩关键路径**：stem_oam_prep_varlen_q R 路求和从 R-1 步 → log2(R) 步，缩短 V 流水。
- **workspace 单 malloc**：mhc 8 段链式 offset 避免多次 aclrtMalloc，间隔区防 GM 边界 prefetch 越界。
- **UB 二次切分突破容量**：pipe_->Reset 让时序不重叠阶段复用同块 UB。
- **scalar preload 省 round trip**：mega_moe combine_send 边界保持 scalar 依赖，省逐行 MTE2_S。
- **Duplicate 0 单指令填零**：moe_grad 非法索引归零比条件搬运快。

## 负优化条件

- **非确定性诉求下强开确定性**：duration 与 workspace 大幅上涨。deterministic 不是主性能路径。
- **deterministic_level>1 强关 StreamK**：K 大 tile 少本该 StreamK 均衡，batch 一致性诉求下退回 BASE，性能下降明显。matmul determinism PR 的核心权衡。
- **GM 占用爆炸**：`aicNum × perCoreLen × sizeof(float)`，大 shape 下私有槽可能撑爆 L2/workspace 预算。
- **fp32 大 K StreamK 被精度上限挡**：K > 2,000,000 时 StreamK 关，fp32 二进制跨核累加丢精度；hf32 bypass。
- **K_SHIFT 多一次重排**：transpose_batch_mat_mul NZ 路径开 K_SHIFT 有性能成本，ND 路径用 MM_CFG_NO_PRELOAD 不开。
- **TilingKey 维度膨胀**：sparse_flash_mla_grad A5 多维模板（dtype/layout/KV-existence/sparse/deter 全模板参数）致编译产物膨胀，非热路径 key 不值得。
- **workspace 链式 offset 易错**：mhc 改任一段大小（如 N 从 4→8）必须重算后续 offset，否则后段 buffer 起点错位读脏数据，表现是 gradPhi/gradX 局部错乱而非 NaN。
- **pipe_->Reset 时序强约束**：必须在 SyncAll 之后（所有 Phase1 数据已落 WS），否则数据丢失。
- **stem_oam R 非 2 幂**：rTail>0 首步只加 rTail 次，bank 闲置；R 小且奇数（如 R=3）顺序加可能更优。

---

## debug 失效模式（related_negopt）

| AC 编号 / pattern | 失效模式 | 命中本簇位置 |
|---|---|---|
| AC-005 gm_forward_fence_sparse_attention | GM->UB->GM 连续搬运缺 MTE2_MTE3/MTE3_MTE2/FIX_MTE2 fence 致首拍错位（共享 workspace 首拍读错/慢一拍） | flash_attention_score_grad（Pre→Base→Post 三阶段经 workspace 交接）；sparse_flash_mla_grad |
| AC-016 mixed_aic_aiv_coreidx_crosscore_hang | MIX AIC/AIV 下 GetBlockIdx() 不是稳定业务 core id；CrossCore Set/Wait 必须每 task/K group/tail 配对；mode 0x2 集体语义下 inactive AIV 不能直接退出须参与 flag 协议 | flash_attention_score_grad（A5 大量 SYNC_C4_TO_V3_FLAG 配对，kernel.h:57-121）；mhc_pre_sinkhorn_backward（全程 MIX_AIC_1_2，PIPE_MTE3_FLAG=0x5/PIPE_FIX_FLAG=0x6 两阶段交接，ping=(ping+1)%10 防 flag 复用） |
| AC-012 multi_task_pipeline_drain | MTE3 异步写回期间复用 UB/TBuf 缺 MTE3_V 反向依赖，多 task/小 shape 不复现 | flash_attention_score_grad（AIV Pre/Post 写回 dq/dk/dv 后复用 UB）；stem_oam_prep_varlen_q（multi-task loop，tasksPerCore 可>1） |
| AC-038 fetch_eventid_inner_loop_wrap | SetFlag/WaitFlag/FetchEventID 放内层 K/tile/row loop 致 event id 复用或状态残留，timeout/507014 | flash_attention_score_grad（内层 s1/s2 tile loop）；sparse_flash_mla_grad；mhc_pre_sinkhorn_backward（V 侧多 flag 在 n_ 内层循环 ping-pong，eventIdVToMTE3XCast Alloc 一次末 Release；deterministic.h:834 SinkhornGradAndExpGrad eventIdVMte2 局部 Fetch）；stem_oam_prep_varlen_q（Pipe.AllocEventID<MTE2_S> 全局固定） |
| AC-034 fp32_epilogue_multiply_order_relative_error | fp32 epilogue 乘法顺序相对误差 | sparse_flash_mla_grad |
| AC-035 atomic_scatter_add_datacopypad | atomic scatter-add + DataCopyPad 须显式 scope 与 collision 压测 | sparse_flash_mla_grad |
| AC-006 gqa_group_head_writeback | GQA group/head 写回 | sparse_flash_mla_grad |
| AC-011 cast_float_bf16_rounding | Cast float->bfloat16 必须用显式舍入模式 | stem_oam_prep_varlen_q（FlattenAndCast + CopyOutBlock） |
| AC-008 datacopypad_blocklen_align | DataCopyPad blockLen 32B 字节对齐截断 | stem_oam_prep_varlen_q（CopyInQBlock + CopyOutBlock DataCopyPad） |
| AC-028 direct_tbuf_gm_ub_mte2_v | 直接 TBuf GM->UB 后立即 Vector 消费需 MTE2_V 事件 | stem_oam_prep_varlen_q（AccumulateBlock 用 raw TBuf scaleBulkBuf） |
| AC-037 scalar_getvalue_setvalue_cross_pipe | Scalar GetValue/SetValue 跨流水需 MTE2_S / S_V 同步 | stem_oam_prep_varlen_q（DecodeTaskId scalar GetValue 读 MTE2 搬入的 cuSeqLensQBuf） |
| StreamK deterministic_level gate | StreamK 被 deterministic_level>1 关闭，期待 StreamK 却没进 → 查 context_->GetDeterministicLevel() | batch_mat_mul_v3 arch35（matmul_v3_basic_streamk_tiling.cpp:142） |
| StreamK fp32 K 精度上限 | fp32 K > 2,000,000 StreamK 被精度上限挡，hf32 bypass | batch_mat_mul_v3 arch35（isHf32 check） |
| Tensor-API forced BASIC for fp32 split-K | fp32 大 K 强制 splitK+basic，期待 Blaze tensor kernel 却得 ActKernel | batch_mat_mul_v3 arch35 ASW_BASIC（apiLevel_=BASIC_LEVEL） |
| K_SHIFT 被意外关闭 | deterministic 模式下 enShuffleK=0 致 batch 间结果不一致；deterministicLevel 未正确透传（GetDeterministicLevel()==INT32_MAX）会 fallthrough 关 | transpose_batch_mat_mul einsum 路径（einsum_tiling.cpp:118 GetCloseKShiftFlag，:120 failthrough 警告） |
| 65536 阈值切 einsum 栈 | K>65535 或 Batch*K>65535 切 PpMatMul einsum 路径，bsf 强制 1 / bias/scale 不支持 / hf32 强制 false | transpose_batch_mat_mul（einsum_tiling.cpp:72 IsPpMatmulEinsumMode，:79 SUPPORTED_INNER_AXIS=65536，:97 注释） |
| CrossCore flag 竞争/漏 Wait | CrossCore flag 竞争/漏 Wait 致死锁或读到未就绪 tile；GMM2 读到未 SwiGLU 完的数据会精度异常非卡死 | mega_moe（arch22 mega_moe_kernel_a3.hpp:280 CrossCoreWaitFlag<0x2> 串 GMM1→GMM2；arch35 wave 多 flag slot 复用） |
| DoTiling 返 GRAPH_PARAM_INVALID 降级 | FullLoad 模板 SetTilingFactor topK>10 且 H 放不下返 GRAPH_PARAM_INVALID，DoTilingImpl 当 Ignore 跳下一 prio 非报错；误判「tiling 失败」会错配模板 | moe_init_routing_v2_grad（full_load_tiling_arch35.cpp:127） |
| TilingKey 编码不对称 | arch22 按 mode×dtype 9 key，arch35 按 mode 3 key×3 模板；stale 二进制 EZ 报错 trailing number = 编译期 TilingKey 常量 | moe_init_routing_v2_grad |
| opFile 路由两 entry | 910b→opFile=moe_init_routing_v2_grad（membase entry），950→opFile=moe_init_routing_v2_grad_apt（regbase entry）；改了 _apt.cpp 不重装 950 包则 950 跑旧 | moe_init_routing_v2_grad（def.cpp:46/53） |
| g_coreType==AIC 早退 | arch22 AIV_ONLY 声明 + AIC return；arch35 仅 AIC return（950 融合核 AIC 段须显式跳过）；「kernel 没执行」先确认 core 类型 | moe_init_routing_v2_grad（arch22 .cpp:39-42，arch35 apt.cpp:39-41） |
| 非法索引越界 vs 就地归零精度陷阱 | active 索引可超 [0,n*k) 但须<activeNum，drop/pad 可=-1；golden 用 dropless 索引范围喂 active kernel → 越界索引被当非法归零→结果含 0 行，与 golden（直接越界读）不符，假 FAIL | moe_init_routing_v2_grad（base.h:69 IsInvalidRowIdx<ACTIVE_MODE>，:71 drop/pad） |
| SetFlag/WaitFlag 事件 ID 复用 | arch22 BinaryAddWithMovIn/CopyOut 每次 FetchEventID 新事件，长循环耗尽致卡死 | moe_init_routing_v2_grad arch22（base.h:161-210） |
| workspace 链式 offset 越界 | 改任一段大小必须重算后续 offset，否则后段 buffer 起点错位读脏数据，gradPhi/gradX 局部错乱非 NaN | mhc_pre_sinkhorn_backward arch35 deterministic（deterministic.h:340-360 + WS_BUFFER_INTERVAL=1024） |
| SetAtomicAdd/SetAtomicNone 闭合 | AtomicAdd 块须紧跟 SetAtomicNone，漏 None 污染后续 DataCopyPad；deterministic.h:482 CopyOutAlphaAndBias SetAtomicAdd 因每核写 blockIdx_ 独立槽实际不冲突 | mhc_pre_sinkhorn_backward（mhc_pre_grad_kernel.h:970-992，one_stage.h:479-484，deterministic.h:482-485） |
| LoadUnAlign/StoreUnAlign 非 VL 对齐 | N=4/N<=8 远小于 VL，用 UpdateMask+LoadUnAlignPre/LoadUnAlign/StoreUnAlign+StoreUnAlignPost；deterministic.h:1222-1228 重复写同槽是 bcast 落地非 bug | mhc_pre_sinkhorn_backward arch35 |

**A5 CrossCore flag 通用死锁陷阱**：`CrossCoreSetFlag/WaitFlag` 必须严格一一配对，异常分支（tail/无效行）只 Set 不 Wait 或反之必死锁。tag（0x2/0x5/0x6）与 pipe 类型必须 AIV/AIC 两侧精确匹配。flash_attention_score_grad / sparse_flash_mla_grad / mhc_pre_sinkhorn_backward 的 A5 路径全部命中。

---

## 硬件约束（ini 真值）

- **L2 容量上限 deter workspace**：GMM deterministic 路径 workspace 来自 `(L2Size - SYS_WORKSPACE_SIZE) * DETER_WORKSPACE_RATIO`，不足 `N*sizeof(float)` 一行时拒绝。L2 真值以 `AscendC_platform/*.ini` 的 `l2` 字段为准。A5 L2=32MB 是 A2A3 (192MB) 的 1/6，A2A3 的 L2Cache tiling 假设在 A5 不成立。
- **AIV block 数 vs SyncAll 计数**：MIX 1C2V 下实际 AIV block 数 = `usedCoreNum * GetSubBlockNum`，SyncAll 全局 barrier 计数须匹配，否则早释放/永不满足 → 507014（AC-016）。
- **FixOutAtomicAdd 私有槽写入**：Cube L0C → GM fixpipe 的 atomic add 仅在私有槽内（per-AIC 不竞争）安全，跨槽汇总交给 Vector 二阶段。
- **UB 二次切分前提**：pipe_->Reset 仅在两阶段时序严格不重叠（Phase1 全部落 WS + SyncAll）后安全；UB 总量 = `AscendC_platform/*.ini` 的 `ub` 字段。
- **StreamK 拆核均衡前提**：aicNum 来自 `AscendC_platform/*.ini` 的 `ai_core_cnt`，K 阈值 `max(8192, aicNum*256)/dtypeSize` 依赖此值。
- **ini 权威**：ai_core_cnt / l0 / l1 / ub / l2 / memory_size 等原始数字只认 `AscendC_platform/*.ini`，本文件不维护第二份平行真值表。
