# Cube 直连 Mmad / 绕过高阶 Matmul<> (手写 fractal)（X18）

## 本质：硬件为什么需要 + 数学/算法原理 + 为什么有效（深挖）

Ascend Cube 单元做矩阵乘的硬件真身是一条 `Mmad` 指令链：L0A（左矩阵 fractal）× L0B（右矩阵 fractal）→ L0C（累加器）。高阶 `Matmul<>` 模板在这条链外面裹了一层 tiling 协调代码——它替你算 L1 切分、替你管 L0A/L0B/L0C pingpong、替你插 `SetFlag/WaitFlag`，代价是：

1. **隐藏的 tiling 开销**：模板按它内部推导的 baseM/baseN/baseK 切 L1 与 L0，与算子真实数据布局（如 GQA 的 head 维复用、chunked linear-attention 的 CxC/CxDk 多形态、Grouped MatMul 的多 group 异形）未必最优，且每次 `IterateAll` 都带模板内固定开销。
2. **隐藏的 CrossCore 同步**：模板在内部为某些场景插了跨核 flag，对 AIC+AIV 1:2 paired（CV-fusion）/ AIC↔AICPU（MC2 类）且自己已经精确管了同步的算子是多余且会撞协议的——重则 hang。
3. **Init 开销**：每个 `Matmul<>` 对象 Init 一遍，多 stage 多对象 / 多 group 反复 Init 累加不可忽略（Init 含 buffer 分配）。

本簇落到两类做法：

- **重量变体（绕过高阶模板）**：把 L1/L0 这一层裸露出来，自己用 `DataCopy(GM→L1, Nd2NzParams)` 把 ND 矩阵摆成 L1 上的 fractal，自己用 `LoadData(L1→L0A/L0B, LoadData2DParams)` 搬进 L0 并按需 `ifTranspose`，自己发 `SetFlag/WaitFlag<MTE1_M / M_MTE1 / M_FIX / FIX_M>`，最后裸调 `Mmad`。数学上没有任何改变（仍然是矩阵乘），改变的是对 L1 pingpong、L0C 复用、K-loop 累加（`needAccumL0C` 显式 `PipeBarrier<PIPE_M>`）的精确控制权——以及省掉模板的隐藏开销。
- **轻量变体（不绕过模板，单对象运行期复用）**：同一 stage / 同一 kernel 内多种形状（chunked 的 CxC/CxDk/DvxDk；Grouped 的逐 group 异形 m/k/n）只持 1~2 个 `MatmulImpl` 对象，靠 `SetOrgShape/SetSingleShape` 在每次 `IterateAll` 前重设形状，`Init` 只调一次。这是"绕过模板 Init/tiling 重复开销"的轻量版。

为什么有效：把 pipeline 控制权从模板夺回，按算子真实数据流（如 lightning_indexer 的 mm1/mm2/mm5/mm6 同一组 L1/L0 buffer 复用、grouped_mat_mul 的逐 group 复用同一 mm 实例）排流水，能多塞一层 pingpong、少一次 Init、避开一次隐藏同步——Cube 密集型算子（本簇 attention 类 + MC2 GMM 类，Cube 计算占比高）这点收益会被放大。

## 跨算子呈现

| 算子 | 类 | arch | 本算子呈现/变体 | 触发条件 | file:line |
|---|---|---|---|---|---|
| chunk_gated_delta_rule | attention (chunked linear-attention / gated delta rule; CV-fusion AIC+AIV 1:2) | A2A3, A5 | **轻量变体：单 matmul 对象 + SetOrgShape/SetSingleShape 运行期复用**。`AICProcess` 按 `shape` 参数每次重设 OrgShape/SingleShape 后 `SetTensorA/B + IterateAll + End`；`InverseAICProcess` 用 chunk 固定形状复用同一 `mm` 对象。arch35 stage2 的 `RunMatmul` 模板封装 SetOrgShape/SetSingleShape/SetTensorA/B/IterateAll/End，CxC/CxDk/DvxDk 三形态间靠它切换。| 总是（两 arch 都用） | arch22 `chunk_gated_delta_rule_stage1.h:805-825`（AICProcess :805-814 / InverseAICProcess :816-825，SetOrgShape/SetSingleShape :808-809/:819-820）；arch35 `chunk_gated_delta_rule_stage2.h:273-296`（RunMatmul 模板双重载，SetOrgShape/SetSingleShape :277-278/:290-291，调用例 CalAttnInter :301） |
| dense_lightning_indexer_grad_kl_loss | attention | A5 | **重量变体：Cube 直连 Mmad，绕过高阶 Matmul<>**。`DLITMatmulService` 自管 L1（`queryBuf/keyBuf[2]/queryIndexBuf[2]/reluGradOutBuf`）+ L0 pingpong（`aL0TensorPingPong[2]/bL0TensorPingPong[2]/cL0TensorPingPong[2]`），全套手写 flag（MTE21/MTE1MM/MMFIX/L0AB event），`CopyGmToL1` 走 `Nd2NzParams` 摆 fractal，`LoadDataMmA[B][WithTranspose]` 进 L0，`MmadInner` 裸调 `Mmad` 并按 `needAccumL0C` 显式 `PipeBarrier<PIPE_M>`。| 所有 cube 计算（service_cube.h 全文） | `dense_lightning_indexer_grad_kl_loss/op_kernel/dense_lightning_indexer_grad_kl_loss_service_cube.h:100-107`（L0 pingpong size + event 常量）；`:282-298`（CopyGmToL1 Nd2Nz）；`:378-452`（LoadDataMmA/B 含 WithTranspose）；`:454-498`（MmadInner 裸 Mmad + needAccumL0C PipeBarrier）；`:500-519`（FixCopyOut） |
| quant_lightning_indexer | attention | A2A3, A5 | **重量变体 + L0A/B 多槽**。`ComputeWs`（W 路 fp16）与 `ComputeQk`（QK 路 s8）用**不同 L0A/B offset slot**（fp16 槽 `L0AB_BUFFER_OFFSET_FP16_16K` vs s8 槽 `L0AB_BUFFER_OFFSET_S8_16K`），各占 `l0BufIdx_ % L0AB_BUF_NUM` 同一组 4 槽里不同 offset，避免 QK↔W 反复重排 L0A/B。`L0AB_BUF_NUM=4` 四缓冲。| Cube arch22（actMBaseSize 沿 s1g 方向有多 L0 块） | `quant_lightning_indexer/op_kernel/arch22/quant_lightning_indexer_service_cube.h:52`（L0AB_BUF_NUM=4）；`:78-79`（FP16_16K / S8_16K 两 offset）；`:468-479`（LoadWeightToL0a 用 FP16 槽 + ifTranspose=true）；`:497-514`（ComputeWs 用 FP16 槽）；`:516-529`（ComputeQk 用 S8 槽） |
| grouped_mat_mul_all_reduce | mc2 (Grouped MatMul + AllReduce, MC2 类 GMM 子变体) | A2A3 | **轻量变体：变 group 统一 tiling + mm 实例复用**。host 取 maxM/maxK/maxN 算单组 baseM/baseN/baseK，所有 group 共用同一 `TCubeTiling`；kernel 内 `mm.Init(mmTiling, &tPipe)` 只调一次（外层 group 循环之外），逐 group 在 `MMCompute` 内 `mm.SetOrgShape/SetSingleShape` 重设该 group 真实 m/k/n 后 `IterateAll`，**不重 Init mm**。group 循环跑完 groupNum 组全部用同一 mm 实例。| 多 group 且各 group m/k/n 不同 | `grouped_mat_mul_all_reduce/op_kernel/arch22/grouped_mat_mul_all_reduce.cpp:89`（mm.Init 一次，循环外）；`op_kernel/grouped_mat_mul_all_reduce.h:103-142`（per-group Process 循环，逐 group 设 mnConfig.m/k/n）；`:213-214`（MMCompute 内 SetOrgShape/SetSingleShape）；`:221`（IterateAll） |

## shape 驱动选择（阈值 + 为什么）

选择"绕过高阶 Matmul<>"还是"单对象 SetOrgShape 复用"不是按绝对 shape 阈值，而是按**形状多样度 + Cube 计算占比 + 是否自管同步 + Init 成本是否被反复付**：

- **多形态同 stage 复用**（chunk_gated_delta_rule：CxC / CxDk / DvxDk 在同一循环里反复出现）→ 用**轻量 SetOrgShape 复用**。重 Init 成本 > 重排 L1 收益，且形状规整（chunk 固定），高阶模板足够。
- **多 group 异形 + 统一 tiling**（grouped_mat_mul_all_reduce：各 group m/k/n 不同但 host 取 max 统一算 baseM/baseN/baseK）→ 用**轻量 mm 实例复用**。逐 group 重 Init（含 buffer 分配）的 device 开销 + 逐 group 重算 tiling 的 host 开销都不可忽略；统一 tiling + 运行期 SetOrgShape 一处省两处。
- **Cube 密集 + 多 mm 复用同一组 L1/L0 + 1:2 paired 已自管 CrossCore**（dense_lightning_indexer_grad_kl_loss：mm1/mm2/mm5/mm6 全在 DLITMatmulService 内，L1 buffer 共享）→ 用**重量手写 fractal**。模板的隐藏 CrossCore 同步会撞 1:2 协议（见 AC-016），且 L0 pingpong 自管能多塞一层。
- **同 buffer 双 dtype 双路径**（quant_lightning_indexer：QK s8 路 + W fp16 路共占 L0A/B）→ 用**重量 + L0 多槽 offset**。两类 Mmad 不抢同 offset，省 L0 重排。

`shared_shape_condition` 的判据：**形状极规则/极特化（高阶模板有 generic 开销），或需复用同一 matmul 对象多次**。不熟悉 fractal 布局应优先高阶 Matmul<>；手写 fractal 的正确性代价（B 的 macro-fractal 排布易错）远大于性能收益，除非算子本身已在 debug 中证伪过高阶模板。

## 实现变体对比（A2A3 vs A5 / 算子间差异）

| 维度 | chunk_gated_delta_rule（轻量复用） | grouped_mat_mul_all_reduce（轻量 + per-group） | dense_lightning_indexer_grad_kl_loss（A5 手写） | quant_lightning_indexer（A2A3+多槽 / A5） |
|---|---|---|---|---|
| 是否绕过高阶 Matmul<> | 否，仅复用对象 | 否，仅复用对象 + 统一 tiling | 是，全裸 MTE2/MTE1/M/FIX | 是，裸 LoadData3D/2D + Mmad |
| Init 频次 | 每 stage 1 次 | 全 kernel 1 次（cpp:89，group 循环外） | service 内 1 次 | service 内 1 次 |
| 形状切换 | SetOrgShape/SetSingleShape 每 IterateAll 前（stage1.h:808-809） | SetOrgShape/SetSingleShape 每 group（h:213-214） | 固定形状，靠 mmParams 传 singleM/N/K | 固定形状，多 dtype 走多 offset |
| L1 摆 fractal | 模板内部 | 模板内部 | `DataCopy(Nd2NzParams)` service_cube.h:282-298 | `DataCopy(Nd2NzParams)` + paged while 循环按 kCacheBlockSize 切（service_cube.h:313-336） |
| L1→L0 | 模板内部 | 模板内部 | `LoadData2D` + `ifTranspose`（:378-452），A/B 各有 With/Without Transpose 两版 | `LoadData3D`（QK）+ `LoadData2D ifTranspose=true`（W, :468-479） |
| L0 pingpong | 模板内部 | 模板内部 | 2 槽（`aL0TensorPingPong[2]` 等）+ `L0A_PP_SIZE=32KB`（service_cube.h:103-105） | 4 槽 `L0AB_BUF_NUM=4`，按 dtype offset 分（FP16_16K / S8_16K） |
| K-loop 累加 | 模板 `IterateAll` | 模板 `IterateAll<sync>`（h:221） | `needAccumL0C` → `PipeBarrier<PIPE_M>`（:494-496） | `cmatrixInitVal=true` 显式 |
| A2A3 vs A5 差异 | arch22 / arch35 都用 SetOrgShape（arch22 stage1.h:805-825，arch35 stage2.h:273-296 RunMatmul 模板），arch35 多一档 KaKbN 参数（stage2.h:285-296 第二重载） | 仅 arch22（A2A3）；MC2 类 AIC↔AICPU 通信握手为 A2A3 特性 | A5 路径（service_cube.h 全文为 A5 kernel） | arch22 走 LoadData3D（:394-）+ AllocEventID 一次预置；arch35 另有 service_cube.h（见 arch35/ 目录，本 trace 未读其行） |

A2A3 与 A5 的核心差异：A2A3 L0A/L0B/L0C 是真实物理 SRAM（见下硬件约束），pingpong 多缓冲有实意义；A5（arch35/035）`l0_*_size=0`（ini 真值），Cube 走 Regbase 流式寄存器，"L0 pingpong"在 A5 上是寄存器重命名层面的概念，但手写 LoadData + Mmad 的控制流同样适用。

grouped_mat_mul_all_reduce 是本簇唯一不绕过高阶模板、收益却最明确的算子：它把"绕过 Init 重复开销"这一思想推到极致——整个 kernel 生命周期只 Init 一次 mm，groupNum 次 SetOrgShape + IterateAll。这也说明本簇的本质不是"手写 fractal"本身，而是**夺回 mm 实例的生命周期与形状控制权**。

## 收益

- **省高阶模板 tiling 开销 + 隐藏 CrossCore 同步**（dense_lightning_indexer_grad_kl_loss 全 mm1/mm2/mm5/mm6）。
- **精确 L1/L0 pipeline**：手写 pingpong + needAccumL0C 显式 PipeBarrier，可多塞一层缓冲或避开模板固定切分。
- **单对象运行期复用省 Init**（chunk_gated_delta_rule stage1/2 多形态；grouped_mat_mul_all_reduce 全 groupNum 复用）。
- **统一 tiling 省 host 逐 group retile**（grouped_mat_mul_all_reduce：host 只算 maxM/maxN/maxK 一组 tiling，所有 group 共用）。
- **双 dtype 双 L0 槽省重排**（quant_lightning_indexer QK/W 不抢同 offset）。

收益幅度未在 trace 中量化（未跑 profiling 对比），仅机制层面成立。

## 负优化条件

- **不熟悉 fractal 布局强行手写** → B 的 macro-fractal 排布错（AC-046），debug 成本远超性能收益。优先用高阶 `Matmul<>`。
- **同 buffer 多 dtype 但 offset 算错**（quant_lightning_indexer：QK/W 复用 `L0AB_BUF_NUM` 同一槽但 offset 偏移错）→ 读到上一块残余。
- **1:2 paired / AIC↔AICPU 下自管 flag 数量不配对**（tail/early-return 分支漏 Set/Wait）→ CrossCore hang（AC-016）。grouped_mat_mul_all_reduce 的反例：`TurnNotifyRun` 故意对所有 core 都进、不设 `if (coreIdx < ...)` 守卫（h:134，无 if），只为维持 core0 在 `TurnWait` 的 rcvCnt 计数配平——改成"只有算的核才通知"会死锁。
- **统一 tiling 用 max 算 baseK 对小 group 是浪费**（grouped_mat_mul_all_reduce：group 间 m/k/n 差异极大时 padding 多，本实现不做 per-group retile，neg_when 即此）。

## debug 失效模式（related_negopt AC-0xx）

本簇 related_negopt 覆盖三类失效：

**chunk_gated_delta_rule（同算子内共存，与 Cube 直连正交）**：
- **AC-037 scalar_setvalue_cross_pipeline_sync** — mask 构建 InitMask 内 SetValue↔MTE3↔S 循环。全路径。
- **AC-038 fetch_eventid_inner_loop_wrap** — event id 在 tile/cId loop 内反复 Fetch 复用，长序列/大 Nv 易 timeout/hang。stage1 InverseAIV 求逆内层循环；stage2/3 CrossCore flag 循环。
- **AC-011 cast_bf16_roundmode** — float→bf16 必须 CAST_RINT 严禁 CAST_NONE，全算子已合规。stage1 DataCopyOutBf16/GBK/VBeta/QPrime arch22+arch35；stage2/3 CopyOut。
- **AC-034 fp32_epilogue_multiply_order_relative_error** — scale×gCumExp×q 多因子顺序须对齐 golden，near-zero 放大 rel_err。stage1 QPrimeCompute/GBKCompute 多因子乘。
- **datacopypad_blocklen_byte_alignment / BLOCK_SIZE=32 对齐** — 非对齐 dk/dv/尾 chunk 用 srcGap+padding 处理。stage1 DataCopyInBf16WithStride，arch22 workspace 布局 vs arch35。

**grouped_mat_mul_all_reduce（轻量复用路径专属失效）**：
- **AC-016 mixed_aic_aiv_crosscore_hang（变体：C↔AICPU）** — 本算子用 `CrossCoreSetFlag<0x0,PIPE_FIX>(HARD_SYNC_EVENT_ID=3)` + `CrossCoreWaitFlag(3)`（rac_server.h:157-159, 171-184）做 AIC↔AICPU 的 turn 握手。注意 mode=0x0 非 0x2（per-AICore collective），作用域不同。风险：若 tail/无效 group 分支（coreIdx >= splitM*numBlocksN）仍调 `TurnNotifyRun` 而 core0 在 `TurnWait` 轮询 rcvCnt，计数不配平→core0 永挂。当前 Process 对所有 core 都进 `TurnNotifyRun`（grouped_mat_mul_all_reduce.h:134，无 if 守卫），仅 `MMCompute` 被 coreIdx 守卫（h:130）——即不计算的核也发通知，这是维持计数配平的正确设计，改成"只有算的核才通知"会死锁。debug case 同源参考：`./.claude/skills/ascendc-debug-onboarding/build/debug/cases/timeout/fused_quant_mat_mul_gelu__mix_aic_aiv_collective_wait.md`（507014 集体等待超时）。
- **commTurn aclnn-vs-tiling 不一致陷阱** — aclnn 强制 `commTurn==0`（op_api/aclnn_grouped_mat_mul_all_reduce.cpp:564 + docs:170 "仅支持0"），但 host tiling 把 0 当默认哨兵再改成 `COMM_TILE=8`（tiling.cpp:312-314）。即外部只能传 0，8 是内部固定值。若误以为"commTurn 可调"直接改 tiling 的 8 而不更新 aclnn 校验，或反向放松 aclnn 校验允许非 0，会致 AICPU 通信切片数与 device `TurnNotifyRun` 轮次失配→通信 hang 或数据错位。属 build-fingerprint 类（aclnn-error-msg-build-fingerprint memory）的隐式常量约束。
- **rankSize 1/2/4/8 硬约束**（tiling.cpp:345）— `rankSize` 由 `GetRankSize(group_)` 从 hccl 通信域查得，非 1/2/4/8 直接 GRAPH_FAILED。`AC_MAX_RANK_NUM=8`（rac_server.h:33）是 windowsIn/windowsOut 数组上限。若通信域配 3/5/6/7 卡会 host 拒；若强行放宽校验而 device `HcclCombinOpSignalParam` 的 `noIpcNotifys[AC_MAX_RANK_NUM*2]/ipcNotifys[AC_MAX_RANK_NUM*4]` 数组越界→memory corrupt。
- **debugMode 门控 return 致空跑** — `debugMode==MC2_DEBUG_ONLY_AICPU(4)` 时 kernel 入口直接 return（arch22 cpp:65-67），即 Cube 不算只跑 AICPU 通信调试。若误在生产环境设了该 debugMode（`mc2tiling::Mc2TilingUtils::GetDebugMode()` 返回非 0），算子不报错但 y 全是未初始化值（精度全错但不 hang）。debug 模式枚举见 rac_server.h:40-46（ONLY_CUBE=1/ONLY_VECTOR=2/ONLY_AICPU=4/WAIT_COMM=8/TIME_TAKEN=16）。

**重量手写 fractal 路径专属（dense/quant lightning）**：
- **AC-046 direct_mmad_fractal_layout_l1_reuse** — dense_lightning_indexer_grad_kl_loss Cube 全程 + vector2 ProcessVectorDk。手写 fractal 的 L1/L0C pingpong reverse dep + K-tail 对齐易错，是本簇手写路径的主 debug 模式。
- **AC-016 mixed_aic_aiv_coreidx_crosscore_hang** — dense_lightning_indexer_grad_kl_loss 全程 + quant_lightning_indexer 全 arch MIX 路径。1C2V 下 coreIdx 必须 `GetBlockIdx()/GetSubBlockNum()`，AIV0/AIV1 都须参与 CrossCore flag，SyncAll block 计数须匹配物理 AIV=usedCoreNum*2。手写 flag 协议下尤其易漏。
- **AC-038 fetch_eventid_inner_loop_wrap** — quant_lightning_indexer 的正确做法是 vec 用固定 EVENT_ID 常量 + AllocEventID 预置（arch22 cube:579-595 / arch35 cube:476-491）规避 loop 内 Fetch。手写 flag 路径必须用固定分配法。
- **AC-012 multi_task_pipeline_drain**（quant_lightning_indexer）— MTE3 异步写回后复用 UB/TBuf 需 MTE3_V 反向依赖，多 task 边界用 `PipeBarrier<PIPE_ALL>()`。手写 flag 下 Vec1 的 `SetFlag<V_MTE3>/WaitFlag<V_MTE3>`（arch22:696 / arch35:411-412/422）即遵守此合同。
- **AC-010 paged_kv_tile_size**（quant_lightning_indexer paged KV）— DataCopy 行数须用 `min(blockSize, BLOCK_N)`，本算子 KeyNd2NzForPA 用 while 循环按 `kCacheBlockSize` 物理 block 切（service_cube.h:313-336/342-366），是手写 fractal 下正确做法。

## 硬件约束（ini 真值）

源：`AscendC_platform/*.ini`（CLAUDE.md §3 规定原始数字只认 ini）。

| 字段 | Ascend910B3（A2A3） | Ascend035（A5） | 对本簇影响 |
|---|---|---|---|
| `l0_a_size` | 65536（64KB） | 0 | A2A3 L0A 真实 SRAM，pingpong 多缓冲有实意义；service_cube.h:103 `L0A_PP_SIZE=32KB` 即 64KB 拆 2 槽 pingpong |
| `l0_b_size` | 65536（64KB） | 0 | 同上，`L0B_PP_SIZE=32KB` |
| `l0_c_size` | 131072（128KB） | 0 | `L0C_PP_SIZE=64KB` 即 128KB 拆 2 槽；K-loop 累加复用 L0C 在此预算内 |
| `cube_m/n/k_size` | 16/16/16 | 1/16/16 | Mmad fractal 单元 16×16×16，`CUBE_MATRIX_SIZE=256`、`C0_SIZE=16`、`BLOCK_CUBE` 等常量由此 |
| `cube_core_cnt` | 20 | — | 分核上限 |
| `cube_vector_combine` | split | —（A5 `cube_vector_split=0`） | A2A3 AIC/AIV 分离，1:2 paired 协议成立；MC2 类 AIC↔AICPU turn 握手也依赖此分离 |

A5（Ascend035/035A/035B）`l0_*_size=0` 是 ini 真值：A5 Cube 走 Regbase 流式寄存器，无独立 L0 SRAM，"L0 pingpong"在 A5 是寄存器层面抽象。手写 LoadData + Mmad 的控制流在两 arch 都成立，但 L0 多槽 offset 的物理意义不同。

quant_lightning_indexer 的 `L0AB_BUFFER_OFFSET_FP16_16K = 16*512`（service_cube.h:79）与 `L0AB_BUFFER_OFFSET_S8_16K = 16*1024`（:78）即按 dtype 的 16K-element 槽大小算（fp16 = 2B → 16K*512 element；s8 = 1B → 16K*1024 element），在 64KB L0A/L0B 内各开多槽。

grouped_mat_mul_all_reduce 的硬件耦合点不在 L0 多槽，而在 AIC↔AICPU 通信：`HARD_SYNC_EVENT_ID=3`（rac_server.h:35）+ `CrossCoreSetFlag<0x0,PIPE_FIX>` 是 A2A3 cube_vector_combine=split 架构下 AIC 核与 AICPU 通信域握手的事件号，受 `AC_MAX_RANK_NUM=8` 的多卡窗口数组上限约束。
