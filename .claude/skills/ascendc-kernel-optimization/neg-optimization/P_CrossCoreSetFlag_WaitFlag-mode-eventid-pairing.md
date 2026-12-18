# CrossCoreSetFlag/WaitFlag mode 与 EVENT_ID 严格匹配（P_CrossCoreSetFlag_WaitFlag）

> 跨核同步协议的"硬契约"：Cube 侧 `CrossCoreSetFlag<MODE, PIPE>(EVENT_ID)` 与对端 Vector 侧 `CrossCoreWaitFlag<MODE, PIPE>(EVENT_ID)` 必须在 **mode、PIPE、EVENT_ID 三元组** 上逐对闭合。任何一处错配（mode 不等、EVENT_ID 复用冲突、PIPE 与数据可见性不符、tail 分支单边跳过 Set/Wait）都导致对端永久等待 → kernel hang / 507014 / watchdog kill。本文件覆盖两个真实算子的全部命中形态，与 AC-016（MIX AIC/AIV coreIdx 与 collective flag 总览，跨核死锁源分诊）互补：AC-016 讲"为什么 MIX 会挂"，本文件讲"Set/Wait 三元组本身怎么配平、改 mode/flag 时怎么不破契约"。

## pattern 本质（根因）

`CrossCoreSetFlag`/`CrossCoreWaitFlag` 是 AIC↔AIV（per-AI-Core 内）的硬件 flag 槽通信。硬件层面 flag 槽按 `(mode, event_id)` 寻址：

- **mode**（模板第一参数，如 `0x2` / `INTRA_BLOCK_SYNC=2` / `SM_MM2_MODE=4`）决定协议语义——mode `0x2` 是 per-core 双向点对点、mode `0x4`/`4U`（`CROSS_CORE_SYNC_MODE_4`）是 collective 广播（AIC 一次 Set 广播给同 core 全部 AIV，AIC Wait 须全部 AIV Set 才释放）。
- **EVENT_ID**（运行时实参，如 `0/2/16/18`）是 mode 域内的具体 flag 槽编号。不同含义的 handoff 必须用不同 EVENT_ID，复用同 ID 会把"上一块算完通知"与"下一块消费完通知"塞进同一槽 → 后者覆盖前者 / 前者卡住后者。

**负优化/失效根因有三层**：

1. **mode 错配**：Set 用 mode `0x2`、Wait 用 mode `0x4`（或反之）。硬件按 mode 寻址，跨 mode 的 Set/Wait 永不配对 → Wait 永久阻塞。`block_sparse_attention` arch35 路径三个独立 handoff 各有 mode 常量（`MM1_SM_MODE` / `MM2_RE_MODE` / `SM_MM2_MODE`），三者都须编译期 `==4U` 才进 collective 分支，改任一 mode 值须 Set/Wait 同步改。
2. **EVENT_ID 错配或复用**：同一 mode 域内，`V_NOTIFY_C=2` 与 `INTRA_BLOCK_SYNC=2` 这种"跨字面常量名同值"的复用是设计意图（C↔V 双向用同一 mode `INTRA_BLOCK_SYNC` 的不同 EVENT_ID 槽：`C_NOTIFY_V=0` 与 `V_NOTIFY_C=2`），但若把 V→C 的 Set 用了 `C_NOTIFY_V`（=0）而非 `V_NOTIFY_C`（=2），Cube 的 `CrossCoreWaitFlag(V_NOTIFY_C)`（等 2）就永远等不到。`gemm_v3` 的 cvPingPong 双缓冲 × C/V 双向 = 4 路独立槽，flag id（0/2）+ pingpong（0/1）必须严格配对。
3. **分支/任务不配平**：tail 分支、空 sub-core 分支、最后一轮少一块的分支，若一侧进了 `SetFlag` 另一侧没进对应 `WaitFlag`（或反之），flag 槽状态在轮次间不闭合 → 下一轮 Set 撞到上一轮残留 SET 状态 → 死锁或 stale。mode `0x2` collective 下还要求**所有 AIV（含不做真实计算的 AIV1）都参与** acquire/release/InitFreeSlots，否则 AIC 侧 collective Wait 永不满足。

PIPE 参数另有一层硬约束：PIPE 必须匹配数据可见性路径——Cube 侧 `PIPE_FIX`（Fixpipe 写完 L0C→GM）、`PIPE_MTE1`（L1→L0A/L0B 搬完）、Vector 侧 `PIPE_V`（Vector 算完）、`PIPE_MTE2`（GM→UB 搬完）、`PIPE_MTE3`（UB→GM 写完）。Set 的 PIPE 必须是**生产者完成数据的那条 pipe**，Wait 的 PIPE 必须是**消费者要读数据的那条 pipe**。错 PIPE 不会报错但语义失效（数据未真正可见/未真正消费时 flag 已"完成"）。

## 跨算子命中点（算子|类|命中分支 file:line|失效模式）

| 算子 | 类 | 命中分支 file:line | 失效模式 |
|---|---|---|---|
| block_sparse_attention | attention（A5 CrossCore，Cube↔Vector 三段 handoff） | **arch35 regular**：`block_sparse_attention_kernel_arch35_regular.h:559-564`（Cube 侧 `CrossCoreSetFlag<SM_MM2_MODE=4U, PIPE_MTE1>` Set 槽 2/18/3/19/4/20，softmax→mm2 方向）；`:583-584`（Vector 侧 `CrossCoreSetFlag<MM1_SM_MODE=4U, PIPE_V>` Set 槽 0/1，mm1→softmax 方向）；`:587-588`（Vector 侧 `CrossCoreSetFlag<MM2_RE_MODE=4U, PIPE_V>` Set 槽 5/6，mm2→rescale 方向）；`:613-622`（Cube 侧 `CrossCoreWaitFlag<MM1_SM_MODE, PIPE_FIX>` Wait 槽 0/1/16/17 + `CrossCoreWaitFlag<MM2_RE_MODE, PIPE_FIX>` Wait 槽 5/21/6/22）；`:637-639`（Vector 侧 `CrossCoreWaitFlag<SM_MM2_MODE, PIPE_MTE3>` Wait 槽 2/3/4）。**arch35 full_quant 同构**：`block_sparse_attention_kernel_arch35_full_quant.h:577-582 / :601-606 / :631-640 / :655-657`（用 `Arch::FLAG_ID2` 等具名常量替代裸数字，三元组配对同 regular）。**arch22 (A2A3/910B)**：`block_sparse_attention_kernel_regular_arch22.h:630`（Cube `CrossCoreSetFlag<0x2, PIPE_FIX>(qkReady)` Set QK 方向）、`:637`（Vector `CrossCoreWaitFlag(qkReady)` Wait QK）、`:694`（Cube `CrossCoreSetFlag<0x2, PIPE_FIX>(pvReady)` Set PV 方向）、`:712`（Vector `CrossCoreWaitFlag(pvReady)` Wait PV）、`:779-781`（`CrossCoreFlag qkReady{QK_READY_ID=1}` / `softmaxReady{SOFTMAX_READY_ID=2}` / `pvReady{PV_READY_ID=3}` RAII 槽定义，ID 常量源 `block_sparse_attention_kernel_common.hpp:34-36`） | 三方向 mode 错配：改 `SM_MM2_MODE`/`MM1_SM_MODE`/`MM2_RE_MODE` 任一 mode 常量但未同步 Set/Wait 两侧（三者各自闭合，互不复用 mode）；EVENT_ID 复用冲突：regular 用裸数字（0/1/5/6/16/17/21/22/2/3/4/18/19/20）须保证 Set 槽与 Wait 槽逐 ID 对应，Wait 比 Set 多出的 `+16` 偏移（如 Set 0/1 ↔ Wait 0/1/16/17）是 collective mode `4U` 下广播给两 sub-block 的双份 Wait，**不能删也不 能改成单份**；arch22 的 `0x2` mode 与 arch35 的 `4U` mode 是两套不同协议，跨代迁移时 mode 字面量必须重选不能照抄；PIPE 错配：softmax→mm2 的 Set 是 `PIPE_MTE1`（L1 数据就绪）对应 Wait `PIPE_MTE3`（写 GM 后消费），mm1→softmax 的 Set 是 `PIPE_V`（Vector 算完）对应 Wait `PIPE_FIX`（Fixpipe 写），换 PIPE 须 Set/Wait 同步换 |
| gemm_v3 | nn-matmul（GEMM 类，addmm/baddbmm 累加场景，A2A3 GemmV3BaseKernel） | `gemm_v3_base_kernel.h:48-50`（flag 常量定义：`C_NOTIFY_V=0`、`V_NOTIFY_C=2`、`INTRA_BLOCK_SYNC=2`——C↔V 双向用同一 mode `INTRA_BLOCK_SYNC=2` 的不同 EVENT_ID 槽 0/2，mode `2` 与 flag id `2` 同值是巧合非同一概念，勿混）；`:514`（Cube 侧 `CrossCoreWaitFlag(V_NOTIFY_C + cvPingPongFlag)` 等 Vector 把上一块 workspace 写好）；`:523`（Cube 侧 `CrossCoreSetFlag<INTRA_BLOCK_SYNC, PIPE_FIX>(C_NOTIFY_V + cvPingPongFlag)` 通知 Vector L0C→GM 写完可消费）；`:598`（Vector 侧 `CrossCoreWaitFlag(C_NOTIFY_V + cvPingPongFlag)` 等 Cube 出结果）；`:611`（Vector 侧 `CrossCoreSetFlag<INTRA_BLOCK_SYNC, PIPE_MTE2>(V_NOTIFY_C + cvPingPongFlag)` 通知 Cube workspace 已消费完可写下一块）；`:649`（Vector `mTileHalfActual==0` 空分支仍执行 `CrossCoreSetFlag<INTRA_BLOCK_SYNC, PIPE_MTE2>(V_NOTIFY_C + cvPingPongFlag)`——即使本 sub-core 无数据要消费也必须 Set，否则 Cube 下一轮 `WaitFlag(V_NOTIFY_C)` 永不满足） | flag id 错配：C→V 用 `C_NOTIFY_V=0`、V→C 用 `V_NOTIFY_C=2`，写 Set 时用错方向常量（如 Vector→Cube 的 Set 误写 `C_NOTIFY_V`）则对端 Wait 等的是另一个 id → 死锁；mode 复用：`V_NOTIFY_C=2` 与 `INTRA_BLOCK_SYNC=2` 字面同值，误把 `CrossCoreSetFlag<INTRA_BLOCK_SYNC>` 写成 `CrossCoreSetFlag<V_NOTIFY_C>`（mode 位填了 flag id 值）→ 协议彻底失效；cvPingPong 双缓冲（`cvPingPongFlag` 0/1 翻转，`:510 / :524 / :651`）× C/V 双向 = 4 路独立槽，少配一轮（tail 跳过 Set 或 Wait）→ 下一轮 flag 槽不闭合卡死；空 sub-core 分支（`:649`）若为"优化"删掉空 Set，Cube 侧 collective Wait 永不满足 → 507014 |

> 命中点说明：block_sparse_attention 覆盖 arch35（A5，regular + full_quant 两变体，mode `4U` collective）与 arch22（A2A3/910B，mode `0x2` 点对点）两代路径；gemm_v3 覆盖 A2A3（C220，mode `INTRA_BLOCK_SYNC=2`）。共 2 算子，attention + nn-matmul 两类。block_sparse 的 arch35 regular 与 full_quant 是同 mode 同三元组的"裸数字 vs 具名常量"两种写法，改一处须两文件同步（否则两变体行为分叉）。gemm_v3 arch35 子目录（`op_kernel/arch35/gemm_v3.cpp`）不含 CrossCore，A5 路径走高阶 Matmul wrapper 自带同步，本 pattern 在 gemm_v3 上仅 A2A3 路径命中。

## 判据/信号（怎么识别——错误码/现象/精度特征）

**强信号（hang 类，命中本 pattern）**：

- kernel 长时间无输出被 watchdog kill，build/import/Python 构造都正常，卡在实际 kernel 执行阶段，无明确 Python exception。
- 设备报 `507014`（cross-core barrier mismatch）或类似 collective 同步错误。
- 上一阶段误判为"精度脚本坏了"/"模型无法构造"，实际是 kernel 内跨核等待无法完成。
- 改了 `CrossCoreSetFlag`/`CrossCoreWaitFlag` 任一参数（mode/EVENT_ID/PIPE）后从 PASS 变 hang，或从 hang 变另一种 hang。

**弱信号（需结合源码复核）**：

- 部分配置 PASS、部分 hang：tail 分支或空 sub-core 分支单边跳过 Set/Wait（如 gemm_v3 `mTileHalfActual==0` 分支）。
- 双缓冲场景隔轮卡死：cvPingPong 翻转下 4 路槽中少配一轮（gemm_v3 `:510/:524/:651`）。
- 加 `PipeBarrier<PIPE_ALL>` 后从 hang 变"有数值输出但不稳"：可能只是部分 MIX entry 启动，IB/SetFlag 后端在 AIC 侧可能直接返回（arch2201），不证明 flag 真生效（见 AC-016 §2026-07-17）。

**精度信号（少见，flag 半失效致 stale data）**：

- DumpTensor 显示 producer 端值正确，consumer 端读到旧值/0/上一 task 残留——PIPE 错配（Set 的 PIPE 不是数据真正可见的那条）的典型症状。
- 首轮失败第二轮通过——flag 槽残留 SET 状态跨轮污染。

## 规避（怎么不破契约）

1. **mode 改值须 Set/Wait 两侧同步**：block_sparse 的 `MM1_SM_MODE`/`MM2_RE_MODE`/`SM_MM2_MODE` 任一改值，arch35 regular（`:558-564 / :582-589 / :612-623 / :636-640`）与 full_quant（`:576-582 / :600-607 / :630-641 / :654-658`）两文件四处 Set + 四处 Wait 同步改。gemm_v3 改 `INTRA_BLOCK_SYNC`（`:50`）须 `:523 / :611 / :649` 三处 Set 全改。
2. **EVENT_ID 用具名常量不用裸数字**：gemm_v3 的 `C_NOTIFY_V`/`V_NOTIFY_C`（`:48-49`）、block_sparse arch35 full_quant 的 `Arch::FLAG_ID2` 等是正解；block_sparse arch35 regular 仍用裸数字（2/18/3/19...），改动前先映射到具名常量再改，避免"Wait 比 Set 多 +16"这类 collective 双份语义被当冗余删掉。
3. **跨代迁移 mode 须重选**：block_sparse arch22 用 `0x2`（点对点）、arch35 用 `4U`（collective），从 910B 迁 950 时 mode 字面量不能照抄，须按目标代 collective 能力重选；同时 `CrossCoreFlag` RAII 对象（arch22 `:779-781`）的 ID 常量（`QK_READY_ID=1` 等）与 arch35 的 `FLAG_ID*` 是两套命名空间，迁移时 ID 值可保留但 mode 语义须重定。
4. **tail/空分支不得单边跳过 Set/Wait**：gemm_v3 `:649` 的 `mTileHalfActual==0` 空分支必须保留 `CrossCoreSetFlag`——这是 collective 协议的硬合同，删了 Cube 侧 `WaitFlag(V_NOTIFY_C)` 永不满足。block_sparse 的 stackSeq tail、KV 块边界 tail 同理，每个 active task 的每个 K group 都须走完整 Set/Wait 对。
5. **PIPE 须匹配数据可见性**：Cube 侧生产者用 `PIPE_FIX`（Fixpipe）/`PIPE_MTE1`（L1→L0），Vector 侧生产者用 `PIPE_V`/`PIPE_MTE2`/`PIPE_MTE3`；换 pipe（如把 Fixpipe 换 MTE3）须 Set/Wait 同步换。Set 的 PIPE 是"数据就绪的 pipe"，Wait 的 PIPE 是"要消费数据的 pipe"，二者可不同 pipe（block_sparse arch35 的 Set `PIPE_V` ↔ Wait `PIPE_FIX` 即是）但须各属正确侧。
6. **cvPingPong 双缓冲须 4 路全配**：gemm_v3 的 C/V 双向 × ping/pong = `Set<...,C_NOTIFY_V+0>` / `Set<...,C_NOTIFY_V+1>` / `Set<...,V_NOTIFY_C+0>` / `Set<...,V_NOTIFY_C+1>` 四路，每轮每路都要有对应 Wait，少一轮下一轮 flag 槽不闭合。
7. **mode `0x2`/`4U` collective 下所有 AIV 须参与**：1C2V / 多 sub-block 配置下，即使 AIV1 不做真实计算，也要参与 `InitFreeSlots`/`ConsumerAcquire`/`ConsumerRelease`（AC-016 §2026-07-17、`fused_quant_mat_mul_gelu` 教训）；只裁真实计算分支，不裁 collective queue participation。
8. **不得用 arch2201 AIC 侧 IBSet/IBWait 实现 AIC↔AIV handshake**：arch2201 AIC 侧 `IBSet/IBWait` 直接返回不发信号（AC-016 §2026-07-17），换同步后端前先核目标架构实现。

## 关联技巧互引

- **AC-016（mixed-aic-aiv-coreidx-crosscore-hang）**：本 pattern 的母 pattern。讲 MIX AIC/AIV 下 `coreIdx_ = GetBlockIdx() / GetSubBlockNum()` 业务 core id、V2C/C2V flag 配对、workspace handoff 顺序、collective mode `0x2` 的所有 AIV 参与要求、resident-capacity 限制下 hard all-role barrier。本文件聚焦"Set/Wait 三元组本身怎么配平"，AC-016 聚焦"为什么 MIX 整体会挂 + 怎么分诊 ring flag vs global SyncAll"。两文件合看覆盖 CrossCore 同步的全部失效面。
- **AC-037（scalar-setvalue-cross-pipeline-sync）**：同核内 pipe 间 flag（`HardEvent::S_MTE3`/`S_V`/`MTE2_S`）的配平，与本文件的跨核 flag 是同一"flag 槽配平"问题的两个作用域（核内 vs 核间）。block_sparse arch35 regular 的同核 Set/Wait（`:541-556` MTE1_MTE2/M_MTE1/FIX_M 等 `HardEvent::*`）与本文件跨核 Set/Wait 在同一 `InitSyncFlags`/`ReleaseSyncFlags` 函数对里，改一处须两类一起配平。
- **AC-019（vcv-1c2v-tile-split-dynamic-quant）**：1C2V 多 sub-block 下 tile split 与 collective queue participation 的具体落地，与本文件 gemm_v3 的"空 sub-core 分支不得删 Set"（`:649`）是同一硬合同的两种算子形态。
- **AC-028（gm-to-ub-tbuf-mte2-v-event）**：PIPE 选择与数据可见性的底层规则（MTE2→V 的 event 配平），本文件 block_sparse arch35 的 `PIPE_MTE2`/`PIPE_V`/`PIPE_MTE3`/`PIPE_FIX`/`PIPE_MTE1` 选择判据源自同套规则。
