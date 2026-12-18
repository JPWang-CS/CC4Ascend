# vcv_workspace_datacopy_handoff (AC-017) — V↔C 跨阶段 workspace 交接避免标量 GM SetValue/GetValue

> Cube+Vector 融合 kernel 的 V→C→V 多阶段路径上，跨 V/C 阶段共享的中间数据（动态量化后的 A/B int8、per-token/per-group scale、partial int32、mask、metadata、跨核 V0 中间结果）以**逐元素 `GlobalTensor::SetValue/GetValue`** 作为主 handoff 通路。host 侧最终 dump 的 workspace 看起来全对，但 AIC/Cube 实际消费阶段或下游 dequant 看到的是 stale 数据——上一组 scale、上一 K group、上一 N block 或上一 task 的残留。本质是标量 GM 通道在**高频跨阶段交接**下既无批量可见性合同、又夹带 scalar↔MTE/Cube 的隐式跨流水依赖，系统性地把"最终一致"伪装成"消费点一致"。

## pattern 本质（根因）

失效根因有三层，分别落在数据通道、可见性合同与调试假象上。

**第一层：`GlobalTensor::SetValue/GetValue` 是标量接口，不适合做高频跨阶段 handoff 主路径。** 单次 `SetValue`/`GetValue` 走标量 GM 访问，逐元素往返。当 V 阶段要把量化后的 B int8、S1/S2 scale 写进 GM workspace 供 C 阶段消费，再用循环逐元素 `SetValue` 写满一个 tile，会形成「N×M 次标量 GM 写」的密集序列：每次写都经 scalar pipe 落到 GM，consumer 侧（AIC Cube 或下一轮 AIV dequant）何时能看到全部写完，没有批量合同可循。这与 `DataCopy`/`DataCopyPad` 一次搬一个完整 tile、配一次 HardEvent/CrossCore 同步的语义完全不同——后者是"一块数据的可见性合同"，前者是"一堆零散标量各自落盘"。

**第二层：标量 GM 读写夹带隐式跨流水依赖。** `SetValue`/`GetValue` 由 scalar pipe 发起，而消费侧是 Cube（MMAD 走 FIX/L0 路径）或下一轮 Vector/MTE。这天然是跨流水可见性问题（与 AC-037 同源）：scalar 写 GM → AIC/Cube 读，需要 `S_FIX`/`S_MTE3` 类合同；下一轮 MTE2 把这块 GM 搬回 UB → scalar `GetValue` 读，需要 `MTE2_S`。但开发者用标量 GM 循环时，常以为"GM 全局可见，写完下一个 stage 自然能读到"——程序顺序假设在跨流水场景不成立。结果：host 在 kernel 全部执行完后 dump GM，所有写都已落盘且流水已排空，dump 全对；而 kernel 执行中，AIC 在某个 K group 切换点读 B workspace，读到的可能是上一 group 的尾数据或零值。

**第三层：调试假象——host-visible ≠ consumer-visible。** 这是本 pattern 最具误导性的特征。分层 debug 时若只比对最终 output，会看到 quant/scale/Cube 公式"似乎"对，从而错误地去改 Cube 公式或 dequant。真正判据是**分层 dump 中段 workspace**：

```
P_ws != A_ws @ B_ws            # Cube 消费路径看到的不是最终 dump 的 A/B
out != P_ws * s1 * s2 + bias    # dequant 读了上一组 S1/S2
```

错误签名是**系统性残留**而非随机噪声，典型可被一组 stale scale 解释：

```
wrong = p_cur * s1_cur * s2_prev + bias      # s2 慢一拍（上一 N block 的 scale）
wrong = p_cur * s1_prev * s2_cur + bias      # s1 慢一拍（上一 token 的 scale）
```

**与相邻 pattern 的边界**：AC-005 关注纯 MTE 链（GM→UB→GM 连续搬运）缺定向 fence；AC-037 关注 scalar `SetValue/GetValue` 参与 UB 内流水交接缺 `S_MTE3`/`S_V`/`MTE2_S`。本 pattern 是二者在「V→C→V 多阶段 workspace」结构上的复合形态——既不是纯 MTE 链，也不是单流水标量，而是跨 V/C stage 的**标量 GM 通道**被当主 handoff，必须从数据通道层面换成批量 DataCopy，仅在「真正只写少量 debug 标量且不被高速消费」时才允许保留 `SetValue`。

## 跨算子命中点（全 manifestations）

| 算子 | 类 | 命中分支 file:line | 当前态 | 失效/规避形态 |
| --- | --- | --- | --- | --- |
| dense_lightning_indexer_kl_loss_grad | attention（A5 CV 融合 regbase，AIC+AIV paired，MIX_AIC_1_2） | `op_kernel/dense_lightning_indexer_kl_loss_grad.cpp:55`（`KERNEL_TYPE_MIX_AIC_1_2`）；handoff 同步 `op_kernel/arch35/dense_lightning_indexer_kl_loss_grad_kernel_base.h:403-494`（`CrossCoreSetFlag/CrossCoreWaitFlag` 配对：`SYNC_C3_TO_V3_FLAG`/`DETER_TO_FIX_SYNC_FLAG`/`SCATTER_CUBE_SYNC_FLAG`） | **规避态** | 跨阶段 V↔C 共享走 CrossCore flag 配对 + workspace GM，未发现标量 GM SetValue 循环作主 handoff；`SetValue/GetValue` 仅见于 UB 标量与索引 metadata 读取，非高频 handoff 主通道 |
| kv_quant_sparse_flash_attention | attention（A5 arch35，IS_SPLIT_G 路径 V0 结果出核 GM 跨核交接） | V0 workspace 声明 `op_kernel/arch35/kv_quant_sparse_flash_attention_kernel_mla.h:108`（`BuffersPolicy3buff<GM, CROSS_CORE_SYNC_BACKWARD> v0ResGmBuffers`）；V 侧批量写 `op_kernel/arch35/kv_quant_sparse_flash_attention_service_vector_mla.h:544`（`CopyOutKvUb2Gm`）→ `:431`（`DataCopy(v0ResGmTensor[...], antiKvTensorAsB16, dataCopyParams)`）；V 侧排空 `:483-484`（`CrossCoreSetFlag/WaitFlag<MTE3>(15)`）+ `:489`（`v0ResGm.SetCrossCore()`）；C 侧消费 `op_kernel/arch35/kv_quant_sparse_flash_attention_service_cube_mla.h:237`（`v0ResGm.WaitCrossCore()`）→ `:239`（`DataCopy(dst, v0ResGmTensor, Align16Func(s2RealSize)*dSize)`），MTE1/MTE2 反向依赖 `:234-241` | **规避态** | IS_SPLIT_G 跨核 V0 handoff 已走「UB 形成 tile → DataCopy 写 GM → CrossCore flag 排空 → 对岸 WaitCrossCore → DataCopy 读回 L1」的批量合同，**非**标量 GM 循环；本算子是 AC-017 规避态的真实范例 |
| (历史修复源) quant_batch_matmul_v4_gb_dynamic_pergroup | matmul（动态量化 per-group B） | 见 ascendc-debug 原始 pattern `vcv_workspace_datacopy_handoff.md` 证据节（`history_tasks/quant_batch_matmul_v4_gb_dynamic_pergroup`，2026-06-03） | **已修复** | B/S1/S2 经标量 GM 路径时 host-visible workspace 正确但 Cube/dequant 消费 stale；改为 UB 形成数据 + `DataCopy` 写入/读取后 22/22 PASS。**本仓无该算子源码**，仅作为负修复历史证据保留 |

覆盖：2 attention 算子（compliant exemplar）+ 1 matmul（历史负修复源，本仓无源码）。manifests 经真实源码 trace：当前仓内两个 attention 算子的 V↔C workspace handoff 均已是规避态（DataCopy + CrossCore/flag 合同），未发现标量 GM SetValue 循环作主 handoff 的违规实例——故本 pattern 文件以「规避态范例 + 根因 + 判据」呈现，违规 file:line 不编。

## 判据信号

精度特征（强信号）：

- **分层 debug：`A_ws/B_ws` 与 reference 一致，但 `P_ws != A_ws @ B_ws`**——Cube 实际消费的 A/B 不是最终 dump 的 A/B，handoff 通道在消费点不可见的最强证据。
- **`P_ws` 与 `A_ws @ B_ws` 一致，但 `out != P_ws * s1_cur * s2_cur + bias`**——dequant 读到上一组 S1/S2，scale 跨阶段 stale。
- **误差可被一组 stale scale 系统性解释**：`wrong = p_cur * s1_cur * s2_prev + bias` 或 `wrong = p_cur * s1_prev * s2_cur + bias`，而非随机噪声——上一组/上一列/上一 K group 残留的指纹。
- **host 侧最终 workspace dump 全对，但单算子 output 错**——"host-visible 正确、consumer-visible 错"的对偶签名，本 pattern 区别于纯 quant 公式错误的关键。
- **构造 case / 小 shape 通过，repeated K group / 多 N block / 多 task 复用 workspace 时复现**——构造 case 流水深度固定恰好踩对拍序，复杂 case 拍序漂移暴露标量通道不可靠。
- **跨核 split-G reduce 路径系统性偏差、首拍错位**（kv_quant 类）——V0 跨核 workspace 标量交接时，对岸核读到上一 partial 的残留。

排除信号（不是本 pattern）：

- 源 reference 本身错误，或 pybind debug dump 有 `storage_offset` 错误 → 先修 debug 工具，不是 handoff 问题。
- 错误集中在非 32B 对齐尾写回丢字节 → AC-008（DataCopyPad blockLen 字节对齐）。
- 纯 GM→UB→GM 连续搬运首拍全 0/慢一拍，无标量介入 → AC-005（MTE 链 fence）。
- scalar `SetValue/GetValue` 在 UB 内参与 MTE/V 交接缺 `S_MTE3`/`S_V`/`MTE2_S` → AC-037（单流水标量同步）。
- 多 task 边界 UB 复用 MTE3 写回缺反向依赖 → AC-012。
- 索引 metadata 的零星 `GetValue`（`actualSeqLengthsGm.GetValue`、`blockTableGm.GetValue`、`topKGm.GetValue`）→ 低频、非 tile 主通道，按 AC-037 单点查同步即可，不触发本 pattern。

误用信号（修复方向错误）：

- 看 host dump 全对就回去改 Cube 公式 / dequant 公式 → 根因在 handoff 通道，改公式无效。
- 把标量 GM `SetValue` 改成标量 UB `SetValue` 再 CopyOut，但 CopyOut 前仍缺 `S_MTE3` → 退回 AC-037，根因未除。
- 加 `PipeBarrier<PIPE_ALL>()` 当万能补丁 → 不建立批量可见性合同，stale 不消失。

## 规避

数据通道层（首选，从根上消除标量 GM handoff）：

1. **跨 V/C 阶段共享数据优先在 UB 内形成完整 tile/vector**。动态量化的 B int8、S1、S2、partial int32、mask 等，先在 UB 里用 Vector 指令算完整 tile，再一次性 `DataCopy`/`DataCopyPad` 写入 GM workspace——把"N 次标量 GM 写"换成"1 次批量 tile 写"，可见性合同从一堆零散标量收敛到一次 DataCopy。范例见 `kv_quant_sparse_flash_attention_service_vector_mla.h:420-432`（`CopyOutKvUb2Gm`：UB antiKv → `DataCopy` 写 `v0ResGmTensor`）。
2. **下游消费 scale/V0 时，先用 `DataCopy` 把 workspace 拉回 L1/UB，再用本地数据参与运算**，不要逐元素 `GetValue` 读 GM 参与 Cube/Vector 运算。范例见 `kv_quant_sparse_flash_attention_service_cube_mla.h:237-241`（`WaitCrossCore` → `DataCopy(dst, v0ResGmTensor, ...)` → `MTE2_MTE1` 反向依赖）。
3. **真正只写少量 debug 标志、且不被 AIC/AIV 高速消费的标量**，仍可保留 `SetValue`——本 pattern 不反对标量接口本身，反对把它用作高频跨阶段主通道。

可见性合同层（即使批量 DataCopy 也要补同步）：

4. **跨核 handoff 用 `Buffer<GM, CROSS_CORE_SYNC_BACKWARD>` + `SetCrossCore/WaitCrossCore` 配对**，不要裸 GM tensor 配手工 flag。范例见 `kv_quant_sparse_flash_attention_kernel_mla.h:108`（声明）+ `service_vector_mla.h:489`（`v0ResGm.SetCrossCore()`）+ `service_cube_mla.h:237`（`v0ResGm.WaitCrossCore()`）。
5. **同核 V↔C handoff 用 `CrossCoreSetFlag/CrossCoreWaitFlag` 按流水定向配对**（C3→V3 / DETER→FIX / SCATTER_CUBE 等具名 flag），不靠程序顺序。范例见 `dense_lightning_indexer_kl_loss_grad_kernel_base.h:403-494`。
6. **MTE1/MTE2 读写同一 L1 buffer 的反向依赖必须显式 SetFlag/WaitFlag**，避免 LoadB 与 V0 搬入争用 L1。范例见 `service_cube_mla.h:234-241`（`MTE1_MTE2` Wait 后再 DataCopy，DataCopy 后 `MTE2_MTE1` Set/Wait）。
7. **V→C 切换点（K group 边界、N block 边界、task 边界）是高发漏同步点**，必须显式 fence。`kv_quant` 在 IS_SPLIT_G 分支补 `CrossCoreSetFlag/WaitFlag<MTE3>(15)`（`service_vector_mla.h:483-484`）正是此例。
8. **scalar `SetValue/GetValue` 仍存在的边角路径**，按 AC-037 配 `S_MTE3`/`S_V`/`MTE2_S`——换通道后残留的标量读写，纪律与 AC-037 一致。

验证纪律（分层 debug，不只看最终 output）：

9. **建立分层 debug**：`A_ws`、`B_ws`、`S1_ws`、`S2_ws`、`P_ws`、`out` 各层单独 dump，与 torch reference 同层结果逐层比对。
10. **分层判据**：
    - `A_ws != a_ref` → A quant 或 A workspace 写入错；
    - `B_ws != b_ref` → B quant 或 B workspace 写入错；
    - `A_ws==a_ref && B_ws==b_ref` 但 `P_ws != p_ref` → Cube 消费 handoff 或 AIC 读取布局错（本 pattern 强信号）；
    - `P_ws == p_ref` 但 `out != out_ref` → dequant / scale 读取 / bias / 输出写回错（本 pattern 第二强信号）。
11. **改后用分层 debug 复验，而不是只看最终 output**——最终 output 过不等于 consumer-visible 对。

边界识别（何时本 pattern 不触发）：

- 单阶段 kernel（无 V→C→V 跨阶段）→ 无跨阶段 handoff，不适用。
- 跨阶段共享数据已走 `TQue`/`Buffer<...,CROSS_CORE_*>` 协议（AllocTensor→DataCopy→EnQue→DeQue→Compute→Free 或 SetCrossCore/WaitCrossCore）→ 生命周期强制 MTE2↔V/MTE3 排序，标量通道已消除（本仓两 attention 算子均属此态）。
- 只写少量 debug 标志、且不被高速消费 → 保留 `SetValue` 不触发本 pattern。

## 关联技巧互引

- **AC-037 scalar_setvalue_cross_pipeline_sync**：本 pattern 的标量同步纪律来源。AC-017 是标量 GM 通道在 V→C→V 多阶段被当主 handoff 的复合形态，AC-037 是单流水内 scalar↔MTE/V 的 HardEvent 配对。换通道后残留的标量读写按 AC-037 配 `S_MTE3`/`S_V`/`MTE2_S`，两者纪律同源、范围不同。
- **AC-005 gm_forward_fence_sparse_attention**：纯 MTE 链（GM→UB→GM 连续搬运）缺定向 fence。AC-017 的批量 DataCopy 替换标量后，剩余的 GM→UB→GM 中转段按 AC-005 补 `MTE2_MTE3`/`MTE3_MTE2`/`FIX_MTE2`。两者常在同一 V→C→V kernel 内叠加：标量通道换 DataCopy（AC-017）+ DataCopy 链补 fence（AC-005）。
- **AC-008 datacopypad_blocklen_byte_alignment**：DataCopyPad 写回的字节对齐。AC-017 的"批量 DataCopy 写 GM workspace"若写回 per-row scale fp32 / 量化 int8 尾块，须按 AC-008 验 blockLen 字节对齐，否则换通道后又踩字节截断。
- **AC-012 multi_task_pipeline_drain**：MTE3 异步写回 UB 复用缺反向依赖。AC-017 的多 task 复用 workspace 场景，task 边界的 UB 复用按 AC-012 配 `MTE3_V`，跨阶段 handoff 的 GM 通道按 AC-017 换批量。
- **techniques/X02-cube-vector-crosscore-handshake**：跨核 AIC↔AIV flag 配对。AC-017 的 `kv_quant_sparse_flash_attention` IS_SPLIT_G 路径 V0 跨核交接，既涉核间 handshake（X02 的 `CROSS_CORE_SYNC_BACKWARD` + `Set/WaitCrossCore`）又涉标量 GM 通道规避（AC-017），改 handoff 时两维都要查。
- **techniques/X03-multi-buffer-pingpong**：多槽 UB ping-pong。AC-017 的"UB 内形成完整 tile 后批量写 GM"可叠 X03 的多槽范式，tile 落不同 UB slot 配不同 event id，循环外统一 Set/Wait。
- **techniques/X16-ub-workspace-formulaic-budget-bank-conflict-avoidance**：UB 槽位预算与 bank conflict。AC-017 把标量 GM 往返收敛到 UB tile，须按 X16 算 UB 预算与 bank 分布，避免新增 tile 引入 bank conflict 抵消收益。
- **techniques/X24-kv-merge-key-as-value-shared-buffer**：地址/槽位同源的物理复用。AC-017 消除标量 GM handoff 的极端形态是 X24 的「prev/cur 共址共用 UB 队列 + 共享 flagid」——把跨阶段共享数据从 GM 中转折叠到 UB 同址，从根上消掉 GM 往返，是 AC-017 的结构性规避方向。
