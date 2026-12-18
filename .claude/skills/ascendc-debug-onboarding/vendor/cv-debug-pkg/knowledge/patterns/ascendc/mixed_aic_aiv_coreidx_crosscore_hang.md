# AC-016：MIX AIC/AIV 的 coreIdx、counted flag 与同步后端适用性

- 状态：候选
- 创建时间：2026-06-03
- 最近更新：2026-07-18
- 命中次数：7
- 有效修复次数：7
- 误用次数：1
- 适用阶段：AscendC

## 适用场景

AscendC kernel 使用 MIX AIC/AIV 管线，典型结构是 AIV 先做 Vector 预处理并写 workspace，AIC 做 Cube matmul，之后 AIV 再做 Vector 后处理。代码中存在 `CrossCoreSetFlag` / `CrossCoreWaitFlag`，并且 AIC/AIV 需要通过同一 workspace slot 交换数据。

本 pattern 特别适用于 V->C->V 动态量化 matmul、Cube+Vector 多阶段融合、per-group/per-token quantization 这类一轮任务内多次跨核交接的算子。

## 典型现象

- 执行 `scripts/evaluate_ascendc.sh current_task basic` 长时间无输出或被 watchdog kill。
- build 已经完成，Python 入口也能导入，卡在实际 accuracy 运行阶段。
- 没有明确 Python exception，表现像 kernel 挂死。
- 上一阶段 agent 可能误判为“精度脚本坏了”或“模型无法构造”，但实际是 kernel 内跨核等待无法完成。

## 常见原因

MIX AIC/AIV 下 `GetBlockIdx()` 不是业务 task 的稳定 core id。若直接使用：

```cpp
coreIdx_ = GetBlockIdx();
```

AIC 与 AIV 可能会落到不同的 workspace offset、不同的 flag slot 或不同的 task 分配。结果是一侧 `SetFlag`，另一侧在等待并不匹配的 flag；或者 AIC 消费的 workspace 不是 AIV 刚写的 workspace。

在 1C2V / 多 sub-block 配置下，业务 core id 应考虑 sub-block 数：

```cpp
coreIdx_ = GetBlockIdx() / AscendC::GetSubBlockNum();
```

同时，V2C 与 C2V 的 `SetFlag` / `WaitFlag` 必须在每个 active task、每个 K group、每个 tail 分支上严格配对。tail 分支不能让某些 core 跳过生产者 `SetFlag`，而消费者仍进入 `WaitFlag`。

在 mode `0x2` 的 AIC/AIV CrossCore 协议里，还要注意它可能是 collective 语义：AIC 侧一次 `SetFlag` 会广播给同 core 的所有 AIV，而 AIC 侧 `WaitFlag` 可能需要所有 AIV 都完成对应 `SetFlag` 后才释放。即使只有 AIV0 做真实 Vector 计算，AIV1 也不能直接退出整个协议；它至少要参与队列初始化、acquire/release 中的 flag 通知，否则 AIC 下一轮可能等不到完整信号。

### 2026-07-17 证据纠正：不能用导入符号推断 Matmul flag 冲突

仅在 object 中看到 `MatmulCrossCoreSync` 或 CrossCore 模板实例，不能证明当前配置实际执行了对应同步。必须检查目标 CANN 源码中的编译期 position/config guard。已验证的 CANN 9.0 `GM/GM + CFG_MDL` 路径中，Matmul 条件同步属于 mode 4 的 UB/L1 sharing；A/B/Bias 都在 GM 时相关分支为空。因此，早期“高阶 Matmul 内部 mode-2 flag 与自定义 flag 冲突”的解释已撤回，不得继续作为 active 修复依据。

同一证据链还确认了两个独立合同：

1. Ascend910B3/arch2201 的 `IBSet/IBWait` 实现在 AIC 侧直接返回，不能承担 AIC↔AIV handshake。把 timeout 暂时变成“有数值输出”也可能只是部分 MIX entry 启动，不能据此认定 IB 后端有效。
2. 生成的 high-level-Matmul MIX wrapper 在 arch2201 先保留 16 MiB system workspace，再把 `GetUserWorkspace(base)` 传给 custom。host 若只分配 user suffix 会越界；应分配 `16 MiB + user bytes`，且 custom 不得再次偏移。该 workspace 修复是必要合同，但不是本次 hang 的唯一根因。

在上述目标配置下，已验证可用的 D3 协议是四个方向/slot 独立的 mode-2 flag：READY slot0/1 与 FREE slot0/1 不复用 ID；READY 使用 `PIPE_FIX`，FREE 使用 `PIPE_MTE2`。Base `GetSubBlockIdx()` 返回全局 AIV identity 时，还要通过 `% GetSubBlockNum()` 得到本组 lane 0/1。该组合使完整 MIX basic 从 timeout 恢复为 2/2 PASS。

### 2026-07-18 补充：hard all-role barrier 的 resident-capacity 条件

如果所有启动的 MIX role 最终都必须进入一次 hard `SyncAll`，不能只检查 CrossCore flag 是否配平；还必须保证 logical AIC group 数不超过目标可同时驻留的物理 Cube core 数。否则已驻留 group 可全部阻塞在 barrier，尚未调度的 group 无法获得 resident slot 到达同一 barrier，形成稳定 hang。

证据链应同时包含：目标 device properties、`activeAic=N` 返回的正控制、`activeAic=N+1` 且 `slotDepth=1` 的最小失败控制。后者用于排除 two-slot queue 复用。修复必须是 target-specific host/device 共享上限，保持 tile 全覆盖与 `activeAiv=GetSubBlockNum()*activeAic`；不能把某个 SoC 的 core 数写成跨架构通用常量。

注意区分作用域（v1.2 finalize-routing 教训）：CrossCore mode `0x2` 是 **per-AI-Core（AIC↔AIV，core 内）** 作用域，不是跨核 global——所以 AIC↔AIV 的 ring flag（如 0x8/0x9）**不是**跨 8 核死锁源。1C2V/MIX 真正的跨核死锁源往往是**全局 soft `SyncAll(..., usedCoreNum)` 的 block 计数**：实际 AIV block 数 = usedCoreNum × `GetSubBlockNum()`（×2）；1 核时 barrier 早释放（scatter 落到未同步的 out）、8 核时 16 AIV vs count=8 → SyncAll 永不满足 → 507014。排查时务必把 per-core ring flag 与 global SyncAll 分开，不要在 ring flag 上叠补丁；能用交换性 atomic 消掉 phase barrier 则从根上规避（见 AC-033）。

## 排查顺序

1. 先确认卡死阶段：是 build、import、Python 构造、accuracy 运行，还是 profiler。只有卡在 accuracy kernel 运行时才优先套用本 pattern。
2. 检查 `coreIdx_` 计算是否使用 `GetBlockIdx() / GetSubBlockNum()`。
3. 检查 workspace base 是否按业务 core id 分区，例如 `wsBase = workspace + coreIdx_ * WS_PER_CORE`。
4. 检查 V2C 与 C2V flag id 是否一一对应，不要同一轮复用多个含义。
5. 检查所有分支是否都执行相同数量的 `SetFlag/WaitFlag`。
6. 检查 pipe 类型是否与数据路径相符，例如 AIV 写 GM 后通知 AIC 消费时，不能缺少覆盖 MTE3 可见性的 barrier。
7. 若上述参与数、slot 和分支配对均满足但仍 timeout，检查目标 CANN 源码的实际条件分支；导入符号不是 active flag 占用证据。
8. 评估替代同步后端前，先核目标架构实现。arch2201 AIC 侧 `IBSet/IBWait` 不发信号，不能用于 AIC↔AIV handshake。
9. 若 generated MIX wrapper 使用 system/user workspace 分层，host 必须分配完整 system prefix 与 user suffix，并确认只偏移一次。
10. 若 kernel 末端有 hard all-role barrier，用 `activeAic=physicalCubeCores` 与 `+1` 的 slotDepth=1 控制核对 resident capacity；host launch 与 device tiling 必须使用同一 target cap。
11. 只有卡死消失且确认完整 MIX entry 都已启动后，才进入 DumpTensor 或分层精度 debug。

## 修复清单

1. MIX kernel 的业务 core id 使用：

   ```cpp
   coreIdx_ = GetBlockIdx() / AscendC::GetSubBlockNum();
   ```

2. workspace 按业务 core id 分区，AIC/AIV 使用同一个 `wsBase_`。
3. 对每个 V->C->V 阶段建立明确协议：
   - AIV 生产 A/B/scale workspace；
   - AIV 完成写入和必要 barrier；
   - AIV `CrossCoreSetFlag(V2C)`；
   - AIC `CrossCoreWaitFlag(V2C)`；
   - AIC 写 partial；
   - AIC `CrossCoreSetFlag(C2V)`；
   - AIV `CrossCoreWaitFlag(C2V)`；
   - AIV dequant/writeback。
4. 每个 K group 都走完整协议，不要只在首尾组执行部分 flag。
5. 在 `KERNEL_TYPE_MIX_AIC_1_2` 中，如果只有 AIV0 做实际计算，AIV1 仍需参与 mode `0x2` 的 `InitFreeSlots`、`ConsumerAcquire`、`ConsumerRelease` 等队列信号。
6. 对 two-slot C2V handoff，READY/FREE × slot0/slot1 使用四个不同的 mode-2 flag；不要双向复用同一 ID。AIV identity 要先收敛为本组 lane 0/1。
7. 不得在 arch2201 上用 AIC 侧 `IBSet/IBWait` 实现 AIC↔AIV handshake。
8. generated wrapper 若要求 system workspace，host 分配完整 prefix+suffix；kernel 接收已偏移 user pointer 时不得二次偏移。
9. 修复后先跑 basic accuracy，确认完整 MIX 命令能稳定返回，再处理精度误差；返回 FAIL 只证明 hang 已解除，不代表数值正确。
10. hard all-role barrier 场景下，active AIC group 数不得超过该 profile 的物理 Cube resident 容量；target-specific cap 采用后仍须跑大 shape 与 authoritative all。

## 反例和不适用场景

- 如果命令卡在 build 或 Python import，本 pattern 不是第一嫌疑。
- 如果 kernel 是纯 AIC 或纯 AIV，没有 CrossCore flag，本 pattern 不适用。
- 如果只有某些 case 精度失败但命令能返回，先按精度 pattern 处理。

## 证据来源

- `history_tasks/quant_batch_matmul_v4_gb_dynamic_pergroup`（2026-06-03）：basic accuracy 初始 timeout。接管后按 MIX AIC/AIV core id、V2C/C2V flag 配对和 workspace handoff 顺序排查，最终恢复到 22/22 accuracy PASS。
- 详细过程参考 `agents/docs/quant_batch_matmul_v4_gb_dynamic_pergroup_debug_trace.md`。
- `history_tasks/fused_quant_mat_mul_gelu`（2026-06-03）：all 验证出现 22 个 case 全部 timeout / 507014。最终确认 `KERNEL_TYPE_MIX_AIC_1_2` 中 mode `0x2` 的 workspace queue 需要所有 AIV 参与 `SetFlag/WaitFlag` 协议；AIV1 即使不做 GELU 后处理，也必须参与 acquire/release。修复后 all 22/22 PASS。
- `history_tasks/quant_grouped_matmul_inplace_add_tc_perchannel`（2026-06-09）：valid-only AIV consumer patch（仅 `subValidM>0` 的 AIV acquire/release，且只 AIV0 `InitFreeSlots`）导致 300s timeout / cross-core barrier mismatch。恢复历史 1C2V all-AIV collective queue 规则后 basic 2/2 PASS，并在后续 MTE2_V 修复后 all 22/22 PASS。结论：`subValidM` 只能裁剪真实 dequant/writeback，不能裁剪 collective queue participation。
- `knowledge/reports/grouped_matmul_finalize_routing_a8w8_pertoken_v1.2_20260623_curation.md`（候选 6，2026-06-23）：v1.2 一度怀疑 ring flag 跨 8 核死锁；经 ascendc-dev-knowledge 确认 mode-0x2 为 per-core 作用域，真正死锁源是全局 soft SyncAll 的 block 计数（×GetSubBlockNum），改交换性 atomic + 删 SyncAll 后解决。
- `knowledge/reports/gemm_sigmoid_scaling_residual_add_custom_20260716_curation.md`（2026-07-16）：保留为历史审计记录；其中“Matmul mode-2 冲突 + IB fallback 有效”的新增解释已被后续目标源码证据撤回。
- `knowledge/reports/gemm_sigmoid_scaling_residual_add_custom_20260717_curation.md`（2026-07-17）：installed source 证明 current GM/GM CFG_MDL 的 Matmul mode-4 UB/L1 条件分支不活跃，且 arch2201 AIC `IBSet/IBWait` 直接返回。四个方向/slot 独立 mode-2 flag、local AIV lane 映射与完整 workspace 合同使 full MIX basic 2/2 PASS；该证据纠正了 2026-07-16 的 stale claim。
- `matmul_sigmoid_sum_custom`（2026-07-18）：修复 logical-slot OOB 并采用 READY/FREE×slot 独立 id 后，重复 mode-0x2 定点诊断可返回；恢复 24 AIC 时，Ascend910B3 上 activeAic=20 返回而 slotDepth=1 的 activeAic=21 挂起，设备报告 20 Cube/40 Vector。获批 target-specific 20/40 cap 后，最终 source/profile 匹配的 authoritative all 22/22 PASS。
