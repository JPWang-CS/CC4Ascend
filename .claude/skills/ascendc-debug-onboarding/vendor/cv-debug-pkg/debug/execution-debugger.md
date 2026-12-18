# 运行/超时调试器

当构建和 import 成功，但执行失败或命令未能返回时，使用本文档。本文档合并了两条子路径：`runtime_error`（命令返回执行错误）和 `timeout_hang`（命令超时或长时间无输出）。

## 适用范围

**本策略负责处理：**

- AI Core Error。
- 非法内存访问或无效地址（illegal memory access / invalid address）。
- pybind import 成功后的 launch/运行时错误。
- 返回 507xxx 或等效的执行错误码（如 `507014`）。
- 验证超时、长时间无输出、死锁、进程挂死。

子类型标记：

- `runtime_error`：命令返回了执行错误。
- `timeout_hang`：命令超过超时阈值或停止产生输出。

**本策略不处理：**

- 执行前的编译/构建/链接/import 失败（→ 交给 `compile-build-debugger`）。
- 命令正常返回且带有数值 mismatch 指标的精度失败（→ 交给 `precision-debugger`）。
- 正确性通过后仅性能门失败。

---

## 路径一：runtime_error（运行时错误）

### 流程

1. 在 `current_task/debug_state.json` 记录 `strategy=execution_debug`，`execution_subtype=runtime_error`；将原始错误摘录保存到 `debug_state.json`。
2. 读取 `references/cv_fusion/knowledge/index/ascendc_index.md`，在运行时/执行分类下选取最多 5 条匹配 pattern。如果前 5 条无法解释失败，最多扩展到 8 条，并在 `debug_state.json` 中写明扩展原因。
3. 检查 launch 契约和执行边界：
   - pybind 参数顺序是否与 kernel 期望一致；
   - tensor shape 和 dtype 是否与 tiling 匹配；
   - tiling 参数（baseM/baseN/baseK、tailM/tailN 等）是否合理；
   - workspace 大小和偏移计算是否正确；
   - kernel launch 的 blockDim 和 kernel type；
   - 明显的 GM/UB 地址越界。
4. 按 runtime signal 做二级分流，但仍留在本策略内：
   - `illegal read/write`、`out of bounds`、`misaligned`、`multi-core overwrite`、`dirty data`：优先选择 `execution / runtime_error / memory_access`。
   - `.dumpi`、`coredump`、`err_pc`、`pc_start`、`plog`、`atrace`：优先选择 `execution / runtime_error / crash_coredump`。
   - 其他 507xxx / AI Core Error：先收集 launch、tiling、workspace 和错误摘录，再决定是否读 L2 pattern。
5. 若错误签名指向内存违规，`ascendc-debug-memcheck` 是下一步的外部工具——**在此记录提示即可，CV 环境未默认安装该工具，除非用户明确要求否则不调用**。
6. 若错误签名指向 coredump，记录 `kernel_name`、`error_device`、`err_pc`、`pc_start`、`.dumpi` 路径和 plog/atrace 摘录；没有 `err_pc` 时先从 atrace/plog 找，不要臆造地址。
7. 只做有证据支撑的改动。
8. 重新运行与本次调试入口一致的验证命令。
9. **写入验证事件后，再读取更多代码或 pattern。**
10. 用结果更新 `debug_state.json`。

### 内存错误信号

当验证输出或外部工具日志出现以下关键词时，不要先套数学精度 pattern：

| Signal | 第一检查方向 |
| --- | --- |
| `illegal read` / `illegal write` | GM/UB/L1 offset、copy length、tail bound、DataCopy blockLen |
| `out of bounds` / `OOB` / `WARNING: out of bounds` | tiling shape、block split、valid rows/cols、padding 区读写 |
| `Multi-core Overwrite` | core ownership、workspace per-core offset、scatter/atomic collision |
| `Misaligned Access` | 32B 对齐、dtype size 变化后的 offset、LocalTensor base |
| `uninitialized` / `dirty data` / NaN 注入后失败 | workspace/output GM 是否所有路径先写后读 |

若用户明确允许使用外部工具，可把 `ascendc-debug-memcheck` 或故障注入作为 heavy evidence。默认路径只记录建议，不直接调用。

### Coredump / dumpi 信号

如果有 `.dumpi`、`err_pc`、`pc_start` 或 `error_device`：

1. 先确认 `kernel_name`，不要只凭 op 名猜测 mix kernel label。
2. 计算崩溃指令地址时用脚本或 shell 计算十六进制：`base_addr + (err_pc - pc_start)`，不要心算。
3. 在 dumpi 中定位 `<{kernel_name}_mix_{error_device}$local>:` 附近和崩溃地址附近，再回溯源码 marker。
4. 分析源码变量来源、类型、边界和值域；不要只解释寄存器。
5. 若 coredump 只证明某条搬运/向量指令异常，仍需回到当前 kernel 的 offset/tiling/shape 契约上修复。

---

## 路径二：timeout_hang（超时/挂死）

### 启动

1. 在 `current_task/debug_state.json` 记录 `strategy=execution_debug`，`execution_subtype=timeout_hang`。
2. **在任何深入排查前**，先追加 hook（见"Required Hook"节）并创建 `current_task/timeout_context.md`。

### timeout_context.md 保存的内容

```
时间：<date -Iseconds>
算子：<op_name>
验证命令：<command>
错误码或症状：<507014 / 长时间无输出 / 死锁>
进程快照（kill 前）：<ps/pstree 或 strace 片段>
初步分类（见下）：<wrapper/build/import/python/kernel/profiler>
```

在做任何代码改动前，先填写该文件；改动完成或确认根因后更新结论。

### 卡住阶段分类

| 阶段 | 典型现象 |
|------|----------|
| `wrapper/precheck` | precheck 命令挂死或无输出 |
| `build` | cmake/make 阶段无输出、进度停滞 |
| `import/pybind` | `import xxx_custom` 后无响应 |
| `python/input` | Python 构造 tensor 或 model 时卡住 |
| `kernel` | launch 后无输出、507014、CPU 空转 |
| `profiler/msprof` | profiler 工具或 msprof 进程未退出 |

分类完成后写入 `timeout_context.md`，并按该阶段对应的排查方向展开。

### 内核执行挂死专项排查

**命令未能返回前，禁止插入 DumpTensor。** 只有命令能正常返回后，才进入精度分析（如发现精度 mismatch，切换到 `precision-debugger`）。

对于 `kernel` 阶段挂死，优先按以下方向排查，不要先改数学公式：

**跨核同步配对**

```
CrossCoreSetFlag / CrossCoreWaitFlag 必须成对
每条执行路径（包括 tail 分支、非活跃核分支）都必须走到匹配的 Flag
先解释业务语义：SetFlag 代表哪份数据/槽位/阶段已就绪，WaitFlag 等待哪个状态。
不要只机械平衡 Set/Wait 次数。
```

CrossCore mode 快速表：

| mode | 语义 | CV debug 重点 |
| --- | --- | --- |
| `0x0` | 同类 core 间 barrier | 所有参与 core 是否都能走到 Set。 |
| `0x1` | 同 AI Core 内两个 AIV 同步 | AIV0/AIV1 早退是否破坏等待。 |
| `0x2` | AIC 与两个 AIV 的 1C2V collective | AIC Set 后两个 AIV 都可 Wait；AIC Wait 通常需要两个 AIV 都 Set。 |
| `0x4` | AIC 与单个 AIV 的 1:1 同步 | 确认等待对象是 AIV0 还是 AIV1，不能套用 1C2V collective。 |

mode `0x2` 特别注意：

```
AIC -> AIV 数据就绪信号：所有 AIV lane 都会感知到。
AIV -> AIC 槽释放信号：必须所有需要参与协议的 AIV lane 贡献，AIC 才能继续。
```

参考案例：本包 `cases/timeout/fused_quant_mat_mul_gelu__mix_aic_aiv_collective_wait.md`——`KERNEL_TYPE_MIX_AIC_1_2` 下 AIV1 未参与 `InitFreeSlots/ConsumerAcquire/ConsumerRelease` 导致 AIC 永远等不到完整释放信号，22/22 全 507014。修复方式：即使只有 AIV0 做实际计算，AIV1 也必须参与队列协议：

```cpp
if ASCEND_IS_AIV {
    wsQueue.InitFreeSlots();           // 所有 AIV
    auto slot = wsQueue.ConsumerAcquire();  // 所有 AIV 等待
    if (GetSubBlockIdx() == 0) {
        vecKernel.Process(slot, ...);  // 只有 AIV0 计算
    }
    wsQueue.ConsumerRelease();         // 所有 AIV 释放
}
```

**MIX AIC/AIV 核心索引**

```
业务逻辑 core id 应使用：
  coreIdx_ = GetBlockIdx() / AscendC::GetSubBlockNum()
不能直接用 GetBlockIdx()，否则 AIC/AIV 会落到不同的 workspace slot 或 flag slot
→ 一侧 SetFlag，另一侧永远 WaitFlag
```

参考案例：本包 `cases/timeout/quant_batch_matmul_v4_gb_dynamic_pergroup__coreidx_crosscore_hang.md`——V→C→V 动态量化 matmul 中 coreIdx 错误导致挂死。

**SetFlag/WaitFlag HardEvent 方向**

| 依赖方向 | 推荐事件 |
|----------|----------|
| AIC FixPipe 写 workspace → AIV MTE2 读 | `PIPE_FIX`（producer）/ `PIPE_MTE2`（consumer） |
| AIV Vector 计算完成 → MTE3 写回 GM | `HardEvent::V_MTE3` SetFlag/WaitFlag |
| MTE2 搬入 → Vector 消费 | `HardEvent::MTE2_V` SetFlag/WaitFlag |

核内 `SetFlag/WaitFlag` 状态规则：

```
UNSET -> SetFlag(type,event) -> SET -> WaitFlag(type,event) consumes -> UNSET
SetFlag 与 WaitFlag 的 HardEvent 类型和 event id 必须完全一致
同一个 event id 可复用，但进入/退出函数时状态应保持一致
```

静态排查时，按 event id 建表：分配位置、HardEvent 类型、每个函数内 Set/Wait 顺序、entry/exit 状态。常见死锁是 WAIT on UNSET、类型不一致、某分支 Set/Wait 少一次，或函数返回时事件状态残留。

`FetchEventID` 只提供小范围事件池。不要在长 inner loop 中持续 Fetch 且不释放/不复用；一旦循环次数超过池大小，事件 id 复用会污染同步状态。固定模式优先使用稳定分配的 event id，或把同步移出内层循环。

**TQue 平衡**

```
AllocTensor / EnQue / DeQue / FreeTensor 必须在每条路径上配对
循环内不要把 AllocTensor/FreeTensor 放到循环外；每次搬运配套分配和释放
```

**循环边界与活跃核早退**

```
检查每个 K group / tail 分支是否都有匹配数量和顺序的 V2C/C2V flag
早退分支（active-core predicate、tail case）不能跳过另一个核仍在等待的 SetFlag
```

**Workspace producer/consumer handoff**

```
workspace 最终结果正确不代表 AIC/AIV 中间消费端看到的数据正确
不要用大量 GlobalTensor::SetValue/GetValue 做主 handoff
优先用 DataCopy/DataCopyPad 写 GM，下游先 DataCopy 到 UB 再计算
```

若确实使用 scalar `SetValue/GetValue`：

- Scalar 写 UB 后再由 MTE3 写回 GM，需要 `HardEvent::S_MTE3`。
- Scalar 写 UB 后由 Vector 消费，需要 `HardEvent::S_V`。
- MTE2 搬入后由 Scalar 读取，需要 `HardEvent::MTE2_S`。
- 这类路径常表现为偶发 stale data 或下一轮任务污染，能返回时再按 precision 的 `pipeline_stale_read` 继续定位。

同步语义不确定时，通过 `ascendc-sync` skill 查阅精确 API 语义。

### 挂死解除后的分支

- 命令能正常返回且输出精度 mismatch → 切换到 `precision-debugger`。
- 返回运行时错误码 → 按 **路径一** 处理。
- 返回全 PASS → 正常结束。

---

## 必需 Hook

执行策略动作前（路径一和路径二均需），向 `current_task/subagent_chain.log` 追加：

```bash
echo "[$(date -Iseconds)] [CHECKPOINT] [SUBAGENT:cv-fusion-debug-agent] [STAGE:阶段三] [HOOK:execution-debugger] [STATUS:triggered] [REASON:subtype=<runtime_error|timeout_hang>;signature=<error_signature>]" >> current_task/subagent_chain.log
```

**若本策略在阶段二（`cv-fusion-ascendc-agent` 内部）使用**，将上行中的 `SUBAGENT` 改为 `cv-fusion-ascendc-agent`，`STAGE` 改为 `阶段二`：

```bash
echo "[$(date -Iseconds)] [CHECKPOINT] [SUBAGENT:cv-fusion-ascendc-agent] [STAGE:阶段二] [HOOK:execution-debugger] [STATUS:triggered] [REASON:subtype=<runtime_error|timeout_hang>;signature=<error_signature>]" >> current_task/subagent_chain.log
```
