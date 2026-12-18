# KV merge / 复用 key 作 value / 共享 buffer（X24）

## 本质：硬件为什么需要 + 数学/算法原理 + 为什么有效（深挖）

本簇把两种**物理地址复用**合并为同一优化思想：把语义上独立的两份输入/输出，按"地址同源"或"槽位同源"折叠到同一块 UB/L1 寄存器资源上，省掉一份搬运或一份峰值占用。两条子机制各自独立，但共享同一硬件动机——**片上存储是 tile 上限的硬约束**，任何省下的 UB/L1 字节都直接转化为更大的 headDim/Seq tile 与更少的 GM 往返。

### 子机制 A：key-as-value（KV merge）——GM 地址同源

数学前提：在某些 attention 语义里 `V ≡ K`（最典型是 RingAttention/PaddingAttention 的 KV merge 场景，或稀疏注意力里 value 不单独提供）。此时 `dV = dK`，前向读 V 即读 K，反向算 dV 即算 dK，输出也可合并到同一个 `dK` 输出张量。

硬件动机：

- attention 前向/反向的 V 是一份独立的 GM 加载，占一份 L1 baseK/baseN 矩阵槽与一份 GM→L1 带宽。若 V 与 K 同地址，**省掉一次完整的 GM 读 V**，且反向省掉一份 selectedV workspace 与一次 dV 归并写出。

数学/算法原理：

- 前向：`P = softmax(Q·K^T)`，`O = P·V`。当 `V == K`，`O = P·K`，V 的 GM 加载与 L1 槽可由 K 的加载复用（offset 同源）。
- 反向：`dV = P^T · dO`，`dK = dQ^T... + P^T·dO 的另一分解`。当 `V == K`，`dV` 与 `dK` 指向同一输出，Post 阶段把 `dV` 的 cast/写出路径整体短路掉（模板参数 `CAST_DV=false`），`dimDv` 直接复用 `dimDk`。

判定无歧义性：tiling 用 `valueStorageShape == nullptr`（即调用方未提供 value tensor）作为唯一开关，不存在"提供了 value 但语义上 K==V"的歧义路径——若调用方误判 K==V 而仍传入独立 value，算子按正常双输入走，不会错。

### 子机制 B：prev/cur 双输入共用 UB 队列 + 共享 flagid

数学前提：RingAttention 的 update 步骤对每个 KV chunk 要合并"上一轮(prev)的 softmax_max/sum/attn_out"与"本轮(cur)的 softmax_max/sum/attn_out"——六份标量/张量输入（prev max、prev sum、prev attn、cur max、cur sum、cur attn）两两同型同尺寸。

朴素的"六输入六队列"实现要为 prev 与 cur 各开独立 `TQue`，每对 prev/cur 各占一份 UB + 一对 MTE2→V 的 `HardEvent` flag。这会让 softmax 侧 UB 峰值翻倍、flag 占用翻倍。

为什么有效（深挖）：

1. **prev 与 cur 在同一轮计算里同时需要、同时消费**——prev 用于计算 `scale_prev = exp(prev_max - merged_max)`，cur 用于 `scale_cur = exp(cur_max - merged_max)`，二者在同一组 Vector 指令里成对出现（`Max/Mul/Sub` 都带 `[softmaxEleNumLoop]` 偏移做双操作数）。把二者打包进**同一个 LocalTensor 的前/后半段**，让一次 `DeQue` 同时把 prev 与 cur 拿到手，省一对 flag 同步、省一份队列元数据。
2. **共享 flagid 不冲突**：prev 与 cur 在同一轮里是"同一次搬入"的两个 DataCopyPad，落到同一 buffer 的不同 offset。它们共享 `EnQue` 的一次 flag 通知（`prevCurSoftmaxMaxInQueue.EnQue` 一次即同时释放 prev 半段与 cur 半段），不需要两套 V_MTE2 flag。代码注释直写 `// cur和prev共用一个flagid`（arch35 sbh.h:48）与 `// prev和cur共用flag`（arch35 sbh.h:125）。
3. **big-O 减半**：softmax 侧 UB 占用从 `softmaxQueueNum_prev + softmaxQueueNum_cur` 折半到 `softmaxQueueNum × doubleBufferNum`，其中 `doubleBufferNum=2` 正是 prev+cur 的打包槽位数。attn 侧同理。省下的 UB 直接回流给 `headDimLoop` / `seqNumLoop` 的 tile 放大。

### 为什么"地址/槽位同源"是一条独立的优化轴

它和 X21（多槽 task 级乒乓）的区别：X21 是"同一份 buffer 在时间维度轮转复用"（不同轮次），本簇是"同一轮次内两份语义独立但可证同源的输入空间共址"。前者要解决跨核 stall，后者要解决 UB 峰值与 GM 重复搬运。两者可叠加（ring_attention_update 同时是 X21 软流水载体与本簇的 prev/cur 共址载体），但优化目标正交。

---

## 跨算子呈现

> 本簇 cluster（127 算子版）`ops_covered` 只列 `sparse_flash_attention_grad`，`ring_attention_update` 不在 ops_covered 但其 prev/cur 共址是子机制 B 的唯一载体且全分支 trace 命中，作为相关实现保留入表（不丢已验证内容）。

| 算子 | 类 | arch | 本算子呈现/变体 | 触发条件 | file:line |
|---|---|---|---|---|---|
| sparse_flash_attention_grad | attention | A2A3（KV merge 仅 A2A3；A5 见下"未实现"说明） | KV merge 复用 key 作 value：value 在 op_def 为 `OPTIONAL`（def.cpp:73-74），tiling 以 `valueStorageShape == nullptr` 判定（bs1_basic.cpp:501-502），`kvMerge` 编码进 TilingKey（bs1_basic.cpp:336），kernel 侧 `if constexpr (KV_MERGE)` 在 Post 阶段把 `SparseFlashAttentionGradPost` 的 `CAST_DV` 模板参数置 `false`（bs1_basic.h:34 常量定义 / :412-417 / :602-607 分支），短路 dV 的 cast/写出路径；`dimDv` 直接取自 `dimDk`（valueShape 回退到 keyShape，bs1_basic.cpp:503）；Post 模板以 `CAST_DV` 作第 3 个非类型模板参数（post.h:20-22），`if constexpr (CAST_DV)` 守门 dV cast（post.h:186） | value=null 的 KV merge 场景（调用方不传 value tensor） | op_def: attention/sparse_flash_attention_grad/op_host/sparse_flash_attention_grad_def.cpp:73-74（value OPTIONAL）；TilingData 字段: attention/sparse_flash_attention_grad/op_host/sparse_flash_attention_grad_tiling.h:125（`kvMerge`）；判定与 shape 回退: attention/sparse_flash_attention_grad/op_host/arch22/sparse_flash_attention_grad_tiling_bs1_basic.cpp:501-503；TilingKey 编码: bs1_basic.cpp:336；set 进 TilingData: bs1_basic.cpp:620；kernel 常量: attention/sparse_flash_attention_grad/op_kernel/arch22/sparse_flash_attention_grad_bs1_basic.h:34；kernel 分支: bs1_basic.h:412-417 / :602-607；Post 模板: attention/sparse_flash_attention_grad/op_kernel/arch22/sparse_flash_attention_grad_post.h:20-22（CAST_DV 模板参数）、:186（CAST_DV 守门） |
| sparse_flash_attention_grad（A5 / arch35） | attention | A5 | **KV merge 未实现**：cluster `arches:[A2A3,A5]` 标的是算子双架构存在性，非 KV merge 技巧双架构可用。arch35 regbase tiling 用 `GetInputShape(VALUE)`（**非** Optional）取 valueShape（bs1_regbase.cpp:384），无 `kvMerge` 判定；arch35 kernel 全目录（op_kernel/arch35/）grep `KV_MERGE`/`kvMerge`/`CAST_DV` 均空。即 A5 路径强制要求 value 输入，KV merge 语义在 A5 当前不支持 | value 必须传入（A5 无 KV merge 通路） | 未 trace 到 KV merge 机制；arch35 valueShape 取值: attention/sparse_flash_attention_grad/op_host/arch35/sparse_flash_attention_grad_tiling_bs1_regbase.cpp:384（`GetInputShape(VALUE)->GetStorageShape()`，非 Optional）；arch35 kernel 目录无 KV_MERGE 符号 |
| ring_attention_update | attention | A2A3 / A5 | prev/cur 双输入共用 UB 队列 + 共享 flagid：softmax_max / softmax_sum / attn_out 三组 prev+cur 各打包进**一个** LocalTensor，cur 落在 `[softmaxEleNumLoop]` / `[attnEleNumLoop]` 偏移处；一组 `prevCur*InQueue` 用单次 `EnQue` 同时释放 prev 与 cur 半段；softmax 队列数 `softmaxQueueNum=6`（A2A3）/ `4+2`（A5）、attn 队列数 `attnQueueNum=3`（A2A3）/ `2+1`（A5），其中 `+2`/`+1` 即 prev+cur 打包槽位 | 全分支（prev/cur 合并是 update 步骤的本质语义，无条件命中） | A2A3 kernel: attention/ring_attention_update/op_kernel/ring_attention_update.h:47-49（InitBuffer prevCur*Queue × bufferNumInQueue）；A2A3 tiling: attention/ring_attention_update/op_host/ring_attention_update_tiling.cpp:407（doubleBufferNum=2）、:408（softmaxQueueNum=6）、:410（attnQueueNum=3）、:412-413（softmaxEleSize/attnEleSize 公式含 prev+cur 打包）、:427（headDimLoopMax）；A5 kernel: attention/ring_attention_update/op_kernel/arch35/ring_attention_update_regbase_sbh.h:48（`bufferNumInQueue=2 // cur和prev共用一个flagid`）、:49-51（prevCur*InQueue InitBuffer）、:125（`softmaxEleNumLoop // prev和cur共用flag`）、:126（attnEleNumLoop 同注）、:170-179（SoftmaxDataMoveIn prev+cur 打包搬入：prev 落 base、cur 落 `[softmaxEleNumLoop]` 偏移，单次 EnQue）、:210-217（AttnDataMoveIn prev+cur 打包搬入）；A5 tiling: attention/ring_attention_update/op_host/ring_attention_update_tiling_arch35.cpp:571（`softmaxQueueNum=4+2`）、:573（`attnQueueNum=2+1`）、:574-575（同公式）、:696（TND 分支 `softmaxQueueNum=4+2`） |

---

## shape 驱动选择

本簇两条子机制的触发都是**语义驱动**而非纯 shape 阈值，但 shape 决定收益大小：

### key-as-value（KV merge）

- **命中条件**：调用方未提供 value（`valueStorageShape == nullptr`）。这是布尔开关，无阈值。
- **shape 依赖**：合并后 `dimDv = dimDk`（bs1_basic.cpp:503 的 shape 回退强制等式）。若上层语义里真实 `dimDv ≠ dimDk`，则**不能命中**——这把 KV merge 限制在 headDim 与 dV 同维度的 attention 变体（典型 MLA / 稀疏 attention 的 K==V 模式）。
- **收益随 shape 放大**：Seq 与 headDim 越大，省下的那份 V GM 读与 selectedV workspace 越大；shape 极小时（Seq、headDim 都小），省下的 workspace 占比可忽略，命中仍是正确的但收益不显著。
- **架构 gating**：仅 A2A3 路径支持（bs1_basic tiling+kernel）；A5/arch32 regbase 路径无 KV merge 通路（见上表"未实现"行），shape 再合适也只能走双输入。

### prev/cur 共享 buffer

- **命中条件**：无——是 update 步骤全分支的恒定实现。
- **UB 预算公式**（A2A3，tiling.cpp:412-413）：
  - `softmaxEleSize = softmaxQueueNum(6) × doubleBufferNum(2) × SIZE_B32 + softmaxBufferTempNum(2) × SIZE_B32`
  - `attnEleSize = attnQueueNum(3) × doubleBufferNum(2) × inputSize + attnBufferTempNum(2) × SIZE_B32`
  - 其中 `doubleBufferNum=2` 即 prev+cur 的打包双槽（tiling.cpp:407）。
- **A5 公式同构**（tiling_arch35.cpp:571-575）：`softmaxQueueNum=4+2`、`attnQueueNum=2+1`，`+2`/`+1` 即 prev+cur 槽位，与 A2A3 的 `6`/`3` 在打包槽数上等价（基础 softmax 槽 A5 因 Regbase 寄存器化减少）。
- **shape 反作用**：`headDimLoopMax = ubSizeRemain / (seqNumLoopMin × attnEleSize)`（tiling.cpp:427）。prev/cur 打包让 `attnEleSize` 相对"prev/cur 各开队列"的方案减半，直接把 `headDimLoopMax` 翻倍。若 headDim 小到 headDimLoopMax 本就富余，收益转化为更少的 headDim 外层迭代次数（省 launch 开销）；headDim 大时（如 256/512）收益是"能放下 vs 放不下"的硬门槛。

### 不命中的边界

- Q==K 但 `t1 != t2`（Q、K 时间步不同）：不能复用（SameAB 仅当 Q 与 K 在地址与 stride 上完全一致）。
- sparseMode 非 0/3：掩码分支会改变 K 的消费方式，prev/cur 打包仍有效（本簇 B 子机制），但 SameAB 类的 Q/K 共址在此簇外。
- 带 pse（相对位置偏置）/ dropout：偏置与 dropout mask 是额外输入，不影响 prev/cur 打包或 KV merge，但会挤占 UB，间接放大本簇"省 UB"的边际价值。

---

## 实现变体对比（A2A3 vs A5 / 算子间差异）

### ring_attention_update：A2A3 vs A5 prev/cur 打包

| 维度 | A2A3（Membase） | A5（Regbase SBH） |
|---|---|---|
| 队列数表达 | `softmaxQueueNum=6`、`attnQueueNum=3`（tiling.cpp:408,410）已把 prev+cur 槽位算进总数 | `softmaxQueueNum=4+2`、`attnQueueNum=2+1`（tiling_arch35.cpp:571,573）显式用 `+2`/`+1` 标注 prev+cur 槽，"基础 4 / 2 + prev-cur 2 / 1"的语义更清晰 |
| buffer 初始化 | tiling 侧算 `softmaxEleSize`，kernel 侧 `TPipe::InitBuffer` 按 `BUFFER_NUM=2` 双缓冲 | `bufferNumInQueue=2 // cur和prev共用一个flagid`（sbh.h:48），`InitBuffer(prevCurSoftmaxMaxInQueue, BUFFER_NUM, softmaxEleNumLoop × bufferNumInQueue × floatDataSize)`（sbh.h:49-51），注释直接说明 flag 共享 |
| flag 语义 | A2A3 的 `HardEvent::V_MTE2` flag 由 `TQue` 隐式管理，prev+cur 同一次 EnQue 复用同一 flag id | A5 注释明确 `softmaxEleNumLoop // prev和cur共用flag`（sbh.h:125）、attn 同注（sbh.h:126），flag 资源在 A5 更紧张（每 pipe 段 16 个 event id），共享 flagid 的节省更有意义 |
| 计算访问 | `Max(softmaxMaxLocal, prevCurSoftmaxMaxLocal, prevCurSoftmaxMaxLocal[softmaxEleNumLoop], ...)`（update.h:177），prev/cur 作为同一 tensor 的两段喂给双操作数指令 | 同模式 `SoftmaxCompute(prevCurSoftmaxMaxLocal, ..., softmaxEleNumLoop, seqNumLoop × softmaxTailSize)`（sbh.h:188-189），封装进公共 SoftmaxCompute 函数 |
| UB 大小 | 910B3 `ub_size=196608`（192 KB） | 950 `ub_size=253952`（248 KB），A5 UB 略宽裕，但 prev/cur 打包仍是省 flag 与省队列元数据的刚需 |

### sparse_flash_attention_grad：KV merge 仅 A2A3

- KV merge 在本算子是 **A2A3-only**：A2A3（arch22）走 bs1_basic 路径有完整 `kvMerge` 判定与 kernel 模板分支；A5（arch35）regbase 路径 `bs1_regbase.cpp:384` 用非 Optional `GetInputShape(VALUE)` 取 valueShape，**无 `kvMerge` 判定、无 kernel `KV_MERGE` 符号**。cluster `arches:[A2A3,A5]` 描述的是算子双架构存在性，而非本技巧双架构可用。
- A2A3 实现把 `KV_MERGE` 做成 **constexpr 模板开关**（`KV_MERGE = SFAGT::kv_merge`，bs1_basic.h:34），编译期两份 Post 内核二选一（`SparseFlashAttentionGradPost<..., false, ...>` vs `<..., true, ...>`，bs1_basic.h:412-417/:602-607），无运行时分支开销。
- TilingKey 把 kvMerge 编进十进制位（bs1_basic.cpp:336），让 host 侧 tiling 与 kernel 侧模板参数对齐——这是 X11（TilingKey bitfield）思想在本簇的具体落地。

### 算子间差异

- **触发面**：ring_attention_update 的 prev/cur 共址是"无条件全分支"；sparse_grad 的 KV merge 是"条件分支（value 缺省才命中）"。前者是结构性合并（每轮 update 都要合并 prev/cur softmax 状态），后者是输入缺省触发的省略优化。
- **省的资源**：prev/cur 共址省 **UB 峰值 + flag 对**（输入仍在，只是打包）；KV merge 省 **整份 GM 读 + 整份 workspace + 整条 Post 输出路径**（V 这条腿整体消失）。后者收益量级更大但更"all-or-nothing"。
- **架构覆盖**：prev/cur 共址双架构同实现（A2A3+A5）；KV merge 仅 A2A3，A5 当前缺实现。

---

## 收益

- **prev/cur 共享 buffer（ring_attention_update）**：softmax 侧 UB 输入占用减半（从 prev+cur 两套队列 → 一套 prev+cur 打包队列），省一对 V_MTE2 flag；attn 侧同理。`headDimLoopMax` 在同等 UB 预算下翻倍，或等价地在固定 headDim 下减少 headDim 外层迭代。A2A3/A5 双架构同收益。
- **KV merge（sparse_grad，仅 A2A3）**：省一份 V 的 GM 读入；省一份 selectedV workspace；反向输出端短路 dV 的 cast 与 GM 写出（Post 阶段 `CAST_DV=false`，post.h:186 守门）；dK 输出直接承载 KV merge 后的结果，省一次 dV→dK 的归并。
- **定性量级**：prev/cur 是 UB 级（数十 KB）节省，KV merge 是 GM/workspace 级（可达 MB）节省。两者无重叠时各自独立计收益。

---

## 负优化条件

本簇的负优化全部来自"为了表面清晰把已合并的资源拆开"或"误判同源"两类：

1. **把 prev/cur 拆成独立队列（ring_attention_update 全分支）**：UB 输入占用翻倍，多一对 flag 同步开销，UB 预算被挤 → `headDimLoop` / `seqNumLoop` tile 缩小，整体反劣。
2. **ring_attention_update A5-TND 多 Seq 重排**：TND 路径的 `tempFp32Buf` 临时缓冲在多 Seq 重排时若与 prev/cur 打包队列抢占 UB，重排本身可能反劣——属本簇 UB 预算约束的衍生坑。
3. **ring_attention_update A2A3-SBH softmax 计算循环**：在 softmax 内层循环里若重复触发 prev/cur 打包队列的 Alloc/Free，会放大 flag 开销抵消共址收益——循环边界需保证一轮内只做一次 EnQue/DeQue。
4. **ring_attention_update A5-SBH 分核 GCD 核数搜索**：GCD 搜索决定了每核负载，若搜索结果让某些核的 prev/cur 打包 buffer 没填满（headDim/Seq 不是核数整数倍），UB 浪费比例上升——分核不当会蚕食共址省下的 UB。
5. **KV merge 误传 null value（sparse_grad，仅 A2A3）**：若实际语义 K≠V 却调用方不传 value，tiling 会"成功"判定 kvMerge=true 并短路 dV 路径，结果是 dK 输出数值错（dV 被错误并入 dK），无运行时报错。这是**静默正确性 bug**，靠 tiling 的 `valueStorageShape==nullptr` 单一判定无法防御调用方语义错误。
6. **把 KV merge 当 A5 可用移植**：cluster `arches:[A2A3,A5]` 易误导以为 A5 也支持 KV merge；实际 arch32 regbase 无 `KV_MERGE`/`kvMerge` 符号，移植时若直接照搬 A2A3 的 Optional value + 模板分支会在 A5 host tiling `GetInputShape(VALUE)` 处得到空指针/报错。属 cluster 元数据"arch 字段宽标"陷阱。

---

## debug 失效模式（related_neg_optimization 相关 AC-0xx）

本簇直接 related 的 AC 编号集中在 sparse_flash_attention_grad（KV merge 的载体算子），这些 AC 本身是 sparse 系通用失效模式，但与 KV merge 路径有交互：

- **AC-005（GM→UB→GM 连续搬运间缺 MTE2_MTE3 / MTE3_MTE2 / FIX_MTE2 fence 致首拍错位）**：sparse_flash_attention_grad 及 sparse_flash_attention 系 AIC/AIV 全部分支。KV merge 短路 dV 路径后，剩余 dK 写出的 GM→UB→GM 链路若缺 fence，首拍读到的 dK 会是上一轮残留——KV merge 让链路变短但 fence 仍不可省。trace 自 cluster related_neg_optimization[0]。
- **AC-016（MIX AIC/AIV coreIdx/sub-block 划分、CrossCore flag 配对与 SyncAll resident-capacity 失配致跨核 hang / 507014）**：sparse_grad arch22 MIX(1C2V) 与 arch35 MIX（`KERNEL_TYPE_MIX_AIC_1_2`）。KV merge 不改变 MIX 拓扑，但 dV 短路让 AIV 的负载减少一腿，若 resident-capacity 估算仍按双腿算，核间负载失配触发 hang。trace 自 cluster related_negopt[1]。
- **AC-035（atomic scatter-add + DataCopyPad 需显式 scope 与 collision 压力测试）**：sparse_grad 的 ScatterAdd/Deter/optimizedScatter 全分支。本算子非确定性用 `ScatterAddUnDeter`，deterministic 用 `ScatterAddDeter`，优化路径用 3 槽缓冲。KV merge 场景下 dV 不再 scatter（被短路），但 dK 的 scatter 仍在，collision 压力随 shape 变化——需对 KV merge-on 与 off 两路径分别压测。trace 自 cluster related_negopt[2]。

ring_attention_update 无独立 AC 编号 related（cluster 未给该算子 related_negopt 条目），其"收益被旁路"的 4 类负优化点（拆独立队列 / TND 重排抢 UB / softmax 循环重复 Alloc / GCD 分核不均）已在上节"负优化条件 1-4"展开。

---

## 硬件约束（ini 真值）

本簇对 UB/L1 预算敏感，硬件真值取 `AscendC_platform/*.ini`：

| SoC | `ub_size` (B) | `l1_size` (B) | `ai_core_cnt` | ini 源 |
|---|---|---|---|---|
| Ascend910B3（A2A3 代表） | 196608（192 KB） | 524288（512 KB） | 20 | AscendC_platform/Ascend910B3.ini |
| Ascend950DT_9582（A5 代表） | 253952（248 KB） | 524288（512 KB） | 32 | AscendC_platform/Ascend950DT_9582.ini |
| Ascend950DT_9583（A5） | 253952（248 KB） | 524288（512 KB） | 32 | AscendC_platform/Ascend950DT_9583.ini |

关键约束解读：

- **UB 是 prev/cur 打包的直接约束**：910B3 UB=192 KB，softmax + attn 打包后 `softmaxEleSize + headDimLoop × attnEleSize ≤ ubSizeRemain`（tiling.cpp:417,427）。A5 UB 略宽（248 KB），但 prev/cur 打包在两架构都是刚需（省 flag 资源比省 UB 更关键于 A5）。
- **L1 同为 512 KB**：两架构 L1 不变，KV merge 省下的 V L1 槽在两架构量级一致。
- **flag 资源**（A5 每 pipe 段 16 个 event id，SyncAll 预留 11-14）：prev/cur 共享 flagid 在 A5 是"省一个就少一份紧张"的边际收益点，A2A3 flag 由 TQue 隐式管理无显式上限但同样受益于少一对同步。

---

> trace 说明：ring_attention_update 与 sparse_flash_attention_grad 的 file:line 均于本次定点 Read/Grep 复核（源码已迁入 `attention/` 子目录，旧文档 `op_kernel/`/`op_host/` 裸前缀路径已订正为 `attention/<op>/op_kernel|op_host/...`）。A5 KV merge"未实现"结论由 `op_kernel/arch35/` 全目录 grep `KV_MERGE|kvMerge|CAST_DV` 空结果 + arch35 tiling `GetInputShape(VALUE)` 非 Optional（bs1_regbase.cpp:384）双证。AC-005/016/035 编号取自 cluster `related_negopt` 字段，其内部 sparse 系细节未在本任务中逐条 trace 到 sparse_grad 源码（标"trace 自 cluster 字段"），如需展开应另起定点 trace。
