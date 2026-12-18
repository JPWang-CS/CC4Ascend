# 三槽/多槽 task 级乒乓 (runInfos[N] 滚动 / task-level ping-pong)（X21）

## 本质：硬件为什么需要 + 数学/算法原理 + 为什么有效（深挖）

### 硬件根源：Cube↔Vector 多段跨核交接的串行 stall

AIC 与 AIV 是物理独立的执行单元，各自有独立的 L0A/L0B/L0C/L1（Cube 侧）与 UB（Vector 侧）。Attention / MLA / mHC 类算子一轮任务内常有 **两段以上的跨核交接**（典型：AIC 产 P → AIV 消费 → AIV 产 reluGrad/ds → AIC 消费；或 AIV 产 xCast 写 GM workspace → AIC 读 GM 算 mm1）。若每轮只配一个 task 信息槽，第 T 轮必须等第 T-1 轮全部跨核交接（C1→V1→C2）完成才能开跑，Cube 在 AIV 算 softmax 时空转、AIV 在 Cube 算 mm2 时空转——这是单槽下的**强制串行**。

### 数学/算法原理：环形 task 信息表 + 三级软流水

把 task 信息（`RunInfo` / `RunInfoX` / `extraInfo`）做成环形表 `runInfos[N]`，每轮按下标取当前槽、上轮槽、上上轮槽。一轮循环体内**同时**驱动三个不同轮次的 stage：

- **stage T（当前轮，`extraInfo0`）**：Cube 算 mm1（C1，产 P/SY 写 UB/L1）
- **stage T-1（上一轮，`extraInfo2`）**：Cube 算 mm2（C2，消费 V1 产的 reluGrad/ds）+ Vector 算 Vec1（softmax/cast）
- **stage T-2（上两轮，`extraInfo1`）**：Vector 算 Vec2（dropout/写回）

这是经典的三级软流水：相邻三个 task 在同一时钟窗口内重叠执行，掩盖 Cube↔Vector 单向跨核往返（CrossCore flag 同步）的几百周期等待。flash_attn 把同一思想落在 task ring buffer 上，且显式声明"至少 PRELOAD_N+1 个 slot，为用位掩码 `loop & MASK` 代替取模，向上取整到 2 的幂"（`flash_attn_kernel_noquant_gqa_dn.h:61-67` static_assert 链）。

### 为什么 [3] 是最小配置（不是 [2]、不是单槽）

三段跨核交接（C1→V1→C2）天然需要 3 个并发槽：

- 降到 `[2]`：当前轮 mm1/mm2 的 pingpong 与跨核交接 stage 抢同一组 UB/L1，flag 槽位冲突，等价于部分串行化；
- 降到单槽：跨核交接完全串行，Cube 等 Vector、Vector 等 Cube，stall 占满。

`[3]` 是本簇算子经过实测的最小有效配置（`SFA_PRELOAD_TASK_CACHE_SIZE = 3`）。`>3`（如 4 槽）边际收益递减——第四个 stage 已经没有更多独立跨核段可重叠，flash_attn 取 4 仅为位掩码便利（`PRELOAD_TASK_CACHE_SIZE=4 = next_pow2(2+1)`），实际并发仍是 3 路。**cluster 显式标注"不要为了省 UB 降为 [2]"**，这是踩过的坑。

### flag 为什么也要双 slot（taskIdMod2 / PING-PONG）

跨核 flag（`CrossCoreSetFlag/WaitFlag`）本身是有限资源（A5 每 pipe 段 16 个 event id，SyncAll 预留 11-14）。相邻两轮若共用一个 flag id，第 T 轮 SetFlag 会覆盖第 T-1 轮还没被 WaitFlag 消费的标志位，导致第 T-1 轮漏等依赖、读到脏数据。故 flag 数组也按 `taskIdMod2` 双 slot：奇偶轮各占一位，相邻轮不抢同一个 flag。flash_attn 用 7 个具名 flag id（`CC_BMM1_0/1`、`CC_BMM2_0/1`、`CC_L1P_0/1/2`，`flash_attn_block_cube_noquant_gqa_dn.h:62-68`）覆盖 C1→V1、V1→C2、C2→V2 三段交接，每段 ping/pong 各一位。

### ring-buffer 尾巴：preload 排空

软流水需要"启动"与"排空"。启动靠前两轮 `isValid=false` 的空轮填满三级（loop 初始值要求为 `PRELOAD_NUM`）；排空靠 `lastB`/`isEnd` 时额外多跑 `PRELOAD_NUM`（=2）轮：

- sparse_flash_attention：`extraLoop = isEnd ? 2 : 0`（arch22 kernel_mla.h:832）
- ai_infra_sparse_flash_attention_pioneer：`gS1LoopEnd = lastBN ? gs1LoopEndIdx + PRELOAD_NUM : gs1LoopEndIdx`，且 lastBN 时用 `extraGS1` switch 标记末两轮（arch35 kernel_mla.h:693-708）

shape 极小时这 2 拍排空开销占比变大，但**不可省略**——省掉会丢尾块结果。

---

## 跨算子呈现

| 算子 | 类 | arch | 本算子呈现/变体 | 触发条件 | file:line |
|---|---|---|---|---|---|
| ai_infra_sparse_flash_attention_pioneer | Attention / 稀疏注意力（MLA-absorb，sparse KV-cache，FlashDecoding）— omni-attention 类 `ops::AiInfraSparseFlashAttentionPioneer` | A5 | 三槽 PreloadPipeline 软流水（`PRELOAD_NUM=2`，`SFA_PRELOAD_TASK_CACHE_SIZE=3`）；本轮 `CalcParams+ComputeMm1(+MergeKv)` + 上轮 `ProcessVec1L+ComputeMm2` + 上上轮 `ProcessVec2L` 三 stage 交错，掩盖 V→C→V 跨核三级流水延迟；arch35 lastBN 末两轮 `extraGS1` switch 维护状态闭合 | 所有分支（arch32 RL/Normal，arch35 ProcessMainLoop）常态启用 | arch32 `ai_infra_sparse_flash_attention_pioneer_kernel_mla.h:77`（PRELOAD_NUM=2）、`:79`（SFA_PRELOAD_TASK_CACHE_SIZE=3）、`:1271`（`RunInfo extraInfo[3]`）、`:1361-1363`（extraInfo0/2/1 = T/T-1/T-2）、`:1374-1398`（三 stage：ComputeMm1+MergeKv / ProcessVec1L+ComputeMm2 / ProcessVec2L）；arch35 `sparse_flash_attention_pioneer_kernel_mla.h:115`（PRELOAD_NUM=2）、`:693-708`（extraGS1 lastBN switch） |
| flash_attn | attention（FlashAttention，non-quant GQA，A5-only Regbase） | A5 | PRELOAD_N=2 任务环形预取（task ring buffer）；`PRELOAD_TASK_CACHE_SIZE=4 = next_pow2(PRELOAD_N+1)`，位掩码 `loop & MASK` 索引本轮 `runInfo0` + 上 PRELOAD_N 轮 `runInfoNegN`；7 个具名跨核 flag（CC_BMM1_0/1、CC_BMM2_0/1、CC_L1P_0/1/2）覆盖 C1→V1/V1→C2/C2→V2 三段 PING/PONG | MIX AIC/AIV 入口（`flash_attn.cpp:112` KERNEL_TYPE_MIX_AIC_1_2） | `flash_attn.cpp:112`（KERNEL_TASK_TYPE_DEFAULT MIX_AIC_1_2）；`arch35/flash_attn_kernel_noquant_gqa_dn.h:60`（PRELOAD_N=2）、`:61-67`（PRELOAD_TASK_CACHE_SIZE=4 + static_assert ≥PRELOAD_N+1 + power-of-two）、`:229`（`RunInfoX taskRunInfo[4]`）、`:431-443`（ExecuteTask `loop & MASK` / `runInfoNegN`）；`arch35/flash_attn_block_cube_noquant_gqa_dn.h:62-68`（CC_BMM1_0..CC_L1P_2 flag slot）、`:205-212`（CrossCoreWaitFlag 链） |
| mhc_pre_sinkhorn | mHC（fused RmsNorm + 3-way linear projection + sigmoid gating + Sinkhorn 双随机归一化；CV-fused：AIC 算 x@phi，AIV 算 cast/rmsnorm/reduce/iterate） | A2A3 | Ping-pong workspace 半区（`ping4vec` / `ping4Cub`）：AIV 把 xCast 写 workspace 半-A（`xCastoffset = blockIdx*... + ping4vec*stage1VecCoreNum*stage1BsFactor*ncSize`）的同时 AIC 读半-B 算 mm1；跨核 flag SYNC_MODE2（AIV→AIC=8，AIC→AIV=9）配对 | arch22 Stage1，AIV（`m_split_core.h:235`）与 AIC（`cube_compute.h:506`）双侧 | `mhc_pre_sinkhorn_m_split_core.h:235`（`uint64_t ping4vec = 1`）、`:159`（xCastoffset stride 含 ping4vec*vecCoreNum*bsFactor*ncSize）、`:200`（`ping4vec = 1 - ping4vec` 翻转）；`mhc_pre_sinkhorn_cube_compute.h:506`（`int64_t ping4Cub = 1`）、`:535-536`（SetTensorA offset 含 ping4Cub*vecCoreNum*curBs*mm1K）、`:543`（`ping4Cub = 1 - ping4Cub`）；`mhc_pre_sinkhorn_m_split_core.h:236-238`（SYNC_AIV_TO_AIC_FLAG=8 / SYNC_AIC_TO_AIV_FLAG=9 / SYNC_MODE2=NUM_TWO） |
| quant_sparse_flash_mla | attention | A5 | L1/L0 三缓冲（`BuffersPolicy3buff`）+ L0C 双缓冲（`BuffersPolicyDB`）；L1Q 用 3 槽（flag id 0/1/2）L1K 用 3 槽（flag id 3/4/5）MTE1↔MTE2 错峰，L0C `l0CBufId ^= 1` 双缓冲掩盖 Fixpipe 写 UB | L1 预算分 `l1Q(96K)` + `l1P` + `l1Right` 三段，常态启用 | `arch35/quant_sparse_flash_mla_csa_block_cube.h:159-160`（l1QBuffers 96K / L0AB 64K shared）、`:163-164`（mmL0A 16K db / mmL0B 32K）、`:165-166`（mmL0C 256K）、`:171-178`（FIX_M {0,1} 双槽 + MTE1_MTE2 {0,1,2} l1Q 三槽 + {3,4,5} l1K 三槽）；`:223`（`curL1QBufId = (l1QBufId + i) % 3`）、`:303`（`l1QBufId = (l1QBufId + 2) % 3` 回绕） |
| sparse_flash_attention | attention | A5/A2A3 | Preload 3-stage pipeline（`SFA_PRELOAD_TASK_CACHE_SIZE=3`，`PRELOAD_NUM=2`）；本轮 mm1/Vec0 + 上一轮 mm2/Vec1L + 上两轮 Vec2L 并行重叠，掩盖 cube↔vec 跨核延迟；`extraLoop = isEnd ? 2 : 0` 尾部补 2 拍排空 | arch22 vector ProcessVec1 + arch35；arch22 三槽轮转 | arch22 `sparse_flash_attention_kernel_mla.h:83`（PRELOAD_NUM=2）、`:85`（SFA_PRELOAD_TASK_CACHE_SIZE=3）、`:792`（`RunInfo extraInfo[3]`）、`:832`（`extraLoop = isEnd ? 2 : 0`）、`:864-866`（extraInfo0/2/1 = T/T-1/T-2）、`:871-901`（三 stage 交错） |
| sparse_flash_attention_grad | attention | A2A3 | `runInfo[2]` 双槽乒乓（cube12→vec→cube345 两段流水，`taskMod = runInfo[...].task & 1` 选 PING/PONG flag）+ `enableOptimizedScatter` 时 scatter buffer 升 `SCATTER_BUFFER_NUM=3` 三槽，scatter 与 cube 主循环并行化；scatter 由 `GetOptimizedScatterGateDecision` shape 阈值门控（deterministic / N1∈[1,127] / gateS1·gateS2） | arch22 always 用 `runInfo[2]`；optimizedScatter 由 shape 阈值触发 | `op_kernel/arch22/sparse_flash_attention_grad_bs1_basic.h:168`（`RunInfo runInfo[2]`）、`:273`（`scatterBufferNum = enableOptimizedScatter ? SCATTER_BUFFER_NUM : PING_PONG_BUFFER`）、`:302-306`（taskMod 选槽 + cube345Process）、`:358-395`（scatterPingPong + scatterRunInfo）；`basic_modules/sparse_flash_attention_grad_common_header.h:27-28`（PING_PONG_BUFFER=2 / SCATTER_BUFFER_NUM=3）；`op_host/arch22/sparse_flash_attention_grad_tiling_bs1_basic.cpp:41`（GetOptimizedScatterGateDecision）、`:297-309`（PostTiling TilingData 超容量拒） |
| sparse_flash_mla_grad | attention | A5（arch22 同族 sparse_flash_attention_grad） | arch35 `Process()` 按 `IsDETER` 编译期分流：`ProcessUnDeter` 用 `runInfos[3]` 三缓冲 + `ScatterAddUnDeter` 异步（三段流水 ProcessPreload→ProcessNotFirst），`ProcessDeter` 用 `runInfos[2]` 双缓冲 + `ScatterAddDeter` 强顺序（`SCATTER_SYNC_FLAG`/`SCATTER_TO_FIX_SYNC_FLAG`）；`selectBlockCount = deterministic ? 4096 : 128` 决定 workspace 规模 | A5 always（arch35）；deterministic 走 [2] 槽 + 顺序 scatter，非确定走 [3] 槽 + 异步 scatter | `op_kernel/arch35/sparse_flash_mla_grad_kernel.h:224-229`（`if constexpr (IsDETER) ProcessDeter(); else ProcessUnDeter();`）、`:232`/`:241`（ProcessDeter `FagRunInfo runInfos[2]`）、`:443`/`:451`（ProcessUnDeter `FagRunInfo runInfos[3]`）；`op_kernel/arch35/sparse_flash_mla_grad_common.h:23`（PROCESS_KV_SIZE=4096）、`:71`（IsDETER 字段）；`op_host/arch35/sparse_flash_mla_grad_tiling_bs1_regbase.cpp:290`（`selectBlockCount = deterministic ? 4096 : 128`） |

---

## shape 驱动选择（阈值 + 为什么）

| 维度 | 阈值/条件 | 选 [3] 槽 | 选 [2] 槽 | 不应用本模式 |
|---|---|---|---|---|
| 跨核交接段数 | ≥3 段（产-消费-产-消费） | **强制**（attention forward / MLA forward / pioneer V→C→V） | 不足 3 段会浪费一槽 UB/L1 | 单段 Cube-only 或 Vector-only |
| `s2LoopTimes` / `gS1LoopEnd`（一轮内迭代数） | ≥3 才能填满三级流水 | shape 极小时排空 2 拍占比大但**必要** | — | 单块任务无流水收益（直接顺序执行） |
| optimizedScatter 门控（sparse_flash_attention_grad） | deterministic=0 且 N1∈[1,127] 且 gateS1/gateS2 足够大 | scatter buffer 升 SCATTER_BUFFER_NUM=3 | deterministic=1 或 N1≥128 退 PING_PONG_BUFFER=2 | scatter 量极小（短序列）退为串行甚至变慢 |
| deterministic（sparse_flash_mla_grad） | ==1 | 不开（ProcessDeter 用 [2] 槽强顺序） | ProcessDeter 路径段数少 1，退 [2] | — |
| UB 容量（三槽 RunInfo + pingpong buf） | 三槽 RunInfo + 至少一组 pingpong UB 放得下 | 放不下才考虑 [2]（罕见，RunInfo 本身小） | — | UB 严重不足时退回单 task 顺序（极端小卡场景） |
| L1 容量（L1Q+L1P+L1Right 三段） | A5 L1 usable≈416K（512K total - 预留） | L1Q=96K(3 槽) + P + Right 三段切分 | — | L1 不足则降 L1 槽数（DB→单缓冲），但 task 级 [3] 不变 |
| workspace 半区（mhc_pre_sinkhorn ping4） | workspace 容量 ≥ 2×(vecCoreNum×bsFactor×ncSize) | ping4vec/ping4Cub 双半区乒乓 | workspace 仅够单区时退顺序 | workspace 翻倍吃紧时是首要瓶颈 |

**为什么跨核段数是主驱动**：task 级乒乓的本质是掩盖跨核往返延迟，段数不足时多余的槽无 stage 可重叠，纯占 UB。`[3]` 对应"产-消费-产-消费"四节拍里的三个可并发节拍。sparse_flash_mla_grad 的 ProcessDeter 是反例佐证：确定性路径为了强顺序牺牲一槽，段数从 3 降到 2，槽位严格跟随。

---

## 实现变体对比（A2A3 vs A5 / 算子间差异）

### A2A3 vs A5 差异

| 维度 | A2A3（arch22） | A5（arch35/arch32） |
|---|---|---|
| 跨核同步原语 | `CrossCoreSetFlag/WaitFlag` SYNC_MODE2（flag id 8/9，mhc_pre_sinkhorn `m_split_core.h:236-238`） | 同左 + SYNC_MODE4（arch35 flag+FLAG_ID_MAX=16 pingpong，mhc_pre_sinkhorn_arch35）+ `PipeBarrier<PIPE_ALL>` 补 MTE3 异步写回收 |
| task 槽索引 | `taskMod = runInfo[...].task & 1` 选 `*_PING/*_PONG` 常量对（sparse_flash_attention_grad） | `loop & PRELOAD_TASK_CACHE_MASK` 位掩码（flash_attn）/ `loop % SFA_PRELOAD_TASK_CACHE_SIZE` 取模（pioneer/sparse_flash_attention） |
| task 槽数 | sparse_flash_attention_grad 用 `runInfo[2]`（两段流水）；mhc_pre_sinkhorn 用 ping4vec/ping4Cub 双半区（非 RunInfo 表） | pioneer/flash_attn/quant_sparse_flash_mla 用 [3]；sparse_flash_mla_grad ProcessUnDeter [3] / ProcessDeter [2] |
| L1/L0 缓冲策略 | mhc_pre_sinkhorn 走 GM workspace 半区乒乓（AIV 写半-A / AIC 读半-B） | `BuffersPolicy3buff`（L1Q/L1K/L1Right 三槽）+ `BuffersPolicyDB`（L0C/L1P 双槽）显式策略类（quant_sparse_flash_mla）；pioneer 用 6 个 L1 eventId + 2 个 L0AB eventId 显式管 L1 三缓冲复用 |
| preload 尾巴 | sparse_flash_attention_grad 无显式 extraLoop（两段流水排空只需 1 拍） | `extraLoop = isEnd ? 2 : 0`（sparse_flash_attention）/ `gS1LoopEnd = lastBN ? ...+PRELOAD_NUM : ...` + extraGS1 switch（pioneer） |
| 典型算子 | sparse_flash_attention arch22 / sparse_flash_attention_grad arch22 / mhc_pre_sinkhorn arch22 | flash_attn / pioneer(arch32+arch35) / quant_sparse_flash_mla / sparse_flash_mla_grad arch35 |

### 算子间差异

- **ai_infra_sparse_flash_attention_pioneer（A5，arch32+arch35）**：三级软流水最完整形态——arch32 用 `extraInfo[3]` + 显式 `extraInfo0/2/1 = T/T-1/T-2` 三别名驱动 CalcParams+ComputeMm1(+MergeKv) / ProcessVec1L+ComputeMm2 / ProcessVec2L 三 stage；arch35 用 lastBN extraGS1 switch 维护末两轮状态闭合。L1 三缓冲复用靠 6 个 L1 eventId（`mte21QPIds[2]` QP 复用 + `mte21KVIds[3]` KV 三槽）+ 反向 `SetFlag<MTE1_MTE2>` 释放（`service_cube_mla.h:178-188/193-195/794/817`）。
- **flash_attn（A5-only Regbase）**：把 ring buffer 做成位掩码友好的 4 槽（`PRELOAD_TASK_CACHE_SIZE=4 = next_pow2(2+1)`，static_assert 链 `:65-67` 强制 ≥PRELOAD_N+1 且 2 的幂），`loop & MASK` 替代取模；7 个具名 flag（CC_BMM1/CC_BMM2/CC_L1P）覆盖三段交接的 PING/PONG，是"task ring buffer + 跨核 flag 显式命名"的范本。
- **mhc_pre_sinkhorn（A2A3）**：唯一把 task 级乒乓落在 **GM workspace 半区**（非 RunInfo 表、非 L1 buffer）——AIV 写 xCast 到半-A、AIC 同时读半-B，靠 `ping4vec`/`ping4Cub` 各自 `= 1 - ` 翻转，workspace 翻倍换吞吐。是"task 级乒乓下沉到 GM 层"的变体（CV handoff 场景）。
- **quant_sparse_flash_mla（A5）**：把 task 级乒乓下沉到 **L1/L0 缓冲层**（`BuffersPolicy3buff` 三槽 + DB 双槽），不是 RunInfo 表；本质相同（多槽错峰）但作用层级在 Cube 内部存储而非跨核 task 信息。L1Q 三槽 flag id 0/1/2、L1K 三槽 3/4/5、L0C 双槽 FIX_M 0/1 显式分配。
- **sparse_flash_attention（A2A3+A5）**：最纯粹的 PreloadPipeline 三槽模板，无量化无 paged 复杂度，是本簇的 base 范式（`SFA_PRELOAD_TASK_CACHE_SIZE=3` 命名即源于此）。
- **sparse_flash_attention_grad（A2A3）**：scatter 与 cube 主循环并行化的复合体——`runInfo[2]` 双槽驱动 cube12/vec/cube345 两段流水，`enableOptimizedScatter` 开时 scatter buffer 再升 3 槽（`SCATTER_BUFFER_NUM=3`），scatter 阶段与 cube 主循环重叠；shape 由 `GetOptimizedScatterGateDecision` 阈值门控（deterministic / N1∈[1,127] / gateS1·gateS2）。
- **sparse_flash_mla_grad（A5）**：唯一一个**双槽与三槽并存**的算子——arch35 ProcessUnDeter 走 `runInfos[3]` 三段流水 + ScatterAddUnDeter 异步，ProcessDeter 走 `runInfos[2]` 双槽 + ScatterAddDeter 强顺序；`selectBlockCount = deterministic ? 4096 : 128` 决定 workspace 规模。证明槽位数严格跟随跨核段数与确定性需求，不是写死。

---

## 收益

- 掩盖 Cube↔Vector 跨核往返延迟：单槽时 Cube 等 AIV 算 softmax（数百~上千周期）完全空转，三槽下这段时间被下一轮的 mm1 与上一轮的 Vec2 填满。
- 提升 Cube/Vector 占空比：稳态下 Cube 与 Vector 接近满载并发，吞吐接近"取两者较慢者"而非"两者之和"。
- 三槽 vs 两槽：cluster 实测 `[2]` 与 mm1/mm2 内部 pingpong 冲突导致部分串行，`[3]` 是消除冲突的最小配置（再往上边际递减；flash_attn 取 4 仅因位掩码便利）。
- mhc_pre_sinkhorn 的 GM 半区乒乓：把 CV handoff 串行等待变成 AIV 写/AIC 读并行，吞吐近翻倍（代价是 workspace 翻倍）。
- sparse_flash_attention_grad 的 scatter 三槽：长序列 scatter 不再串行瓶颈，scatter 与 cube 主循环重叠。

---

## 负优化条件

- **降到 `[2]`**：与 mm1/mm2 内部 pingpong 抢 UB/L1 槽，等价部分串行，性能劣化（cluster 显式警告"不要为了省 UB 降为 [2]"）。
- **降到单槽**：跨核交接完全串行，Cube/Vector 互相空转，性能崩塌。
- **升到 `[4]`+（非位掩码需要）**：UB/L1 放不下，且无第四个独立跨核段可重叠，纯占空间无收益（flash_attn 的 4 槽是位掩码便利，实际并发仍 3 路）。
- **flag 不配双 slot**：相邻轮 SetFlag 覆盖未消费的 WaitFlag 标志位 → 漏等依赖 → 读脏数据（多 task / multi-pingpong 下 0.26%~0.70% 稀疏 mismatch，单 task 正常，难定位）。
- **省 preload 尾巴（extraLoop/PRELOAD_NUM/extraGS1 补轮）**：尾块仍在 pipe 里的 T-1/T-2 stage 丢失，输出缺尾块（pioneer arch35 lastBN 必须靠 extraGS1 switch 闭合状态）。
- **mhc_pre_sinkhorn workspace 不翻倍**：单区 workspace 下 ping4vec/ping4Cub 无半区可换，退回串行 CV handoff，吞吐减半。
- **optimizedScatter 误开（短序列/collision 高）**：scatter 三槽在 collision 高时 atomic 争用反噬，短序列排空开销占比大，退为串行甚至变慢。
- **TilingData 超容量**：optimizedScatter 三槽 + 多 flag 把 TilingData 撑超 MaxDataCapacity，PostTiling 直接拒（`sparse_flash_attention_grad_tiling_bs1_basic.cpp:297-309`，deterministic 时硬失败）。

---

## debug 失效模式（related_negopt AC-0xx）

- **AC-005 gm_forward_fence_sparse_attention**：多 task pingpong 下 UB→GM(v0Res workspace)→UB 转发依赖链缺 fence（MTE2_MTE3/MTE3_MTE2/FIX_MTE2）→ 首拍全 0 或慢一拍。表现为"单 task 正常、多 task mismatch"。误用 `PIPE_ALL` 凑数无效，必须按数据依赖方向补对应 pipe 的 fence。涉及：ai_infra_sparse_flash_attention_pioneer（V_TEMPLATE V0 MergeKv 跨核转发）/ sparse_flash_attention / sparse_flash_attention_grad / sparse_flash_mla_grad / quant_sparse_flash_mla（vectorizeFlag 预计算分支）。
- **AC-016 mixed_aic_aiv_coreidx_crosscore_hang**：MIX_AIC_1_2 配置下 `aivIdx=aicIdx>>1`（或 `blockIdx/2`）与 subBlockIdx 强耦合，flag Set/Wait 不配对直接超时挂死（507014）。涉及：ai_infra_sparse_flash_attention_pioneer（1C2V，KERNEL_TYPE_MIX_AIC_1_2，V_TEMPLATE 4×flag 头尾配对）/ flash_attn（MIX AIC/AIV，7 flag）/ mhc_pre_sinkhorn（arch22 SYNC_MODE2 flag 8/9 无条件 Set 在 loop 顶 `:97-98` 后才 per-task Wait，tail task 跳内层 block 会断 Set/Wait 对）/ sparse_flash_attention_grad arch22+arch35 MIX。
- **AC-038 fetch_eventid_inner_loop_wrap**：内层 loop 每轮 fetch/释放 event id 不配对 → flag 残留或耗尽 → 后续轮 SetFlag 失败或错位。涉及：ai_infra_sparse_flash_attention_pioneer（cube 6 个 L1 eventId + 2 个 L0AB eventId `service_cube_mla.h:178-188`，vector AllocEventID/FreeEventID；PreloadPipeline 每轮重复用固定 eventId，Mmad 未消费完又 SetFlag 会 WAIT on UNSET hang）/ sparse_flash_mla_grad。
- **AC-046 direct_mmad_fractal_l1_co1_reverse_dep**：单 A1/B1 buffer 下一 K tile 覆写前须等 MTE1 LoadData 完，补 `HardEvent::MTE1_MTE2`；多 segment 共享 CO1 须每 segment 后 FIX_M。涉及：ai_infra_sparse_flash_attention_pioneer（arch32 cube 显式 ND2NZ→L1→L0A/L0B→Mmad→Fixpipe，`service_cube_mla.h:794/817` 反向 `SetFlag<MTE1_MTE2>` 释放 L1 复用安全）。
- **AC-035 atomic_scatter_add_datacopypad**：deterministic 分支 dKeyIndexGrad atomic add 与本模式耦合——sparse_flash_mla_grad ProcessDeter 在 `runInfos[2]` 之上叠加 ScatterAddDeter 多核顺序化（开销大，非必需勿开）；sparse_flash_attention_grad 非确定用 ScatterAddUnDeter + 3 槽缓冲并行化。
- **AC-034 fp32_epilogue_multiply_order_relative_error**：尾段乘法顺序在多 task 重叠下放大相对误差（mhc_pre_sinkhorn Sinkhorn 迭代放大近零抵消，HF32 L0B rounding 风险；sparse_flash_mla_grad epilogue）。
- **AC-027 fp16x2_double_fp16_matmul_precision**：mhc_pre_sinkhorn cube matmul x@phi 跑 HF32 模式，Sinkhorn 迭代放大近零抵消时 MARE 过零但 max_rel 高，疑 phi 在 L0B 的 bf16 mantissa rounding。
- **AC-001 workspace_per_core_allocation**：mhc_pre_sinkhorn K-split（key 1000/2000）partial mm/rms 按 (mBlkDimIdx, kBlkDimIdx) 写 GM workspace，xCastWs 按 `blockIdx*stage1BsFactor*ncSize + ping4vec*...` 索引（`m_split_core.h:159`）；cubeBlockDimM/K 误算致两逻辑块映同物理核 → partial 互相覆写 → ~98% garbage mismatch。硬编码 aivCoreNum_=40/aicCoreNum_=20（`tiling.cpp:75-76`）vs 平台查询是 smell。

---

## 硬件约束（ini 真值）

| 资源 | A2A3 (Ascend910B1.ini) | A5 (Ascend950DT_9571.ini) | 对本模式的约束 |
|---|---|---|---|
| cube_core_cnt | 24 | 28 | MIX AIC/AIV 配比（AIC:AIV=1:2），coreIdx 决定 runInfo 槽归属 |
| vector_core_cnt | 48 | 56 | 同上 |
| l0_a_size | 65536 (64K) | 65536 (64K) | L0A db 单槽 8K（quant_sparse_flash_mla mmL0A 16K db = 双槽各 8K），限制单次 mm 的 singleK 上限 |
| l0_b_size | 65536 (64K) | 65536 (64K) | L0B db 单槽 16K（mmL0B 32K db = 双槽各 16K） |
| l0_c_size | 131072 (128K) | 262144 (256K) | A5 L0C 翻倍 → 双缓冲（`l0CBufId^=1`）每槽 128K（quant_sparse_flash_mla mmL0C 256K），支撑更大 singleM×singleN |
| l1_size | 524288 (512K) | 524288 (512K) | usable≈416K → L1Q(96K)+L1P+L1Right 三段切分（quant_sparse_flash_mla）；pioneer L1 三缓冲靠 eventId 显式管复用 |
| ub_size | 196608 (192K) | 253952 (248K) | A5 UB 多 56K → 容纳 `runInfos[3]` 三槽 + pingpong UB 更宽裕；A2A3 紧张时优先保 task 槽 |
| event id（每 pipe 段） | 16 | 16 | L1 三缓冲吃 6 个 eventId（pioneer L1_EVENT0..6）+ L0AB 2 个；flag 双 slot + SyncAll 预留 11-14，超 16 即耗尽 |

**关键真值**：L0C 与 UB 的 A2A3→A5 增量（128K→256K、192K→248K）直接支撑了 A5 路径下 `runInfos[3]` + `BuffersPolicy3buff` 三槽的可行性——A2A3 上同等模式 UB 更紧，故 sparse_flash_attention_grad / sparse_flash_mla_grad 在段数少时优先 [2]。L1 total 512K / usable 416K 是 quant_sparse_flash_mla 三段（Q/P/Right）切分的硬上限，三段之和不可超 416K。event id 每 pipe 段 16 是 pioneer L1 三缓冲（QP 2 + KV 3）+ L0C 双缓冲 + 跨核 flag 双 slot 的硬约束，超过即 AC-038 耗尽。

源 ini：`./AscendC_platform/Ascend910B1.ini:46-56`、`Ascend950DT_9571.ini:47-57`。
