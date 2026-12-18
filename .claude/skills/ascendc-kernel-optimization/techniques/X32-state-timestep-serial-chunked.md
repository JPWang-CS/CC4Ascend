# Mamba/线性注意力 state 时步循环 (不可并行时间步 / chunked serial)（X32）

本簇主题是**时间步有依赖的 state 递推**：`s_{t+1} = f(s_t, x_t)`，每一步依赖上一步，时间维不可并行。两条工艺主线：(1) `chunk_gated_delta_rule` 把序列 T 切成大小为 `maxGroupLength` 的组，组内三 stage 并行、组间串行刷新 state；(2) `recurrent_gated_delta_rule` / `ai_infra_recurrent_gated_delta_rule` 彻底串行时间步，靠 UB-resident 单 buffer + `vStep` 切片 + 门控 exp 预计算把吞吐榨出来。共同前提是 state 必须驻留 UB，时间维是串行链。

## 本质：硬件为什么需要 + 数学/算法原理 + 为什么有效（深挖）

### 硬件为什么需要

- **时间步是真串行依赖**：state `s_t` 是 `s_{t-1}` 的函数，第 t 步读 `s_{t-1}` 才能算 `s_t`。Cube/Vector 的并行是空间维（M/N/K/B/H），时间维是标量链，硬件再强也不能把链拆并行。唯一出路是让 state 驻留 UB（或寄存器），逐 token 在 UB 内原地递推，把 GM↔UB 搬运从"每 token 一次"压成"每 chunk / 每 vStep 一次"。
- **UB 是稀缺资源**：A2A3 (910B3) ub_size=192KB（`Ascend910B3.ini:56`），A5 (950) ub_size=248KB（`Ascend950DT_950x.ini:57`）。state 形如 `[curSingleV, Dk]`，全 Dv×Dk 一次搬入可能撑爆 UB——故 `ai_infra_recurrent_gated_delta_rule` 在 host `CalUbSize` 算 `vStep`（Dv 切片）让单 buffer 装得下任意 Dv(<=512)。
- **L0C 容量决定 FP32-state 可行性**：A5 L0C=256KB（`Ascend950DT_950x.ini:49`），A2A3 L0C=128KB（`Ascend910B3.ini:48`）。`chunk_gated_delta_rule` 的 arch35 FP32-state 路径用 `matmulTilingFp32C`（FP32 输出的 matmul）累加 state，需要 L0C 装下 FP32 累加器；A2A3 L0C 131KB 装不下，`AnalyzeDtype` 直接拒（`tiling.cpp:360` 非 950 报错）。
- **A5 寄存器域吞吐**：`recurrent_gated_delta_rule` arch35 用手写 `__simd_vf__` 的 `VecMulMatVF` / `OuterAddVF`（MicroAPI RegTensor），外积 load 侧用 `LoadDist::DIST_BRC_B32` 硬件广播省一次显式 Broadcast 指令。这利用 A5 `vector_reg_width=256B`（`Ascend950DT_950x.ini:67`）与寄存器堆，吞吐远超 arch22 高阶 API。

### 数学/算法原理

- **gated delta rule**：state 递推 `s_t = γ_t ⊙ s_t'`，其中 `s_t' = a_t·s_{t-1} + (v_t - q_t·s_{t-1}) ⊗ β_t·k_t`（α=e^g 门控、β=e^{gk} 门控）。每步是 vec-mat 乘（`MatVecMul`）+ reduce（`ReduceSum`）+ broadcast 外积加（`OuterAddVF`）的组合。
- **门控 exp 预计算（log→linear 域）**：门向量 g/gk 在 log 域存储，循环外一次性 `Exp(gamaInUb)` 转 α=e^g，循环内只做标量 `Muls(state, α)`。省每步对整张量做 Exp——Exp 是 VF 重指令，预计算把 T 次 Exp 压成 1 次。
- **`(I+attn)^{-1}` 下三角分块前代法求逆**（chunk_gated_delta_rule stage1）：把 64×64 chunk 的求逆切成 4 个 32×32 块，对角块用 AIV Gather+Broadcast+MulAddDst 迭代求逆（`InverseAIV stage1.h:544-`），右下/左下块用 cube matmul 块前代（`AttnInverseMMCompute stage1.h:797-813`）。这是把矩阵求逆降到分块前代替换的标准数值方法。
- **chunked serial**：组内 chunk 数 = `maxGroupLength / chunkSize`，三 stage（求逆 / state 累加 / 输出）在 `p × aiCoreNum` 核上并行；组间串行（`SyncAll` 刷新 state）。这是把"内层串行时间步"外包一层"组间串行、组内并行"的两层循环。
- **varlen batch 变步长**：`actualSeqLengths[bid]` 给每个 batch 真实序列长，循环上界用 `seqEnd = seqStart + actualSeqLens_.GetValue(bid)`，padding 段不进入递推。

### 为什么有效

- **state 驻 UB / 寄存器**：把时间维串行依赖限制在片上，避免每步 GM 往返。GM 访问从 T 次降到 T/MAX_MTP 量级（`ai_infra_recurrent_gated_delta_rule` 批量 CopyIn seqLen 行）。
- **chunk 分组对齐核数**：`maxGroupLength = p × aiCoreNum × chunkSize` 让组内三 stage 满载，组间 SyncAll 次数 = `ceil(T/maxGroupLength) × B` 被压到最小。
- **门控 exp 预计算**：循环内只剩标量乘，VF 重指令（Exp）移出循环。
- **vStep 切片**：大 Dv(<=512) 时按 UB 容量切片，state 单 buffer 不溢出；小 Dv 时 vStep=Dv 一次搬完少循环开销。
- **FP32-state 累加**：长序列下 state 反复 cast 的累积误差（bf16→fp32→bf16 每步）被 FP32 驻留消除（arch35 路径）。

## 跨算子呈现（表：算子|类|arch|呈现/变体|触发条件|file:line）

| 算子 | 类 | arch | 呈现/变体 | 触发条件 | file:line |
|---|---|---|---|---|---|
| chunk_gated_delta_rule | attention (chunked linear-attention / gated delta rule; CV-fusion, AIC+AIV 1:2 paired) | A5 | chunk 内串行→chunk 间并行（T 轴 maxGroupLength 分组），双层 for：bid 外层、pos 内层按 maxGroupLength 切组，每组 RunStage1/2/3 + SyncAll | 总是 | `ops-transformer_AI/attention/chunk_gated_delta_rule/op_kernel/arch35/chunk_gated_delta_rule.h:188-208` (Process 双层 for) |
| chunk_gated_delta_rule | attention (CV-fusion, AIC+AIV 1:2 paired) | A5 | maxGroupLength = p × aiCoreNum × chunkSize（p=P_NUM 折中：太小 SyncAll 爆涨、太大 workspace 超 GM） | host tiling 总是算 | `ops-transformer_AI/attention/chunk_gated_delta_rule/op_host/chunk_gated_delta_rule_tiling.cpp:122` (maxGroupLength 公式), :119-122 (c=64, p=P_NUM) |
| chunk_gated_delta_rule | attention (CV-fusion) | A5 | FP32 vInner/state 保留 + 双 matmul tiling（mm1Fp32 vs mm1Bf16）：CalVPrime/CalStateNew 走 kIsFp32 选 mm1Fp32 | arch35 FP32-state 路径（stateDtype==DT_FLOAT） | `ops-transformer_AI/attention/chunk_gated_delta_rule/op_kernel/arch35/chunk_gated_delta_rule_stage2.h:308-323` (kIsFp32 选 mm1Fp32), `tiling.cpp:202` (stateIsFp32 才建 mmFp32C), `tiling.cpp:360` (AnalyzeDtype 拦非 950 FP32-state) |
| chunk_gated_delta_rule | attention (CV-fusion) | A2A3/A5 | (I+attn)^{-1} 下三角分块前代法求逆：对角块 INVERSE_SHAPE=32 用 AIV 迭代、右下/左下块用 cube matmul 块前代 | stage1 全路径 | `ops-transformer_AI/attention/chunk_gated_delta_rule/op_kernel/arch35/chunk_gated_delta_rule_stage1.h:544-` (InverseAIV，cluster 记 :536-580 含调用点), `stage1.h:797-813` (AttnInverseMMCompute，cluster 记 :789-813 含上一函数 DataCopyOutBf16) |
| recurrent_gated_delta_rule | attention | A2A3/A5 | time-step 串行 + dv 切片双循环（不可并行时间步，正确性前提） | 总是（受约束 loop nest，单 tile UB） | 未 trace（cluster trace_refs 为空；机制：Process/ProcessHead 对 B_/T 双循环 + vStep 切片，源码 `arch22/recurrent_gated_delta_rule.h` Compute 函数 :270-308 串行链已证） |
| recurrent_gated_delta_rule | attention | A2A3/A5 | g/gk 预算 exp 并每步只做标量 Muls（α=e^g）：UpdateGamaBeta 在 dvIdx==0 分支对 gamaUb_ 做 Adds+Exp | hasGama_/hasGamaK_ true | `ops-transformer_AI/attention/recurrent_gated_delta_rule/op_kernel/arch35/recurrent_gated_delta_rule.h:354` (UpdateGamaBeta Adds+Exp，dvIdx==0 条件分支) |
| recurrent_gated_delta_rule | attention | A5 | arch35 手写 `__simd_vf__` VecMulMatVF/OuterAddVF（MicroAPI RegTensor），state 递推全程寄存器域 | A5 (arch35) 平台 | `ops-transformer_AI/attention/recurrent_gated_delta_rule/op_kernel/arch35/recurrent_gated_delta_rule.h:408/:416/:441` (VecMulMatVF 调用), `arch35/vf_vec_mul_mat.h:24` (VecMulMatVFImpl __simd_vf__), `arch35/vf_outer_add.h:24` (OuterAddVFImpl __simd_vf__) |
| recurrent_gated_delta_rule | attention | A5 | arch35 外积 broadcast 用 `LoadDist::DIST_BRC_B32` 硬件广播（load 侧 broadcast 替代显式 Broadcast 指令） | A5 outer 积（OuterAddVFImpl） | `ops-transformer_AI/attention/recurrent_gated_delta_rule/op_kernel/arch35/vf_outer_add.h:38-39/:55-56` (LoadAlign DIST_BRC_B32 注释 "首元素 broadcast 到整个寄存器") |
| ai_infra_recurrent_gated_delta_rule | attention（线性注意力/Recurrent RNN 类，循环门控 Delta 规则；与 recurrent_gated_delta_rule 同族） | A2A3/A5 | Dv 维 vStep 切片 + UB 预算自适应：host CalUbSize 据 Dk/Dv/可选输入动态算 vStep，kernel ProcessHead for v_i in realV step vStep | host CalUbSize 总是算 | `CC4Ascend/projects/<op>/omni-ops/inference/ascendc/src/ops-transformer/attention/ai_infra_recurrent_gated_delta_rule/op_host/ai_infra_recurrent_gated_delta_rule_tiling.cpp:614-646` (CalUbSize), `:633-634` (vStep = (ubSize-usedUbBytes)/coeff, vStep<8 报错), kernel `arch22/ai_infra_recurrent_gated_delta_rule.h:336-339` (ProcessHead v_i 循环 + CopyInState) |
| ai_infra_recurrent_gated_delta_rule | attention（线性注意力/Recurrent RNN 类） | A2A3/A5 | QKV/gamaK 批量 CopyIn（seqLen 行一次）+ UB 内 offset 复用：CopyInQKV 一次 DataCopyPad 搬 seqLen 行 q/k/v(gk)，逐 token Compute 用 curQKOffset/curVOffset offset 取 | 总是（MAX_MTP 行一次搬） | `CC4Ascend/projects/<op>/omni-ops/inference/ascendc/src/ops-transformer/attention/ai_infra_recurrent_gated_delta_rule/op_kernel/arch22/ai_infra_recurrent_gated_delta_rule.h:180-214` (CopyInQKV DataCopyPad seqLen 行 + Cast), `:342-343` (curQKOffset/curVOffset offset 取) |
| ai_infra_recurrent_gated_delta_rule | attention（线性注意力/Recurrent RNN 类） | A2A3/A5 | 门控 Exp 预计算（g/gk→α=e^g）：CopyInGamaBeta Exp(gamaInUb)、CopyInQKV gamaK 路径 Exp(gamaKInUb)，kernel 入 UB 即把 log-domain 门转线性域；Compute 内 hasGama_ 直接 Muls(stateInUb, gama_)，gama_ 是逐 token GetValue 标量，nullptr 时 gama_=1 | hasGama_/hasGamaK_ true | `CC4Ascend/projects/<op>/omni-ops/inference/ascendc/src/ops-transformer/attention/ai_infra_recurrent_gated_delta_rule/op_kernel/arch22/ai_infra_recurrent_gated_delta_rule.h:320-328` (CopyInGamaBeta Exp), `:200` (CopyInQKV gamaK Exp), `:261` (Compute Muls stateInUb,gama_), `:347` (gama_=hasGama_?GetValue:1) |
| moe_distribute_combine_v2 | MC2 (Mixture-of-Experts Collect-and-Combine / AllToAllV 通信类) | A2A3/A5 | 双缓冲 flag-pong (Double Buffer)：A2 fullmesh eventId^=1、A2 layered、A5 CCU/MTE、A3 layered 均 BUFFER_NUM=2；A3 MTE 故意单缓冲 BUFFER_NUM=1（token 流控循环天然串行） | A2 fullmesh/layered、A5 CCU/MTE 全路径；A3 MTE 走单缓冲 | `ops-transformer_AI/mc2/moe_distribute_combine_v2/op_kernel/arch22/moe_distribute_combine_a2.h:343-373` (GetRankTokenNumAndDataCopy2WindowOut eventId^=1 pingpong), `op_kernel/arch22/moe_distribute_combine_v2_layered.h:57` (BUFFER_NUM=2), `op_kernel/arch35/moe_distribute_combine_v2_host_kfc.h:36` (BUFFER_NUM=2), `op_kernel/arch22/moe_distribute_combine_v2.h:224-228` (A3 MTE BUFFER_NUM=1) |

## shape 驱动选择（阈值 + 为什么）

- **chunkSize=64**（`chunk_gated_delta_rule_tiling.cpp:119` `int64_t c = 64`）：分块求逆的块尺寸（INVERSE_SHAPE=32 是其一半）。64 是 L0C/L1 与求逆 UB（inverseBuffer 5×N² float）的平衡点——改大 UB 装不下，改小求逆块数变多 cube 算量增。
- **maxGroupLength = P_NUM × aiCoreNum × chunkSize**（`tiling.cpp:122`，P_NUM 是单核最大 chunk 数）：让组内 chunk 数对齐核数满载。太小→组内 chunk 少 + SyncAll 次数 = `ceil(T/maxGroupLength)×B` 爆涨；太大→workspace（gCum/kCumDecay/vInner 等 maxGroupLength 维）超 GM。P_NUM=2（cluster 记 p=2）是 sync 次数与 workspace 的折中。
- **vStep >= 8**（`ai_infra_recurrent_gated_delta_rule_tiling.cpp:633-634`）：`vStep = (ubSize - usedUbBytes) / coeff / 8 * 8`，对齐 8×sizeof(float)=32B。vStep<8 直接报错 "shape is too big"——这不是 bug 是 shape 闸门：Dk/Dv 都接近 512 且开 g+gk 时 usedUb 逼近 UB，加 UB 或减可选输入才能过。
- **INVERSE_SHAPE=32**（chunk stage1）：64×64 chunk 的求逆切成 4 个 32×32 块，对角块 AIV 迭代求逆。改大→inverseBuffer（5×N² float）超 UB；改小→求逆块数变多 cube 算量增。
- **MAX_MTP 批量行数**（ai_infra，`tiling.cpp:620` usedUbBytes 用 MAX_MTP）：QKV 批量 CopyIn 一次搬 MAX_MTP<=8 行，GM 访问次数从 T 降到 T/MAX_MTP 量级。MAX_MTP 受 UB 行预算约束。
- **Dv <= 512 / Dk 上限**：state `[curSingleV, Dk]` 单 buffer，vStep 切片保证任意 Dv(<=512) 可装 UB；Dk 不切（每步整行 reduce）。

## 实现变体对比（A2A3 vs A5 / 算子间）

| 维度 | A2A3 (910B3) | A5 (950) | 说明 |
|---|---|---|---|
| state 递推指令 | arch22 高阶 API `MatVecMul` + `ReduceSum` + `Broadcast`（`recurrent arch22 Compute :270-308`） | arch35 手写 `__simd_vf__` `VecMulMatVF` / `OuterAddVF`（MicroAPI RegTensor，`arch35/vf_vec_mul_mat.h:24`, `arch35/vf_outer_add.h:24`） | A5 利用 256B vector_reg_width 与寄存器堆，吞吐远超 arch22 高阶 API |
| 外积 broadcast | arch22 显式 `Broadcast<float,2,1>(broadTmpInUb, deltaInUb, ...)` | arch35 load 侧 `LoadDist::DIST_BRC_B32` 硬件广播（`vf_outer_add.h:38-39`） | A5 省一次显式 Broadcast 指令 |
| FP32-state matmul | 不支持（`tiling.cpp:360` 非 950 拒 FP32 state；无 `matmulTilingFp32C`） | 支持（`tiling.cpp:202` stateIsFp32 建 mmFp32C；`stage2.h:308-323` kIsFp32 选 mm1Fp32） | A5 L0C 256KB 装得下 FP32 累加器，A2A3 L0C 131KB 装不下 |
| chunk 求逆分块 | arch22+arch35 共用 INVERSE_SHAPE=32 前代法（`stage1.h:797-813` AttnInverseMMCompute） | 同 | 求逆算法两 arch 一致，差异在 stage 内 cube/vec 指令 |
| state 数据流 | arch22 GM workspace（`tiling.cpp:147-148` highState_，非 950 时 kernel 无条件推进 offset） | arch35 UB/寄存器驻留（state 不经 GM workspace） | A5 省一次 GM 往返 |
| 门控 exp 预计算 | 两 arch 一致（CopyInGamaBeta/CopyInQKV Exp，循环外一次） | 同 | exp 预计算与 arch 无关，是循环不变量外提 |

算子间对比：

| 算子 | 时间步策略 | state 驻留 | 关键差异 |
|---|---|---|---|
| chunk_gated_delta_rule | chunked serial（组内并行 stage、组间串行 SyncAll） | GM workspace + L0C/UB（FP32-state） | 唯一能并行的：组内 maxGroupLength 个 chunk 三 stage 并行 |
| recurrent_gated_delta_rule | 彻底串行时间步 | UB 单 buffer（arch22）/ 寄存器域（arch35） | 无 chunk 分组，逐 token 串行；arch35 走 Regbase MicroAPI |
| ai_infra_recurrent_gated_delta_rule | 彻底串行时间步 | UB 单 buffer + vStep 切片 | host CalUbSize 动态算 vStep；QKV 批量 CopyIn；varlen batch 变步长 |
| moe_distribute_combine_v2 | token 流控串行（A3 MTE WaitDispatch 轮询） | UB pingpong（A2 BUFFER_NUM=2）/ 单缓冲（A3 MTE BUFFER_NUM=1） | 非 RNN 但同属"不可并行内层循环 + UB 驻留"模式；A3 MTE 因流控天然串行故单缓冲 |

## 收益

- **chunk_gated_delta_rule 组间并行**：把 `ceil(T/maxGroupLength)×B` 次 SyncAll 压到最小，组内三 stage 在 `p×aiCoreNum` 核满载——相比纯串行时间步，长序列吞吐提升正比于组内并行度。
- **recurrent / ai_infra UB-resident 递推**：state 不出 UB，GM 访问从每 token 一次降到每 vStep/chunk 一次。`ai_infra` 批量 CopyIn MAX_MTP 行，GM 访问次数从 T 降到 T/MAX_MTP 量级。
- **门控 exp 预计算**：循环内 T 次 Exp 压成 1 次，省 VF 重指令。
- **A5 Regbase MicroAPI**：arch35 VecMulMatVF/OuterAddVF + DIST_BRC_B32，吞吐远超 arch22 高阶 API（省显式 Broadcast + 寄存器域运算）。
- **FP32-state 累加**（arch35）：长序列下消除 state 反复 cast 的累积误差。
- **vStep 切片**：让大 Dv(<=512) 单 buffer 不溢出 UB，正确性前提。

## 负优化条件

- **maxGroupLength 过小**（chunk_gated_delta_rule）：组内 chunk 数少 + SyncAll 次数 = `ceil(T/maxGroupLength)×B` 爆涨，吞吐劣化。`tiling.cpp:122` 用 P_NUM=2×aiCoreNum×64 折中避免。
- **maxGroupLength 过大**：workspace（gCum/kCumDecay/vInner 等 maxGroupLength 维）超 GM，host 拒或越界。
- **arch22 开 FP32-state**：无 `matmulTilingFp32C`（`tiling.cpp:202` 仅 stateIsFp32 才建）+ L0C 131KB 装不下，`AnalyzeDtype`（`tiling.cpp:360`）拦。强行开是回归 bug。
- **vStep<8**（ai_infra）：host 拒（`tiling.cpp:634`）——shape 闸门，非 bug。加 UB 或减可选输入才能过。
- **A3 MTE 强行双缓冲**：token 流控循环（WaitDispatch 轮询 window state）天然串行，双缓冲反而浪费 UB 且增加同步复杂度。UB 紧张时双缓冲可能挤占累加 buf（`v2.h:224-228` 故意 BUFFER_NUM=1）。
- **误把 state 一次搬全 Dv**（ai_infra CopyInState）：state 随 token 变，只能逐 v_i 切片搬（每次 vStep×Dk）；误把 state 也一次搬全 Dv 会超 UB。
- **误把 nullptr gama 当 0**（ai_infra `:347`）：`gama_ = hasGama_ ? GetValue : 1`，nullptr 时 gama_=1（不变），误当 0 会把 state 乘 0 清空。

## debug 失效模式（related_negopt AC-0xx）

- **AC-028 gm_to_ub_tbuf_mte2_v_event**：GM→UB TBuf 后立即 Vector 消费缺 MTE2_V 合同。
  - `ai_infra_recurrent_gated_delta_rule` arch22 CopyInQKV 的 hasGamaK_ 路径（`arch22/ai_infra_recurrent_gated_delta_rule.h:186-202`）：先 `Duplicate<float>(gamaKLocal,0)`（V 写预清零）→ FetchEventID(V_MTE2)+SetFlag/WaitFlag → `DataCopyPad(gamaKLocal)`（MTE2 覆写）→ Exp(Cast)。V→MTE2 反向合同（先 V 写 0 后 MTE2 覆写同址 UB），当前代码已正确补 HardEvent::V_MTE2（:194-196），勿删。tmpBuff 承载的 qInUb/kInUb/stateInUb 走 TQue 生命周期（AllocTensor→DataCopyPad→EnQue→DeQue→Cast），TQue 已强制 MTE2↔V 排序（:203-217），勿误改成直接 TBuf DataCopy。
  - `recurrent_gated_delta_rule` arch22 CopyInQKV gamaK path（`recurrent_gated_delta_rule.h:198-206`）：同模式。
  - `moe_distribute_combine_v2` A3/A5 MTE 各处 DataCopyPad(mask/scale/expertIds/gamma)后紧跟 Vector(Cast/Mul/Add)，必须有 SyncFunc<MTE2_V>（`v2.h:295,326,567,612`；`a5_mte.h:331,362,695`）。漏掉 → 小 K/tail case 精度失败。
- **AC-011 cast_bf16_roundmode**：float→bfloat16_t 必须显式舍入（CAST_RINT），CAST_NONE 出整片垃圾值。
  - `ai_infra_recurrent_gated_delta_rule` arch22 Compute 出口两处（`:284` stateOut CAST_RINT、`:287` attnOut CAST_RINT）——bf16 输出。当前正确。反向升精度 bf16→fp32 入口 CopyInQKV(:212-214)/CopyInState(:231)/CopyInGamaBeta(:318) 用 CAST_NONE 合法（升精度不需舍入）。"统一改成 CAST_NONE" 是回归 bug。
  - `recurrent_gated_delta_rule` arch22 Compute（`:301` stateOut CAST_RINT、`:307` attnOut CAST_RINT）。
  - `chunk_gated_delta_rule` stage1 DataCopyOutBf16/GBK/VBeta/QPrime arch22+arch35；stage2/3 CopyOut——全算子已合规。
- **AC-037 scalar_setvalue_cross_pipeline_sync**：标量 GetValue/SetValue 跨 PIPE 读 UB/GM 缺同步。
  - `ai_infra_recurrent_gated_delta_rule` 最内层 seq_i 循环（arch22:340-352）高频 GetValue：`ssmStateIndicesGm_.GetValue(seq_i)`(:345 GM 标量读→MTE3 域)、`gamaInUb.GetValue(gbOffset)`(:347 UB 标量读→V 域)、`betaInUb.GetValue(gbOffset)`(:348 UB 标量读→V 域)。gama_/beta_ 标量从 UB GetValue 后立即在 V 指令里用，同 PIPE(V) 无跨 PIPE 问题；ssmStateIndicesGm_ 是 GM 读(MTE3)，其结果 offsetDim0 用于 CopyOutState 的 GM 写地址计算（host side scalar，非指令流），通常无竞争。风险点：若启 numAcceptedTokens 且 batch 边界，`ssmStateIndices` 偏移 seq0+numAcceptedTokens-1(:162) 越界(-1 下溢)是 shape 风险点，host 不校验数值只校验 shape。debug 若 state 写到错槽，先查 numAcceptedTokens 与 ssmStateIndices 数值正确性。
  - `recurrent_gated_delta_rule` both arch Process/ProcessHead loop over B_ and T via GetValue on cuSeqlensGm_/ssmStateIndicesGm_/betaGm_/gamaGm_。
  - `chunk_gated_delta_rule` InitMask 内 SetValue↔MTE3↔S 循环。
  - `moe_distribute_combine_v2` A3 MTE LocalWindowCopy(`v2.h:1387` SetValue 写 statePos 后 MTE3 DataCopyPad 写 GM) 与 A2(`a2.h:391` tokenNumTensor SetValue 后 S_MTE3 再 CopyUb2Gm)。statePos 递增的 scalar 写必须在 MTE3 消费前有 S_MTE3 屏障，否则 stale state → 通信死锁或错位。误删这些 SyncFunc 会偶发首轮通过/后轮失败。
- **AC-038 fetch_eventid_inner_loop_reuse**：FetchEventID 内层循环复用，长序列/大 Nv 易 timeout/hang。
  - `ai_infra_recurrent_gated_delta_rule` FetchEventID 仅在 CopyInQKV 的 hasGamaK_ 路径调用一次（arch22:194），同次调用内 Set+Wait 立即闭合（:195-196），状态机闭合干净。但 CopyInQKV 在 head_i 循环 + batch 循环内被调用，频次=Nv*B，大 Nv/大 B 下累积 FetchEventID 调用。正解：event id 提到 kernel 始末 AllocEventID 一次、循环内用固定常量 id。
  - `chunk_gated_delta_rule` stage1 InverseAIV 求逆内层循环；stage2/3 CrossCore flag 循环。
  - `moe_distribute_combine_v2` A2 fullmesh GetRankTokenNumAndDataCopy2WindowOut(`a2.h:348-371`) 在 expert/token 双层循环里反复 SetFlag/WaitFlag<MTE3_MTE2> EVENT_ID0/1 并 eventId^=1。函数末尾双 WaitFlag<MTE3_MTE2>(EVENT_ID0/1)(`a2.h:370-371`) 是必须的状态收尾，删除即 hang。
- **AC-012 multi_task_pipeline_drain / MTE3 异步写回期间复用 UB/TBuf 需反向依赖**：
  - `moe_distribute_combine_v2` A3 MTE token 循环每轮复用 tokenBuf_/rowTmpFloatBuf_/sumFloatBuf_(`v2.h:1340-1342`)，MTE3 回写 GM(`v2.h:1400-1401`)是异步，下一 token 必须等 V_MTE3 完成才能复用 buf。误把 V_MTE3 SyncFunc 当冗余删除 → 多 token case 稀疏 mismatch(buffer 被覆盖)。A2 flag-pong 的 WaitFlag<MTE3_MTE2> 同理。
- **AC-008 datacopypad_blocklen_byte_alignment / BLOCK_SIZE=32 对齐**：
  - `recurrent_gated_delta_rule` arch22 CopyInState/CopyOutState/CopyInQKV。非对齐 dk/dv/尾 chunk 用 srcGap+padding 处理。
  - `chunk_gated_delta_rule` stage1 DataCopyInBf16WithStride（arch22 workspace 布局 vs arch35）。
- **AC-009 ub_duplicate_alignment**：`recurrent_gated_delta_rule` arch35 CopyInGamaK/CopyInState/CopyInQK Duplicate when DK_!=alignDK_（`recurrent_gated_delta_rule.h:269-272`）。
- **AC-034 fp32_epilogue_multiply_order_relative_error**：scale×gCumExp×q 多因子顺序须对齐 golden，near-zero 放大 rel_err。
  - `chunk_gated_delta_rule` stage1 QPrimeCompute/GBKCompute 多因子乘。
  - `recurrent_gated_delta_rule` arch22 MatVecMul+ReduceSum fused state update and attn output（Compute `:270-308`）。
- **AC-049 vector_preclear_mte2_same_ub_race**：`recurrent_gated_delta_rule` arch22 CopyInQKV gamaK path（`recurrent_gated_delta_rule.h:198-206`）——同 AC-028 的 V→MTE2 反向合同。
- **AC-052 低精度大 N 归约 golden 参考溢出 (INVALID_REFERENCE)**：`moe_distribute_combine_v2` combine 对每个 token 在 K(topK)维累加 expertScales*ataOut，kernel 用 fp32 中间累加（`v2.h:238` rowTmpFloatBuf_/reduceFp32Buf_）算出正确有限值，golden 若用 fp16 中间累加且 K 大、scale 大易溢出 Inf → INVALID_REFERENCE——非 kernel bug，golden 须 fp32 累加。

## 硬件约束（ini 真值）

| 约束 | A2A3 (910B3) | A5 (950) | 影响 | ini 真值源 |
|---|---|---|---|---|
| L0C 容量 | 131072 B (128KB) | 262144 B (256KB) | FP32-state matmul（mmFp32C）仅 A5 可行；A2A3 `AnalyzeDtype` 拒 FP32 state | `Ascend910B3.ini:48`, `Ascend950DT_950x.ini:49` |
| L1 容量 | 524288 B (512KB) | 524288 B (512KB) | cube matmul depthA1/depthB1 预算；chunk 求逆分块 | `Ascend910B3.ini:49`, `Ascend950DT_950x.ini:50` |
| UB 容量 | 196608 B (192KB) | 253952 B (248KB) | state 单 buffer + vStep 切片阈值；ai_infra CalUbSize vStep<8 拒 | `Ascend910B3.ini:56`, `Ascend950DT_950x.ini:57` |
| vector_reg_width | （arch22 高阶 API） | 256 B | arch35 MicroAPI VecMulMatVF/OuterAddVF + DIST_BRC_B32 硬件广播 | `Ascend950DT_950x.ini:67` |
| ai_core_cnt | 20 | 8 (cube_core_cnt) | chunk 组并行核数：maxGroupLength = P_NUM × aiCoreNum × chunkSize 满载 | `Ascend910B3.ini:18`, `Ascend950DT_950x.ini:20` |
| vector_core_cnt | （arch22 与 cube 合一） | 16 | A5 AIC+AIV 1:2 paired（CV-fusion）stage 调度 | `Ascend950DT_950x.ini:22` |

> 注：chunk_gated_delta_rule cluster 记 arch35 stage1.h:62 为 matmulTilingFp32C 初始化点，实测 `arch35/chunk_gated_delta_rule_stage1.h:62` 是 qK GlobalTensor 声明（matmul 模板 `StageOneMTT` 在 :29 用 `MatmulType<...,cType>` 按 kIsFp32 选 cType；FP32-state 的 matmulTilingFp32C 构建在 host `tiling.cpp:202-210`，已标真实行号）。cluster 记 stage1.h:536-580 含 InverseAIV 调用点 :537 + 函数体起始 :544；:789-813 含上一函数 DataCopyOutBf16 :786-795 + AttnInverseMMCompute :797-813。本表已按源码真实行号校正。
