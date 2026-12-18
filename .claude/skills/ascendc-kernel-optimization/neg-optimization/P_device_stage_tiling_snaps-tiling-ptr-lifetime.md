# device_stage_tiling_snapshot_lifetime（P_device_stage_tiling_snaps）

> 跨算子补全 `device_stage_tiling_snapshot_lifetime`（debug 母 pattern AC-048）的命中形态。本 pattern 讲**device 端"入口构造、跨 stage 长期存活"的 tiling/workspace 快照的生命周期契约**：要么 tiling struct 的地址被 stage 对象长期持有，要么 workspace 区域的读写窗口被跨核 flag 配对严格夹。两类形态的共通负优化根因是**把 host/C++ 常规生命周期直觉套到 device 跨 stage 方法边界**——以为保存了 caller-local aggregate 地址后所有后续读取必然保持原值，或以为 workspace 落 GM 后对方核立即可见。覆盖两个真实算子：`moe_re_routing`（A5 Regbase，全程 `GET_TILING_DATA_WITH_STRUCT` 解栈 struct → `const * __restrict` 持指针 → stage `MoeReRoutingReRegbase/RRegbase` 成员 `tilingData_` 全程只读引用）、`mhc_pre_backward`（A5 1C2V，workspace `x_rs_grad_mm`/`x_rs` 生命周期由 `CrossCoreSetFlag/WaitFlag` mode `0x2` 的 EVENT_ID 0x9/0x8 配对严格管控）。与 AC-048（debug 母 pattern，`matmul_sigmoid_sum_custom` 单算子：stored tiling pointer 字段读取别名到后续 struct words 形成 BF16 16 / FP16 8 稳定范围塌缩）互补：AC-048 给出诊断流程与 by-value snapshot 修法，本文件给跨算子落地命中点与各算子不破契约的写法。

## pattern 本质（根因）

device 端有两类"入口构造、跨 stage 长期存活"的数据快照，生命周期契约一旦破裂即塌缩或错位：

1. **tiling struct 指针长期持有形态**（`moe_re_routing`）。kernel 入口 `GET_TILING_DATA_WITH_STRUCT(TilingData, tiling_data_in, tiling)`（`moe_re_routing_apt.cpp:54/68/78/85/99/109`）从 GM tiling blob 解出**栈上 aggregate struct `tiling_data_in`**，紧接着 `const TilingData *__restrict tilingData = &tiling_data_in`（`:55/69/79/86/100/110`）取其地址，再把该指针传给长期存活的 stage 对象（`MoeReRoutingReRegbase(&pipe, tilingData)` / `MoeReRoutingRRegbase(&pipe, tilingData)`，`:59/63/73/81/90/94/104/112`）。stage 把指针存成成员（`MoeReRoutingReRegbase` 构造 `: pipe_(pipe), tilingData_(tiling)`，`moe_re_routing_re_regbase.h:29-30`；成员声明 `const MoeReRoutingReTilingData *tilingData_`，`re_regbase.h:50`），随后在 `Init/Process/PrepareParams/CalSrcOffSet/CopyIn/CopyOut/CalcExpertTokenNum` 等跨方法全程解引用 `tilingData_->field`（`re_regbase.h:83/84/85/86/98/119/120/121/122/123/124/126/127/166/167/193/195/247/307`）。**`__restrict` 是双刃**：它向编译器声明"无 alias"，允许更激进的寄存器化/常量传播优化，但反过来它也**断绝编译器对 alias 的兜底检查**——一旦指针所指栈对象因任何原因（被后续栈帧覆写、aggregate padding 字段未初始化、字段读取别名到相邻 struct words）不再是入口解出的原值，`__restrict` 让塌缩静默发生而非报错。这正是 AC-048 母 pattern 描述的"stored tiling pointer 的字段读取别名到后续 struct words，形成稳定范围塌缩"的机制。

2. **workspace 区域跨核 flag 严格夹形态**（`mhc_pre_backward`）。MHC 反向是 1C2V（C0+V2 配对、C1+V2 配对）算子，cube 算出的中间结果 `x_rs_grad_mm`、`x_rs` 落 GM workspace 后**不靠 L2 cache 一致性、不靠时序假设**，而是靠 CrossCore flag 模式 `0x2`（`CROSS_CORE_FLAG_INDEX=0x2`，`mhc_pre_backward_utils.h:89`）下的两个 EVENT_ID 槽配对：C0 写完 `x_rs_grad_mm` 后 `CrossCoreSetFlag<0x2, PIPE_FIX>(CROSS_CORE_WAIT_FLAG_C0=0x9)`（`kernel.h:984`，EVENT_ID 0x9 来自 `utils.h:90`），V2 读前 `CrossCoreWaitFlag(CROSS_CORE_WAIT_FLAG_C0=0x9)`（`kernel.h:1037`）；V2 写完 `x_rs`（含 atomic bias_grad 贡献）后 `CrossCoreSetFlag<0x2, PIPE_MTE3>(CROSS_CORE_WAIT_FLAG_C1=0x8)`（`kernel.h:1043`，EVENT_ID 0x8 来自 `utils.h:91`），C1 读前 `CrossCoreWaitFlag(CROSS_CORE_WAIT_FLAG_C1=0x8)`（`kernel.h:992`）。**若任一 flag 缺失、EVENT_ID 写错、或 Set/Wait 顺序错（生产者未真正落 GM 就 Set、或消费者在 Wait 释放前覆写 workspace），workspace 被覆写或读到 stale 值**，输出 NaN/错位。

**两类形态的共通根因**：device 编译后跨 stage 方法边界（或跨核）的生命周期不再由 host C++ 的 RAII/作用域自然保证，而由**显式契约**（指针稳定 / flag 配对）维持。负优化发生在：(a) 把 caller-local aggregate 地址传给生命周期更长/更不确定的对象而不做 by-value snapshot；(b) 跨核 workspace 数据流不开 flag 或 flag 三元组（mode/PIPE/EVENT_ID）错配——二者都是"以为保存地址/落 GM 后对方必然见到原值"的错误假设。

**与 AC-048 母 pattern 的边界**：AC-048 的判别性现象是"输出稳定只覆盖完整 extent 的某个小前缀，前缀大小恰好等于另一个 tiling 字段（tileCount/active core count/lane count）"——是 tiling 指针塌缩的**特征指纹**。本文件两算子中，`moe_re_routing` 是 tiling 指针形态但**无已知塌缩故障**（`__restrict` + 全程只读是设计正确用法，是"如何不破契约"的正例），`mhc_pre_backward` 是 flag 形态（不是 tiling 指针塌缩，但同属 device 数据生命周期契约）。母 pattern 给诊断流程（排除 role 映射 → 探测 extent 别名 → by-value snapshot 修法），本文件给跨算子落地命中与各算子的契约维持写法。

## 跨算子命中点

| 算子 | 类 | 命中分支 file:line | 失效模式 |
|---|---|---|---|
| moe_re_routing | moe（A5 Regbase，FP4/FP8/int8/bf16 等多 dtype 路径，R 与 Re 两系列） | 入口解栈 struct + 取址 + 持指针：`moe_re_routing_apt.cpp:54/55`（`MOE_RE_ROUTING_RE_WITHOUT_SCALE` 分支 `GET_TILING_DATA_WITH_STRUCT(MoeReRoutingReTilingData, tiling_data_in, tiling)` → `const MoeReRoutingReTilingData *__restrict tilingData = &tiling_data_in`）、`:68/69`（`RE_WITH_SCALE_FLOAT`）、`:78/79`（`RE_WITH_SCALE_FLOAT8_E8M0`）、`:85/86`（`R_WITHOUT_SCALE`，struct 类型切 `MoeReRoutingRTilingData`）、`:99/100`（`R_WITH_SCALE_FLOAT`）、`:109/110`（`R_WITH_SCALE_FLOAT8_E8M0`）；指针传入 stage：`:59/63/73/81`（Re 系列 `MoeReRoutingReRegbase<...>(&pipe, tilingData)`）、`:90/94/104/112`（R 系列 `MoeReRoutingRRegbase<...>(&pipe, tilingData)`）；stage 持指针成成员并全程解引用：`moe_re_routing_re_regbase.h:29-30`（构造 `: pipe_(pipe), tilingData_(tiling)`）、`:50`（`const MoeReRoutingReTilingData *tilingData_` 成员声明）、`:83-87`（`tokenSize_/tokenSizeOrigin_/scaleSize_/rankNum_/expertNum_ = tilingData_->...` 拷贝到本地标量——这是正确的 by-value snapshot 模式，规避了字段读取别名风险）、`:98`（`CeilAlign(tilingData_->ubFactor, ...)` 仍在用指针）、`:119-127`（`rIdx_/eIdx_/rNum_/eNum_` 循环里直接读 `tilingData_->blockNumR/blockFactorR/blockNumE/blockFactorE`）、`:166-167`（`rIdx_*tilingData_->blockFactorR` 等 offset 计算）、`:193/195`（`tilingData_->ubFactor` 在 ubFactor 计算）、`:247`（`for eIdx += tilingData_->coreNum` 循环步长）、`:307`（`tilingData_->idxType` 分支判定） | tiling 指针塌缩（理论风险，当前代码无已知故障）：`tiling_data_in` 是入口栈 aggregate，若编译器在后续大量函数调用后把该栈区域复用/部分覆写，且 `tilingData_` 仍解引用 `tilingData_->field` 读字段（`re_regbase.h:98/119-127/166-167/193/195/247/307`），可能读到错误值；`__restrict`（`apt.cpp:55/69/79/86/100/110`）断绝编译器 alias 兜底检查，让塌缩静默；当前代码已用 by-value snapshot（`:83-87` 把关键字段先拷成本地标量）规避了字段别名风险，是**正确的持指针写法正例**；负优化点：若改重构时把 `:83-87` 的本地拷贝删掉、改回全程 `tilingData_->field`，或在 stage 间复用同一 struct 指针但中途 `GET_TILING_DATA_WITH_STRUCT` 重新解出覆盖栈区，会触发 AC-048 母 pattern 描述的范围塌缩 |
| mhc_pre_backward | mhc（Manifold-Constrained Hyper-Connections 反向梯度，A5 Regbase/MicroAPI + Cube-Vector 融合 1C2V 范式） | workspace `x_rs_grad_mm`/`x_rs` 生命周期由 CrossCore flag mode `0x2` 配对严格管控：flag 常量 `mhc_pre_backward_utils.h:89`（`CROSS_CORE_FLAG_INDEX=0x2`，mode `0x2` per-core 点对点）、`:90`（`CROSS_CORE_WAIT_FLAG_C0=0x9`）、`:91`（`CROSS_CORE_WAIT_FLAG_C1=0x8`）；C0 写完 `x_rs_grad_mm` Set 0x9：`kernel.h:984`（`AscendC::CrossCoreSetFlag<CROSS_CORE_FLAG_INDEX, PIPE_FIX>(CROSS_CORE_WAIT_FLAG_C0)`，PIPE_FIX 表 Fixpipe L0C→GM 写完才 Set）；C1 读前 Wait 0x8：`kernel.h:992`（`AscendC::CrossCoreWaitFlag(CROSS_CORE_WAIT_FLAG_C1)`，等 V2 把 `x_rs` 写好）；V2 读前 Wait 0x9：`kernel.h:1037`（`AscendC::CrossCoreWaitFlag(CROSS_CORE_WAIT_FLAG_C0)`，等 C0 的 `x_rs_grad_mm`）；V2 写完 `x_rs`（含 atomic bias_grad 累加，参 `:1003-1004` enAtomic gate）Set 0x8：`kernel.h:1043`（`AscendC::CrossCoreSetFlag<CROSS_CORE_FLAG_INDEX, PIPE_MTE3>(CROSS_CORE_WAIT_FLAG_C1)`，PIPE_MTE3 表 UB→GM 写完才 Set）；C0 计算 `ProcessC0:964-985`（mm0 算 `h_mix_grad @ phi → x_rs_grad_mm` 落 workspace `GetXRsGradOffset`，Set 0x9 通知 V2）；C1 计算 `ProcessC1:988-1006`（Wait 0x8 后 mm1 算 `h_mix_grad^T @ x_rs → gradPhi`）；V2 计算 `ProcessV2Pipeline:1009-1044`（Wait 0x9 读 `x_rs_grad_mm`、算 `x_rs`、Set 0x8 通知 C1） | workspace 错位/NaN（flag 配对失配时）：(a) 缺 `CrossCoreSetFlag<0x2,PIPE_FIX>(0x9)`（`kernel.h:984`）→ V2 `WaitFlag(0x9)`（`:1037`）永久阻塞 → hang/507014；(b) 缺 `CrossCoreSetFlag<0x2,PIPE_MTE3>(0x8)`（`:1043`）→ C1 `WaitFlag(0x8)`（`:992`）永久阻塞；(c) EVENT_ID 写错（如把 Set 0x9 写成 Set 0x8）→ flag 槽位错配，对端 Wait 等不到或等错事件 → hang 或读到 stale workspace（C1 在 V2 真正写完前读 `x_rs` → NaN/错位）；(d) PIPE 错（如 Set 0x9 把 `PIPE_FIX` 换成 `PIPE_MTE1`）→ 数据未真正落 GM 就 Set flag → V2 读到 stale/半写值；(e) buffIdx 双缓冲（`VEC_CORE_VECIDX_MOD`，`:968/994`）下 flag 槽跨轮不闭合 → 隔轮卡死或 stale 污染；flag 三元组（mode 0x2 / EVENT_ID 0x9·0x8 / PIPE FIX·MTE3）任何一处错配都破坏 workspace 生命周期契约 |

> 命中点说明：`moe_re_routing` 覆盖 Re 系列（3 个 TilingKey 分支 `:54/68/78`）与 R 系列（3 个 `:85/99/109`）共 6 处 `GET_TILING_DATA_WITH_STRUCT + const *__restrict` 模式，stage 类 `MoeReRoutingReRegbase`（`re_regbase.h`）与 `MoeReRoutingRRegbase`（`r_regbase.h`）同构持指针。`mhc_pre_backward` 覆盖 1C2V 两对 handoff（C0→V2 用 0x9、V2→C1 用 0x8），mode `0x2` per-core 点对点（非 collective，不要求所有 AIV 参与，但仍须 C0/C1/V2 各自的 Set/Wait 配对闭合）。共 2 算子，moe + mhc 两类，与 AC-048（`matmul_sigmoid_sum_custom` 单算子 GEMM+activation fusion）合起来覆盖 tiling 指针形态的 3 个算子族（moe / mhc-flag / matmul-fusion）。

## 判据信号

精度特征（强信号——指向 AC-048 母 pattern 的 tiling 指针塌缩）：

- 输出稳定只覆盖完整 extent 的某个小前缀；前缀大小恰好等于另一个 tiling 字段（tileCount/active core count/lane count）。AC-048 的 `matmul_sigmoid_sum_custom` 实测：要求 64 元素时 BF16 extent 稳定塌缩为 16、FP16 塌缩为 8，输出 100% mismatch。
- extent 与相邻 tiling struct 字段逐值一致的别名映射（如 logical H 读成 active-core count）。
- 大幅修改 Vector API、TBuf 容量、GM tiling 载入或 Cube 算法后，最终签名仍精确不变（指向非数学路径的元数据塌缩）。

hang/同步信号（强信号——指向 mhc flag 形态的 workspace 生命周期破裂）：

- kernel 长时间无输出被 watchdog kill，build/import/Python 构造都正常，卡在实际 kernel 执行阶段。设备报 `507014`（cross-core barrier mismatch）或类似。
- 改了 `CrossCoreSetFlag`/`CrossCoreWaitFlag` 任一参数（mode/EVENT_ID/PIPE）后从 PASS 变 hang，或从 hang 变另一种 hang。
- 双缓冲场景隔轮卡死：buffIdx 翻转下 flag 槽跨轮不闭合（mhc `VEC_CORE_VECIDX_MOD` 双缓冲）。

弱信号（需结合源码复核）：

- 部分配置 PASS、部分 hang：tail 分支或空 sub-core 分支单边跳过 Set/Wait（与 AC-016/P_CrossCoreSetFlag_WaitFlag 同源）。
- DumpTensor 显示 producer 端值正确，consumer 端读到旧值/0/上一 task 残留——workspace flag PIPE 错配的典型症状。
- 首轮失败第二轮通过——flag 槽残留 SET 状态跨轮污染。

排除信号（不是本 pattern）：

- extent 随运行**随机变化**（非稳定塌缩）→ 先查未初始化内存、越界和同步（AC-048 §反例），不优先套本 pattern。
- stage 直接按值接收所有标量，或 caller 对象生命周期明确覆盖整个 kernel → 不存在指针塌缩风险，需找其他证据。`moe_re_routing` 的 by-value snapshot（`re_regbase.h:83-87`）即属此类安全形态。
- mhc 反向 hang 但 flag 配对正确 → 查 1C2V 集体队列参与（AC-016）、coreIdx 映射，不是 workspace 生命周期问题。
- mhc 单 BS 块/单 chunk 即失败 → 数学公式/矩阵布局/cube tile 对齐问题，不是 flag 配对（flag 仅多块场景触发）。

误用信号（修复反推错误）：

- 为"防 tiling 塌缩"把 `moe_re_routing` 的 `__restrict`（`apt.cpp:55/69/79/86/100/110`）删掉 → 失去寄存器化优化，duration 劣化；正确是保留 `__restrict` + 用 by-value snapshot（`:83-87`）规避字段别名。
- 为"防 flag 失配"把 mhc flag 改成 `SyncAll`/`PipeBarrier<PIPE_ALL>` 兜底 → 1C2V 下 `SyncAll` 性能差且语义不等价（参 AC-016），正确是精确配对 mode/EVENT_ID/PIPE 三元组。

判别要点：先看现象是"稳定小前缀塌缩"（AC-048 tiling 指针形态）还是"hang/507014"（mhc flag 形态）；前者查 stage 是否长期持 caller-local 指针、字段是否被 by-value snapshot 兜底，后者查跨核 Set/Wait 三元组配平。

## 规避

### tiling 指针形态（moe_re_routing：持指针但不破契约）

1. **持指针 + by-value snapshot 关键字段**：`moe_re_routing` 的正解写法是 stage 持 `const TilingData *tilingData_`（`re_regbase.h:50`）做长期引用，但在 `PrepareParams`/`Init` 早期把**所有循环边界/offset 步长相关的关键字段**先拷成本地标量（`re_regbase.h:83-87` 的 `tokenSize_/tokenSizeOrigin_/scaleSize_/rankNum_/expertNum_`）。后续循环（`:119-127/166-167/247`）优先读本地标量，仅在非循环判定（`:98/307`）或一次性计算（`:193/195`）才解 `tilingData_->field`。这样即使编译器对栈 aggregate 有复用/寄存器化，关键字段已固化成本地标量不受影响。
2. **`__restrict` 保留**：`apt.cpp:55/69/79/86/100/110` 的 `const *__restrict` 不要删。`__restrict` 向编译器声明无 alias，是正确优化提示；塌缩风险由 by-value snapshot 兜底，不由删 `__restrict` 解决。
3. **不中途重新解 struct 覆盖栈区**：`GET_TILING_DATA_WITH_STRUCT` 在入口解一次（`apt.cpp:54/68/78/85/99/109`）即可，stage 持指针后不要再调 `GET_TILING_DATA_WITH_STRUCT` 重解覆盖同一栈区——否则 stage 持的指针所指区域被覆写。若需切换 tiling 分支，用不同 TilingKey 走不同 stage 实例，不复用同一 struct 槽。
4. **重构成 AC-048 修法时须同步审字段读取**：若把 stage 从持指针改成 by-value snapshot（AC-048 修法），须审所有 `tilingData_->field` 解引用点（`re_regbase.h:83/84/85/86/87/98/119/120/121/122/123/124/126/127/166/167/193/195/247/307` 共 19 处），全改成读本地拷贝；漏一处仍可能塌缩。

### workspace flag 形态（mhc_pre_backward：flag 配对严格夹）

5. **mode/EVENT_ID/PIPE 三元组逐对配平**：mhc 用 mode `0x2`（`utils.h:89`）下的两个 EVENT_ID 槽：C0→V2 用 0x9（Set `kernel.h:984` ↔ Wait `:1037`）、V2→C1 用 0x8（Set `:1043` ↔ Wait `:992`）。改任一 EVENT_ID 值须 Set/Wait 两侧同步；改 mode（如迁 collective 协议）须按目标协议重定（参 P_CrossCoreSetFlag_WaitFlag）。
6. **PIPE 须匹配数据可见性**：mhc 的 C0 Set 用 `PIPE_FIX`（Fixpipe L0C→GM 写完）、V2 Set 用 `PIPE_MTE3`（UB→GM 写完）——Set 的 PIPE 是**生产者完成数据的那条 pipe**。Wait 不带 PIPE 参数（AscendC `CrossCoreWaitFlag` 重载），但消费侧后续读数据的 pipe 须与生产 pipe 的可见性契约一致。换 PIPE（如把 mm0 的 Fixpipe 换 MTE3）须 Set 同步换。
7. **buffIdx 双缓冲 flag 槽须跨轮闭合**：mhc 的 `VEC_CORE_VECIDX_MOD` 双缓冲（`kernel.h:968/994`）下，每轮每方向都要有完整 Set/Wait 对，tail 轮少配一轮会致下一轮 flag 槽不闭合。参 P_CrossCoreSetFlag_WaitFlag §cvPingPong 双缓冲 4 路全配规则。
8. **workspace 落 GM 与 flag Set 顺序不可颠倒**：生产者必须先真正落 GM（Fixpipe/`DataCopyPad` 排空）再 `SetFlag`，消费者 `WaitFlag` 释放后才读。mhc 的 `mm0.End()`（`kernel.h:981`）在 `SetFlag(0x9)`（`:984`）之前、`mm1.End()`（`:1005`）在循环内 Wait 之后——顺序不可调。

### 不要这样修

9. **不要靠"L2 cache 一致性"兜底跨核可见性**：mhc 的 workspace 跨核可见完全靠 flag，不靠 cache；删 flag 改纯时序假设（"V2 启动晚于 C0 故一定能读到"）必崩。
10. **不要把 tiling 指针形态与 flag 形态混修**：moe 的 tiling 指针塌缩是单核内生命周期问题，加 CrossCore flag 无意义；mhc 的 workspace 错位是跨核可见性问题，改 tiling snapshot 无意义。两形态根因不同，修法不可混。
11. **不要为"防塌缩"放宽精度/固定 case extent**：AC-048 §反例明确——不得通过固定某个 case 的 extent、修改 reference、放宽精度或 host fallback 规避 tiling 指针塌缩；应改 by-value snapshot。

### 验证纪律

12. moe_re_routing 改重构后必测：多 dtype 路径（FP4/FP8/HIF8/int8/bf16 全跑）、Re 与 R 两系列、`tokenSizeOrigin` 奇偶边界（参 P_datacopypad_blocklen_byte FP4 byte 跨界），确认无稳定小前缀塌缩。
13. mhc_pre_backward 改 flag 后必测：多 BS 块（`totalLength_>SINGLE_M`）、多 ND block、双缓冲 buffIdx 翻转边界，确认无 hang/NaN；bias_grad 与 gradPhi 分别验（两条独立 atomic + flag 路径）。

## 关联技巧互引

- **AC-048 device_stage_tiling_snapshot_lifetime（debug 母 pattern）**：本文件是其跨算子命中补全。AC-048 给 `matmul_sigmoid_sum_custom` 单算子的诊断流程（排除 role 映射 → 探测 extent 别名 → by-value snapshot 修法 → basic 2/2 + authoritative 22/22 验证）与判别性指纹（稳定小前缀塌缩）；本文件补 `moe_re_routing`（tiling 指针正例形态——持指针 + by-value snapshot 不破契约）与 `mhc_pre_backward`（workspace flag 形态——同属 device 数据生命周期契约但机制不同）。判别按现象（稳定塌缩 vs hang/507014）区分两形态。
- **P_CrossCoreSetFlag_WaitFlag-mode-eventid-pairing**：mhc_pre_backward 的 workspace flag 配对（mode `0x2`/EVENT_ID 0x9·0x8/PIPE FIX·MTE3）是 P_CrossCoreSetFlag_WaitFlag 在 1C2V 反向算子上的具体命中。P_CrossCoreSetFlag_WaitFlag 讲 Set/Wait 三元组配平的通用规则与跨代 mode 重选，本文件讲 mhc 这个具体算子的两对 handoff 落点与 buffIdx 双缓冲闭合——两文件合看覆盖 mhc flag 的全部失效面（通用三元组规则 + 算子专属双缓冲/tail）。
- **AC-016 mixed_aic_aiv_coreidx_crosscore_hang**：mhc_pre_backward 是 1C2V（cube+vec）算子，1C2V 集体队列参与、coreIdx 映射、collective mode `0x2`/`4U` 的所有 AIV 参与规则见 AC-016。本 pattern 讲 workspace 生命周期（flag 配对），AC-016 讲 MIX 整体为什么会挂 + 怎么分诊 ring flag vs global SyncAll——hang 走 AC-016 分诊，workspace 错位/NaN 走本 pattern。
- **P_datacopypad_blocklen_byte-arch22ws-vs-arch35-fp4-mhc**：moe_re_routing 与 mhc_pre_backward 在 P_datacopypad 文件中也命中（moe 的 FP4 byte 跨界、mhc 的 D 非 64 对齐 tiling 拒绝），但角度是搬运字节对齐；本文件角度是 tiling 指针/workspace flag 生命周期。两维度独立（搬运粒度 vs 数据生命周期），同一算子须分别处理。
- **P_atomic_scatter_add_dataco-scatter_pa_kv-mhc-pre-bwd**：mhc_pre_backward 的 bias_grad atomic scope（ProcessV1 `:762-766`）与 gradPhi enAtomic（ProcessC1 `:1003-1004`）在 P_atomic_scatter 文件中命中，角度是丢更新/atomic 纪律；本文件角度是 workspace flag 生命周期。atomic scope 与 flag 配对是 mhc 的两个独立正确性维度，须分别配平。
