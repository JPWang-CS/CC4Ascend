# vector_preclear_mte2_same_ub_race（P_vector_preclear_mte2_same）

同一 UB（VECIN/TBuf local tensor）上先用 `Duplicate` 等 PIPE_V 指令预填/预清零、紧接着用 PIPE_MTE2 `DataCopyPad`/`DataCopy` 覆写，两条 writer 属不同流水线，C++ 源码顺序不构成执行顺序。仅靠 `PipeBarrier<PIPE_V>` 只约束 PIPE_V 内部，跨不过 V→MTE2 的流水线墙，MTE2 可能抢在 V 之前发起对同一 UB 的写、或 V 在 MTE2 之后才落盘，导致搬运行被零/填充值覆写、或预填行被搬运覆写。结果随 task 序号/边界条件呈稀疏脏值或随机大误差，单 task / 整齐 shape 常侥幸对。

本篇是跨算子专篇，覆盖 3 个算子：`quant_flash_attn`（attention 类，VecFaBlock 输出区多 section 复跑前预清零）、`allto_all_matmul`（mc2 类，910B UB 手动布局下 isSegmentK 路径 UB 重用易踩踏）、`moe_distribute_combine_v3`（mc2 类，A5 MXFP8 量化前 Duplicate 预填 padding 值防脏数据——本 pattern 的正向范例）。三算子均不在 AC-049（同 pattern 旧版总览，覆盖 attention/mc2/moe/nn-matmul/mhc/posembedding 六类 11 算子）的 manifestation 列表内，本篇为其增量补全。

## pattern 本质（什么失效、为什么——硬件/算法根因）

### 两条 writer 在不同流水线，源码顺序不传递

`Duplicate`（标量广播填值）派发到 **PIPE_V**，`DataCopyPad`/`DataCopy`（GM→UB 搬运）派发到 **PIPE_MTE2**。两者写同一物理 UB 地址区间时，硬件按各自流水线独立排队执行，**C++ 语句先后不等于执行先后**。要让 V 写先于 MTE2 写落盘（或确保 MTE2 写不被 V 的预填值覆盖），必须显式建立 V→MTE2 的跨流水线依赖，否则二者是 writer race。

预清零/预填的常见动机有二：(1) `DataCopyPad` 可能不填满整块 buffer，先清零兜底防 tail/对齐区脏数据；(2) 量化通信场景下，未填特定 padding 值会让后续按 256B 算 scale 的反量化读到脏数据致精度 FAIL（`moe_distribute_combine_v2_a5_mte.h:916` 即此动机）。无论哪种动机，引入第二条流水线 writer 就引入竞争，必须配对显式 event。

### 为什么 PipeBarrier<PIPE_V> / PipeBarrier<PIPE_MTE2> 不修复

`PipeBarrier<PIPE_V>` 只在 PIPE_V 流水线内部插栅栏，约束前后两条 V 指令的顺序，**跨不过 V 与 MTE2 的流水线墙**。同理 `PipeBarrier<PIPE_MTE2>` 也只约束 MTE2 内部。要建立 V→MTE2 的依赖，必须用显式 event：

```cpp
event_t e = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE2));
SetFlag<HardEvent::V_MTE2>(e);   // V 端置位
WaitFlag<HardEvent::V_MTE2>(e);  // MTE2 端等待
// 此后 MTE2 DataCopyPad 才可发起
```

或等价的 `SetWaitFlag<HardEvent::V_MTE2>(HardEvent::V_MTE2)` 单边形式、或 `SyncFunc<HardEvent::V_MTE2>()`（A5 高阶封装，`moe_distribute_combine_v2_a5_mte.h:918` 即此形式）。

### 为什么稀疏、随 task 序号恶化

writer race 的胜出方取决于 V 与 MTE2 的派发延迟、UB bank 冲突、前序流水填充程度。单 task / 整齐 shape 下 V 与 MTE2 间隔稳定可能总是一方先完成；多 task / tail / 边界条件下间隔抖动，竞争结果翻转，表现为：

- 首个 task 或受控 affine path 正确，连续多 task 后出现稀疏脏值或随机大误差。
- 同一行 candidate row 局部算术正确，tensor-wide 结果随 task 序号缺行/错行。
- 加 MTE3 drain 只部分改善（治错方向），盲加 event 可能进一步放大误差（建错方向的依赖）。

## 跨算子命中点

下表覆盖 3 个算子。`moe_distribute_combine_v3` 的 kernel 实现复用 v2 头文件（`v3_apt.cpp:23` `#include "../../moe_distribute_combine_v2/arch35/moe_distribute_combine_v2_a5_mte.h"`、`v3_a3.cpp:23` `#include "../../moe_distribute_combine_v2/arch22/moe_distribute_combine_v2.h"`），故 file:line 指向 v2 头文件实际位置。

| 算子 | 类 | 命中分支 file:line | 失效模式 |
|---|---|---|---|
| quant_flash_attn | attention | `quant_flash_attn_kernel_mxfp8.h:191`（kernel 主循环前 `vecFaBlock.ClearOutput()`）；`ClearOutput` 体在 `arch35/quant_flash_attn_block_vec_mxfp8.h:237-248`（`SetFlag<MTE3_V>`→`InitOutputSingleCore`→`WaitFlag<MTE3_V>`→`SyncAll`）；`vecFaBlock` 声明于 `:98`、`ProcessVec1` 调用点 `:634/:636` | 条件/变体 + 正向范例并存。`ClearOutput` 在多 section 复跑前用 `InitOutputSingleCore`（PIPE_V 全核清零 GM/UB 输出区），其后 `ProcessVec1` 产出的结果再经 Fixpipe 写回同一输出区。输出区清零属 MTE3/V→MTE3 反向依赖链（用 `MTE3_V` event 显式闭合，`block_vec_mxfp8.h:240/245`），结构上规避了写回覆盖未消费完的前一 section 数据；若误删该 `MTE3_V` 配对、或把 `ClearOutput` 改成同 UB 上 `Duplicate` 后立即 MTE2 搬入而无 `V_MTE2` 即触发本 pattern。debug 信号：多 section 场景首个 section 对、后续 section 稀疏出现前 section 残值或全零行 |
| allto_all_matmul | mc2 | tiling `arch22/allto_all_matmul_tiling_910b.cpp:40`（`USED_UB_SIZE = 160 * 1024` 手动 UB 布局）、`:144`（`using Block32B = BaseBlock<T, 32>`）、`:1551/1552/1553`（`Block32B<float>::AlignUp(...)` 算 quantScale/smoothScale/absTensor 占用）、`:1555/1558`（`doubleBufferSize`/`copyTokenNum = ubLeftForCopyTensor / AlignUp(tokenSize)`）、`:1561`（`isSegmentK = doubleBufferSize<=0 \|\| ubLeftForCopyTensor<=0 \|\| copyTokenNum==0`）；kernel `arch22/allto_all_matmul.h:653`（`if (isSegmentK)` 分支）、`:360/364/366`（UB offset 手算 `Block32B<float>::AlignUp`）、`:576`（midElementCnt 重算） | 直接命中（结构性脆弱）。910B 160KB UB 手动分区 pingpong，tokenSize 经 32B `AlignUp` 后多 buffer 物理相邻、无独立 TBuf 隔离。`isSegmentK=true`（即 `copyTokenNum==0`、UB 装不下双缓冲）时退化为单缓冲路径（`allto_all_matmul.h:653`），该路径下若同 UB 先 `Duplicate` 预填量化 padding/smoothScale 初值、再 `DataCopyPad` 搬入 token，缺 `V_MTE2` 即触发踩踏：多 token 累积后 absTensor/quantScale/copyTensor 物理相邻区被零/填充值污染，反量化 scale 全错致 matmul 输出大面积双位数误差。`Block32B<AType>::AlignUp(absOffset)`（`:385/583`）注释"换成AType可能不一定32B对齐"是次生风险点——非 32B 对齐的 cast buf 与相邻 buf 间距不足时更易被 V 指令物理写入越界覆盖（叠加 AC-013 tbuf_veccalc_buffer_corruption） |
| moe_distribute_combine_v3 | mc2 | kernel 复用 v2：`moe_distribute_combine_v3/op_kernel/arch35/moe_distribute_combine_v3_apt.cpp:23` 引 `moe_distribute_combine_v2/arch35/moe_distribute_combine_v2_a5_mte.h`、`arch22/moe_distribute_combine_v3_a3.cpp:23` 引 `moe_distribute_combine_v2/arch22/moe_distribute_combine_v2.h`；正向命中点 `moe_distribute_combine_v2_a5_mte.h:916`（`Duplicate(singleByteTok, QUANT_PADDING_VALUE, Align128(axisH_) * sizeof(ExpandXType))`）→`:918`（`SyncFunc<HardEvent::V_MTE2>()`）→`:919`（`DataCopyPad(expandXInTensor_, expandXGM_[...], expandXCopyParams, copyPadExtParams)`）；多 buf 复用 `moe_distribute_combine_v2.h:665-668`（`InitBuffer(tokenBuf_/rowTmpFloatBuf_/mulBuf_/sumFloatBuf_)` 各自独立 TBuf 物理隔离） | 正向范例（显式 V_MTE2 闭合 + 物理隔离）。A5 MXFP8 量化通信路径在 token 搬入前显式预填 `QUANT_PADDING_VALUE`（:916）——动机是后续按 256B 算 scale，未填 padding 值会让脏数据进 scale 致精度 FAIL。本算子已用 `SyncFunc<V_MTE2>`（:918）显式建 V→MTE2 依赖，是本 pattern 的正向规避范例。若误删该 `SyncFunc`、或把 `singleByteTok` 与 `expandXInTensor_` 的 V 预填与 MTE2 搬入换成不同 UB 但合并 TBuf 即触发 race。多 buf 复用（`tokenBuf_`/`mulBuf_`/`rowTmpFloatBuf_`）通过各自独立 `InitBuffer` 物理隔离（:665-668）从结构上消除同 UB writer race，是 AC-049 §「结构性物理隔离」的正向落地。注：JSON 记 `a5_mte.h:833` 但实际 `Duplicate` 在 `:916`（`:833` 是 `SplitCoreCal` 函数体起始，非命中点）；`:916` 才是 V 预填 + MTE2 搬入的闭合点 |

覆盖：2 类 3 个算子（attention 1 + mc2 2）。file:line 均经 ops-transformer_AI 仓源码 trace 核对。`quant_flash_attn` 命中点在 arch35 MXFP8 路径；`allto_all_matmul` 在 arch22（910B）tiling + kernel；`moe_distribute_combine_v3` 通过 v3→v2 头文件 include 复用，命中点落在 v2 头文件。

## 判据/信号（怎么识别——错误码/现象/精度特征）

强信号：

- **首个 task / affine-only probe 正确，连续多 task 后出现稀疏脏值或随机双位数最大误差**。V 与 MTE2 在单 task 内间隔稳定，多 task 累积抖动才翻转竞争结果。
- **某行 candidate row 的局部算术与 Cube/workspace 一致，但 tensor-wide 缺该行的 GM 输入贡献（如 quantScale、smoothScale、token 前缀行）**。Cube 本身对，后续 V 反量化/add/mul 读到被预填值覆盖或未搬运完的 UB。
- **`DataCopyPad` 已配置右侧 padding（`isPad=true` / `rightPadding>0`），全 buffer `Duplicate` 在语义上冗余**。这是结构性信号——预清零是兜底心理而非必要初始化（`quant_flash_attn` 的 `ClearOutput` 不属此，它是 GM 输出区 MTE3 链）。
- **量化通信场景：未填 padding 值即按 256B 算 scale → scale 全错 → matmul/反量化输出大面积 FAIL**（`moe_distribute_combine_v3` MXFP8 路径的判别性信号，区别于纯清零 race）。
- **UB 手动布局（`USED_UB_SIZE` + `Block32B<float>::AlignUp`）多 buf 物理相邻、无独立 TBuf**（`allto_all_matmul` 910B tiling），单缓冲路径（`isSegmentK`/`copyTokenNum==0`）下 race 与 AC-013 物理越界叠加。
- **加 MTE3 drain 只部分改善**（治错方向），**盲加 event 进一步放大误差**（建错方向依赖）。

排除信号（不是本 pattern）：

- 预填与搬运使用**不同 UB buffer** → 无 writer race，本 pattern 不适用（`moe_distribute_combine_v2.h:665-668` 多 buf 各自独立 TBuf 即属此，是结构性规避）。
- GM→UB 后立即被 V 指令消费（**读**竞争，非写竞争）→ 读 AC-028（gm_to_ub_tbuf_mte2_v_event，方向是 MTE2→V）。
- GM 写回后的 UB 重用（MTE3 异步读源 UB，Vector 抢先覆写）→ 读 AC-012（multi_task_pipeline_drain，方向是 MTE3→V 反向依赖）。`quant_flash_attn` 的 `ClearOutput` 用 `MTE3_V` 属此链而非本 pattern 的 `V_MTE2`。
- UB layout 32B 对齐截断（`Block32B<AType>::AlignUp` 换 dtype 后非 32B 对齐）致丢字节 → 读 AC-008（datacopypad_blocklen_byte_alignment）；与本 pattern 是两个独立维度，叠加时分别处理。
- TBuf 多 buffer 物理越界覆盖（V 指令写入超逻辑边界覆盖相邻 buf）→ 读 AC-013（tbuf_veccalc_buffer_corruption）；与同 UB race 区分：AC-013 是相邻 buf 被越界写、本 pattern 是同 UB 两 writer 竞争。

误用信号（修复反推错误）：

- 把宽泛 `PipeBarrier<PIPE_ALL>` 当通用修复贴在 `Duplicate` 与 `DataCopyPad` 之间 → 部分实现下 `PIPE_ALL` 不保证 V→MTE2 的 writer 顺序，稀疏脏值仍偶发。须显式 `HardEvent::V_MTE2` / `SyncFunc<V_MTE2>` 建 V 端 Set / MTE2 端 Wait 的有向依赖。
- 在量化 padding 是必要语义（`moe_distribute_combine_v3` MXFP8 的 `QUANT_PADDING_VALUE`）的场景直接删 `Duplicate` 预填 → 删出独立精度 bug（scale 算到脏数据）。必须先证明 `DataCopyPad` padding 覆盖该区域或 padding 值非语义必要，否则不能删。

## 规避（怎么写 kernel 不踩——正向建议）

### 区分三类动机，分别处理

1. **冗余兜底型**（预清零防 `DataCopyPad` tail 不填满）：先确认 `DataCopyPadExtParams` 的 `isPad` / `leftPadding` / `rightPadding` 是否已覆盖 invalid region。若已覆盖，全 buffer `Duplicate(0)` 是冗余 writer，**删除预清零是首选修复**，从结构上消除第二条流水线竞争。
2. **语义必要型**（预填特定 padding 值是算法语义，如量化通信的 `QUANT_PADDING_VALUE`）：**不能删**，必须保留 `Duplicate` 并配对显式 `V_MTE2` 闭合。正向范例：`moe_distribute_combine_v2_a5_mte.h:916` `Duplicate` → `:918` `SyncFunc<V_MTE2>` → `:919` `DataCopyPad`。
3. **跨 section 输出区清零型**（`quant_flash_attn` 多 section 复跑前清 GM 输出区）：属 MTE3 写回链，用 `MTE3_V` event 显式闭合（`block_vec_mxfp8.h:240/245`），方向与本 pattern 的 `V_MTE2` 相反，不要混用。

### 必须保留预填时，建显式 V→MTE2 依赖

4. 在 `Duplicate` 之后、`DataCopyPad` 之前插入显式 `HardEvent::V_MTE2`：
   ```cpp
   event_t e = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE2));
   SetFlag<HardEvent::V_MTE2>(e);
   WaitFlag<HardEvent::V_MTE2>(e);
   ```
   或单边 `SetWaitFlag<HardEvent::V_MTE2>(HardEvent::V_MTE2)`、或 A5 高阶 `SyncFunc<HardEvent::V_MTE2>()`（`moe_distribute_combine_v2_a5_mte.h:918` 即此形式）。
5. event 放在 `Duplicate` 之后、第一条覆写该 UB 的 MTE2 指令之前。用全局 `GetTPipePtr()->FetchEventID(...)`，不要写 `AscendC::GetTPipePtr()`（命名空间写法不一致）。
6. 多个独立 GM→UB 输入（如同时 token + scale + smoothScale）每个都要在自己的 MTE2 写之前保证 V→MTE2 可见性，不能复用同一 event。

### 区分 V→MTE2 与 MTE2→V 的方向

7. 本 pattern 是 **V 写先、MTE2 写后**（writer race），方向 `V_MTE2`（V 端 Set / MTE2 端 Wait）。
8. 若是 MTE2 搬运先、V 消费后（reader race），方向反过来是 `MTE2_V`（MTE2 端 Set / V 端 Wait），属 AC-028，不要混用。
9. 若是 MTE3 异步读源 UB、Vector 抢先覆写，方向是 `MTE3_V`（MTE3 端 Set / V 端 Wait），属 AC-012（`quant_flash_attn` `ClearOutput` 的 `MTE3_V` 即此链）。

### 循环复用变体走 TQue 而非裸 TBuf

10. 同一裸 `TBuf` 在内层循环每迭代复用、且只有单迭代内 V→MTE2 event 时，缺跨迭代排序：iter-(b+1) 的 `Duplicate`/`DataCopyPad` 会在 iter-b 的消费者还在读时覆写同 buffer。把该 GM→UB load 改走 `VECIN TQue`（depth 2）：`AllocTensor → DataCopyPad → EnQue → DeQue → 消费 → Free`，由 TQue 生命周期强制跨迭代 V↔MTE2 排序，结构上规避。

### 结构性物理隔离（手动 UB 布局算子的首选）

11. UB 手动布局算子（`allto_all_matmul` 910B `USED_UB_SIZE` + `Block32B<float>::AlignUp`）多 buf 物理相邻无独立 TBuf，是本 pattern 高发区。规避：用 `InitBuffer` 把语义不同的写入路径（token/copyTensor/absTensor/quantScale/smoothScale）各自独立 `TBuf` 物理隔离，从根上消除同 UB writer race（`moe_distribute_combine_v2.h:665-668` 即此范式）。负优化是为省 UB 把它们合并到同一 TBuf——省下 UB 但引入本 pattern。
12. 单缓冲退化路径（`isSegmentK=true`/`copyTokenNum==0`）须单独复查 V→MTE2 闭合，不能假设双缓冲路径的 event 配对在单缓冲下仍生效。

### debug 顺序

13. 定位顺序：用 affine-only / zero-input / 单 task probe 区分公式错误与多 task 生命周期错误 → 枚举同一 UB 的所有 writer 标注 pipeline → 判断预填动机（冗余兜底 / 语义必要 / MTE3 写回链）→ 冗余则删、语义必要则补 `V_MTE2`、写回链查 AC-012 → 验证 corruption signature 显著收敛 → 重跑多 task / tail / 边界 shape 完成全量 correctness。

## 关联优化技巧（与哪些 techniques/ 技巧相关，互引）

- **AC-049 vector_preclear_mte2_same_ub_race（同 pattern 旧版总览）**：本文件是其增量补全。AC-049 覆盖 attention/mc2/moe/nn-matmul/mhc/posembedding 六类 11 算子（masked_causal_conv1d、fused_causal_conv1d、recurrent_gated_delta_rule、engrave_fetch_grad、moe_distribute_combine_teardown、moe_distribute_dispatch_v3、moe_token_unpermute_with_routing_map_grad、rotate_quant、mhc_post、qkv_rms_norm_rope_cache_with_k_scale、rotary_position_embedding）；本文件补 `quant_flash_attn`、`allto_all_matmul`、`moe_distribute_combine_v3` 三个不在 AC-049 manifestation 列表内的算子。根因、判据、规避与 AC-049 同源，本篇为其跨算子工程化展开的另一组命中点。判别按"同 UB 两 writer 跨流水线 + 随 task 序号恶化"统一指纹。
- **AC-028 gm_to_ub_tbuf_mte2_v_event**：方向相反的兄弟 pattern。AC-028 是 MTE2 搬运后 V 立即消费（**读**竞争，`MTE2_V`），本篇是 V 预填后 MTE2 覆写（**写**竞争，`V_MTE2`）。二者都源于裸 TBuf + DataCopy 缺跨流水线依赖，TQue 完整协议天然建立依赖是共同正向写法。排查时先分读还是写，方向不能混。
- **AC-012 multi_task_pipeline_drain**：MTE3 异步写回 UB 的反向依赖缺失（`MTE3_V`），与本篇同属「同 UB 多 writer/reader 跨流水线竞争」家族。`quant_flash_attn` 的 `ClearOutput` 用 `MTE3_V`（`block_vec_mxfp8.h:240/245`）即 AC-012 链，与本 pattern 的 `V_MTE2` 方向相反，须分别闭合。三者按方向区分：V→MTE2 写（本篇）/ MTE2→V 读（AC-028）/ MTE3→V 反向读（AC-012）。
- **AC-013 tbuf_veccalc_buffer_corruption**：相邻 TBuf 物理越界覆盖（V 指令写入超逻辑边界覆盖相邻 buf）。`allto_all_matmul` 910B UB 手动布局多 buf 物理相邻（`Block32B<AType>::AlignUp` 换 dtype 后非 32B 对齐，`allto_all_matmul.h:385/583` 注释自承），本 pattern race 与 AC-013 物理越界在该算子叠加高发，须分别定位：AC-013 是相邻 buf 被越界写、本 pattern 是同 UB 两 writer 竞争。
- **AC-008 datacopypad_blocklen_byte_alignment**：`allto_all_matmul` 的 `Block32B<float>::AlignUp`（`tiling_910b.cpp:1551-1553`、`allto_all_matmul.h:360/364/366`）与 AC-008 的 32B 字节对齐同源。AC-008 讲对齐截断致丢字节，本 pattern 讲同 UB 两 writer 竞争；手动 UB 布局算子两维度叠加，须分别处理。
- **ascendc-debug/vector_preclear_mte2_same_ub_race.md**：本 pattern 的 debug 原始正源（候选状态、可复用判定链、反例边界、证据来源 `gemm_biasadd_hardtanh_mish_groupnorm_custom`），本篇为其跨算子工程化展开。
