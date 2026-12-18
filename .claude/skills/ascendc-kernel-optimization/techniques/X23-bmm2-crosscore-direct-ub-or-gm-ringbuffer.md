# bmm2 结果跨核直写 UB / ring-buffer GM (省 GM round-trip)（X23）

> 簇 X23。共性是"矩阵乘（典型是 attention 第二段 P·V，记 bmm2；本簇当前唯一呈现是 fused_mat_mul 的 L0C→out 在线融合）的结果，从 Cube 出口交付给消费方时省掉 GM round-trip"。硬件本源是 Cube fixpipe 出口灵活：既可 fixpipe 落 GM（默认，Vector 再读回），也可在条件允许时把 L0C 结果跨过 GM 直接送到消费方（dualDstCtl 双 UB 写 / 跨核直写 UB / ring-buffer GM 掩延迟 / ON_THE_FLY L0C→out 直出）。判据一致由 shape（head 维/输出维）与 UB/L1/L0C 预算 + 附属融合输入（pse/mask/bias/x3 add·mul）联合决定，错判会 UB 越界 / 跨核串味 / 融合失败。

## 本质：硬件为什么需要 + 数学/算法原理 + 为什么有效（深挖）

### 硬件为什么需要

A5（arch35）是 CV-paired 架构：一个物理核对由一个 AIC（Cube 核）与一个 AIV（Vector 核）组成（Ascend950DT_950x：`ai_core_cnt=8` / `vector_core_cnt=16`，`l1_size=524288`，`ub_size=253952`，见末尾真值表）。矩阵乘必须在 Cube 上做（L0A/L0B/L0C + MMAD），但 elementwise 激活 / softmax / add·mul 融合必须在 Vector 上做。于是 matmul 结果（L0C 上的 `[baseM, baseN]` 矩阵）必须从 Cube 域搬到下游。

Cube→下游的物理交付通路有三档：

1. **L0C → fixpipe → GM**（默认）：fixpipe 把 L0C 写到 GM，下游再 DataCopy 从 GM 读回。代价是一次 GM 写 + 一次 GM 读（round-trip），带宽走 DDR/L2，延迟高。
2. **L0C → fixpipe → UB（直写）/ dualDstCtl 双 UB 写**：A5 fixpipe 支持把 L0C 直接写进消费方 UB（`FixpipeParamsC310` 注释"L0C→UB"），Cube 写完发跨核同步（`SetCrossCore`），消费方 `WaitCrossCore` 后直接消费。省 GM round-trip。
3. **L0C → epilogue 在线直出（ON_THE_FLY）**：当 epilogue 只是 Cube 内可做的简单激活（none/relu/16cast32）且无 x3 add·mul 时，L0C 结果经 Cube 自带 fixpipe+activation 直接出 GM 终点，不经 UB 中转，省一次 L0C→UB→GM 往返。本簇当前呈现 `fused_mat_mul` 即此档（`MatmulMultiBlockWithOutQue`，无 OutQue）。

A2A3（arch22，Ascend910B1）只有"Cube+Vector 同核"形态（`cube_vector_split=0`），fixpipe 目标只到 GM，没有 L0C→UB 跨核直写通路（也未 trace 到 arch22 源在本仓）。故本簇 UB 直写/在线直出形态为 A5 专属。

### 数学/算法原理

matmul 输出形状 `[baseM, baseN]`，元素数 = `baseM × baseN`。融合算子 `fused_mat_mul` 把 `matmul + elementwise op（none/relu/add/mul/gelu/16cast32）`合成一个 kernel：

- **ON_THE_FLY 在线融合**：op 是 none/relu/16cast32（Cube 自己能做的激活）时，L0C→fixpipe→cast/relu→出 GM，全程不进 UB。epilogue 是 `BlockEpilogueEmpty` + `DefaultFusion`，dispatch 用 `MatmulMultiBlockWithOutQue`（无 OutQue，`mat_mul_pingpong_basic_cmct.h:48`），kernel 用 `KernelMatmulWithoutQue`（line 62）——命名即语义：无输出队列即无 UB 中转。
- **ND_FIXPIPE_1_2（fixpipe 优化）**：op 是 add/mul（需 x3 第二输入，必须 AIV 参与）时，Cube fixpipe 写 UB，AIV 读 UB 做 add·mul 再出 GM。此时 UB 是 Cube↔Vector 交接面，必须有队列，故走 `MatMulFixpipeOptiActKernel`（带 fixpipe 优化，`fused_mat_mul.cpp:258` 等）。

### 为什么有效（且只在条件成立时有效）

ON_THE_FLY 省掉的是"一次 L0C→UB 写 + 一次 UB→GM 读"。这条 UB 中转在 baseM×baseN 大时占可观的搬出带宽与 cycle，且要占用一块 UB 当 ping-pong。在线直出让 Cube 单核走完整 epilogue，省 UB 占用、省一次 UB 落点、让 UB 空间留给 AIV 做 add·mul 路径的其他用途。

但条件硬：op 必须是 Cube 能做的（none/relu/16cast32），不能带 x3（add/mul 强制走 fixpipe+UB），不能 gelu（gelu 需 AIV 算 erf/tanh，且有额外 GM workspace）。判据完全由 tiling 的 `opType` + `hasX3Input` 决定（下详）。错判 op 进了 ON_THE_FLY 模板会编译期 `static_assert(always_false_v)` 报"not support yet"（见负优化）。

UB 直写档（共性本源，本簇未来 attention 呈现）则要求 `[baseM, dV]` 矩阵含双缓冲能塞进 UB，UB 同时还要装 softmax/exp 等多 TBuf，故阈值严格按 head 维模板值 + 附属输入联合判定。

## 跨算子呈现

| 算子 | 类 | arch | 本算子呈现/变体 | 触发条件 | file:line |
|------|------|------|----------------|----------|-----------|
| fused_mat_mul | nn-matmul（fused matmul + elementwise act 融合算子，派生自 mat_mul_v3 / batch_mat_mul_v3 模板体系） | A5 (arch35)；A2A3 (arch22) 算子级声称但本仓无 arch22 源（未 trace） | ON_THE_FLY 在线融合：L0C→fixpipe+activation→出 GM，不进 UB；用 `MatmulMultiBlockWithOutQue`（无 OutQue）+ `KernelMatmulWithoutQue` 模板 | opType ∈ {none, relu, 16cast32}（BASIC 分支）；无 x3 输入；tiling 选 `L0C2Out=ON_THE_FLY` | `fused_mat_mul.cpp:251,432`（`MAT_MUL_ON_THE_FLY`→`MatMulActKernel`）；`mat_mul_pingpong_basic_cmct.h:27-71`（`MatMulActKernel` 定义，`MatmulMultiBlockWithOutQue`/`KernelMatmulWithoutQue`） |
| fused_mat_mul（对照变体） | nn-matmul | A5 (arch35) | ND_FIXPIPE_1_2：op 是 add/mul 时强制走 fixpipe 优化（Cube fixpipe→UB，AIV 做 add·mul），ON_THE_FLY 不可用 | iterbatch: `args_.hasX3Input` 为真（add/mul）；mergebatch: `opType ∈ {add,mul}` | `fused_matmul_iterbatch_basic_tiling.cpp:89`（hasX3Input→`ND_FIXPIPE_1_2`）；`fused_matmul_mergebatch_basic_tiling.cpp:60`（add/mul→`ND_FIXPIPE_1_2`，否则→`ON_THE_FLY`）；`fused_mat_mul.cpp:256-261,437-442`（`MAT_MUL_1V2_ND_ALIG_FIXPIPE`→`MatMulFixpipeOptiActKernel`） |

## shape 驱动选择（阈值 + 为什么）

fused_mat_mul 的 ON_THE_FLY vs ND_FIXPIPE_1_2 不是 shape（M/N/K）驱动，而是 **opType + hasX3 驱动**：

- `iterbatch_basic_tiling.cpp:86-92`：`hasX3Input`（add/mul）恒强制 `ND_FIXPIPE_1_2`，否则走默认（含 ON_THE_FLY）。
- `mergebatch_basic_tiling.cpp:60-61`：`opType=="add"\|\|"mul"` → `ND_FIXPIPE_1_2`；其他（none/relu/16cast32/gelu）→ `ON_THE_FLY`。
- StreamK 分支额外限制：add/mul 进 StreamK 仅当纯 SK（`totalMNCnt <= aicNum/2`），否则退 BASIC（`basic_streamk_tiling.cpp:50`），因 DP fixpipe tile 无法融合 x3。

为什么 add/mul 必须 fixpipe+UB：x3 是第二个矩阵输入，add/mul 是 `y = matmul(x1,x2) ⊕/⊗ x3`，需要 AIV 把 L0C fixpipe 出的中间结果与 x3 逐元素运算，AIV 只能读 UB 不能读 L0C，故必须 UB 交接。none/relu/16cast32 不需要第二输入，Cube 自己的 fixpipe 阶段就能做（relu 是 elementwise、16cast32 是 dtype cast，都是 Cube fixpipe 原生支持的 epilogue），故 ON_THE_FLY 直出。

full_load（A_FULL_LOAD / B_FULL_LOAD）分支同样要求 `L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY`（`fused_mat_mul.cpp:266,446` 等仅 on_the_fly 实例化），full_load 不支持 fixpipe 优化路径。

## 实现变体对比

### ON_THE_FLY vs ND_FIXPIPE_1_2（fused_mat_mul 内部）

| 维度 | ON_THE_FLY（在线融合） | ND_FIXPIPE_1_2（fixpipe+UB 交接） |
|------|------------------------|-----------------------------------|
| 触发 opType | none / relu / 16cast32 | add / mul（带 x3） |
| kernel 模板 | `MatMulActKernel`（`mat_mul_pingpong_basic_cmct.h:27`） | `MatMulFixpipeOptiActKernel`（`fused_mat_mul.cpp:258`） |
| dispatch policy | `MatmulMultiBlockWithOutQue`（无 OutQue，line 48） | 带 fixpipe 优化的 OutQue 路径 |
| kernel 类型 | `KernelMatmulWithoutQue`（line 62） | 带 Que（UB 交接） |
| UB 中转 | 无（L0C→epilogue→GM 直出） | 有（L0C→UB，AIV 读 UB） |
| workspace | `nullptr`（`fused_mat_mul.cpp:255`） | 非 nullptr（需 workspace 装中间，line 260） |
| AIV 参与 | 不需要 | 必须（aivNum==aicNum*2，`builtin_tiling.cpp:200-204`） |
| epilogue | `BlockEpilogueEmpty` + `DefaultFusion`（line 53-56） | AIV 侧 add/mul epilogue |

### A2A3 (arch22) vs A5 (arch35)

| 维度 | A2A3 (arch22) | A5 (arch35) |
|------|---------------|-------------|
| 核形态 | Cube+Vector 同核（`cube_vector_split=0`） | CV-paired，AIC/AIV 分核（8 AIC + 16 AIV） |
| fixpipe 目标 | 仅 GM | GM / UB / 在线直出（ON_THE_FLY）三档 |
| 本仓源码 | 未 trace（fused_mat_mul 仅 arch35/ascend350 配置，无 arch22 源） | arch35 全套 + ascend350（DAV_RESV）子集 |
| UB 容量 | 196608 B（Ascend910B1） | 253952 B（Ascend950DT_950x） |

### DAV_RESV (ascend350) 子集

ascend350 是 DAV_RESV（保留域），仅支持 relu opType（`tiling.cpp:45-46`：`{"relu"}`），其余 opType 走非 builtin fallback 高阶路径（`tiling.cpp:375-379`：`useBuiltInTiling` 为 false 时落 `FusedMatMulTiling`，该路径不实例化本簇低阶 kernel 模板，只写 tilingData）。故 ascend350 上 ON_THE_FLY 命中面更窄（只有 relu 一种 op）。

## 收益

- 省 UB 中转：ON_THE_FLY 让 L0C→fixpipe→cast/relu→GM 全程不进 UB，省一次 L0C→UB 写 + UB 占用，UB 空间留给 AIV 侧 add/mul 路径。baseM×baseN 越大省得越多。
- 省 workspace：ON_THE_FLY 实例化时 workspace 传 `nullptr`（`fused_mat_mul.cpp:255`），不分配 GM workspace；ND_FIXPIPE_1_2 路径才需要 workspace（line 260）。
- Cube 单核闭环：none/relu/16cast32 无需 AIV，Cube 自带 fixpipe 激活即可出结果，AIV 可并行做其他算子（多核调度收益）。

## 负优化条件

- **static_assert not-support-yet 编译期报错**：tiling 选了一个 tilingkey.h 未注册 `ASCENDC_TPL_ARGS_SEL` 的 (API_LEVEL, TRANS, BATCH_ITER, MODEL, FULL_LOAD, L0C2OUT, OPTYPE, INNER_PRECISE) 八元组组合，kernel 落到 `static_assert(AscendC::Std::always_false_v<decltype(X)>)`（`fused_mat_mul.cpp:244,247,263,...` 大量）。上板报 "not support yet" 或 kernel 不存在——回到 `tiling_key` 的 `ASCENDC_TPL_SEL` 列表对照，确认该组合有对应模板项；无则该 shape/opType 组合不被支持，非运行时 bug。
- **add/mul StreamK 误进 DP fixpipe**：add/mul 进 StreamK 仅纯 SK（`totalMNCnt <= aicNum/2`）成立，否则退 BASIC（`basic_streamk_tiling.cpp:50`）。若 SK 下 add/mul 性能劣化，检查是否产生了无法融合 x3 的 DP fixpipe tile——SK 下 add/mul epilogue 路径需带 x3GM/batchX3 参数（`fused_mat_mul.cpp:602,712`）。
- **GELU PostTiling workspace 不足**：small-N GELU 在 PostTiling 追加 `M*N*4` 字节（`asw_basic_tiling.cpp:309`）。若 K=0 或正常路径误判 `isGeluOp` 进 gelu 分支，workspace 不足会 UB/GM 越界——校验 opType 与 K==0 优先级（K_EQ_ZERO prio0 高于 gelu）是否正确短路。
- **full_load depthA1/stepKa 受 l1Size 约束**：full_load 分支 `depthA1 = stepKa × DB_SIZE`（`asw_basic_tiling.cpp:196/221`），stepKa 由 `(l1Size - bias) / 2 / ((baseM+baseN)*baseK) / dtypeSize` 推（line 193）。若 UB/L1 越界或性能反劣，校验 `l1BufferNum`（line 223）/`dbL0C`（227）/`ubDB`（228）是否因 L1/L0C/UB 不足从 `DB_SIZE(2)` 降级为 1——降级意味着双缓冲失效，是常见性能回退点。
- **NZ/dtype 被拒**：NZ 被硬拒（builtin dtype 检查路径），add/mul 强制 x1/x2/x3 均 ND（`builtin_tiling.cpp:208`）。dtype 不在支持表报 EZ 系列错——对照 `builtin_tiling.cpp:40-58` dtype 表（bias 可 FP16/BF16/FP32，gelu 仅 FP16/BF16 无 bias，`GELU_DTYPE_SUPPORT_LIST` line 55-58）。stale 二进制会报旧 dtype 组合——重装 op-api .so（MEMORY: aclnn-error-msg-build-fingerprint）。
- **DAV_RESV (ascend350) 非 relu op 落 fallback**：ascend350 仅 relu（`tiling.cpp:46`），非 relu opType 走 `tiling.cpp:375` fallback（非 builtin，不进 fused_mat_mul.cpp 模板，只写 tilingData 不实例化低阶 kernel）。若 ascend350 上非 relu op 行为异常，确认是否落 fallback 而非预期模板。
- **错判 UB 直写 → UB 越界（共性本源，attention 呈现）**：UB 直写档要求 `[baseM, dV]` 双缓冲塞进 UB，错判附属输入（pse/mask）仍强行 UB 直写会顶破 UB。fused_mat_mul 当前呈现不涉 UB 直写（走 ON_THE_FLY 直出），但同簇未来 attention 呈现需注意。

## debug 失效模式

- **编译期 "not support yet" / kernel 缺失**：不是运行时 bug。先确认 tiling 选的 L0C2OUT 与 opType 组合在 `tilingkey.h` 的 `ASCENDC_TPL_ARGS_SEL` 列表里有对应模板项。add/mul 必须落 ND_FIXPIPE_1_2 而非 ON_THE_FLY，反之 none/relu/16cast32 应落 ON_THE_FLY。
- **add/mul 性能劣化（相对纯 matmul）**：检查 tiling 选了 STREAM_K 还是 BASIC（`basic_streamk_tiling.cpp:50`）。SK 下 add/mul 的 epilogue 路径需带 x3GM/batchX3（`fused_mat_mul.cpp:602,712`），漏带会让 add/mul 退化或不正确。
- **full_load UB/L1 越界或性能回退**：开 PRINTF 打 `l1BufferNum`/`dbL0C`/`ubDB`（`asw_basic_tiling.cpp:223,227,228`）确认是否从 DB_SIZE(2) 降级为 1。降级即双缓冲失效。
- **gelu workspace 越界**：small-N GELU 的 PostTiling workspace `+= M*N*4`（line 309），若 `mValue*nValue` 算错或 K==0 优先级未短路，会越界。校验 K_EQ_ZERO prio0 高于 gelu。
- **ascend350 非 relu op 异常**：确认是否落到了 `tiling.cpp:375` fallback（非 builtin，不实例化低阶 kernel）而非预期模板。fallback 只写 tilingData。
- **stale 报旧 dtype/format 组合**：EZ 报错码尾数是编译期常量指纹（MEMORY: aclnn-error-msg-build-fingerprint），重装 op-api .so 后看报错是否变化。
- **false-pass 警告**：matmul 结果全 0 或全 padding 时 ON_THE_FLY 与 fixpipe 路径都"对"，必须用非零非平凡输入（含负值验 relu、含 x3 验 add/mul）才能暴露 epilogue 错路径。

## 硬件约束（ini 真值）

| SoC | arch | ai_core_cnt | vector_core_cnt | l1_size | l0C size | ub_size | cube_vector_split | fixpipe L0C→UB | ON_THE_FLY 直出 | 来源 |
|-----|------|-------------|-----------------|---------|---------|---------|-------------------|----------------|-----------------|------|
| Ascend910B1 | A2A3 (arch22) | 24 | — | 524288 | — | 196608 | 0 | 否（仅 GM） | 未 trace（本仓无 arch22 源） | `AscendC_platform/Ascend910B1.ini` |
| Ascend950DT_950x | A5 (arch35) | 8 | 16 | 524288 | — | 253952 | — | 是 | 是（`MatmulMultiBlockWithOutQue`） | `AscendC_platform/Ascend950DT_950x.ini` |
| Ascend035B | A5 子集（DAV_RESV/仿真） | 1 | 0 | 0 | — | 262144 | 0 | 是 | 是（仅 relu op，`tiling.cpp:46`） | `AscendC_platform/Ascend035B.ini` |

L0C 容量在 ini 中无独立字段（计入 L0 总量），`dbL0C` 判据用 `compileInfo_.l0CSize`（`asw_basic_tiling.cpp:227`：`baseM*baseN*FP32*DB_SIZE <= l0CSize ? 2 : 1`）。

注：A2A3 的 fused_mat_mul ON_THE_FLY 与 UB 直写均未 trace 到任何 arch22 源（本仓 fused_mat_mul 仅 arch35/ascend350 配置），与硬件 `cube_vector_split=0`（Cube/Vector 同核）一致——同核下 fixpipe→GM 是自然路径，UB 直写无独立 Vector UB 域。本簇 ON_THE_FLY 在线直出与 UB 直写形态均为 A5 专属。
