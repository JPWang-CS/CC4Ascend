# gm_to_ub_tbuf_mte2_v_event（MTE2 搬入 UB 后 Vector 消费须 MTE2_V 同步）

> 本篇为 AC-028 在 mc2（moe combine 类 v3 包装算子）与 nn-matmul（splitK vector 归约）两类下的补漏展开，补足 base AC-028 未覆盖的 moe_distribute_combine_v3 / mat_mul_v3 两 manifestations。根因、判据、规避、互引见 base AC-028；本篇只列命中分支与边界。

## pattern 本质（根因）

直接 `TBuf<VECCALC>` / raw LocalTensor 做 GM→UB `DataCopy(Pad)` 后立即被 Vector 指令（Cast/Mul/Add/CompareScalar/Reduce）消费，跳过 `TQue` 的 `EnQue/DeQue` 队列协议，框架不自动建 MTE2→V 可见性合同，Vector 读到上一拍残留 / 初始 0 / 旧 UB 内容。`TQue<VECIN>` 的 `Alloc→DataCopy→EnQue→DeQue` 生命周期自动建依赖；`TBuf.Get<>` + 立即 V 消费必须开发者显式补 `HardEvent::MTE2_V`（`SetFlag/WaitFlag`）或 A5 `SyncFunc<MTE2_V>`。`PipeBarrier<PIPE_MTE2>` 同 PIPE 内排序，不跨 V，不能替代。

两 manifestations 的共同点：都依赖 `TQue` 内置 event 或显式 `SyncFunc<MTE2_V>` / `TPipeSetWaitFlag<MTE2_V>` 兜底；漏或误改 flag-only 读改 Scalar 路径会丢 MTE2→V / MTE2_S 合同。详细根因（队列协议幻觉 / PipeBarrier 误修 / V 读旧 UB 不报错 / 循环复用跨迭代竞争 / Duplicate 填零反向合同）见 base AC-028 第 5-15 行。

## 跨算子命中点（全 manifestations）

| 算子 | 类 | 命中分支 file:line | 失效模式 |
|---|---|---|---|
| moe_distribute_combine_v3 | mc2（MoE Combine / AllToAllV 收端聚合） | arch22 包装复用 combine_v2 实现 `moe_distribute_combine_v3/op_kernel/arch22/moe_distribute_combine_v3_a3.cpp:33-37`（include `moe_distribute_combine_v2/arch22/moe_distribute_combine_v2.h`）；实际命中在 combine_v2 arch22 `DataCopyPad` token→`moeSumQueue_`（VECIN TQue，`combine_v2.h:225/669/837`）后 DeQue→Cast，以及 arch35 `moe_distribute_combine_v2_a5_mte.h` 的 `DataCopyPad` flag 后 `CompareScalar` | combine_v3 自身仅包装，**无独立 kernel 逻辑**——安全靠 combine_v2 的 TQue 内置 event / 显式 `SyncFunc<MTE2_V>`。失效模式承 combine_v2：误把 `DataCopyPad` flag 读改 Scalar GetValue 而不经 V，会丢 MTE2_S；或把 `moeSumQueue_` 由 TQue 改 TBuf 直读后立即 Cast 触发本 pattern（首拍读到旧 token） |
| mat_mul_v3（aclnn 入口 aclnnMatmul / aclnnMm / aclnnAddmm / aclnnInplaceAddmm / aclnnMatmulWeightNz / aclnnAddmmWeightNz） | nn-matmul（GEMM / Cube-dense + splitK vector 归约） | splitK vector 端 UB 内归约 `mat_mul_deterministic_splitk_kernel.h:188/274/335`（`TPipeSetWaitFlag<HardEvent::MTE2_V>` 在 `DataCopy(ubSrc1, gmSrc)` 后、V 归约前）；同文件 :190/:196/:241/:280/:343 配套 `V_MTE2` / `V_MTE3` 反向合同；:253/:253 `MTE3_MTE2` workspace 接力 | MTE2→V 必须显式 `TPipeSetWaitFlag<MTE2_V>`，否则 vector 归约读到未就绪 UB workspace（Cube 写完 GM、vector 再 MTE2 读进 UB）。un-aligned 变体 `mat_mul_unaligned_deterministic_splitk_kernel.h` 同模式须照搬；为"优化"删任一 SetWaitFlag 致归约少算一段 K 块、splitK 输出错 |

> 说明：combine_v3 在仓库中无独立 kernel 源（arch22/arch35 各一个 .cpp 仅 include combine_v2），故本篇 file:line 落到 combine_v2 被复用的真实实现头。combine_v2 arch22 实际文件名是 `moe_distribute_combine_v2.h`（非短名 `v2.h`），arch35 MTE 实际是 `moe_distribute_combine_v2_a5_mte.h`（非短名 `a5_mte.h`）；base AC-028 与 manifestation 原文用短名，本篇取真名以可核。mat_mul_v3 实际文件名带 `mat_mul_` 前缀（`mat_mul_deterministic_splitk_kernel.h`，非 `deterministic_splitk_kernel.h`）。

## 判据信号

精度特征（强信号，承 base AC-028）：

- **splitK 输出错、某段 K 块贡献缺失**：mat_mul_v3 删任一 `TPipeSetWaitFlag<MTE2_V>`（:188/:274/:335）→ vector 归约读到 Cube 未写完的 UB workspace，输出少算对应 K 段；dump 归约前 UB 与 GM 源对比可定位丢失段。
- **combine 首拍 token / scale 读旧值**：combine_v3（承 combine_v2）若误改 `moeSumQueue_` 为 TBuf 直读后立即 Cast，首 token 行精度失败、后续行靠 lane warmup 侥幸对。
- **整齐 shape 通过、小 K / tail K 暴露**：matmul splitK 在整齐 baseK 下 UB 残留恰好掩盖缺失，非整齐暴露。
- **只补 `PipeBarrier<PIPE_MTE2>` 仍不稳**：跨 PIPE（MTE2→V）须 HardEvent，PipeBarrier 同 PIPE 无效。

排除信号（不是本篇两 manifestations，承 base AC-028）：

- combine 包装算子若改了 v2 头路径（`__has_include` 切换 `../../moe_distribute_combine_v2/...` ↔ `../../../moe_distribute_combine_v2/op_kernel/...`）致 include 不到 → 编译期 / 链接错，非精度失败。
- matmul splitK 卡死 / 507014 / timeout → AC-038（FetchEventID 内层循环复用致 event 状态机污染）；本篇是精度失败不挂死。
- splitK workspace stale（Cube 写完但 host dump 与 Cube 消费不同步）→ AC-017（C→V workspace handoff）；本篇是 vector 端 GM→UB 后 V 消费的可读性合同，单位是 UB 不是 workspace 中转。

## 规避

承 base AC-028（第 89-134 行），针对本篇两 manifestations 的补强：

1. **combine_v3 改造必查 combine_v2 的 TQue 与显式 SyncFunc**。combine_v3 自身无 kernel 逻辑，任何 MTE2_V 风险都在 combine_v2 实现头（`moe_distribute_combine_v2.h` arch22 / `moe_distribute_combine_v2_a5_mte.h` arch35）；改 combine_v2 的 `DataCopyPad`→Vector 链路时，每个独立 GM→UB 输入（xActiveMask / maskStride / expertIds / scale / gamma）在被消费前都要保 MTE2_V 可见性，不能共用一个事件。详见 base AC-028 规避第 3-4 条。
2. **mat_mul_v3 splitK 的 `TPipeSetWaitFlag<MTE2_V>` 不可删**。:188/:274/:335 是 vector 端 GM→UB 归约的正向合同；配套的 `V_MTE2`（:190/:280/:343）/ `V_MTE3`（:196/:241）/ `MTE3_MTE2`（:253）反向与接力合同须一起保留——这套 ping-pong 是 splitK 多 K 段归约的依赖骨架，删任一环即数据竞争。aligned 与 un-aligned 变体须同步修改（`mat_mul_unaligned_deterministic_splitk_kernel.h` 同模式）。
3. **新增 splitK 分支照搬全套 SetWaitFlag**。matmul splitK 任何新增 GM→UB load（如 multi-precision / WeightNz 路径扩展）后立即 vector 归约，须照 :188/:274/:335 模式补 `TPipeSetWaitFlag<MTE2_V>`；漏致对应 K 块归约少算。

边界识别（本篇两 manifestations 不触发，避免误改）：

- combine_v3 包装算子改 v2 include 路径不触发本 pattern（属编译/链接，非可见性合同）。
- mat_mul_v3 非 splitK 路径（baseN / WeightNz 走 Cube 直接产出）不触发本 pattern；本篇只管 splitK vector 归约端。
- 走完整 `TQue` `Alloc→EnQue→DeQue` 的数据框架自动建依赖——combine_v2 的 `moeSumQueue_` 当前是 `TQue<VECIN,1>`（:225），改造保留 TQue 协议即安全，无需手补事件。

## 关联技巧互引

- **base AC-028**：本篇的正源与总纲，根因 / 判据 / 规避 / 全 manifestations（attention / mc2 / moe / posembedding 四类 20 manifestations）在此。本篇补漏 combine_v3（combine_v2 包装）与 mat_mul_v3 splitK 两 manifestations，不重复 base 总纲内容。
- **AC-038 fetch_eventid_inner_loop_reuse**：mat_mul_v3 splitK 用 `TPipeSetWaitFlag`（全局 pipe 级 WaitFlag，非 FetchEventID 取号）规避 AC-038 的 event id 池污染；若把 splitK 改成 FetchEventID 模式须照 AC-038 固定 id 取模轮转。
- **AC-017 vcv_workspace_datacopy_handoff**：mat_mul_v3 splitK 的 `MTE3_MTE2`（:253）是 Cube 写 GM workspace→vector MTE2 读进 UB 的接力合同，与本 pattern 同源（生产-消费跨 PIPE 排序），AC-017 详 GM workspace 中转面。
- **AC-012 multi_task_pipeline_drain**：splitK 若引入多 task / pingpong UB 复用的反向合同（MTE3_V），判别按"首拍错→AC-028 正向 / 不规则稀疏→AC-012 反向"分流；matmul splitK 当前是单 task 内 K 段归约，归 AC-028。
- **ascendc-debug/gm_to_ub_tbuf_mte2_v_event.md**：debug 原始正源（候选状态、命中 2 次 / 修复 2 次、修复清单），base AC-028 与本篇为其跨算子工程化展开。
