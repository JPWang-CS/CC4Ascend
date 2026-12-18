<!-- 生成物：由 scripts/apply_patches.py 从 vendor/ + patches/overlay/ 重建。
     直接改本文件会被下次重跑静默抹掉——build/ 每次都是 rmtree 后全量重建。
     要改就改 vendor/ 原文、patches/overlay/ 整文件替换，或 apply_patches.py 的变换规则。 -->
# AC-032：Matmul 转置用 transpose flag，输出 permute 优先返回 view 避免物理转置

- 状态：已采纳
- 命中次数：1
- 有效修复次数：1
- 误用次数：0
- 适用阶段：AscendC 性能优化 / 阶段四B

## 适用场景

Batch Matmul 或 Quant Matmul 的 PyTorch reference 在 matmul 前后有轻量 layout 变换，例如：

- `permX1=[0,2,1]` 或 `permX2=[0,2,1]`，旧实现把输入先 materialize 成转置 GM tensor。
- `permY=021`，旧实现先写 `[B,M,N]` 临时输出，再二次 gather/scatter 成 `[B,N,M]`。
- accuracy 已经 PASS，但 duration-only 性能门被 layout 变换、AIV scatter 或两阶段 launch 拖垮。

典型反信号：

- host wrapper 里有 `NormalizeInput`、`.contiguous()`、NPU 临时 transpose tensor 或两次 custom launch。
- kernel 里有 `y_tmp` / output gather / physical `permY` transpose。
- 慢 case 集中在带 `permY=021` 或 `permX2T` 的 shape。

## 根因

很多 `permute` 在 PyTorch 语义里只是 view，不要求物理连续布局。若 custom op 为了匹配 shape 把 view 强行 materialize，就会把本来可以由 Matmul 或 tensor stride 表达的布局变换变成设备端额外工作。

`transpose_quant_batch_mat_mul_kc` 的旧路线中：

1. `permX2T` 通过 NormalizeInput materialize，增加 workspace 和 launch/搬运成本。
2. `permY=021` 先写 `y_tmp[B,M,N]`，再做 GM gather/scatter 到 `[B,N,M]`，大 shape duration-only 最差掉到 0.02x。
3. 尝试在 AIV 中物理转置输出，即使 correctness 通过，也会被 sub-32B scatter 或 scalar UB transpose 吞掉性能。

## 已验证修复

### 输入转置交给 MatmulImpl

高阶 `AscendC::Matmul` 支持在 `MatmulType` 和 `SetTensorA/B` 中表达 A/B 是否转置。优先让 Cube 路径按 layout 读，不要额外生成转置 GM tensor。

示意：

```cpp
using AType = AscendC::MatmulType<AscendC::TPosition::GM,
                                  AscendC::CubeFormat::ND,
                                  int8_t,
                                  aTrans>;
using BType = AscendC::MatmulType<AscendC::TPosition::GM,
                                  AscendC::CubeFormat::ND,
                                  int8_t,
                                  bTrans>;

matmul_.SetTensorA(aGm_[aOffset], aTrans);
matmul_.SetTensorB(bGm_[bOffset], bTrans);
```

### 输出 permute 优先返回 as_strided view

如果验收和下游只要求 tensor 语义正确，不要求物理 contiguous output，host wrapper 可以让 kernel 始终写最快的物理布局 `[B,M,N]`，对 `permY=021` 返回零拷贝 view：

```cpp
at::Tensor yStorage = at::empty({B, M, N}, x.options().dtype(at::kFloat));
at::Tensor y = permY021
    ? yStorage.as_strided({B, N, M}, {(int64_t)M * N, 1, (int64_t)N})
    : yStorage;

// Kernel receives yStorage.storage().data() and writes physical [B,M,N].
```

这把 `permY=021` 从设备端物理转置改成 host tensor metadata，避免 GM `y_tmp`、二次 launch 和 AIV scatter。

## 反证过的慢路径

- **直接 DataCopyPad scatter 到 `[B,N,M]`**：sub-32B source block 布局不等于连续 float 源，7 个 `permY=021` case correctness 失败。
- **`stageT[n*8]` packed scatter**：correctness 22/22 PASS，但 `general[3]` / `general[4]` 仍只有 0.13x / 0.41x。
- **UB tile transpose 后按列 contiguous 写回**：correctness 22/22 PASS，但 scalar AIV transpose 主导耗时，`general[3]` / `general[4]` 约 0.10x / 0.33x。

结论：`permY` 如果本质是 view，就不要在设备端做物理转置。先验证 output contiguity 是否是外部契约；不是契约时，view 是更合理的实现。

## 验证结果

`transpose_quant_batch_mat_mul_kc` 最终结果：

- correctness：22/22 PASS
- duration-only perf gate：PASS
- 达标率：22/22 = 100%
- speedup：最差 1.09x，平均 3.60x，最大 14.13x
- 关键慢点改善：带 `permY=021` 的 `general[3]` 从约 0.02x 提升到 1.09x；`general[4]` 从约 0.08x 提升到 3.59x。
- 最终源码清理后，排除 `build/` 的 source grep 无 `NormalizeInput`、`y_tmp`、`yTmp` 命中；`permY=021` 只在 pybind 返回 `as_strided` view 时出现。

## Guardrail

- 只有当 custom op 返回 tensor、且验收/下游接受非 contiguous view 时，才能用 `as_strided` 表达 `permY`。若 API 合同要求 caller-provided contiguous output buffer，必须实现物理写回。
- `as_strided` 的 shape/stride 必须严格对应 reference 的逻辑索引；不要用 view 改变数学语义。
- 不能把 matmul 退回 torch/aclnn 作为性能捷径；transpose flag 仍应服务于 Cube matmul。
- 如果后续算子立即要求 contiguous，可在更高层统一 materialize；不要在 fused kernel 内重复做无法复用的物理 transpose。

## 证据来源

- `transpose_quant_batch_mat_mul_kc`（2026-06-09）：按 `benchmark/transpose_quant_batch_mat_mul_kc/design.md` 重构。
- 本地归档：`history_tasks/transpose_quant_batch_mat_mul_kc`
- 远端任务目录：`<task-dir>`
- 性能报告：`${TASK_ROOT}/perf_gate_with_duration_only.md`
- 最终性能日志：`${TASK_ROOT}/logs/perf_gate_after_remove_dead_y_tmp.log`
- 最终正确性日志：`${TASK_ROOT}/logs/all_after_remove_dead_y_tmp.log`
- 调试记录：`${TASK_ROOT}/trace.md`、`${TASK_ROOT}/subagent_chain.log`
