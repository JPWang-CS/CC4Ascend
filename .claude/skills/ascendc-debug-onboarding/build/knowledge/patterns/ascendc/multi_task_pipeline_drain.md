<!-- 生成物：由 scripts/apply_patches.py 从 vendor/ + patches/overlay/ 重建。
     直接改本文件会被下次重跑静默抹掉——build/ 每次都是 rmtree 后全量重建。
     要改就改 vendor/ 原文、patches/overlay/ 整文件替换，或 apply_patches.py 的变换规则。 -->
# AC-012：MTE3 异步写回期间复用 UB/TBuf 需要反向依赖

- 状态：候选
- 命中次数：3
- 有效修复次数：2
- 误用次数：1
- 适用阶段：AscendC

## 适用场景

AscendC CV 融合 kernel 从 UB/TBuf 通过 `DataCopy` / `DataCopyPad` 异步写 GM，随后会复用同一块本地 buffer。已验证两种边界：

1. 同一个 core 连续处理多个 task（`tasksPerCore > 1`），函数返回后下一 task 复用 UB。
2. 同一 Vector 内层循环逐行/逐 tile 写 compact scalar workspace，下一迭代复用保存归约标量的 TBuf。

## 典型现象

- 单 task 或小 shape 正常，多 task case 出现稀疏 mismatch。
- mismatch 比例较低但分布不规则，例如 `0.26% ~ 0.70%`。
- 错误不集中在简单 tail 行、tail 列或单一 blockLen 对齐边界。
- 添加局部数学修正无效，最终加 pipeline drain 后全量通过。
- compact partial 场景中，同一 tile 的 max/sum 可能来自不同的后续行；前几次循环正确，后续值按流水延迟错位。
- 生产端 Vector 值正确，MTE3 写入 GM 时却捕获了 buffer 被下一迭代覆盖后的值。

## 常见原因

MTE3 写回是异步流水操作。发起写回只建立 Vector/Scalar 到 MTE3 的生产者可见性时，不能证明 MTE3 已经读完源 buffer。`Process()` 返回或下一轮 Vector 计算复用该 buffer 后，MTE3 可能捕获被覆盖的新值。

这是本地 buffer ownership 的反向依赖缺失，不是跨核 flag 配对错误。`V_MTE3` 方向只覆盖“写回何时可以读生产结果”时，还需要在复用点覆盖“MTE3 已读完、Vector 才能改写”的 `MTE3_V` 方向。

## 修复清单

1. 多 task 边界：在 Vector 侧 `Process()` 的最后一次 GM 写回之后、函数返回之前添加：
   ```cpp
   PipeBarrier<PIPE_ALL>();
   ```
2. 如能严格确认只需等待 MTE3，也可使用更窄的 `PipeBarrier<PIPE_MTE3>()`；默认推荐 `PIPE_ALL`，避免遗漏同函数尾部其它 pipeline 依赖。
3. 内层循环边界：在相关 MTE3 stores 发起后建立 `HardEvent::MTE3_V`，并在下一迭代首次复用源 TBuf 前完成等待；同一逻辑值由多次 scalar store 组成时，依赖必须覆盖全部 store。
4. 通过 producer dump 与同 seed CPU 分块结果确认数学值正确，再比较 workspace scalar 的 row/tile ownership；错位值属于稳定的后续行时可区分该竞争与规约公式错误。
5. 修复后重跑触发多行、多 tile 或 `tasksPerCore > 1` 的 shape，并完成全量 correctness。

## 反例和不适用场景

- `tasksPerCore` 恒为 1 时，多 task 边界变体不触发；若单 task 内循环复用同一源 buffer，仍可能触发内层循环变体。
- 若循环中每次使用不同 buffer slot，且 slot 在 MTE3 完成前不会回绕复用，本问题通常不触发。
- 如果失败只发生在 `validRows * sizeof(dtype)` 非 32B 对齐的写回点，优先检查 AC-008。
- 如果表现为 kernel hang 或等待 flag 超时，优先检查 CrossCoreSetFlag / CrossCoreWaitFlag 配对。
- 如果同一 VECIN UB 先由 `Duplicate` 在 PIPE_V 预清零、随后由 MTE2 `DataCopyPad` 覆写，`PIPE_ALL` 只能表现为部分收敛，不能证明根因是末尾 MTE3 未排空；应按 AC-049 检查同址 V→MTE2 writer race。
- 不得把宽泛 `PIPE_ALL` 或自行拼接的 `V_MTE3/MTE3_V` event 当作通用修复。误配 event 可能让 corruption 更严重；出现回退时必须撤销并重新做 producer/consumer 边界定位。
- GM->UB 后立刻由 Vector 消费属于相反搬运方向，优先检查 AC-028 的 MTE2_V 合同。

## 证据来源

- `history_tasks/quant_batch_matmul/kernel/dequant_scale.h`：`DequantScaleKernel::Process()` 末尾通过 `PipeBarrier<PIPE_ALL>()` 保护同 core 多 task 下的 UB 生命周期。
- `gemm_biasadd_hardtanh_mish_groupnorm_custom`（2026-07-20，反例）：`PIPE_ALL` 只让 FP16 部分收敛，affine-only 仍有稀疏零；显式 `V_MTE3/MTE3_V` 反而把最大误差放大到 67.95/57.15。真正的共享 UB 问题是 MTE2 读入前的 PIPE_V 预清零，移除该写入后双位数 corruption 降至小于 1。该任务计为一次误用边界证据，不增加 AC-012 的有效修复次数。
- `gemm_logsumexp_leakyrelu_leakyrelu_gelu_gelu_custom`（2026-07-20）：1C2V Vector V1a 循环复用 `rowMaxBuf_`/`rowSumBuf_`，两次 MTE3 partial scalar stores 尚未读完时后续行覆盖 TBuf。same-seed partial probe 显示 tile 5--7 的 max/sum 来自错位后续行；补充 MTE3_V reverse dependency 并移除全部 DumpTensor 后，basic fp32 从 `92/96` mismatch 变为 `0/96`，最终权威 22/22 PASS。
