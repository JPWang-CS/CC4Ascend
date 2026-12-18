<!-- 生成物：由 scripts/apply_patches.py 从 vendor/ + patches/overlay/ 重建。
     直接改本文件会被下次重跑静默抹掉——build/ 每次都是 rmtree 后全量重建。
     要改就改 vendor/ 原文、patches/overlay/ 整文件替换，或 apply_patches.py 的变换规则。 -->
# AC-042：验证结果随 ASCEND_RT_VISIBLE_DEVICES 变化时先固定设备复现

- 状态：候选
- 命中次数：1
- 有效修复次数：1
- 误用次数：0
- 适用阶段：AscendC correctness debug / 环境复现 guardrail

## 适用场景

手写 debug、直接 Python 调用或单 case 诊断通过，但官方脚本或特定设备上出现随机大误差、FAIL 或不稳定。典型信号：

- 官方脚本默认设置 `ASCEND_RT_VISIBLE_DEVICES=3`，手写诊断没有设置该变量；
- 同一 debug case 在 device 0/1/2/3 表现不同；
- 带 `ASCEND_RT_VISIBLE_DEVICES=3` 后能复现随机大误差；
- 未固定设备时，怀疑 kernel 问题和运行时状态问题混在一起。

## 原则

设备选择差异不能直接证明硬件坏，也不能直接证明 kernel 正确。它只说明当前复现条件不一致。进入源码修复前，必须先让手写诊断、官方脚本和 performance gate 使用同一设备可见性。

## 诊断步骤

1. 记录官方脚本实际使用的 `ASCEND_RT_VISIBLE_DEVICES`。
2. 用同一环境变量重跑手写 debug 和最小 case。
3. 若只在某个设备失败，分别在 `0/1/2/3` 跑同一 case，记录 PASS/FAIL 和误差摘要。
4. 若设备差异稳定存在，先检查 runtime 状态、缓存、import 的 `.so`、profiler 残留和 task 重复执行顺序。
5. 只有在固定设备后仍稳定 FAIL，才进入 precision / execution debug。

## Guardrail

- 不要用未设置 device 的手写 debug PASS 否定官方脚本 FAIL。
- 不要把单设备不稳定直接沉淀为 kernel 修复结论；必须附带固定设备、重复次数和误差证据。
- 不要在 device 条件未对齐时调整容差或 reference。
- performance 和 correctness 证据必须写明设备选择，尤其是官方脚本默认 device 3 的任务。

## 证据来源

- `reports/grouped_matmul_swiglu_quant_a8w8_tiling0_20260615_curation.md`
