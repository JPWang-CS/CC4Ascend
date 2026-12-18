<!-- 生成物：由 scripts/apply_patches.py 从 vendor/ + patches/overlay/ 重建。
     直接改本文件会被下次重跑静默抹掉——build/ 每次都是 rmtree 后全量重建。
     要改就改 vendor/ 原文、patches/overlay/ 整文件替换，或 apply_patches.py 的变换规则。 -->
# AC-040：coredump / err_pc / dumpi 崩溃现场回溯

- 状态：候选
- 命中次数：0
- 有效修复次数：0
- 误用次数：0
- 适用阶段：AscendC 运行时调试

## 适用场景

运行时失败提供 coredump、`.dumpi`、`err_pc`、`pc_start`、`error_device`、plog 或 atrace。命令没有返回数值 mismatch，问题表现为快速崩溃或 AI Core Error。

## 典型现象

- plog/atrace 里有 kernel name、device type、PC 地址。
- dumpi 中能看到 mix AIC/AIV local label。
- 错误位置常落在 DataCopy、LoadData、Mmad、Vector 指令或 GM/UB 地址计算附近。

## 定位方法

1. 确认 `kernel_name` 和 `error_device`。mix kernel 中通常要找 `<{kernel_name}_mix_{error_device}$local>:`，不要只凭 op 名。
2. `err_pc` 不一定总在主错误行里；缺失时先从 atrace/plog 找。
3. 崩溃指令地址按 `base_addr + (err_pc - pc_start)` 计算。用脚本或 shell 计算十六进制，不要心算。
4. 在 dumpi 中同时看 kernel label 附近和崩溃地址前后 20-50 行。
5. 根据源码 marker 回到源码变量：offset、dtype、blockLen、stride、mask、workspace base、core id。
6. 最终修复必须落到源码 contract，不要只解释寄存器值。

## 常见根因方向

- GM/UB/L1 offset 乘法溢出或缺少内层维度因子。
- blockLen/stride 单位错误导致搬运越界。
- dtype 改变后 buffer size、vector length 或 alignment 未同步更新。
- inactive core 或 tail 分支仍执行了搬运/向量指令。
- AIC/AIV 使用不同 core id 或 workspace slot。

## 不适用场景

- 只有 timeout/hang 没有 dumpi/PC 证据时，优先走 timeout_hang。
- 命令正常返回数值 mismatch 时，优先走 precision 和 DumpTensor。

## 证据来源

- `ascendc-coredump-disassemble/SKILL.md`
- `docs/skill-docs/ascendc-coredump-disassemble.md`
