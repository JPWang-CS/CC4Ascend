<!-- 生成物：由 scripts/apply_patches.py 从 vendor/ + patches/overlay/ 重建。
     直接改本文件会被下次重跑静默抹掉——build/ 每次都是 rmtree 后全量重建。
     要改就改 vendor/ 原文、patches/overlay/ 整文件替换，或 apply_patches.py 的变换规则。 -->
# AC-039：运行时内存错误信号到根因方向映射

- 状态：候选
- 命中次数：1
- 有效修复次数：1
- 误用次数：0
- 适用阶段：AscendC 运行时调试

## 适用场景

验证命令返回 AI Core Error、illegal memory access、invalid address，或外部 memcheck/mssanitizer 类工具输出 `ERROR` / `WARNING`。

## 典型信号与第一检查方向

| Signal | 第一检查方向 |
| --- | --- |
| illegal read/write | buffer 边界、GM/UB offset、DataCopy length、tail mask |
| out of bounds / OOB | tiling shape、valid rows/cols、padding 区访问、loop bound |
| Multi-core Overwrite | core split、workspace per-core offset、scatter/atomic collision |
| Misaligned Access | 32B 对齐、dtype 变化后的 offset、LocalTensor base |
| uninitialized / dirty data | workspace/output GM 是否所有路径先写后读 |
| WARNING: out of bounds | 不能忽略；WARNING 也可能是实际越界风险 |
| clean build 后首个 launch 在 stream synchronize 返回 507015，伴随 Fixpipe/D-cache/UB bus error | 先核每个 `GM_ADDR` 实参的地址空间、tiling POD 是否已 staging 到活动 NPU、temporary 生命周期与 launch stream；CPU/pinned host pointer 不能直接当作 device GM |

## 根因

运行时内存错误通常不是单一数学公式问题，而是 shape contract、tiling、搬运参数、core ownership 或同步可见性的破坏。只看最终数值差异会把问题误路由到 precision。

## 修复清单

1. 先保存错误摘录到 `debug_state.json.raw_output_excerpt`。
2. 若有 memcheck 输出，同时检查 `ERROR` 和 `WARNING` 段，提取堆栈和 kernel/source 片段。
3. 对照失败 case 的 shape、dtype、blockDim、workspace size、每个 core 的 offset 范围。
4. 先修越界/对齐/覆盖，再谈精度；运行时错误未消失前禁止插 DumpTensor。
5. 若错误发生在 launch 后首个同步点，逐个核验 host launcher 传入的 data/workspace/tiling pointer：device residency、byte extent、current device、stream dependency 和 temporary lifetime 必须同时成立。
6. 修复后先跑最小失败 case，再跑入口 validation command。

## 不适用场景

- 命令正常返回并只有 case-level mismatch，应走 precision。
- `.dumpi/err_pc` 已能定位崩溃指令时，同时读 AC-040。

## 证据来源

- `ascendc-debug-memcheck/SKILL.md`
- `ascendc-debug-memcheck/reference/mssanitizer_guide.md`
- 2026-07-19 `gemm_batchnorm_scaling_softmax_custom`：60-byte POD tiling 以 pinned CPU pointer 传给 `GM_ADDR` 后稳定触发 507015；改为同 stream 的 NPU-resident staging，并在 temporary 存活期内完成 launch/synchronize 后，basic 2/2 与 authoritative all 22/22 均 PASS。
