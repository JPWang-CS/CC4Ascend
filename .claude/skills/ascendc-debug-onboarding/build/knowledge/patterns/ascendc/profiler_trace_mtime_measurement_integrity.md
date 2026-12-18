<!-- 生成物：由 scripts/apply_patches.py 从 vendor/ + patches/overlay/ 重建。
     直接改本文件会被下次重跑静默抹掉——build/ 每次都是 rmtree 后全量重建。
     要改就改 vendor/ 原文、patches/overlay/ 整文件替换，或 apply_patches.py 的变换规则。 -->
# AC-041：性能调优前先证明 profiler trace 和 measured binary 是当前版本

- 状态：已采纳
- 命中次数：1
- 有效修复次数：1
- 误用次数：0
- 适用阶段：AscendC 性能优化 / 阶段四测量完整性

## 适用场景

correctness 已经 PASS，但 performance gate 或 targeted slow-case 结果与直觉、raw profiler 或源码常量不一致。典型信号：

- targeted gate 多次报告同一个旧 duration，但新 build 的 raw `op_summary_*.csv` 中已有明显不同的 custom op duration；
- profiler 目录名包含 `host_pid_timestamp_ascend_pt`，字典序最后的目录不一定是最新生成目录；
- 调整 `baseM/baseN/baseK/workspaceDepth` 后，性能报告没有变化，怀疑测到旧 `.so` 或旧 trace；
- Stage4 需要对 `general[8]`、`general[9]` 这类慢 case 做定向调优，而 full gate 平均值掩盖了异常。

## 根因

profiler 输出目录名同时包含 host、pid、timestamp 和后缀。若工具按路径名排序选择最后一个 `*_ascend_pt` / `PROF_*` / `op_summary_*.csv`，旧的高 pid 目录可能排在新的低 pid 目录之后，导致 performance gate 解析陈旧 trace。

同类误判也可能来自测到旧 binary：kernel source 已改，但 build artifact 未刷新，或 Python import path 仍加载旧 `.so`。

## 诊断步骤

1. 记录当前 `.so` 的 mtime 和 sha256。
2. 若可行，在 pybind 中保留临时 debug hook，例如 `debug_constants()` 或 `debug_host_tiling(...)`，证明运行时读到的 tiling 常量等于源码。
3. 查看 profiler raw 目录，按 filesystem mtime 找最新 `*_ascend_pt`、`PROF_*` 和 `op_summary_*.csv`。
4. 直接从最新 `op_summary_*.csv` 抽 custom op 的 `Task Duration(us)`，与 gate 报告的 `ascendc_us` 对比。
5. 若二者不一致，先修测量工具或清理 stale trace，不要继续改 kernel。

## 已验证修复

`utils/run_perf.py` 应按 filesystem mtime 选择最新 trace：

```python
def _mtime_ns(path):
    return path.stat().st_mtime_ns

ts_dirs = sorted(prof_dir.glob("*_ascend_pt"), key=_mtime_ns)
prof_dirs = sorted(latest.glob("PROF_*"), key=_mtime_ns)
op_summary_files = sorted(ms_dir.glob("op_summary_*.csv"), key=_mtime_ns)
```

Stage4 targeted tuning 应支持 `--case-filter`，先测代表性慢 case，再跑 full gate：

```bash
${VALIDATE_CMD} current_task gate 2 5 --case-filter general[8] --gate-avg-bar 1.0
```

## 验证结果

`grouped_matmul_swiglu_quant_a8w8_tiling0` 中，旧工具反复报告 stale duration：

- `general[8]` 约 590.7 us，speedup 约 1.21x；
- `general[9]` 约 1034.0 us，speedup 约 0.88x。

raw current `op_summary` 实际包含：

- `general[8]` 约 159 us；
- `general[9]` 约 315 us。

改为 mtime 选择后：

- targeted gate average speedup：3.51x；
- final full gate：22/22 positive speedup，average duration speedup 7.02x，min 0.90x，max 39.24x。

## Guardrail

- 不要在测量证据不可信时继续调 tile 或重写 kernel。
- 不要只看 full-suite average；至少挑 2 到 4 个最慢或最低 speedup case 做 targeted gate。
- 不要把 profiler 诊断口径中的 `Task Wait Time` 当作正式性能门依据；正式口径是 duration-only。
- 不要把 `0.5x` hard floor 当目标；generic average duration-only speedup 应大于 1.0x。

## 证据来源

- `reports/grouped_matmul_swiglu_quant_a8w8_tiling0_20260615_curation.md`
- `references/perf_roofline_evaluator/references/cases/grouped_matmul_swiglu_quant_a8w8_tiling0.md`
