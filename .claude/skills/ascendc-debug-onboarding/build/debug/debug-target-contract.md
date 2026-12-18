<!-- 生成物：由 scripts/apply_patches.py 从 vendor/ + patches/overlay/ 重建。
     直接改本文件会被下次重跑静默抹掉——build/ 每次都是 rmtree 后全量重建。
     要改就改 vendor/ 原文、patches/overlay/ 整文件替换，或 apply_patches.py 的变换规则。 -->
# 调试目标契约（Schema）

本契约把调试核心与仓库特定的构建、测试编排解耦。

**策略文档通过契约字段获取信息，不通过扫描仓库自行发现布局。** 这是整套方法论可迁移的前提：换一个算子工程时，`debug/`、`knowledge/` 下的内容一字不改，只换一份 adapter。

上游原版把 CV 工作流的绑定写在本文件正文里，导致"声称解耦的文件硬编码最多"。本版只保留 schema，具体绑定移到 `debug/adapters/` 下——每个下游工程一份。

## Schema

```json
{
  "op_name": "grouped_matmul_a4w4",

  "paths": {
    "LOCAL_PROJECT":   "projects/<op>/",
    "TASK_ROOT":       "projects/<op>/memory/progress/task1/",
    "MECHANISM_DOC":   "projects/<op>/docs/<op>-operator-mechanism.md",
    "EDITABLE_ROOTS":  ["ops-tensor/include/blaze/gemm/kernel/"],
    "FORBIDDEN_ROOTS": ["test.py", "golden.py", "build.sh", "setups/"],
    "READABLE_ROOTS":  ["ops-tensor/", "ops-transformer_A4W4/"],
    "INTERFACE_LAYER": "aclnn / PTA 调用契约层文件路径",
    "TEST_SCRIPT":     "test.py",
    "BUILD_SCRIPT":    "build.sh"
  },

  "execution": {
    "REMOTE_BRIDGE":     "远端执行桥的调用方式",
    "REMOTE_WORKDIR":    "/workspace/example/",
    "ENV_SETUP":         "source /path/to/set_env.sh",
    "BUILD_CMD":         "bash build.sh --pkg --soc=... --ops=...",
    "INSTALL_CMD":       "./build_out/xxx.run",
    "RUNTIME_PATH_CMD":  "export LD_LIBRARY_PATH=...",
    "VALIDATE_PRECHECK": "可为空",
    "VALIDATE_bug":      "python test.py --suite bug",
    "VALIDATE_ALL":      "python test.py --suite all",
    "VALIDATE_CMD":      "默认验证命令",
    "TIMEOUT_SECONDS":   600
  },

  "test_contract": {
    "script": "test.py",
    "sha256": "冻结时记录，每轮验证前校验",
    "frozen_at": "2026-07-29T14:00:00+08:00",
    "case_sets": { "BUG_CASES": ["bug1", "bug2"], "FULL_CASES": "golden.py 全量" },
    "known_failures": [{ "case": "58", "reason": "fp16 溢出成 inf，golden 边界" }],
    "tolerance_source": "golden.py 的验证函数（不另行声明口径）"
  },

  "result_parsing": {
    "pass_when":      { "rc": 0, "stdout": "ALL PASSED|Results: \\d+ passed, 0 failed" },
    "error_codes":    "(50\\d{4})",
    "timeout_signal": "aicore timeout|AclrtSynchronizeDeviceWithTimeout",
    "mismatch":       { "error_ratio": "error_ratio=([0-9.]+)",
                        "failed_cases": "\\[(\\d+)/\\d+\\].*FAIL" },
    "build_fail":     "\\[ERROR\\]|Build failed|error:"
  },

  "baseline": {
    "gate": "baseline_pass | repro_only",
    "evidence_strength": "strong | degraded",
    "snapshot_commits": { "ops-tensor": "408ad4c...", "ops-transformer_A4W4": "50a3d8e..." }
  },

  "budget": {
    "warn_thresholds": { "npu_seconds": 3000, "remote_seconds": 5000 }
  },

  "forbidden_actions": [
    "修改测试脚本 / case / 容差",
    "修改 tiling 结果规避问题",
    "切换模板路径",
    "按已知 shape/seed 硬编码",
    "删除或放宽已有校验"
  ]
}
```

## 适配器规则

1. 策略文档通过契约字段获取信息，**不通过扫描仓库自行发现布局**。
2. 构建与验证命令来自契约或主 agent 派发，**不由策略文档硬编码**。
3. CMake、Ninja、Make、Python extension 构建或自定义 shell 编排，均为 `execution` 的实现细节。
4. 调试核心可以读取 `READABLE_ROOTS`、`MECHANISM_DOC` 与 `TASK_ROOT`。
5. 调试核心只能编辑 `EDITABLE_ROOTS` 下的内容。
6. 除非用户显式修改契约，调试核心不得读取或编辑 `FORBIDDEN_ROOTS`。
7. **若缺少必需契约字段，分类为 `unknown` 并执行 `stop_and_report`。不得猜测。**

`result_parsing` 的规则不是猜的，是 P1 阶段拿真实输出标定出来的。缺失时不得自行编造正则——那会让 classifier 收到错误信号，比没有信号更糟。

## 证据强度的传播

`baseline.gate` 决定后续能做什么：

| gate | evidence_strength | 含义 |
|---|---|---|
| `baseline_pass` | `strong` | 有已知好的参照系，可做修复前后 A/B 对比 |
| `repro_only` | `degraded` | **无参照系**，不能做 A/B；结论需要更强的直接证据 |

`degraded` 必须一路带到最终报告，不得在中途被静默升级。

## 可移植性

策略文档不得假定固定的 CMake 布局、build system、test runner 或仓库编排方式。它们必须通过本契约操作。

已有的 adapter：

- `adapters/existing-operator.md` —— 既有算子工程（本 skill 的目标场景）
- `adapters/cv-fusion.md` —— CV 生成流水线（上游原场景）

新增一个下游工程时，只需增加一份 adapter，`debug/` 与 `knowledge/` 保持不变。
