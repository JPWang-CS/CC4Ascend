<!-- 生成物：由 scripts/apply_patches.py 从 vendor/ + patches/overlay/ 重建。
     直接改本文件会被下次重跑静默抹掉——build/ 每次都是 rmtree 后全量重建。
     要改就改 vendor/ 原文、patches/overlay/ 整文件替换，或 apply_patches.py 的变换规则。 -->
# Adapter：CV 融合算子生成流水线（上游原场景）

本文件把上游 `debug-target-contract.md` 正文里原本硬编码的 CV 绑定搬到这里。

保留它的意义是**证明 adapter 机制是对称的**：核心方法论对两个场景一视同仁，CV 只是其中一个 adapter，不是特权场景。上游若采纳参数化改造，这份 adapter 让 CV 流水线行为完全等价。

## 绑定

```text
TASK_ROOT        = current_task
LOCAL_PROJECT    = .                     （cwd 即工作区）
MECHANISM_DOC    = current_task/proto.yaml + design/tile_level/
TEST_SCRIPT      = current_task/model.py            （只读）
INTERFACE_LAYER  = current_task/model_new_ascendc.py
EDITABLE_ROOTS   = current_task/kernel/
                   current_task/model_new_ascendc.py   （仅契约相关代码）
FORBIDDEN_ROOTS  = current_task/model_new_tilelang.py
                   current_task/model.py
                   current_task/basic_case.csv
                   current_task/general_case.csv
                   scripts/  utils/
READABLE_ROOTS   = current_task/  <SKILL_DIR>/references/

VALIDATE_PRECHECK = python <SKILL_DIR>/utils/run_accuracy.py current_task --impl ascendc --precheck-only
VALIDATE_basic    = <SKILL_DIR>/scripts/evaluate_ascendc.sh current_task basic
VALIDATE_all      = <SKILL_DIR>/scripts/evaluate_ascendc.sh current_task all
BUILD_SCRIPT      = <SKILL_DIR>/utils/build_ascendc.py
```

## CV 独有、不进核心的约束

以下条款只在本 adapter 生效，不属于核心方法论：

- **`<op>_custom` 四层命名链**：`__global__` 核函数 / host `_do` 入口 / pybind 调用 / Python 调用方必须全链一致，修复过程中不得移除 `custom`。这是 0→1 生成流程的产物约束，既有算子没有也不需要。
- **Python 模型入口契约**：必须有直接继承 `torch.nn.Module` 的子类、`ModelNew`/`Model` 类、匹配的 `forward` 签名。
- **三向比较 verdict**：`WARNING_BASELINE_DIVERGENCE` 由 Custom-vs-CPU FAIL + Native-vs-CPU FAIL + Custom-vs-Native PASS 判定。既有算子场景重绑定为"失败全部落在已知 FAIL 清单内"。
- **`design_infeasible` / `escalate_design`**：依赖 `design.md` 携带设计合同。既有算子无此产物，该分类删除；其反滥用护栏中"签名不一致 ⇒ 一律判为实现 bug"一条被泛化保留进核心。
- **精度规格来源**：`proto.yaml` 的 `threshold_rule` + `references/benchmark/PRECISION_SPEC.md`。既有算子场景改为 `golden.py` 的验证函数。

## 权威源

CV 与既有算子场景在这一点上**一致**：本地工作区权威，远端只是可丢弃的执行快照，禁止远端改源码。

正因为一致，上游 `cv-fusion-debug-agent.md` 的「远端执行规则」整节在迁移时不用重写，只需替换执行通道（`$ASCENDC_REMOTE_BRIDGE` → 契约里的 `REMOTE_BRIDGE`）。
