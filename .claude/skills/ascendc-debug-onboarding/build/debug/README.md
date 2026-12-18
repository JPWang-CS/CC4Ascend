<!-- 生成物：由 scripts/apply_patches.py 从 vendor/ + patches/overlay/ 重建。
     直接改本文件会被下次重跑静默抹掉——build/ 每次都是 rmtree 后全量重建。
     要改就改 vendor/ 原文、patches/overlay/ 整文件替换，或 apply_patches.py 的变换规则。 -->
# CV Fusion AscendC Debug Package

本包定义 `ascendc-cv-design2code-auto` 的 AscendC 验证失败调试系统。

本包不是用户直接调用的独立 skill。唯一物理入口是：

`agents/ascendc-opdebug-agent.md`

debugger 通过主工作流传入的 `SKILL_DIR` 读取本包：

`debug/`

## 文件清单

| File | Responsibility |
| --- | --- |
| `failure-classifier.md` | 对 validation failure 分类，并选出第一个 debug strategy。 |
| `debug-state-schema.md` | 定义 `${TASK_ROOT}/debug_state.json` 及其更新时机。 |
| `debug-target-contract.md` | 将 debug logic 与仓库特定 build/test 编排解耦。 |
| `knowledge-routing.md` | 限制 playbook、index、pattern 和支撑文档读取量。 |
| `compile-build-debugger.md` | 调试 compile/build/link/import/pybind/custom-symbol 失败。 |
| `execution-debugger.md` | 调试 build/import 成功后的 runtime error 与 timeout/hang。 |
| `precision-debugger.md` | 用轻量检查和 DumpTensor 证据调试 numerical mismatch。 |
| `dump-tensor-workflow.md` | 统一 DumpTensor probe workflow，覆盖纯 Vector、Cube+Vector，以及两段以上 C/V stage、V→C→V、C→V→C、routing/scatter 等类似 CV graph。 |
| `dumptensor-api.md` | DumpTensor API 参考。 |
| `cases/` | 可复用 debug case 索引，按 timeout / precision / compile-build 分桶。 |

## 所有权

classifier 负责 routing decision。strategy 文档负责具体 debug actions。`knowledge/` 下的长期知识库在正常生成和调试期间只读。

本包已经下沉原 CV 专用 DumpTensor 和 timeout-watchdog 资料，不再依赖独立 `ascendc-cv-dumptensor` 或 `ascendc-cv-timeout-watchdog` skill。

通用 `ascendc-debug-memcheck`、`ascendc-coredump-disassemble`、`ascendc-fault-injection` 只作为 opt-in heavy evidence 入口；默认调试闭环仍由本包的 classifier、strategy、knowledge-routing 和 L2 pattern 完成。

运行时产物：

- `${TASK_ROOT}/debug_state.json`：strategy 状态、hypotheses、evidence 与 validation closure。
- `${TASK_ROOT}/validation_events.jsonl`：每次真实 validation command 后写入的验证事实。
- `${TASK_ROOT}/ascendc_debug_trace.md`：DumpTensor 或等价插桩产生的重型证据。
- `${TASK_ROOT}/timeout_context.md`：timeout/hang 现场。

## 非目标

- 本包不替代 `ascendc-debug-router`；后者负责把用户自由描述的症状路由到通用 debug skill。
- 本包不处理性能优化。performance failure 属于阶段四。
- 本包不允许修改 `scripts/`、`utils/`、reference cases 或 `${TEST_SCRIPT}`（只读，已冻结）。

## 可移植性

strategy 文档不得假定固定 CMake 布局、build system、test runner 或仓库编排方式。它们必须通过 `debug-target-contract.md` 中的 adapter contract 操作。

对 `ascendc-cv-design2code-auto`，adapter 为：

- task root：`${TASK_ROOT}/`
- build/validation entry points：本 skill 提供的 scripts 和 utils
- editable roots：`${EDITABLE_ROOTS}/` 与 contract-scoped 的 `${INTERFACE_LAYER}`（aclnn / PTA 调用契约层，见机制文档 §4b）
- persistent knowledge：`knowledge/`

如果后续将本 debug 包拆成独立 skill，其他仓库可提供不同 adapter，同时复用 classifier、state model、routing matrix 和 strategy 文档。
