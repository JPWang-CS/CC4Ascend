# 编译/构建调试器

当 `failure-classifier` 选择 `compile_build_debug` 或 `contract_fix` 策略时，使用本文档。

## 适用范围

**本策略负责处理：**

- `MODEL_CONTRACT_ERROR` 及 Python 入口契约失败。
- C++/AscendC 编译器报错。
- 头文件缺失或 API 名称无效。
- 模板/类型错误。
- 链接错误与未定义引用（undefined reference）。
- pybind 扩展 import 失败。
- launch 符号名不匹配。
- `__global__`、host `_do` 入口、pybind 调用、Python 调用方之间 custom 命名链不一致。

**本策略不处理：**

- 数值 mismatch 精度指标。
- 执行启动后发生的 timeout/hang。
- 仅性能门失败（正确性已通过）。

## 允许读取的文件

仅读取定位签名直接必要的文件：

- `current_task/model_new_ascendc.py`
- `current_task/kernel/pybind11.cpp`（若存在）
- `current_task/kernel/CMakeLists.txt`（若存在）
- 编译器/链接器输出中具体点名的 kernel 文件
- `current_task/proto.yaml`
- `references/dsl-to-ascendc/AscendCVerification.md`（当验证命令行为需要确认时）
- 通过 `ascendc-dev-knowledge` skill 检索 AscendC API 文档

**禁止 DumpTensor**：本策略仅处理编译/链接/import/契约失败，禁止在 kernel 中插入 DumpTensor。

## 定位流程

1. 在 `current_task/debug_state.json` 中记录本次迭代，写入 `strategy=compile_build_debug` 或 `strategy=contract_fix`。
2. 提取最短稳定错误签名：文件名、行号、符号、API 名、类型名或 import 名称。
3. 判断是否属于纯契约失败：
   - 缺少直接继承 `torch.nn.Module` 的子类；
   - 缺少 `ModelNew` 或 `Model` 类，或类名/继承不符合入口契约；
   - `forward` 函数签名不匹配；
   - 在 custom launch 前的输出张量构造不正确。
4. **纯契约失败**：只修改 `current_task/model_new_ascendc.py`，运行 precheck，通过后继续原验证命令，不得直接停止。
5. **编译/链接/import 失败**：从允许读取的最小文件集出发，定位错误原因。
6. **检查 custom 命名链**（修复 kernel/pybind/调用契约时必做）：

   | 层级 | 要求 |
   |------|------|
   | `__global__` 核函数 | `extern "C" __global__ __aicore__ void <op_name>_custom...` |
   | Host `_do` 入口 | `<op_name>_custom..._do(...)` |
   | pybind 调用 | 调用同一个 host launch 符号 `<op_name>_custom..._do` |
   | Python 调用方 | import 并调用 pybind 导出的函数，不得使用过期/改名的旧符号 |

   **禁止**在修复过程中移除 `custom`（即不得把 `<op_name>_custom...` 改回 `<op_name>...`）；四层必须全链一致。

7. 若遇到不熟悉的 API 签名，通过 `ascendc-dev-knowledge` skill 检索，并在 `knowledge_usage` 中记录具体文档路径。
8. 只做最小改动。
9. 重新运行触发失败的那条构建/precheck/验证命令。
10. 写入验证事件后，再读取更多代码或 pattern。
11. 用结果更新 `debug_state.json` 的 `result_interpretation`。

## 必需 Hook

开始编辑前，向 `current_task/subagent_chain.log` 追加：

```bash
echo "[$(date -Iseconds)] [CHECKPOINT] [SUBAGENT:cv-fusion-debug-agent] [STAGE:阶段三] [HOOK:compile-build-debugger] [STATUS:triggered] [REASON:<error_signature>]" >> current_task/subagent_chain.log
```

**若本策略在阶段二（`cv-fusion-ascendc-agent` 内部）使用**，将上行中的 `SUBAGENT` 改为 `cv-fusion-ascendc-agent`，`STAGE` 改为 `阶段二`：

```bash
echo "[$(date -Iseconds)] [CHECKPOINT] [SUBAGENT:cv-fusion-ascendc-agent] [STAGE:阶段二] [HOOK:compile-build-debugger] [STATUS:triggered] [REASON:<error_signature>]" >> current_task/subagent_chain.log
```
