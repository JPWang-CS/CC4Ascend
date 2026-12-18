<!-- 生成物：由 scripts/apply_patches.py 从 vendor/ + patches/overlay/ 重建。
     直接改本文件会被下次重跑静默抹掉——build/ 每次都是 rmtree 后全量重建。
     要改就改 vendor/ 原文、patches/overlay/ 整文件替换，或 apply_patches.py 的变换规则。 -->
# 编译/构建调试器

当 `failure-classifier` 选择 `compile_build_debug` 或 `contract_fix` 策略时，使用本文档。

## 适用范围

**本策略负责处理：**

- `MODEL_CONTRACT_ERROR` 及 Python 入口契约失败。
- C++/AscendC 编译器报错。
- 头文件缺失或 API 名称无效。
- 模板/类型错误。
- 链接错误与未定义引用（undefined reference）。
- 算子库加载失败。
- 算子入口符号不匹配。
- kernel 入口符号、host 入口、aclnn/PTA 调用方之间的符号链不一致。

**本策略不处理：**

- 数值 mismatch 精度指标。
- 执行启动后发生的 timeout/hang。
- 仅性能门失败（正确性已通过）。

## 允许读取的文件

仅读取定位签名直接必要的文件：

- `${INTERFACE_LAYER}`（aclnn / PTA 调用契约层，见机制文档 §4b）
- `${INTERFACE_LAYER}`（aclnn / PTA 调用契约层）
- `${BUILD_SCRIPT}`
- 编译器/链接器输出中具体点名的 kernel 文件
- `${MECHANISM_DOC}` §2 五分钟摘要
- `${MECHANISM_DOC}` §4b 接口层（当调用契约不明确时）
- 通过 `ascendc-api` skill 检索 AscendC API 文档

**禁止 DumpTensor**：本策略仅处理编译/链接/import/契约失败，禁止在 kernel 中插入 DumpTensor。

## 定位流程

1. 在 `${TASK_ROOT}/debug_state.json` 中记录本次迭代，写入 `strategy=compile_build_debug` 或 `strategy=contract_fix`。
2. 提取最短稳定错误签名：文件名、行号、符号、API 名、类型名或 import 名称。
3. 判断是否属于纯契约失败：
   - aclnn / PTA 入口参数顺序或个数不符；
   - 输入 shape/dtype 与算子原型声明不一致；
   - 输出张量构造（shape/dtype/format）不正确；
   - tiling key 与 kernel 模板实例化不匹配。
4. **纯契约失败**：只修改 `${INTERFACE_LAYER}`（aclnn / PTA 调用契约层，见机制文档 §4b），运行 precheck，通过后继续原验证命令，不得直接停止。
5. **编译/链接/import 失败**：从允许读取的最小文件集出发，定位错误原因。
6. 若遇到不熟悉的 API 签名，通过 `ascendc-api` skill 检索，并在 `knowledge_usage` 中记录具体文档路径。
7. 只做最小改动。
8. 重新运行触发失败的那条构建/precheck/验证命令。
9. 写入验证事件后，再读取更多代码或 pattern。
10. 用结果更新 `debug_state.json` 的 `result_interpretation`。

## 必需 Hook

开始编辑前，向 `${TASK_ROOT}/subagent_chain.log` 追加：

```bash
echo "[$(date -Iseconds)] [CHECKPOINT] [SUBAGENT:ascendc-opdebug-agent] [STAGE:debug] [HOOK:compile-build-debugger] [STATUS:triggered] [REASON:<error_signature>]" >> ${TASK_ROOT}/subagent_chain.log
```

