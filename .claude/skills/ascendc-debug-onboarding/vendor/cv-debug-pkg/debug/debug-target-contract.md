# 调试目标契约

本契约将调试核心与仓库特定的构建及测试编排解耦。

CV 工作流通过 `current_task/` 和主 agent 派发隐式提供此契约。未来的独立调试 skill 应通过 `debug_target.json` 文件或等效的 prompt payload 显式接收相同信息。

## 必需目标字段与可选扩展示例

```json
{
  "target_name": "op_name_custom",
  "workspace_root": ".",
  "task_root": "current_task",
  "source_roots": ["current_task/kernel"],
  "host_binding_files": ["current_task/model_new_ascendc.py", "current_task/kernel/pybind11.cpp"],
  "reference_files": ["current_task/proto.yaml", "current_task/model.py", "current_task/basic_case.csv", "current_task/general_case.csv"],
  "validation_commands": {
    "precheck": "python <SKILL_DIR>/utils/run_accuracy.py current_task --impl ascendc --precheck-only",
    "basic": "<SKILL_DIR>/scripts/evaluate_ascendc.sh current_task basic",
    "all": "<SKILL_DIR>/scripts/evaluate_ascendc.sh current_task all"
  },
  "build_commands": [],
  "optional_debug_commands": {
    "memcheck": null,
    "fault_injection": null,
    "coredump_disassemble": null,
    "ttk_trace": null
  },
  "timeout_seconds": 300,
  "editable_roots": ["current_task/kernel", "current_task/model_new_ascendc.py"],
  "forbidden_roots": ["scripts", "utils"],
  "artifacts": {
    "debug_state": "current_task/debug_state.json",
    "validation_inbox": "current_task/knowledge_inbox/ascendc.jsonl",
    "debug_trace": "current_task/ascendc_debug_trace.md",
    "timeout_context": "current_task/timeout_context.md",
    "chain_log": "current_task/subagent_chain.log"
  }
}
```

## 适配器规则

1. 策略文档通过目标字段获取信息，不通过扫描仓库来自行发现布局。
2. 构建与验证命令来自目标契约或主 agent 派发，不由策略文档硬编码。
3. CMake、Ninja、Make、Python extension 构建或自定义 shell 编排均为 `build_commands` 和 `validation_commands` 的实现细节。
4. 调试核心可以检查 `source_roots`、`host_binding_files` 和 `reference_files` 下的文件。
5. 调试核心只能编辑 `editable_roots` 下的内容。
6. 除非用户显式修改契约，调试核心不得读取或编辑 `forbidden_roots`。
7. 若缺少必需目标字段，将其分类为 `unknown` 并执行 `stop_and_report`。

`optional_debug_commands` 不是必需字段。缺失时不得自行假定工具路径；只能在 strategy 里记录"需要外部证据"。只有字段存在、用户允许、且当前 strategy 已写明原因时，才可运行对应 heavy evidence 命令。

## 远端执行适配合同

默认 `execution_mode=local`，上述命令和调试流程保持不变。当 `ASCENDC_REMOTE_EXECUTOR=1` 时，调用方必须把 Runner 注入的远端执行合同与 profile hash 一并传给调试 agent；`ASCENDC_REMOTE_BRIDGE`、`ASCENDC_REMOTE_PROMPT`、`ASCENDC_REMOTE_OP_NAME` 为必需环境绑定，并附加以下强制规则：

1. 本地 `workspace_root` 是唯一权威源。所有修改只发生在本地 `editable_roots`；远端工作目录是 bridge 上传的可丢弃、non-authoritative snapshot，禁止远端编辑或用远端副本覆盖本地源码。
2. `validation_commands.basic/all` 仍调用标准 `evaluate_ascendc.sh` wrapper，由 wrapper 透明路由远端。`validation_commands.precheck` 的 `--precheck-only` 仍在本地执行；普通 `run_accuracy.py`、`build_ascendc.py`、`run_perf.py` 在远端模式禁止本地直跑并 fail closed。TileLang AST 静态校验也保持本地。
3. 禁止调试核心或任何 subagent 直接调用 `ssh`、`sshpass`、`scp`、`rsync`、`docker exec`。标准 wrapper 之外的远端诊断只能调用：
   ```bash
   python "$ASCENDC_REMOTE_BRIDGE" exec --prompt "$ASCENDC_REMOTE_PROMPT" --op-name "$ASCENDC_REMOTE_OP_NAME" --workdir "$PWD" --skill-dir "<SKILL_DIR>" -- <命令及参数>
   ```
   bridge 必须在执行前计算本地 snapshot，并核对远端 `.remote_source_manifest.json`；状态缺失、未知或
   source/profile hash 不一致时自动同步，上传后再次核验，无法确认时 fail closed。每次编辑本地源码后，
   第一条远端命令必须是 clean build；`SOURCE_SYNC status=uploaded_verified` 表示旧 build 已被清除，
   禁止跳过重编译直接运行。每条诊断的证据必须包含完整 `SOURCE_SYNC` 行。
4. 调试 agent 在首次执行命令前必须追加 `[STEP:remote_executor_contract] [PROFILE_HASH:<hash>] [STATUS:ok]` checkpoint；合同缺失或不一致时执行 `stop_and_report`，不得猜测远端目标。
5. 每次远端 validation 的结论必须有 `current_task/executor_receipt.json` 中匹配当前 profile hash、`target_name`/算子和 action 的 receipt，并以 `current_task/remote_runs/` 为配套证据；receipt action 还必须记录已核验的 `source_sync`，且 local/remote/action 三者 source hash 相同。缺失、陈旧、同步状态未知或 transport/download 失败的 receipt 不得支撑 PASS。普通 diagnostic `exec` 只用于定位，不是正式 receipt。
6. bridge 的连接、同步、执行或回传失败必须 fail closed：禁止回退本地，禁止将其伪造成 `SKIPPED/env_missing`、性能 `skipped` 或 PASS；应保留现场并重试或 `stop_and_report`。

## CV 工作流绑定

对于 `ascendc-cv-design2code-auto`，主 agent 传入 `SKILL_DIR` 和任务上下文，而非单独写 `debug_target.json`。有效契约为：

- `workspace_root = cwd`
- `task_root = current_task`
- `source_roots = ["current_task/kernel"]`
- `host_binding_files = ["current_task/model_new_ascendc.py", "current_task/kernel/pybind11.cpp"]`
- `validation_commands.precheck = "python <SKILL_DIR>/utils/run_accuracy.py current_task --impl ascendc --precheck-only"`
- `validation_commands.basic = "<SKILL_DIR>/scripts/evaluate_ascendc.sh current_task basic"`
- `validation_commands.all = "<SKILL_DIR>/scripts/evaluate_ascendc.sh current_task all"`
- `editable_roots = ["current_task/kernel", "current_task/model_new_ascendc.py"]`
- `forbidden_roots = ["scripts", "utils", "current_task/model.py", "current_task/basic_case.csv", "current_task/general_case.csv"]`
- 远端模式额外绑定 `profile_hash`、上述四个 `ASCENDC_REMOTE_*` 环境变量和 `artifacts.executor_receipt = "current_task/executor_receipt.json"`；主 agent 必须显式传给 debug agent。

当前 CV 工作流禁止读取 `scripts/` 和 `utils/` 源文件，但允许将其作为入口点执行对应命令。

## 独立 Skill 迁移路径

当本调试系统拆分为独立 skill 时：

1. 将本调试包迁移到新的 skill 目录。
2. 在可能的情况下，保持 `failure-classifier.md`、`debug-state-schema.md`、`knowledge-routing.md` 和策略文档不变。
3. 要求调用方提供 `debug_target.json` 或等效的结构化 payload。
4. 将 CV 特定引用替换为调用方提供的知识根目录或通用 AscendC 知识根目录。
5. 保持策略逻辑与命令无关：适配器提供命令，策略解读结果。
