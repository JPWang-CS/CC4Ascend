<!-- 生成物：由 scripts/apply_patches.py 从 vendor/ + patches/overlay/ 重建。
     直接改本文件会被下次重跑静默抹掉——build/ 每次都是 rmtree 后全量重建。
     要改就改 vendor/ 原文、patches/overlay/ 整文件替换，或 apply_patches.py 的变换规则。 -->
# 算子生成知识库

本知识库只服务当前工程目录内的算子生成流程，覆盖两个知识域：

- TileLang 设计、实现、验证经验
- AscendC 转译、实现、验证经验

## 路径边界

worker agent 运行时只能使用相对路径：

- `knowledge/...`：长期知识库，只读或由 `cv-fusion-trace-curate-agent` 维护
- `${TASK_ROOT}/...`：当前任务临时验证事件，由生成 subagent 追加写入

禁止要求 worker agent 读取当前工程目录外部路径。

## 目录职责

- `playbooks/`：L0 方法论和全局红线，只放调试纪律、验收口径和策略边界。
- `index/`：error pattern cluster 索引，帮助 subagent 按 failure signals 定位少量 pattern。
- `patterns/`：具体错误模式、成功策略、适用条件和反例。
- `events/`：由 `cv-fusion-trace-curate-agent` 从当前任务临时事件流归档的历史事件。
- `reports/`：每次知识沉淀的审计报告和人工索引；不是 debug 运行时检索入口，正常调试不得扫描。
- `schema/`：验证事件格式和知识条目格式说明。

## 语言要求

知识库正文必须使用中文。允许保留英文的内容仅限：

- 文件名
- JSON 字段名
- 命令行
- API 名称
- 代码标识符
- 原始错误输出

## 写入权限

普通 TileLang/AscendC 生成 subagent 只能追加写当前任务目录下的事件文件：

- `${TASK_ROOT}/tilelang.jsonl`
- `${TASK_ROOT}/validation_events.jsonl`

普通生成 subagent 禁止修改本知识库的 `playbooks/`、`index/`、`patterns/`、`events/`、`reports/`。

只有阶段五 B 的 `cv-fusion-trace-curate-agent` 可以维护长期知识库。

## 真机调试入口

知识事件由真实运行流程产生。当前 skill 迁入 ascendskills 后，验证入口由 `<SKILL_DIR>/scripts/` 提供：

```bash
ASCENDC_CV_WORKDIR=/path/to/opdir ${VALIDATE_all}
ASCENDC_CV_WORKDIR=/path/to/opdir ${VALIDATE_CMD} current_task gate
```

只有真实验证命令产出 PASS / FAIL / TIMEOUT 时，才应写入 `${TASK_ROOT}/*.jsonl`。环境缺失、用户跳过、模拟 synthetic 事件都不能写成长期知识。
