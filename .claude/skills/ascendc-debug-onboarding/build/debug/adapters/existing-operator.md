<!-- 生成物：由 scripts/apply_patches.py 从 vendor/ + patches/overlay/ 重建。
     直接改本文件会被下次重跑静默抹掉——build/ 每次都是 rmtree 后全量重建。
     要改就改 vendor/ 原文、patches/overlay/ 整文件替换，或 apply_patches.py 的变换规则。 -->
# Adapter：既有算子工程

把 `debug-target-contract.md` 的 schema 绑定到"既有 AscendC 算子工程"这个场景。

核心方法论（classifier、state schema、knowledge routing、三个 strategy）一字不改；本文件只回答"这个场景下各字段填什么、CV 原有的概念对应到什么"。

## 与 CV adapter 的差异

| 维度 | CV 生成流水线 | 既有算子工程 |
|---|---|---|
| `TASK_ROOT` | `current_task/` | `projects/<op>/memory/progress/task<N>/` |
| 输入产物 | `proto.yaml` / `model.py` / case CSV / `design/` | `debug_target.json` + 机制文档 + bug case + 错误日志 |
| 可编辑范围 | `current_task/kernel/` | 算子侧声明的 `EDITABLE_ROOTS`（远端仓库在本地的快照） |
| 验证入口 | `evaluate_ascendc.sh` / `run_accuracy.py` | 算子侧自己的 `test.py` + `build.sh`，由 P1 探出 |
| 精度口径 | `proto.yaml` 的 threshold_rule + `PRECISION_SPEC.md` | `golden.py` 的验证函数（**不另行声明**） |
| 命名约束 | `<op>_custom` 四层命名链 | 无（既有算子不需要 custom 后缀） |
| 权威源 | 本地 `current_task/` | 本地 `projects/<op>/`（同为本地权威，远端只执行） |

**权威源方向两边一致**——这是本次迁移最省事的一处：CV 原本就是"本地权威、远端可丢弃快照"，所以远端执行规则那整节不用重写，只换执行通道。

## verdict 翻译

算子侧脚本不产出 CV 的结构化 verdict。`signal_extractor.py` 从原始 stdout/stderr + RC 提取信号，翻译成 classifier 认识的字段：

| classifier 期望 | 算子侧实际信号 | 备注 |
|---|---|---|
| `MODEL_CONTRACT_ERROR` | aclnn/PTA 调用契约错：参数顺序、shape/dtype 不符、原型不一致 | 重绑定到接口层（机制文档 §4b） |
| 编译/构建失败 | `[ERROR]` / `Build failed` / 编译器诊断 | 需与运行期日志里的 `error:` 区分——**有运行期错误码时不判构建失败** |
| timeout / hang / `507014` | `aicore timeout` / `AclrtSynchronizeDeviceWithTimeout` / 长时间无输出 | 完全通用，不用改 |
| AI Core Error / 非法地址 / coredump | `illegal read/write` / `OOB` / `.dumpi` / `err_pc` / **`Segmentation fault`** | 段错误也算——数值全过但 `RC=139` 是执行期崩溃，不是精度问题 |
| `WARNING_BASELINE_DIVERGENCE` | 失败**全部**落在算子侧声明的 `known_failures` 内 | 语义重绑定为"golden 可疑"；**禁止改 kernel** 这条硬约束原样保留 |
| `FAIL_CUSTOM` + `bad_count`/`error_ratio` | 由 `result_parsing.mismatch` 正则提取 | 概念通用，只换载体 |
| `design_infeasible` | **删除** | 既有算子没有 design.md 设计合同 |

### 保留自 `design_infeasible` 的一条泛化护栏

上游那节的反滥用护栏里有一条值得泛化保留：

> 签名不一致 ⇒ 一律判为实现 bug。动态失败的 error class 或位置每次都不同时，说明是实现在试错。

通用形式：**失败签名不稳定 ⇒ 别下结论，先稳定复现。**

这与 P1 闸门"连续 3 次现象一致"是同一原则，是防瞎猜的有效门。`signal_extractor.signature_stable()` 实现了它。

## 精度口径的来源

**不在契约里另行声明容差。** 机制文档是从实现反推的，golden 不在实现里而在需求里；强行让预分析推导验收标准，它只能猜或去读测试脚本——而测试脚本恰恰是需要审计的对象。

口径就在 `golden.py` 的验证函数里。`precision-debugger.md` 那条"对照精度规格手动验算一次，确认是硬 FAIL 而非 WARNING"的动作，对象换成 golden.py 的判据（阈值、比较方式、per-dtype 规则）。

`test_contract.tolerance_source` 只是一个**指针**，不做推导也不做强制。

## 测试冻结的时序

```
调整 golden.py / 确认 case 集合   ← debug 开始【前】，算子侧的权利
────────── 冻结线，记 sha256 ──────────
debug 迭代中改测试                 ← 禁止，这是作弊
```

冻结后每轮验证前校验 hash，变了就停。既保留算子侧调整 case 的权利，又堵死中途放水。

## 仓库基线

算子侧仓库动辄百 MB 量级，还有 third_party 离线包缓存，**不能靠 bridge 整树上传**。所以：

- 首次：从远端 clean HEAD 执行 `git archive`，本地解包，写 `SNAPSHOT_RECEIPT.md` 记录 commit + tree hash
- 后续：每轮同步前校验远端 HEAD 与快照记录一致
- 远端缺少仓库时**停下报告，agent 不代为 clone**——需要凭据和网络、离线包搞不定、且是在别人环境做写操作

## 装包是唯一的写操作

`INSTALL_CMD` 会覆盖远端已安装的算子包。执行前必须：

1. 记录当前安装态（目标 so 的 sha256 + mtime + 包版本）
2. 显式告知将覆盖什么
3. 取得确认（形态按 `references/handoff-protocol.md` 的对话框，「装包覆盖」实例）
4. 落盘 `rollback_manifest.json`

**不承诺自动回滚**——安装脚本可能改动多处，自动"恢复"本身也是写操作，失败时让状态更糟。manifest 记录的是让人能自己恢复所需的信息。

## 产物留存

每轮产物**当轮落盘**到 `TASK_ROOT`：

```
${TASK_ROOT}/
├── debug_state.json
├── validation_events.jsonl
├── subagent_chain.log
├── RESUME.md            ≤80 行，每轮末更新
├── patches/             含反向 A/B 的补丁——它证明"撤掉这个修复会坏"
├── evidence/
├── logs/                从远端回传，编号连续不跳号
└── final_report.md
```

远端 `/tmp` 不是留存位置。已经发生过的失效：最终报告引用了一批只在远端 `/tmp` 的 `iteration*.log`，容器重启后即取不到——交付出去的报告引用了无法复核的证据。门 G6 会在出报告前校验引用完整性。
