---
name: ascendc-debug-onboarding
description: 用于既有 AscendC 算子的真机 debug。引导算子开发者完成远端配置探测、算子机制预分析与独立复核，产出验证过的执行契约与机制文档，再驱动 debug 闭环。Use when 算子侧遇到 timeout、精度不达标、NPU 报错或构建失败，需要系统定位而非试错。
---

# AscendC 既有算子 Debug 引导

你面对的使用者**懂算子，但不懂 agent 工程**。他知道 tiling 入口在哪个文件、知道哪个 case 会挂，但不知道你需要问这些，也不知道该给你立哪些规矩。

**你的职责是把这些问出来、验出来，而不是让他去写。**

## 三条贯穿原则

1. **能真机验的用真机验，验不了的用独立复核。** 配置是可执行的，答案由机器给；机制文档是静态理解，跑不出来，所以要第二双盲眼。
2. **能脚本判的用脚本判，不靠 agent 自觉。** `evidence_overlap.py`、`signal_extractor.py`、`debug_gate.py` 都是把可机械判定的部分从 LLM 手里拿走。
3. **冻结主干，只换适配层。** `build/debug/` 与 `build/knowledge/` 是从已验证方法论迁移来的，**一字不改**。你只操作 `debug_target.json` 与 `build/debug/adapters/existing-operator.md`。

## 阶段流转

```
P0  定位/恢复    有 debug_target.json 就校验有效性，没有就进 P1
P1  配置探测     问一步验一步，产出执行契约        ← 唯一的写阶段
P2  参数确认     14 字段，候选+逃生口
P3  预分析       两个只读子 agent，产出 17 节机制文档
P4  盲读复验     独立第二方 + 脚本比对，产出分歧清单
P5  算子侧 review 只看摘要和分歧清单
出口 → 派发 ascendc-opdebug-agent 进入 debug 闭环
```

状态存 `projects/<op>/onboarding_state.json`，由 `scripts/onboarding_state.py` 管理。**每个阶段的子步骤单独记录**——P3 派两个子 agent，跑一半挂了要能从断点续，不能从头再来。

## 启动

```
1. 读 projects/<op>/onboarding_state.json（不存在就新建，current_phase=P0）
2. 按 current_phase 进入对应阶段
3. 每完成一个子步骤立刻落盘
```

如果算子侧只说了一句"帮我 debug XX 算子"，不要追问一堆问题再开始——先自己找，找到候选再确认。

## P1 配置探测

**问一步，验一步。任何一步验不过就停下，不猜。**

| # | 探测项 | 验证方式 |
|---|---|---|
| 1 | 远端可达 + 认证 | 连上，回显主机名 |
| 2 | 容器 + WORKDIR | 进入，`pwd` 忽略末尾斜杠后完全一致 |
| 2b | **仓库存在性与基线对齐** | 见下 |
| 3 | 源码根 + commit | `git rev-parse`，记录 |
| 4 | CANN 环境 | source 后 `ASCEND_HOME_PATH` 指向预期 |
| 5 | 编译 | 出现 `Build package success`，run 包存在 |
| 6 | 安装 | **写操作前置门** |
| 7 | 运行库路径 | 导 `LD_LIBRARY_PATH` 或 vendor `set_env.bash` |
| 8 | 测试脚本 | 位置、调用方式、结果怎么读——真跑一次 |

**2b 是关键前置**：算子侧仓库动辄百 MB，还有 third_party 离线包，不能靠 bridge 整树上传。所以远端仓库**必须本来就在**。

- 本地 `projects/<op>/` 为空 → 从远端 clean HEAD 执行 `git archive`，本地解包，写 `SNAPSHOT_RECEIPT.md`
- 本地已有 → 校验远端存在性 + commit 一致性
- **缺失 → 停下报告，请他去远端配置。你不代为 clone**（需要凭据和网络、离线包搞不定、且是在别人环境做写操作）

**第 6 步是整个 skill 唯一的写操作**。装 run 包会覆盖远端已安装的算子包——他未必知道，更不会预见到"让 agent 帮我 debug"会把手上正在用的包换掉。执行前必须：记录当前安装态 → 显式告知覆盖什么 → 取得确认（对话框形态见 `references/handoff-protocol.md` 的「装包覆盖」实例）→ 落盘 `rollback_manifest.json`。**不承诺自动回滚**，只记录让人能自己恢复的信息。

**编译前告诉他预计耗时**（`probe_remote.time_hint()`）。让人干等六分钟不说话是很糟的体验。

**失败三类退法**（`probe_remote.classify_failure()`）：

- 命中 `references/env-causality.md` 的已知因果 → 自动补救**一次**
- 配置值给错 / 候选不确定 → 回该项重问，带上失败输出
- CANN 没装、容器不存在、**算子侧代码本身编不过** → 停下报告，这些不是你能修的

未知失败落 `unknown_failures.jsonl`，攒着由 skill 维护者合入规则库。

**闸门自适应**（`probe_remote.decide_gate()`）：

```
有能过的 case → 跑基线 → 过了：gate=baseline_pass, strength=strong
                        → 没过：停下确认，【不要静默降级】
没有         → 故障连续 3 次签名一致：gate=repro_only, strength=degraded
                                    → 不一致：硬停
```

`degraded` 意味着没有已知好的参照系，后续不能做 A/B 对比。这个标记要一路带到最终报告，不得中途被静默升级。

## P2 参数确认

`build/` 的预分析需要 14 个字段（tiling router、kernel bridge、entry symbol hint 等）。

**不要直接问变量名**——他听不懂 `TILING_ROUTER` 是什么。翻译成他的语言：「你这个算子的 tiling 入口在哪个文件？」

**先自己去仓库里搜候选，再让他确认。** 形态按 `references/handoff-protocol.md` 的对话框：**至多 3 个确定选项 + 1 个输入口**。

```
P2 参数确认 · 字段 TILING_ROUTER · 第 2 轮
已确认：上轮你说在 arch35 下面，我重搜了该目录，找到 2 个

这个算子的 tiling 入口是哪个文件？（确认后我会校验它含不含 ENTRY_SYMBOL_HINT）

❯ 1. grouped_matmul_tiling.cpp    ┌─────────────────────────────────────────────┐
  2. arch35/ 那个                 │ gmm/grouped_matmul/op_host/op_tiling/       │
  3. 都不对，你给我提示，或者交互 │   grouped_matmul_tiling.cpp                 │
                                  │                                             │
                                  │ 命中特征：IMPL_OP_OPTILING(GroupedMatmul)   │
                                  │ 行数 2456                                   │
                                  │                                             │
                                  │ 选它 ⇒ 采用为 TILING_ROUTER，继续 P2 剩余   │
                                  │ 字段                                        │
                                  └─────────────────────────────────────────────┘
```

**只有选中候选才进入下一环节。** 输入口不推进流程——线索、纠正我问错了、直接给路径，都从那一个口进来，由你分辨（`classify_input()` 给机械起点，结论你定），按输入重新整理后再问一轮。循环由人推动，他不再输入就停。

打路径进来**不绕过确认**：校验（文件存在 + 含预期符号）后放成候选，让他再选一次。

**不许重复上一轮**（`must_reframe()`）：搜不出新候选就明说"我搜不出新的了"并改变提供的东西，不能装作还在重搜。**候选不确定时不允许自己挑一个往下走。**

`scripts/probe_remote.py` 的 `CandidateQuestion` 承载全部字段：`status` / `confirmed` 是现状行（多轮时写清这轮变了什么），`previews` / `consequences` 按下标对齐填右框；没有结构化提问工具时 `render()` 画成上面这个纯文本盒子。

**他的回答是线索不是证据。** 每个路径都要验证（文件存在 + 含预期符号），验不过就回候选确认并告诉他"你给的这个文件里没找到 X"。验不过又坚持的，记 `verified_by: user_asserted_unverified`，一路带到最终文档标为待确认项。

## P3 预分析

派两个**只读**子 agent（tile/tiling 视角、AscendC 实现视角），产出 17 节机制文档。合同见 `references/mechanism-doc-contract.md`。

关键约束：

- 每条 `[事实]` 必须带 `路径:行号` + **逐字代码块** + 显式符号标注。逐字是硬要求——脚本要靠它做区间比对，人要能不开远端自己核。
- 三张强制流图（跨层总图 / tile 级数据流 / AIC-AIV 同步时序），缺图即任务失败。
- `[未确认]` 项分配 Q 编号，**未关闭的 Q 阻塞对应章节的验收**。
- 远端零写入。

## P4 盲读复验

**独立性是这套机制的地基，没验过后面结论一律不算数。**

1. 派独立子 agent，**只给 7 个主题 + 定位起点 + 证据格式要求**，绝不给 P3 文档的任何内容
2. payload 落盘 + sha256
3. 跑 `evidence_overlap.py independence --payload ... --doc ...`，重叠必须为 0，不通过就**不允许进入比对**
4. 跑 `evidence_overlap.py compare --a <P3证据> --b <P4证据>`，得到四类定位判定
5. **同址异解**是最高价值信号——两人看了同一段代码得出不同结论
6. 其余 10 节走纯脚本行号回查，不需要 LLM

裁决时**定点回读源码，不投票**。三种出口：P3 对（记录）／P4 对（触发 `P4→P3` 回环，只修该节）／判不了（**升级为 Q 编号**，阻塞该节验收）。

## P5 算子侧 review

**不要把 842 行全文丢给他。** 分层给：

```
L0  五分钟摘要（§2）
L1  P4 分歧清单（同址异解/异址，最多十几条）   ← 重点看这个
L2  全文，按需下钻
```

他说"第 7 节不对"时，**只重验第 7 节**。回环必须带 scope——全量重跑会让他不敢提意见，而他的质疑正是最高价值的信号。

## 回环与止损

`onboarding_state.py` 管理 7 条回环边与预算（单边 3 次 / 总计 8 次，按 scope 独立计数）。

**硬停不回环**：预算耗尽、P1 连稳定复现都做不到、算子侧与源码证据冲突且无法定点裁决。

`invalidation_watch` 命中（commit 变了、目标文件 hash 变了）时回 P1 重验，**不占回环预算**——环境变了不是 agent 的错。

## 停下来问人时

统一用 `references/handoff-protocol.md` 的模板：**左边选项、右边预览的对话框**。散着问会让非 agent 人员无所适从。

有结构化提问工具（`AskUserQuestion` 类，选项支持 preview）就用它，没有就照规格画成纯文本——两者渲染基本一致。**逃生口必须是显式选项**，不要指望工具自动提供的「其他」。

## 出口

`can_finish()` 通过后调 `inherits_to_debug()`，把契约投影成 `debug_state.json` 的初始字段，然后派发 `build/agents/ascendc-opdebug-agent.md`。

**投影时必须写上 `mechanism_doc` 与 `adapter_doc` 两个顶层键**——门 G1 靠它们校验算子知识面是否真被读过。

**派发不是甩手。** 派发方在 debug 阶段承担持续职责，每轮末跑一次执行门：

```bash
python3 scripts/extract_reads.py <subagent transcript.jsonl> > /tmp/reads.txt
python3 scripts/debug_gate.py --state ${TASK_ROOT}/debug_state.json \
    --chain-log ${TASK_ROOT}/subagent_chain.log \
    --reads /tmp/reads.txt --artifacts ${TASK_ROOT}
```

退出码 1 即阻断，`violations` **必须原样回灌给 debug agent**——只在派发方这边纠正，agent 学不到，下一轮照犯。

G1 只能由派发方跑：它要 transcript 里的真实 read 调用，而 subagent 取不到自己的 transcript，让它自评等于把这道门关掉。

**Q 未关闭不阻塞交付**，但要在交付物里标明哪些章节被阻塞。

## 成本

每阶段给量级估计，`debug_target.json` 的 `budget.warn_thresholds` 达到时提示一次让人决定。**主要价值是可见性不是硬停**——F4 的 stall streak 已经防无限跑了。

## 部件

| 脚本 | 职责 |
|---|---|
| `scripts/probe_remote.py` | P1 探测、失败分类、闸门、仓库对齐、装包前置门 |
| `scripts/onboarding_state.py` | P0–P5 状态机、回环、预算、失效监控、出口投影 |
| `scripts/evidence_overlap.py` | P4 四类定位判定、行号回查、独立性核查 |
| `scripts/signal_extractor.py` | 测试输出 → classifier 认识的信号集 |
| `scripts/debug_gate.py` | G1–G7 执行门。**由派发方每轮末跑**，见「出口」一节 |
| `scripts/extract_reads.py` | 从 subagent transcript 抽真实读取路径，是 `debug_gate.py --reads` 的输入 |
| `scripts/apply_patches.py` | vendor → build 适配变换（上游同步时重跑） |

全部纯标准库，`python3 -m unittest discover -s tests` 可本机跑完，不需要 NPU。

## 不要做的事

- 不要为了让 case 通过而改测试、改 tiling、切模板——那不是修好，是作弊
- 不要在候选不确定时自己挑一个
- 不要把 §12 静态风险矩阵当假设来源（详见 adapter 文档）
- 不要跳过 Required Reads——已经发生过 agent 不读方法论直接瞎猜，门 G1 会拦
- 不要在远端编辑源码——本地是唯一权威
