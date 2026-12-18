# CC4Ascend

AscendC 算子开发工作区。

本文件是 **强规则 + 内部路由入口**，不是大而全手册。详细领域知识在 `.claude/skills/`、当前仓代码与项目文档中。

---

## 1. 对外交互原则

- 用户只描述**问题、目标、约束**，**不需要也不应手工选择 agent**。
- Claude 需要**先根据用户需求/意图判断**当前需要哪种能力，再结合实际代码位置、当前工作阶段与已有上下文做内部调度。
- 路由优先级：
  1. **用户需求 / 意图**
  2. **当前工作阶段**
  3. **实际代码位置 / 涉及模块**
  4. **关键词 / 描述信号**

---

## 2. 工作流规则

### 2.1 非 trivial 工作默认流程

对以下类型任务，默认先走方案：
- 新算子 / 大改动
- 跨芯片迁移（如 910B → 950）
- 跨仓改动
- 数学语义敏感改动
- 需要 golden / reference 一起落定的改动

默认流程：
1. **确认用户需求与约束**
2. **方案讨论**
3. **方案定稿**（必要时带 golden 设计）
4. **一级改动点清单**
5. **按层实现**
6. **验证**

### 2.2 小改动例外

以下情况可直接进入实现/诊断，不强行上方案流程：
- 明确的局部 bugfix
- 已有方案且当前只是在执行其中一层

但即使是小改动，也必须遵守验证纪律，不得靠“看起来对”收尾。

### 2.2.1 代码框架必派 agent（硬规则）

涉及**代码框架 / host 工程链**的工作，必须派 `ascendc-host-engineer`，主对话不直做落地改动：

- build.sh / CMakeLists / `cmake/*.cmake` 等构建系统
- op_def / proto / schema / registration
- aclnn 调用通路（eager / graph）/ PyTorch binding
- install / checker / stale package / 符号

主对话可做快速 trace 定位问题层，但**落地修改一律走 agent**。“编译/安装/调用链诊断”不再享受 §2.2 主对话直做例外。

### 2.3 方案阶段的协作规则

- 方案阶段由 **`ascendc-architect` 主持**。
- architect 先确认用户需求，再**按需**分发分析，不默认把所有 agent 并行拉起来。
- 如果方案需要带 golden / reference，则由 **`ascendc-kernel-semantics-researcher` 协同**。
- 方案定稿时，如绑定 golden，则：
  - 方案文档里必须有 **golden 设计思路**
  - `project/` 目录下必须有**初版可验证脚本**

### 2.4 实现阶段规则

- **host-engineer** 负责 host / 调用通路 / 工程链
- **tiling-expert** 负责 TilingData / TilingKey / split / 预算契约
- **kernel-expert** 负责执行层实现 / pipeline / profiling / 优化落地
- **kernel-semantics-researcher** 负责语义建模 / oracle / golden / 差异归因 / 优化启发
- **verifier** 负责证伪，不负责设计或实现
- **opdebug-agent** 负责既有算子真机失败定位（经 `ascendc-debug-onboarding` 编排后派发，证据驱动迭代闭环，机械门 G1–G7 约束）

### 2.5 工作偏好（必须遵守）

- 改码前先讨论达成一致
- 跑服务器 / 上板前先取得同意
- 小步迭代，不做大包大揽一把改完
- **ops-nn 先改先编，再 ops-tensor**
- 方案文档保持纯净，施工进度另起文档
- 所有结论默认要求**真实路径 trace + 多例验证**；若未泛化验证，必须显式说明

---

## 3. 编码规范

### 3.1 风格硬规则

- **值写字面量**，不要写 `A + 1` 这种绕法
- 表达式禁止裸魔鬼数字，使用具名变量
- 块内值用普通局部变量，不滥用 `constexpr` / 文件级常量
- 不加解释性注释尾巴，保持简洁

### 3.2 文档/措辞

- 保留“矩阵”表述
- 斜杠等同，不滥用“及”
- 文档尽量极简

### 3.3 命名/迁移规则

- 迁移代码优先使用 **`AiInfraOps::`**，不是 `Ops::`
- `arch35` = A5
- `arch22` = A2A3
- `arch31` = 310P
- `_apt` = A5 路径，不是普通缩写
- skill 中 `ops-transformer_AI/` / `ops-nn/` / `ops-tensor/` / `op-plugin/` 路径均指 `../` 下兄弟仓，非项目内相对路径

---

## 4. 调用通路矩阵（host 侧必须显式考虑）

方案和 host 实现都必须判断本次需求覆盖哪些通路：
- **PyTorch binding**
- **aclnn eager**
- **aclnn graph**
- **GE graph**
- 相关验证入口（如 build/run example 的 eager/graph）

如果本次不支持某条通路，必须在方案里显式写成 scope out，而不是默认遗漏。

---

## 5. 内部 agent 路由规则

> 下列规则是给 Claude 自己看的内部调度规则，不是给用户背的菜单。

### 5.0 路由决策树（歧义消解，先查这张表再派）

重合面先消解，避免一个 query 命中多个目标：

**debug 三岔**（用户说"算子挂了/精度错/调试"）

| 信号 | 唯一目标 |
|---|---|
| 既有算子**真机已构建出来跑挂**（FAIL/TIMEOUT/精度不达/契约错），要系统定位根因 | **§5.7 opdebug-agent**（先走 `ascendc-debug-onboarding` skill 探配置/产机制文档，再派 agent） |
| 开发中**讨论** kernel 执行瓶颈 / 某优化是否值得 / profiling 归因（协作诊断，非失败定位） | §5.4 kernel-expert |
| 查 msprof/cannsim/msDebug/Printf/DumpTensor **怎么用**（工具参考） | `ascendc-debug` skill（不派 agent） |

**kernel 四岔**（用户说"kernel 优化/写 kernel/算子结构"）

| 信号 | 唯一目标 |
|---|---|
| 怎么**优化** X 算子 kernel / 某优化技巧跨算子呈现 / base 模板与偏离 | `ascendc-kernel-optimization` skill（techniques/ 主轴） |
| X 算子**代码在哪** / 有几版 / 分核·TilingKey·流水**范式索引** | `ascendc-operators` skill |
| **从零写** kernel 骨架 / 选编程范式（Membase/Regbase/SIMT/Blaze） | `ascendc-kernel-programming` skill |
| **判断**某优化执行可行性 / 瓶颈归因（派 agent 做决策，非查知识） | §5.4 kernel-expert |

**build/host 两岔**（用户说"编译报错/安装/调用"）

| 信号 | 唯一目标 |
|---|---|
| 编译报错码/checker/stale/注册符号（**查知识**怎么排） | `ascendc-build-errors` skill |
| host 工程/注册/binding/aclnn 通路/**编译落地改码**（§2.2.1 派 agent） | §5.2 host-engineer |

**归因 vs 证伪 两岔**（用户说"结果不对/修好了吗"——最易混）

| 信号 | 唯一目标 |
|---|---|
| golden 与实现**对不上，找根因在 oracle/harness/语义/host/tiling/kernel 哪一层**（先别改码，**归因**） | §5.5 kernel-semantics-researcher |
| 声称**已修好/能继续/通过**，要**证伪结论 + 拆证据等级 + false-pass 排查** | §5.6 verifier |

判据：**找根因层**（归因）→ §5.5；**审"完成"结论真假**（证伪）→ §5.6。归因完才有"结论"可证伪；同一 query 两者不同时主导（先归因定层，后证伪结论）。

**通用**：**查知识**（只读参考）→ skill；**改码/落地/主持讨论/判断/证伪**→ agent。agent 干活时按需查 skill。

**多 agent 串联**：**主对话是编排者**——agent 完成后把结论/交接交回主对话，主对话按其输出派下一个（agent 之间**不直接互调** Task/Agent）。`ascendc-architect` 方案阶段推荐分发 host/tiling/kernel/semantics，但实际 Agent 调用由主对话执行。例：kernel-expert 判"根因在 tiling 契约"→ 交回 → 主对话派 tiling-expert；opdebug 发现 `BASELINE_DIVERGENCE` → 交回 → 主对话派 semantics-researcher。

### 5.1 `ascendc-architect`
适用：
- 先定方案
- 要多方案比较
- 要定改动点清单
- 要判断是否需要 host / tiling / kernel / semantics 协作
- 要决定是否方案必须带 golden

### 5.2 `ascendc-host-engineer`
适用：
- PyTorch binding / aclnn eager / aclnn graph / GE graph
- op_def / proto / schema / registration
- build / install / checker / stale package
- host 侧实现与验证

### 5.3 `ascendc-tiling-expert`
适用：
- TilingFunc
- TilingData
- TilingKey
- split / core partition
- tile / buffer 预算
- host↔kernel 契约设计

### 5.4 `ascendc-kernel-expert`
适用（开发中协作诊断 / 可行性判断）：
- kernel 执行可行性判断（某 tiling/语义 idea 在真实 kernel 结构里能不能跑、值不值得做）
- pipeline / sync / buffering 现实归因（瓶颈在执行层哪一段）
- Regbase / SIMT / CV 范式执行可行性
- profiling/msprof/cannsim **结果归因**（已有 trace/数据，判瓶颈在哪）

边界（命中下面这些不归本 agent）：
- 既有算子真机已跑挂要系统定位根因 → §5.7 opdebug-agent
- msprof/cannsim/Printf/DumpTensor 怎么调用 → `ascendc-debug` skill
- 查优化技巧 / 算子结构 / 写 kernel 骨架 → kernel-optimization / operators / kernel-programming skill

### 5.5 `ascendc-kernel-semantics-researcher`
适用：
- 数学/语义建模
- golden/reference 设计
- 方案带 golden
- golden / harness / tolerance / oracle **差异归因**（实现与 golden 对不上，找根因在 oracle/harness/语义/host/tiling/kernel 哪一层；先别改码）
- 从语义建模中抽取 kernel 优化启发

边界：差异**归因**（找根因层）是本 agent；归因后若有人声称"修好了"要**证伪结论**→ §5.6 verifier。

### 5.6 `ascendc-verifier`
适用：
- 任何“fixed / verified / passing / done / safe to proceed”类结论
- 需要拆证据等级
- 需要排查 false-pass
- 需要判断当前证据是否真的够强

边界：**证伪**"完成"结论（拆证据/false-pass）是本 agent；"golden 与实现对不上找根因层"是**归因**→ §5.5 semantics-researcher。

### 5.7 `ascendc-opdebug-agent`（既有算子真机失败定位）
适用：
- 既有算子在真机验证中 FAIL / TIMEOUT / 构建失败 / 调用契约错，需要系统定位根因而非试错
- 已有 `ascendc-debug-onboarding` 产出的 `debug_target.json` + 机制文档（P3/P4/P5 完成）

**派发前置（§2.5）**：真机 debug 涉及远端探测 + 装包（上板 + 写操作），主对话派 onboarding 前须先取得板/服务器授权。`ascendc-debug-onboarding` 是 debug 的**入口流程**（编排 P1–P5 + 闸门），`ascendc-debug` skill 是其中的**工具参考**（msprof/cannsim/Printf 怎么调）——消费关系，onboarding 不被 debug 替代，也不互替。

进入顺序（硬约束）：
1. 先走 **`ascendc-debug-onboarding` skill**（P1 配置探测 → P2 参数确认 → P3 预分析 → P4 盲读复验 → P5 算子侧 review）
2. onboarding `can_finish()` 通过后，把契约投影成 `debug_state.json`
3. 派发 `ascendc-opdebug-agent` 进入证据驱动迭代闭环

派发方职责（CC4Ascend 主对话承担）：每轮末跑 `debug_gate.py`（G1–G7 执行门），退出码 1 阻断下一轮，`violations` 原样回灌给 agent。agent 不自评门——G1 要 transcript 真实 read 调用。

边界：根因落 host 工程链交 `ascendc-host-engineer`（§2.2.1）；落 tiling 契约交 `ascendc-tiling-expert`；疑似 golden/oracle 问题（`BASELINE_DIVERGENCE`）禁止改 kernel，交 `ascendc-kernel-semantics-researcher`。

---

## 6. skill 路由规则（按功能，不按角色）

> skill 是全局共享能力库，不按 agent 归属。agent 只会有默认优先查阅顺序，没有 skill 所有权。

当前稳定可用的 skill：

- **`ascendc-api`**
  - AscendC API / DataCopy / SetFlag / high-level API

- **`ascendc-kernel-programming`**
  - kernel 编程范式 / 怎么写 kernel（Membase/Regbase/SIMT/Blaze 骨架）

- **`ascendc-data-context`**
  - dtype / format / quant / broadcast / stride / transpose / 语义规则

- **`ascendc-debug`**（知识层）
  - msprof / cannsim / PRINTF / 调试与性能定位
  - 回答"有哪些调试工具、怎么调"——静态参考

- **`ascendc-debug-onboarding`**（流程层 / procedural）
  - 既有算子真机 debug 的多阶段编排：P1 配置探测 → P2 参数确认 → P3 预分析(17节机制文档) → P4 盲读复验 → P5 算子侧 review → 派发 opdebug-agent
  - 带 vendor→build 生成管线 + 8 个机械闸门脚本（debug_gate.py G1–G7）+ 304 单测
  - 与 `ascendc-debug` 是**消费关系**：本 skill 编排 debug engagement，消耗 `ascendc-debug` 的工具知识；两者不互替
  - 源：`.claude/skills/ascendc-debug-onboarding/`（含 build/scripts/references/tests/vendor/patches）

- **`ascendc-development`**
  - 开发流程 / 跨代迁移 / A5 范式

- **`ascendc-doc-sync`**
  - 跨仓文档同步排查

- **`ascendc-hardware`**
  - 芯片规格索引与设计影响归纳
  - **原始数字真值只认 `AscendC_platform/*.ini`**

- **`ascendc-install`**
  - build.sh / 编译 / 部署 / 目录结构

- **`ascendc-operator-invocation`**
  - PyTorch / aclnn / GE 图模式调用链
- **`ascendc-aclgraph`**
  - 推理算子入 ACLGraph（Capture/Replay）：meta / tiling 更新接口 / 静态 kernel / SuperKernel

- **`ascendc-operators`**
  - 算子类范式 / 分核 / TilingKey / 流水模式

- **`ascendc-kernel-optimization`**（双轴）
  - 主轴 `techniques/`：跨算子优化技巧深析（38，硬件本质/跨算子呈现/shape 驱动/负优化）
  - 副轴 `ops/{cls}/`：每类 base 模板 + TilingKey 分支速查（10 类）
  - `neg-optimization/`：跨算子 debug 负优化 pattern（46）
  - 覆盖 ops-transformer_AI/ops-nn/omni-ops 共 127 算子，每条真实路径 trace（op_def→tiling→kernel→函数）

- **`ascendc-build-errors`**
  - 编译 / checker / 安装失效排查（EZ 报错码 / stale / 注册 / 符号）

- **`ascendc-golden-testing`**
  - golden 判据 / 输入构造 / 输出规范 / 可证伪设计

- **`aclnn-fuzz`**
  - 华为官方 aclnn fuzz 测试框架（xrunfk）使用与精度比对
  - 单标杆（checkResultNew 合成地板 10/2/2）+ 双标杆（auto_new_precision NPU-VS-GPU ratio）
  - `_calc_ratio(x,y)=x/max(y,small_value)`、`bm_cmp_std`、`out_dtype_cope`、三级判定 SUCCESS/WARNING/ERROR
  - 源：`../fuzz\CustomOP\aclnn_fuzz`

> 注：build-errors / golden-testing / kernel-optimization / aclnn-fuzz / debug-onboarding 为 procedural skill，均落地并回链到 agent（debug-onboarding 回链 `ascendc-opdebug-agent`）。

---

## 7. Memory 与 Skill 的边界

- **Skill**：稳定知识库，按功能组织
- **Memory**：项目 delta / 易变经验 / 验证结论
- 规格原始数字只认 `AscendC_platform/*.ini`
- 不要把稳定 repo 事实重复存进 memory

共享主记忆库当前以：
- `.claude/agent-memory/ascendc-architect/`
作为主库

verifier 可保留少量专属记忆，但共享知识优先写主库。

debug engagement 的 memory 分三层（与上述主库不冲突，边界如下）：

| 层 | 位置 | 用途 | 读写 |
|---|---|---|---|
| 共享项目 delta | `.claude/agent-memory/ascendc-architect/` | 跨 session、跨算子的项目事实/验证结论（本仓主库） | 各 agent 读写 |
| 单次 engagement 产物 | `projects/<op>/memory/progress/task<N>/` | 本轮 debug 的 state/证据/补丁/日志，engagement 结束即归档 | opdebug-agent 写，派发方跑门时读 |
| 策展 debug 知识库 | `.claude/skills/ascendc-debug-onboarding/build/knowledge/` | 跨算子可复用的失效模式 pattern/playbook/index（L0–L2） | debug 时只读；新 pattern 入库需用户授权，由维护者经 vendor/overlay 合入 |

tier 2 的发现要进 tier 1（共享主库），需是跨算子成立的经验；进 tier 3（策展知识库）需走 vendor→build 生成管线。两者都不得由 debug agent 当场写入。

---

## 8. 验证纪律

- compile success ≠ runtime correctness
- local golden pass ≠ semantics proven
- copied oracle ≠ trustworthy oracle
- absence of print ≠ path not executed
- 若当前证据只是 local / weak，必须直说
- 对 board-only / checker-only / package-selection-only 问题，不得用本地弱证据过度下结论
- debug engagement 的机械执行门（G1–G7，由 `debug_gate.py` 跑）与 `ascendc-verifier` 的证伪是**互补**关系：门管"流程合规"（必读读了没/搜索空间收窄了没/假设可证伪没），verifier 管"结论真假"（声称修好是否真修好）。门 block 不等于 verifier 通过，反之亦然

当任何层（architect / host / tiling / kernel / semantics research / opdebug）出现“已修好/可继续”的结论时，应考虑触发 **`ascendc-verifier`**。
