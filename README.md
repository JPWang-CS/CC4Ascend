# CC4Ascend

AscendC 算子开发技能与参考资料。路由规则见 `CLAUDE.md`。

## 用法

三种触发方式：

- **自然语言（默认）**：直接说目标，Claude 读 `CLAUDE.md` 路由规则自动派 agent。例："把 X 从 910B 迁到 950，先出方案" → architect；"QBMM 编译报 EZ0012" → host-engineer。
- **`@ascendc-<agent>`（强制）**：绕过自动路由，指定某 agent 主持。要硬保证进方案流程用 `@ascendc-architect`。
- **`/ascendc-<skill>`（查知识）**：直接调 skill 查知识，不进工作流。如 `/ascendc-hardware`、`/ascendc-api`。

路由判断顺序：用户意图 → 工作阶段 → 代码位置 → 关键词。自动路由是软约束（靠模型遵守 `CLAUDE.md`）。

## 工作流

非 trivial 工作（新算子、跨芯片迁移、跨仓、语义敏感、需 golden）默认走方案：architect 主持确认需求，按需拉 specialist，方案定稿后给改动点清单，按层实现，verifier 证伪收尾。

- host-engineer — 调用通路 / 注册 / 编译安装 / checker
- tiling-expert — TilingData / TilingKey / split / 预算
- kernel-expert — 执行层可行性 / 流水归因 / 优化 payoff（开发中诊断）
- kernel-semantics-researcher — 语义建模 / golden / 差异归因
- verifier — 证伪
- opdebug-agent — 既有算子真机失败定位（FAIL/TIMEOUT/精度错/契约错；先走 `ascendc-debug-onboarding` skill 探配置产机制文档，再派本 agent 进证据驱动闭环，派发方每轮跑 G1–G7 执行门）

歧义消解（debug 三岔 / kernel 四岔 / build 两岔）见 `CLAUDE.md` §5.0。

小改动（bugfix、编译诊断、单层执行）直接进入实现。

工作偏好：改码前先讨论；上板前先确认；小步迭代；ops-nn 先改先编再 ops-tensor；结论须真实路径 trace + 多例验证。

## 调用通路

每次 host 侧工作须显式判断覆盖哪些：PyTorch binding / aclnn eager / aclnn graph / GE graph。不支持的写 scope out。

## 知识库

- skill（17 个）：`.claude/skills/`，按功能组织，全局共享。procedural skill（落地回链 agent）：build-errors / golden-testing / kernel-optimization（双轴：techniques 跨算子技巧主轴 38 + ops 副轴 10 类 + neg-optimization 46）/ aclnn-fuzz / debug-onboarding（回链 opdebug-agent）
- 官网 API 索引：`refs/hiascend-api/`
- 硬件真值：`AscendC_platform/*.ini`
- 项目记忆（3 层，详见 `CLAUDE.md` §7）：共享主库 `.claude/agent-memory/ascendc-architect/`；debug engagement 单次产物 `projects/<op>/memory/progress/task<N>/`；策展 debug 知识 `.claude/skills/ascendc-debug-onboarding/build/knowledge/`

## 验证纪律

compile success ≠ runtime correctness；local golden pass ≠ semantics proven；弱证据直说。详见 `CLAUDE.md` §8。

## 兄弟仓

`ops-transformer_AI` / `ops-nn` / `ops-tensor` / `op-plugin` 按需放在本仓的同级目录。


## 本地数据

业务项目放在 `projects/`，仅供本地使用。会话记忆、个人设置、原始采集和构建输出也不随仓库发布。示例路径指向使用者自行准备的本地资源。提交前请核对暂存清单和文档示例。
