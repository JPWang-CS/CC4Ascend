#!/usr/bin/env python3
"""vendor/ → build/：把上游 debug 包适配成算子侧可用的形态。

设计原则是"改两端不动中间"：核心方法论一行不改，只换输入契约、
可编辑范围、验证契约。所以这里的变换分三档：

  A 浅耦合（51 处）  纯机械变量化 current_task/ → ${TASK_ROOT}/
  B 深耦合（43 处）  逐条映射到算子侧对应物
  C 判断项           failure-classifier 3 行 + compile-build-debugger 2 节
                     + <op>_custom 命名链整条删除

上游会持续迭代。本脚本可重跑：拉新的 vendor/ 后重新执行即可，
冲突会在校验阶段报出来。这样"上游更新怎么接入"就不需要人肉 merge。
"""

from __future__ import annotations

import json
import re
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence


HERE = Path(__file__).resolve().parent.parent
VENDOR = HERE / "vendor" / "cv-debug-pkg"
BUILD = HERE / "build"
ANCHOR = HERE / "vendor" / "UPSTREAM.json"


# ---------------------------------------------------------------- A 浅耦合

# debug 自身的产物，与 CV 生成流程无关，只是恰好落在 current_task/ 下
SHALLOW = [
    (r"current_task/subagent_chain\.log", "${TASK_ROOT}/subagent_chain.log"),
    (r"current_task/debug_state\.json", "${TASK_ROOT}/debug_state.json"),
    (r"current_task/knowledge_inbox/ascendc\.jsonl",
     "${TASK_ROOT}/validation_events.jsonl"),
    (r"current_task/knowledge_inbox/", "${TASK_ROOT}/"),
    (r"current_task/ascendc_debug_trace\.md", "${TASK_ROOT}/ascendc_debug_trace.md"),
    (r"current_task/timeout_context\.md", "${TASK_ROOT}/timeout_context.md"),
    (r"current_task/artifacts/", "${TASK_ROOT}/artifacts/"),
    (r"current_task/debug_case\.csv", "${TASK_ROOT}/debug_case.csv"),
]

# ---------------------------------------------------------------- B 深耦合

# CV 生成流程独有的产物 → 算子侧对应物
DEEP = [
    # Python/pybind 调用契约层 → aclnn / PTA 接口层（对应机制文档 §4b）
    (r"`?current_task/model_new_ascendc\.py`?",
     "`${INTERFACE_LAYER}`（aclnn / PTA 调用契约层，见机制文档 §4b）"),
    (r"`?current_task/model_new_tilelang\.py`?", "（不适用：无 TileLang 中间产物）"),
    # 参考语义 → 机制文档 + 冻结测试脚本
    (r"`?current_task/proto\.yaml`?", "`${MECHANISM_DOC}` §2 五分钟摘要"),
    (r"`?current_task/model\.py`?", "`${TEST_SCRIPT}`（只读，已冻结）"),
    # case 集合
    (r"`?current_task/basic_case\.csv`?", "`${BUG_CASES}`（③ 提供的 bug case 清单）"),
    (r"`?current_task/general_case\.csv`?", "`${FULL_CASES}`（golden.py 的全量 case 集合）"),
    # 可编辑范围
    (r"`?current_task/kernel/pybind11\.cpp`?", "（不适用：无 pybind 扩展）"),
    (r"`?current_task/kernel/CMakeLists\.txt`?", "`${BUILD_SCRIPT}`"),
    (r"`?current_task/kernel/example_kernel\.h`?", "`${EDITABLE_ROOTS}` 下的 kernel 头文件"),
    (r"current_task/kernel/", "${EDITABLE_ROOTS}/"),
    # 不带尾斜杠的形式。必须紧跟带斜杠那条、且在兜底规则之前——
    # 否则会被兜底的 `current_task/` 吃掉，变成 `${TASK_ROOT}/kernel`，
    # 而新布局下 kernel 源码在 EDITABLE_ROOTS 下，TASK_ROOT 是产物目录。
    (r"current_task/kernel\b", "${EDITABLE_ROOTS}"),
    (r"`?current_task/design/tile_level/`?", "`${MECHANISM_DOC}` §8b/§9b"),
    (r"`?current_task/design/desc_deviation\.md`?", "（不适用：无设计合同）"),
    (r"current_task/design/", "${MECHANISM_DOC} 相关章节"),
    # 验证命令
    (r"<SKILL_DIR>/scripts/evaluate_ascendc\.sh\s+current_task\s+(\w+)",
     r"${VALIDATE_\1}"),
    (r"python\s+<SKILL_DIR>/utils/run_accuracy\.py\s+current_task[^\n`]*",
     "${VALIDATE_PRECHECK}"),
    (r"<SKILL_DIR>/scripts/evaluate_\w+\.sh", "${VALIDATE_CMD}"),
    (r"<SKILL_DIR>/utils/\w+\.py", "${VALIDATE_CMD}"),
    # 兜底：剩余的 current_task 一律指向 TASK_ROOT
    (r"current_task/", "${TASK_ROOT}/"),
    (r"`current_task`", "`${TASK_ROOT}`"),

    # ---- 路径根参数化 ----
    #
    # 上游文档里的资料路径形如 `references/cv_fusion/debug/failure-classifier.md`，
    # 而 build/ 的布局是 debug/ 与 knowledge/ 直接位于根下——没有 references/ 这层。
    # 不剥掉这个前缀，agent 读 knowledge-routing.md 会拿到一份指向不存在路径的
    # 必读清单，而它本身就是 7 个 Required Reads 之一。
    #
    # 目标形式与 scripts/debug_gate.py 的 REQUIRED_READS 一致（相对 build 根）。
    (r"(?:<SKILL_DIR>/)?references/cv_fusion/", ""),

    # CV 专有的参考目录在 build 下不存在，改为显式标注而不是留下死链
    (r"`?(?:<SKILL_DIR>/)?references/dsl-to-ascendc/[\w./-]+`?",
     "（不适用：无 TileLang 转译参考）"),
    (r"`?(?:<SKILL_DIR>/)?references/benchmark/PRECISION_SPEC\.md`?",
     "`${TEST_SCRIPT}` 的精度验证函数"),
    (r"`?ACCURACY_VERDICT\.md`?", "`${TEST_SCRIPT}` 的判定口径"),

    # 上游 pattern 里引用的 trace 文档在上游自己那儿也不存在（本来就是死链）。
    # 不删掉引用——那会丢失"曾有这份 trace"这个信息；改为显式标注不可用，
    # 既保留记录又不留一个指向虚空的指针。
    (r"`?agents/docs/[\w./-]+\.md`?", "（该 trace 文档未随本包提供）"),
]

# ---------------------------------------------------------------- skill 名重映射
#
# 上游 CV 流水线引用的通用 skill 名在 CC4Ascend 不存在；本包迁入 CC4Ascend 后，
# agent 会按这些名字调用 Skill 工具并失败。把有等价物的映射到 CC4Ascend 既有 skill：
#   ascendc-dev-knowledge（API 文档检索）→ ascendc-api（DataCopy/SetFlag/MatMul 签名）
#   ascendc-sync（同步 API 语义）        → ascendc-api（SetFlag/WaitFlag 同步文档）
#
# ascendc-sync 用否定前瞻 (?![\w-])，避免误伤 ascendc-sync-incore-debug /
# ascendc-sync-incore-tracker——那两个是 opt-in 外部工具的「参见」链接，CC4Ascend
# 无对应，保留原名（它们出现在 pattern 的 related 区，不是主动加载指令）。
# ascendc-debug-memcheck / ascendc-fault-injection / ascendc-coredump-disassemble
# 同理：opt-in heavy evidence，文档已限定「仅用户明确允许时调用」，不映射。
SKILL_NAME_REMAP = [
    (r"ascendc-dev-knowledge", "ascendc-api"),
    (r"ascendc-sync(?![\w-])", "ascendc-api"),
    # 上面两条把原本并列的两个上游 skill 名都映成 ascendc-api 后，
    # knowledge-routing.md 的「X 和 Y 仍是独立通用 skill」会退化成同义反复，
    # 收成单数。
    (r"`ascendc-api` 和 `ascendc-api`", "`ascendc-api`"),
]

# ---------------------------------------------------------------- 去日期化
#
# 融进 CC4Ascend 作通用 skill，剥离源项目带日期的元数据。reports/events 整类
# 归档（源项目特定算子的历史 debug 记录）已从 vendor 删除——pattern 里指向它们
# 的 provenance bullet 现在悬空，清掉。pattern 头部的"创建时间/最近更新"是文件
# mtime 元数据，通用 skill 不需要；Source 行尾的日期同理。
# schema/contract 里的 ISO8601 是格式示例（debug_session_id/frozen_at），保留。
DEDATE = [
    # pattern 头部创建/更新日期行（可选 bullet；吃整行，含"（命中N次）"类尾注）
    (r"(?m)^[ \t]*[-*]?[ \t]*创建时间：20\d{2}-\d{1,2}-\d{1,2}[^\n]*\r?\n", ""),
    (r"(?m)^[ \t]*[-*]?[ \t]*最近更新：20\d{2}-\d{1,2}-\d{1,2}[^\n]*\r?\n", ""),
    # Source 行尾的 ", YYYY-MM-DD"
    (r"(?m)(Source:[^\n]*?),\s*20\d{2}-\d{1,2}-\d{1,2}", r"\1"),
    # 指向已删 reports 归档的独立 provenance bullet（整行删，含一行多 report）
    (r"(?m)^[ \t]*[-*][ \t]+`?knowledge/reports/[\w./-]+\.md`?[^\n]*\r?\n", ""),
    # 内联引用（"详见 `knowledge/reports/X.md`（候选3）"等）：中和成非链接文本，
    # 避免 link_integrity 把它当 build 内断链。独立 bullet 已被上一条整行删，
    # 这里只处理残留在句中的。
    (r"`?knowledge/reports/[\w./-]+\.md`?", "已归档的 curation 记录"),
    (r"`?knowledge/events/[\w./-]+\.jsonl`?", "已归档的 events 记录"),
]

# ---------------------------------------------------------------- chain log

# chain log 的 SUBAGENT 名与 STAGE 必须与新 agent 一致——
# 它是执行门 G1 的输入（debug_gate.gate_g1_real_reads 解析它），
# 名字对不上，门就形同虚设。
#
# 只替换 `STAGE:阶段二` 这种**带前缀**的形式，不要裸匹配「阶段二」——
# precision-debugger.md 有自己的「## 阶段一：轻量检查 / ## 阶段二：DumpTensor
# 升级定位」，那是精度调试自身的流程分段，与 CV 工作流的阶段二无关。
# 裸匹配会把它的章节标题一起改掉。
CHAIN_LOG = [
    (r"STAGE:阶段三", "STAGE:debug"),
    (r"STAGE:阶段二", "STAGE:debug"),
    # agent 名可以裸替换：这个字符串只在指代上游 agent 时出现
    (r"cv-fusion-debug-agent", "ascendc-opdebug-agent"),
    (r"cv-fusion-ascendc-agent", "ascendc-opdebug-agent"),
]

# 「若本策略在阶段二（cv-fusion-ascendc-agent 内部）使用……」这类段落
# 是 CV 生成流程特有的（阶段二是它的 AscendC 转译阶段），既有算子场景没有
# 对应物。整段删——含紧随其后的代码块，否则会留下一个没有说明的 echo 命令。
PARAGRAPH_BLOCK_DELETIONS = [
    "若本策略在阶段二",
    "的阶段二内部使用",   # failure-classifier 里的单行变体，其后无代码块
]

# ---------------------------------------------------------------- C 判断项

# 整段删除：以标题定位，删到下一个同级或更高级标题
SECTION_DELETIONS: list[tuple[str, str]] = []

# 整块删除有序列表的一项（含其下缩进内容，如表格）。
#
# 必须整块删——用正则逐行删会留下结构破碎的残骸（表头还在、说明句没了），
# 那比不删更糟：agent 会读到一张没有上下文的表。
LIST_ITEM_DELETIONS = [
    ("compile-build-debugger.md", "检查 custom 命名链"),
]

# 删除 markdown 表格行。
#
# 用**正则匹配分类列**，不是整行子串匹配——子串匹配会连坐：
# `performance_out_of_scope` 那行备注里写着「不触发 design_infeasible」，
# 按子串匹配会把它一起删掉（17 行删成 15 行）。
TABLE_ROW_DELETIONS = [
    # 只删分类列本身是 design_infeasible 的那一行
    ("failure-classifier.md", r"\|\s*\*{0,2}`design_infeasible`\*{0,2}\s*\|"),
]

# 整节替换：把 `design_infeasible` 的反滥用护栏换成泛化版本。
# 该分类本身删掉了（既有算子无 design.md 设计合同），但其中一条护栏
# 「签名不一致 ⇒ 一律判为实现 bug」对任何 debug 都成立，是防瞎猜的好门，
# 泛化保留。整节替换而非逐行删——避免残骸。
SECTION_REPLACEMENTS = [
    ("failure-classifier.md", "反滥用护栏", """\
## 失败签名稳定性护栏（强制）

上游 `design_infeasible` 分类在既有算子场景不适用（无 design.md 设计合同），
但其反滥用护栏中有一条对任何 debug 都成立，泛化保留：

> **签名不一致 ⇒ 一律判为实现 bug。** 动态失败的 error class 或位置**每次都不同**时，
> 说明是实现在试错，不是某个结论已经成立。

通用形式：**失败签名不稳定 ⇒ 别下结论，先稳定复现。**

- 判据由 `signal_extractor.signature_stable()` 机械执行：取「类别 + 错误码 +
  失败 case 集合」构成签名，不含具体数值（数值会抖动）。
- 与 P1 闸门「故障连续 3 次现象一致」是同一原则。
- 签名不稳定时**禁止**升级任何"已排除某类原因"的结论，按原 failure_class 继续
  收窄；先把复现条件确定下来，否则后面每一轮 debug 都是噪声。
- "我试了几次都不行"**不构成依据**。合格依据形如："该 API 在目标 SoC 上不存在"、
  "UB 需 197888 B > 上限 196352 B"——可复算、可被第三方验证。
"""),
]

# L3 归档：knowledge-routing.md:14「正常调试中不得读取，仅由知识库维护者使用」。
# 这些是历史任务的档案，改写等于篡改记录。既不变换也不校验。
ARCHIVE_PREFIXES = ("knowledge/reports/", "knowledge/events/")

# 精确替换（含 failure-classifier 的三行重绑定与 custom 命名链清理）
EXACT: list[tuple[str, str, str]] = [
    # ---- failure-classifier 行 1：contract 重绑定
    ("failure-classifier.md",
     "`MODEL_CONTRACT_ERROR`、缺少 `nn.Module`、`ModelNew`/`Model` 入口错误、precheck contract 失败",
     "aclnn / PTA 调用契约错：参数顺序不符、shape/dtype 不匹配、算子原型不一致"
     "（对应机制文档 §4b 接口层）"),
    # ---- failure-classifier 行 5：baseline divergence 换触发条件，保留"禁止改 kernel"
    ("failure-classifier.md",
     "`[ACCURACY_VERDICT] PASS_WITH_WARNING`，且证据满足 Custom-vs-CPU FAIL、Native-vs-CPU FAIL、Custom-vs-Native PASS",
     "失败全部落在算子侧声明的已知 FAIL 清单内（fp16 溢出成 inf、"
     "bf16 超脚本阈值但未超 2^-7 等数值边界），或算子侧声明该 case golden 存疑"),
    # ---- precision-debugger：精度口径的来源
    #
    # 通用规则 `proto.yaml → ${MECHANISM_DOC} §2` 在别处对，在这里把口径指错了：
    # references/mechanism-doc-contract.md:43 明确规定「验收口径与 golden 合同
    # 不进本文档——机制文档是从实现反推的，golden 不在实现里而在需求里」。
    # 正确来源是算子侧 golden.py 的验证函数（契约的 ${TEST_SCRIPT}）。
    ("precision-debugger.md",
     "若失败用例误差落在 `current_task/proto.yaml` 精度规格容差内",
     "若失败用例误差落在 `${TEST_SCRIPT}` 验证函数声明的容差内"),
    ("precision-debugger.md",
     "投入定位前必做：读取 `references/benchmark/PRECISION_SPEC.md` 与 "
     "`ACCURACY_VERDICT.md`，对照 `current_task/proto.yaml` 手动验算一次，",
     "投入定位前必做：读取 `${TEST_SCRIPT}` 的验证函数，弄清它的阈值、比较方式与"
     "per-dtype 规则，手动验算一次，"),

    # ---- precision-debugger（SB-002）：只读 §2 不够，按失败形态路由到具体章节
    #
    # 通用规则 `proto.yaml → ${MECHANISM_DOC} §2` 在这里只给出了摘要一节，
    # 而机制文档真正有答案的是 §6 图2 / §7.4 / §9 / §11。实证：agent 因此在
    # 重新推导 §7.4 与 §11 里现成的结论，且推导结果没有原文档的行号锚点。
    ("precision-debugger.md",
     "3. 读取 `current_task/proto.yaml`——精度规格、threshold_rule、容差。",
     "3. 读取 `${MECHANISM_DOC}`，**按失败形态路由到具体章节**，不要只读 §2 就走：\n"
     "\n"
     "   | 失败形态 | 至少读 |\n"
     "   |---|---|\n"
     "   | 一律 | §2 五分钟摘要（精度规格、threshold_rule、容差） |\n"
     "   | 布局 / stride / workspace handoff | §6 图2（tile 级数据流边表，带行号）、"
     "§7.4（写侧/读侧/申请侧公式）、§9（存储层级）、§11（泛化规格与兼容矩阵） |\n"
     "   | 同步 / 时序 / 槽位复用 | §6 图3（AIC/AIV 同步时序）、§10（同步协议） |\n"
     "   | 尾块 / 对齐 / padding | §8b（核内切分）、§11（三者边界语义对照） |\n"
     "\n"
     "   **只读 §2 是不够的**：已实证 agent 因此在重新推导 §7.4 / §11 里现成的结论。\n"
     "   反过来，被未关闭 Q 阻塞的章节（见 `debug_state.json.blocked_sections`）与标了\n"
     "   `[未确认]` 的条目**只能当线索，不能当依据**——那些结论没经过复验。"),

    # ---- precision-debugger（SB-004）：插桩前必须先有选点位规则
    #
    # 选点位在 dump-tensor-workflow.md，API 怎么写在 dumptensor-api.md，
    # 两者不能互相替代。实证时间线：插桩 hook 20:57 触发，workflow 文档 21:01
    # 才被读——晚 4 分钟，且是被外部审计要求才回头补读的。
    ("precision-debugger.md",
     "**DumpTensor API 参考本包 `dumptensor-api.md`。** 关键用法摘要：",
     "**插桩前必须先读 `dump-tensor-workflow.md` 的对应拓扑章节**（见下方「拓扑路由」）。"
     "它是**选点位**的规则；`dumptensor-api.md` 只讲 API 怎么写，两者不能互相替代。"
     "门 G1 会在出现 DumpTensor 类 `evidence_action` 的那一轮校验这一条。\n"
     "\n"
     "缺了它会丢掉：生产端(desc 300)与消费端(desc 400)成对看、最小样本先 "
     "`bx=0,t=0,tile=0`、类型 C 先画 staged CV graph 再按 producer/consumer 边选点。\n"
     "\n"
     "**DumpTensor API 参考本包 `dumptensor-api.md`。** 关键用法摘要："),

    # ---- dumptensor-api（SB-004）：防"读了一份就以为读全了"
    ("dumptensor-api.md",
     "# DumpTensor API Reference\n",
     "# DumpTensor API Reference\n"
     "\n"
     "> **本文只讲 API 怎么写。选点位看 `dump-tensor-workflow.md`。**\n"
     ">\n"
     "> 只读本文会漏掉：生产端(desc 300)与消费端(desc 400)成对看、最小样本先\n"
     "> `bx=0, t=0, tile=0`、类型 C 先画 staged CV graph 再按 producer/consumer 边选点。\n"
     "> 已实证有 agent 读完本文就直接插桩，点位选择没有任何方法论依据。\n"
     "> 门 G1 会在出现 DumpTensor 类 `evidence_action` 的那一轮校验 workflow 文档是否读过。\n"),

    # ---- debug-state-schema（SB-005 / SB-002）：收窄字段与算子知识指针
    ("debug-state-schema.md",
     '  "evidence_action": "Insert DumpTensor desc=300 at Cube output and '
     'desc=400 at Vector input for general[7].",',
     '  "evidence_action": "Insert DumpTensor desc=300 at Cube output and '
     'desc=400 at Vector input for general[7].",\n'
     '  "search_space_before": "整条 C→V 链路",\n'
     '  "search_space_after": "Cube 输出到 Vector 读入之间的 workspace handoff",'),
    ("debug-state-schema.md",
     "## Top-Level Object",
     "## 收窄字段（G7）\n"
     "\n"
     "`iterations[]` 必填 `search_space_before` / `search_space_after`，自由文本，"
     "回答的是**这一轮排除了什么**。\n"
     "\n"
     "`iteration_count` 数的是「跑了几轮」，九个资源计数字段数的是「烧了多少远端资源」，"
     "`_has_evidence_action` 数的是「这轮有没有做证据动作」——**三者都不回答「范围有没有变小」**。"
     "于是「每轮都插桩但候选集合一样大」「点位随机游走」「把猜想包装成我插个探针看看」"
     "全部合规通过。\n"
     "\n"
     "判据故意宽松：与上一轮不同即算收窄，连续 `G7_MAX_SAME_SCOPE_ROUNDS`（默认 3）轮"
     "不变才阻断。价值不在判得准，在**逼着每轮显式回答「我排除了什么」**——"
     "这个动作本身就能挡住大部分原地打转。\n"
     "\n"
     "字段缺失只记 WARN 不阻断（历史 state 没有它，不能因此把人拦死）。\n"
     "\n"
     "## 顶层的算子知识指针（G1）\n"
     "\n"
     "`mechanism_doc` 与 `adapter_doc` 两个顶层键指向**算子知识面**的必读文档，"
     "G1 会校验它们真的被读过。\n"
     "\n"
     "七个 `REQUIRED_READS` 全是方法论文档、零项算子知识——已实证 agent 读全七份、"
     "门判通过，却从未打开机制文档，在重新推导预分析里已有答案的东西。路径不硬编码在"
     "门里，因为每个算子一份；门只校验「state 里声明了就必须读到」，没声明就不强求。\n"
     "\n"
     "## Top-Level Object"),

    # ---- compile-build-debugger：整行替换，避免留下「（若存在）」这类
    #      失去主语的括号补语
    ("compile-build-debugger.md",
     "- `current_task/kernel/CMakeLists.txt`（若存在）",
     "- `${BUILD_SCRIPT}`"),
    ("compile-build-debugger.md",
     "- `current_task/kernel/pybind11.cpp`（若存在）",
     "- `${INTERFACE_LAYER}`（aclnn / PTA 调用契约层）"),
    ("compile-build-debugger.md",
     "- `references/dsl-to-ascendc/AscendCVerification.md`（当验证命令行为需要确认时）",
     "- `${MECHANISM_DOC}` §4b 接口层（当调用契约不明确时）"),

    # ---- compile-build-debugger：契约判据重绑定
    ("compile-build-debugger.md",
     "- 缺少直接继承 `torch.nn.Module` 的子类；\n"
     "   - 缺少 `ModelNew` 或 `Model` 类，或类名/继承不符合入口契约；\n"
     "   - `forward` 函数签名不匹配；\n"
     "   - 在 custom launch 前的输出张量构造不正确。",
     "- aclnn / PTA 入口参数顺序或个数不符；\n"
     "   - 输入 shape/dtype 与算子原型声明不一致；\n"
     "   - 输出张量构造（shape/dtype/format）不正确；\n"
     "   - tiling key 与 kernel 模板实例化不匹配。"),

    # ---- knowledge-routing：L3 行点明 reports/events 不随 CC4Ascend 分发
    # （EXACT 跑在 DEEP 之前，old 须匹配 vendor 原文 references/cv_fusion/ 前缀形态）
    ("knowledge-routing.md",
     "| L3 | `references/cv_fusion/knowledge/reports/` 和 `events/` | 审计/归档证据 | 正常调试中不得读取，仅由知识库维护者使用。 |",
     "| L3 | `knowledge/reports/` 和 `events/` | 审计/归档证据（源项目带日期归档，**本包不分发**） | 正常调试中不得读取 |"),
]

# `<op>_custom` 命名链是 0→1 生成独有。
#
# 只做**词汇级**替换；成块的命名链检查表由 LIST_ITEM_DELETIONS 整块删，
# 不在这里逐行删——逐行删会留残骸。
CUSTOM_CHAIN = [
    (r"custom symbol mismatch", "算子库符号缺失"),
    (r"custom symbol/import", "符号/加载"),
    (r"pybind 扩展 import 失败", "算子库加载失败"),
    (r"pybind import 失败", "算子库加载失败（如 ImportError: libhccl.so）"),
    (r"launch 符号名不匹配", "算子入口符号不匹配"),
    (r"`__global__`、host `_do` 入口、pybind 调用、Python 调用方之间 custom 命名链不一致",
     "kernel 入口符号、host 入口、aclnn/PTA 调用方之间的符号链不一致"),
]

# 裸文件名（不带 current_task/ 前缀）也要映射，否则会漏网
BARE_NAMES = [
    (r"`proto\.yaml`", "`${MECHANISM_DOC}` §2"),
    (r"`model\.py`", "`${TEST_SCRIPT}`"),
    (r"`model_new_ascendc\.py`", "`${INTERFACE_LAYER}`"),
    (r"基于 `\$\{MECHANISM_DOC\}` §2、case CSV、`\$\{TEST_SCRIPT\}` 语义",
     "基于 `${MECHANISM_DOC}` §2 摘要、case 清单与 `${TEST_SCRIPT}` 语义"),
    # 不带 <SKILL_DIR>/ 前缀的命令形式（出现在 pattern 的症状描述里）
    (r"(?:<SKILL_DIR>/)?scripts/evaluate_ascendc\.sh\s+current_task\s+(\w+)",
     r"${VALIDATE_\1}"),
    (r"(?:<SKILL_DIR>/)?scripts/evaluate_\w+\.sh", "${VALIDATE_CMD}"),
    (r"(?:本地 )?`run_accuracy\.py --precheck-only`", "`${VALIDATE_PRECHECK}`"),
    (r"(?:<SKILL_DIR>/)?utils/run_accuracy\.py[^\n`]*", "${VALIDATE_PRECHECK}"),
    (r"\brun_accuracy\.py\b", "${VALIDATE_PRECHECK}"),
    (r"\bbuild_ascendc\.py\b", "${BUILD_SCRIPT}"),
    (r"\"task\":\"rotate_quant\"", "\"task\":\"${OP_NAME}\""),
    (r"\"stage\":\"ascendc\"", "\"stage\":\"debug\""),
    (r"\[\"kernel/[^\"]*\"\]", "[\"${EDITABLE_ROOTS}/<file>\"]"),
]

# CV 特有、对算子侧不适用的知识 cluster
EXCLUDED_CLUSTERS = ("wrapper_pybind_stream", "flash_attention_pipeline")

# 被 overlay 整体取代的文件，不进 build/（vendor/ 仍保留原版作为上游参照）
REMOVALS = ("agents/cv-fusion-debug-agent.md",)


# ---------------------------------------------------------------- 变换

@dataclass
class FileChange:
    path: str
    shallow: int = 0
    deep: int = 0
    exact: int = 0
    custom: int = 0
    sections_removed: int = 0


def _apply_rules(text: str, rules: Sequence[tuple[str, str]]) -> tuple[str, int]:
    n = 0
    for pat, rep in rules:
        text, k = re.subn(pat, rep, text)
        n += k
    return text, n


def _delete_list_item(text: str, kw: str) -> tuple[str, int]:
    """删掉包含关键词的有序列表项，连同它下面的缩进块（表格/代码块）。

    终止条件：遇到下一个同级列表项（行首非空白 + 数字 + `.`）或
    一个 markdown 标题。整块删，不留残骸。
    """
    lines = text.splitlines(keepends=True)
    out: list[str] = []
    i = 0
    removed = 0
    item_re = re.compile(r"^\s*\d+\.\s")
    while i < len(lines):
        if item_re.match(lines[i]) and kw in lines[i]:
            i += 1
            while i < len(lines):
                ln = lines[i]
                if item_re.match(ln) and not ln.startswith((" ", "\t")):
                    break
                if re.match(r"^#{1,6}\s", ln):
                    break
                i += 1
            removed += 1
            # 收掉因删除产生的连续空行
            while out and out[-1].strip() == "" and i < len(lines) and lines[i].strip() == "":
                i += 1
            continue
        out.append(lines[i])
        i += 1
    text = "".join(out)
    return (_renumber_lists(text) if removed else text), removed


def _renumber_lists(text: str) -> str:
    """删除列表项后重排编号。留着 `5. → 7.` 的跳号会让读者以为漏了内容。"""
    lines = text.splitlines(keepends=True)
    out: list[str] = []
    counter = 0
    item_re = re.compile(r"^(\d+)\.(\s)")
    for ln in lines:
        m = item_re.match(ln)
        if m:
            counter += 1
            out.append(f"{counter}.{m.group(2)}{ln[m.end():]}")
        else:
            # 空行不打断列表；其它顶格内容视为列表结束
            if ln.strip() and not ln.startswith((" ", "\t")):
                counter = 0
            out.append(ln)
    return "".join(out)


def _delete_paragraph_with_block(text: str, kw: str) -> tuple[str, int]:
    """删除含关键词的段落，连同紧随其后的第一个围栏代码块。

    只删段落会留下一个没有说明的 echo 命令；只删代码块会留下一句悬空的
    "将上行中的 X 改为 Y"。两者必须一起走。
    """
    lines = text.splitlines(keepends=True)
    out: list[str] = []
    i = 0
    removed = 0
    while i < len(lines):
        if kw in lines[i]:
            # 吃掉本段（到空行为止）
            while i < len(lines) and lines[i].strip():
                i += 1
            while i < len(lines) and not lines[i].strip():
                i += 1
            # 吃掉紧随的围栏代码块（如果有）
            if i < len(lines) and lines[i].lstrip().startswith("```"):
                i += 1
                while i < len(lines) and not lines[i].lstrip().startswith("```"):
                    i += 1
                if i < len(lines):
                    i += 1
            while i < len(lines) and not lines[i].strip():
                i += 1
            removed += 1
            continue
        out.append(lines[i])
        i += 1
    return "".join(out), removed


def _delete_index_clusters(text: str, clusters: Sequence[str]) -> tuple[str, int]:
    """从知识索引里删掉被剔除 cluster 的整个章节。

    `EXCLUDED_CLUSTERS` 原来只按文件名子串删 pattern 文件，删不掉索引里
    对应的 `## cluster` 章节——结果 cluster 数没变，而章节里的
    `**REF-FA** knowledge/patterns/.../xxx.md` 指向了已被删除的文件，
    成了悬空链接。匹配粒度必须对到章节这一层。
    """
    n = 0
    for c in clusters:
        text, k = _delete_section(text, c)
        n += k
    return text, n


def _delete_table_rows(text: str, pattern: str) -> tuple[str, int]:
    """删除**分类列**命中正则的 markdown 表格行。

    刻意不用子串匹配：别的行的备注里可能提到这个分类名，
    子串匹配会把它们一起删掉。
    """
    rx = re.compile(pattern)
    out: list[str] = []
    removed = 0
    for ln in text.splitlines(keepends=True):
        if ln.lstrip().startswith("|") and rx.search(ln):
            removed += 1
            continue
        out.append(ln)
    return "".join(out), removed


def _replace_section(text: str, heading_kw: str, new_body: str) -> tuple[str, int]:
    """整节替换：从命中标题起，到下一个同级或更高级标题止。"""
    lines = text.splitlines(keepends=True)
    out: list[str] = []
    i = 0
    n = 0
    while i < len(lines):
        m = re.match(r"^(#{1,6})\s*(.*)$", lines[i])
        if m and heading_kw in m.group(2):
            level = len(m.group(1))
            i += 1
            while i < len(lines):
                m2 = re.match(r"^(#{1,6})\s", lines[i])
                if m2 and len(m2.group(1)) <= level:
                    break
                i += 1
            out.append(new_body if new_body.endswith("\n") else new_body + "\n")
            n += 1
            continue
        out.append(lines[i])
        i += 1
    return "".join(out), n


def _delete_section(text: str, heading_kw: str) -> tuple[str, int]:
    """按标题关键词删除一整节（到下一个同级或更高级标题为止）。"""
    lines = text.splitlines(keepends=True)
    out: list[str] = []
    i = 0
    removed = 0
    while i < len(lines):
        m = re.match(r"^(#{1,6})\s*(.*)$", lines[i])
        if m and heading_kw in m.group(2):
            level = len(m.group(1))
            i += 1
            while i < len(lines):
                m2 = re.match(r"^(#{1,6})\s", lines[i])
                if m2 and len(m2.group(1)) <= level:
                    break
                i += 1
            removed += 1
            continue
        out.append(lines[i])
        i += 1
    return "".join(out), removed


def transform_file(path: Path, rel: str) -> tuple[str, FileChange]:
    text = path.read_text(encoding="utf-8")
    ch = FileChange(rel)

    for fname, kw in SECTION_DELETIONS:
        if path.name == fname:
            text, n = _delete_section(text, kw)
            ch.sections_removed += n

    for fname, kw in LIST_ITEM_DELETIONS:
        if path.name == fname:
            text, n = _delete_list_item(text, kw)
            ch.sections_removed += n

    for fname, kw in TABLE_ROW_DELETIONS:
        if path.name == fname:
            text, n = _delete_table_rows(text, kw)
            ch.sections_removed += n

    for fname, kw, body in SECTION_REPLACEMENTS:
        if path.name == fname:
            text, n = _replace_section(text, kw, body)
            ch.sections_removed += n

    for kw in PARAGRAPH_BLOCK_DELETIONS:
        if kw in text:
            text, n = _delete_paragraph_with_block(text, kw)
            ch.sections_removed += n

    if path.name == "ascendc_index.md":
        text, n = _delete_index_clusters(text, EXCLUDED_CLUSTERS)
        ch.sections_removed += n

    for fname, old, new in EXACT:
        if path.name == fname and old in text:
            text = text.replace(old, new)
            ch.exact += 1

    text, ch.custom = _apply_rules(text, CUSTOM_CHAIN)
    text, n = _apply_rules(text, CHAIN_LOG)
    ch.custom += n
    text, ch.shallow = _apply_rules(text, SHALLOW)
    text, ch.deep = _apply_rules(text, DEEP)
    text, n = _apply_rules(text, BARE_NAMES)
    ch.deep += n
    text, n = _apply_rules(text, SKILL_NAME_REMAP)
    ch.deep += n
    text, n = _apply_rules(text, DEDATE)
    ch.deep += n
    return text, ch


GENERATED_MARKER = (
    "<!-- 生成物：由 scripts/apply_patches.py 从 vendor/ + patches/overlay/ 重建。\n"
    "     直接改本文件会被下次重跑静默抹掉——build/ 每次都是 rmtree 后全量重建。\n"
    "     要改就改 vendor/ 原文、patches/overlay/ 整文件替换，"
    "或 apply_patches.py 的变换规则。 -->\n"
)


def _mark_generated(text: str) -> str:
    """给生成的 markdown 打上"勿手改"标记。

    没有这个标记就会发生的事（已实证）：有人直接编辑 `build/` 下的文档，
    改动在下一次 `apply_patches.py` 时被 `shutil.rmtree` 连同整个目录一起抹掉，
    **全程无任何警告**。同一工程里 `gen_harness_config.py` 生成的文件早就带了
    「本文件由 … 生成，不要手改」，这套变换的 111 个产物却一个都没有。

    frontmatter 必须留在文件最前面——标记插到 `---` 之前会让 YAML 解析失败，
    而 agent 定义文件正是靠 frontmatter 被 harness 识别的。
    """
    if GENERATED_MARKER in text:
        return text
    if text.startswith("---\n"):
        end = text.find("\n---\n", 3)
        if end != -1:
            cut = end + len("\n---\n")
            return text[:cut] + "\n" + GENERATED_MARKER + text[cut:]
    return GENERATED_MARKER + text


def build(vendor: Path = VENDOR, out: Path = BUILD,
          overlay: Path | None = None) -> dict:
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    changes: list[FileChange] = []
    excluded: list[str] = []
    archived: list[str] = []

    for src in sorted(vendor.rglob("*")):
        if src.is_dir():
            continue
        rel = src.relative_to(vendor).as_posix()
        dst = out / rel
        dst.parent.mkdir(parents=True, exist_ok=True)

        if any(c in rel for c in EXCLUDED_CLUSTERS) or rel in REMOVALS:
            excluded.append(rel)
            continue

        # L3 归档：原样保留。改历史记录等于篡改档案。
        if rel.startswith(ARCHIVE_PREFIXES):
            shutil.copy2(src, dst)
            archived.append(rel)
            continue

        if src.suffix.lower() not in (".md", ".jsonl", ".json", ".txt"):
            shutil.copy2(src, dst)
            continue

        text, ch = transform_file(src, rel)
        if src.suffix.lower() == ".md":
            text = _mark_generated(text)
        dst.write_text(text, encoding="utf-8")
        if any([ch.shallow, ch.deep, ch.exact, ch.custom, ch.sections_removed]):
            changes.append(ch)

    # 目录级说明：`knowledge/reports/` 与 `knowledge/events/` 按 ARCHIVE_PREFIXES
    # 逐字保留（改历史记录等于篡改档案），拿不到逐文件标记。但它们同样是重建产物，
    # 在 build/ 下编辑同样会被抹掉——所以补一份目录级的说明覆盖全目录。
    (out / "README.md").write_text(
        "# build/ 是生成物，不要在这里改任何东西\n"
        "\n" + GENERATED_MARKER + "\n"
        "本目录每次由 `scripts/apply_patches.py` **`rmtree` 后全量重建**，"
        "手改一律静默丢失。\n"
        "\n"
        "改动该去哪：\n"
        "\n"
        "| 想改什么 | 改哪里 |\n"
        "|---|---|\n"
        "| 上游原文的措辞/结构 | `vendor/cv-debug-pkg/` 对应文件 |\n"
        "| 某个文件整个用途变了 | `patches/overlay/` 放同路径整文件 |\n"
        "| 定点插入/替换一段 | `apply_patches.py` 的 `EXACT` / `SECTION_REPLACEMENTS` |\n"
        "| 全局词汇替换 | `apply_patches.py` 的 `SHALLOW` / `DEEP` |\n"
        "\n"
        "`knowledge/reports/` 与 `knowledge/events/`（源项目带日期的算子历史归档）"
        "不随本包分发——CC4Ascend 只保留通用的 pattern/playbook/index。"
        "`ARCHIVE_PREFIXES` 仅作上游同步时的占位规则保留。\n"
        "\n"
        "改完跑 `python3 scripts/apply_patches.py` 重建并自检。\n",
        encoding="utf-8")

    # overlay：整文件替换。用于那些"整个用途都变了"的文件——
    # 对它们做正则变换是徒劳的，直接换掉更诚实。
    overlaid: list[str] = []
    ov = overlay or (HERE / "patches" / "overlay")
    if ov.exists():
        for src in sorted(ov.rglob("*")):
            if src.is_dir():
                continue
            rel = src.relative_to(ov).as_posix()
            dst = out / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            if src.suffix.lower() == ".md":
                # overlay 也是生成路径的一环：改 build/ 下的 overlay 产物同样会被抹掉
                dst.write_text(
                    _mark_generated(src.read_text(encoding="utf-8")),
                    encoding="utf-8")
            else:
                shutil.copy2(src, dst)
            overlaid.append(rel)

    return {
        "files_changed": len(changes),
        "excluded": excluded,
        "archived_untouched": len(archived),
        "overlaid": overlaid,
        "totals": {
            "shallow": sum(c.shallow for c in changes),
            "deep": sum(c.deep for c in changes),
            "exact": sum(c.exact for c in changes),
            "custom_chain": sum(c.custom for c in changes),
            "blocks_removed": sum(c.sections_removed for c in changes),
        },
        "per_file": [vars(c) for c in changes],
    }


# ---------------------------------------------------------------- 校验

# 校验范围：只查**给指令**的文件。
#
# 判据是"指令 vs 记录"：
#   - `debug/`、`agents/`、`playbooks/`、`index/`、`schema/` 告诉 agent 该做什么，
#     里面残留 CV 路径会让它去读不存在的文件 → 必须干净
#   - `knowledge/patterns/` 是案例，含"本模式在 causal_attention 的 current_task
#     上于 2026-05-12 验证通过"这类**历史记录**。改写等于伪造记录 → 不校验路径残留
#     （其中的**命令**引用仍会被变换，避免 agent 照着去执行）
#   - `knowledge/reports/`、`events/` 是 L3 归档，knowledge-routing.md:14 明令
#     正常调试中不得读取 → 既不变换也不校验
VERIFY_SCOPE = (
    "agents/", "debug/", "knowledge/playbooks/", "knowledge/index/",
    "knowledge/schema/",
)

# adapter 按定义就是**放场景绑定**的地方——CV 的 current_task、命名链、
# 三向比较 verdict 都该在 adapters/cv-fusion.md 里，那不是耦合残留，
# 而是耦合被成功隔离出来的证据。existing-operator.md 里的 CV 术语是
# "原来是什么 → 现在换成什么"的对照表，同理。
VERIFY_EXCLUDE = ("debug/adapters/",)


# 指向 build 树内部的相对路径。只认这几个前缀——限定范围才能低误报：
# 算子仓库的路径（ops-tensor/...）和 ${VAR}/... 都不该被当成 build 内链接。
_BUILD_LINK_RE = re.compile(
    r"(?<![\w${/-])((?:debug|knowledge|agents|cases)/[\w./-]+\.(?:md|jsonl|json))")


def _check_link_integrity(out: Path, files: list[Path]) -> list[str]:
    """结构性检查：build 内文档引用的每个 build 内路径都必须能解析到。

    这是唯一一条**不靠关键词黑名单**的检查，所以它能抓住我还没想到的同类
    问题——悬空的 pattern 链接、被删除的 cluster 引用、指向不存在参考目录
    的必读清单，都是同一种失效：**文档说去读某个东西，而那个东西不在**。

    黑名单只能抓已知的；这条抓的是"引用与实存不一致"这个性质本身。
    """
    bad: list[str] = []
    for f in files:
        for i, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            for m in _BUILD_LINK_RE.finditer(line):
                target = m.group(1)
                if "${" in target or "<" in target:
                    continue
                # 两种解析都试：按 build 根，以及按文件自身所在目录。
                # 后者才是 markdown 相对链接的语义——execution-debugger.md
                # 里写的 `cases/timeout/xxx.md` 指的是 debug/cases/...，
                # 只按根解析会把它误报成死链。
                if (out / target).exists() or (f.parent / target).exists():
                    continue
                bad.append(f"{f.relative_to(out)}:{i} → {target}")
    return bad


def verify(out: Path = BUILD) -> dict:
    """迁移后自检：agent 会读到的文件里不该再有生成流程的残留耦合。

    检查分两类：
      - **黑名单**：已知的耦合形态，逐个列出
      - **结构性**：引用与实存是否一致（`link_integrity`）

    只有黑名单是不够的——上一轮 `verify()` 报 clean 而实际有 5 类问题，
    正是因为它查的 4 个 pattern 恰好都没命中。结构性检查不依赖"我想到了
    什么"，所以能兜住没想到的。
    """
    leftovers: dict[str, list[str]] = {}
    patterns = {
        "current_task": r"current_task",
        "op_custom_chain": r"<op_name>_custom|不得移除 `custom`|custom 命名链",
        "cv_only_files": r"model_new_tilelang\.py|proto\.yaml|basic_case\.csv|"
                         r"general_case\.csv|model_new_ascendc\.py",
        "cv_scripts": r"evaluate_ascendc\.sh|run_accuracy\.py|build_ascendc\.py",
        # 上游资料目录，在 build 布局下不存在
        "cv_path_root": r"references/cv_fusion/|references/benchmark/|"
                        r"references/dsl-to-ascendc/",
        # chain log 的 SUBAGENT/STAGE 必须与新 agent 一致，否则门 G1 失效。
        # 注意只匹配 `STAGE:阶段X` 这种带前缀的形式——precision-debugger 有
        # 自己的「## 阶段一 / ## 阶段二」流程分段，与 CV 工作流无关。
        "chain_log_identity": r"cv-fusion-debug-agent|cv-fusion-ascendc-agent|"
                              r"STAGE:阶段",
        # 新布局下 kernel 源码在 EDITABLE_ROOTS，TASK_ROOT 是产物目录
        "wrong_kernel_root": r"\$\{TASK_ROOT\}/kernel",
        # 替换后失去主语的括号补语
        "orphan_parenthetical": r"）（若存在）|^\s*-\s*（不适用[^）]*）\s*（",
    }
    files = [f for f in sorted(out.rglob("*.md"))
             if f.relative_to(out).as_posix().startswith(VERIFY_SCOPE)
             and not f.relative_to(out).as_posix().startswith(VERIFY_EXCLUDE)]
    for name, pat in patterns.items():
        hits = []
        for f in files:
            for i, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
                if re.search(pat, line):
                    hits.append(f"{f.relative_to(out)}:{i}")
        if hits:
            leftovers[name] = hits

    # 链接完整性覆盖到 patterns（L2，debug 时会读），但**不含 L3 归档**——
    # reports/ 与 events/ 我们既不变换也不校验，它们里面的链接指向上游的
    # 历史环境，在本包里本来就解析不到，报出来只是噪声。
    all_md = [f for f in sorted(out.rglob("*.md"))
              if not f.relative_to(out).as_posix().startswith(
                  VERIFY_EXCLUDE + ARCHIVE_PREFIXES)]
    broken = _check_link_integrity(out, all_md)
    if broken:
        leftovers["link_integrity"] = broken

    return {"clean": not leftovers, "scanned": len(files),
            "link_scanned": len(all_md), "leftovers": leftovers}


# ---------------------------------------------------------------- CLI

def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="vendor → build 适配变换")
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args(argv)

    if args.verify_only:
        print(json.dumps(verify(), ensure_ascii=False, indent=2))
        return 0 if verify()["clean"] else 1

    report = build()
    report["verify"] = verify()
    report.pop("per_file", None)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["verify"]["clean"] else 2


if __name__ == "__main__":
    sys.exit(main())
