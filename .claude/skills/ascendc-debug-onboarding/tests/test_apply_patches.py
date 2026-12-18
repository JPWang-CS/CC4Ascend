#!/usr/bin/env python3
"""变换逻辑的正反例。

这些文本变换最容易出的错是"删出残骸"——正则逐行删会留下没有上下文的
表头、断掉的句子、跳号的列表。每个删除类操作都要有一个"删干净"和一个
"不误伤"的例子。
"""

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import apply_patches as ap  # noqa: E402


class TestListItemDeletion(unittest.TestCase):
    DOC = """\
## 定位流程

1. 第一步。
2. 第二步。
3. 判断契约失败：
   - 条件甲；
   - 条件乙。
4. 纯契约失败处理。
5. 编译失败处理。
6. **检查 custom 命名链**（必做）：

   | 层级 | 要求 |
   |------|------|
   | 核函数 | `<op_name>_custom...` |
   | 调用方 | 不得改名 |

7. API 检索。
8. 只做最小改动。

## 必需 Hook
"""

    def test_block_removed_entirely(self):
        out, n = ap._delete_list_item(self.DOC, "检查 custom 命名链")
        self.assertEqual(n, 1)
        self.assertNotIn("custom 命名链", out)
        self.assertNotIn("<op_name>_custom", out)
        self.assertNotIn("| 层级 | 要求 |", out, "表格残骸没清掉")

    def test_neighbours_survive(self):
        out, _ = ap._delete_list_item(self.DOC, "检查 custom 命名链")
        self.assertIn("编译失败处理", out)
        self.assertIn("API 检索", out)
        self.assertIn("## 必需 Hook", out)

    def test_nested_content_of_other_items_survives(self):
        out, _ = ap._delete_list_item(self.DOC, "检查 custom 命名链")
        self.assertIn("条件甲", out, "别的列表项的缩进内容被误删")

    def test_renumbered_contiguously(self):
        out, _ = ap._delete_list_item(self.DOC, "检查 custom 命名链")
        nums = [int(l.split(".")[0]) for l in out.splitlines()
                if l[:1].isdigit() and "." in l[:3]]
        self.assertEqual(nums, list(range(1, len(nums) + 1)),
                         f"编号不连续: {nums}")

    def test_no_match_is_noop(self):
        out, n = ap._delete_list_item(self.DOC, "不存在的关键词")
        self.assertEqual(n, 0)
        self.assertEqual(out, self.DOC)


class TestTableRowDeletion(unittest.TestCase):
    TABLE = """\
| Signals | class | strategy | Notes |
| --- | --- | --- | --- |
| 编译错误 | `compile_build` | `compile_build_debug` | 禁止 DumpTensor。 |
| 正确性 PASS 仅性能失败 | `performance_out_of_scope` | `stop_and_report` | **不触发 `design_infeasible`**：该改上游设计。 |
| 静态冲突一次即证伪 | **`design_infeasible`** | **`escalate_design`** | 仅在 design.md 时适用。 |
| 无失败来源 | `unknown` | `stop_and_report` | 不改代码。 |
"""
    PAT = r"\|\s*\*{0,2}`design_infeasible`\*{0,2}\s*\|"

    def test_only_classification_row_removed(self):
        out, n = ap._delete_table_rows(self.TABLE, self.PAT)
        self.assertEqual(n, 1)
        self.assertNotIn("静态冲突一次即证伪", out)

    def test_row_merely_mentioning_it_survives(self):
        """反例：备注里提到 design_infeasible 的行不该被连坐删除。

        这是真实踩过的坑：子串匹配把 17 行删成了 15 行。
        """
        out, _ = ap._delete_table_rows(self.TABLE, self.PAT)
        self.assertIn("performance_out_of_scope", out,
                      "备注提及即被误删——匹配范围过宽")

    def test_other_rows_intact(self):
        out, _ = ap._delete_table_rows(self.TABLE, self.PAT)
        self.assertIn("compile_build", out)
        self.assertIn("`unknown`", out)
        self.assertIn("| --- |", out, "分隔行被误删")

    def test_non_table_line_not_touched(self):
        text = "正文里提到 `design_infeasible` 这个分类。\n" + self.TABLE
        out, _ = ap._delete_table_rows(text, self.PAT)
        self.assertIn("正文里提到", out)


class TestSectionReplacement(unittest.TestCase):
    DOC = """\
## 前一节

内容甲。

## `design_infeasible` 的反滥用护栏（强制）

旧内容乙。
更多旧内容。

### 子节也该被替换掉

内容丙。

## 后一节

内容丁。
"""

    def test_section_replaced(self):
        out, n = ap._replace_section(self.DOC, "反滥用护栏", "## 新护栏\n\n新内容。\n")
        self.assertEqual(n, 1)
        self.assertIn("新护栏", out)
        self.assertNotIn("旧内容乙", out)

    def test_subsection_swallowed(self):
        out, _ = ap._replace_section(self.DOC, "反滥用护栏", "## 新护栏\n")
        self.assertNotIn("子节也该被替换掉", out, "更深层级的子节应一并替换")

    def test_neighbour_sections_survive(self):
        out, _ = ap._replace_section(self.DOC, "反滥用护栏", "## 新护栏\n")
        self.assertIn("内容甲", out)
        self.assertIn("## 后一节", out)
        self.assertIn("内容丁", out)

    def test_no_match_is_noop(self):
        out, n = ap._replace_section(self.DOC, "不存在", "x")
        self.assertEqual(n, 0)
        self.assertEqual(out, self.DOC)


class TestRules(unittest.TestCase):
    def test_shallow_variabilization(self):
        text = "写入 `current_task/debug_state.json` 和 current_task/subagent_chain.log"
        out, n = ap._apply_rules(text, ap.SHALLOW)
        self.assertIn("${TASK_ROOT}/debug_state.json", out)
        self.assertIn("${TASK_ROOT}/subagent_chain.log", out)
        self.assertNotIn("current_task", out)

    def test_knowledge_inbox_renamed(self):
        text = "追加到 current_task/knowledge_inbox/ascendc.jsonl"
        out, _ = ap._apply_rules(text, ap.SHALLOW)
        self.assertIn("${TASK_ROOT}/validation_events.jsonl", out)

    def test_deep_interface_layer_mapping(self):
        text = "只允许修改 `current_task/model_new_ascendc.py` 中的入口契约"
        out, _ = ap._apply_rules(text, ap.DEEP)
        self.assertIn("INTERFACE_LAYER", out)
        self.assertIn("§4b", out)

    def test_validate_command_parameterized(self):
        text = "<SKILL_DIR>/scripts/evaluate_ascendc.sh current_task all"
        out, _ = ap._apply_rules(text, ap.DEEP)
        self.assertIn("${VALIDATE_all}", out)

    def test_bare_command_form_also_matched(self):
        """症状描述里的裸命令形式（无 <SKILL_DIR>/ 前缀）也要覆盖。"""
        text = "执行 `scripts/evaluate_ascendc.sh current_task basic` 长时间无输出"
        out, _ = ap._apply_rules(text, ap.BARE_NAMES)
        self.assertNotIn("evaluate_ascendc.sh", out)

    def test_custom_chain_vocabulary_replaced(self):
        text = "pybind import 失败、custom symbol mismatch"
        out, _ = ap._apply_rules(text, ap.CUSTOM_CHAIN)
        self.assertNotIn("pybind import 失败", out)
        self.assertNotIn("custom symbol mismatch", out)

    def test_rules_are_idempotent(self):
        """重跑变换不该二次改写——上游同步时会反复执行。"""
        text = "写入 `current_task/debug_state.json`，跑 <SKILL_DIR>/scripts/evaluate_ascendc.sh current_task all"
        once, _ = ap._apply_rules(text, ap.SHALLOW)
        once, _ = ap._apply_rules(once, ap.DEEP)
        twice, _ = ap._apply_rules(once, ap.SHALLOW)
        twice, _ = ap._apply_rules(twice, ap.DEEP)
        self.assertEqual(once, twice, "变换不幂等，重复同步会累积破坏")


class TestScope(unittest.TestCase):
    def test_archive_prefixes_are_excluded_from_transform(self):
        self.assertIn("knowledge/reports/", ap.ARCHIVE_PREFIXES)
        self.assertIn("knowledge/events/", ap.ARCHIVE_PREFIXES)

    def test_adapters_excluded_from_verification(self):
        """adapter 是放场景绑定的地方，出现 CV 术语是设计使然，不是残留。"""
        self.assertIn("debug/adapters/", ap.VERIFY_EXCLUDE)

    def test_patterns_not_in_verify_scope(self):
        """pattern 含历史验证记录，改写等于伪造。不纳入路径耦合校验。"""
        self.assertNotIn("knowledge/patterns/", ap.VERIFY_SCOPE)

    def test_instruction_dirs_in_verify_scope(self):
        for d in ("agents/", "debug/", "knowledge/playbooks/", "knowledge/index/"):
            self.assertIn(d, ap.VERIFY_SCOPE, f"{d} 是给指令的，必须受检")


class TestPathRootParameterization(unittest.TestCase):
    """P1：references/cv_fusion/ 前缀必须剥掉。

    build 的布局是 debug/ 与 knowledge/ 直接在根下，没有 references/ 这层。
    不剥掉，agent 读 knowledge-routing.md 会拿到一份指向不存在路径的必读清单。
    """

    def test_prefix_stripped(self):
        text = "读取 `references/cv_fusion/debug/failure-classifier.md`"
        out, _ = ap._apply_rules(text, ap.DEEP)
        self.assertIn("`debug/failure-classifier.md`", out)
        self.assertNotIn("references/cv_fusion", out)

    def test_skill_dir_prefixed_form_also_stripped(self):
        text = "`<SKILL_DIR>/references/cv_fusion/knowledge/index/ascendc_index.md`"
        out, _ = ap._apply_rules(text, ap.DEEP)
        self.assertIn("`knowledge/index/ascendc_index.md`", out)

    def test_result_matches_debug_gate_required_reads(self):
        """剥完的形式必须与 debug_gate.REQUIRED_READS 一致，否则门对不上。"""
        import sys as _s
        _s.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
        import debug_gate as dg
        text = "references/cv_fusion/knowledge/playbooks/ascendc.md"
        out, _ = ap._apply_rules(text, ap.DEEP)
        self.assertIn(out.strip(), dg.REQUIRED_READS)

    def test_nonexistent_cv_reference_dirs_annotated(self):
        text = "读取 `references/benchmark/PRECISION_SPEC.md`"
        out, _ = ap._apply_rules(text, ap.DEEP)
        self.assertNotIn("PRECISION_SPEC", out)
        self.assertIn("TEST_SCRIPT", out)


class TestKernelRootRule(unittest.TestCase):
    """P4：不带尾斜杠的 current_task/kernel 不能掉进兜底规则。"""

    def test_bare_kernel_goes_to_editable_roots(self):
        text = "do not read current_task/kernel before classification"
        out, _ = ap._apply_rules(text, ap.DEEP)
        self.assertIn("${EDITABLE_ROOTS}", out)
        self.assertNotIn("${TASK_ROOT}/kernel", out)

    def test_slashed_form_still_works(self):
        text = "只修改 current_task/kernel/ 下的文件"
        out, _ = ap._apply_rules(text, ap.DEEP)
        self.assertIn("${EDITABLE_ROOTS}/", out)

    def test_other_current_task_paths_unaffected(self):
        """不该误伤：产物路径仍应指向 TASK_ROOT。"""
        text = "写入 current_task/debug_state.json"
        out, _ = ap._apply_rules(text, ap.SHALLOW)
        self.assertIn("${TASK_ROOT}/debug_state.json", out)


class TestChainLogIdentity(unittest.TestCase):
    """P3：chain log 的 SUBAGENT/STAGE 是执行门 G1 的输入。"""

    def test_subagent_name_replaced(self):
        text = "[SUBAGENT:cv-fusion-debug-agent] [STAGE:阶段三]"
        out, _ = ap._apply_rules(text, ap.CHAIN_LOG)
        self.assertIn("SUBAGENT:ascendc-opdebug-agent", out)
        self.assertIn("STAGE:debug", out)

    def test_precision_debugger_own_phases_not_touched(self):
        """反例：precision-debugger 有自己的「阶段一/阶段二」流程分段，
        与 CV 工作流的阶段无关，裸匹配会把章节标题改坏。"""
        text = "## 阶段二：DumpTensor 升级定位\n## 阶段一：轻量检查"
        out, _ = ap._apply_rules(text, ap.CHAIN_LOG)
        self.assertEqual(out, text, "误伤了精度调试自身的阶段划分")

    def test_stage_only_replaced_with_prefix(self):
        self.assertIn("STAGE:", [p for p, _ in ap.CHAIN_LOG if "阶段三" in p][0],
                      "STAGE:阶段三 必须带前缀匹配，不能裸匹配「阶段三」")


class TestParagraphBlockDeletion(unittest.TestCase):
    DOC = """\
## 必需 Hook

正常用法说明。

```bash
echo "A" >> log
```

**若本策略在阶段二（`cv-fusion-ascendc-agent` 内部）使用**，将 SUBAGENT 改为…：

```bash
echo "B" >> log
```

## 下一节
"""

    def test_paragraph_and_its_block_both_removed(self):
        out, n = ap._delete_paragraph_with_block(self.DOC, "若本策略在阶段二")
        self.assertEqual(n, 1)
        self.assertNotIn("若本策略在阶段二", out)
        self.assertNotIn('echo "B"', out, "只删段落会留下一个没有说明的 echo")

    def test_preceding_block_survives(self):
        out, _ = ap._delete_paragraph_with_block(self.DOC, "若本策略在阶段二")
        self.assertIn('echo "A"', out)
        self.assertIn("正常用法说明", out)
        self.assertIn("## 下一节", out)

    def test_paragraph_without_following_block(self):
        doc = "前文。\n\n如果在 X 的阶段二内部使用，替换为对应值。\n\n后文。\n"
        out, n = ap._delete_paragraph_with_block(doc, "的阶段二内部使用")
        self.assertEqual(n, 1)
        self.assertIn("前文", out)
        self.assertIn("后文", out)

    def test_no_match_is_noop(self):
        out, n = ap._delete_paragraph_with_block(self.DOC, "不存在")
        self.assertEqual(n, 0)
        self.assertEqual(out, self.DOC)


class TestIndexClusterDeletion(unittest.TestCase):
    """P2：剔除 cluster 时必须同时删掉索引章节，否则留下悬空链接。"""

    INDEX = """\
## execution / timeout_hang / crosscore_collective

Candidate patterns:

- **AC-001** `knowledge/patterns/ascendc/a.md`

## design_reference / flash_attention_pipeline

Candidate patterns:

- **REF-FA** `knowledge/patterns/ascendc/flash_attention_pipeline_ascendc.md`

## precision / data_copy_alignment

Candidate patterns:

- **AC-002** `knowledge/patterns/ascendc/b.md`
"""

    def test_excluded_cluster_section_removed(self):
        out, n = ap._delete_index_clusters(self.INDEX, ("flash_attention_pipeline",))
        self.assertEqual(n, 1)
        self.assertNotIn("flash_attention", out)
        self.assertNotIn("REF-FA", out, "章节删了但悬空条目还在")

    def test_other_clusters_survive(self):
        out, _ = ap._delete_index_clusters(self.INDEX, ("flash_attention_pipeline",))
        self.assertIn("crosscore_collective", out)
        self.assertIn("data_copy_alignment", out)
        self.assertIn("AC-002", out)

    def test_cluster_count_drops_by_exactly_the_excluded(self):
        before = self.INDEX.count("\n## ")
        out, _ = ap._delete_index_clusters(self.INDEX, ("flash_attention_pipeline",))
        self.assertEqual(out.count("\n## "), before - 1)


class TestToleranceSourceSemantics(unittest.TestCase):
    """P5：语义错误，比路径错更严重。

    机制文档合同明确规定验收口径不进机制文档（golden 不在实现里而在需求里），
    通用规则 proto.yaml → ${MECHANISM_DOC} §2 在这里把口径指错了地方。
    """

    def test_tolerance_points_to_test_script_not_mechanism_doc(self):
        build = ap.BUILD
        if not build.exists():
            self.skipTest("build/ 未生成")
        text = (build / "debug/precision-debugger.md").read_text(encoding="utf-8")
        red_line = [l for l in text.splitlines() if "反作弊红线" not in l
                    and "误差落在" in l]
        self.assertTrue(red_line, "找不到反作弊红线那句")
        self.assertIn("TEST_SCRIPT", red_line[0])
        self.assertNotIn("MECHANISM_DOC", red_line[0],
                         "容差来源指向了机制文档——与 mechanism-doc-contract:43 冲突")

    def test_contract_still_forbids_acceptance_criteria_in_mechanism_doc(self):
        """守卫另一半：合同本身不能被悄悄改掉来迁就上面那条。"""
        c = (ap.HERE / "references" / "mechanism-doc-contract.md").read_text(
            encoding="utf-8")
        self.assertIn("验收口径与 golden 合同不进本文档", c)


class TestLinkIntegrity(unittest.TestCase):
    """新增的结构性检查——不靠关键词黑名单，抓"引用与实存不一致"这个性质。"""

    def _mk(self, d: Path):
        (d / "debug").mkdir(parents=True)
        (d / "debug" / "cases" / "timeout").mkdir(parents=True)
        (d / "knowledge").mkdir()
        (d / "debug" / "real.md").write_text("x", encoding="utf-8")
        (d / "debug" / "cases" / "timeout" / "c.md").write_text("x", encoding="utf-8")

    def test_dangling_link_detected(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            self._mk(d)
            f = d / "debug" / "doc.md"
            f.write_text("见 `knowledge/patterns/gone.md`", encoding="utf-8")
            bad = ap._check_link_integrity(d, [f])
            self.assertEqual(len(bad), 1)
            self.assertIn("gone.md", bad[0])

    def test_existing_link_passes(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            self._mk(d)
            f = d / "debug" / "doc.md"
            f.write_text("见 `debug/real.md`", encoding="utf-8")
            self.assertEqual(ap._check_link_integrity(d, [f]), [])

    def test_file_relative_link_passes(self):
        """不该误伤：markdown 相对链接是相对**文件所在目录**的。

        execution-debugger.md 写 `cases/timeout/x.md` 指的是 debug/cases/...，
        只按 build 根解析会误报成死链。
        """
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            self._mk(d)
            f = d / "debug" / "doc.md"
            f.write_text("参考案例：本包 `cases/timeout/c.md`", encoding="utf-8")
            self.assertEqual(ap._check_link_integrity(d, [f]), [],
                             "文件相对路径被误判为死链")

    def test_placeholder_path_skipped(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            self._mk(d)
            f = d / "debug" / "doc.md"
            f.write_text("写入 `${TASK_ROOT}/debug_state.json`", encoding="utf-8")
            self.assertEqual(ap._check_link_integrity(d, [f]), [])

    def test_operator_repo_path_not_treated_as_build_link(self):
        """不该误伤：算子仓库的路径不是 build 内链接。"""
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            self._mk(d)
            f = d / "debug" / "doc.md"
            f.write_text("证据 ops-tensor/include/blaze/k.h:412", encoding="utf-8")
            self.assertEqual(ap._check_link_integrity(d, [f]), [])


class TestVerifyCoverage(unittest.TestCase):
    """上一轮 verify() 报 clean 而实际有 5 类问题——因为它查的 4 个 pattern
    恰好都没命中。这组测试守卫"检查项不被悄悄删掉"。"""

    REQUIRED_CHECKS = ("current_task", "op_custom_chain", "cv_only_files",
                       "cv_scripts", "cv_path_root", "chain_log_identity",
                       "wrong_kernel_root", "orphan_parenthetical")

    def test_all_checks_present(self):
        import inspect
        src = inspect.getsource(ap.verify)
        for c in self.REQUIRED_CHECKS:
            self.assertIn(f'"{c}"', src, f"检查项 {c} 不见了")

    def test_link_integrity_is_run(self):
        import inspect
        self.assertIn("_check_link_integrity", inspect.getsource(ap.verify))

    def test_archives_excluded_from_link_check(self):
        import inspect
        src = inspect.getsource(ap.verify)
        self.assertIn("ARCHIVE_PREFIXES", src,
                      "L3 归档应排除在链接检查外——它们指向上游历史环境")


class TestBuiltOutput(unittest.TestCase):
    """对已生成的 build/ 做结构断言。build/ 必须先跑过 apply_patches.py。"""

    @classmethod
    def setUpClass(cls):
        cls.build = ap.BUILD
        if not cls.build.exists():
            ap.build()

    def test_verify_is_clean(self):
        v = ap.verify(self.build)
        self.assertTrue(v["clean"], v.get("leftovers"))

    def test_new_agent_present_old_removed(self):
        self.assertTrue((self.build / "agents/ascendc-opdebug-agent.md").exists())
        self.assertFalse((self.build / "agents/cv-fusion-debug-agent.md").exists())

    def test_both_adapters_present(self):
        self.assertTrue((self.build / "debug/adapters/existing-operator.md").exists())
        self.assertTrue((self.build / "debug/adapters/cv-fusion.md").exists())

    def test_core_strategy_docs_intact(self):
        for f in ("execution-debugger.md", "precision-debugger.md",
                  "dump-tensor-workflow.md", "knowledge-routing.md",
                  "failure-classifier.md", "debug-state-schema.md"):
            self.assertTrue((self.build / "debug" / f).exists(), f)

    def test_methodology_content_preserved(self):
        """核心方法论必须原样在场——迁移的承诺是"改两端不动中间"。"""
        ex = (self.build / "debug/execution-debugger.md").read_text(encoding="utf-8")
        for keyword in ("CrossCoreSetFlag", "coreIdx_", "FetchEventID",
                        "循环边界与活跃核早退", "TQue 平衡"):
            self.assertIn(keyword, ex, f"execution-debugger 丢了 {keyword}")

        pr = (self.build / "debug/precision-debugger.md").read_text(encoding="utf-8")
        for keyword in ("反作弊红线", "轻量静态检查清单", "data_copy_alignment"):
            self.assertIn(keyword, pr, f"precision-debugger 丢了 {keyword}")

    def test_generalized_guard_present(self):
        fc = (self.build / "debug/failure-classifier.md").read_text(encoding="utf-8")
        self.assertIn("失败签名不稳定", fc, "泛化护栏没保留下来")

    def test_excluded_cv_cluster_absent(self):
        self.assertFalse(
            (self.build / "knowledge/patterns/ascendc/"
                          "flash_attention_pipeline_ascendc.md").exists())

    def test_archives_kept_verbatim(self):
        """L3 归档必须与 vendor 逐字一致——改历史记录等于篡改档案。"""
        import filecmp
        vend = ap.VENDOR / "knowledge/reports"
        built = self.build / "knowledge/reports"
        if not vend.exists():
            self.skipTest("无 reports 目录")
        for f in vend.glob("*.md"):
            self.assertTrue(filecmp.cmp(f, built / f.name, shallow=False),
                            f"归档被改动: {f.name}")


class TestGeneratedMarker(unittest.TestCase):
    """SB-008：build/ 每次 rmtree 全量重建，手改静默丢失，却没有任何标记提示。"""

    def test_marker_prepended_to_plain_markdown(self):
        out = ap._mark_generated("# 标题\n\n正文\n")
        self.assertTrue(out.startswith("<!--"))
        self.assertIn("# 标题", out)

    def test_frontmatter_stays_at_top(self):
        """标记插到 `---` 之前会让 YAML 解析失败——agent 定义靠 frontmatter 被识别。"""
        src = "---\nname: x\nmode: subagent\n---\n\n# 正文\n"
        out = ap._mark_generated(src)
        self.assertTrue(out.startswith("---\nname: x"),
                        "frontmatter 必须仍在文件最前面")
        self.assertIn(ap.GENERATED_MARKER, out)
        self.assertLess(out.index("---\n"), out.index("<!--"))

    def test_idempotent(self):
        """重复重建不该叠加标记。"""
        once = ap._mark_generated("# t\n")
        self.assertEqual(once, ap._mark_generated(once))

    def test_every_generated_markdown_is_marked(self):
        """归档件除外——它们按 ARCHIVE_PREFIXES 逐字保留，由 build/README.md 兜底。"""
        build = Path(__file__).resolve().parent.parent / "build"
        if not build.exists():
            self.skipTest("build/ 尚未生成")
        unmarked = [
            p.relative_to(build).as_posix()
            for p in build.rglob("*.md")
            if ap.GENERATED_MARKER not in p.read_text(encoding="utf-8")
        ]
        leaked = [u for u in unmarked if not u.startswith(ap.ARCHIVE_PREFIXES)]
        self.assertEqual([], leaked, f"这些生成物没有勿改标记: {leaked[:5]}")

    def test_build_readme_covers_the_archive_gap(self):
        build = Path(__file__).resolve().parent.parent / "build"
        if not build.exists():
            self.skipTest("build/ 尚未生成")
        readme = build / "README.md"
        self.assertTrue(readme.exists(), "build/ 缺目录级说明，归档件就没人兜底了")
        text = readme.read_text(encoding="utf-8")
        for where in ("vendor/", "patches/overlay/", "EXACT"):
            self.assertIn(where, text, f"README 没说清 {where} 这条改动去向")


if __name__ == "__main__":
    unittest.main(verbosity=2)
