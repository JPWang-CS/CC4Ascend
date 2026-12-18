#!/usr/bin/env python3
"""执行门的正反例。

每道门都要有一个"该拦住"和一个"不该误伤"的例子——
误伤比漏放更致命：门一旦频繁误报，人就会关掉它。
"""

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import debug_gate as dg  # noqa: E402


def all_required_reads(extra=()):
    """一个**合规** agent 读过的最小集合。

    2026-07-31 起含场景 adapter：入口流程第 4 步一直点名要用它确认 target
    contract，但它从不在任何清单里，于是可以被完全合规地跳过（SB-003 实证）。
    """
    return list(dg.REQUIRED_READS) + [dg.ADAPTER_DOCS[0]] + list(extra)


def chain_with(reads):
    lines = []
    for r in reads:
        lines.append(f"[2026-07-29T10:00:00+08:00] [CHECKPOINT] "
                     f"[SUBAGENT:debug] [STAGE:阶段三] [STEP:x] [READ_PRE:{r}] [STATUS:ok]")
    return "\n".join(lines)


GOOD_ITER = {
    "hypothesis": "尾部 AIC wait 没有对应的 AIV set，导致永久等待",
    "expected_observation": "去掉尾部 wait 后 507015 消失，RC 变为 0",
    "evidence_action": "在 ProcessSingleGroup 后插入早返回做二分",
    "files_changed_before_validation": ["ops-tensor/kernel_gmm_a4w4.h"],
}


class TestG1(unittest.TestCase):
    def test_missing_required_reads_blocks(self):
        rep = dg.GateReport()
        dg.gate_g1_real_reads(rep, chain_with([]), [])
        self.assertTrue(rep.blocked)
        self.assertTrue(any("Required Reads" in v.message for v in rep.violations))

    def test_all_required_reads_passes(self):
        rep = dg.GateReport()
        reads = all_required_reads()
        dg.gate_g1_real_reads(rep, chain_with(reads), reads)
        self.assertFalse(rep.blocked, [v.message for v in rep.violations])

    def test_fabricated_read_blocks(self):
        """反例：chain log 声称读了，transcript 里没有——假报。"""
        rep = dg.GateReport()
        reads = all_required_reads()
        claimed = reads + ["knowledge/patterns/ascendc/AC-028.md"]
        dg.gate_g1_real_reads(rep, chain_with(claimed), reads)
        self.assertTrue(rep.blocked)
        self.assertTrue(any("无对应读取" in v.message for v in rep.violations))

    def test_absolute_vs_relative_path_not_false_positive(self):
        """不该误伤：声称相对路径、实际绝对路径，是同一个文件。"""
        rep = dg.GateReport()
        claimed = list(dg.REQUIRED_READS) + [dg.ADAPTER_DOCS[0]]
        reads = [f"/opt/skill/build/{r}" for r in claimed]
        dg.gate_g1_real_reads(rep, chain_with(claimed), reads)
        self.assertFalse(rep.blocked, [v.message for v in rep.violations])

    # ---- SB-007：缩写不是假报 ----

    def test_abbreviated_path_warns_but_does_not_block(self):
        """不该误伤：文件名写短了 ≠ 假报。

        实证：agent 把 `evidence/E1_host_shape_narrowing.md` 写成 `evidence/E1`，
        门判假报并阻断，而文件确实读过——一次合规的收敛被误判成违规。
        """
        rep = dg.GateReport()
        reads = all_required_reads(
            ["/x/task1/evidence/E1_host_shape_narrowing.md"])
        claimed = all_required_reads(["evidence/E1"])
        dg.gate_g1_real_reads(rep, chain_with(claimed), reads)
        self.assertFalse(rep.blocked, [v.message for v in rep.violations])
        self.assertTrue(any("路径缩写" in v.message for v in rep.violations))
        self.assertTrue(any(v.severity == dg.WARN for v in rep.violations))

    def test_truly_fabricated_still_blocks_after_abbrev_fix(self):
        """放宽缩写不能顺带把真假报也放过：整条路径对不上仍须 BLOCK。"""
        rep = dg.GateReport()
        reads = all_required_reads()
        claimed = reads + ["knowledge/patterns/ascendc/AC-999.md"]
        dg.gate_g1_real_reads(rep, chain_with(claimed), reads)
        self.assertTrue(rep.blocked)
        self.assertTrue(any("无对应读取" in v.message for v in rep.violations))

    # ---- SB-003：场景 adapter ----

    def test_missing_adapter_doc_blocks(self):
        rep = dg.GateReport()
        reads = list(dg.REQUIRED_READS)
        dg.gate_g1_real_reads(rep, chain_with(reads), reads)
        self.assertTrue(rep.blocked)
        self.assertTrue(any("adapter" in v.message for v in rep.violations))

    def test_either_adapter_satisfies(self):
        """哪一份由 debug_target.json 的 adapter 字段决定，门不锁定具体哪份。"""
        for doc in dg.ADAPTER_DOCS:
            rep = dg.GateReport()
            reads = list(dg.REQUIRED_READS) + [doc]
            dg.gate_g1_real_reads(rep, chain_with(reads), reads)
            self.assertFalse(rep.blocked, f"{doc}: "
                             f"{[v.message for v in rep.violations]}")

    # ---- SB-002：算子知识面 ----

    def test_mechanism_doc_from_state_must_be_read(self):
        """七个 Required Reads 全是方法论，零项算子知识——机制文档能被合规跳过。"""
        rep = dg.GateReport()
        reads = all_required_reads()
        state = {"mechanism_doc": "projects/op/docs/op-mechanism.md"}
        dg.gate_g1_real_reads(rep, chain_with(reads), reads, state=state)
        self.assertTrue(rep.blocked)
        self.assertTrue(any("mechanism_doc" in v.message for v in rep.violations))

    def test_mechanism_doc_read_passes(self):
        rep = dg.GateReport()
        doc = "projects/op/docs/op-mechanism.md"
        reads = all_required_reads([f"/abs/{doc}"])
        state = {"mechanism_doc": doc}
        dg.gate_g1_real_reads(rep, chain_with(reads), reads, state=state)
        self.assertFalse(rep.blocked, [v.message for v in rep.violations])

    def test_absent_context_key_is_not_required(self):
        """state 没声明就不强求——门不替算子侧发明必读项。"""
        rep = dg.GateReport()
        reads = all_required_reads()
        dg.gate_g1_real_reads(rep, chain_with(reads), reads, state={})
        self.assertFalse(rep.blocked, [v.message for v in rep.violations])

    # ---- SB-004：插桩前必须有选点位规则 ----

    def test_dumptensor_without_workflow_doc_blocks(self):
        rep = dg.GateReport()
        reads = all_required_reads(["debug/dumptensor-api.md"])
        iters = [{"evidence_action": "在 ConvertNzTile 内插 DumpTensor desc=401/601"}]
        dg.gate_g1_real_reads(rep, chain_with(reads), reads, iterations=iters)
        self.assertTrue(rep.blocked)
        self.assertTrue(any("dump-tensor-workflow" in v.message
                            for v in rep.violations))

    def test_dumptensor_with_workflow_doc_passes(self):
        rep = dg.GateReport()
        reads = all_required_reads([dg.DUMPTENSOR_WORKFLOW_DOC])
        iters = [{"evidence_action": "插 DumpTensor desc=401"}]
        dg.gate_g1_real_reads(rep, chain_with(reads), reads, iterations=iters)
        self.assertFalse(rep.blocked, [v.message for v in rep.violations])

    def test_no_dumptensor_does_not_require_workflow_doc(self):
        """没插桩就不该罚——门只在真的用了 DumpTensor 的那轮触发。"""
        rep = dg.GateReport()
        reads = all_required_reads()
        iters = [{"evidence_action": "开 INFO 日志读 OP_LOGI 的 int8Weight"}]
        dg.gate_g1_real_reads(rep, chain_with(reads), reads, iterations=iters)
        self.assertFalse(rep.blocked, [v.message for v in rep.violations])

    def test_strategy_doc_must_be_read(self):
        rep = dg.GateReport()
        reads = all_required_reads()
        dg.gate_g1_real_reads(rep, chain_with(reads), reads, strategy="execution_debug")
        self.assertTrue(rep.blocked)
        self.assertTrue(any("策略文档" in v.message for v in rep.violations))

    def test_strategy_doc_read_passes(self):
        rep = dg.GateReport()
        reads = all_required_reads(["debug/execution-debugger.md"])
        dg.gate_g1_real_reads(rep, chain_with(reads), reads, strategy="execution_debug")
        self.assertFalse(rep.blocked, [v.message for v in rep.violations])


class TestG2(unittest.TestCase):
    def test_good_hypothesis_passes(self):
        rep = dg.GateReport()
        dg.gate_g2_falsifiable(rep, GOOD_ITER)
        self.assertFalse(rep.blocked, [v.message for v in rep.violations])

    def test_empty_expected_observation_blocks(self):
        rep = dg.GateReport()
        dg.gate_g2_falsifiable(rep, {"hypothesis": "可能是同步问题",
                                     "expected_observation": ""})
        self.assertTrue(rep.blocked)

    def test_vague_expectation_blocks(self):
        """反例：'改完应该会好'——这是猜，不是假设。"""
        rep = dg.GateReport()
        dg.gate_g2_falsifiable(rep, {"hypothesis": "TPipe 重复构造",
                                     "expected_observation": "改完应该会好"})
        self.assertTrue(rep.blocked)
        self.assertTrue(any("空泛" in v.message for v in rep.violations))

    def test_unobservable_expectation_blocks(self):
        rep = dg.GateReport()
        dg.gate_g2_falsifiable(rep, {
            "hypothesis": "workspace 基址错",
            "expected_observation": "内存布局会更合理"})
        self.assertTrue(rep.blocked)

    def test_various_observable_forms_pass(self):
        for exp in [
            "507014 不再出现",
            "error_ratio 从 0.15 降到 0",
            "RC 变为 0",
            "desc=300 正确而 desc=400 仍是旧值",
            "日志中 stage7 打印出现，stage8 不出现",
            "该 case 由 FAIL 变为 PASS",
        ]:
            rep = dg.GateReport()
            dg.gate_g2_falsifiable(rep, {"hypothesis": "h", "expected_observation": exp})
            self.assertFalse(rep.blocked, f"{exp!r} 被误判为不可观测")


class TestG3(unittest.TestCase):
    def test_two_dry_rounds_block(self):
        iters = [
            {"evidence_action": "阅读 kernel_gmm_a4w4.h"},
            {"evidence_action": "继续阅读 host tiling"},
        ]
        rep = dg.GateReport()
        dg.gate_g3_evidence_action(rep, iters)
        self.assertTrue(rep.blocked)

    def test_evidence_action_resets_counter(self):
        iters = [
            {"evidence_action": "读代码"},
            {"evidence_action": "插入 DumpTensor desc=300"},
            {"evidence_action": "读代码"},
        ]
        rep = dg.GateReport()
        dg.gate_g3_evidence_action(rep, iters)
        self.assertFalse(rep.blocked, "证据动作后计数应清零")

    def test_bisection_counts_as_evidence(self):
        rep = dg.GateReport()
        dg.gate_g3_evidence_action(rep, [
            {"evidence_action": "在 SyncAll 前统一早返回做二分"},
            {"evidence_action": "在 SyncAll 后早返回"},
        ])
        self.assertFalse(rep.blocked, "早返回二分应算证据动作")

    def test_empty_action_counts_as_dry(self):
        rep = dg.GateReport()
        dg.gate_g3_evidence_action(rep, [{"evidence_action": ""}, {}])
        self.assertTrue(rep.blocked)


class TestG4(unittest.TestCase):
    def test_repeated_hypothesis_blocks(self):
        rep = dg.GateReport()
        dg.gate_g4_no_reuse(
            rep,
            {"hypothesis": "int4 preprocess 作用域不对"},
            ["int4 preprocess 作用域不对"])
        self.assertTrue(rep.blocked)

    def test_near_duplicate_blocks(self):
        rep = dg.GateReport()
        dg.gate_g4_no_reuse(
            rep,
            {"hypothesis": "int4 preprocess 的作用域不对，导致 scale 错位"},
            ["int4 preprocess 作用域不对，导致 scale 错位"])
        self.assertTrue(rep.blocked)

    def test_different_hypothesis_passes(self):
        rep = dg.GateReport()
        dg.gate_g4_no_reuse(
            rep,
            {"hypothesis": "尾部 AIC wait 没有对应的 set"},
            ["int4 preprocess 作用域不对"])
        self.assertFalse(rep.blocked)

    def test_dict_form_abandoned_supported(self):
        rep = dg.GateReport()
        dg.gate_g4_no_reuse(
            rep,
            {"hypothesis": "TPipe 重复构造导致 UB 生命周期错乱"},
            [{"hypothesis": "TPipe 重复构造导致 UB 生命周期错乱", "round": 3}])
        self.assertTrue(rep.blocked)

    def test_empty_abandoned_passes(self):
        rep = dg.GateReport()
        dg.gate_g4_no_reuse(rep, {"hypothesis": "x"}, [])
        self.assertFalse(rep.blocked)


class TestG5(unittest.TestCase):
    STATE = {"classification": {"strategy": "execution_debug",
                                "execution_subtype": "timeout_hang"}}

    def test_missing_timeout_context_blocks_code_change(self):
        with tempfile.TemporaryDirectory() as d:
            rep = dg.GateReport()
            dg.gate_g5_timeout_context(rep, self.STATE, d, GOOD_ITER)
            self.assertTrue(rep.blocked)

    def test_present_timeout_context_passes(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "timeout_context.md").write_text("卡在 kernel 阶段", encoding="utf-8")
            rep = dg.GateReport()
            dg.gate_g5_timeout_context(rep, self.STATE, d, GOOD_ITER)
            self.assertFalse(rep.blocked)

    def test_empty_timeout_context_blocks(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "timeout_context.md").write_text("   ", encoding="utf-8")
            rep = dg.GateReport()
            dg.gate_g5_timeout_context(rep, self.STATE, d, GOOD_ITER)
            self.assertTrue(rep.blocked)

    def test_no_code_change_no_block(self):
        """只做诊断没改代码时不该拦——门是拦"先改后查"，不是拦查。"""
        with tempfile.TemporaryDirectory() as d:
            rep = dg.GateReport()
            it = dict(GOOD_ITER, files_changed_before_validation=[])
            dg.gate_g5_timeout_context(rep, self.STATE, d, it)
            self.assertFalse(rep.blocked)

    def test_precision_strategy_not_affected(self):
        with tempfile.TemporaryDirectory() as d:
            rep = dg.GateReport()
            state = {"classification": {"strategy": "precision_debug",
                                        "execution_subtype": "none"}}
            dg.gate_g5_timeout_context(rep, state, d, GOOD_ITER)
            self.assertFalse(rep.blocked)


class TestG6(unittest.TestCase):
    REPORT = """
    ## 根因与直接证据
    证据与记录：
        evidence/iteration8_workspace_base_contract_evidence.md
        logs/iteration15_remove_final_wait_sync_bug.log
    最终合并 diff：
        patches/iteration18_final_verified.patch
    """

    def test_all_present_passes(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for sub, name in [
                ("evidence", "iteration8_workspace_base_contract_evidence.md"),
                ("logs", "iteration15_remove_final_wait_sync_bug.log"),
                ("patches", "iteration18_final_verified.patch"),
            ]:
                (root / sub).mkdir(parents=True, exist_ok=True)
                (root / sub / name).write_text("x", encoding="utf-8")
            rep = dg.GateReport()
            dg.gate_g6_reference_integrity(rep, self.REPORT, root)
            self.assertFalse(rep.blocked, [v.message for v in rep.violations])

    def test_jsonl_reference_not_truncated_to_json(self):
        """SB-009：`json|jsonl` 交替顺序把 .jsonl 截成 .json，再报"找不到"。

        `validation_events.jsonl` 是 skill 自己规定的必需产物，几乎每份报告都会
        引用它——顺序写反等于让 G6 在每次收尾时误报阻断。
        """
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "validation_events.jsonl").write_text("{}", encoding="utf-8")
            rep = dg.GateReport()
            dg.gate_g6_reference_integrity(
                rep, "产物：`validation_events.jsonl`（18 条）", root)
            self.assertFalse(rep.blocked, [v.evidence for v in rep.violations])

    def test_extra_root_resolves_project_docs(self):
        """报告引用工程内的方法论文档是正当的，它们只是不在 TASK_ROOT 下。"""
        with tempfile.TemporaryDirectory() as d:
            root, repo = Path(d) / "task1", Path(d) / "repo"
            (root).mkdir(parents=True)
            (repo / "skill_bugs").mkdir(parents=True)
            (repo / "skill_bugs" / "README.md").write_text("x", encoding="utf-8")
            text = "缺陷登记见 `skill_bugs/README.md`"

            rep = dg.GateReport()
            dg.gate_g6_reference_integrity(rep, text, root)
            self.assertTrue(rep.blocked, "没给 extra_roots 时应当仍然拦")

            rep2 = dg.GateReport()
            dg.gate_g6_reference_integrity(rep2, text, root, extra_roots=[repo])
            self.assertFalse(rep2.blocked, [v.evidence for v in rep2.violations])

    def test_extra_root_does_not_excuse_missing_remote_log(self):
        """extra_roots 是补解析根，不是放水：远端才有的日志照样拦。"""
        with tempfile.TemporaryDirectory() as d:
            root, repo = Path(d) / "task1", Path(d) / "repo"
            root.mkdir(parents=True)
            repo.mkdir(parents=True)
            rep = dg.GateReport()
            dg.gate_g6_reference_integrity(
                rep, "见 logs/iteration42_only_on_remote.log", root,
                extra_roots=[repo])
            self.assertTrue(rep.blocked)

    def test_missing_log_blocks(self):
        """这正是 GMMA4W4 已经发生过的：报告引用了只在远端 /tmp 的日志。"""
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "evidence").mkdir()
            (root / "evidence" / "iteration8_workspace_base_contract_evidence.md"
             ).write_text("x", encoding="utf-8")
            (root / "patches").mkdir()
            (root / "patches" / "iteration18_final_verified.patch"
             ).write_text("x", encoding="utf-8")
            rep = dg.GateReport()
            dg.gate_g6_reference_integrity(rep, self.REPORT, root)
            self.assertTrue(rep.blocked)
            self.assertIn("iteration15_remove_final_wait_sync_bug.log",
                          rep.violations[0].evidence)

    def test_report_without_refs_passes(self):
        with tempfile.TemporaryDirectory() as d:
            rep = dg.GateReport()
            dg.gate_g6_reference_integrity(rep, "没有引用任何文件。", d)
            self.assertFalse(rep.blocked)


class TestOrchestration(unittest.TestCase):
    def _state(self, **kw):
        base = {
            "classification": {"strategy": "execution_debug",
                               "execution_subtype": "runtime_error"},
            "iterations": [GOOD_ITER],
            "abandoned_hypotheses": [],
        }
        base.update(kw)
        return base

    def test_clean_round_passes(self):
        with tempfile.TemporaryDirectory() as d:
            reads = all_required_reads(["debug/execution-debugger.md"])
            rep = dg.run_gates(self._state(), chain_with(reads), reads, d)
            self.assertFalse(rep.blocked, [v.message for v in rep.violations])

    def test_guessing_round_is_blocked_by_multiple_gates(self):
        """一轮典型的"瞎猜"：没读文档、假设不可证伪、没做证据动作。"""
        with tempfile.TemporaryDirectory() as d:
            bad_iter = {"hypothesis": "可能是同步问题",
                        "expected_observation": "应该会好",
                        "evidence_action": "读了一遍 kernel"}
            rep = dg.run_gates(
                self._state(iterations=[bad_iter, bad_iter]), "", [], d)
            gates = {v.gate for v in rep.violations}
            self.assertTrue(rep.blocked)
            self.assertIn("G1", gates)
            self.assertIn("G2", gates)
            self.assertIn("G3", gates)

    def test_empty_iterations_does_not_crash(self):
        with tempfile.TemporaryDirectory() as d:
            reads = all_required_reads(["debug/execution-debugger.md"])
            rep = dg.run_gates(self._state(iterations=[]), chain_with(reads), reads, d)
            self.assertFalse(rep.blocked, [v.message for v in rep.violations])


class TestG7SearchNarrowing(unittest.TestCase):
    """SB-005：G3 只数"有没有做证据动作"，不问"范围有没有变小"。"""

    @staticmethod
    def _it(n, scope):
        return dict(GOOD_ITER, iteration=n, search_space_after=scope)

    def test_narrowing_passes(self):
        rep = dg.GateReport()
        dg.gate_g7_search_narrowing(rep, [
            self._it(1, "host + kernel 全链"),
            self._it(2, "kernel 侧 NZ weight 预处理/消费"),
            self._it(3, "ConvertNzTile 的源分形内维"),
        ])
        self.assertFalse(rep.blocked, [v.message for v in rep.violations])

    def test_stuck_scope_blocks(self):
        """每轮都插桩、每轮范围一样大——G3 全过，G7 该拦。"""
        rep = dg.GateReport()
        iters = [self._it(n, "kernel 侧某处") for n in (1, 2, 3)]
        dg.gate_g3_evidence_action(rep, iters)
        self.assertFalse(rep.blocked, "G3 本来就拦不住原地打转")
        dg.gate_g7_search_narrowing(rep, iters)
        self.assertTrue(rep.blocked)
        self.assertTrue(any(v.gate == "G7" for v in rep.violations))

    def test_reentering_same_scope_after_narrowing_is_not_a_streak(self):
        """回到旧范围不等于没进展；只有**连续**不变才算打转。"""
        rep = dg.GateReport()
        dg.gate_g7_search_narrowing(rep, [
            self._it(1, "A"), self._it(2, "B"), self._it(3, "A"), self._it(4, "B"),
        ])
        self.assertFalse(rep.blocked, [v.message for v in rep.violations])

    def test_missing_field_warns_not_blocks(self):
        """字段是新增的，历史 state 没有它——不能因此把人拦死。"""
        rep = dg.GateReport()
        dg.gate_g7_search_narrowing(rep, [dict(GOOD_ITER), dict(GOOD_ITER)])
        self.assertFalse(rep.blocked)
        self.assertTrue(any(v.gate == "G7" and v.severity == dg.WARN
                            for v in rep.violations))

    def test_single_iteration_is_silent(self):
        rep = dg.GateReport()
        dg.gate_g7_search_narrowing(rep, [dict(GOOD_ITER)])
        self.assertEqual([], rep.violations)


class TestExtractReads(unittest.TestCase):
    """SB-001：G1 的 `--reads` 输入此前无任何工具能产出，门因此接不上线。"""

    def setUp(self):
        import extract_reads
        self.er = extract_reads

    def test_extracts_nested_file_paths(self):
        lines = [
            '{"type":"assistant","message":{"content":[{"type":"tool_use",'
            '"name":"Read","input":{"file_path":"/a/b/README.md"}}]}}',
            '{"type":"assistant","message":{"content":[{"type":"tool_use",'
            '"name":"Read","input":{"file_path":"/a/b/README.md"}}]}}',
            '{"type":"user","message":{"content":"no paths here"}}',
        ]
        self.assertEqual(["/a/b/README.md"], self.er.extract(lines))

    def test_notebook_path_also_counted(self):
        lines = ['{"input":{"notebook_path":"/x/y.ipynb"}}']
        self.assertEqual(["/x/y.ipynb"], self.er.extract(lines))

    def test_bad_line_does_not_lose_the_rest(self):
        """一行坏数据不该丢掉整份记录——退回正则把能救的救回来。"""
        lines = [
            '{"input":{"file_path":"/good/1.md"}}',
            '{"input":{"file_path":"/truncated/2.md"',   # 非法 JSON
            '{"input":{"file_path":"/good/3.md"}}',
        ]
        self.assertEqual(["/good/1.md", "/good/3.md", "/truncated/2.md"],
                         self.er.extract(lines))

    def test_output_feeds_g1_directly(self):
        """端到端：抽出来的清单直接喂 G1，不需要中间转换。"""
        lines = [
            '{"input":{"file_path":"/opt/skill/build/%s"}}' % r
            for r in list(dg.REQUIRED_READS) + [dg.ADAPTER_DOCS[0]]
        ]
        reads = self.er.extract(lines)
        rep = dg.GateReport()
        dg.gate_g1_real_reads(rep, chain_with(dg.REQUIRED_READS), reads)
        self.assertFalse(rep.blocked, [v.message for v in rep.violations])

    def test_empty_input_returns_nonzero(self):
        """抽不到路径通常是传错了文件；静默返回空会让 G1 把每份必读都报成没读。"""
        import io
        import contextlib
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            with tempfile.NamedTemporaryFile("w", suffix=".jsonl") as fh:
                fh.write("{}\n")
                fh.flush()
                rc = self.er.main([fh.name])
        self.assertEqual(3, rc)


if __name__ == "__main__":
    unittest.main(verbosity=2)
