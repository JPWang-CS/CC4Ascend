#!/usr/bin/env python3
"""状态机的正反例。重点找回环、预算、硬停、投影这几处的逻辑洞。"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import onboarding_state as st  # noqa: E402


def finish_p1(s, gate=st.GATE_BASELINE_PASS, strength="strong"):
    s.start("P1")
    for k in st.P1_SUB_STEPS:
        s.mark_sub("P1", k)
    s.set_p1_gate(gate, strength)
    s.complete("P1", execution={"build": "bash build.sh"},
               test_contract={"sha256": "abc"},
               gate=gate, evidence_strength=strength)


def finish_p2(s, params=None):
    s.start("P2")
    s.complete("P2", params=params or {
        "TILING_ROUTER": {"value": "t.cpp", "verified_by": "symbol_found"}},
        editable_roots=["ops-tensor/"], forbidden_roots=["scripts/"])


def finish_p3(s):
    s.start("P3")
    for k in st.P3_SUB_STEPS:
        s.mark_sub("P3", k, "done" if k != "main_arbitration" else "done")
    # 注意：complete 要求 status == "ok"
    for k in st.P3_SUB_STEPS:
        s.mark_sub("P3", k, "ok")
    s.complete("P3", doc_path="docs/x.md", doc_sha256="d1", sections=17)


def finish_p4(s):
    s.start("P4")
    s.complete("P4", independence_check="passed",
               verdicts={"high": 0, "mid": 1, "low": 9})


def finish_p5(s):
    s.start("P5")
    s.complete("P5", confirmed=True)


def full_run(**kw):
    s = st.OnboardingState("sess-1", "gmm_a4w4", **kw)
    finish_p1(s)
    finish_p2(s)
    finish_p3(s)
    finish_p4(s)
    finish_p5(s)
    return s


class TestForward(unittest.TestCase):
    def test_happy_path(self):
        s = full_run()
        ok, note = s.can_finish()
        self.assertTrue(ok, note)
        self.assertEqual(s.current_phase, "DONE")

    def test_p1_incomplete_sub_steps_rejected(self):
        s = st.OnboardingState("x", "op")
        s.start("P1")
        s.mark_sub("P1", "1_reachable")
        with self.assertRaises(st.StateError) as cm:
            s.complete("P1")
        self.assertIn("子步骤未完成", str(cm.exception))

    def test_p3_partial_subagent_rejected(self):
        """P3 派两个子 agent，只回来一个不能算完成。"""
        s = st.OnboardingState("x", "op")
        finish_p1(s)
        finish_p2(s)
        s.start("P3")
        s.mark_sub("P3", "subagent_A", "ok")
        with self.assertRaises(st.StateError):
            s.complete("P3", doc_path="d")

    def test_p4_without_independence_is_hard_blocked(self):
        """独立性没验过 → 禁止完成 P4。这是硬阻断不是警告。"""
        s = st.OnboardingState("x", "op")
        finish_p1(s)
        finish_p2(s)
        finish_p3(s)
        s.start("P4")
        with self.assertRaises(st.StateError) as cm:
            s.complete("P4", independence_check="failed")
        self.assertIn("独立性", str(cm.exception))

    def test_unknown_phase_rejected(self):
        s = st.OnboardingState("x", "op")
        with self.assertRaises(st.StateError):
            s.start("P9")


class TestGate(unittest.TestCase):
    def test_baseline_pass_requires_strong(self):
        s = st.OnboardingState("x", "op")
        s.start("P1")
        with self.assertRaises(st.StateError):
            s.set_p1_gate(st.GATE_BASELINE_PASS, "degraded")

    def test_repro_only_requires_degraded(self):
        """反例：只能复现故障却标 strong——证据强度不能虚报。"""
        s = st.OnboardingState("x", "op")
        s.start("P1")
        with self.assertRaises(st.StateError):
            s.set_p1_gate(st.GATE_REPRO_ONLY, "strong")

    def test_repro_only_path_ok(self):
        s = st.OnboardingState("x", "op")
        finish_p1(s, st.GATE_REPRO_ONLY, "degraded")
        self.assertEqual(s.phases["P1"].data["evidence_strength"], "degraded")

    def test_no_stable_repro_is_hard_stop(self):
        s = st.OnboardingState("x", "op")
        s.start("P1")
        s.fail_p1_no_repro("三次现象不一致")
        self.assertEqual(s.stopped, st.STOP_NO_STABLE_REPRO)
        with self.assertRaises(st.StateError):
            s.start("P2")


class TestLoopBack(unittest.TestCase):
    def test_legal_edge(self):
        s = full_run()
        lb = s.loop_back("P5", "P3", "§7", "同址异解")
        self.assertEqual(s.current_phase, "P3")
        self.assertEqual(lb.round, 1)

    def test_illegal_edge_rejected(self):
        s = full_run()
        with self.assertRaises(st.StateError) as cm:
            s.loop_back("P5", "P1", "§7")
        self.assertIn("非法回环边", str(cm.exception))

    def test_scope_is_mandatory(self):
        """回环必须带 scope——全量重跑会让算子侧不敢提意见。"""
        s = full_run()
        with self.assertRaises(st.StateError) as cm:
            s.loop_back("P5", "P3", "")
        self.assertIn("scope", str(cm.exception))

    def test_downstream_phases_reset_with_scope(self):
        """回到 P3 后，P4/P5 应重做，且记录了要重做的 scope。"""
        s = full_run()
        s.loop_back("P5", "P3", "§10")
        self.assertEqual(s.phases["P3"].status, "in_progress")
        self.assertEqual(s.phases["P4"].status, "pending")
        self.assertEqual(s.phases["P5"].status, "pending")
        self.assertIn("§10", s.phases["P4"].data["rework_scopes"])

    def test_upstream_phases_untouched(self):
        """P5→P3 不该影响 P1/P2 —— 配置和参数是好的。"""
        s = full_run()
        s.loop_back("P5", "P3", "§10")
        self.assertEqual(s.phases["P1"].status, "passed")
        self.assertEqual(s.phases["P2"].status, "passed")

    def test_per_edge_budget_is_per_scope(self):
        """不同 scope 的回环互不挤占——算子侧可能有多处合理修正。"""
        s = full_run()
        for scope in ("§5", "§7", "§8", "§10"):
            s.loop_back("P5", "P3", scope)
            finish_p3(s)
            finish_p4(s)
            finish_p5(s)
        self.assertEqual(len(s.loop_backs), 4)
        self.assertIsNone(s.stopped)

    def test_same_scope_exhausts_edge_budget(self):
        s = full_run(per_edge_budget=2, total_budget=99)
        s.loop_back("P5", "P3", "§7")
        finish_p3(s); finish_p4(s); finish_p5(s)
        s.loop_back("P5", "P3", "§7")
        finish_p3(s); finish_p4(s); finish_p5(s)
        with self.assertRaises(st.StateError):
            s.loop_back("P5", "P3", "§7")
        self.assertEqual(s.stopped, st.STOP_LOOP_BUDGET)

    def test_total_budget_caps_scope_shopping(self):
        """反例：靠不断换 scope 无限打转，应被总预算拦住。"""
        s = full_run(per_edge_budget=99, total_budget=3)
        for i in range(3):
            s.loop_back("P5", "P3", f"§{i}")
            finish_p3(s); finish_p4(s); finish_p5(s)
        with self.assertRaises(st.StateError):
            s.loop_back("P5", "P3", "§99")
        self.assertEqual(s.stopped, st.STOP_LOOP_BUDGET)

    def test_after_budget_stop_everything_rejected(self):
        s = full_run(per_edge_budget=1, total_budget=1)
        s.loop_back("P5", "P3", "§7")
        finish_p3(s); finish_p4(s); finish_p5(s)
        with self.assertRaises(st.StateError):
            s.loop_back("P5", "P3", "§8")
        with self.assertRaises(st.StateError):
            s.start("P3")

    def test_all_documented_edges_are_accepted(self):
        for (frm, to) in st.LOOP_EDGES:
            s = full_run()
            s.loop_back(frm, to, "§x")
            self.assertEqual(s.current_phase, to, f"{frm}→{to} 未生效")

    def test_cannot_loop_from_phase_never_entered(self):
        """反例：P1/P2 刚做完就想发起 P4→P3 回环——P4 根本没进行过。

        这不是回环，是凭空跳转。
        """
        s = st.OnboardingState("x", "op")
        finish_p1(s)
        finish_p2(s)
        self.assertEqual(s.phases["P4"].status, "pending")
        with self.assertRaises(st.StateError) as cm:
            s.loop_back("P4", "P3", "§7")
        self.assertIn("未进行的阶段", str(cm.exception))

    def test_can_loop_from_in_progress_phase(self):
        """正例：P5 review 中发现问题，此时 P5 是 in_progress。"""
        s = st.OnboardingState("x", "op")
        finish_p1(s); finish_p2(s); finish_p3(s); finish_p4(s)
        s.start("P5")
        s.loop_back("P5", "P3", "§10", "算子侧指出 §10 事实错误")
        self.assertEqual(s.current_phase, "P3")

    def test_can_loop_from_passed_phase_post_hoc(self):
        """正例：事后 review 才发现问题，此时已 DONE、P5 是 passed。"""
        s = full_run()
        self.assertEqual(s.current_phase, "DONE")
        s.loop_back("P5", "P3", "§10")
        self.assertEqual(s.current_phase, "P3")


class TestInvalidation(unittest.TestCase):
    def test_no_change_no_invalidation(self):
        s = full_run()
        s.record_watch(commits={"ops-tensor": "abc123"},
                       file_hashes={"k.h": "h1"})
        self.assertEqual(s.check_invalidation({"ops-tensor": "abc123"}, {"k.h": "h1"}), [])

    def test_commit_change_detected(self):
        s = full_run()
        s.record_watch(commits={"ops-tensor": "abc123456"})
        bad = s.check_invalidation({"ops-tensor": "def987654"}, {})
        self.assertEqual(len(bad), 1)
        self.assertIn("commit 变化", bad[0])

    def test_invalidate_resets_all_but_p0(self):
        s = full_run()
        s.invalidate_to_p1(["commit 变化: ops-tensor"])
        self.assertEqual(s.current_phase, "P1")
        for p in ("P2", "P3", "P4", "P5"):
            self.assertEqual(s.phases[p].status, "pending")

    def test_invalidation_does_not_consume_loop_budget(self):
        """环境变了不是 agent 的错，不该占回环预算。"""
        s = full_run(total_budget=1)
        s.invalidate_to_p1(["x"])
        self.assertEqual(len(s.loop_backs), 0)
        finish_p1(s); finish_p2(s); finish_p3(s); finish_p4(s); finish_p5(s)
        s.loop_back("P5", "P3", "§7")   # 预算仍在
        self.assertIsNone(s.stopped)


class TestQ(unittest.TestCase):
    def test_open_q_blocks_sections_but_not_delivery(self):
        s = full_run()
        s.open_q("Q3", ["§10", "§12"], "同址异解无法定点裁决")
        ok, note = s.can_finish()
        self.assertTrue(ok, "Q 未关闭不该阻塞整体交付")
        self.assertIn("Q3", note)
        self.assertEqual(s.blocked_sections(), ["§10", "§12"])

    def test_closed_q_unblocks(self):
        s = full_run()
        s.open_q("Q3", ["§10"])
        s.close_q("Q3")
        self.assertEqual(s.blocked_sections(), [])
        ok, note = s.can_finish()
        self.assertEqual(note, "全部阶段通过")

    def test_unresolved_q_appears_in_projection(self):
        s = full_run()
        s.open_q("Q7", ["§7"])
        proj = s.inherits_to_debug()
        self.assertIn("Q7", proj["unconfirmed"])
        self.assertEqual(proj["blocked_sections"], ["§7"])


class TestCost(unittest.TestCase):
    def test_warn_but_not_stop(self):
        """成本控制的价值是可见性，不是硬停。"""
        s = full_run()
        s.estimate("npu_seconds", 3000, warn_at=2000)
        self.assertIsNone(s.spend("npu_seconds", 500))
        msg = s.spend("npu_seconds", 1600)
        self.assertIsNotNone(msg)
        self.assertIsNone(s.stopped, "越过告警阈值不应硬停")

    def test_spend_accumulates(self):
        s = full_run()
        s.spend("tokens", 100)
        s.spend("tokens", 250)
        self.assertEqual(s.cost["spent"]["tokens"], 350)


class TestProjection(unittest.TestCase):
    def test_cannot_project_before_done(self):
        s = st.OnboardingState("x", "op")
        finish_p1(s)
        with self.assertRaises(st.StateError):
            s.inherits_to_debug()

    def test_projection_field_names_match_debug_state(self):
        """字段名与 debug_state.json 对齐，继承时不用再映射。"""
        s = full_run()
        proj = s.inherits_to_debug()
        self.assertIn("target_contract", proj)
        self.assertIn("test_contract", proj)

    def test_unverified_param_carried_to_unconfirmed(self):
        """user_asserted_unverified 必须一路带到最终文档。"""
        s = st.OnboardingState("x", "op")
        finish_p1(s)
        finish_p2(s, params={
            "TILING_ROUTER": {"value": "a.cpp", "verified_by": "symbol_found"},
            "KERNEL_BRIDGE": {"value": "b.h", "verified_by": "user_asserted_unverified"},
        })
        finish_p3(s); finish_p4(s); finish_p5(s)
        proj = s.inherits_to_debug()
        self.assertTrue(any("KERNEL_BRIDGE" in u for u in proj["unconfirmed"]))
        self.assertFalse(any("TILING_ROUTER" in u for u in proj["unconfirmed"]))

    def test_degraded_strength_propagates(self):
        s = st.OnboardingState("x", "op")
        finish_p1(s, st.GATE_REPRO_ONLY, "degraded")
        finish_p2(s); finish_p3(s); finish_p4(s); finish_p5(s)
        proj = s.inherits_to_debug()
        self.assertEqual(proj["evidence_strength"], "degraded")
        self.assertEqual(proj["gate"], st.GATE_REPRO_ONLY)

    def test_stopped_cannot_project(self):
        s = full_run()
        s.stop(st.STOP_CONTRACT_CONFLICT, "算子侧与源码冲突")
        with self.assertRaises(st.StateError):
            s.inherits_to_debug()


class TestRoundTrip(unittest.TestCase):
    def test_save_load_preserves_everything(self):
        s = full_run()
        s.loop_back("P5", "P3", "§7", "同址异解")
        s.open_q("Q1", ["§7"])
        s.record_watch(commits={"r": "c1"})
        s.spend("npu_seconds", 42)

        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "s.json"
            s.save(str(p))
            t = st.OnboardingState.load(str(p))

        self.assertEqual(t.to_dict(), s.to_dict())

    def test_loaded_state_still_enforces_budget(self):
        s = full_run(per_edge_budget=1, total_budget=1)
        s.loop_back("P5", "P3", "§7")
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "s.json"
            s.save(str(p))
            t = st.OnboardingState.load(str(p))
        finish_p3(t); finish_p4(t); finish_p5(t)
        with self.assertRaises(st.StateError):
            t.loop_back("P5", "P3", "§8")

    def test_json_is_serializable(self):
        s = full_run()
        json.dumps(s.to_dict(), ensure_ascii=False)


if __name__ == "__main__":
    unittest.main(verbosity=2)
