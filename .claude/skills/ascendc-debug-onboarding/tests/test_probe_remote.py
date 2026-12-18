#!/usr/bin/env python3
"""探测器的正反例。全部用 FakeExecutor，不接真机。"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import probe_remote as pr  # noqa: E402


def R(rc=0, out="", err=""):
    return pr.ExecResult(rc, out, err)


class TestFailureClassification(unittest.TestCase):
    def test_missing_source_env_is_self_fix(self):
        a, cause, remedy = pr.classify_failure(
            "ImportError: libhccl.so: cannot open shared object file",
            pr.DEFAULT_CAUSALITY)
        self.assertEqual(a, pr.SELF_FIX)
        self.assertIn("CANN", cause)
        self.assertTrue(remedy)

    def test_cann_not_installed_is_stop(self):
        a, cause, _ = pr.classify_failure(
            "no such file: /opt/ascend-toolkit/set_env.sh",
            pr.DEFAULT_CAUSALITY)
        self.assertEqual(a, pr.STOP_REPORT)

    def test_container_missing_is_stop(self):
        a, cause, _ = pr.classify_failure(
            "Error: No such container: example_container", pr.DEFAULT_CAUSALITY)
        self.assertEqual(a, pr.STOP_REPORT)
        self.assertIn("容器", cause)

    def test_own_code_compile_error_is_stop_not_retry(self):
        """关键区分：算子侧代码本身编不过，不是我们的配置错，不该重试。"""
        a, cause, _ = pr.classify_failure(
            "kernel_gmm_a4w4.h:412:5: error: 'wsGm_' was not declared in this scope",
            pr.DEFAULT_CAUSALITY)
        self.assertEqual(a, pr.STOP_REPORT)
        self.assertIn("算子侧代码", cause)

    def test_unknown_failure_asks_user(self):
        a, cause, _ = pr.classify_failure("something weird happened",
                                          pr.DEFAULT_CAUSALITY)
        self.assertEqual(a, pr.ASK_USER)
        self.assertEqual(cause, "未知失败")

    def test_stale_cmake_cache_is_stop_no_remedy(self):
        a, cause, remedy = pr.classify_failure(
            "CMakeCache.txt directory does not match the source directory",
            pr.DEFAULT_CAUSALITY)
        self.assertEqual(a, pr.STOP_REPORT)
        self.assertEqual(remedy, "", "没有安全的自动补救就不该标 self_fix")


class TestProberVerify(unittest.TestCase):
    def test_success_records_ok(self):
        ex = pr.FakeExecutor().on("hostname", R(0, "npu-host-01"))
        p = pr.Prober(ex)
        res = p.verify("1_reachable", "hostname", expect="npu-host")
        self.assertTrue(res.ok)

    def test_rc_zero_but_expect_missing_is_failure(self):
        """反例：命令返回 0 但输出不含期望内容——不能算通过。"""
        ex = pr.FakeExecutor().on("pwd", R(0, "/wrong/dir"))
        p = pr.Prober(ex)
        res = p.verify("2_container", "pwd", expect=r"/workspace/example/wk$")
        self.assertFalse(res.ok)

    def test_known_cause_auto_retry_succeeds(self):
        calls = {"n": 0}

        def build(cmd):
            calls["n"] += 1
            if "source" in cmd:
                return R(0, "[SUCCESS] Build package success!")
            return R(1, "", "ImportError: libhccl.so: cannot open shared object file")

        ex = pr.FakeExecutor().on(r"build\.sh", build)
        p = pr.Prober(ex)
        res = p.verify("5_build", "bash build.sh", expect="Build package success",
                       env_setup="source /opt/cann/set_env.sh")
        self.assertTrue(res.ok)
        self.assertTrue(res.retried)
        self.assertEqual(calls["n"], 2, "应恰好重试一次")

    def test_auto_retry_only_once(self):
        """反例：补救后仍失败，不该无限重试，应转为问人。"""
        ex = pr.FakeExecutor().on(
            r"build\.sh", R(1, "", "ImportError: libhccl.so cannot open"))
        p = pr.Prober(ex)
        res = p.verify("5_build", "bash build.sh", env_setup="source x.sh")
        self.assertFalse(res.ok)
        self.assertEqual(res.action, pr.ASK_USER)
        build_calls = [c for c in ex.calls if "build.sh" in c]
        self.assertEqual(len(build_calls), 2, "只允许一次自动补救")

    def test_unknown_failure_is_recorded_for_reflow(self):
        """未知因果要落盘，供人工合入规则库。"""
        ex = pr.FakeExecutor().on("weird", R(1, "", "totally novel error XYZ"))
        p = pr.Prober(ex)
        p.verify("5_build", "weird")
        self.assertEqual(len(p.unknown_failures), 1)
        self.assertIn("XYZ", p.unknown_failures[0]["excerpt"])

    def test_known_failure_not_recorded_as_unknown(self):
        ex = pr.FakeExecutor().on("x", R(1, "", "ImportError: libhccl.so cannot open"))
        p = pr.Prober(ex)
        p.verify("5_build", "x", env_setup="")
        self.assertEqual(p.unknown_failures, [])

    def test_summary_lists_pending_steps(self):
        ex = pr.FakeExecutor().on("hostname", R(0, "npu-host-01"))
        p = pr.Prober(ex)
        p.verify("1_reachable", "hostname")
        s = p.summary()
        self.assertFalse(s["all_passed"])
        self.assertIn("5_build", s["pending"])
        self.assertNotIn("1_reachable", s["pending"])


class TestTimeHint(unittest.TestCase):
    def test_build_has_hint(self):
        p = pr.Prober(pr.FakeExecutor())
        self.assertIn("分", p.time_hint("5_build"))

    def test_step_without_hint_is_silent(self):
        p = pr.Prober(pr.FakeExecutor())
        self.assertEqual(p.time_hint("1_reachable"), "")


class TestCandidate(unittest.TestCase):
    Q = pr.CandidateQuestion(
        "TILING_ROUTER", "tiling 入口在哪个文件？",
        ["a/grouped_matmul_tiling.cpp", "a/arch35/grouped_a4w4_quant_tiling.cpp"])

    def test_input_escape_always_present(self):
        """输入口永远在——候选可能全错，他知道我不知道的事。"""
        self.assertIn(pr.ESCAPE_TYPE, self.Q.options())

    def test_pick_candidate(self):
        st, val = pr.resolve_candidate(self.Q, self.Q.candidates[1])
        self.assertEqual(st, "resolved")
        self.assertEqual(val, self.Q.candidates[1])

    def test_only_a_selection_advances(self):
        """"确定性结果"必须是选择事件，不是 agent 判断"我们聊明白了"。"""
        for ans in (pr.ESCAPE_TYPE, "在 arch35 下面", "a/b/x.cpp", ""):
            st, _ = pr.resolve_candidate(self.Q, ans)
            self.assertNotEqual("resolved", st, ans)

    def test_clicking_input_box_without_typing(self):
        st, _ = pr.resolve_candidate(self.Q, pr.ESCAPE_TYPE)
        self.assertEqual(st, "need_input")

    def test_free_text_goes_back_for_reorganization(self):
        st, val = pr.resolve_candidate(self.Q, "  在 arch35 下面  ")
        self.assertEqual(st, "reorganize")
        self.assertEqual(val, "在 arch35 下面")

    def test_empty_answer_is_invalid_not_silently_accepted(self):
        st, val = pr.resolve_candidate(self.Q, "   ")
        self.assertEqual(st, "invalid")
        self.assertEqual(val, "")

    def test_classify_path_vs_hint(self):
        self.assertEqual("path", pr.classify_input("a/b/grouped_matmul_tiling.cpp"))
        self.assertEqual("hint", pr.classify_input("在 arch35 下面，函数名带 Quant"))

    def test_classify_is_a_starting_point_not_a_verdict(self):
        """实证：一句形态上是 hint 的话，实质推翻了整条追踪链。

        机械分类给起点不给结论——第三类「我问错了」靠形态识别不出来，
        由 agent 读懂后决定是否改写问题本身。
        """
        self.assertEqual(
            "hint",
            pr.classify_input("该项目 A4W4 NZ 路径需要调试的代码存在于 arch35 目录"))

    def test_same_candidates_twice_must_reframe(self):
        """唯一的死循环风险：搜不出新东西却每轮端回同一组，用户被困住。"""
        self.assertTrue(pr.must_reframe(["a", "b"], ["a", "b"]))
        self.assertFalse(pr.must_reframe(["a", "b"], ["a", "c"]))
        self.assertFalse(pr.must_reframe([], ["a"]), "第一轮没有上一轮可比")

    def test_candidates_capped_not_padded(self):
        """3 是上限不是配额——凑数会造出假选项，比少给更糟。"""
        q = pr.CandidateQuestion("F", "?", ["a", "b", "c", "d", "e"])
        self.assertEqual(pr.MAX_CANDIDATES + 1, len(q.options()))
        q2 = pr.CandidateQuestion("F", "?", ["a"])
        self.assertEqual(["a", pr.ESCAPE_TYPE], q2.options())

    def test_zero_candidates_still_asks(self):
        """一个都没搜到时只剩输入框，现状行里说清搜过什么。"""
        q = pr.CandidateQuestion("F", "?", [], status="搜了 op_host/，没有符合特征的文件")
        self.assertEqual([pr.ESCAPE_TYPE], q.options())
        self.assertIn("没有符合特征", q.render())


class TestCandidateDialog(unittest.TestCase):
    """对话框形态（`references/handoff-protocol.md`）。

    2026-08-03 客户试用反馈结构化选择器更直观，`[1]/[2]` 纯列表改为
    左选项 / 右预览。旧的五字段一个不能丢，尤其"已确认"。
    """

    Q = pr.CandidateQuestion(
        "TILING_ROUTER", "tiling 入口在哪个文件？",
        ["a/grouped_matmul_tiling.cpp", "a/arch35/grouped_a4w4_quant_tiling.cpp"],
        status="P2 参数确认 · 字段 TILING_ROUTER",
        confirmed="远端连通、WORKDIR 校验通过；搜到 2 个候选",
        previews=["命中 IMPL_OP_OPTILING(GroupedMatmul)，2456 行", "581 行"],
        consequences=["选它 ⇒ 采用为 TILING_ROUTER", "同上"])

    def test_status_and_confirmed_are_rendered(self):
        """协议规定"已确认"不能省——没它就分不清是真卡住还是没干活。"""
        out = self.Q.render()
        self.assertIn("P2 参数确认", out)
        self.assertIn("已确认：", out)

    def test_preview_carries_content_and_consequence(self):
        p = self.Q.preview_of(self.Q.candidates[0])
        self.assertIn("IMPL_OP_OPTILING", p)
        self.assertIn("采用为 TILING_ROUTER", p)

    def test_input_box_has_a_preview_too(self):
        """输入口也要写明后果——工具自动附的「其他」没有后果说明。"""
        p = self.Q.preview_of(pr.ESCAPE_TYPE)
        self.assertTrue(p.strip())
        self.assertIn("不推进流程", p)
        self.assertIn("user_asserted_unverified", p)

    def test_missing_preview_degrades_quietly(self):
        """previews 缺项不该炸——半填的问题也要能问出去。"""
        q = pr.CandidateQuestion("F", "?", ["a", "b"], previews=["只有第一个"])
        self.assertEqual("", q.preview_of("b"))
        self.assertIn("只有第一个", q.render())

    def test_box_alignment_survives_cjk(self):
        """中文占两列；按字符数对齐会让框线歪掉。"""
        q = pr.CandidateQuestion(
            "F", "?", ["中文很长的一个候选项", "b"], previews=["值 A", "值 B"])
        rows = [ln for ln in q.render().splitlines() if "│" in ln or "┌" in ln]
        widths = {pr._disp_width(ln) for ln in rows}
        self.assertEqual(1, len(widths), f"框线宽度不一致: {widths}")

    def test_all_options_including_escapes_are_listed(self):
        out = self.Q.render()
        for opt in self.Q.options():
            self.assertIn(opt, out)


class TestRepoAlignment(unittest.TestCase):
    COMMIT = "408ad4cbf6b528f62a05e87f3e899dbc531d5aea"

    def test_aligned(self):
        ex = (pr.FakeExecutor()
              .on(r"test -d .*ops-tensor", R(0, "EXIST"))
              .on(r"rev-parse", R(0, self.COMMIT)))
        a = pr.check_repo_alignment(ex, "/wk", ["ops-tensor"],
                                    {"ops-tensor": self.COMMIT})
        self.assertEqual(a.status, "aligned")

    def test_missing_repo_stops_and_does_not_clone(self):
        ex = pr.FakeExecutor().on(r"test -d", R(1, ""))
        a = pr.check_repo_alignment(ex, "/wk", ["ops-tensor", "ops-transformer"])
        self.assertEqual(a.status, "missing")
        self.assertEqual(len(a.missing), 2)
        self.assertIn("不代为 clone", a.note)
        self.assertFalse(any("clone" in c for c in ex.calls),
                         "agent 不该自己 clone")

    def test_drifted_commit_detected(self):
        ex = (pr.FakeExecutor()
              .on(r"test -d", R(0, "EXIST"))
              .on(r"rev-parse", R(0, "deadbeef" * 5)))
        a = pr.check_repo_alignment(ex, "/wk", ["ops-tensor"],
                                    {"ops-tensor": self.COMMIT})
        self.assertEqual(a.status, "drifted")
        self.assertTrue(a.drifted)

    def test_empty_local_needs_baseline(self):
        a = pr.check_repo_alignment(pr.FakeExecutor(), "/wk", [])
        self.assertEqual(a.status, "need_baseline")

    def test_no_expected_commit_skips_drift_check(self):
        ex = pr.FakeExecutor().on(r"test -d", R(0, "EXIST"))
        a = pr.check_repo_alignment(ex, "/wk", ["ops-tensor"])
        self.assertEqual(a.status, "aligned")


class TestGate(unittest.TestCase):
    def test_baseline_pass(self):
        g = pr.decide_gate(True, baseline_runs=[True])
        self.assertEqual(g.gate, pr.GATE_BASELINE_PASS)
        self.assertEqual(g.evidence_strength, "strong")

    def test_declared_passing_case_fails_stops_not_downgrade(self):
        """反例：声明能过的 case 实际没过——必须停下确认，不能静默降级。"""
        g = pr.decide_gate(True, baseline_runs=[False])
        self.assertFalse(g.ok)
        self.assertIsNone(g.gate)
        self.assertIn("不静默降级", g.note)

    def test_repro_only_three_consistent(self):
        g = pr.decide_gate(False, repro_signatures=["TIMEOUT|507014"] * 3)
        self.assertEqual(g.gate, pr.GATE_REPRO_ONLY)
        self.assertEqual(g.evidence_strength, "degraded")
        self.assertIn("不能做 A/B", g.note)

    def test_unstable_signature_is_not_ok(self):
        g = pr.decide_gate(False, repro_signatures=["A", "B", "A"])
        self.assertFalse(g.ok)
        self.assertIn("签名不稳定", g.note)

    def test_insufficient_repro_samples(self):
        g = pr.decide_gate(False, repro_signatures=["A", "A"])
        self.assertFalse(g.ok)
        self.assertIn("样本不足", g.note)

    def test_claims_passing_case_but_gives_nothing(self):
        g = pr.decide_gate(True, baseline_runs=[])
        self.assertFalse(g.ok)

    def test_gate_strength_pairing_is_exclusive(self):
        """两种闸门的证据强度不能混——strong 只属于 baseline_pass。"""
        a = pr.decide_gate(True, baseline_runs=[True])
        b = pr.decide_gate(False, repro_signatures=["X"] * 3)
        self.assertNotEqual(a.evidence_strength, b.evidence_strength)


class TestInstallGuard(unittest.TestCase):
    def test_records_previous_state(self):
        ex = (pr.FakeExecutor()
              .on("sha256sum", R(0, "abc123  /path/libcust_opapi.so"))
              .on("stat", R(0, "2026-07-07 13:07:22 +0800")))
        g = pr.prepare_install(ex, "/path/libcust_opapi.so", "/opt/vendors/custom_nn")
        self.assertEqual(g.current_hash, "abc123")
        self.assertIn("2026-07-07", g.current_mtime)

    def test_manifest_does_not_promise_auto_rollback(self):
        g = pr.InstallGuard("h", "t", "/opt/vendors/custom_nn")
        m = g.rollback_manifest("build_out/x.run")
        self.assertIn("不提供自动回滚", m["note"])
        self.assertEqual(m["previous_sha256"], "h")


class TestFakeExecutor(unittest.TestCase):
    def test_unmatched_command_is_not_success(self):
        ex = pr.FakeExecutor()
        r = ex.run("some-unregistered-command")
        self.assertNotEqual(r.rc, 0)

    def test_calls_are_recorded(self):
        ex = pr.FakeExecutor().on("ls", R(0, "a"))
        ex.run("ls /tmp")
        self.assertEqual(ex.calls, ["ls /tmp"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
