#!/usr/bin/env python3
"""跨模块链路测试。

单模块各自测过了，但**接缝**没测：一个模块的输出喂给下一个模块时，
字段名对得上吗？语义一致吗？降级标记会不会在传递中丢失？

这里走的是端到端的数据流，不是端到端的执行——不接真机。
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import debug_gate as dg           # noqa: E402
import evidence_overlap as eo     # noqa: E402
import onboarding_state as st     # noqa: E402
import probe_remote as pr         # noqa: E402
import signal_extractor as se     # noqa: E402


TIMEOUT_LOG = """\
RuntimeError: AclrtSynchronizeDeviceWithTimeout, error code is 507014
[Error]: The aicore execution times out.
runtime result = 507014
"""

PASS_LOG = "Results: 13 passed, 0 failed, 13 total\nALL PASSED\n"


class TestProbeToState(unittest.TestCase):
    """链路 1：probe_remote 的闸门判定 → onboarding_state 的闸门记录。

    两边各自有一套 gate 常量与强度配对，必须一致——否则会出现
    probe 判 repro_only 而 state 拒绝接收的荒唐情况。
    """

    def test_gate_constants_match(self):
        self.assertEqual(pr.GATE_BASELINE_PASS, st.GATE_BASELINE_PASS)
        self.assertEqual(pr.GATE_REPRO_ONLY, st.GATE_REPRO_ONLY)

    def test_baseline_pass_flows_through(self):
        g = pr.decide_gate(True, baseline_runs=[True])
        s = st.OnboardingState("x", "op")
        s.start("P1")
        s.set_p1_gate(g.gate, g.evidence_strength)   # 不应抛异常
        self.assertEqual(s.phases["P1"].data["gate"], st.GATE_BASELINE_PASS)

    def test_repro_only_flows_through(self):
        g = pr.decide_gate(False, repro_signatures=["TIMEOUT|507014"] * 3)
        s = st.OnboardingState("x", "op")
        s.start("P1")
        s.set_p1_gate(g.gate, g.evidence_strength)
        self.assertEqual(s.phases["P1"].data["evidence_strength"], "degraded")

    def test_failed_gate_never_reaches_state(self):
        """反例：probe 判定不通过时不该有 gate 值可以往下传。"""
        g = pr.decide_gate(True, baseline_runs=[False])
        self.assertFalse(g.ok)
        self.assertIsNone(g.gate)
        s = st.OnboardingState("x", "op")
        s.start("P1")
        with self.assertRaises((st.StateError, TypeError)):
            s.set_p1_gate(g.gate, g.evidence_strength)


class TestSignalToProbeSignature(unittest.TestCase):
    """链路 2：signal_extractor 的签名 → probe_remote 的稳定性闸门。"""

    def test_stable_signature_enables_repro_gate(self):
        runs = [se.extract(TIMEOUT_LOG, rc=1) for _ in range(3)]
        sigs = [se.signature(r) for r in runs]
        g = pr.decide_gate(False, repro_signatures=sigs)
        self.assertTrue(g.ok)
        self.assertEqual(g.gate, pr.GATE_REPRO_ONLY)

    def test_unstable_signature_blocks_gate(self):
        runs = [se.extract(TIMEOUT_LOG, rc=1),
                se.extract("illegal write to GM\nruntime result = 507011", rc=1),
                se.extract(TIMEOUT_LOG, rc=1)]
        sigs = [se.signature(r) for r in runs]
        g = pr.decide_gate(False, repro_signatures=sigs)
        self.assertFalse(g.ok, "签名不一致却放行了闸门")

    def test_two_modules_agree_on_stability(self):
        """signal_extractor 自己的稳定性判断与闸门判断不能互相打架。"""
        runs = [se.extract(TIMEOUT_LOG, rc=1) for _ in range(3)]
        ok_se, _ = se.signature_stable(runs)
        g = pr.decide_gate(False, repro_signatures=[se.signature(r) for r in runs])
        self.assertEqual(ok_se, g.ok)


class TestStateToDebugState(unittest.TestCase):
    """链路 3：onboarding_state 出口投影 → debug_state 初始字段。

    字段名刻意与 debug_state.json 对齐，避免继承时再做一次映射。
    """

    def _full(self, gate=st.GATE_BASELINE_PASS, strength="strong", params=None):
        s = st.OnboardingState("sess", "gmm_a4w4")
        s.start("P1")
        for k in st.P1_SUB_STEPS:
            s.mark_sub("P1", k)
        s.set_p1_gate(gate, strength)
        s.complete("P1", gate=gate, evidence_strength=strength,
                   execution={"BUILD_CMD": "bash build.sh"},
                   test_contract={"script": "test.py", "sha256": "abc"})
        s.start("P2")
        s.complete("P2", params=params or {
            "TILING_ROUTER": {"value": "t.cpp", "verified_by": "symbol_found"}},
            editable_roots=["ops-tensor/"], forbidden_roots=["test.py"])
        s.start("P3")
        for k in st.P3_SUB_STEPS:
            s.mark_sub("P3", k)
        s.complete("P3", doc_path="docs/m.md", sections=17)
        s.start("P4")
        s.complete("P4", independence_check="passed")
        s.start("P5")
        s.complete("P5")
        return s

    def test_projection_shape_is_consumable(self):
        proj = self._full().inherits_to_debug()
        debug_state = {
            "debug_session_id": "d1",
            "task": proj["target_contract"]["op_name"],
            "classification": {},
            "iterations": [],
            "abandoned_hypotheses": [],
            **{k: proj[k] for k in ("target_contract", "test_contract")},
        }
        json.dumps(debug_state, ensure_ascii=False)      # 必须可序列化
        self.assertEqual(debug_state["task"], "gmm_a4w4")
        self.assertEqual(debug_state["test_contract"]["sha256"], "abc")

    def test_degraded_strength_survives_projection(self):
        """降级标记不能在传递中丢——它决定后续能不能做 A/B。"""
        proj = self._full(st.GATE_REPRO_ONLY, "degraded").inherits_to_debug()
        self.assertEqual(proj["evidence_strength"], "degraded")

    def test_unverified_param_survives_projection(self):
        s = self._full(params={
            "TILING_ROUTER": {"value": "a.cpp", "verified_by": "symbol_found"},
            "KERNEL_BRIDGE": {"value": "b.h", "verified_by": "user_asserted_unverified"},
        })
        proj = s.inherits_to_debug()
        self.assertTrue(any("KERNEL_BRIDGE" in u for u in proj["unconfirmed"]))

    def test_editable_roots_reach_the_contract(self):
        proj = self._full().inherits_to_debug()
        self.assertIn("ops-tensor/", proj["target_contract"]["editable_roots"])


class TestOverlapToState(unittest.TestCase):
    """链路 4：evidence_overlap 判不了 → onboarding_state 开 Q 阻塞章节。"""

    def test_undecidable_pair_becomes_blocking_q(self):
        a = [eo.Claim("A1", "§10", "AIC 等 AIV flag",
                      eo.make_locus("k.h", "Wait", 100, 110), source="P3")]
        b = [eo.Claim("B1", "§10", "AIC 不等待",
                      eo.make_locus("k.h", "Wait", 105, 115), source="P4")]
        pairs = eo.classify_topic(a, b)
        self.assertEqual(pairs[0].locus_kind, "同址")

        pairs[0].verdict = "异解"
        pairs[0].priority = eo.priority_of("同址", "异解")
        self.assertEqual(pairs[0].priority, "high")

        s = st.OnboardingState("x", "op")
        s.start("P4")
        s.open_q("Q3", [pairs[0].topic], "同址异解且定点回读无法裁决")
        self.assertEqual(s.blocked_sections(), ["§10"])

    def test_agreement_does_not_block(self):
        a = [eo.Claim("A1", "§8", "s", eo.make_locus("k.h", "F", 10, 20), source="P3")]
        b = [eo.Claim("B1", "§8", "s", eo.make_locus("k.h", "F", 10, 20), source="P4")]
        pairs = eo.classify_topic(a, b)
        pairs[0].verdict = "同解"
        self.assertEqual(eo.priority_of("同址", "同解"), "low")
        s = st.OnboardingState("x", "op")
        self.assertEqual(s.blocked_sections(), [])


class TestSignalToGateRouting(unittest.TestCase):
    """链路 5：signal_extractor 路由 → debug_gate 的 G5 触发条件。"""

    def test_timeout_route_activates_g5(self):
        sig = se.extract(TIMEOUT_LOG, rc=1)
        route = se.suggest_route(sig)
        state = {
            "classification": {"strategy": route.strategy,
                               "execution_subtype": route.execution_subtype},
            "iterations": [{"hypothesis": "h",
                            "expected_observation": "507014 不再出现",
                            "evidence_action": "早返回二分",
                            "files_changed_before_validation": ["k.h"]}],
            "abandoned_hypotheses": [],
        }
        with tempfile.TemporaryDirectory() as d:
            rep = dg.GateReport()
            dg.gate_g5_timeout_context(rep, state, d, state["iterations"][0])
            self.assertTrue(rep.blocked, "timeout 路由下改代码却无现场记录，G5 应拦")

    def test_precision_route_does_not_activate_g5(self):
        sig = se.extract("error_ratio=0.02\n[7/10] FAIL\n", rc=1)
        route = se.suggest_route(sig)
        self.assertEqual(route.strategy, "precision_debug")
        state = {"classification": {"strategy": route.strategy,
                                    "execution_subtype": route.execution_subtype}}
        with tempfile.TemporaryDirectory() as d:
            rep = dg.GateReport()
            dg.gate_g5_timeout_context(rep, state, d,
                                       {"files_changed_before_validation": ["k.h"]})
            self.assertFalse(rep.blocked)

    def test_route_strategy_names_match_gate_expectations(self):
        """两个模块对 strategy 名称的认知必须一致。"""
        for verdict in (se.VERDICT_TIMEOUT, se.VERDICT_RUNTIME_ERROR,
                        se.VERDICT_FAIL_CUSTOM, se.VERDICT_BUILD_FAIL,
                        se.VERDICT_CONTRACT):
            _, _, strategy = se.ROUTE_TABLE[verdict]
            self.assertIn(strategy, dg.STRATEGY_DOC,
                          f"{verdict} 路由到 {strategy}，但 debug_gate 不认识它")


class TestBuiltDocsReferencedByGates(unittest.TestCase):
    """链路 6：debug_gate 的 Required Reads 必须真的存在于 build/。"""

    def test_required_reads_exist(self):
        build = ROOT / "build"
        if not build.exists():
            self.skipTest("build/ 未生成")
        for r in dg.REQUIRED_READS:
            self.assertTrue((build / r).exists(), f"门要求读 {r}，但 build/ 里没有")

    def test_strategy_docs_exist(self):
        build = ROOT / "build"
        if not build.exists():
            self.skipTest("build/ 未生成")
        for strategy, doc in dg.STRATEGY_DOC.items():
            self.assertTrue((build / doc).exists(),
                            f"strategy={strategy} 指向 {doc}，但 build/ 里没有")


class TestFullOnboardingFlow(unittest.TestCase):
    """链路 7：整条 P1→P5 走一遍，用假执行器，不接真机。"""

    def test_happy_path_end_to_end(self):
        ex = (pr.FakeExecutor()
              .on("hostname", pr.ExecResult(0, "npu-host-01"))
              .on(r"test -d", pr.ExecResult(0, "EXIST"))
              .on(r"rev-parse", pr.ExecResult(0, "408ad4c" + "0" * 33))
              .on(r"build\.sh", pr.ExecResult(0, "[SUCCESS] Build package success!"))
              .on(r"test\.py", pr.ExecResult(0, PASS_LOG)))

        s = st.OnboardingState("e2e", "gmm_a4w4")
        s.start("P1")
        p = pr.Prober(ex)

        self.assertTrue(p.verify("1_reachable", "hostname", expect="npu-host").ok)
        s.mark_sub("P1", "1_reachable")

        align = pr.check_repo_alignment(ex, "/wk", ["ops-tensor"],
                                        {"ops-tensor": "408ad4c" + "0" * 33})
        self.assertEqual(align.status, "aligned")
        s.mark_sub("P1", "2b_repo_align")

        self.assertTrue(p.verify("5_build", "bash build.sh",
                                 expect="Build package success").ok)
        s.mark_sub("P1", "5_build")

        out = ex.run("python test.py --suite all")
        sig = se.extract(out.stdout, rc=out.rc)
        self.assertEqual(sig.verdict, se.VERDICT_PASS)
        s.mark_sub("P1", "8_test_script")

        g = pr.decide_gate(True, baseline_runs=[sig.verdict == se.VERDICT_PASS])
        s.set_p1_gate(g.gate, g.evidence_strength)

        for k in st.P1_SUB_STEPS:
            s.mark_sub("P1", k)
        s.complete("P1", gate=g.gate, evidence_strength=g.evidence_strength,
                   execution={}, test_contract={"sha256": "x"})
        s.start("P2"); s.complete("P2", params={})
        s.start("P3")
        for k in st.P3_SUB_STEPS:
            s.mark_sub("P3", k)
        s.complete("P3", doc_path="d.md")
        s.start("P4"); s.complete("P4", independence_check="passed")
        s.start("P5"); s.complete("P5")

        ok, note = s.can_finish()
        self.assertTrue(ok, note)
        proj = s.inherits_to_debug()
        self.assertEqual(proj["gate"], st.GATE_BASELINE_PASS)
        self.assertEqual(proj["evidence_strength"], "strong")

    def test_repo_missing_stops_before_build(self):
        """反例：仓库缺失时不该继续往下走到编译。"""
        ex = (pr.FakeExecutor()
              .on("hostname", pr.ExecResult(0, "npu-host-01"))
              .on(r"test -d", pr.ExecResult(1, "")))
        align = pr.check_repo_alignment(ex, "/wk", ["ops-tensor"])
        self.assertEqual(align.status, "missing")
        self.assertFalse(any("build.sh" in c for c in ex.calls),
                         "仓库都不全就去编译了")

    def test_state_survives_roundtrip_midflow(self):
        """流程中途存盘再载入，不该丢子步骤进度。"""
        s = st.OnboardingState("mid", "op")
        s.start("P1")
        s.mark_sub("P1", "1_reachable")
        s.mark_sub("P1", "2_container")
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "s.json"
            s.save(str(p))
            t = st.OnboardingState.load(str(p))
        self.assertEqual(t.phases["P1"].sub_steps["2_container"], "ok")
        self.assertEqual(t.current_phase, "P1")


if __name__ == "__main__":
    unittest.main(verbosity=2)
