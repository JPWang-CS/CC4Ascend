#!/usr/bin/env python3
"""signal_extractor 的正反例。

样本尽量取自 FusedMatmul 与 GMM A4W4 的真实输出形态——
用编出来的样本测，测的是想象；用真实形态测，测的是能不能用。
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import signal_extractor as se  # noqa: E402


# ------------------------------------------------------------ 真实输出样本

CASE40_TIMEOUT = """\
[40/49] ttk | xlarge  op_type=mul mode=fp16
MODEL=0 FULL_LOAD=0 OPTYPE=2 INNER_PRECISE=0
MmOutType == float
Traceback (most recent call last):
  File "full_test.py", line 233, in run_case
    torch.npu.synchronize()
RuntimeError:
AclrtSynchronizeDeviceWithTimeout, error code is 507014

[Error]: The aicore execution times out.
retCode=0x25, [aicore timeout]
runtime result = 507014
"""

A4W4_507015 = """\
[1/1] gmm_a4w4 bug case  device=3
ASCEND_LAUNCH_BLOCKING=1
EZ9999: Inner Error!
The error from device(3), serial number is 2, aicore exception.
runtime result = 507015
"""

FULL_PASS = """\
[47/47] ttk | noalign  op_type=add mode=bf16  error_ratio=0.000000
Results: 47 passed, 0 failed, 47 total
ALL PASSED
"""

PRECISION_FAIL = """\
[157/158] op_type=mul | mode=bf16 | cubemathtype=0 | ttk
x1=[16384, 8192], x2=[8192, 3584], x3=[16384, 3584]
error_ratio=0.000146, pass_rate=99.9854%
[157/158] FAIL
Results: 154 passed, 4 failed, 158 total
"""

FP16_OVERFLOW = """\
[58/158] op_type=mul | mode=fp16 | cubemathtype=4
expected=65504.0 actual=-inf
error_ratio=0.001250, pass_rate=99.8750%
[58/158] FAIL
Results: 157 passed, 1 failed, 158 total
"""

BUILD_FAIL = """\
[  8%] Building CXX object matmul/CMakeFiles/fused_mat_mul.dir/kernel.cpp.o
/workspace/example/ops-nn/matmul/kernel_matmul_mix_without_que.h:412:5: error: 'wsGm_' was not declared in this scope
CMake Error at matmul/CMakeLists.txt:44 (add_library)
[ERROR] Build binary failed!
"""

MEMORY_ERROR = """\
[3/12] gmm_a4w4 device=3
EZ9999: Inner Error!
[AIC_INFO] illegal write to GM address 0x124000000
WARNING: out of bounds access detected in DataCopyPad
runtime result = 507011
"""

COREDUMP = """\
Aicore kernel execute failed, device_id=3, core_type=AiCore
err_pc=0x000000000012ab30, pc_start=0x0000000000120000
dump file: /var/log/npu/dump/1785431_3.dumpi
"""

CONTRACT_ERROR = """\
Traceback (most recent call last):
  File "test.py", line 88, in <module>
    y = torch_npu.npu_grouped_matmul(x1, x2, group_list=gl)
RuntimeError: Invalid_Argument: shape mismatch between x1 and x2
"""

SEGFAULT_AFTER_PASS = """\
[13/13] all cases  error_ratio=0.000000  pass_rate=100.0000%
Results: 13 passed, 0 failed, 13 total
ALL PASSED
Segmentation fault (core dumped)
"""


class TestPass(unittest.TestCase):
    def test_full_pass(self):
        s = se.extract(FULL_PASS, rc=0)
        self.assertEqual(s.verdict, se.VERDICT_PASS)
        self.assertEqual(se.suggest_route(s).strategy, "none")

    def test_pass_text_but_nonzero_rc_is_runtime_error(self):
        """反例：脚本打了 ALL PASSED 但退出码非零。

        不仅"不是 PASS"，而且必须判成执行期问题而非精度问题——
        指标全绿说明数值链路没问题，出事的是执行/teardown。
        """
        s = se.extract(FULL_PASS, rc=1)
        self.assertEqual(s.verdict, se.VERDICT_RUNTIME_ERROR)


# 真机实测样本：注入跨核 flag 失配后进程挂死，被外部 timeout(1) 杀掉。
# 注意它**不含任何 "timeout" 字样**——只有启动行，没有终态行。
REAL_HANG = """\
[CONTRACT] version=gmm-a5-a4w4-precision-v1 suite=bug cases=1 script_sha256=61e51222
[RUN] bug_shape_m15_e1_perchannel_gl0_fp16: M=15 K=256 N=256 E=1 mode=perchannel
"""

REAL_PASS = """\
[CONTRACT] version=gmm-a5-a4w4-precision-v1 suite=bug cases=1 script_sha256=61e51222
[RUN] bug_shape_m15_e1_perchannel_gl0_fp16: M=15 K=256 N=256 E=1 mode=perchannel
[PASS] bug_shape_m15_e1_perchannel_gl0_fp16: mismatches=0/3840 error_ratio=0.000000e+00
[SUMMARY] expected=1 PASS=1 FAIL=0 ERROR=0 NOT_RUN=0
[ACCURACY_VERDICT] PASS
"""


class TestRealMachineHang(unittest.TestCase):
    """真机跑出来的形态。

    这组测试的来源是一次真实的注入实验——不是想象出来的样本。
    我原先造的 timeout 样本全都带 `aicore timeout` 之类的字样，
    因为那是我见过的形态；而真实的挂死**什么都不打印**。
    """

    def test_silent_hang_is_timeout_not_unknown(self):
        s = se.extract(REAL_HANG, rc=124)
        self.assertEqual(s.verdict, se.VERDICT_TIMEOUT,
                         "无关键词的挂死被判成 UNKNOWN → 会路由到 stop_and_report")
        r = se.suggest_route(s)
        self.assertEqual((r.failure_class, r.execution_subtype),
                         ("execution", "timeout_hang"))

    def test_truncation_flag_set(self):
        s = se.extract(REAL_HANG, rc=124)
        self.assertTrue(s.truncated, "应识别为输出截断")

    def test_timeout_rc_alone_suffices(self):
        """即使日志为空，rc=124 本身就是外部超时的强信号。"""
        s = se.extract("", rc=124)
        self.assertEqual(s.verdict, se.VERDICT_TIMEOUT)

    def test_sigkill_rc_also_recognized(self):
        s = se.extract(REAL_HANG, rc=137)
        self.assertEqual(s.verdict, se.VERDICT_TIMEOUT)

    # P1 实测标定出来的规则。默认 pass_when 匹配的是
    # 'ALL PASSED|Results: N passed'，与本算子脚本的
    # '[ACCURACY_VERDICT] PASS' 格式不符——这正是 P1 要标定它的理由。
    CALIBRATED = {
        "pass_when": {"rc": 0, "stdout": r"\[ACCURACY_VERDICT\] PASS"},
        "started_marker": r"^\[RUN\]",
        "completion_marker": r"^\[SUMMARY\]",
    }

    def test_complete_run_not_flagged_truncated(self):
        """不该误伤：跑完的输出有终态行，不是截断。"""
        s = se.extract(REAL_PASS, rc=0, rules=self.CALIBRATED)
        self.assertFalse(s.truncated)
        self.assertEqual(s.verdict, se.VERDICT_PASS)

    def test_default_rules_miss_this_projects_pass_format(self):
        """反向确认：不标定就认不出 PASS。

        这条测试守卫的是一个**设计前提**——`result_parsing` 必须由 P1 拿
        真实输出标定，不能指望默认值通用。默认值只是兜底，不是答案。
        """
        s = se.extract(REAL_PASS, rc=0)          # 不传 rules
        self.assertNotEqual(s.verdict, se.VERDICT_PASS,
                            "默认规则恰好认出了？那这条前提就不成立了，需重新审视")

    def test_no_start_no_truncation(self):
        """反例：脚本根本没启动（比如导入就失败），不算挂死。"""
        s = se.extract("ImportError: libhccl.so: cannot open\n", rc=1)
        self.assertFalse(s.truncated)
        self.assertNotEqual(s.verdict, se.VERDICT_TIMEOUT)

    def test_signature_stable_across_real_runs(self):
        """真机连跑三次，签名必须一致——P1 闸门据此判 repro_only。"""
        runs = [se.extract(REAL_HANG, rc=124) for _ in range(3)]
        ok, note = se.signature_stable(runs)
        self.assertTrue(ok, note)

    def test_project_can_override_markers(self):
        """不同算子的脚本输出格式不同，标记必须可由契约覆盖。"""
        out = "starting case foo\n"
        rules = {"started_marker": r"^starting case",
                 "completion_marker": r"^done:"}
        s = se.extract(out, rc=0, rules=rules)
        self.assertTrue(s.truncated)
        self.assertEqual(s.verdict, se.VERDICT_TIMEOUT)


class TestTimeout(unittest.TestCase):
    def test_case40_timeout(self):
        s = se.extract(CASE40_TIMEOUT, rc=1)
        self.assertEqual(s.verdict, se.VERDICT_TIMEOUT)
        self.assertIn("507014", s.error_codes)
        r = se.suggest_route(s)
        self.assertEqual((r.failure_class, r.execution_subtype), ("execution", "timeout_hang"))

    def test_timeout_beats_precision(self):
        """timeout 优先级高于数值 mismatch（classifier L26-38 第 3 条 > 第 6 条）。"""
        mixed = CASE40_TIMEOUT + "\nerror_ratio=0.5\n"
        s = se.extract(mixed, rc=1)
        self.assertEqual(s.verdict, se.VERDICT_TIMEOUT)


class TestRuntimeError(unittest.TestCase):
    def test_507015_without_metrics(self):
        s = se.extract(A4W4_507015, rc=1)
        self.assertEqual(s.verdict, se.VERDICT_RUNTIME_ERROR)
        self.assertIn("507015", s.error_codes)

    def test_memory_signal(self):
        s = se.extract(MEMORY_ERROR, rc=1)
        self.assertEqual(s.verdict, se.VERDICT_RUNTIME_ERROR)
        self.assertTrue(s.memory_signals)

    def test_coredump_signal(self):
        s = se.extract(COREDUMP, rc=134)
        self.assertEqual(s.verdict, se.VERDICT_RUNTIME_ERROR)
        self.assertTrue(s.coredump_signals)

    def test_memory_beats_precision(self):
        """内存信号 + 数值指标 → 仍走 runtime_error（第 4 条 > 第 6 条）。"""
        s = se.extract(MEMORY_ERROR + "\nerror_ratio=0.02\n", rc=1)
        self.assertEqual(s.verdict, se.VERDICT_RUNTIME_ERROR)


class TestBuild(unittest.TestCase):
    def test_build_failure(self):
        s = se.extract(BUILD_FAIL, rc=2)
        self.assertEqual(s.verdict, se.VERDICT_BUILD_FAIL)

    def test_runtime_log_containing_error_word_is_not_build_fail(self):
        """反例：运行日志里出现 'error:' 不该被误判成编译失败。

        这是最容易踩的假阳性——运行期日志里 error/ERROR 满天飞。
        判据要求 build 信号存在【且】没有运行期证据。
        """
        noisy = "some error: kernel launch\nruntime result = 507015\n"
        s = se.extract(noisy, rc=1)
        self.assertEqual(s.verdict, se.VERDICT_RUNTIME_ERROR,
                         "运行期错误码在场时不应判 BUILD_FAIL")

    def test_build_word_with_metrics_is_precision(self):
        noisy = "error: deprecated\nerror_ratio=0.03\n[7/10] FAIL\n"
        s = se.extract(noisy, rc=1)
        self.assertEqual(s.verdict, se.VERDICT_FAIL_CUSTOM)


class TestContract(unittest.TestCase):
    def test_contract_error_top_priority(self):
        s = se.extract(CONTRACT_ERROR, rc=1)
        self.assertEqual(s.verdict, se.VERDICT_CONTRACT)
        self.assertEqual(se.suggest_route(s).strategy, "contract_fix")

    def test_contract_beats_everything(self):
        s = se.extract(CONTRACT_ERROR + CASE40_TIMEOUT, rc=1)
        self.assertEqual(s.verdict, se.VERDICT_CONTRACT)


class TestPrecision(unittest.TestCase):
    def test_precision_fail_metrics_parsed(self):
        s = se.extract(PRECISION_FAIL, rc=1)
        self.assertEqual(s.verdict, se.VERDICT_FAIL_CUSTOM)
        self.assertAlmostEqual(s.mismatch["error_ratio"], 0.000146)
        self.assertAlmostEqual(s.mismatch["pass_rate"], 99.9854)
        self.assertIn("157", s.failed_cases)

    def test_nan_inf_with_metrics_is_precision(self):
        """NaN/Inf + case 级指标 → precision（classifier L42）。"""
        s = se.extract(FP16_OVERFLOW, rc=1)
        self.assertTrue(s.nan_inf)
        self.assertEqual(s.verdict, se.VERDICT_FAIL_CUSTOM)

    def test_nan_inf_with_memory_is_runtime(self):
        """NaN/Inf + 内存信号 → execution/runtime_error（classifier L43）。"""
        s = se.extract("nan detected\nuninitialized workspace read\n", rc=1)
        self.assertEqual(s.verdict, se.VERDICT_RUNTIME_ERROR)

    def test_bare_nan_inf_is_low_confidence(self):
        """只有 NaN/Inf，无返回码/case id/指标 → confidence=low 并停下（L44）。"""
        s = se.extract("output contains nan\n", rc=0)
        self.assertEqual(s.confidence, "low")
        self.assertEqual(se.suggest_route(s).strategy, "stop_and_report")


class TestBaselineDivergence(unittest.TestCase):
    def test_all_failures_known_is_divergence(self):
        """失败全部落在已知 FAIL 清单 → golden 可疑，禁止改 kernel。"""
        s = se.extract(FP16_OVERFLOW, rc=1, known_failures=["58"])
        self.assertEqual(s.verdict, se.VERDICT_BASELINE_DIVERGENCE)
        self.assertEqual(se.suggest_route(s).strategy, "accept_with_warning")

    def test_partial_known_still_precision(self):
        """只要有一个失败不在已知清单里，就仍是真 FAIL。"""
        out = PRECISION_FAIL + "\n[99/158] FAIL\n"
        s = se.extract(out, rc=1, known_failures=["157"])
        self.assertEqual(s.verdict, se.VERDICT_FAIL_CUSTOM)

    def test_no_known_list_never_divergence(self):
        s = se.extract(FP16_OVERFLOW, rc=1)
        self.assertEqual(s.verdict, se.VERDICT_FAIL_CUSTOM)


class TestRuleOverride(unittest.TestCase):
    def test_project_rule_overrides_default(self):
        custom = {"pass_when": {"rc": 0, "stdout": r"SUMMARY passed=\d+ failed=0"}}
        out = "SUMMARY passed=45 failed=0 total=45"
        s = se.extract(out, rc=0, rules=custom)
        self.assertEqual(s.verdict, se.VERDICT_PASS)

    def test_mismatch_submap_merges_not_replaces(self):
        """只覆盖 error_ratio 时，其余 mismatch 规则应保留。"""
        custom = {"mismatch": {"error_ratio": r"REL_ERR=([0-9.]+)"}}
        out = "REL_ERR=0.02\npass_rate=98.0\n[3/10] FAIL\n"
        s = se.extract(out, rc=1, rules=custom)
        self.assertAlmostEqual(s.mismatch["error_ratio"], 0.02)
        self.assertAlmostEqual(s.mismatch["pass_rate"], 98.0,
                               msg="默认 mismatch 规则被整体替换了")

    def test_bad_regex_does_not_crash(self):
        s = se.extract("whatever", rc=1, rules={"error_codes": "([unclosed"})
        self.assertIsInstance(s.error_codes, list)


class TestSignature(unittest.TestCase):
    def test_same_failure_stable(self):
        runs = [se.extract(CASE40_TIMEOUT, rc=1) for _ in range(3)]
        ok, note = se.signature_stable(runs)
        self.assertTrue(ok, note)

    def test_different_failure_unstable(self):
        runs = [se.extract(CASE40_TIMEOUT, rc=1),
                se.extract(MEMORY_ERROR, rc=1),
                se.extract(A4W4_507015, rc=1)]
        ok, note = se.signature_stable(runs)
        self.assertFalse(ok)
        self.assertIn("不稳定", note)

    def test_insufficient_runs_is_not_stable(self):
        runs = [se.extract(CASE40_TIMEOUT, rc=1)] * 2
        ok, note = se.signature_stable(runs, min_runs=3)
        self.assertFalse(ok)
        self.assertIn("样本不足", note)

    def test_numeric_jitter_does_not_break_signature(self):
        """数值抖动不该让签名判成不稳定——签名只看类别和 case 集合。"""
        a = se.extract("error_ratio=0.001\n[7/10] FAIL\n", rc=1)
        b = se.extract("error_ratio=0.002\n[7/10] FAIL\n", rc=1)
        c = se.extract("error_ratio=0.003\n[7/10] FAIL\n", rc=1)
        ok, note = se.signature_stable([a, b, c])
        self.assertTrue(ok, note)


class TestEdge(unittest.TestCase):
    def test_empty_output(self):
        s = se.extract("", rc=0)
        self.assertEqual(s.verdict, se.VERDICT_UNKNOWN)
        self.assertEqual(s.confidence, "low")

    def test_nonzero_rc_only(self):
        s = se.extract("nothing useful", rc=139)
        self.assertEqual(s.verdict, se.VERDICT_UNKNOWN)
        self.assertEqual(se.suggest_route(s).strategy, "stop_and_report")

    def test_segfault_after_all_pass(self):
        """A4W4 iteration16 的真实形态：数值全过但进程 RC=139。

        必须判成 RUNTIME_ERROR。若判成 FAIL_CUSTOM，agent 会被送去
        precision_debug 查数值链路——而数值链路是好的，方向全错。
        """
        s = se.extract(SEGFAULT_AFTER_PASS, rc=139)
        self.assertEqual(s.verdict, se.VERDICT_RUNTIME_ERROR,
                         "数值全过但进程崩溃，应判执行期问题而非精度问题")
        r = se.suggest_route(s)
        self.assertEqual(r.strategy, "execution_debug")

    def test_segfault_signal_recognized(self):
        s = se.extract("Segmentation fault (core dumped)\n", rc=139)
        self.assertTrue(s.coredump_signals, "段错误应被识别为崩溃信号")
        self.assertEqual(s.verdict, se.VERDICT_RUNTIME_ERROR)

    def test_real_precision_fail_still_precision(self):
        """反向确认：真的有数值不达标时，不能被上面那条规则劫走。"""
        s = se.extract(PRECISION_FAIL, rc=1)
        self.assertEqual(s.verdict, se.VERDICT_FAIL_CUSTOM)

    def test_metrics_pass_with_rc_zero_is_pass(self):
        """指标全绿 + rc=0 + 命中 pass_when → 正常 PASS，别误判成崩溃。"""
        s = se.extract(FULL_PASS, rc=0)
        self.assertEqual(s.verdict, se.VERDICT_PASS)

    def test_stderr_is_scanned(self):
        s = se.extract("", stderr=CASE40_TIMEOUT, rc=1)
        self.assertEqual(s.verdict, se.VERDICT_TIMEOUT)

    def test_route_table_covers_all_verdicts(self):
        verdicts = {v for k, v in vars(se).items() if k.startswith("VERDICT_")}
        self.assertEqual(verdicts - set(se.ROUTE_TABLE), set(),
                         "有 verdict 没有对应路由")


if __name__ == "__main__":
    unittest.main(verbosity=2)
