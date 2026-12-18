#!/usr/bin/env python3
"""evidence_overlap 的正反例。

目标不是覆盖率，是**找逻辑洞**：分类是否无缝隙无重叠、边界是否自洽、
反例是否真的被拒。
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import evidence_overlap as eo  # noqa: E402


def C(cid, topic, path, symbol, lo, hi, stmt="", code="", label="事实", src="P3"):
    return eo.Claim(
        claim_id=cid, topic=topic, statement=stmt or cid,
        locus=eo.make_locus(path, symbol, lo, hi),
        code_block=code, label=label, source=src,
    )


class TestNormalize(unittest.TestCase):
    def test_path_forms_collapse(self):
        forms = [
            "ops-tensor/include/blaze/gemm/kernel_gmm_a4w4.h",
            "./ops-tensor/include/blaze/gemm/kernel_gmm_a4w4.h",
            "ops-tensor\\include\\blaze\\gemm\\kernel_gmm_a4w4.h",
            "  ops-tensor/include/blaze/gemm/kernel_gmm_a4w4.h  ",
            "ops-tensor//include/blaze/./gemm/kernel_gmm_a4w4.h",
        ]
        got = {eo.normalize_path(f) for f in forms}
        self.assertEqual(len(got), 1, f"路径归一化不一致: {got}")

    def test_symbol_blank_is_missing(self):
        self.assertIsNone(eo.normalize_symbol("   "))
        self.assertIsNone(eo.normalize_symbol(None))
        self.assertEqual(eo.normalize_symbol(" DoTiling "), "DoTiling")

    def test_symbol_qualification_not_stripped(self):
        # A::f 与 f 是不同定位精度，不该被等同
        self.assertNotEqual(
            eo.normalize_symbol("GroupedA4W4QuantTiling::DoTiling"),
            eo.normalize_symbol("DoTiling"))

    def test_reversed_line_range_is_repaired(self):
        loc = eo.make_locus("a.cpp", "f", 40, 10)
        self.assertEqual(loc.line_range(), (10, 40))


class TestRange(unittest.TestCase):
    def test_identical_range_is_one(self):
        self.assertEqual(eo.range_overlap_ratio((10, 20), (10, 20)), 1.0)

    def test_disjoint_is_zero(self):
        self.assertEqual(eo.range_overlap_ratio((10, 20), (30, 40)), 0.0)

    def test_adjacent_not_overlapping(self):
        # 闭区间：20 与 21 相邻但不相交
        self.assertEqual(eo.range_overlap_ratio((10, 20), (21, 30)), 0.0)
        self.assertFalse(eo.ranges_intersect((10, 20), (21, 30)))

    def test_touching_at_one_line(self):
        # 闭区间：20 与 20 相交于一行
        self.assertTrue(eo.ranges_intersect((10, 20), (20, 30)))
        r = eo.range_overlap_ratio((10, 20), (20, 30))
        self.assertGreater(r, 0.0)

    def test_single_line_range(self):
        self.assertEqual(eo.range_overlap_ratio((7, 7), (7, 7)), 1.0)


class TestClassifyLocus(unittest.TestCase):
    def test_different_file_is_yizhi(self):
        a = eo.make_locus("x.cpp", "f", 1, 10)
        b = eo.make_locus("y.cpp", "f", 1, 10)
        self.assertEqual(eo.classify_locus(a, b), "异址")

    def test_same_symbol_is_tongzhi(self):
        a = eo.make_locus("x.cpp", "f", 1, 10)
        b = eo.make_locus("x.cpp", "f", 5, 15)
        self.assertEqual(eo.classify_locus(a, b), "同址")

    def test_same_symbol_disjoint_lines_still_tongzhi(self):
        """关键：同符号但行区间不交，仍是同址。

        一个引用函数开头、一个引用函数结尾，讨论的是同一处代码。
        若要求区间相交才算同址，这里会掉进分类缝隙。
        """
        a = eo.make_locus("x.cpp", "DoTiling", 100, 110)
        b = eo.make_locus("x.cpp", "DoTiling", 200, 210)
        self.assertEqual(eo.classify_locus(a, b), "同址")

    def test_same_file_diff_symbol_is_linjin(self):
        a = eo.make_locus("x.cpp", "Caller", 1, 10)
        b = eo.make_locus("x.cpp", "Callee", 50, 60)
        self.assertEqual(eo.classify_locus(a, b), "邻近")

    def test_missing_symbol_falls_back_to_range(self):
        a = eo.make_locus("x.cpp", None, 10, 20)
        b = eo.make_locus("x.cpp", None, 15, 25)
        self.assertEqual(eo.classify_locus(a, b), "同址")
        c = eo.make_locus("x.cpp", None, 100, 110)
        self.assertEqual(eo.classify_locus(a, c), "邻近")

    def test_one_side_missing_symbol_falls_back(self):
        a = eo.make_locus("x.cpp", "f", 10, 20)
        b = eo.make_locus("x.cpp", None, 15, 25)
        self.assertEqual(eo.classify_locus(a, b), "同址")

    def test_partition_is_total(self):
        """任意两个 locus 必落入且只落入三类之一。"""
        loci = [
            eo.make_locus("x.cpp", "f", 1, 10),
            eo.make_locus("x.cpp", "g", 1, 10),
            eo.make_locus("x.cpp", None, 1, 10),
            eo.make_locus("x.cpp", None, 90, 99),
            eo.make_locus("y.cpp", "f", 1, 10),
        ]
        for a in loci:
            for b in loci:
                k = eo.classify_locus(a, b)
                self.assertIn(k, {"同址", "邻近", "异址"})


class TestPairing(unittest.TestCase):
    def test_same_locus_pairs_up(self):
        a = [C("A1", "§10", "k.h", "Wait", 100, 110)]
        b = [C("B1", "§10", "k.h", "Wait", 105, 115, src="P4")]
        pairs = eo.classify_topic(a, b)
        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs[0].locus_kind, "同址")
        self.assertGreater(pairs[0].overlap_ratio, 0)

    def test_one_sided_when_no_counterpart(self):
        a = [C("A1", "§10", "k.h", "Wait", 100, 110)]
        pairs = eo.classify_topic(a, [])
        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs[0].locus_kind, "单边")
        self.assertIsNone(pairs[0].b)

    def test_one_sided_from_b_only(self):
        b = [C("B1", "§10", "k.h", "Wait", 100, 110, src="P4")]
        pairs = eo.classify_topic([], b)
        self.assertEqual(pairs[0].locus_kind, "单边")
        self.assertIsNone(pairs[0].a)

    def test_caller_callee_becomes_linjin(self):
        a = [C("A1", "§5", "t.cpp", "Router", 10, 20)]
        b = [C("B1", "§5", "t.cpp", "Impl", 200, 220, src="P4")]
        pairs = eo.classify_topic(a, b)
        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs[0].locus_kind, "邻近")

    def test_cross_file_becomes_yizhi(self):
        a = [C("A1", "§7", "tiling.cpp", "F", 10, 20)]
        b = [C("B1", "§7", "kernel.h", "G", 10, 20, src="P4")]
        pairs = eo.classify_topic(a, b)
        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs[0].locus_kind, "异址")

    def test_no_double_use_of_a_claim(self):
        """一条 claim 不能被配对两次。"""
        a = [C("A1", "§10", "k.h", "W", 10, 20)]
        b = [C("B1", "§10", "k.h", "W", 10, 20, src="P4"),
             C("B2", "§10", "k.h", "W", 12, 22, src="P4")]
        pairs = eo.classify_topic(a, b)
        used_a = [p for p in pairs if p.a is not None]
        self.assertEqual(len(used_a), 1)
        singles = [p for p in pairs if p.locus_kind == "单边"]
        self.assertEqual(len(singles), 1)
        self.assertEqual(singles[0].b.claim_id, "B2")

    def test_best_overlap_wins_within_same_locus(self):
        a = [C("A1", "§10", "k.h", "W", 100, 110)]
        b = [C("B_far", "§10", "k.h", "W", 180, 190, src="P4"),
             C("B_near", "§10", "k.h", "W", 105, 115, src="P4")]
        pairs = eo.classify_topic(a, b)
        paired = [p for p in pairs if p.a and p.b][0]
        self.assertEqual(paired.b.claim_id, "B_near")

    def test_topics_do_not_cross_pair(self):
        a = [C("A1", "§10", "k.h", "W", 10, 20)]
        b = [C("B1", "§7", "k.h", "W", 10, 20, src="P4")]
        pairs = eo.classify_all(a, b)
        self.assertTrue(all(p.locus_kind == "单边" for p in pairs),
                        "不同 topic 的 claim 不应配对")
        self.assertEqual(len(pairs), 2)

    def test_every_claim_accounted_for(self):
        """守恒律：每条输入 claim 恰好出现一次。"""
        a = [C(f"A{i}", "§8", f"f{i%2}.cpp", f"S{i}", i * 10, i * 10 + 5)
             for i in range(5)]
        b = [C(f"B{i}", "§8", f"f{i%3}.cpp", f"S{i}", i * 10, i * 10 + 5, src="P4")
             for i in range(4)]
        pairs = eo.classify_topic(a, b)
        seen_a = [p.a.claim_id for p in pairs if p.a]
        seen_b = [p.b.claim_id for p in pairs if p.b]
        self.assertEqual(sorted(seen_a), sorted(c.claim_id for c in a))
        self.assertEqual(sorted(seen_b), sorted(c.claim_id for c in b))
        self.assertEqual(len(seen_a), len(set(seen_a)), "A 侧有重复配对")
        self.assertEqual(len(seen_b), len(set(seen_b)), "B 侧有重复配对")


class TestPriority(unittest.TestCase):
    def test_tongzhi_yijie_is_high(self):
        self.assertEqual(eo.priority_of("同址", "异解"), "high")

    def test_tongzhi_tongjie_is_low(self):
        self.assertEqual(eo.priority_of("同址", "同解"), "low")

    def test_yizhi_always_high(self):
        for v in ("同解", "异解", "待判"):
            self.assertEqual(eo.priority_of("异址", v), "high",
                             f"异址+{v} 应为 high：证据指向不同文件，至少一方定位错")


class TestCodeBlockVerify(unittest.TestCase):
    SRC = [
        "void f() {\n",
        "    int a = 1;\n",
        "    int b = 2;\n",
        "    return;\n",
        "}\n",
    ]

    def test_exact_match_passes(self):
        c = C("A1", "§7", "x.cpp", "f", 2, 3, code="    int a = 1;\n    int b = 2;")
        self.assertIsNone(eo.verify_code_block(c, self.SRC))

    def test_trailing_whitespace_tolerated(self):
        c = C("A1", "§7", "x.cpp", "f", 2, 3, code="    int a = 1;   \n    int b = 2;\t")
        self.assertIsNone(eo.verify_code_block(c, self.SRC))

    def test_indent_change_is_mismatch(self):
        # 缩进是 C++ 语义的一部分，不该被 strip
        c = C("A1", "§7", "x.cpp", "f", 2, 3, code="int a = 1;\nint b = 2;")
        r = eo.verify_code_block(c, self.SRC)
        self.assertIsNotNone(r, "行首缩进不同应判 mismatch")

    def test_line_drift_is_caught(self):
        c = C("A1", "§7", "x.cpp", "f", 3, 4, code="    int a = 1;\n    int b = 2;")
        self.assertIsNotNone(eo.verify_code_block(c, self.SRC))

    def test_out_of_range_is_caught(self):
        c = C("A1", "§7", "x.cpp", "f", 90, 99, code="whatever")
        r = eo.verify_code_block(c, self.SRC)
        self.assertIn("越界", r.reason)

    def test_line_count_mismatch_is_caught(self):
        c = C("A1", "§7", "x.cpp", "f", 2, 3, code="    int a = 1;")
        r = eo.verify_code_block(c, self.SRC)
        self.assertIn("行数", r.reason)

    def test_empty_code_block_skipped(self):
        c = C("A1", "§7", "x.cpp", "f", 2, 3, code="", label="未确认")
        self.assertIsNone(eo.verify_code_block(c, self.SRC))

    def test_fabricated_content_is_caught(self):
        c = C("A1", "§7", "x.cpp", "f", 2, 3,
              code="    int a = 999;\n    int b = 2;")
        self.assertIsNotNone(eo.verify_code_block(c, self.SRC))


class TestIndependence(unittest.TestCase):
    DOC = """
    [事实] blockDim 由 usedCoreNum 决定
    证据 ops-transformer/grouped_a4w4_quant_tiling.cpp:412-418 [符号: DoTiling]
    尾部的 WaitForVectorA4W4 没有对应的 SetFlag，导致 AIC 永久等待。
    """

    def test_clean_payload_passes(self):
        payload = """
        请分析该算子的同步协议。定位起点：
        ops-transformer/grouped_a4w4_quant_tiling.cpp
        证据格式：[事实]/[推断]/[未确认] + 路径:行号 + 逐字代码块 + 符号标注
        """
        r = eo.independence_check(
            payload, self.DOC,
            shared_paths=["ops-transformer/grouped_a4w4_quant_tiling.cpp"])
        self.assertTrue(r.passed, f"干净 payload 被误判泄漏: {r.leaked_tokens}")

    def test_leaked_conclusion_is_rejected(self):
        payload = """
        请分析同步协议。注意检查 WaitForVectorA4W4 是否缺少对应 SetFlag。
        """
        r = eo.independence_check(
            payload, self.DOC,
            shared_paths=["ops-transformer/grouped_a4w4_quant_tiling.cpp"])
        self.assertFalse(r.passed, "泄漏了结论中的标识符，应判不通过")
        self.assertIn("WaitForVectorA4W4", r.leaked_tokens)

    def test_leaked_identifier_is_rejected(self):
        payload = "请确认 usedCoreNum 与 blockDim 的关系。"
        r = eo.independence_check(payload, self.DOC)
        self.assertFalse(r.passed)

    def test_shared_path_not_counted_as_leak(self):
        payload = "定位起点 ops-transformer/grouped_a4w4_quant_tiling.cpp"
        r = eo.independence_check(
            payload, self.DOC,
            shared_paths=["ops-transformer/grouped_a4w4_quant_tiling.cpp"])
        self.assertTrue(r.passed, f"共享路径被误判为泄漏: {r.leaked_tokens}")

    def test_common_chinese_prose_not_leak(self):
        """自然语言共现是常态，不该报泄漏——否则门永远过不了。"""
        payload = "请你分析这个算子的实现，给出证据和结论，注意代码位置。"
        doc = "本节分析算子实现，给出证据与结论，标注代码位置。"
        r = eo.independence_check(payload, doc)
        self.assertTrue(r.passed, f"普通中文措辞被判泄漏: {r.leaked_tokens}")

    def test_shared_technical_terms_not_leak(self):
        """两侧都出现的通用术语（同步协议/尾块/核间切分）不该判泄漏。"""
        payload = "请分析同步协议与尾块处理，说明核间切分方式。"
        doc = "同步协议一节说明尾块处理与核间切分的实现。"
        r = eo.independence_check(payload, doc)
        self.assertTrue(r.passed,
                        f"通用术语被判泄漏: {r.leaked_tokens} / {r.leaked_phrase}")

    def test_chinese_conclusion_leak_caught_by_phrase(self):
        """中文形式的结论泄漏，标识符检查抓不到，靠长子串兜底。"""
        doc = "经分析，最后一个 tile 之后多余的等待没有对应的发布方，AIC 会永久阻塞。"
        payload = "请注意排查：最后一个 tile 之后多余的等待没有对应的发布方。"
        r = eo.independence_check(payload, doc)
        self.assertFalse(r.passed, "中文结论泄漏未被拦住")
        self.assertTrue(r.leaked_phrase, "应报出泄漏短语")

    def test_long_shared_path_not_phrase_leak(self):
        """很长的共享路径不该被长子串检查误判。"""
        p = "ops-transformer_A4W4/gmm/grouped_matmul/op_kernel/arch35/qgmm_a4w4_kernel.h"
        payload = f"定位起点：{p}"
        doc = f"证据 {p}:120-130 [符号: Foo]"
        r = eo.independence_check(payload, doc, shared_paths=[p])
        self.assertTrue(r.passed,
                        f"共享路径被误判: {r.leaked_tokens} / {r.leaked_phrase}")

    def test_phrase_check_can_be_disabled(self):
        doc = "最后一个 tile 之后多余的等待没有对应的发布方，AIC 会永久阻塞。"
        payload = "请注意：最后一个 tile 之后多余的等待没有对应的发布方。"
        r = eo.independence_check(payload, doc, check_phrase=False)
        self.assertTrue(r.passed)


class TestSummarize(unittest.TestCase):
    def test_counts_add_up(self):
        pairs = [
            eo.Pair("§10", "同址", None, None, 1.0, "low", "同解"),
            eo.Pair("§10", "同址", None, None, 0.5, "high", "异解"),
            eo.Pair("§10", "异址", None, None, 0.0, "high", "待判"),
            eo.Pair("§10", "单边", None, None, 0.0, "mid", "待判"),
        ]
        s = eo.summarize(pairs)
        self.assertEqual(s["total"], 4)
        self.assertEqual(s["priority"]["high"], 2)
        self.assertEqual(s["locus"]["同址"], 2)
        self.assertEqual(sum(s["priority"].values()), s["total"])
        self.assertEqual(sum(s["locus"].values()), s["total"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
