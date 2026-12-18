#!/usr/bin/env python3
"""执行门 G1–G6：把已有纪律从"文档要求"变成"可强制"。

问题不是纪律不够，是纪律没有执行门。现有 spec 每条都要求 agent 自觉遵守，
没有任何机制在违反时拦住它——「写验证事件前不得读代码」谁检查时序？
`knowledge_read` 字段可以随便填；chain log 说"不可假报"但没有比对机制；
7 个 Required Reads 不读也没人拦。

本模块每轮结束跑一次，违规阻断下一轮。
"""

from __future__ import annotations

import difflib
import json
import re
import sys
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Iterable, Sequence


# ---------------------------------------------------------------- 常量

BLOCK = "block"
WARN = "warn"

# cv-fusion-debug-agent.md L77-93 的必读基础集（路径按 build/ 根解析）
REQUIRED_READS = (
    "knowledge/playbooks/ascendc.md",
    "knowledge/index/ascendc_index.md",
    "debug/README.md",
    "debug/failure-classifier.md",
    "debug/debug-state-schema.md",
    "debug/debug-target-contract.md",
    "debug/knowledge-routing.md",
)

STRATEGY_DOC = {
    "compile_build_debug": "debug/compile-build-debugger.md",
    "contract_fix": "debug/compile-build-debugger.md",
    "execution_debug": "debug/execution-debugger.md",
    "precision_debug": "debug/precision-debugger.md",
}

# SB-003：入口流程第 4 步点名「用 adapters/<场景>.md 确认当前 target contract」，
# 但它此前不在任何清单里，于是可以被完全合规地跳过。哪一份由 debug_target.json
# 的 adapter 字段决定，所以门只要求**至少读到一份**，不锁定具体哪份。
ADAPTER_DOCS = (
    "debug/adapters/existing-operator.md",
    "debug/adapters/cv-fusion.md",
)

# SB-002：算子知识面的必读。路径不固定（每个算子一份），从 state 的这些键取。
# 七个 Required Reads 全是**方法论**文档，零项算子知识——已实证 agent 读全七份
# 却从未打开机制文档，在重新推导文档里已有答案的东西。
REQUIRED_CONTEXT_KEYS = ("mechanism_doc", "adapter_doc")

# SB-004：选点位规则在 workflow 文档里，API 参考里没有。只在真的插了桩的那轮校验。
DUMPTENSOR_WORKFLOW_DOC = "debug/dump-tensor-workflow.md"
DUMPTENSOR_MARKERS = ("dumptensor", "dump tensor", "插桩 dump")

# G2：可观测标记。expected_observation 必须能在验证输出里直接看到。
OBSERVABLE_MARKERS = (
    r"\b50\d{4}\b",                       # 错误码
    r"error_ratio|mismatch|pass_rate|bad_count|max_abs",
    r"\bRC\b|return\s*code|退出码|返回码",
    r"timeout|hang|挂死|卡死|超时",
    r"desc\s*=\s*\d+",                    # DumpTensor 点位
    r"出现|消失|不再|变为|变成|从.*变到|由.*变为",
    r"日志|打印|输出|stdout|log",
    r"PASS|FAIL|通过|失败",
)

# G2：空泛措辞黑名单——这些是"猜"的语言特征
VAGUE_PHRASES = (
    "应该会", "可能会好", "大概率能", "试试看", "看看效果", "或许",
    "should work", "probably", "might fix", "let's see", "hopefully",
)

# G3：算数的证据动作。纯读代码不算。
EVIDENCE_ACTION_MARKERS = (
    "dumptensor", "早返回", "early return", "二分", "bisect",
    "插桩", "instrument", "marker", "probe", "探针",
    "日志采集", "打印", "printf", "log capture",
    "stage marker", "反向", "a/b", "ab 对比",
)

G4_SIMILARITY_THRESHOLD = 0.85
G3_MAX_DRY_ROUNDS = 2

# G7：连续这么多轮 search_space_after 没变 ⇒ 做了证据动作但范围没缩小，原地打转。
G7_MAX_SAME_SCOPE_ROUNDS = 3


# ---------------------------------------------------------------- 数据结构

@dataclass
class Violation:
    gate: str
    severity: str
    message: str
    evidence: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class GateReport:
    violations: list[Violation] = field(default_factory=list)

    @property
    def blocked(self) -> bool:
        return any(v.severity == BLOCK for v in self.violations)

    def add(self, gate: str, severity: str, message: str, evidence: str = "") -> None:
        self.violations.append(Violation(gate, severity, message, evidence))

    def to_dict(self) -> dict:
        return {
            "blocked": self.blocked,
            "violations": [v.to_dict() for v in self.violations],
        }


# ---------------------------------------------------------------- chain log

_READ_RE = re.compile(r"\[READ(?:_PRE)?:([^\]]*)\]")


def parse_chain_reads(chain_log: str) -> set[str]:
    """从 chain log 里取出 agent **声称**读过的文件。"""
    out: set[str] = set()
    for m in _READ_RE.finditer(chain_log):
        for piece in re.split(r"[,;]", m.group(1)):
            p = piece.strip()
            if p:
                out.add(_norm(p))
    return out


def _norm(p: str) -> str:
    return p.strip().replace("\\", "/").lstrip("./")


def _tail_match(claimed: str, actual: set[str]) -> bool:
    """声称的路径与实际路径可能一个是相对一个是绝对，用后缀匹配。"""
    return any(a.endswith(claimed) or claimed.endswith(a) for a in actual)


def _prefix_hits(claimed: str, actual: set[str]) -> list[str]:
    """声称的路径是哪些真实路径的**缩写**（文件名被截断）。

    SB-007：agent 把 `evidence/E1_host_shape_narrowing.md` 写成 `evidence/E1`，
    两个方向的后缀匹配都不成立，于是被判"假报"并阻断——而文件确实读过。
    真正的假报是整条路径都对不上，不是文件名写短了；两者必须分开处理，
    否则门会在无假报时阻断，还反向激励 agent 删掉条目去消解告警（=漏报）。
    """
    if not claimed:
        return []
    return [a for a in actual
            if a.startswith(claimed) or ("/" + claimed) in a]


# ---------------------------------------------------------------- G1

def gate_g1_real_reads(
    report: GateReport,
    chain_log: str,
    actual_reads: Iterable[str],
    strategy: str | None = None,
    state: dict | None = None,
    iterations: Sequence[dict] = (),
) -> None:
    """chain log 声称的 READ 与真实 read 调用比对；并校验必读面。

    这道门直击已经发生过的失效：agent 跳过纪律去瞎猜，事后核查发现
    方法论文档里有完整解法，**它根本没读**。

    校验面分四层，缺一层就有一类文档可以被"完全合规地"跳过：
      1. `REQUIRED_READS`      方法论基础集
      2. `ADAPTER_DOCS`        场景 adapter（至少一份）        —— SB-003
      3. `REQUIRED_CONTEXT_KEYS` 算子知识面，路径从 state 取   —— SB-002
      4. strategy 文档及其正文点名的下游文档（按需触发）      —— SB-004
    """
    actual = {_norm(a) for a in actual_reads}
    claimed = parse_chain_reads(chain_log)
    state = state or {}

    fabricated, abbreviated = [], []
    for c in claimed:
        if _tail_match(c, actual):
            continue
        (abbreviated if _prefix_hits(c, actual) else fabricated).append(c)

    if fabricated:
        report.add("G1", BLOCK,
                   f"chain log 声称读了 {len(fabricated)} 个文件，但 transcript 中无对应读取",
                   ", ".join(sorted(fabricated)[:5]))
    if abbreviated:
        # 文件确实读过，只是名字写短了。这是写法问题，不是假报——
        # 用 BLOCK 罚它会把一次合规的收敛误判成违规（SB-007 实证）。
        report.add("G1", WARN,
                   f"chain log 有 {len(abbreviated)} 处路径缩写，"
                   f"READ 字段须写完整文件名（可省目录，不可省文件名）",
                   ", ".join(sorted(abbreviated)[:5]))

    missing = [r for r in REQUIRED_READS if not _tail_match(r, actual)]
    if missing:
        report.add("G1", BLOCK,
                   f"Required Reads 缺 {len(missing)} 个——方法论没加载，"
                   f"后续结论不可信",
                   ", ".join(missing))

    if not any(_tail_match(d, actual) for d in ADAPTER_DOCS):
        report.add("G1", BLOCK,
                   "未读任何场景 adapter——入口流程第 4 步要求用它确认 target contract，"
                   "缺了会误判 verdict 翻译与冻结时序",
                   " | ".join(ADAPTER_DOCS))

    for key in REQUIRED_CONTEXT_KEYS:
        path = (state.get(key) or "").strip()
        if path and not _tail_match(_norm(path), actual):
            report.add("G1", BLOCK,
                       f"未读 state.{key} 指向的算子知识文档——"
                       f"七个 Required Reads 全是方法论，零项算子知识，"
                       f"跳过它等于把预分析的投入整个作废",
                       path)

    if strategy:
        doc = STRATEGY_DOC.get(strategy)
        if doc and not _tail_match(doc, actual):
            report.add("G1", BLOCK,
                       f"strategy={strategy} 但未读对应策略文档", doc)

    if _used_dumptensor(iterations) and not _tail_match(DUMPTENSOR_WORKFLOW_DOC, actual):
        report.add("G1", BLOCK,
                   "插了 DumpTensor 却没读 dump-tensor-workflow.md——"
                   "选点位的规则（producer/consumer 配对、最小样本、先画 stage graph）"
                   "在它里面，API 参考里没有",
                   DUMPTENSOR_WORKFLOW_DOC)


def _used_dumptensor(iterations: Sequence[dict]) -> bool:
    for it in iterations:
        blob = " ".join(str(it.get(k) or "") for k in
                        ("evidence_action", "knowledge_read_summary")).lower()
        if any(m in blob for m in DUMPTENSOR_MARKERS):
            return True
    return False


# ---------------------------------------------------------------- G2

def _is_observable(text: str) -> bool:
    return any(re.search(p, text, re.IGNORECASE) for p in OBSERVABLE_MARKERS)


def _is_vague(text: str) -> bool:
    low = text.lower()
    return any(v.lower() in low for v in VAGUE_PHRASES)


def gate_g2_falsifiable(report: GateReport, iteration: dict) -> None:
    """假设必须可证伪。

    猜测的特征就是**没有明确的可证伪预期**——提个假设、改代码、看看好没好。
    spec 已有 `expected_observation` 字段，只是没强制它有意义。
    填不出"如果我对，我应该看到 X"，这一轮就不算数。
    """
    h = (iteration.get("hypothesis") or "").strip()
    e = (iteration.get("expected_observation") or "").strip()

    if not h:
        report.add("G2", BLOCK, "hypothesis 为空")
    if not e:
        report.add("G2", BLOCK, "expected_observation 为空——无法证伪的假设等于猜测")
        return

    if _is_vague(e):
        report.add("G2", BLOCK,
                   "expected_observation 是空泛措辞，不构成可证伪预期", e)
    elif not _is_observable(e):
        report.add("G2", BLOCK,
                   "expected_observation 不含可在验证输出中直接观测的标记"
                   "（错误码/指标/打印/PASS-FAIL 变化）", e)


# ---------------------------------------------------------------- G3

def _has_evidence_action(iteration: dict) -> bool:
    ea = (iteration.get("evidence_action") or "").strip().lower()
    if not ea:
        return False
    return any(m in ea for m in EVIDENCE_ACTION_MARKERS)


def gate_g3_evidence_action(report: GateReport, iterations: Sequence[dict]) -> None:
    """连续 N 轮只读代码而无实际证据动作 → 强制停。

    对应 cv-fusion-debug-agent.md L203「连续多轮只读代码猜测而不检索知识
    或插入 DumpTensor 证据」，把它从禁令变成可计数的门。
    """
    dry = 0
    for it in iterations:
        if _has_evidence_action(it):
            dry = 0
        else:
            dry += 1
    if dry >= G3_MAX_DRY_ROUNDS:
        last = iterations[-1] if iterations else {}
        report.add("G3", BLOCK,
                   f"连续 {dry} 轮没有实际证据动作（插桩/二分/DumpTensor/日志采集），"
                   f"下一轮必须做证据动作",
                   str(last.get("evidence_action", "")))


# ---------------------------------------------------------------- G4

def _normalize_hyp(text: str) -> str:
    return re.sub(r"\s+", "", (text or "")).lower()


def gate_g4_no_reuse(report: GateReport, iteration: dict,
                     abandoned: Sequence[Any]) -> None:
    """新 hypothesis 不得复用已反证的假设。

    续跑时最容易犯、代价最大的错就是重复已证伪的假设——所以
    `abandoned_hypotheses` 在 RESUME 压缩时必须全量带过来。
    """
    h = _normalize_hyp(iteration.get("hypothesis"))
    if not h:
        return
    for old in abandoned:
        text = old if isinstance(old, str) else (
            old.get("hypothesis") if isinstance(old, dict) else str(old))
        o = _normalize_hyp(text)
        if not o:
            continue
        ratio = difflib.SequenceMatcher(None, h, o).ratio()
        if ratio >= G4_SIMILARITY_THRESHOLD:
            report.add("G4", BLOCK,
                       f"本轮假设与已反证假设相似度 {ratio:.2f}，属于重复劳动",
                       f"新: {iteration.get('hypothesis')} / 旧: {text}")
            return


# ---------------------------------------------------------------- G5

def gate_g5_timeout_context(report: GateReport, state: dict,
                            artifact_root: str | Path,
                            iteration: dict) -> None:
    """timeout/hang 时，没有 timeout_context.md 不许改代码。"""
    cls = state.get("classification", {})
    if cls.get("strategy") != "execution_debug":
        return
    if cls.get("execution_subtype") != "timeout_hang":
        return

    changed = iteration.get("files_changed_before_validation") or []
    if not changed:
        return

    ctx = Path(artifact_root) / "timeout_context.md"
    if not ctx.exists():
        report.add("G5", BLOCK,
                   "timeout_hang 场景下改了代码但没有 timeout_context.md——"
                   "必须先记录卡死现场再动手",
                   str(ctx))
    elif not ctx.read_text(encoding="utf-8").strip():
        report.add("G5", BLOCK, "timeout_context.md 为空", str(ctx))


# ---------------------------------------------------------------- G6

# 扩展名按**长的在前**排列。`json|jsonl` 这个顺序会把 `validation_events.jsonl`
# 截成 `validation_events.json`（正则交替是最左优先，不是最长优先），于是每份
# 报告都会把这个**必需产物**报成"找不到"——G6 因此在每次收尾时误报阻断。
_REF_RE = re.compile(
    r"(?:^|[\s`（(])((?:[\w./\-]+/)?[\w.\-]+\.(?:jsonl|json|log|patch|md|txt))")


def gate_g6_reference_integrity(report: GateReport, final_report_text: str,
                                artifact_root: str | Path,
                                extra_roots: Iterable[str | Path] = ()) -> None:
    """final report 引用的每个证据文件必须能在本地解析到。

    直接防止已经发生过的失效：GMMA4W4 task1 的 final_report 引用了一批
    `iteration*.log`，而那些日志只在远端 /tmp，容器重启即失效——
    交付出去的报告引用了取不到的证据。

    `extra_roots` 是**合法的引用去处**，不是放水：一份好报告会引用方法论文档
    （`adapters/existing-operator.md`）、缺陷登记（`skill_bugs/README.md`）
    这类工程内的真实文件。它们确实可复核，只是不在 `TASK_ROOT` 下；
    把它们判成"无法复核"是误报，而误报会让人直接关掉这道门。
    """
    roots = [Path(artifact_root), *(Path(r) for r in extra_roots)]
    refs = {m.group(1) for m in _REF_RE.finditer(final_report_text)}
    missing = []
    for r in sorted(refs):
        cand = []
        for root in roots:
            cand += [root / r, root / "logs" / Path(r).name,
                     root / "patches" / Path(r).name,
                     root / "evidence" / Path(r).name]
        if not any(c.exists() for c in cand):
            missing.append(r)
    if missing:
        report.add("G6", BLOCK,
                   f"报告引用了 {len(missing)} 个本地找不到的证据文件——"
                   f"交付出去将无法复核",
                   ", ".join(missing[:8]))


# ---------------------------------------------------------------- G7

def gate_g7_search_narrowing(report: GateReport, iterations: Sequence[dict]) -> None:
    """搜索空间必须真的收窄——"做了证据动作"不等于"范围变小了"。

    SB-005：G3 只数"这一轮有没有插桩/二分/打印"，十七个关键词命中任一即过。
    于是"每轮都插桩、但候选集合一样大"、"点位随机游走"、"把猜想包装成
    我插个探针看看"全部合规通过。方法论正文写的是「二分/插点定位 →
    **缩小范围** → 再查矩阵解释」，而「缩小范围」四个字此前无人校验。

    判据故意宽松：只要 `search_space_after` 与上一轮不同就算收窄。真正的
    价值不在判得多准，而在**逼 agent 每轮显式回答"我排除了什么"**——
    这个动作本身就能挡住大部分原地打转。
    """
    if len(iterations) < 2:
        return

    missing = [it.get("iteration") for it in iterations
               if not str(it.get("search_space_after") or "").strip()]
    if missing:
        report.add("G7", WARN,
                   f"{len(missing)} 轮未记录 search_space_after——"
                   f"无法判断搜索空间是否收窄",
                   ", ".join(str(m) for m in missing[:8]))

    prev, streak, worst, worst_scope = None, 1, 1, ""
    for it in iterations:
        cur = _normalize_hyp(str(it.get("search_space_after") or ""))
        if not cur:
            prev, streak = None, 1
            continue
        streak = streak + 1 if prev is not None and cur == prev else 1
        if streak > worst:
            worst, worst_scope = streak, str(it.get("search_space_after"))
        prev = cur

    if worst >= G7_MAX_SAME_SCOPE_ROUNDS:
        report.add("G7", BLOCK,
                   f"连续 {worst} 轮 search_space_after 未变——"
                   f"做了证据动作但范围没缩小，属于原地打转",
                   worst_scope)


# ---------------------------------------------------------------- 编排

def run_gates(
    state: dict,
    chain_log: str = "",
    actual_reads: Iterable[str] = (),
    artifact_root: str | Path = ".",
    final_report_text: str | None = None,
    extra_roots: Iterable[str | Path] = (),
) -> GateReport:
    """跑全部适用的门。返回报告；`blocked` 为真则阻断下一轮。

    **调用方是派发方，不是 subagent 自己。** G1 要拿 transcript 里的真实
    read 调用做输入，而 subagent 取不到自己的 transcript——让它自评等于
    取消 G1（自报正是这道门要抓的东西）。取 `--reads` 用 `extract_reads.py`。
    """
    rep = GateReport()
    iters = state.get("iterations") or []
    cur = iters[-1] if iters else {}
    strategy = (state.get("classification") or {}).get("strategy")

    gate_g1_real_reads(rep, chain_log, actual_reads, strategy, state, iters)
    if cur:
        gate_g2_falsifiable(rep, cur)
        gate_g4_no_reuse(rep, cur, state.get("abandoned_hypotheses") or [])
        gate_g5_timeout_context(rep, state, artifact_root, cur)
    gate_g3_evidence_action(rep, iters)
    gate_g7_search_narrowing(rep, iters)
    if final_report_text is not None:
        gate_g6_reference_integrity(rep, final_report_text, artifact_root,
                                    extra_roots)
    return rep


# ---------------------------------------------------------------- CLI

def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(
        description="debug 执行门 G1–G7（由派发方每轮末运行，不是 subagent 自评）",
        epilog="典型用法：\n"
               "  python3 scripts/extract_reads.py <transcript.jsonl> > reads.txt\n"
               "  python3 scripts/debug_gate.py --state <TASK_ROOT>/debug_state.json \\\n"
               "      --chain-log <TASK_ROOT>/subagent_chain.log \\\n"
               "      --reads reads.txt --artifacts <TASK_ROOT>\n"
               "退出码 1 = 阻断下一轮，须把 violations 回灌给 debug agent。",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--state", required=True, help="debug_state.json")
    ap.add_argument("--chain-log", default="")
    ap.add_argument("--reads", default="", help="真实 read 路径清单文件，一行一个")
    ap.add_argument("--artifacts", default=".")
    ap.add_argument("--final-report", default=None)
    ap.add_argument("--extra-root", action="append", default=[],
                    help="G6 的额外解析根（可重复）。报告引用工程内的方法论文档、"
                         "缺陷登记等真实文件时，它们不在 TASK_ROOT 下但确实可复核")
    args = ap.parse_args(argv)

    state = json.loads(Path(args.state).read_text(encoding="utf-8"))
    chain = Path(args.chain_log).read_text(encoding="utf-8") if args.chain_log else ""
    reads = (Path(args.reads).read_text(encoding="utf-8").splitlines()
             if args.reads else [])
    fr = (Path(args.final_report).read_text(encoding="utf-8")
          if args.final_report else None)

    rep = run_gates(state, chain, reads, args.artifacts, fr, args.extra_root)
    print(json.dumps(rep.to_dict(), ensure_ascii=False, indent=2))
    return 1 if rep.blocked else 0


if __name__ == "__main__":
    sys.exit(main())
