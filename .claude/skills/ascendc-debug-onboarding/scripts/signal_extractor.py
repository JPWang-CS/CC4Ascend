#!/usr/bin/env python3
"""把算子侧测试脚本的原始输出规整成 failure-classifier 认识的信号集。

设计要点：**不改 classifier 的判据，只在它前面加一层信号提取。**

classifier 的 Decision Table 里，`runtime_error`（AI Core Error / illegal
read / OOB / coredump）和 `timeout_hang`（timeout / hang / 507014）两行是
完全通用的昇腾运行时信号，与工作流无关。耦合的不是分类逻辑，是**信号的
载体格式**——CV 用 run_accuracy.py 的结构化 verdict，算子侧用自己脚本的
stdout。

解析规则不是猜的，是 P1 阶段拿真实输出标定出来的，存在
`debug_target.json` 的 `result_parsing` 字段里。
"""

from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass, field, asdict
from typing import Any, Iterable, Sequence


# ---------------------------------------------------------------- 默认规则

# 这些是昇腾运行时的通用信号，与具体算子工程无关，作为兜底默认。
# 项目可以在 debug_target.json 里覆盖或追加。
DEFAULT_RULES: dict[str, Any] = {
    "pass_when": {"rc": 0, "stdout": r"ALL PASSED|Results:\s*\d+\s*passed,\s*0\s*failed"},
    "error_codes": r"\b(50[0-9]{4})\b",
    "timeout_signal": (r"aicore timeout|AclrtSynchronizeDeviceWithTimeout|"
                       r"\btimeout\b|\bhang\b|deadlock"),
    # hang 的真实特征是**输出缺失**，不是输出了某个词。
    #
    # 实测：注入一个跨核 flag 失配后，进程挂死、被外部 timeout(1) 杀掉，
    # 日志里只有启动行，没有任何 "timeout" 字样。只靠关键词会判成 UNKNOWN，
    # 路由到 stop_and_report——而正确路由是 execution_debug / timeout_hang。
    #
    # 两条结构性判据：
    #   timeout_rc        外部超时工具的退出码（GNU timeout 用 124）
    #   started_marker    脚本确实启动了某个 case
    #   completion_marker 跑完必然出现的终态行
    # 「started 出现而 completion 缺失」= 中途挂死。
    "timeout_rc": [124, 137],
    "started_marker": r"^\[RUN\]|^\[CASE\]|Running case",
    "completion_marker": r"^\[SUMMARY\]|ALL PASSED|Results:\s*\d+\s*passed",
    "memory_signal": (r"illegal read|illegal write|out of bounds|\bOOB\b|"
                      r"misaligned|Multi-core Overwrite|dirty data|uninitialized"),
    # 含进程级崩溃：A4W4 iteration16 就是"数值全过但 RC=139"，
    # 那是 teardown 崩溃，不是精度问题，必须能被识别成 runtime error。
    "coredump_signal": (r"\.dumpi\b|err_pc|pc_start|error_device|\bplog\b|\batrace\b|"
                        r"Segmentation fault|core dumped|\bSIGSEGV\b|\bSIGABRT\b|"
                        r"Aborted|double free|stack smashing"),
    "build_fail": (r"\[ERROR\]|Build failed|error:|undefined reference|"
                   r"No such file or directory|CMake Error"),
    "contract_signal": (r"MODEL_CONTRACT_ERROR|invalid argument|Invalid_Argument|"
                        r"shape mismatch|dtype mismatch|参数不匹配"),
    "nan_inf": r"\bnan\b|\binf\b|-inf",
    "mismatch": {
        "error_ratio": r"error_ratio[=:\s]+([0-9.eE+-]+)",
        "bad_count": r"bad_count[=:\s]+(\d+)",
        "max_abs": r"max_abs(?:_error)?[=:\s]+([0-9.eE+-]+)",
        "pass_rate": r"pass_rate[=:\s]+([0-9.]+)",
        "failed_count": r"(\d+)\s+failed",
        "failed_cases": r"\[(\d+)/\d+\][^\n]*?(?:FAIL|failed)",
    },
}

# 规范化后的 verdict 取值。与 CV 的五个 verdict 对齐，另加两个算子侧才有的。
VERDICT_PASS = "PASS"
VERDICT_CONTRACT = "CONTRACT_ERROR"          # ← CV 的 MODEL_CONTRACT_ERROR
VERDICT_BUILD_FAIL = "BUILD_FAIL"            # ← 新增
VERDICT_TIMEOUT = "TIMEOUT"                  # ← 新增（CV 由 evaluator 超时体现）
VERDICT_RUNTIME_ERROR = "RUNTIME_ERROR"      # ← 新增
VERDICT_FAIL_CUSTOM = "FAIL_CUSTOM"          # ← 与 CV 同名
VERDICT_BASELINE_DIVERGENCE = "BASELINE_DIVERGENCE"  # ← CV 的 WARNING_BASELINE_DIVERGENCE
VERDICT_UNKNOWN = "UNKNOWN"

# verdict → classifier 的 (failure_class, execution_subtype, strategy)
ROUTE_TABLE: dict[str, tuple[str, str, str]] = {
    VERDICT_CONTRACT:             ("contract", "none", "contract_fix"),
    VERDICT_BUILD_FAIL:           ("compile_build", "none", "compile_build_debug"),
    VERDICT_TIMEOUT:              ("execution", "timeout_hang", "execution_debug"),
    VERDICT_RUNTIME_ERROR:        ("execution", "runtime_error", "execution_debug"),
    VERDICT_BASELINE_DIVERGENCE:  ("baseline_divergence_warning", "none", "accept_with_warning"),
    VERDICT_FAIL_CUSTOM:          ("precision", "none", "precision_debug"),
    VERDICT_UNKNOWN:              ("unknown", "none", "stop_and_report"),
    VERDICT_PASS:                 ("none", "none", "none"),
}


# ---------------------------------------------------------------- 数据结构

@dataclass
class Signals:
    rc: int = 0
    verdict: str = VERDICT_UNKNOWN
    error_codes: list[str] = field(default_factory=list)
    timeout: bool = False
    memory_signals: list[str] = field(default_factory=list)
    coredump_signals: list[str] = field(default_factory=list)
    build_signals: list[str] = field(default_factory=list)
    contract_signals: list[str] = field(default_factory=list)
    nan_inf: bool = False
    truncated: bool = False
    mismatch: dict[str, float] = field(default_factory=dict)
    failed_cases: list[str] = field(default_factory=list)
    confidence: str = "high"
    signals: list[str] = field(default_factory=list)   # 人可读的命中说明
    raw_excerpt: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Route:
    failure_class: str
    execution_subtype: str
    strategy: str
    confidence: str
    reason: str


# ---------------------------------------------------------------- 工具

def _merge_rules(rules: dict | None) -> dict:
    """项目规则覆盖默认规则。mismatch 子表逐键合并，不整体替换。"""
    out = json.loads(json.dumps(DEFAULT_RULES))
    if not rules:
        return out
    for k, v in rules.items():
        if k == "mismatch" and isinstance(v, dict):
            out["mismatch"].update(v)
        elif k == "pass_when" and isinstance(v, dict):
            out["pass_when"].update(v)
        else:
            out[k] = v
    return out


def _findall(pattern: str | None, text: str) -> list[str]:
    if not pattern:
        return []
    try:
        rx = re.compile(pattern, re.IGNORECASE | re.MULTILINE)
    except re.error:
        return []
    out: list[str] = []
    for m in rx.finditer(text):
        out.append(m.group(1) if m.groups() else m.group(0))
    # 去重保序
    seen: set[str] = set()
    uniq = []
    for x in out:
        if x not in seen:
            seen.add(x)
            uniq.append(x)
    return uniq


def _search_float(pattern: str | None, text: str) -> float | None:
    vals = _findall(pattern, text)
    for v in vals:
        try:
            return float(v)
        except ValueError:
            continue
    return None


def _excerpt(text: str, limit: int = 400) -> str:
    """取最后一段非空内容作为摘录。错误通常在尾部。"""
    lines = [ln for ln in text.splitlines() if ln.strip()]
    tail = "\n".join(lines[-12:])
    return tail[-limit:] if len(tail) > limit else tail


# ---------------------------------------------------------------- 提取

def extract(
    stdout: str,
    stderr: str = "",
    rc: int = 0,
    rules: dict | None = None,
    known_failures: Iterable[str] | None = None,
) -> Signals:
    """把原始输出规整成信号集。

    `known_failures` 是算子侧声明的已知 FAIL case（编号或标识），
    用于把"失败集中在已知数值边界"识别成 golden 可疑而非 kernel bug。
    """
    r = _merge_rules(rules)
    text = f"{stdout}\n{stderr}"

    sig = Signals(rc=rc, raw_excerpt=_excerpt(text))

    sig.error_codes = _findall(r.get("error_codes"), text)
    sig.timeout = bool(_findall(r.get("timeout_signal"), text))

    # 结构性 hang 判据：外部超时退出码，或「启动了但没跑完」
    if rc in (r.get("timeout_rc") or []):
        sig.timeout = True
        sig.signals.append(f"外部超时退出码 rc={rc}")
    started = bool(_findall(r.get("started_marker"), text))
    finished = bool(_findall(r.get("completion_marker"), text))
    if started and not finished:
        sig.timeout = True
        sig.truncated = True
        sig.signals.append("输出中途截断：有启动标记、无完成标记 → 挂死")
    sig.memory_signals = _findall(r.get("memory_signal"), text)
    sig.coredump_signals = _findall(r.get("coredump_signal"), text)
    sig.build_signals = _findall(r.get("build_fail"), text)
    sig.contract_signals = _findall(r.get("contract_signal"), text)
    sig.nan_inf = bool(_findall(r.get("nan_inf"), text))

    mm = r.get("mismatch", {})
    for key in ("error_ratio", "max_abs", "pass_rate"):
        v = _search_float(mm.get(key), text)
        if v is not None:
            sig.mismatch[key] = v
    for key in ("bad_count", "failed_count"):
        v = _search_float(mm.get(key), text)
        if v is not None:
            sig.mismatch[key] = int(v)
    sig.failed_cases = _findall(mm.get("failed_cases"), text)

    sig.verdict, sig.confidence, why = _decide_verdict(sig, r, text, known_failures)
    sig.signals = why
    return sig


def _metrics_indicate_pass(sig: Signals) -> bool:
    """在场的数值指标是否全部表示"通过"。

    缺失的指标不参与判断——只看拿到的那些。若一个指标都没拿到，返回 False
    （没有证据说明通过）。
    """
    checks = {
        "error_ratio": lambda v: v == 0,
        "bad_count": lambda v: v == 0,
        "failed_count": lambda v: v == 0,
        "pass_rate": lambda v: v >= 100.0,
        "max_abs": lambda v: v == 0,
    }
    seen = False
    for key, ok in checks.items():
        if key in sig.mismatch:
            seen = True
            if not ok(sig.mismatch[key]):
                return False
    if sig.failed_cases:
        return False
    return seen


def _pass_matched(rules: dict, text: str, rc: int) -> bool:
    pw = rules.get("pass_when") or {}
    if "rc" in pw and rc != pw["rc"]:
        return False
    pat = pw.get("stdout")
    if pat and not _findall(pat, text):
        return False
    return True


def _decide_verdict(
    sig: Signals,
    rules: dict,
    text: str,
    known_failures: Iterable[str] | None,
) -> tuple[str, str, list[str]]:
    """按 failure-classifier.md 的优先级顺序判定。

    优先级（L26-38，一字未改，只是换了信号来源）：
      1. contract 失败
      2. 编译/构建/链接/import 失败
      3. timeout / hang / 507014
      4. AI Core Error / 非法地址 / coredump / 运行时快速异常
      5. baseline divergence（接受并停止）
      6. 数值 mismatch
      7. performance-only（本 skill 不覆盖）
    """
    why: list[str] = []

    # 有 mismatch 指标 = 命令正常返回且产出了数值结论
    has_metrics = bool(sig.mismatch) or bool(sig.failed_cases)

    # ---- 1 contract
    if sig.contract_signals:
        why.append(f"contract 信号: {sig.contract_signals[:3]}")
        return VERDICT_CONTRACT, "high", why

    # ---- 2 build
    # 注意顺序：编译失败时不会有运行期信号，但反过来运行日志里可能出现
    # "error:" 这类词。所以要求 build 信号存在【且】没有运行期证据。
    if sig.build_signals and not (sig.error_codes or sig.timeout or has_metrics):
        why.append(f"构建失败信号: {sig.build_signals[:3]}")
        return VERDICT_BUILD_FAIL, "high", why

    # ---- 3 timeout / hang
    if sig.timeout:
        why.append("挂死/超时" + ("（输出截断）" if sig.truncated else "（关键词命中）"))
        if sig.error_codes:
            why.append(f"错误码: {sig.error_codes}")
        return VERDICT_TIMEOUT, "high", why

    # ---- 4 runtime error
    if sig.memory_signals or sig.coredump_signals:
        why.append(f"内存/coredump 信号: "
                   f"{(sig.memory_signals + sig.coredump_signals)[:3]}")
        return VERDICT_RUNTIME_ERROR, "high", why
    if sig.error_codes and not has_metrics:
        why.append(f"运行时错误码且无数值指标: {sig.error_codes}")
        return VERDICT_RUNTIME_ERROR, "high", why

    # ---- PASS
    if _pass_matched(rules, text, sig.rc):
        why.append("命中 pass_when")
        return VERDICT_PASS, "high", why

    # ---- 5 baseline divergence
    # 重绑定后的触发条件：失败全部落在算子侧声明的已知 FAIL case 上。
    # CV 原义是三向比较证明 golden 与 baseline 都偏，算子侧对应"golden 可疑"。
    kf = {str(x) for x in (known_failures or ())}
    if kf and sig.failed_cases and set(sig.failed_cases).issubset(kf):
        why.append(f"全部失败 case 都在已知 FAIL 清单内: {sorted(set(sig.failed_cases))}")
        return VERDICT_BASELINE_DIVERGENCE, "high", why

    # ---- 指标显示通过但进程非零退出 = 崩溃，不是精度问题
    #
    # A4W4 iteration16 的真实形态：数值报告 PASS 后进程 RC=139。
    # 若按"有指标就走 precision"处理，agent 会去查数值链路——方向全错。
    # 判据：至少有一个指标，且所有在场指标都表示通过，而 rc != 0。
    if has_metrics and sig.rc != 0 and _metrics_indicate_pass(sig):
        why.append(f"数值指标全部通过但 rc={sig.rc}，判为执行期崩溃而非精度问题")
        return VERDICT_RUNTIME_ERROR, "high", why

    # ---- NaN/Inf 歧义（failure-classifier.md L40-44）
    if sig.nan_inf and not has_metrics and not sig.rc:
        why.append("只有 NaN/Inf，无返回码/case id/mismatch 指标")
        return VERDICT_UNKNOWN, "low", why

    # ---- 6 precision
    if has_metrics:
        why.append(f"数值 mismatch 指标: {sorted(sig.mismatch)}")
        if sig.nan_inf:
            why.append("伴随 NaN/Inf，按 precision 处理（有 case 级指标）")
        return VERDICT_FAIL_CUSTOM, "high", why

    # ---- 兜底
    if sig.rc != 0:
        why.append(f"仅有非零返回码 rc={sig.rc}，无可分类信号")
        return VERDICT_UNKNOWN, "low", why

    why.append("无任何失败信号，也未命中 pass_when")
    return VERDICT_UNKNOWN, "low", why


# ---------------------------------------------------------------- 路由

def suggest_route(sig: Signals) -> Route:
    """给出建议路由。**最终裁定仍由 failure-classifier.md 的判据做**——
    本函数只是把信号翻译成 classifier 的字段，便于测试与交叉核对。
    """
    fc, sub, strat = ROUTE_TABLE.get(sig.verdict, ROUTE_TABLE[VERDICT_UNKNOWN])
    reason = "; ".join(sig.signals) if sig.signals else "无信号"
    conf = sig.confidence
    # classifier 的 Confidence Rules：low 时除非用户给了 debug target，
    # 否则选 stop_and_report
    if conf == "low" and strat not in ("stop_and_report", "none"):
        strat = "stop_and_report"
        reason += "；confidence=low，按 classifier 规则改判 stop_and_report"
    return Route(fc, sub, strat, conf, reason)


# ---------------------------------------------------------------- 签名稳定性

def signature(sig: Signals) -> str:
    """失败签名：用于判断多次运行是否指向同一个失效。

    取"类别 + 错误码 + 失败 case 集合"，不含具体数值（数值会抖动）。
    """
    parts = [
        sig.verdict,
        ",".join(sorted(sig.error_codes)),
        ",".join(sorted(set(sig.failed_cases))),
        "mem" if sig.memory_signals else "",
        "core" if sig.coredump_signals else "",
    ]
    return "|".join(parts)


def signature_stable(sigs: Sequence[Signals], min_runs: int = 3) -> tuple[bool, str]:
    """`failure-classifier.md` L111 护栏的泛化版：

    > 签名不一致 ⇒ 一律判为实现 bug。动态失败的 error class 或位置每次都
    > 不同时，说明是实现在试错。

    通用判据：**失败签名不稳定 ⇒ 别下结论，先稳定复现。**
    与 P1 闸门"连续 3 次现象一致"是同一原则。
    """
    if len(sigs) < min_runs:
        return False, f"样本不足：{len(sigs)}/{min_runs} 次"
    sigs_set = {signature(s) for s in sigs}
    if len(sigs_set) == 1:
        return True, f"{len(sigs)} 次运行签名一致：{next(iter(sigs_set))}"
    return False, f"签名不稳定，出现 {len(sigs_set)} 种：{sorted(sigs_set)}"


# ---------------------------------------------------------------- CLI

def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="测试输出 → 规范化信号集")
    ap.add_argument("--stdout", help="stdout 文件；缺省从标准输入读")
    ap.add_argument("--stderr", default="")
    ap.add_argument("--rc", type=int, default=0)
    ap.add_argument("--target", help="debug_target.json，取其 result_parsing")
    args = ap.parse_args(argv)

    out = open(args.stdout, encoding="utf-8").read() if args.stdout else sys.stdin.read()
    err = open(args.stderr, encoding="utf-8").read() if args.stderr else ""

    rules = None
    known: list[str] = []
    if args.target:
        with open(args.target, encoding="utf-8") as f:
            tgt = json.load(f)
        rules = tgt.get("result_parsing")
        known = tgt.get("test_contract", {}).get("known_failures", [])

    sig = extract(out, err, args.rc, rules, known)
    route = suggest_route(sig)
    print(json.dumps({"signals": sig.to_dict(), "suggested_route": asdict(route)},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
