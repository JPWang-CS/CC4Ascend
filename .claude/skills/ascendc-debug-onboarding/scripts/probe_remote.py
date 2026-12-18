#!/usr/bin/env python3
"""P1 交互式配置探测器：问一步，验一步。

与"填模板"的关键区别：算子侧**知道答案但不知道你要问什么**。所以流程是
先自动找 → 找到候选给确认（带逃生口）→ 找不到才开口问，然后立刻真机验。

executor 是注入的接口——测试时注入假响应，本机就能跑完整流程，不接真机。
这与既有 `perf_opt_loop.py`「纯决策核心，依赖注入，可本机测」同一模式。
"""

from __future__ import annotations

import json
import re
import sys
import unicodedata
from dataclasses import dataclass, field, asdict
from typing import Any, Callable, Iterable, Protocol, Sequence


# ---------------------------------------------------------------- 执行接口

@dataclass
class ExecResult:
    rc: int = 0
    stdout: str = ""
    stderr: str = ""

    @property
    def ok(self) -> bool:
        return self.rc == 0

    @property
    def text(self) -> str:
        return f"{self.stdout}\n{self.stderr}"


class Executor(Protocol):
    def run(self, cmd: str, timeout: int = 60) -> ExecResult: ...


class FakeExecutor:
    """测试用：按正则注册响应。未命中的命令返回"命令不存在"。

    还记录调用序列，便于断言"探测器有没有在该验的地方真的去验"。
    """

    def __init__(self) -> None:
        self._rules: list[tuple[re.Pattern[str], ExecResult | Callable[[str], ExecResult]]] = []
        self.calls: list[str] = []

    def on(self, pattern: str, result: ExecResult | Callable[[str], ExecResult]) -> "FakeExecutor":
        self._rules.append((re.compile(pattern), result))
        return self

    def run(self, cmd: str, timeout: int = 60) -> ExecResult:
        self.calls.append(cmd)
        for rx, res in self._rules:
            if rx.search(cmd):
                return res(cmd) if callable(res) else res
        return ExecResult(127, "", f"bash: command not found: {cmd.split()[0]}")


# ---------------------------------------------------------------- 诊断规则库

@dataclass
class CausalityRule:
    pattern: str
    cause: str
    remedy: str        # 供 agent 自动重试一次的补救命令模板；空串表示无法自修

    def matches(self, text: str) -> bool:
        return bool(re.search(self.pattern, text, re.IGNORECASE))


# 这些映射不该每次让人猜。可增量补充；未命中的落 unknown_failures.jsonl，
# 由 skill 维护者人工合入。
DEFAULT_CAUSALITY: list[CausalityRule] = [
    CausalityRule(r"ImportError:\s*libhccl\.so|libascendcl\.so.*cannot open",
                  "没有 source CANN 环境", "{env_setup}"),
    CausalityRule(r"ASCConfig\.cmake|Could not find a package configuration file.*ASC",
                  "没有 source CANN 环境（cmake 找不到 CANN 包）", "{env_setup}"),
    CausalityRule(r"CMakeCache\.txt.*does not match|is different from the source",
                  "build 目录来自复制，CMakeCache 指向旧路径", ""),
    CausalityRule(r"No such file or directory.*build\.sh",
                  "编译脚本路径不对", ""),
    CausalityRule(r"Permission denied.*\.run",
                  "run 包没有执行权限", "chmod +x {run_pkg}"),
]


# ---------------------------------------------------------------- 失败分类

SELF_FIX = "self_fix"        # agent 自修（仅限规则库里的已知因果，重试一次）
ASK_USER = "ask_user"        # 回该项重问
STOP_REPORT = "stop_report"  # 停下报告（不是 agent 能修的）
HARD_BLOCK = "hard_block"    # 硬阻断

# 明确不是 agent 能修的
NOT_AGENT_FIXABLE = [
    (r"ascend-toolkit.*not found|CANN.*未安装|no such file.*set_env\.sh",
     "CANN 环境缺失"),
    (r"Cannot connect to the Docker daemon|No such container",
     "容器不存在或未启动"),
]

# 算子侧代码自身编译错误——不该重试，直接报告让他们改自己的代码
OWN_CODE_COMPILE_ERROR = (
    r"error:.*(?:was not declared|no member named|no matching function|"
    r"expected .* before|redefinition of)")


@dataclass
class StepResult:
    name: str
    ok: bool
    action: str = ""            # 失败时的处置类别
    cause: str = ""
    detail: str = ""
    retried: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


def classify_failure(text: str, rules: Sequence[CausalityRule]) -> tuple[str, str, str]:
    """返回 (处置类别, 原因, 补救模板)。

    顺序有讲究：先判"不是 agent 能修的"，再判已知因果，
    最后区分"算子侧自己的编译错误"与"我们的配置错"。
    """
    for pat, cause in NOT_AGENT_FIXABLE:
        if re.search(pat, text, re.IGNORECASE):
            return STOP_REPORT, cause, ""

    for r in rules:
        if r.matches(text):
            return (SELF_FIX if r.remedy else STOP_REPORT), r.cause, r.remedy

    if re.search(OWN_CODE_COMPILE_ERROR, text, re.IGNORECASE):
        return STOP_REPORT, "算子侧代码自身编译错误，不是配置问题", ""

    return ASK_USER, "未知失败", ""


# ---------------------------------------------------------------- 候选确认

# 唯一的输入口。文案本身就是给用户的底层提示——它要同时说清"给线索"和"聊"
# 两种用法，所以合成一句。
#
# 2026-08-03 从两个逃生口（"我给你提示" / "我直接给路径"）合并而来：
# 在用户眼里那两项与工具自动附带的「其他」是三个重复入口，他得先分辨自己
# 这句话算哪一类才能动手。合并后他想说什么说什么，分类是**我的活**。
ESCAPE_TYPE = "都不对，你给我提示，或者交互"

# 候选上限。**这是上限不是配额**——只搜到 2 个就给 2 个，凑数会造出假选项。
MAX_CANDIDATES = 3


@dataclass
class CandidateQuestion:
    """一次候选确认。字段对应 `references/handoff-protocol.md` 的对话框三段。

    `label` 只够填左栏。右框要放**具体内容**（真实路径、命中特征、行数），
    后果要单独说明——所以 `previews` / `consequences` 与候选按下标对齐，
    缺项时优雅退化为空，不强制填满。
    """

    field_name: str
    prompt: str
    candidates: list[str]
    # 现状行：停在哪 + 已确认了什么（带证据）。协议规定这条不能省。
    #
    # 多轮时 `confirmed` 要写清**这一轮变了什么**（「上轮你说在 arch35 下面，
    # 我重搜了该目录，找到 2 个」），否则用户不知道自己那句话有没有被听进去。
    status: str = ""
    confirmed: str = ""
    round_no: int = 1
    # 与 candidates 同下标；长度不足的部分按空处理
    previews: list[str] = field(default_factory=list)
    consequences: list[str] = field(default_factory=list)

    def options(self) -> list[str]:
        """候选（至多 3 个）+ 唯一的输入口。

        不允许 agent 在候选不确定时自己挑一个往下走——
        `pre_analysis.md:138` 原规定是"零个或多个候选就停止并报告"，
        这里升级成"停止 → 回退再问"。

        **只有选中某个候选才算 `resolved`。** 输入口不推进流程，它把这一轮
        退回来重新整理——"确定性结果"因此是一个**选择事件**，不是我判断
        "我们聊明白了"。这条是整个设计的地基：我没有空间自己认定共识达成。
        """
        return list(self.candidates)[:MAX_CANDIDATES] + [ESCAPE_TYPE]

    def preview_of(self, option: str) -> str:
        """某个选项的右框内容。输入口也有——它同样要写明后果。"""
        if option == ESCAPE_TYPE:
            return ("想说什么说什么：一句线索（如「在 arch35 下面」）、指出我问错了、\n"
                    "或者直接给路径——都从这里进来，我来分辨。\n"
                    "\n"
                    "我会按你说的重新整理，再问一轮。**这一轮不推进流程**，\n"
                    "直到你选中上面某个候选为止。\n"
                    "\n"
                    "给路径时我会验证：文件存在 + 含预期符号，然后把它放成候选\n"
                    "让你确认。验不过又坚持，记 verified_by=user_asserted_unverified，\n"
                    "一路带到最终文档标为待确认。")
        try:
            i = self.candidates.index(option)
        except ValueError:
            return ""
        parts = [p for p in (self._at(self.previews, i),
                             self._at(self.consequences, i)) if p]
        return "\n\n".join(parts)

    @staticmethod
    def _at(seq: list[str], i: int) -> str:
        return seq[i] if i < len(seq) else ""

    def render(self, width: int = 46) -> str:
        """没有结构化提问工具时，把对话框画成纯文本。

        与工具渲染同规格（`references/handoff-protocol.md`），所以两条 harness
        路径给用户看到的东西一致——规格只维护一份。
        """
        head = []
        if self.status:
            head.append(self.status)
        if self.confirmed:
            head.append(f"已确认：{self.confirmed}")
        lines = ["\n".join(head), "", self.prompt, ""] if head else [self.prompt, ""]

        opts = self.options()
        box = _box(self.preview_of(opts[0]), width)
        left_w = max((_disp_width(o) for o in opts), default=0) + 6
        for i, opt in enumerate(opts):
            mark = "❯" if i == 0 else " "
            left = f"{mark} {i + 1}. {opt}"
            left += " " * max(0, left_w - _disp_width(left))
            right = box[i] if i < len(box) else " " * (width + 2)
            lines.append(f"{left}{right}")
        for right in box[len(opts):]:
            lines.append(" " * left_w + right)
        return "\n".join(lines)


def _disp_width(s: str) -> int:
    """中日韩字符占两列——不按显示宽度算，框线会歪。"""
    return sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in s)


def _wrap(text: str, width: int) -> list[str]:
    out: list[str] = []
    for para in text.split("\n"):
        cur = ""
        for ch in para:
            if _disp_width(cur) + _disp_width(ch) > width:
                out.append(cur)
                cur = ""
            cur += ch
        out.append(cur)
    return out


def _box(text: str, width: int) -> list[str]:
    body = _wrap(text, width - 2) if text else [""]
    top = "┌" + "─" * width + "┐"
    bot = "└" + "─" * width + "┘"
    mid = ["│ " + ln + " " * max(0, width - 2 - _disp_width(ln)) + " │" for ln in body]
    return [top, *mid, bot]


def resolve_candidate(question: CandidateQuestion, answer: str) -> tuple[str, str]:
    """返回 (状态, 值)。状态 ∈ {resolved, need_input, reorganize, invalid}

    只有 `resolved` 推进流程。`reorganize` 带着用户输入退回本轮，
    重新整理后再问——循环由**人**推动，他不再输入就停，不存在 agent 自转。
    """
    if answer in question.candidates:
        return "resolved", answer
    if answer == ESCAPE_TYPE:
        # 点了输入口但还没打字
        return "need_input", ""
    if answer and answer.strip():
        # 自由输入：可能是线索、纠正我问错了、或者直接给路径
        return "reorganize", answer.strip()
    return "invalid", ""


def classify_input(text: str) -> str:
    """自由输入归到哪一类：`path` / `hint`。

    **只做机械判断，agent 可以推翻。** 第三类「我问错了」——用户纠正的是
    问题本身而不是候选——没法靠形态识别，得靠读懂他说什么；这里不假装能判，
    由 agent 结合上下文决定是否改写问题再问。

    实证过的例子：「该项目 A4W4 NZ 路径需要调试的代码存在于 arch35 目录」
    形态上是 hint，实质是推翻了整条追踪链。机械分类给起点，不给结论。
    """
    t = (text or "").strip()
    if not t:
        return "hint"
    looks_like_path = ("/" in t or "\\" in t) and re.search(r"\.\w{1,6}(\s|$)", t)
    return "path" if looks_like_path and len(t.split()) <= 2 else "hint"


def must_reframe(previous: Sequence[str], current: Sequence[str]) -> bool:
    """这一轮是不是又端回了同一组候选。

    唯一的死循环风险：我搜不出新东西，于是每轮重复同样的候选，用户被困在
    "输入 → 同样三个 → 再输入"里，除了放弃没有出口。命中时**必须明说
    「我搜不出新的了」并改变提供的东西**（转成让他给路径，或停下报告），
    不能装作还在重搜。
    """
    return bool(previous) and list(previous) == list(current)


# ---------------------------------------------------------------- 仓库对齐

@dataclass
class RepoAlignment:
    status: str            # aligned | missing | drifted | need_baseline
    missing: list[str] = field(default_factory=list)
    drifted: list[str] = field(default_factory=list)
    note: str = ""


def check_repo_alignment(
    ex: Executor,
    workdir: str,
    local_repos: Sequence[str],
    expected_commits: dict[str, str] | None = None,
) -> RepoAlignment:
    """2b：以本地为准查远端。

    bridge 的 snapshot 机制假设工作区可整个上传（CV 的 current_task/ 很小），
    算子侧不行——单仓就 299M，还有 third_party 离线包。所以远端仓库必须
    本来就在。这是**替代 bridge 的初始化路径**，不是补充。

    缺失时 **agent 不自己 clone**：大仓库需要凭据和网络、离线包搞不定、
    而且是在别人环境做写操作。告知比代劳安全。
    """
    if not local_repos:
        return RepoAlignment("need_baseline", note="本地无源码快照，需先建立基线")

    missing, drifted = [], []
    for repo in local_repos:
        r = ex.run(f"test -d {workdir}/{repo} && echo EXIST")
        if "EXIST" not in r.stdout:
            missing.append(repo)
            continue
        if expected_commits and repo in expected_commits:
            c = ex.run(f"git -C {workdir}/{repo} rev-parse HEAD")
            actual = c.stdout.strip()
            if actual and actual != expected_commits[repo]:
                drifted.append(f"{repo}: 期望 {expected_commits[repo][:9]}，"
                               f"实际 {actual[:9]}")

    if missing:
        return RepoAlignment("missing", missing=missing,
                             note="远端缺少这些仓库，请先在远端配置；agent 不代为 clone")
    if drifted:
        return RepoAlignment("drifted", drifted=drifted,
                             note="远端与本地基线不一致，需裁决：重做本地快照还是要求远端对齐")
    return RepoAlignment("aligned", note="仓库存在且 commit 一致")


# ---------------------------------------------------------------- 闸门

GATE_BASELINE_PASS = "baseline_pass"
GATE_REPRO_ONLY = "repro_only"


@dataclass
class GateResult:
    gate: str | None
    evidence_strength: str | None
    ok: bool
    note: str


def decide_gate(
    has_passing_case: bool,
    baseline_runs: Sequence[bool] | None = None,
    repro_signatures: Sequence[str] | None = None,
    min_repro: int = 3,
) -> GateResult:
    """闸门自适应。

    有能过的 case → 跑基线；**跑不过不要静默降级**（可能环境没配对，
    也可能他记错了哪个 case 能过），停下确认。
    没有 → 要求故障连续 min_repro 次签名一致；做不到是硬停，
    因为间歇性故障会让后面每一轮 debug 都是噪声。
    """
    if has_passing_case:
        runs = list(baseline_runs or [])
        if not runs:
            return GateResult(None, None, False, "声明有可过 case，但未提供基线运行结果")
        if all(runs):
            return GateResult(GATE_BASELINE_PASS, "strong", True,
                              f"基线 {len(runs)} 次全过，可作为修复前参照")
        return GateResult(None, None, False,
                          "声明能过的 case 实际未通过——停下确认，不静默降级为 repro_only")

    sigs = list(repro_signatures or [])
    if len(sigs) < min_repro:
        return GateResult(None, None, False,
                          f"复现样本不足：{len(sigs)}/{min_repro}")
    if len(set(sigs)) == 1:
        return GateResult(GATE_REPRO_ONLY, "degraded", True,
                          f"故障 {len(sigs)} 次签名一致；无已知好的参照系，"
                          f"后续不能做 A/B 对比")
    return GateResult(None, None, False,
                      f"故障签名不稳定（{len(set(sigs))} 种），"
                      f"必须先确定复现条件——否则每轮 debug 都是噪声")


# ---------------------------------------------------------------- 装包前置门

@dataclass
class InstallGuard:
    current_hash: str
    current_mtime: str
    target_path: str
    acknowledged: bool = False

    def rollback_manifest(self, run_pkg: str) -> dict:
        """不承诺自动回滚——run 包安装脚本可能改动多处，自动"恢复"本身
        也是写操作，失败时会让状态更糟。这里记录的是**让人能自己恢复
        所需的信息**。"""
        return {
            "overwritten_target": self.target_path,
            "previous_sha256": self.current_hash,
            "previous_mtime": self.current_mtime,
            "installed_from": run_pkg,
            "note": "本清单仅供人工恢复，工具不提供自动回滚",
        }


def prepare_install(ex: Executor, target_so: str, target_path: str) -> InstallGuard:
    h = ex.run(f"sha256sum {target_so}").stdout.split()[:1]
    m = ex.run(f"stat -c %y {target_so}").stdout.strip()
    return InstallGuard(h[0] if h else "", m, target_path)


# ---------------------------------------------------------------- 探测编排

PROBE_STEPS = (
    "1_reachable", "2_container", "2b_repo_align", "3_source_commit",
    "4_cann_env", "5_build", "6_install", "7_runtime_path", "8_test_script",
)

# 编译前要给算子侧的预期时间（秒），按实测量级给
DEFAULT_TIME_HINTS = {"5_build": 360, "8_test_script": 120}


class Prober:
    def __init__(self, ex: Executor, causality: Sequence[CausalityRule] | None = None):
        self.ex = ex
        self.causality = list(causality or DEFAULT_CAUSALITY)
        self.results: list[StepResult] = []
        self.unknown_failures: list[dict] = []

    def verify(self, step: str, cmd: str, expect: str | None = None,
               env_setup: str = "", allow_retry: bool = True) -> StepResult:
        """跑一条验证命令。失败时按三类退法处理，已知因果自动重试一次。"""
        r = self.ex.run(cmd)
        if r.ok and (expect is None or re.search(expect, r.text)):
            res = StepResult(step, True)
            self.results.append(res)
            return res

        action, cause, remedy = classify_failure(r.text, self.causality)

        if action == SELF_FIX and allow_retry and remedy:
            fixed_cmd = f"{remedy.format(env_setup=env_setup, run_pkg='')} && {cmd}"
            r2 = self.ex.run(fixed_cmd)
            if r2.ok and (expect is None or re.search(expect, r2.text)):
                res = StepResult(step, True, cause=cause, retried=True,
                                 detail="命中已知因果，自动补救后通过")
                self.results.append(res)
                return res
            action = ASK_USER
            cause = f"{cause}（自动补救未生效）"

        if action == ASK_USER and cause == "未知失败":
            self.unknown_failures.append({"step": step, "cmd": cmd,
                                          "excerpt": r.text.strip()[-400:]})

        res = StepResult(step, False, action=action, cause=cause,
                         detail=r.text.strip()[-400:])
        self.results.append(res)
        return res

    def time_hint(self, step: str, hints: dict[str, int] | None = None) -> str:
        h = dict(DEFAULT_TIME_HINTS)
        h.update(hints or {})
        sec = h.get(step)
        if not sec:
            return ""
        return f"这一步预计 {sec // 60} 分 {sec % 60} 秒左右，首次可能更久"

    def summary(self) -> dict:
        done = {r.name for r in self.results if r.ok}
        return {
            "completed": sorted(done),
            "pending": [s for s in PROBE_STEPS if s not in done],
            "failures": [r.to_dict() for r in self.results if not r.ok],
            "unknown_failures": self.unknown_failures,
            "all_passed": all(s in done for s in PROBE_STEPS),
        }


# ---------------------------------------------------------------- CLI

def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(
        description="P1 配置探测器（本 CLI 仅做规则自检，不连远端）")
    ap.add_argument("--selftest", action="store_true", help="用假执行器跑一遍全流程")
    args = ap.parse_args(argv)

    if not args.selftest:
        ap.print_help()
        return 0

    ex = (FakeExecutor()
          .on(r"hostname", ExecResult(0, "npu-host-01"))
          .on(r"test -d .*ops-tensor", ExecResult(0, "EXIST"))
          .on(r"rev-parse", ExecResult(0, "408ad4cbf6b528f62a05e87f3e899dbc531d5aea")))
    p = Prober(ex)
    p.verify("1_reachable", "hostname", expect="npu-host")
    align = check_repo_alignment(
        ex, "/workspace/example/wk", ["ops-tensor"],
        {"ops-tensor": "408ad4cbf6b528f62a05e87f3e899dbc531d5aea"})
    print(json.dumps({"probe": p.summary(), "align": asdict(align)},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
