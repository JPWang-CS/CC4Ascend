#!/usr/bin/env python3
"""算子项目的 memory 目录：骨架创建、task 号分配、INDEX 与 RESUME 维护。

memory 结构在设计文档里描述得很细，但**没有任何东西负责把它变出来**。
第一次真机用时 agent 会自己 mkdir 一个，然后 task 编号怎么定、INDEX 什么格式、
RESUME 那 80 行该长什么样——各写各的，跨 task 反哺就废了（读不懂上一个 task
留下的东西）。弱模型上尤其如此。

本模块把这些从"靠 agent 现场发挥"变成"有代码兜"，与 G1–G6 同一个道理。

结构与阈值都是从一次真实的 18 轮 debug（GMM A4W4 task1）反推的，不是拍的：
  - 18 轮迭代、16 个补丁、4 份证据、1409 行 state、17 条验证事件
  - hypothesis 中位 217 字符、最长 345 —— 所以 RESUME 不能逐轮列，
    必须是"已确认根因 / 已排除假设 / 当前活跃"三段式
"""

from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence


# ---------------------------------------------------------------- 常量

RESUME_MAX_LINES = 80
INDEX_MAX_LINES = 30

PROGRESS = "memory/progress"
KNOWLEDGE = "memory/knowledge"

TASK_SUBDIRS = ("patches", "evidence", "logs")

# 本算子记忆的五个文件。名字与 adapters/existing-operator.md 一致。
KNOWLEDGE_FILES = {
    "confirmed_failures.md": "# 已确认的失效模式\n\n"
        "本算子已定位并确认的根因。每条附 task 号与证据链接。\n"
        "源码 commit 变化时，引用了改动文件的条目标记为「待重验」——"
        "不自动作废，但降级为线索。\n",
    "effective_probes.md": "# 有效的定位手段\n\n"
        "哪种探针/二分方式对本算子有效，哪种无效。省下一次次重试的成本。\n",
    "known_failures.md": "# 已知 FAIL case\n\n"
        "算子侧声明的、非 kernel 问题的失败（数值边界、golden 超界等）。\n"
        "signal_extractor 用它把「失败全部落在已知清单内」判成 golden 可疑"
        "而非 kernel bug。\n",
    "mechanism_corrections.md": "# 机制文档的修正记录\n\n"
        "P5 review 中算子侧纠正过的地方。下次预分析时预加载，避免重犯。\n",
}

# env_causality 是 jsonl，schema 与 references/env-causality.md 的规则表对齐——
# 两边不一致，回流路径就是断的。
ENV_CAUSALITY_SCHEMA = {
    "pattern": "错误特征正则",
    "cause": "原因",
    "remedy": "补救命令模板；空串表示无法自修，只能停下报告",
    "seen_in": "首次遇到的 task",
    "verified": "是否真机验证过补救有效",
}


class MemoryError(RuntimeError):
    pass


# ---------------------------------------------------------------- 骨架

def project_root(projects_dir: Path | str, op_name: str) -> Path:
    return Path(projects_dir) / op_name


def init_project(projects_dir: Path | str, op_name: str) -> Path:
    """建 memory 骨架。幂等——已存在的文件不覆盖。"""
    root = project_root(projects_dir, op_name)
    (root / PROGRESS).mkdir(parents=True, exist_ok=True)
    (root / KNOWLEDGE).mkdir(parents=True, exist_ok=True)

    idx = root / PROGRESS / "INDEX.md"
    if not idx.exists():
        idx.write_text(_index_header(op_name), encoding="utf-8")

    for name, header in KNOWLEDGE_FILES.items():
        f = root / KNOWLEDGE / name
        if not f.exists():
            f.write_text(header, encoding="utf-8")

    ec = root / KNOWLEDGE / "env_causality.jsonl"
    if not ec.exists():
        ec.write_text("", encoding="utf-8")

    return root


def _index_header(op_name: str) -> str:
    return (f"# {op_name} —— task 索引\n\n"
            f"新开 task 前先读本文件。每 task 一行，"
            f"上限 {INDEX_MAX_LINES} 行；超了就压缩最早的条目，不要放宽上限。\n\n"
            f"| task | 状态 | 修了什么 | 涉及文件 |\n"
            f"|---|---|---|---|\n")


# ---------------------------------------------------------------- task 号

_TASK_RE = re.compile(r"^task(\d+)$")


def existing_tasks(root: Path) -> list[int]:
    p = root / PROGRESS
    if not p.exists():
        return []
    out = []
    for d in p.iterdir():
        m = _TASK_RE.match(d.name)
        if d.is_dir() and m:
            out.append(int(m.group(1)))
    return sorted(out)


def next_task_id(root: Path) -> int:
    """取现有最大值 +1。**不复用空洞**——task 号一旦用过就不再分配，
    否则 final_report 里的 "task3" 会指向两份不同的东西。"""
    ids = existing_tasks(root)
    return (max(ids) + 1) if ids else 1


def create_task(root: Path, task_id: int | None = None) -> Path:
    tid = task_id if task_id is not None else next_task_id(root)
    d = root / PROGRESS / f"task{tid}"
    if d.exists():
        raise MemoryError(f"task{tid} 已存在，不允许覆盖")
    d.mkdir(parents=True)
    for sub in TASK_SUBDIRS:
        (d / sub).mkdir()
    return d


# ---------------------------------------------------------------- INDEX

def append_index(root: Path, task_id: int, status: str,
                 summary: str, files: Sequence[str] = ()) -> None:
    idx = root / PROGRESS / "INDEX.md"
    if not idx.exists():
        idx.write_text(_index_header(root.name), encoding="utf-8")
    files_s = ", ".join(f"`{f}`" for f in files) or "—"
    line = f"| task{task_id} | {status} | {summary} | {files_s} |\n"

    text = idx.read_text(encoding="utf-8")
    # 同一个 task 重复登记时替换而非追加
    pat = re.compile(rf"^\| task{task_id} \|.*$\n", re.M)
    text = pat.sub(line, text) if pat.search(text) else text + line
    idx.write_text(_trim_index(text), encoding="utf-8")


def _trim_index(text: str) -> str:
    """超行时压缩最早的条目，不放宽上限。

    与 knowledge-routing.md:17「若 L0/L1 过大，修复方式是压缩知识库，
    而不是让调试器少读」同一原则。
    """
    lines = text.splitlines(keepends=True)
    if len(lines) <= INDEX_MAX_LINES:
        return text
    head = [l for l in lines if not l.startswith("| task")]
    rows = [l for l in lines if l.startswith("| task")]
    keep = INDEX_MAX_LINES - len(head) - 1
    if keep < 1 or len(rows) <= keep:
        return text
    dropped = len(rows) - keep
    note = f"| … | | 更早的 {dropped} 个 task 见各自目录 | |\n"
    return "".join(head + [note] + rows[-keep:])


# ---------------------------------------------------------------- RESUME

@dataclass
class ResumeInput:
    task_id: int
    strategy: str
    iteration_count: int
    stall_streak: int
    final_status: str
    confirmed: list[str]          # 已确认根因，形如 "workspace 基址错，应改用 X  it8  已修"
    abandoned: list[str]          # 已反证假设 —— **必须全量**
    active: str                   # 当前活跃假设
    next_step: str
    artifacts: list[str]          # 关键产物，形如 "patches/xxx.patch sha256=..."
    cost: dict[str, Any] | None = None


def build_resume(r: ResumeInput) -> str:
    """生成续跑摘要，硬上限 80 行。

    **`abandoned` 永不压缩。** 其余都能砍——压掉它，新 session 会重复
    已证伪的假设，这是续跑最容易犯、代价最大的错。所以压缩顺序是
    产物 → 已确认根因 → 当前活跃，`abandoned` 永远最后且实际不砍。
    """
    def render(confirmed, artifacts, active) -> list[str]:
        L = [f"# task{r.task_id} 续跑摘要      更新于 iteration {r.iteration_count}", ""]
        L += ["## 当前状态", ""]
        L += [f"strategy={r.strategy}  iteration_count={r.iteration_count}  "
              f"stall_streak={r.stall_streak}  final_status={r.final_status}"]
        if r.cost:
            L += ["", "  ".join(f"{k}={v}" for k, v in r.cost.items())]
        L += ["", "## 已确认根因", ""]
        L += [f"{i}. {c}" for i, c in enumerate(confirmed, 1)] or ["（暂无）"]
        L += ["", "## 已排除的假设（不要重试）", ""]
        L += [f"- {a}" for a in r.abandoned] or ["（暂无）"]
        L += ["", "## 当前活跃假设 / 下一步", ""]
        L += [active, "", r.next_step] if active else [r.next_step]
        L += ["", "## 关键产物", ""]
        L += [f"- {a}" for a in artifacts] or ["（暂无）"]
        return L

    confirmed, artifacts, active = list(r.confirmed), list(r.artifacts), r.active
    lines = render(confirmed, artifacts, active)

    # 逐级压缩，abandoned 不在压缩序列里
    while len(lines) > RESUME_MAX_LINES and len(artifacts) > 1:
        artifacts = artifacts[:-1] + [f"…另有 {len(r.artifacts) - len(artifacts) + 1} 项，见 patches/ 与 evidence/"]
        if len(artifacts) == len(r.artifacts):
            break
        lines = render(confirmed, artifacts, active)

    while len(lines) > RESUME_MAX_LINES and len(confirmed) > 1:
        confirmed = [_shorten(c) for c in confirmed]
        lines = render(confirmed, artifacts, active)
        if len(lines) > RESUME_MAX_LINES:
            confirmed = confirmed[:-1]
            lines = render(confirmed, artifacts, active)

    if len(lines) > RESUME_MAX_LINES and active:
        active = _shorten(active)
        lines = render(confirmed, artifacts, active)

    if len(lines) > RESUME_MAX_LINES:
        raise MemoryError(
            f"RESUME 压缩后仍有 {len(lines)} 行（上限 {RESUME_MAX_LINES}）——"
            f"通常意味着 abandoned_hypotheses 过多（当前 {len(r.abandoned)} 条）。"
            f"它不允许压缩：压掉了新 session 会重复已证伪的假设。"
            f"请改为拆分 task，而不是放宽上限。")

    return "\n".join(lines) + "\n"


def _shorten(s: str, limit: int = 90) -> str:
    s = " ".join(s.split())
    return s if len(s) <= limit else s[:limit - 1] + "…"


def write_resume(task_dir: Path, r: ResumeInput) -> Path:
    p = task_dir / "RESUME.md"
    p.write_text(build_resume(r), encoding="utf-8")
    return p


# ---------------------------------------------------------------- 从 state 反推

SUPPORTED = "supported"
REFUTED = "refuted"
INCONCLUSIVE = "inconclusive"


def interpret_verdict(text: str) -> str:
    """从 `result_interpretation` 里提取状态。

    **这个字段在上游 schema 里同时承担了「状态」和「解释」两个职责**，
    真实数据里的取值形态至少四种：

        hypothesis_supported                                （精确枚举）
        hypothesis_refuted: removing the nested TPipe…      （前缀 + 散文）
        Hypothesis supported on the original source…        （大写变体）
        The byte-backed diagnostic variant completes…       （纯散文，无前缀）

    精确匹配只能命中第一种。所以这里做容错前缀识别，且**refuted 优先判**
    ——"supported" 这个词可能出现在 refuted 条目的解释正文里。

    这是权宜之计。根治要在 schema 里拆成 `result_verdict`（枚举）+
    `result_interpretation`（散文）两个字段——见本文件末尾的 SCHEMA_NOTE。
    """
    t = (text or "").strip().lower()
    if not t:
        return INCONCLUSIVE
    head = t[:60]
    if "refuted" in head or "not validated" in head or "not sufficient" in head:
        return REFUTED
    if head.startswith(("hypothesis_supported", "hypothesis supported")):
        return SUPPORTED
    if "supported" in head or "is excluded" in head or "excluded." in head:
        return SUPPORTED
    return INCONCLUSIVE


def resume_from_state(state: dict, task_id: int) -> ResumeInput:
    """从 debug_state.json 生成 RESUME 输入。

    **「根因」不做机器推导，只给候选。** 拿一次真实的 18 轮 debug 验过：
    按「判定 supported + 改了文件」筛，挑出来的是编译修复和定位步骤，
    而不是最终的三个根因。原因是这个判据区分不了：

      - 诊断插桩也会"成功"并改文件（it4、it6、it7）
      - 编译错误的修复也会"成功"（it3）
      - 后面的轮次会推翻前面的（it2 被 it14 推翻）
      - 清理插桩的轮次同样改文件（it17）

    哪些改动**活到了最终补丁**，只有跑完看 diff 才知道。中途状态里没有
    这个信息。所以这里输出的是**候选**，由 agent 在收敛时人工确认。
    强行自动化会给出看似权威的错答案——比留空更糟。
    """
    iters = state.get("iterations") or []
    candidates = []
    for it in iters:
        if interpret_verdict(it.get("result_interpretation", "")) != SUPPORTED:
            continue
        if not it.get("files_changed_before_validation"):
            continue
        candidates.append(
            f"{_shorten(it.get('hypothesis',''), 70)}  it{it.get('iteration')}")
    confirmed = ([f"【以下为候选，需确认哪些留到了最终补丁】"] + candidates) if candidates else []

    abandoned = []
    for a in state.get("abandoned_hypotheses") or []:
        if isinstance(a, dict):
            h = a.get("hypothesis", "")
            why = a.get("reason", "")
            abandoned.append(f"{_shorten(h, 70)} —— {_shorten(why, 50)}")
        else:
            abandoned.append(_shorten(str(a), 120))

    last = iters[-1] if iters else {}
    cost = {k: state[k] for k in
            ("kernel_launches", "build_actions", "npu_seconds", "remote_seconds")
            if k in state}

    return ResumeInput(
        task_id=task_id,
        strategy=(state.get("classification") or {}).get("strategy", "?"),
        iteration_count=state.get("iteration_count", len(iters)),
        stall_streak=state.get("post_target_stall_streak", 0),
        final_status=state.get("final_status", "in_progress"),
        confirmed=confirmed,
        abandoned=abandoned,
        active=_shorten(last.get("hypothesis", ""), 110),
        next_step=last.get("next_strategy", "") or "—",
        artifacts=[],
        cost=cost or None,
    )


# ---------------------------------------------------------------- 环境因果回流

def record_unknown_failure(root: Path, task_id: int, step: str,
                           cmd: str, excerpt: str) -> None:
    """未命中规则库的失败落盘，供 skill 维护者人工合入 env-causality.md。
    算子侧不改共享规则库。"""
    f = root / KNOWLEDGE / "unknown_failures.jsonl"
    rec = {"task": f"task{task_id}", "step": step, "cmd": cmd,
           "excerpt": excerpt[-400:]}
    with open(f, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def load_env_causality(root: Path) -> list[dict]:
    f = root / KNOWLEDGE / "env_causality.jsonl"
    if not f.exists():
        return []
    out = []
    for line in f.read_text(encoding="utf-8").splitlines():
        if line.strip():
            out.append(json.loads(line))
    return out


def add_env_causality(root: Path, pattern: str, cause: str,
                      remedy: str = "", seen_in: str = "",
                      verified: bool = False) -> None:
    f = root / KNOWLEDGE / "env_causality.jsonl"
    rec = {"pattern": pattern, "cause": cause, "remedy": remedy,
           "seen_in": seen_in, "verified": verified}
    with open(f, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------- 续跑读取

def resume_read_set(root: Path, task_id: int) -> dict[str, Any]:
    """续跑最小恢复集。返回该读什么、以及 state 里只取哪些部分。

    读取额度见设计文档 §10.4：INDEX ≤30 行、RESUME ≤80 行、
    state 只取顶层字段 + 最近 3 轮 + abandoned_hypotheses 全量。
    """
    task = root / PROGRESS / f"task{task_id}"
    return {
        "must_read": [
            str((root / PROGRESS / "INDEX.md").relative_to(root)),
            str((task / "RESUME.md").relative_to(root)),
            str((root / KNOWLEDGE / "confirmed_failures.md").relative_to(root)),
            str((root / KNOWLEDGE / "known_failures.md").relative_to(root)),
        ],
        "state_slice": {
            "top_level": "全部标量字段与计数器",
            "iterations": "最近 3 轮",
            "abandoned_hypotheses": "全量，不允许压缩",
        },
        "on_demand": {
            "evidence": "单轮最多 2 份",
            "patches": "只在回滚或对比时，单次 ≤2 个",
            "logs": "只 grep，禁止全读",
        },
    }


def slice_state_for_resume(state: dict, keep_iters: int = 3) -> dict:
    """按额度切 state。`abandoned_hypotheses` 全量保留。"""
    out = {k: v for k, v in state.items() if k != "iterations"}
    iters = state.get("iterations") or []
    kept = iters[-keep_iters:] if len(iters) > keep_iters else list(iters)
    # 早期轮次只留三个字段，raw_output_excerpt 原文本来就该在 logs/
    trimmed = [{k: it.get(k) for k in
                ("iteration", "hypothesis", "result_interpretation", "next_strategy")}
               for it in iters[:-keep_iters]] if len(iters) > keep_iters else []
    out["iterations"] = trimmed + kept
    out["_note"] = (f"早期 {len(trimmed)} 轮已压缩为摘要；"
                    f"abandoned_hypotheses 全量保留")
    return out


# ---------------------------------------------------------------- CLI

def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="算子项目 memory 目录管理")
    sub = ap.add_subparsers(dest="cmd", required=True)

    i = sub.add_parser("init", help="建 memory 骨架")
    i.add_argument("--projects", required=True)
    i.add_argument("--op", required=True)

    t = sub.add_parser("new-task", help="新建 task 目录")
    t.add_argument("--projects", required=True)
    t.add_argument("--op", required=True)

    r = sub.add_parser("resume", help="从 debug_state.json 生成 RESUME.md")
    r.add_argument("--state", required=True)
    r.add_argument("--task-id", type=int, required=True)
    r.add_argument("--out", default=None)

    args = ap.parse_args(argv)

    if args.cmd == "init":
        root = init_project(args.projects, args.op)
        print(f"已建立 {root}")
        return 0

    if args.cmd == "new-task":
        root = project_root(args.projects, args.op)
        if not (root / PROGRESS).exists():
            raise SystemExit("项目未初始化，先跑 init")
        d = create_task(root)
        print(f"已建立 {d}")
        return 0

    state = json.loads(Path(args.state).read_text(encoding="utf-8"))
    text = build_resume(resume_from_state(state, args.task_id))
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"已写入 {args.out}（{len(text.splitlines())} 行）")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
