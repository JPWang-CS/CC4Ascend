#!/usr/bin/env python3
"""P0–P5 状态机：阶段流转、回环、预算、失效监控、出口投影。

与既有 `debug_state.json` 同体系。本状态收敛后，`inherits_to_debug`
成为 debug 阶段的初始条件——两份状态不是并列，是前者收敛成后者。
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field, asdict
from typing import Any, Iterable, Sequence


# ---------------------------------------------------------------- 常量

PHASES = ("P0", "P1", "P2", "P3", "P4", "P5", "DONE")
FORWARD = {"P0": "P1", "P1": "P2", "P2": "P3", "P3": "P4", "P4": "P5", "P5": "DONE"}

# 允许的回环边。设计文档 §3.3。
LOOP_EDGES: dict[tuple[str, str], str] = {
    ("P5", "P3"): "算子侧指出某节事实错误",
    ("P5", "P2"): "算子侧说分析的根本不是这个文件",
    ("P4", "P3"): "同址异解，裁决认定原文档错",
    ("P4", "P2"): "异址且归因为参数选错",
    ("P3", "P2"): "参数指向的文件不含预期符号",
    ("P3", "P1"): "远端不可达 / 源码 hash 变了",
}

# 硬停原因（不回环，直接停）
STOP_LOOP_BUDGET = "loop_budget_exhausted"
STOP_NO_STABLE_REPRO = "p1_no_stable_repro"
STOP_CONTRACT_CONFLICT = "reference_contract_conflict"
HARD_STOPS = (STOP_LOOP_BUDGET, STOP_NO_STABLE_REPRO, STOP_CONTRACT_CONFLICT)

P1_SUB_STEPS = (
    "1_reachable", "2_container", "2b_repo_align", "3_source_commit",
    "4_cann_env", "5_build", "6_install", "7_runtime_path", "8_test_script",
)
P3_SUB_STEPS = ("subagent_A", "subagent_B", "main_arbitration")

GATE_BASELINE_PASS = "baseline_pass"
GATE_REPRO_ONLY = "repro_only"


class StateError(RuntimeError):
    """状态机拒绝了一次非法转移。"""


# ---------------------------------------------------------------- 数据结构

@dataclass
class LoopBack:
    frm: str
    to: str
    scope: str
    reason: str
    round: int

    def key(self) -> tuple[str, str, str]:
        return (self.frm, self.to, self.scope)


@dataclass
class PhaseState:
    status: str = "pending"          # pending | in_progress | passed | failed
    sub_steps: dict[str, str] = field(default_factory=dict)
    data: dict[str, Any] = field(default_factory=dict)

    def all_sub_done(self, required: Sequence[str]) -> bool:
        return all(self.sub_steps.get(k) == "ok" for k in required)


# ---------------------------------------------------------------- 状态机

class OnboardingState:
    def __init__(self, session_id: str, op_name: str,
                 per_edge_budget: int = 3, total_budget: int = 8):
        self.session_id = session_id
        self.op_name = op_name
        self.current_phase = "P0"
        self.phases: dict[str, PhaseState] = {p: PhaseState() for p in PHASES[:-1]}
        self.loop_backs: list[LoopBack] = []
        self.loop_budget = {"per_edge": per_edge_budget, "total": total_budget}
        self.invalidation_watch: dict[str, dict[str, str]] = {
            "remote_commits": {}, "target_file_sha256": {}}
        self.cost: dict[str, dict[str, float]] = {
            "estimated": {}, "spent": {}, "warn_threshold": {}}
        self.stopped: str | None = None
        self.stop_note: str = ""
        self.unresolved_q: list[str] = []

    # ------------------------------------------------------------ 前进

    def start(self, phase: str) -> None:
        self._assert_running()
        if phase not in self.phases:
            raise StateError(f"未知阶段 {phase}")
        self.phases[phase].status = "in_progress"
        self.current_phase = phase

    def mark_sub(self, phase: str, step: str, status: str = "ok") -> None:
        self._assert_running()
        self.phases[phase].sub_steps[step] = status

    def complete(self, phase: str, **data: Any) -> None:
        """完成一个阶段。会校验该阶段的子步骤是否齐备。"""
        self._assert_running()
        if phase not in self.phases:
            raise StateError(f"未知阶段 {phase}")
        ps = self.phases[phase]

        required = {"P1": P1_SUB_STEPS, "P3": P3_SUB_STEPS}.get(phase)
        if required and not ps.all_sub_done(required):
            missing = [k for k in required if ps.sub_steps.get(k) != "ok"]
            raise StateError(f"{phase} 子步骤未完成: {missing}")

        if phase == "P4" and data.get("independence_check") != "passed":
            # 独立性没验过，后面结论一律不算数——这是硬阻断，不是警告
            raise StateError("P4 独立性核查未通过，禁止完成该阶段")

        ps.status = "passed"
        ps.data.update(data)
        self.current_phase = FORWARD[phase]

    # ------------------------------------------------------------ 回环

    def loop_back(self, frm: str, to: str, scope: str, reason: str = "") -> LoopBack:
        """请求一次回环。预算超限则硬停。

        预算按 (边, scope) 计数：同一条边针对不同章节的回环是独立工作，
        不该互相挤占。但 total 是全局上限，防止用换 scope 的方式无限打转。
        """
        self._assert_running()
        edge = (frm, to)
        if edge not in LOOP_EDGES:
            raise StateError(f"非法回环边 {frm}→{to}；允许的边: {sorted(LOOP_EDGES)}")
        if not scope:
            raise StateError("回环必须带 scope——全量重跑会让算子侧不敢提意见")

        # 起点必须是真的到过的阶段。否则会出现"在 P5 发起 P3→P2 回环"
        # 这类语义错乱——那不是回环，是凭空跳转。
        # 允许 status=passed 是为了覆盖"事后 review 才发现问题"的情形
        # （此时 current_phase 已是 DONE）。
        if self.phases[frm].status not in ("in_progress", "passed"):
            raise StateError(
                f"不能从未进行的阶段回环：{frm} 当前 status="
                f"{self.phases[frm].status}")

        key = (frm, to, scope)
        used_same = sum(1 for lb in self.loop_backs if lb.key() == key)
        if used_same >= self.loop_budget["per_edge"]:
            self.stop(STOP_LOOP_BUDGET,
                      f"{frm}→{to} 针对 {scope} 已回环 {used_same} 次，达单边上限")
            raise StateError(f"回环预算耗尽（单边）：{frm}→{to} {scope}")
        if len(self.loop_backs) >= self.loop_budget["total"]:
            self.stop(STOP_LOOP_BUDGET,
                      f"累计回环 {len(self.loop_backs)} 次，达总上限")
            raise StateError("回环预算耗尽（总计）")

        lb = LoopBack(frm, to, scope, reason or LOOP_EDGES[edge], used_same + 1)
        self.loop_backs.append(lb)

        # 回到目标阶段；目标阶段与其后所有已完成阶段都要重做该 scope。
        # 不清空整段状态——回环带 scope 就是为了只重做那一节。
        self.phases[to].status = "in_progress"
        for p in self._phases_after(to):
            if self.phases[p].status == "passed":
                self.phases[p].status = "pending"
                self.phases[p].data.setdefault("rework_scopes", []).append(scope)
        self.current_phase = to
        return lb

    def _phases_after(self, phase: str) -> list[str]:
        idx = PHASES.index(phase)
        return [p for p in PHASES[idx + 1:] if p in self.phases]

    # ------------------------------------------------------------ 硬停

    def stop(self, reason: str, note: str = "") -> None:
        if reason not in HARD_STOPS:
            raise StateError(f"未知硬停原因 {reason}")
        self.stopped = reason
        self.stop_note = note

    def _assert_running(self) -> None:
        if self.stopped:
            raise StateError(f"已硬停（{self.stopped}）：{self.stop_note}")

    # ------------------------------------------------------------ 闸门

    def set_p1_gate(self, gate: str, evidence_strength: str) -> None:
        """P1 闸门自适应。达不到稳定复现是硬停，不是降级。"""
        if gate not in (GATE_BASELINE_PASS, GATE_REPRO_ONLY):
            raise StateError(f"未知闸门 {gate}")
        expect = {GATE_BASELINE_PASS: "strong", GATE_REPRO_ONLY: "degraded"}[gate]
        if evidence_strength != expect:
            raise StateError(
                f"闸门 {gate} 的证据强度必须是 {expect}，收到 {evidence_strength}")
        self.phases["P1"].data["gate"] = gate
        self.phases["P1"].data["evidence_strength"] = evidence_strength

    def fail_p1_no_repro(self, note: str = "") -> None:
        """连稳定复现都做不到 → 硬停。间歇性故障必须先确定复现条件，
        否则后面每一轮 debug 都是噪声。"""
        self.stop(STOP_NO_STABLE_REPRO, note or "故障无法稳定复现")

    # ------------------------------------------------------------ 失效监控

    def record_watch(self, commits: dict[str, str] | None = None,
                     file_hashes: dict[str, str] | None = None) -> None:
        if commits:
            self.invalidation_watch["remote_commits"].update(commits)
        if file_hashes:
            self.invalidation_watch["target_file_sha256"].update(file_hashes)

    def check_invalidation(self, commits: dict[str, str],
                           file_hashes: dict[str, str]) -> list[str]:
        """返回失效项列表。非空即应回 P1 重验。"""
        bad: list[str] = []
        for k, v in self.invalidation_watch["remote_commits"].items():
            if k in commits and commits[k] != v:
                bad.append(f"commit 变化: {k} {v[:9]}→{commits[k][:9]}")
        for k, v in self.invalidation_watch["target_file_sha256"].items():
            if k in file_hashes and file_hashes[k] != v:
                bad.append(f"文件变化: {k}")
        return bad

    def invalidate_to_p1(self, items: Sequence[str]) -> None:
        """`*→P1` 失效回环。不占普通回环预算——环境变了不是 agent 的错。"""
        self._assert_running()
        for p in self.phases:
            if p != "P0":
                self.phases[p].status = "pending"
        self.phases["P1"].status = "in_progress"
        self.phases["P1"].data.setdefault("invalidated_by", []).extend(items)
        self.current_phase = "P1"

    # ------------------------------------------------------------ Q 编号

    def open_q(self, qid: str, blocks: Sequence[str], note: str = "") -> None:
        if qid not in self.unresolved_q:
            self.unresolved_q.append(qid)
        self.phases["P4"].data.setdefault("q_blocks", {})[qid] = {
            "blocks": list(blocks), "note": note}

    def close_q(self, qid: str) -> None:
        if qid in self.unresolved_q:
            self.unresolved_q.remove(qid)

    def blocked_sections(self) -> list[str]:
        out: list[str] = []
        for qid, meta in self.phases["P4"].data.get("q_blocks", {}).items():
            if qid in self.unresolved_q:
                out.extend(meta["blocks"])
        return sorted(set(out))

    # ------------------------------------------------------------ 成本

    def estimate(self, key: str, value: float, warn_at: float | None = None) -> None:
        self.cost["estimated"][key] = value
        if warn_at is not None:
            self.cost["warn_threshold"][key] = warn_at

    def spend(self, key: str, value: float) -> str | None:
        """累加消耗。越过告警阈值返回一条提示（**只提示不硬停**）。"""
        self.cost["spent"][key] = self.cost["spent"].get(key, 0) + value
        warn = self.cost["warn_threshold"].get(key)
        if warn is not None and self.cost["spent"][key] >= warn:
            return (f"{key} 已消耗 {self.cost['spent'][key]:.0f}，"
                    f"超过告警阈值 {warn:.0f}")
        return None

    # ------------------------------------------------------------ 出口投影

    def can_finish(self) -> tuple[bool, str]:
        if self.stopped:
            return False, f"已硬停：{self.stopped}"
        for p in ("P1", "P2", "P3", "P4", "P5"):
            if self.phases[p].status != "passed":
                return False, f"{p} 未完成（{self.phases[p].status}）"
        if self.unresolved_q:
            # Q 未关闭不阻塞整体交付，但要标明被阻塞的章节
            return True, f"可交付，但 Q 未关闭：{self.unresolved_q}，" \
                         f"阻塞章节 {self.blocked_sections()}"
        return True, "全部阶段通过"

    def inherits_to_debug(self) -> dict:
        """出口投影：直接成为 debug_state.json 的初始字段。

        字段名刻意与 `debug_state.json` 对齐（`target_contract` /
        `test_contract`），避免继承时再做一次映射。
        """
        ok, note = self.can_finish()
        if not ok:
            raise StateError(f"尚不能投影到 debug 阶段：{note}")
        p1 = self.phases["P1"].data
        p2 = self.phases["P2"].data
        return {
            "target_contract": {
                "op_name": self.op_name,
                "params": p2.get("params", {}),
                "editable_roots": p2.get("editable_roots", []),
                "forbidden_roots": p2.get("forbidden_roots", []),
                "execution": p1.get("execution", {}),
            },
            "test_contract": p1.get("test_contract", {}),
            "evidence_strength": p1.get("evidence_strength", "unknown"),
            "gate": p1.get("gate", "unknown"),
            "unconfirmed": self._unconfirmed_params() + list(self.unresolved_q),
            "blocked_sections": self.blocked_sections(),
            "mechanism_doc": self.phases["P3"].data.get("doc_path", ""),
        }

    def _unconfirmed_params(self) -> list[str]:
        """`user_asserted_unverified` 的参数要一路带到最终文档标为待确认。"""
        out = []
        for name, meta in self.phases["P2"].data.get("params", {}).items():
            if isinstance(meta, dict) and meta.get("verified_by") == "user_asserted_unverified":
                out.append(f"param:{name} 未经符号验证")
        return out

    # ------------------------------------------------------------ 序列化

    def to_dict(self) -> dict:
        return {
            "session_id": self.session_id,
            "op_name": self.op_name,
            "current_phase": self.current_phase,
            "phases": {k: asdict(v) for k, v in self.phases.items()},
            "loop_backs": [asdict(lb) for lb in self.loop_backs],
            "loop_budget": self.loop_budget,
            "invalidation_watch": self.invalidation_watch,
            "cost": self.cost,
            "unresolved_q": self.unresolved_q,
            "stopped": self.stopped,
            "stop_note": self.stop_note,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "OnboardingState":
        s = cls(d["session_id"], d["op_name"],
                d.get("loop_budget", {}).get("per_edge", 3),
                d.get("loop_budget", {}).get("total", 8))
        s.current_phase = d.get("current_phase", "P0")
        for k, v in d.get("phases", {}).items():
            s.phases[k] = PhaseState(
                status=v.get("status", "pending"),
                sub_steps=v.get("sub_steps", {}),
                data=v.get("data", {}))
        s.loop_backs = [LoopBack(**lb) for lb in d.get("loop_backs", [])]
        s.invalidation_watch = d.get("invalidation_watch", s.invalidation_watch)
        s.cost = d.get("cost", s.cost)
        s.unresolved_q = d.get("unresolved_q", [])
        s.stopped = d.get("stopped")
        s.stop_note = d.get("stop_note", "")
        return s

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str) -> "OnboardingState":
        with open(path, encoding="utf-8") as f:
            return cls.from_dict(json.load(f))


# ---------------------------------------------------------------- CLI

def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="onboarding 状态机")
    ap.add_argument("state", help="onboarding_state.json")
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args(argv)

    s = OnboardingState.load(args.state)
    ok, note = s.can_finish()
    print(json.dumps({
        "current_phase": s.current_phase,
        "stopped": s.stopped,
        "loop_backs": len(s.loop_backs),
        "unresolved_q": s.unresolved_q,
        "blocked_sections": s.blocked_sections(),
        "can_finish": ok,
        "note": note,
    }, ensure_ascii=False, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
