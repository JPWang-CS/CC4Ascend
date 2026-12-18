#!/usr/bin/env python3
"""证据定位比对：把两份独立产出的证据集归一化后做机械分类。

本模块只做**定位判定**，不做语义判断。语义判断（"这段代码是否支撑该断言"）
交给 agent；本模块回答的是"两个人是不是在看同一处代码"。

两种用法：

1. 正向（P4 交叉比对）：
       classify_topic(claims_a, claims_b) -> [Pair, ...]
   把 P3 文档与 P4 盲读的证据配对，分成 同址/邻近/异址/单边 四类。

2. 反向（P4 独立性核查）：
       independence_check(payload_text, doc_text) -> IndependenceResult
   验证派发给盲读 agent 的 payload 与机制文档的文本重叠为 0。
   不通过则不允许进入比对——独立性没验过，后面结论一律不算数。
"""

from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass, field, asdict
from pathlib import PurePosixPath
from typing import Iterable, Sequence


# ---------------------------------------------------------------- 数据结构

@dataclass(frozen=True)
class Locus:
    """证据的代码位置。symbol 可能缺失（文档没标注时）。"""

    path: str
    symbol: str | None
    start_line: int
    end_line: int

    def line_range(self) -> tuple[int, int]:
        return (self.start_line, self.end_line)


@dataclass
class Claim:
    """一条带证据的断言。"""

    claim_id: str
    topic: str
    statement: str
    locus: Locus
    code_block: str = ""
    label: str = "事实"          # 事实 / 推断 / 未确认
    source: str = ""             # "P3" | "P4"


@dataclass
class Pair:
    """一次比对结果。"""

    topic: str
    locus_kind: str              # 同址 | 邻近 | 异址 | 单边
    a: Claim | None
    b: Claim | None
    overlap_ratio: float         # 行区间 Jaccard，仅供参考
    priority: str                # high | mid | low
    verdict: str = "待判"        # 同解 | 异解 | 待判（语义判断由 agent 填）

    def to_dict(self) -> dict:
        return {
            "topic": self.topic,
            "locus": self.locus_kind,
            "verdict": self.verdict,
            "priority": self.priority,
            "overlap_ratio": round(self.overlap_ratio, 4),
            "a": _claim_brief(self.a),
            "b": _claim_brief(self.b),
        }


def _claim_brief(c: Claim | None) -> dict | None:
    if c is None:
        return None
    return {
        "claim_id": c.claim_id,
        "statement": c.statement,
        "label": c.label,
        "path": c.locus.path,
        "symbol": c.locus.symbol,
        "lines": [c.locus.start_line, c.locus.end_line],
    }


# ---------------------------------------------------------------- 归一化

def normalize_path(path: str) -> str:
    """路径归一化：统一分隔符、去掉 ./、去掉首尾空白与尾部斜杠。

    不做 realpath——证据里的路径是仓库相对路径，不应触碰文件系统。
    """
    p = path.strip().replace("\\", "/")
    while p.startswith("./"):
        p = p[2:]
    p = p.rstrip("/")
    # PurePosixPath 会折叠重复斜杠与内部的 "."
    return str(PurePosixPath(p)) if p else ""


def normalize_symbol(symbol: str | None) -> str | None:
    """符号归一化：去空白。空串视为缺失。

    不剥离命名空间/类限定——`A::f` 与 `f` 是不同的定位精度，
    强行等同会把"邻近"误判成"同址"。
    """
    if symbol is None:
        return None
    s = symbol.strip()
    return s or None


def make_locus(path: str, symbol: str | None, start_line: int, end_line: int) -> Locus:
    if start_line > end_line:
        start_line, end_line = end_line, start_line
    return Locus(
        path=normalize_path(path),
        symbol=normalize_symbol(symbol),
        start_line=int(start_line),
        end_line=int(end_line),
    )


# ---------------------------------------------------------------- 区间

def range_overlap_ratio(a: tuple[int, int], b: tuple[int, int]) -> float:
    """行区间 Jaccard。区间按闭区间算（含首含尾）。"""
    a_lo, a_hi = a
    b_lo, b_hi = b
    inter = max(0, min(a_hi, b_hi) - max(a_lo, b_lo) + 1)
    union = (a_hi - a_lo + 1) + (b_hi - b_lo + 1) - inter
    return inter / union if union > 0 else 0.0


def ranges_intersect(a: tuple[int, int], b: tuple[int, int]) -> bool:
    return max(a[0], b[0]) <= min(a[1], b[1])


# ---------------------------------------------------------------- 定位分类

def classify_locus(a: Locus, b: Locus) -> str:
    """四类中的前三类（单边由配对阶段产生）。

    判定顺序（保证无缝隙、无重叠）：
      1. 路径不同                       -> 异址
      2. 路径同，两侧都有符号：
           符号相同                     -> 同址
           符号不同                     -> 邻近
      3. 路径同，符号信息不全（至少一侧缺失）：
           退化为行区间判定
           区间相交                     -> 同址
           区间不交                     -> 邻近

    注意第 2 条：同符号即同址，**不要求行区间相交**。一个引用函数开头、
    一个引用函数结尾，讨论的仍是同一处代码。行重叠率单独作为参考值输出，
    不参与分类——否则会在"同符号但区间不交"处留下一个分类缝隙。
    """
    if a.path != b.path:
        return "异址"

    if a.symbol is not None and b.symbol is not None:
        return "同址" if a.symbol == b.symbol else "邻近"

    # 符号信息不全，退化为区间判定
    return "同址" if ranges_intersect(a.line_range(), b.line_range()) else "邻近"


PRIORITY_TABLE = {
    ("同址", "异解"): "high",
    ("异址", "异解"): "high",
    ("异址", "同解"): "high",   # 结论一致但证据指向不同文件，至少一方定位错
    ("异址", "待判"): "high",
    ("邻近", "异解"): "mid",
    ("单边", "待判"): "mid",
    ("同址", "同解"): "low",
    ("邻近", "同解"): "low",
}


def priority_of(locus_kind: str, verdict: str) -> str:
    return PRIORITY_TABLE.get((locus_kind, verdict), "mid")


# ---------------------------------------------------------------- 配对

def _locus_key(loc: Locus) -> tuple[str, str | None]:
    return (loc.path, loc.symbol)


def classify_topic(claims_a: Sequence[Claim], claims_b: Sequence[Claim]) -> list[Pair]:
    """把同一 topic 下两侧的 claim 配对并分类。

    盲读 agent 不知道 P3 的 claim_id，所以不能按 id 配对。配对依据是
    **证据定位**：先按 (path, symbol) 分组，两侧都有的组即同址对；
    剩余的再在同文件内找邻近，最后跨文件配成异址；都配不上的是单边。
    """
    topic = ""
    for c in list(claims_a) + list(claims_b):
        topic = c.topic
        break

    pairs: list[Pair] = []
    used_a: set[int] = set()
    used_b: set[int] = set()

    # 第一轮：同址（path + symbol 完全一致）
    b_by_key: dict[tuple[str, str | None], list[int]] = {}
    for j, cb in enumerate(claims_b):
        b_by_key.setdefault(_locus_key(cb.locus), []).append(j)

    for i, ca in enumerate(claims_a):
        key = _locus_key(ca.locus)
        bucket = [j for j in b_by_key.get(key, []) if j not in used_b]
        if not bucket:
            continue
        # 同组内挑行区间重叠最大的那条
        j = max(bucket, key=lambda x: range_overlap_ratio(
            ca.locus.line_range(), claims_b[x].locus.line_range()))
        used_a.add(i)
        used_b.add(j)
        ratio = range_overlap_ratio(ca.locus.line_range(), claims_b[j].locus.line_range())
        pairs.append(Pair(topic, "同址", ca, claims_b[j], ratio,
                          priority_of("同址", "待判")))

    # 第二轮：邻近（同文件，不同符号）
    for i, ca in enumerate(claims_a):
        if i in used_a:
            continue
        cands = [j for j, cb in enumerate(claims_b)
                 if j not in used_b and cb.locus.path == ca.locus.path]
        if not cands:
            continue
        j = max(cands, key=lambda x: range_overlap_ratio(
            ca.locus.line_range(), claims_b[x].locus.line_range()))
        used_a.add(i)
        used_b.add(j)
        ratio = range_overlap_ratio(ca.locus.line_range(), claims_b[j].locus.line_range())
        kind = classify_locus(ca.locus, claims_b[j].locus)
        pairs.append(Pair(topic, kind, ca, claims_b[j], ratio, priority_of(kind, "待判")))

    # 第三轮：异址（同 topic 下的剩余项两两配对，尽力而为）
    left_a = [i for i in range(len(claims_a)) if i not in used_a]
    left_b = [j for j in range(len(claims_b)) if j not in used_b]
    for i, j in zip(left_a, left_b):
        used_a.add(i)
        used_b.add(j)
        pairs.append(Pair(topic, "异址", claims_a[i], claims_b[j], 0.0,
                          priority_of("异址", "待判")))

    # 第四轮：单边
    for i in range(len(claims_a)):
        if i not in used_a:
            pairs.append(Pair(topic, "单边", claims_a[i], None, 0.0,
                              priority_of("单边", "待判")))
    for j in range(len(claims_b)):
        if j not in used_b:
            pairs.append(Pair(topic, "单边", None, claims_b[j], 0.0,
                              priority_of("单边", "待判")))

    return pairs


def classify_all(claims_a: Sequence[Claim], claims_b: Sequence[Claim]) -> list[Pair]:
    """按 topic 分组后逐组比对。跨 topic 不配对。"""
    topics: list[str] = []
    for c in list(claims_a) + list(claims_b):
        if c.topic not in topics:
            topics.append(c.topic)

    out: list[Pair] = []
    for t in topics:
        out.extend(classify_topic(
            [c for c in claims_a if c.topic == t],
            [c for c in claims_b if c.topic == t],
        ))
    return out


# ---------------------------------------------------------------- 行号回查

@dataclass
class MismatchReport:
    claim_id: str
    path: str
    lines: tuple[int, int]
    reason: str


def verify_code_block(claim: Claim, file_lines: Sequence[str]) -> MismatchReport | None:
    """纯脚本行号回查：文档里的代码块必须与源文件对应行逐字一致。

    这一步不需要 LLM。行号漂移、复制错、编造的引用全在这里被拦截。
    比较时按行 rstrip 尾部空白（编辑器差异不该算 mismatch），
    但**不 strip 行首**——缩进是 C++ 语义的一部分。

    显式省略标记（含 `...` 的整行）允许跳过该行。
    """
    if not claim.code_block.strip():
        return None  # 无代码块的条目（如 [未确认]）不在本检查范围

    lo, hi = claim.locus.start_line, claim.locus.end_line
    if lo < 1 or hi > len(file_lines):
        return MismatchReport(claim.claim_id, claim.locus.path, (lo, hi),
                              f"行号越界：文件共 {len(file_lines)} 行")

    actual = [ln.rstrip() for ln in file_lines[lo - 1:hi]]
    quoted = [ln.rstrip() for ln in claim.code_block.splitlines()]
    quoted = [ln for ln in quoted if ln.strip()] or quoted
    actual_nonblank = [ln for ln in actual if ln.strip()] or actual

    if len(quoted) != len(actual_nonblank):
        return MismatchReport(
            claim.claim_id, claim.locus.path, (lo, hi),
            f"行数不符：引用 {len(quoted)} 行，源文件区间 {len(actual_nonblank)} 行")

    for idx, (q, a) in enumerate(zip(quoted, actual_nonblank)):
        if "..." in q and q.strip().startswith(("//", "/*", "...")):
            continue  # 显式省略标记
        if q != a:
            return MismatchReport(
                claim.claim_id, claim.locus.path, (lo, hi),
                f"第 {lo + idx} 行不一致：引用 {q!r} vs 源码 {a!r}")
    return None


# ---------------------------------------------------------------- 独立性核查

# 通用术语与格式词，两侧必然共现，不构成泄漏
DEFAULT_ALLOWLIST = {
    "tiling", "kernel", "workspace", "matmul", "ascendc", "cpp", "json",
    "start_line", "end_line", "code_block", "claim_id", "symbol",
}

# 只匹配**代码标识符**，不匹配自然语言。
#
# 自然语言重叠是常态且无信号：payload 和文档都会说"分析""证据""同步协议"，
# 拿它当泄漏判据会让门永远过不了。真正的泄漏长成 `WaitForVectorA4W4`、
# `usedCoreNum` 这样——是 P3 结论里的具体符号名。
#
# 三种代码标识符形态：
#   snake_case   至少一个下划线，两侧都有字母数字
#   camelCase    小写起头 + 至少一个大写
#   PascalCase   大写起头 + 后续含小写再含大写（避免匹配普通英文单词）
_IDENT_RES = (
    re.compile(r"\b[A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)+\b"),
    re.compile(r"\b[a-z]+[A-Z][A-Za-z0-9]*\b"),
    re.compile(r"\b[A-Z][a-z0-9]+[A-Z][A-Za-z0-9]*\b"),
    re.compile(r"\b[A-Z][A-Z0-9]{3,}\b"),          # ALL_CAPS / 宏名
)

MIN_IDENT_LEN = 5
# 短语泄漏阈值：连续公共子串达到该长度即视为实质重叠（抓中文结论泄漏）
MIN_PHRASE_LEN = 14


@dataclass
class IndependenceResult:
    passed: bool
    leaked_tokens: list[str] = field(default_factory=list)
    leaked_phrase: str = ""
    note: str = ""


def _identifiers(text: str, allow: set[str]) -> set[str]:
    out: set[str] = set()
    for rx in _IDENT_RES:
        for m in rx.finditer(text):
            t = m.group(0)
            if len(t) < MIN_IDENT_LEN:
                continue
            if t in allow or t.lower() in allow:
                continue
            out.add(t)
    return out


def _path_allowlist(shared_paths: Iterable[str] | None) -> set[str]:
    """共享的定位起点是**必要共享**——两人得看同一个算子。

    白名单必须与标识符提取器**对称**：凡是能从路径里提取出的标识符，
    都不该被判成泄漏。所以这里除了按分隔符拆，还要用同一套 `_IDENT_RES`
    扫一遍路径——否则像 `ops-transformer_A4W4` 这种段，提取器会切出
    `transformer_A4W4`，而按分隔符拆只得到 `ops`/`transformer`/`A4W4`，
    中间组合漏网，路径本身就被误判成泄漏。
    """
    allow: set[str] = set()
    for p in shared_paths or ():
        p = normalize_path(p)
        if not p:
            continue
        allow.add(p)
        # 与提取器对称：路径中所有可识别标识符
        for rx in _IDENT_RES:
            for m in rx.finditer(p):
                allow.add(m.group(0))
        for seg in p.split("/"):
            allow.add(seg)
            allow.add(seg.rsplit(".", 1)[0])
            for piece in re.split(r"[.\-_]", seg):
                if len(piece) >= 3:
                    allow.add(piece)
    return allow


def _longest_common_substring(a: str, b: str) -> str:
    """滚动 DP，只保留一行，避免大文本时内存爆掉。"""
    if not a or not b:
        return ""
    prev = [0] * (len(b) + 1)
    best_len = 0
    best_end = 0
    for i in range(1, len(a) + 1):
        cur = [0] * (len(b) + 1)
        ai = a[i - 1]
        for j in range(1, len(b) + 1):
            if ai == b[j - 1]:
                cur[j] = prev[j - 1] + 1
                if cur[j] > best_len:
                    best_len = cur[j]
                    best_end = i
        prev = cur
    return a[best_end - best_len:best_end]


_WS_RE = re.compile(r"\s+")


def independence_check(
    payload_text: str,
    doc_text: str,
    allowlist: Iterable[str] | None = None,
    shared_paths: Iterable[str] | None = None,
    check_phrase: bool = True,
) -> IndependenceResult:
    """反向用法：payload 不得包含机制文档的实质内容。

    两道检查：

    1. **代码标识符重叠**（主）——P3 结论里的符号名出现在 payload 中即泄漏
    2. **长公共子串**（辅）——抓中文/短语形式的结论泄漏，标识符检查覆盖不到

    共享的定位起点（那 5 个参数文件路径）进白名单：两人必须看同一个算子。

    不通过 ⇒ 不允许进入比对。不可核查的独立性等于没有。
    """
    allow = set(DEFAULT_ALLOWLIST) | set(allowlist or ())
    allow |= _path_allowlist(shared_paths)

    leaked = sorted(_identifiers(payload_text, allow) & _identifiers(doc_text, allow))
    if leaked:
        return IndependenceResult(
            False, leaked, "",
            f"payload 与机制文档共享 {len(leaked)} 个代码标识符，独立性不成立")

    if check_phrase:
        pa = _WS_RE.sub("", payload_text)
        db = _WS_RE.sub("", doc_text)
        common = _longest_common_substring(pa, db)
        # 命中白名单（多为共享路径）的子串不算泄漏
        if len(common) >= MIN_PHRASE_LEN and not any(
                common in a or a in common for a in allow if len(a) >= 6):
            return IndependenceResult(
                False, [], common,
                f"payload 与机制文档存在 {len(common)} 字连续重叠，疑似结论泄漏")

    return IndependenceResult(True, [], "", "payload 与机制文档无实质重叠")


# ---------------------------------------------------------------- 序列化

def claim_from_dict(d: dict, source: str = "") -> Claim:
    ev = d.get("evidence", d)
    return Claim(
        claim_id=d.get("claim_id", ""),
        topic=d.get("topic", ""),
        statement=d.get("statement", ""),
        locus=make_locus(
            ev.get("path", ""),
            ev.get("symbol"),
            ev.get("start_line", 0),
            ev.get("end_line", 0),
        ),
        code_block=ev.get("code_block", ""),
        label=d.get("label", "事实"),
        source=d.get("source", source),
    )


def load_claims(path: str, source: str = "") -> list[Claim]:
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    items = raw.get("claims", raw) if isinstance(raw, dict) else raw
    return [claim_from_dict(d, source) for d in items]


def summarize(pairs: Sequence[Pair]) -> dict:
    counts = {"high": 0, "mid": 0, "low": 0}
    loci = {"同址": 0, "邻近": 0, "异址": 0, "单边": 0}
    for p in pairs:
        counts[p.priority] = counts.get(p.priority, 0) + 1
        loci[p.locus_kind] = loci.get(p.locus_kind, 0) + 1
    return {"priority": counts, "locus": loci, "total": len(pairs)}


# ---------------------------------------------------------------- CLI

def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="证据定位比对")
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("compare", help="正向：P3 与 P4 证据比对")
    c.add_argument("--a", required=True, help="P3 证据 JSON")
    c.add_argument("--b", required=True, help="P4 盲读证据 JSON")

    i = sub.add_parser("independence", help="反向：payload 独立性核查")
    i.add_argument("--payload", required=True)
    i.add_argument("--doc", required=True)
    i.add_argument("--shared-path", action="append", default=[])

    args = ap.parse_args(argv)

    if args.cmd == "compare":
        pairs = classify_all(load_claims(args.a, "P3"), load_claims(args.b, "P4"))
        print(json.dumps({
            "summary": summarize(pairs),
            "pairs": [p.to_dict() for p in pairs],
        }, ensure_ascii=False, indent=2))
        return 0

    with open(args.payload, encoding="utf-8") as f:
        payload = f.read()
    with open(args.doc, encoding="utf-8") as f:
        doc = f.read()
    res = independence_check(payload, doc, shared_paths=args.shared_path)
    print(json.dumps(asdict(res), ensure_ascii=False, indent=2))
    return 0 if res.passed else 1


if __name__ == "__main__":
    sys.exit(main())
