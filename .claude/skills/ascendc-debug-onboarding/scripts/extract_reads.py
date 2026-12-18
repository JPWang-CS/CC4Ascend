#!/usr/bin/env python3
"""从 subagent transcript 里抽出**真实的**文件读取路径，供 `debug_gate.py --reads` 用。

为什么需要这个脚本（SB-001）：

`gate_g1_real_reads` 的整个价值在于「声称读了」与「真的读了」的比对。
声称的一侧来自 chain log，真实的一侧只能来自 transcript——而 **subagent 拿不到
自己的 transcript**，就算让它自己列，那也还是自报，等于把 G1 关掉。

所以 G1 在结构上只能由**派发方**跑，而派发方此前没有任何工具能产出 `--reads`
这个输入。门于是造好了却接不上线：全仓对 `debug_gate.py` 的引用只有部件表、
一行注释和单测，没有一处是调用。这个脚本补的就是那根线。

用法：

    python3 scripts/extract_reads.py <transcript.jsonl> > reads.txt
    python3 scripts/extract_reads.py <a.jsonl> <b.jsonl> | sort -u
    cat <transcript.jsonl> | python3 scripts/extract_reads.py -

设计约束：

- **逐行流式处理**。transcript 动辄几十 MB，不整体读进内存。
- **不假定固定 schema**。递归找 `file_path` 键，任何嵌套层级都能命中；
  某一行不是合法 JSON 就退回正则，不因为一行坏数据丢掉整份记录。
- 纯标准库，`python3 -m unittest discover -s tests` 可本机跑完，不需要 NPU。
"""

from __future__ import annotations

import json
import re
import sys
from typing import Any, Iterable, Iterator

# 读取类工具的路径参数键。notebook_path 是 NotebookEdit/NotebookRead 的等价物——
# 漏掉它会让"读过 notebook"被误判成没读。
PATH_KEYS = ("file_path", "notebook_path")

# 退化路径：某行不是合法 JSON（截断、二进制混入）时按文本抓。
_FALLBACK_RE = re.compile(
    r'"(?:' + "|".join(PATH_KEYS) + r')"\s*:\s*"((?:[^"\\]|\\.)*)"')


def _walk(node: Any) -> Iterator[str]:
    """递归找路径值。不假定 transcript 的嵌套结构。"""
    if isinstance(node, dict):
        for k, v in node.items():
            if k in PATH_KEYS and isinstance(v, str) and v.strip():
                yield v
            else:
                yield from _walk(v)
    elif isinstance(node, list):
        for item in node:
            yield from _walk(item)


def extract(lines: Iterable[str]) -> list[str]:
    """返回去重排序后的真实读取路径。"""
    found: set[str] = set()
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            found.update(_walk(json.loads(line)))
        except (json.JSONDecodeError, ValueError):
            # 坏行不丢整份：退回正则，把能救的救回来
            for m in _FALLBACK_RE.finditer(line):
                try:
                    found.add(json.loads('"' + m.group(1) + '"'))
                except ValueError:
                    found.add(m.group(1))
    return sorted(p.strip() for p in found if p.strip())


def _iter_lines(paths: list[str]) -> Iterator[str]:
    if not paths or paths == ["-"]:
        yield from sys.stdin
        return
    for p in paths:
        # transcript 常是符号链接（harness 指向真实文件），open 会自动跟随
        with open(p, encoding="utf-8", errors="replace") as fh:
            yield from fh


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(
        description="从 subagent transcript 抽真实读取路径（debug_gate.py --reads 的输入）")
    ap.add_argument("transcript", nargs="*",
                    help="transcript jsonl 路径；省略或写 - 表示从 stdin 读")
    ap.add_argument("--count", action="store_true", help="只打印条数，不打印路径")
    args = ap.parse_args(argv)

    try:
        paths = extract(_iter_lines(args.transcript))
    except OSError as e:
        sys.stderr.write(f"读不到 transcript：{e}\n")
        return 2

    if args.count:
        print(len(paths))
    else:
        print("\n".join(paths))
    # 抽不到任何路径通常意味着传错了文件——静默返回空清单会让 G1
    # 把每个 Required Read 都报成"没读"，那是比不跑门更坏的误导。
    return 0 if paths else 3


if __name__ == "__main__":
    sys.exit(main())
