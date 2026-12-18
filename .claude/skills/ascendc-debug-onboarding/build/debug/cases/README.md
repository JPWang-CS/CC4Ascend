<!-- 生成物：由 scripts/apply_patches.py 从 vendor/ + patches/overlay/ 重建。
     直接改本文件会被下次重跑静默抹掉——build/ 每次都是 rmtree 后全量重建。
     要改就改 vendor/ 原文、patches/overlay/ 整文件替换，或 apply_patches.py 的变换规则。 -->
# Debug Cases

本目录保存可复用 debug case。核心 strategy 文档只负责流程和判断标准；真实案例放在这里，避免 debug 根目录持续膨胀。

## 读取规则

- 只有 strategy 明确需要案例时才读取。
- 先读本目录或子目录 README 索引，再按 `failure_class` / `subtype` 精确读取 1-2 个 case。
- 不要扫描整个 `cases/` 目录。
- 新增案例时，同步更新对应子目录 README。

## Buckets

| Directory | failure_class / subtype | Use when |
| --- | --- | --- |
| `timeout/` | `execution` / `timeout_hang` | timeout、hang、507014、无输出、死锁。 |
| `precision/` | `precision` | numerical mismatch，且已有 case metrics 或 DumpTensor 证据。 |
| `compile-build/` | `compile_build` / `contract` | compile、link、import、pybind、model contract 失败。 |
