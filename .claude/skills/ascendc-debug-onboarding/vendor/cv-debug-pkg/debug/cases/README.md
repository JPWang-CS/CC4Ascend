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
