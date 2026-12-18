# build/ 是生成物，不要在这里改任何东西

<!-- 生成物：由 scripts/apply_patches.py 从 vendor/ + patches/overlay/ 重建。
     直接改本文件会被下次重跑静默抹掉——build/ 每次都是 rmtree 后全量重建。
     要改就改 vendor/ 原文、patches/overlay/ 整文件替换，或 apply_patches.py 的变换规则。 -->

本目录每次由 `scripts/apply_patches.py` **`rmtree` 后全量重建**，手改一律静默丢失。

改动该去哪：

| 想改什么 | 改哪里 |
|---|---|
| 上游原文的措辞/结构 | `vendor/cv-debug-pkg/` 对应文件 |
| 某个文件整个用途变了 | `patches/overlay/` 放同路径整文件 |
| 定点插入/替换一段 | `apply_patches.py` 的 `EXACT` / `SECTION_REPLACEMENTS` |
| 全局词汇替换 | `apply_patches.py` 的 `SHALLOW` / `DEEP` |

`knowledge/reports/` 与 `knowledge/events/`（源项目带日期的算子历史归档）不随本包分发——CC4Ascend 只保留通用的 pattern/playbook/index。`ARCHIVE_PREFIXES` 仅作上游同步时的占位规则保留。

改完跑 `python3 scripts/apply_patches.py` 重建并自检。
