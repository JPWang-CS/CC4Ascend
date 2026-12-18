<!-- 生成物：由 scripts/apply_patches.py 从 vendor/ + patches/overlay/ 重建。
     直接改本文件会被下次重跑静默抹掉——build/ 每次都是 rmtree 后全量重建。
     要改就改 vendor/ 原文、patches/overlay/ 整文件替换，或 apply_patches.py 的变换规则。 -->
# TL-004：小型辅助 Tensor 作为 TileLang kernel 输入可能触发 NPU 访问错误

- 状态：候选
- 命中次数：1
- 有效修复次数：1
- 误用次数：0
- 适用阶段：TileLang
- failure_class：runtime
- cluster：runtime / npu_memory_access

## 适用场景

TileLang compile 已通过，但 runtime 在读取很小的辅助 tensor 时触发 NPU 访问异常：

- `D-cache reads and writes data to the UB error`
- `aicore exception`
- 小型 int32/int64 tensor 作为 batch 边界表、range 表、lookup 表传入 kernel。

## 典型现象

同一算子的主输入张量正常，但一个很小的辅助 tensor 作为 kernel 参数后 runtime 失败。错误更像硬件访问异常，而不是 case-level numerical mismatch。

## 常见原因

TileLang Ascend runtime 对很小的辅助 tensor 输入、地址对齐或设备侧读取路径不稳定。对于 shape/batch 边界这类低熵信息，运行时 tensor 往往不是最稳的表达方式。

## 修复清单

1. 判断辅助 tensor 是否可以改成编译时参数、shape 参数或由 block/task id 推导。
2. 若 batch 等长或规则可推导，优先删除小 tensor 输入，使用 `B`、`len_per_batch`、`blocks_per_batch` 等参数。
3. 若必须运行时传入，考虑扩大/对齐存储并减少 device-side 随机读取，但这不是首选。
4. 修复后重跑 runtime validation；若变成 precision mismatch，再按 precision cluster 重新分类。

## 反例和不适用场景

- 主输入大 tensor 的越界访问不应直接归因于本 pattern，先查 shape/tiling/bounds。
- 环境缺失或 python/import 失败不是 runtime NPU 访问错误。
- AscendC kernel 中的 GM/UB 越界不走 TileLang pattern。

## 证据来源

- `flash_attention_tnd_2026-05-14_curation.md`：`block_kv_range` 这类 4x2 int32 tensor 作为 kernel 输入触发 D-cache/UB 访问错误；改用编译时参数和 shape 推导后通过验证。
