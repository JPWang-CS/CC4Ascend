<!-- 生成物：由 scripts/apply_patches.py 从 vendor/ + patches/overlay/ 重建。
     直接改本文件会被下次重跑静默抹掉——build/ 每次都是 rmtree 后全量重建。
     要改就改 vendor/ 原文、patches/overlay/ 整文件替换，或 apply_patches.py 的变换规则。 -->
# TL-002：TileLang TIR 不支持 Python break / continue

- 状态：候选
- 命中次数：1
- 有效修复次数：1
- 误用次数：0
- 适用阶段：TileLang
- failure_class：compile_build
- cluster：compile_build / tir_language_contract

## 适用场景

TileLang kernel 或 TIR lowering 阶段出现 Python 控制流不支持，典型错误包括：

- `Visitor of AST node is not implemented: Break`
- `Visitor of AST node is not implemented: Continue`
- batch 边界扫描、prefix scan、查找第一个满足条件的区间时使用了提前退出循环。

## 典型现象

编译或 lowering 失败，尚未进入 NPU runtime。错误位置通常指向 `T.serial` / Python loop 内部的 `break` 或 `continue`。

## 常见原因

TileLang TIR 不是完整 Python 解释器。动态提前退出循环不能直接保留为 Python `break`，需要改写成 flag + 条件赋值，或改成可静态推导的循环边界。

## 修复清单

1. 删除 `break` / `continue`。
2. 使用 `found` / `active` / `selected` 标志控制后续赋值。
3. 确保标志更新后不会被后续 batch 覆盖。
4. 若边界信息可由 shape 或编译时参数推导，优先改成编译时参数。
5. 重新运行 TileLang compile/static validation；若进入 runtime 后才失败，改按 runtime 或 precision cluster 重新分类。

示例改写：

```python
# bad
for b in T.serial(B):
    if q < q_end[b]:
        batch_id = b
        break

# good
found = False
for b in T.serial(B):
    hit = (not found) and (q < q_end[b])
    if hit:
        batch_id = b
        found = True
```

## 反例和不适用场景

- Python host-side 普通预处理脚本中的 `break` 不属于本 pattern。
- 环境缺失、import 失败、`python` 命令不存在不是 TIR 控制流问题。
- 数值 mismatch 不是本 pattern，除非它来自刚刚改写控制流后的逻辑错误。

## 证据来源

- `flash_attention_tnd_2026-05-14_curation.md`：batch 边界扫描循环使用 `break` 导致 TileLang compile 失败，改写为条件赋值后继续推进。
