<!-- 生成物：由 scripts/apply_patches.py 从 vendor/ + patches/overlay/ 重建。
     直接改本文件会被下次重跑静默抹掉——build/ 每次都是 rmtree 后全量重建。
     要改就改 vendor/ 原文、patches/overlay/ 整文件替换，或 apply_patches.py 的变换规则。 -->
# TL-003：TileLang TIR 比较操作要求两侧类型一致

- 状态：候选
- 命中次数：1
- 有效修复次数：1
- 误用次数：0
- 适用阶段：TileLang
- failure_class：compile_build
- cluster：compile_build / tir_language_contract

## 适用场景

TileLang compile/lowering 阶段报类型不匹配，尤其是 TIR 比较表达式两侧 dtype 不一致：

- `TypeError: mismatched types. int32 vs. int64`
- Python/TIR 标量和 tensor 元素比较。
- shape 派生的 int32 与输入 tensor 中 int64 长度表比较。

## 典型现象

编译失败，错误输出中直接出现 `mismatched types`、`int32`、`int64` 或类似 dtype mismatch 信息。

## 常见原因

TileLang/TIR 对比较表达式类型更严格。host 侧 Python 允许的隐式整数类型混用，在 TIR lowering 中可能不被接受。

## 修复清单

1. 确认比较两侧来源：shape 派生值、loop index、tensor 元素或编译时参数。
2. 优先在输入构造阶段统一 dtype，例如把长度表从 int64 转为 int32。
3. 如果必须在 kernel 内处理，显式 cast 到同一 dtype，再比较。
4. 避免只改一处比较；同一 batch/length/prefix 变量的所有比较都要统一类型。
5. 修复后重跑 compile/static validation；若进入 runtime，再按新的 failure_class 重新分类。

## 反例和不适用场景

- 数值误差、mask 公式错误不是本 pattern。
- AscendC C++ 编译器模板类型错误不走 TileLang pattern，转入 AscendC compile/build debug。
- 环境缺失或 import 失败不是 TIR 类型不匹配。

## 证据来源

- `flash_attention_tnd_2026-05-14_curation.md`：`global_q_start` 为 int32，`actual_q_len[b]` 为 int64，比较时报错；统一长度输入 dtype 后继续推进。
