<!-- 生成物：由 scripts/apply_patches.py 从 vendor/ + patches/overlay/ 重建。
     直接改本文件会被下次重跑静默抹掉——build/ 每次都是 rmtree 后全量重建。
     要改就改 vendor/ 原文、patches/overlay/ 整文件替换，或 apply_patches.py 的变换规则。 -->
# AC-003：新增 dtype 支持需新建独立 cpp 并在 pybind11 中分发

- 状态：候选
- 命中次数：1
- 有效修复次数：1
- 误用次数：0
- 适用阶段：AscendC

## 适用场景

已有 float16 实现的 AscendC kernel，需要扩展支持 bfloat16 或其他数据类型。

## 典型现象

全量用例验证时，bfloat16 用例全部报 `AssertionError: kernel only supports float16`，float16 用例全部通过。

## 常见原因

初始实现只支持 float16，未添加 bfloat16 分发逻辑。

## 修复清单

1. 参照已有的 `xxx_fp16.cpp`，新建 `xxx_bf16.cpp`，将模板参数从 `half` 改为 `bfloat16_t`。
2. 在 `pybind11.cpp` 中添加 bfloat16 分发分支：根据输入 tensor 的 dtype 选择调用 fp16 或 bf16 kernel。
3. 在 `${INTERFACE_LAYER}` 中移除对 dtype 的硬编码断言，改为支持多 dtype 的分发逻辑。
4. 编译后重新验证全量用例。

## 反例和不适用场景

- 若 bfloat16 和 float16 的计算逻辑完全相同，可以用模板统一实现，不必新建文件；但分开文件更易于独立调试。

## 证据来源

- current_task（causal_attention），AscendC 全量验证 PASS，2026-05-12
