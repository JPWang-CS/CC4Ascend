<!-- 生成物：由 scripts/apply_patches.py 从 vendor/ + patches/overlay/ 重建。
     直接改本文件会被下次重跑静默抹掉——build/ 每次都是 rmtree 后全量重建。
     要改就改 vendor/ 原文、patches/overlay/ 整文件替换，或 apply_patches.py 的变换规则。 -->
# AC-020: 910B2 上 GELU 的 Erf/Tanh 需要用基础向量算子手写近似

- 状态：候选
- 命中次数：1
- 有效修复次数：1
- 误用次数：0
- 适用阶段：AscendC

## 适用场景

Cube+Vector 融合算子在 Vector 后处理阶段需要实现 GELU，常见形式包括：

- `gelu_erf`: `0.5 * x * (1 + erf(x / sqrt(2)))`
- `gelu_tanh`: `0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715*x^3)))`

在 910B2 / arch 220 环境中，如果直接调用内置 `Erf` 或 `Tanh` API 编译失败，或者 API mapping 中找不到对应向量接口，不要把 GELU 回退到 Python、torch、aclnn 或 host 侧预处理。应在 AIV 中用基础向量算子实现近似。

## 典型现象

- `${TEST_SCRIPT}` reference 正确，Tile/AscendC 设计阶段需要保留 `gelu_erf` 与 `gelu_tanh` 两种语义。
- AscendC 编译阶段提示 `Erf` / `Tanh` 不存在、不匹配，或目标 SoC 不支持。
- 任务是 CV 融合算子，约束禁止在 `${INTERFACE_LAYER}`、pybind 或 Python 中用 torch 算子完成激活。
- 手写近似后，basic/all 精度可以稳定通过，性能门仍可 PASS。

## 修复策略

### gelu_erf

使用基础向量算子实现：

1. `tmp = x / sqrt(2)`。
2. 将 `tmp` clip 到 `[-3.92, 3.92]`，避免多项式近似区间外误差过大。
3. 用有理多项式 `erf(x) = x * P(x^2) / Q(x^2)` 近似。
4. 计算 `0.5 * x * (1 + erf(tmp))`。

实现时用 `Muls/Adds/Mul/Div/Mins/Maxs`，每段向量计算之间保留必要 `PipeBarrier<PIPE_V>()`。

### gelu_tanh

使用基础向量算子实现：

1. `u = sqrt(2/pi) * (x + 0.044715 * x^3)`。
2. 将 `u` clip 到 `[-8.8, 8.8]`，避免 `Exp(2u)` 溢出。
3. 用 `tanh(u) = (exp(2u) - 1) / (exp(2u) + 1)`。
4. 计算 `0.5 * x * (1 + tanh(u))`。

实现时只依赖 `Mul/Muls/Adds/Exp/Div/Mins/Maxs` 等基础向量算子。

## 注意事项

- 近似系数、clip 范围应固定在 kernel 内，不要从 Python 动态计算后传入。
- AIV 侧 buffer 需要覆盖 `res/tmp/tmp2/tmp3/out` 等中间张量，避免多个表达式复用同一 UB buffer 造成覆盖。
- 如果输出 dtype 是 fp32，`int32 -> float` 后再做 dequant、bias、GELU，最后直接写 fp32 GM。
- 如果 GELU 输入来源于 Cube partial 的 dequant 结果，先保证 C->V workspace handoff 与 scale/bias 读取正确，再定位 GELU 近似误差。

## 反例和不适用场景

- 如果目标 SoC 明确支持稳定的 `Erf` / `Tanh` 向量 API，可以优先用官方 API，但仍需全量精度验证。
- 如果算子允许调用高层 torch/aclnn，那不属于本 CV 融合 agent 的常规约束；本 pattern 面向禁止 Python/torch 预处理的 fused kernel。
- 如果精度失败集中在尾块或 N 非对齐 case，先检查输出写回和 Cube 对齐，不要先调 GELU 多项式。

## 证据来源

- `history_tasks/fused_quant_mat_mul_gelu`（2026-06-03）：初始实现尝试使用 910B2 不支持的 `Erf/Tanh` API。改为 AIV 手写 `gelu_erf` 有理多项式近似和 `gelu_tanh` exp 公式后，basic 2/2 PASS，最终 all 22/22 PASS，duration-only 性能门 22/22 PASS。
- 关键代码参考：`history_tasks/fused_quant_mat_mul_gelu/kernel/vector_dequant_gelu.h`。
