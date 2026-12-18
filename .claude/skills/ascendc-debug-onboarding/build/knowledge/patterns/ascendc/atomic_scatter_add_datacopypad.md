<!-- 生成物：由 scripts/apply_patches.py 从 vendor/ + patches/overlay/ 重建。
     直接改本文件会被下次重跑静默抹掉——build/ 每次都是 rmtree 后全量重建。
     要改就改 vendor/ 原文、patches/overlay/ 整文件替换，或 apply_patches.py 的变换规则。 -->
# AC-035: atomic scatter-add with DataCopyPad needs explicit scope and collision stress

- 状态：候选
- 命中次数：1
- 有效修复次数：1
- 误用次数：0
- 适用阶段：AscendC 设计 / 精度调试 / 性能优化

## 适用场景

多个 AIV/AIC 任务会把 tile 局部结果累加到 GM 中的同一输出位置，目标地址由运行时索引决定，例如：

```text
y[rowIndex[token] + shared_input_offset, n:n+tileN] += contribution[token, n:n+tileN]
```

典型算子：

- MoE / grouped matmul finalize routing；
- scatter-add / routing / top-k dispatch 后的输出累加；
- `rowIndex` 允许重复或多个 token 路由到同一输出 row；
- 不希望为 correctness/performance 建完整 float `contrib[M,N]` workspace 再 second finalize。

## 正确用法

原子累加只保护“累加写回”本身，不负责初始化目标，也不负责生产者/消费者同步。推荐顺序：

1. 先用 prologue 或单独路径初始化最终输出 `y`。
2. 初始化完成后做必要同步，例如 MIX AIC/AIV 中的 `SyncAll()`，避免初始化写回和后续 atomic add 竞争。
3. AIV 在 UB 中形成本 tile 的 FP32 contribution。
4. 对每个目标 row 做边界检查；越界 `rowIndex + offset` 必须跳过。
5. 只在 scatter-add 写回区间打开 atomic：

   ```cpp
   AscendC::SetAtomicAdd<float>();
   AscendC::DataCopyPad(yGm[dst * outStride + nOffset], outLocal, copyParams);
   AscendC::SetAtomicNone();
   ```

6. 使用 `DataCopyPad` 处理 tail N / 非 32B 对齐写回；不要把 blockLen 当逻辑元素数误用。
7. atomic scope 不要跨越无关 `DataCopy`，写回后及时 `SetAtomicNone()`。

## 必测用例

普通 no-collision case 通过不足以证明 atomic scatter-add 正确。至少要补：

- 重复 `rowIndex` 的 high-collision case；
- `shared_input_offset > 0` 的 offset-collision case；
- out-of-range `rowIndex + offset` case，确认跳过语义；
- tail N / 小 N case，确认 `DataCopyPad` 写回长度正确；
- 与 reference 的 scatter-add 容差对齐，尤其是 FP32 累加顺序带来的 near-zero relative 差异。

## 常见错误

- 只做普通 `DataCopyPad` 写 GM，重复 `rowIndex` 时发生 lost update。
- 忘记 prologue 初始化和 scatter-add 之间的 sync，导致 atomic add 与初始化互相覆盖。
- `SetAtomicAdd` 后没有 `SetAtomicNone`，污染后续非累加写回。
- 为了规避 atomic nondeterminism 退回完整 float `contrib[M,N]` + second finalize 主路径，导致 duration-only 性能大幅下降。
- high-collision case 慢时只写“atomic 慢”，没有拆分 collision 分布、tileN、AIV 并行、sync 和 GM 写回流量。

## 性能判断

atomic scatter-add 不是总是更快；它的收益来自省掉完整 contribution workspace 和 second finalize pass。若目标 row 高度集中，atomic 可能在 GM 写回上串行化。判断方式：

- 先跑 duration-only gate，不用 host wall-clock 判断。
- 对比 high-collision 与 no-collision case 的 speedup。
- 若 high-collision 变成瓶颈，优先调 tileN、AIV 分工、row batching 或局部归并；不要直接退回完整 `contrib[M,N]`。

## 证据来源

- `history_tasks/grouped_matmul_finalize_routing_a8w8_pertoken/kernel/vector_finalize.h`
- 本次 finalize-routing OPS-guided 预实验采用 `SetAtomicAdd<float>() + DataCopyPad + SetAtomicNone()` 直接 scatter-add 到最终 `y`，correctness `22/22 PASS`。
- collision stress 结果：`general[18]` high-collision PASS 且 duration-only speedup `8.877x`；`general[19]` offset-collision PASS 且 speedup `4.758x`。
