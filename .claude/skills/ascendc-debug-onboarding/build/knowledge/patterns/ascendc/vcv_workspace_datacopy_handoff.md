<!-- 生成物：由 scripts/apply_patches.py 从 vendor/ + patches/overlay/ 重建。
     直接改本文件会被下次重跑静默抹掉——build/ 每次都是 rmtree 后全量重建。
     要改就改 vendor/ 原文、patches/overlay/ 整文件替换，或 apply_patches.py 的变换规则。 -->
# AC-017：V->C->V 跨阶段 workspace handoff 避免大量标量 GM SetValue/GetValue

- 状态：候选
- 命中次数：1
- 有效修复次数：1
- 误用次数：0
- 适用阶段：AscendC

## 适用场景

AscendC Cube+Vector 融合 kernel 中，AIV 阶段把量化后的 A/B、scale、mask、partial metadata 等写入 GM workspace，AIC 或下一轮 AIV 再消费这些数据。尤其适用于：

- V->C->V 动态量化 matmul；
- per-token / per-group quantization；
- B scale、A scale、B int8、partial int32 等跨阶段复用；
- host 侧 dump workspace 看起来正确，但 Cube partial 或最终输出仍错误。

## 典型现象

- `A_ws`、`B_ws`、`S1/S2_ws` 在 host 最终 dump 中看起来正确。
- 但 `P_ws != A_ws @ B_ws`，说明 Cube 实际消费路径看到的不是最终 dump 中的数据。
- 或 `P_ws` 正确，但 dequant 输出像用了上一组 `S1/S2`。
- bad mask 能被 stale scale 解释，例如：

  ```python
  wrong = p_cur * s1_cur * s2_prev + bias
  ```

  或：

  ```python
  wrong = p_cur * s1_prev * s2_cur + bias
  ```

- 误差不是随机噪声，而是“上一组/上一列/上一 K group”的系统性残留。

## 常见原因

`GlobalTensor::SetValue` / `GlobalTensor::GetValue` 是方便的标量接口，但不适合作为高频跨 V/C 阶段 handoff 的主路径。它可能让 host 最终可见结果正确，但 AIC/AIV 消费阶段看到 stale 数据，特别是在 repeated K group、N block 或多 task 复用 workspace 时。

这类问题容易误导调试：如果只看最终 workspace dump，会以为 quant 或 scale 已正确，从而错误地去改 Cube 或 dequant 公式。真正的问题是中间消费者看到的数据可见性和交接方式不稳定。

## 诊断方法

不要只比较最终 output。对复杂 V->C->V 算子，先建立分层 debug：

```python
debug = run_op_debug(x1, x2, bias)
a_ws = debug["a_ws"]
b_ws = debug["b_ws"]
s1_ws = debug["s1_ws"]
s2_ws = debug["s2_ws"]
p_ws = debug["p_ws"]
out = debug["out"]
```

再在 torch NPU reference 侧构造同层结果：

```python
s1_ref = torch.max(torch.abs(x1), dim=-1, keepdim=True).values / 127
a_ref = torch.round(x1 / s1_ref).clamp(-127, 127).to(torch.int8)

s2_ref = torch.max(torch.abs(x2), dim=-2, keepdim=True).values / 127
b_ref = torch.round(x2 / s2_ref).clamp(-127, 127).to(torch.int8)

p_ref = torch.matmul(a_ref.to(torch.int32), b_ref.to(torch.int32))
out_ref = p_ref * s1_ref * s2_ref + bias
```

分层判断：

- `A_ws != a_ref`：A quant 或 A workspace 写入错误。
- `B_ws != b_ref`：B quant 或 B workspace 写入错误。
- `A_ws == a_ref` 且 `B_ws == b_ref`，但 `P_ws != p_ref`：Cube 消费 handoff 或 AIC 读取布局错误。
- `P_ws == p_ref`，但 `out != out_ref`：dequant、scale 读取、bias 或输出写回错误。

## 修复清单

1. 跨阶段共享的 B int8、S1、S2 等数据优先在 UB 内形成完整 tile/vector。
2. 用 `DataCopy` / `DataCopyPad` 批量写 GM workspace，不要逐元素 `SetValue`。
3. 下游消费 scale 时，先用 `DataCopy` 把 S1/S2 拉到 UB，再用 UB 数据参与 `Muls/Mul`。
4. 每次 UB->GM handoff 后补覆盖写入可见性的 barrier，例如 `PipeBarrier<PIPE_MTE3>()` 或必要时 `PipeBarrier<PIPE_ALL>()`。
5. 在通知 AIC 消费前，确保本轮 A/B/scale 全部写完并排空到可见状态。
6. 修复后用 A/B/S/P/out 分层 debug 验证，而不是只看最终 output。

## 反例和不适用场景

- 只写少量 debug 标志，且不会被 AIC/AIV 高速消费的标量，仍可用 `SetValue`。
- 如果 source reference 本身错误，或者 pybind debug dump 有 `storage_offset` 错误，应先修 debug 工具。
- 如果错误集中在非 32B 尾写回，应优先读 AC-008。

## 证据来源

- `history_tasks/quant_batch_matmul_v4_gb_dynamic_pergroup`（2026-06-03）：B/S1/S2 通过标量 GM 路径时，host-visible workspace 可正确但 Cube/dequant 消费出现 stale 数据。改为 UB 形成数据并通过 `DataCopy` 写入/读取后，最终 22/22 accuracy PASS。
- 相关但不同的旧 pattern：AC-005 关注 `GM -> UB -> GM` 连续搬运 fence；本条关注 V->C->V 跨阶段共享数据不应依赖大量标量 GM handoff。
