<!-- 生成物：由 scripts/apply_patches.py 从 vendor/ + patches/overlay/ 重建。
     直接改本文件会被下次重跑静默抹掉——build/ 每次都是 rmtree 后全量重建。
     要改就改 vendor/ 原文、patches/overlay/ 整文件替换，或 apply_patches.py 的变换规则。 -->
# AC-028：直接 TBuf GM->UB 后立刻 Vector 消费需要 MTE2_V 事件

- 状态：候选
- 命中次数：2
- 有效修复次数：2
- 误用次数：0
- 适用阶段：AscendC 精度调试

## 适用场景

AscendC Vector kernel 中使用 `TBuf<VECCALC>` 或直接 LocalTensor buffer，从 GM `DataCopy` / `DataCopyPad` 到 UB 后，马上用 `Mul`、`Add`、`Cast` 等 Vector 指令消费该 UB 数据。

典型路径：

```cpp
DataCopy(scaleLocal, scaleGm[offset], copyLen);
Mul(outLocal, accLocal, scaleLocal, elemCount);

DataCopy(yRefLocal, yRefGm[offset], copyLen);
Add(outLocal, outLocal, yRefLocal, elemCount);
```

本 pattern 特别适用于 C->V 或 C0->V1 后处理：Cube 先产出 workspace，Vector 再读取 scale / bias / yRef 等 GM 张量做反量化、加法或激活。

## 典型现象

- 部分小 M / tail M case 精度失败，整齐 case 可能通过。
- 输出看起来等于前一段贡献值，但少加了后续 GM 输入，例如 `yRef`、bias 或 scale。
- debug 某一行时，candidate row 与 matmul contribution 一致，说明 Cube / workspace 本身正确，后续 Vector add/mul 使用了旧 UB 数据或未完成搬运的数据。
- 在 `DataCopy` 后只加 `PipeBarrier<PIPE_MTE2>` 仍不能稳定修复。

## 根因

直接 `TBuf` GM->UB 搬运后，后续 Vector 指令与 MTE2 搬运之间需要显式的 MTE2 到 V 依赖。`TQue` 的 `EnQue/DeQue` 队列协议通常会建立生产消费关系，但直接 `TBuf` + `DataCopy` + 立即 Vector 消费时，不能默认认为 V 指令一定看到搬运完成的数据。

缺少依赖时，Vector 可能读到旧 UB 内容、0、或上一轮残留，表现为首行/首拍尤其明显。

（循环复用变体）若同一 raw `TBuf` 在**循环里每次迭代复用**、且只有**单迭代内** `SetFlag/WaitFlag<MTE2_V>`，则缺少跨迭代排序：iter-(b+1) 的 `DataCopyPad` 会在 iter-b 的 `Cast` 还在读时覆写同一 buffer → 取到错行；典型征兆是**中间行错、边界行靠 lane warmup/drain 侥幸对**。此时仅补单迭代 MTE2_V 不够，应把该 GM→UB load 改走 `VECIN TQue`（depth 2）：Alloc→DataCopyPad→EnQue→DeQue→Cast→Free，由 TQue 生命周期强制跨迭代 MTE2↔V 排序。

## 修复清单

1. 对每个直接 GM->UB 后马上 Vector 消费的 `TBuf` read，在 `DataCopy` 后增加 `HardEvent::MTE2_V`。
2. 事件放在对应 `DataCopy` 之后、第一条消费该 LocalTensor 的 V 指令之前。
3. 使用全局 `GetTPipePtr()` 获取 event id，不要写成 `AscendC::GetTPipePtr()`。
4. 若同一 kernel 里有多个独立 GM->UB 输入，例如 `scale2` 和 `yRef`，每个输入在消费前都要保证 MTE2_V 可见性。
5. 修复后先复现最小失败 case，再跑 full correctness。

推荐写法：

```cpp
event_t e = static_cast<event_t>(
    GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE2_V));
AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(e);
AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(e);
```

## 不适用场景

- 通过 `TQue` 完整 `AllocTensor -> DataCopy -> EnQue -> DeQue` 传递的数据，优先检查队列使用是否正确。
- 纯 GM->UB->GM 搬运转发优先读 AC-005；本条处理的是 GM->UB 后立即被 V 指令消费。
- 如果输出完全随机、大面积错位或偶奇行污染，先排查 UB layout / DataCopyPad 行 padding / workspace stride。

## 证据来源

- `history_tasks/quant_grouped_matmul_inplace_add_tc_perchannel`（2026-06-09）：all correctness 曾停在 12/22 PASS。repeat case1 显示 row0 的 64 列输出等于 matmul contribution，少加 `yRef`。
- 根因是 `DequantAddKernel` 中 `scale2` / `yRef` 通过直接 `TBuf` GM->UB `DataCopy` 后立即被 `Mul` / `Add` 消费。
- 在 `scale2` 和 `yRef` 的 `DataCopy` 后分别增加 `HardEvent::MTE2_V` `SetFlag` / `WaitFlag` 后，repeat case1 16/16 zero error，final all correctness 22/22 PASS zero error。
- `history_tasks/grouped_matmul_finalize_routing_a8w8_pertoken/kernel/vector_finalize.h`（v1.2，2026-06-23）：prologue per-output-row 循环复用 raw `bf16Buf_/fp32Buf_` 只有单迭代 MTE2_V → 中间行错、边界行对；改走 VECIN TQue（depth 2）后 prologue 全行 EXACT。详见 已归档的 curation 记录（候选 3）。
