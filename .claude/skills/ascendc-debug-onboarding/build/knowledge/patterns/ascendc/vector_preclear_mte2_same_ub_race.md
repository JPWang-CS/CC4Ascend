<!-- 生成物：由 scripts/apply_patches.py 从 vendor/ + patches/overlay/ 重建。
     直接改本文件会被下次重跑静默抹掉——build/ 每次都是 rmtree 后全量重建。
     要改就改 vendor/ 原文、patches/overlay/ 整文件替换，或 apply_patches.py 的变换规则。 -->
# AC-049：同一 UB 上 Vector 预清零与 MTE2 搬入的 writer race

- 状态：候选
- 命中次数：1
- 有效修复次数：1
- 误用次数：0
- 适用阶段：AscendC precision / pipeline debug

## 适用场景

Vector stage 把 GM 数据搬到 VECIN/TQue local tensor 前，先用 `Duplicate` 或其它 PIPE_V 指令清零同一 UB 地址，再立即用 MTE2 `DataCopyPad` 覆写；代码只放了 `PipeBarrier<PIPE_V>`，或假设同一 C++ 语句顺序自然约束 V→MTE2。

## 典型现象

- 首个 task 或受控 affine path正确，连续多 task 后出现稀疏零值或随机大误差。
- sampled local arithmetic 与写回链正确，但 tensor-wide 结果随 task 顺序出现缺失。
- 加 MTE3 drain 只有部分改善；盲加 event 可能进一步放大误差。
- `DataCopyPadExtParams` 已配置右侧 padding，因此全 buffer 预清零在语义上是冗余的。

## 可复用判定链

1. 用 affine-only、zero-input/nonzero-bias 或单 task probe 区分公式错误与多 task 生命周期错误。
2. 枚举同一 UB 的所有 writer，并标注 pipeline；`PipeBarrier<PIPE_V>` 只约束 PIPE_V，不能建立 PIPE_V→MTE2 的跨流水依赖。
3. 若 `DataCopyPad` 的 pad 参数已经定义无效区填充值，优先删除冗余 `Duplicate` writer，而不是增加宽泛 barrier 或猜测 event 配对。
4. 删除后先验证 corruption signature 是否显著收敛，再继续定位独立的 Cube/layout/数值问题；部分收敛不能被写成 full fix。

## 反例和边界

- 如果预清零与搬运使用不同 UB buffer，本 pattern 不适用。
- 如果 invalid region 后续会被 Vector 指令按 physical pitch 读取，必须先证明 `DataCopyPad` 的 padding 覆盖该区域；不能直接删除必要初始化。
- GM 写回后的 UB 重用属于 MTE3 生命周期，应先查 AC-012；不要把两个方向的依赖混为一类。

## 证据来源

- `gemm_biasadd_hardtanh_mish_groupnorm_custom`（2026-07-20）：Vpre/Vgn 的 GM→UB helper 在同一 VECIN 上执行 `Duplicate` 后接 `DataCopyPad`，仅有 PIPE_V barrier。此前 FP16/BF16 最大误差为双位数且 affine probe 出现稀疏零；删除预清零并使用 `DataCopyPad` 原生 right-padding 后，FP16/BF16 最大误差分别收敛到 0.9333/0.8848。后续 one-hot probe 证明剩余大面积 mismatch 是独立的 Cube B fractal 问题，最终 full 22/22 PASS。
