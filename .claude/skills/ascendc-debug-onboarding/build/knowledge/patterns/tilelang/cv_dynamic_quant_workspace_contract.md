<!-- 生成物：由 scripts/apply_patches.py 从 vendor/ + patches/overlay/ 重建。
     直接改本文件会被下次重跑静默抹掉——build/ 每次都是 rmtree 后全量重建。
     要改就改 vendor/ 原文、patches/overlay/ 整文件替换，或 apply_patches.py 的变换规则。 -->
# TL-006：CV Dynamic Quant Workspace 合同

- 状态：设计约束
- 命中次数：0
- 有效修复次数：0
- 误用次数：0
- 适用阶段：TileLang
- failure_class：design_contract
- cluster：design_contract / cv_quant_workspace

## 适用场景

CV 算子包含 row-wise / token-wise / group-wise quant、dequant、scale 生成或 scale 消费，且 TileLang 设计需要给 AscendC 转译提供 workspace 合同。

常见结构：

- `C->V`：Cube matmul 后，Vector 做 row-wise absmax、scale、int8 quant。
- `V->C->V`：Vector 先动态量化输入，Cube INT8 matmul，Vector 再 dequant/bias/activation。
- `C->V->C->V`：第一段 Cube/Vector 产生量化或中间尺度，再进入第二段 Cube/Vector。

## 典型现象

- scale tensor 的 shape、dtype 或 producer 不明确。
- row-wise 统计量的作用域不明确，后续 AscendC 容易把 segment-local scale 当成 full-row scale。
- workspace 只写了“临时保存”，没有说明 A/V/C 哪个 stage 读写。
- Python wrapper 用 torch 计算 scale 或 padding，破坏可转译性。

## 修复清单

1. 对每个量化相关 tensor 写清楚合同：
   - `amax` / `scale` / `xq` / `mm` / `dequant` 的 logical shape；
   - storage dtype；
   - compute dtype；
   - producer stage；
   - consumer stage。
2. scale 默认用 fp32 语义描述；若最终 storage 是 fp16/bf16，必须写明 cast 位置和原因。
3. row-wise / token-wise 统计量必须写作用域：
   - full row；
   - M block；
   - N segment；
   - K group；
   - expert group。
4. 如果按 N/group 拆分，而 scale 需要 full-row 统计，必须设计 `partial statistic -> global reduce -> final quant`，不能让每个 segment 独立输出最终 quant。
5. `model_new_tilelang.py` 只能做 kernel 调用、shape/padding/输出分配，不得用 torch/aclnn 计算 scale、quant、dequant 或 matmul 主路径。
6. 若 TileLang runtime 未验证，必须把状态写成 static-only；不要把未跑过的精度当成 PASS pattern。

## 反例和不适用场景

- 只有固定 scale 的普通 cast，不需要 dynamic quant workspace 合同。
- AscendC 中的 vector Div 语义、DataCopyPad 对齐、CrossCore hang 是 AscendC pattern，不在 TileLang pattern 中修。
- attention softmax 的 mask、sumexp、online merge 不属于本 CV quant workspace 合同。

## 证据来源

- `history_tasks/quant_grouped_matmul_dequant_dynamic_pertoken/design/block_level/quant_grouped_matmul_dequant.py`
- `history_tasks/quant_grouped_matmul_dequant_dynamic_pertoken/design/tile_level/quant_grouped_matmul_dequant.py`
- `history_tasks/reshape_matmul_rowwise_quant_int8/model_new_tilelang.py`
- `knowledge/patterns/ascendc/split_n_rowwise_reduce_quant.md`
