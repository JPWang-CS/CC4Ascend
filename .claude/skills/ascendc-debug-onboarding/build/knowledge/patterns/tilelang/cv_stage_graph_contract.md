<!-- 生成物：由 scripts/apply_patches.py 从 vendor/ + patches/overlay/ 重建。
     直接改本文件会被下次重跑静默抹掉——build/ 每次都是 rmtree 后全量重建。
     要改就改 vendor/ 原文、patches/overlay/ 整文件替换，或 apply_patches.py 的变换规则。 -->
# TL-005：CV TileLang Stage Graph 合同

- 状态：设计约束
- 命中次数：0
- 有效修复次数：0
- 误用次数：0
- 适用阶段：TileLang
- failure_class：design_contract
- cluster：design_contract / cv_stage_graph

## 适用场景

阶段一 TileLang 默认是静态设计校验。当前算子存在 Cube / Vector 融合、workspace 传递、多 stage 流水或后续需要转译 AscendC 时，先用本 pattern 固化 CV stage graph。

典型结构包括：

- 纯 Vector：`V`
- 单段 Cube 后处理：`C->V`
- 输入量化再 Cube 再后处理：`V->C->V`
- 多段 Cube / Vector：`C->V->C`、`C->V->C->V`
- workspace handoff loop、routing / scatter / gather / atomic writeback

## 典型现象

- 结构自检失败，原因是 C/V stage 边界不清楚。
- `model_new_tilelang.py` 能 import，但设计文档无法说明 workspace producer/consumer。
- AscendC 转译阶段不知道某个中间值应该由 AIC 还是 AIV 产生。
- agent 把 attention pipeline、softmax、Q/K/V 术语套到普通 CV 算子上。

## 修复清单

1. 在 block-level 设计中显式写 `cv_sequence`，不要只写自然语言。
2. 每个 stage 标注：
   - stage id：`V0`、`C0`、`V1` 等；
   - domain：Vector 或 Cube；
   - 输入来源：GM、workspace、local tile、常量；
   - 输出去向：workspace、GM、local consumer；
   - compute dtype 和 storage dtype；
   - reduce axes 和 traverse axes。
3. 对每条跨 stage 边写 workspace marker：
   - producer；
   - consumer；
   - logical shape；
   - dtype；
   - involved axes；
   - sync intent name。
4. 如果 stage graph 超过一段 C/V，必须画 producer-consumer edge，不允许只写“融合处理”。
5. 只用 `patterns/tile-design/` 的 CV 模板，不读取 attention-specific 模板。
6. 结构完成后再进入 split decision；不要在 stage graph 未定时直接写 tile-level kernel。

## 反例和不适用场景

- 纯 elementwise 单 stage 且无 workspace 的算子，只需记录 `V` stage，不需要制造 C/V graph。
- attention / FlashAttention / PageAttention 不是本 CV skill 的默认目标；不要用 Q/K/V、softmax、causal mask 解释普通 quant/matmul CV 算子。
- AscendC 运行时 timeout 或 numerical mismatch 不直接归因于本 pattern，应转入 AscendC debug。

## 证据来源

- `patterns/tile-design/02_dependency_model.md`
- `patterns/tile-design/04_design_skeleton.md`
- `history_tasks/quant_grouped_matmul_dequant_dynamic_pertoken/design/block_level/quant_grouped_matmul_dequant.py`
- `history_tasks/grouped_matmul_a8w8o16_pertoken_cv/model_new_tilelang.py`
