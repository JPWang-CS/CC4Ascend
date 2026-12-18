# gqa_group_head_writeback（P_gqa_group_head_writeback）

> 补全 P_gqa_group_head_writeback 在两个 attention 算子上的**变体形态**命中点：`quant_flash_attn`（MX-FP8 量化 attention 的 cube 融合反量化 epilogue 写回）与 `scatter_pa_kv_cache_with_k_scale`（A2A3 SIMT paged KVCache scatter 写回）。与 AC-006（同 pattern 的跨算子总览，覆盖 IFA / PFA / sparse_flash_mla / sparse_flash_mla_grad 的**经典连续 GM 输出区**形态）互补。本文件两个变体的判别性指纹与 AC-006 一致：MQA 全过 / GQA 才败；差异在**写回目标**——一个是 cube Fixpipe 落点、一个是经 block_table 间接寻址的散点物理 cache 块，形态不同但根因同构（逻辑 group 边界与物理写回块边界错位）。

## pattern 本质（什么失效、为什么——硬件/算法根因）

失效根因与 AC-006 同源——**逻辑 group 边界（`groups = nheads_q / nheads_kv` 个真实 Q head）与物理写回块边界（`hPerBlock` / scatter 单次写回粒度）错位**，叠加 GQA 分组调度对 group 边界感知缺失。本文件两变体的特殊点：

1. **`quant_flash_attn` 的写回点不在普通 Vec Fixpipe，而在 MX-FP8 cube 融合反量化的 matmul epilogue**。`quant_flash_attn_block_cube_mxfp8.h:585` 的 `MatmulFullMX` 把 scale 进 L0A/L0B 与权重一起做 cube 融合反量化，反量化后的 Q head 结果经 Fixpipe 写回 GM。GQA 下 attention 按 `(batch, seq, kv_group)` 分 task，每个 task 内部把 `groups = n2Size` 个 Q head 补齐到 cube 物理块（`hPerBlock`，典型 16/64）行。若 epilogue 写回 validRows 取 `hPerBlock` 或全局 `nheadsQ - globalHeadStart`（把当前物理块当单一 group 的 MQA 思维），padding 出来的 `hPerBlock - (groups % hPerBlock)` 行会落进 GM 中紧随其后的下一个 kv_group 输出区。`n2Size`（GQA gSize）`>1` 才触发；`n2Size==1`（MQA，退化为全 H 一个 group）padding 行落自身尾部不污染他人，故全过。

2. **`scatter_pa_kv_cache_with_k_scale` 的写回目标是 paged KVCache 的散点物理块，不是连续 GM 输出区**。A2A3 SIMT 路径（`scatter_pa_kv_cache_with_k_scale_simt.h`）按 token/head 经 `block_table[slot][seq_idx//blockSize]` 二级间接定位物理块后写回 K/V（并融合 k_scale 反量化）。这里"group head 边界"问题换形态：**slot/head 维的 guard 与边界**。`scatter_pa_kv_cache_with_k_scale_simt.h:76` 的 slot guard（`slot<0 || slot>=maxSlot continue`）只防 slot 越界，不防 head 维越界——若 scatter 写回按物理 head 块粒度（`headPerCopy`/`hPerBlock`）计算写回 head 数，未按当前 kv_group 真实 head 边界 `groupHeadEnd = (curKVGroup_+1)*groups` 截断，GQA 下 padding head 的 scatter 写会落到相邻 group 拥有的 head 行对应的物理 cache 块。因 paged cache 物理块散落（经 block_table 间接），"相邻 group 污染"不再表现为 GM 连续区间相邻，而是**物理块 ID 经 block_table 映射后撞进相邻 group 的 head 行 slot**——污染更隐蔽，DumpTensor 须沿 block_table 反向 trace 才看到 head 维错位。

硬件层面：两者都是 GM/cache 写回落点越界，**不涉及跨核同步、不涉及 fence**。`quant_flash_attn` 是 cube Fixpipe 落点越界；`scatter_pa` 是 SIMT scatter 写目标 slot/head 越界。算法层面：MQA 全过 / GQA 才败的指纹两变体都成立——`n2Size==1`/`nheads_kv==1` 时无 group 边界，padding/guard 外 head 落自身区，不污染他人；切到 `>1` 即失败。

## 跨算子命中点（算子|类|命中分支 file:line|失效模式）

| 算子 | 类 | 命中分支 file:line | 失效模式 |
|---|---|---|---|
| quant_flash_attn | attention | MX-FP8 cube 融合反量化 matmul epilogue 写回，`quant_flash_attn_block_cube_mxfp8.h:585`（`MatmulFullMX` 写回点）；GQA `n2Size>1` 分组场景 | GQA 按 kv_group 分 task 时，Q head 维补齐到 cube 物理块 `hPerBlock` 后，epilogue Fixpipe 写回 validRows 取 `hPerBlock`/全局 `nheadsQ`，padding head 行落进相邻 kv_group 输出区；`n2Size==1`（MQA）全过 / `n2Size>1` 才败，p50=0 p99 抬高 |
| scatter_pa_kv_cache_with_k_scale | attention | A2A3 SIMT KVCache scatter 写回，`scatter_pa_kv_cache_with_k_scale_simt.h:76`（slot guard `slot<0 \|\| slot>=maxSlot continue`）；写回按 head 物理块粒度 `headPerCopy` 计算写回 head 数 | scatter 写回 K/V（融合 k_scale 反量化）按 head 物理块粒度落点，未按当前 kv_group 真实 head 边界 `groupHeadEnd` 截断；GQA 下 padding/guard 外 head 的 scatter 经 block_table 间接落进相邻 group head 行对应的物理 cache 块，污染沿 block_table 反向才见 head 维错位；MQA（`nheads_kv==1`）全过 / GQA 才败 |

> 命中点说明：file:line 取自 manifestations 与 X19 paged-KV 间接寻址簇已 trace 锚点（`quant_flash_attn_block_cube_mxfp8.h:585` MatmulFullMX、`scatter_pa_kv_cache_with_k_scale_simt.h:76` slot guard）。具体写回行数/head 数计算点须在源码 CopyOut/Finalize/scatter 写回 validRows 计算处按"group head 边界是否落地"复核。覆盖 2 算子，全部 attention 类。与 AC-006（5 attention 算子经典形态）合起来共覆盖 7 算子，无重叠。

## 判据/信号（怎么识别——错误码/现象/精度特征）

精度特征（强信号）：

- **MQA 全过 / GQA 才败**：`quant_flash_attn` 看 `n2Size`（GQA gSize）；`scatter_pa_kv_cache_with_k_scale` 看 `nheads_kv`。`==1` 全量 PASS、`>1` 才 FAIL 是本 pattern 两变体的判别性指纹。
- **大部分元素正确，仅少量 head/token 污染**：误差分位 `p50=0`、`p90` 小，`p99`/`p99.9` 抬高。`quant_flash_attn` 污染在相邻 group 边界 head；`scatter_pa` 污染在经 block_table 映射后撞进相邻 group head 行的物理 cache 块。
- **`groups < hPerBlock` 或非完整块时高发**：`quant_flash_attn` 典型 `nheads_q=40, nheads_kv=8, groups=5, hPerBlock=16`（`groups<16` 块内 11 行 padding）；`scatter_pa` 看 `headPerCopy` 与 `groups` 关系，`headPerCopy > groups` 时单次 scatter 跨 group 边界。
- **污染方向有规律**：`quant_flash_attn` 是"padding head → GM 中相邻 group 头部"系统性错位；`scatter_pa` 是"guard 外/padding head → block_table 映射后相邻 group head 行 slot"，须沿 block_table 反向 trace。
- **DumpTensor 观察**：`quant_flash_attn` 读入/scale/反量化/cube 计算全对，唯独 epilogue Fixpipe 写回点把 padding head 落进相邻 group；`scatter_pa` K/V 读入与 k_scale 反量化对，唯独 scatter 写目标 slot/head 越界——"读对、算对、写错 group"。

排除信号（不是本 pattern）：

- MQA（`n2Size==1` / `nheads_kv==1`）即失败 → 先查数学公式、矩阵布局、scatter block_table 间接寻址是否对（X19），不属本 pattern。本 pattern 仅 GQA `>1` 触发。
- `quant_flash_attn` 污染与 MX-FP8 scale 布局/反量化精度相关（全 head 同分布，非 group 边界）→ MX-FP8 精度路径，非 head 边界。
- `scatter_pa_kv_cache_with_k_scale` 污染与 slot 越界（`slot>=maxSlot`）相关而非 head 维 → slot guard 问题（`:76`），非 group head 边界；若 guard 已对仍污染才回到本 pattern。
- scatter 写回字节非 lastDim（32/sizeof）对齐致丢字节 → AC-008/NZ 尾轴对齐，维度是 dim0 而非 head。
- 反向算子（sparse_flash_mla_grad）梯度跨 group 污染 → AC-006 已覆盖，本文件不含。

判别要点：先确认是否 GQA（`n2Size>1`/`nheads_kv<nheads_q`）；再确认是否仅 `>1` 失败、污染是否按 group 边界规律分布、是否集中在 `groups<hPerBlock`/`headPerCopy>groups`；三者皆符即本 pattern。

## 规避（怎么写 kernel 不踩——正向建议）

### group head 边界截断（两变体通用）

1. 写回前先算当前 group 真实结束位置：`groupHeadEnd = (curKVGroup_ + 1) * groups`，`curKVGroup_` 是当前 task 的 kv_group 序号，`groups = nheads_q / nheads_kv`（`quant_flash_attn` 的 `n2Size` 即 `groups`）。
2. 用 `groupHeadEnd - globalHeadStart` 算 `maxValidRows`，**不要直接用 `nheadsQ - globalHeadStart`**（后者把 padding head 算进有效区，是根因）。
3. 写回 validRows 取 `min(maxValidRows, hPerBlock)`：块完全在 group 内取 `hPerBlock`；跨 group 边界取 `maxValidRows` 截断；`globalHeadStart >= groupHeadEnd` 完全落 padding 区直接跳过写回。
4. **所有写回点统一截断**：`quant_flash_attn` 的 cube epilogue Fixpipe 写回行数 + 清零/初始化范围；`scatter_pa` 的 scatter 写回 head 数（`headPerCopy` 按有效 head 截断）+ slot guard 之外再加 head guard。

### 变体专属

5. **`quant_flash_attn` MX-FP8 epilogue**：cube 融合反量化的 `MatmulFullMX`（`quant_flash_attn_block_cube_mxfp8.h:585`）写回点不要当黑盒——GQA 下 epilogue 同样按 group 截断，反量化结果写回 validRows 从 tiling↔kernel 契约读 `groups`/`groupHeadEnd`，不从物理块/全局 `nheadsQ` 推。
6. **`scatter_pa_kv_cache_with_k_scale` SIMT scatter**：`simt.h:76` 的 slot guard（`slot<0 || slot>=maxSlot`）只防 slot 越界，须补 head 维 guard：`headIdx >= groupHeadEnd` 时跳过当前 head 的 scatter 写。scatter 目标物理块经 `block_table[slot][seq_idx//blockSize]` 间接定位（`:79-82` PagedSlotOffset），head 维越界不会因物理块散落而被天然隔离——padding head 仍会撞进相邻 group head 行的物理块，guard 必须显式写在 scatter 之前。

### 不要这样修

7. **不靠"所有 groups 都是 hPerBlock 倍数"兜底**：`n2Size==1`/MQA/`groups` 恰整块通过只是巧合，GQA + `groups<hPerBlock` 必败。截断逻辑必须写进 kernel，不依赖输入约束。
8. **不把 `nheadsQ - globalHeadStart` 当 validRows**：这是 MQA 思维，GQA 必越界。必须 `groupHeadEnd - globalHeadStart`。
9. **scatter 不要只截 slot 不截 head**：`scatter_pa_kv_cache_with_k_scale` 加了 slot guard 不等于加了 head guard——slot 在界内、head 越界仍污染相邻 group。两维 guard 独立。
10. **不把高阶 API / cube fusion 当黑盒**：`MatmulFullMX` epilogue、SIMT scatter 路径的 group head 边界须在校验/适配层确认传透，合同写进 tiling↔kernel 契约（`curKVGroup_`/`groups`/`groupHeadEnd` 进 TilingData），写回/scatter 从契约读。

### 验证纪律

11. 修复后优先复验 **`n2Size>1`/`nheads_kv>1` 且 `groups<hPerBlock`/`headPerCopy>groups`** 的 case（如 `nheads_q=40, nheads_kv=8, hPerBlock=16`），不能只验 MQA 或 `groups` 整块。
12. `scatter_pa_kv_cache_with_k_scale` 须沿 block_table 反向 trace 物理块归属验证 head 维无越界——paged cache 物理散落，DumpTensor 直接看 GM 连续区间看不到相邻 group 污染。

## 关联优化技巧（与哪些 techniques/ 技巧相关，互引）

- **AC-006 gqa_group_head_writeback（同 pattern 总览）**：本文件是其变体补全。AC-006 覆盖 IFA / PFA / sparse_flash_mla / sparse_flash_mla_grad 的经典 Q-head-padding 越界形态（连续 GM 输出区相邻 group 污染）；本文件补 `quant_flash_attn`（MX-FP8 cube epilogue 写回）与 `scatter_pa_kv_cache_with_k_scale`（SIMT paged KVCache scatter 写回）两个变体。判别按"MQA 全过 / GQA 才败 + group 边界规律分布"统一指纹；形态按写回目标（连续 GM 区 vs 散点 paged cache 块）区分。
- **X19 paged-KV block_table 间接寻址（techniques/）**：`scatter_pa_kv_cache_with_k_scale` 的 scatter 写回经 block_table 二级间接定位物理块（`scatter_pa_kv_cache_with_k_scale_simt.h:76-82`），head 维越界经 block_table 映射后才显形。X19 讲间接寻址机制与 slot guard（`:76`），本 pattern 讲 head 维 guard 缺失——两者叠加时 scatter 写回既需 slot guard（X19 已给）又需 head 维 guard（本 pattern）。
- **AC-008 datacopypad_blocklen_byte_alignment**：同属尾部对齐类负优化。AC-008 是写回字节粒度（32B）截断致丢字节；本 pattern 是写回 head 行粒度（`hPerBlock`/`headPerCopy`）越界致跨 group 污染。`scatter_pa` NZ 路径 lastDim=32/sizeof 对齐（X19 已记）与本 pattern 的 head 维截断是两个独立维度，须分别处理。
- **AC-007 tnd_valid_row_clamping**：同属"逻辑边界与物理块边界错位"族。AC-007 是 seq 维（q_len 非 BLOCK_M 倍数），本 pattern 是 head 维（groups 非 hPerBlock 倍数）。结构同构（`groupHeadEnd - globalHeadStart` 对应 `min(q_len - localBx*BLOCK_M, BLOCK_M)`），变长 + GQA 叠加时两维都要截断。
- **techniques/ attention quant（attention/quant.md）+ split-and-core（attention/split-and-core.md）**：`quant_flash_attn` 的 MX-FP8 cube 融合反量化写回（quant.md 范畴）与 GQA 按 kv_group 分 task 调度（split-and-core.md 的 N 分核/SPLIT_G）是本变体的两个上下文；设计 task 调度时即应把 group head 边界截断作合同写进 tiling↔kernel 契约，不要事后补。
