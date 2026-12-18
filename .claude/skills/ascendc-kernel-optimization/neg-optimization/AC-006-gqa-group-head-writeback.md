# gqa_group_head_writeback（AC-006）

> GQA（Grouped-Query Attention，`nheads_kv < nheads_q`，每个 kv_group 拥有 `groups = nheads_q / nheads_kv` 个真实 Q head）按 `(batch, seq, kv_group)` 分 task 调度时，为对齐 Cube/CV 1:2 或 N 分核物理块，把 Q head 维补齐到 16 / 64 行（`hPerBlock`）；写回输出时若按物理块 `hPerBlock` 或全局 `nheadsQ` 计算 `validRows`，未按"当前 kv_group 真实 head 边界"截断，padding 出来的多余 head 行会落到下一个 kv_group 的输出区间，相邻 group 互相污染。`nheads_kv=1`（MQA，退化为无 group 边界）全量通过、`nheads_kv>1` 才失败，是本 pattern 的指纹。

## pattern 本质（什么失效、为什么——硬件/算法根因）

失效根因是**逻辑 group 边界与物理 head 块边界错位**，叠加 GQA 分组调度对 group 边界感知的缺失：

1. **物理 head 块是执行/写回单元**。Cube/CV 1:2 对齐与 N 分核要求 Q head 维按 `hPerBlock`（典型 16 或 64）补齐成完整块。kernel 以 `hPerBlock` 行为一个 Q head block 调度计算与写回，Vec 侧写回点天然按 `hPerBlock` 行物理落点。这是执行层固有粒度，不是 bug。
2. **GQA group 是逻辑所有权边界**。每个 kv_group 只拥有 `groups = nheads_q / nheads_kv` 个真实 Q head。padding 补出的 `hPerBlock - (groups % hPerBlock)` 行（当 `groups < hPerBlock` 或 `groups` 非完整块时）在逻辑上不属于任何 group，是"块内空 head"。
3. **写回点不感知 group 边界**。若写回按物理 `hPerBlock` 行落点（validRows 直接取 `hPerBlock` 或 `nheadsQ - globalHeadStart`），padding 出来的多余 head 行会落进 GM 中相邻 group 的输出区间——因为 GQA 输出在 H 维紧密排列无 group 间 padding。
4. **task 按 kv_group 分解放大错位**。GQA 把 task 按 `(batch, seq, kv_group)` 切分，每个 task 内部只处理一个 group 的 `groups` 个真实 head。若 task 内写回仍按全局 `nheadsQ` 推 validRows（而非当前 group 的真实 head 边界 `groupHeadEnd - globalHeadStart`），跨 task 的写回区间会重叠到相邻 group。

硬件层面：这是 GM 写回落点越界，**不涉及跨核同步、不涉及 fence**。Vec 侧 `Fixpipe` / `DataCopy(gmOut, ubResult, ...)` 按物理块行数落点，写回单元不感知"这几行是 padding"。算法层面表现：MQA（`nheads_kv=1`）无 group 边界（全 H 维一个 group），padding 行落在自身 group 尾部、不污染他人，故全过；GQA（`nheads_kv>1`）一旦 `groups < hPerBlock` 或非整块，padding 行越过 group 边界，相邻 group 被污染——"MQA 全过、GQA 才败"是本 pattern 的指纹。

## 跨算子命中点（算子|类|命中分支 file:line|失效模式）

| 算子 | 类 | 命中分支 file:line | 失效模式 |
|---|---|---|---|
| incre_flash_attention | attention | IFA GQA 场景，`EnableCubeViewMM` 的 `nNumOfQInOneGroup>1` 分支 | GQA group 内 Q head 按 `hPerBlock` padding 后写回未按 group 真实 head 边界截断，padding head 行落进相邻 group 输出区 |
| kv_quant_sparse_flash_attention | attention | sparse topk `sparseBlockCount` 路径（已验证证据源） | sparse + GQA 叠加：sparse 块选择与 group head 写回边界解耦，写回 validRows 用物理块/全局 nheadsQ 致相邻 group 互相污染 |
| prompt_flash_attention | attention | PFA 高阶 API BNSD/BSH **N 分核** `PromptFlashAttentionS1s2Bns1X910`，GQA 场景写回 | GQA 按 kv_group 分任务时 padding 出来的 head 行不能写回到下一个 group；写回用物理块 `hPerBlock` 或全局 `nheadsQ` 算 validRows 未按当前 group 真实 head 边界截断；`nheads_kv=1` 全过 / `nheads_kv>1` 才败，p50=0 p99 抬高 |
| sparse_flash_mla | attention（sparse / shared-KV MLA / Flash-Attention-V2 family） | GQA `SPLIT_G`（`gSize>64`）与 arch22 多 group 写回 | MLA 共享 KV + GQA 分组，`SPLIT_G` 按 group 切分时 group 写回边界与物理 head 块不对齐，多 group 写回越界 |
| sparse_flash_mla_grad | attention | backward GQA 写回路径 | 反向梯度写回同样按物理 head 块落点，group 边界未被截断，dQ/dKV 梯度跨 group 污染 |
| moe_distribute_combine_setup | MC2（MoE 通信类） | arch22 SDMA `batchItemInfo(7)` 长度字段（`op_kernel/arch22/moe_distribute_combine_setup.h:319`，`tokenNumLoop*dataCnt*sizeof(ExpandXType)`）与 arch35 WQE 长度字段（`op_kernel/arch35/moe_distribute_combine_setup_arch35.h:362`，`axisHExpandXTypeSize_*max(curTokenNum,1U)`） | **跨族关联命中（pattern_slug=datacopypad_blocklen_byte_alignment）**：本算子不是 GQA head 边界越界，而是 SDMA/WQE length 字段需 32B/512B 对齐的同 pattern_id 关联形态。host tiling 锁 H∈{4096,7168}（`op_host/op_tiling/arch35/moe_distribute_combine_setup_tiling_arch35.cpp:39-40,130-131`）使 `axisHExpandXTypeSize_`=H*sizeof(fp16/bf16)∈{8192B,14336B} 天然 32B/512B 对齐，length 字段当前不触发；一旦放开 H 白名单引入非对齐 H → SDMA/WQE 搬送被硬件按对齐截断 / 地址错位 |

> 命中点说明：file:line 取自各算子 manifestation 给出的分支/函数锚点 + 源码实测复核。前 5 算子（attention 类）给分支条件（IFA `EnableCubeViewMM nNumOfQInOneGroup>1`、PFA `PromptFlashAttentionS1s2Bns1X910` N 分核、MLA `SPLIT_G gSize>64`）与已验证证据源（kv_quant_sparse_flash_attention），具体行须在源码内 CopyOut / Finalize / 写回 validRows 计算点按"group head 边界是否落地"复核。第 6 算子 `moe_distribute_combine_setup` 是 MC2 类跨族关联命中：其 pattern_slug 标的是 `datacopypad_blocklen_byte_alignment`（字节对齐子形态），不是 GQA head 边界越界；归入本文件是因为 inventory 把它编在 pattern_id=AC-006 下，两形态共享"写回 length 越界/截断"的上位结构但根因维度不同（GQA head 行粒度 vs SDMA/WQE 字节粒度）。共覆盖 6 算子（5 attention + 1 MC2）。

## 判据/信号（怎么识别——错误码/现象/精度特征）

精度特征（强信号）：

- **MQA（`nheads_kv=1`）全量 PASS、GQA（`nheads_kv>1`）才 FAIL**：MQA 退化为全 H 一个 group，padding 行落在自身尾部不污染他人；切到 GQA 即失败——这是本 pattern 的判别性指纹。
- **大部分元素完全正确，仅少量 head/token 被污染**：误差分位 `p50=0`、`p90` 很小，但 `p99`、`p99.9` 明显抬高。被污染的是相邻 group 边界处的 head。
- **`groups < hPerBlock` 或 `groups` 非完整对齐块时高发**：典型 `nheads_q=40, nheads_kv=8, groups=5`（若 `hPerBlock=16`，则 `groups=5 < 16`，块内 11 行是 padding 越界）；`groups` 恰为 `hPerBlock` 倍数时通过只是巧合。
- **污染方向有规律**：被污染 head 是当前 group 物理块尾部的 padding 行，被覆盖的目标是 GM 中紧随其后的下一个 group 的输出区首若干 head 行——"padding head → 相邻 group 头部"，系统性跨 group 错位。
- **DumpTensor 观察**：被污染 group 的 Q/KV 读入正确、softmax/attn 计算正确，唯独 GM 写回点把 padding head 的结果落进了相邻 group 区——"读对、算对、写错 group"。

排除信号（不是本 pattern）：

- `nheads_kv=1`（MQA）即失败 → 先查数学公式、矩阵布局、写回字节对齐（AC-008），不属本 pattern。本 pattern 仅 `nheads_kv>1` 才触发。
- 污染分布与 kv_group 边界无关、跨多 task 边界不规则 → AC-012（多 task pipeline drain，UB 反向依赖缺失）。
- 污染仅出现在 seq 尾块（`q_len` 非 BLOCK_M 倍数 batch）→ AC-007（TND 有效行截断），维度是 seq 而非 head。
- 写回尾行字节数非 32B 对齐致丢字节（误差严格在末尾 32B/sizeof(dtype) 行内）→ AC-008。
- 标准 MHA（`nheads_kv == nheads_q`，无分组）不存在此问题——全 H 一个 group，无 group 边界（本 pattern 仅 GQA 分组触发）。

判别要点：先确认是否 GQA（`nheads_kv < nheads_q`）；再确认是否仅 `nheads_kv>1` 失败、污染是否按"group 物理块尾 padding head → 相邻 group 头"规律分布、是否集中在 `groups < hPerBlock` 配置；三者皆符即本 pattern。

## 规避（怎么写 kernel 不踩——正向建议）

### group head 边界截断

1. 写回前先算当前 group 的真实结束位置：`groupHeadEnd = (curKVGroup_ + 1) * groups`，其中 `curKVGroup_` 是当前 task 处理的 kv_group 序号，`groups = nheads_q / nheads_kv`。
2. 用 `groupHeadEnd - globalHeadStart` 计算 `maxValidRows`（当前物理子块在该 group 内的有效 head 行数），**不要直接用 `nheadsQ - globalHeadStart`**。后者把 padding 行也算进有效区，是本 pattern 的根因。
3. 写回 validRows 取 `min(maxValidRows, hPerBlock)`：当前物理子块完全落在 group 内时取 `hPerBlock`；跨 group 边界时取 `maxValidRows` 截断；完全落在 padding 区域时（`globalHeadStart >= groupHeadEnd`）直接跳过写回。
4. **所有写回点统一用截断后的 validRows**，不要只改一处：
   - Vec 侧 `Fixpipe` / `DataCopy(gmOut, ubResult, ...)` 写回行数；
   - `DataCopyPad` 的 `blockLen` / `blockCount` 按有效 head 行（×sizeof(dtype) 字节）；
   - 输出区清零 / `InitOutputSingleCore` 范围按 group 边界；
   - 反向算子（如 sparse_flash_mla_grad）的梯度写回同样按 group 截断。
5. 最终输出与跨 task 复用的中间 workspace，都应使用相同的逻辑 group 边界约束——只截最终 GM 写回不截 workspace，污染会经 workspace 中转到相邻 group。

### 不要这样修

6. **不要靠"所有 `groups` 都是 `hPerBlock` 倍数"兜底**：`nheads_kv=1`（MQA）或 `groups` 恰好整块时通过只是巧合，GQA + `groups < hPerBlock` 全量用例必失败。截断逻辑必须写进 kernel，不能依赖输入约束。
7. **不要把 `nheadsQ - globalHeadStart` 当 validRows**：这是把全局 H 维当单一 group 的 MQA 思维，GQA 下必然越界。必须用 `groupHeadEnd - globalHeadStart`。
8. **不要只截写回不截清零/初始化**：输出区清零若按 `hPerBlock` 物理落点，清零本身就会越界写进相邻 group 区，把下一个 group 的有效结果清成 0——三处（清零、计算、写回）必须同步按 group 截断。
9. **不要把高阶 API 当黑盒**：PFA `PromptFlashAttentionS1s2Bns1X910` 等 N 分核高阶 API 在 GQA 场景的写回，需在校验/适配层确认 group head 边界已传透；高阶 API 内部分 task 调度同样按 group 切分时，group 边界合同须写进 tiling↔kernel 契约。

### 验证纪律

10. 修复后优先复验 **`nheads_kv>1` 且 `groups < hPerBlock`** 的 case（如 `nheads_q=40, nheads_kv=8, hPerBlock=16`），这是本 pattern 的高发配置，不能只验 MQA 或 `groups` 整块的 case。
11. 即便所有 group 在 GM 中紧密排列无 padding，**仍需此截断**——紧密排列正是 padding head 落进相邻 group 的诱因，group 间 padding 不是修复手段。
12. 反向算子（grad）独立验证：dQ/dKV 梯度写回同样按 group 截断，不能假设"forward 通了 grad 就通"——sparse_flash_mla_grad 是独立命中点。

## 关联优化技巧（与哪些 techniques/ 技巧相关，互引）

- **AC-008 datacopypad_blocklen_byte_alignment**：本 pattern 的**跨族关联子形态**。`moe_distribute_combine_setup`（MC2 类）的 SDMA `batchItemInfo(7)` 长度字段（`arch22/...h:319`）与 arch35 WQE 长度字段（`arch35/...h:362`）是字节粒度对齐截断形态，归 AC-008 范畴；编在 AC-006 下是 inventory 跨族关联（同 pattern_id、不同 pattern_slug），两形态共享"写回 length 越界/截断"上位结构但根因维度不同（AC-006 是 GQA head 行粒度、AC-008 是 32B 字节粒度）。本算子 host tiling 锁 H∈{4096,7168}（`arch35 tiling:39-40,130-131`）使 length 天然对齐、当前不触发，是"已规避"状态。
- **AC-007 tnd_valid_row_clamping**：同属"逻辑边界与物理块边界错位"族负优化，但 AC-007 是 **seq 维**（q_len 非 BLOCK_M 倍数 batch 尾块跨 batch 越界），AC-006 是 **head 维**（groups 非 hPerBlock 倍数 group 尾块跨 group 越界）。两者结构同构（`groupHeadEnd - globalHeadStart` 对应 `qBlockValidRows = min(q_len - localBx*BLOCK_M, BLOCK_M)`），判别按"seq 维跨 batch vs head 维跨 group"。变长 + GQA 叠加时两维都要截断。
- **AC-008 datacopypad_blocklen_byte_alignment**：同属尾部对齐类负优化，但 AC-008 是写回**字节粒度**（32B）截断致丢字节，AC-006 是写回**head 行粒度**（hPerBlock）越界致跨 group 污染。GQA group 尾块既需按 group head 边界截断（AC-006），又需按有效行×sizeof(dtype) 字节对齐写回（AC-008）。判别按"丢字节 vs 跨 group 越界写"。
- **AC-012 multi_task_pipeline_drain**：多 task 边界 UB 复用反向依赖。AC-012 关注 task 切换时 UB 被下一轮抢用（时序），AC-006 关注 group 切换时 GM 被相邻 group 抢写（落点）；GQA 按 kv_group 分 task 时，task 边界与 group 边界重合，两类问题可叠加，需分别按"fence（AC-012）+ group 截断（AC-006）"处理。
- **AC-005 gm_forward_fence_sparse_attention**：attention 类共享转发链缺 fence 致首拍错位。AC-005 是 workspace 中转时序错位（fence 缺失），AC-006 是写回落点越界（边界算错），症状都表现为相邻区间污染但根因不同；sparse + GQA + workspace 转发同时存在时分别定位。
- **techniques/ attention GQA/grouped-head 分组写回技巧**：GQA / MLA shared-KV / sparse topk 是 attention 类高发结构，设计 task 调度（按 kv_group / SPLIT_G / sparseBlockCount 切分）时即应把"group head 边界截断"作为合同写进 tiling↔kernel 契约（`curKVGroup_`、`groups`、`groupHeadEnd` 进 TilingData），写回 validRows 从契约读、不从物理块/全局 nheadsQ 推，不要事后补。
