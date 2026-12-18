# tnd_valid_row_clamping（AC-007）

> TND（[T, H, D]，T 为各 batch token 拼接总长）变长序列 Flash Attention 中，kernel 按 BLOCK_M 分块处理 Q 行时，写回/累加/清零路径按物理块大小 BLOCK_M 行落点，未对"当前 batch 实际有效行数"截断，导致某 batch 的 q_len 不是 BLOCK_M 倍数时，多余行被写入下一个 batch 的存储区，跨 batch 数据污染。基础用例（q_len 全为 BLOCK_M 倍数）通过、全量变长用例失败的尾部对齐类负优化。共覆盖 5 算子，全部属 attention 类（TND / sparse / shared-KV MLA / Flash-Attention-V2 family）。

## pattern 本质（根因）

失效根因是**逻辑 batch 边界与物理 BLOCK_M 分块边界错位**，叠加 TND 拼接布局对边界感知的缺失：

1. **BLOCK_M 是物理执行单元**。kernel 以 BLOCK_M 行为一个 Q block 调度计算与写回，Vec 侧 FinalizeOutputChunk / CopyOutAttentionOut / Bmm2DataCopyOut / ResetInvalidOutputZero / InitOutputSingleCore 等写回点天然按 BLOCK_M 行落点。这是执行层固有粒度，不是 bug。
2. **TND 拼接抹平 batch 边界**。TND 把所有 batch 的 Q 在 T 维度紧密拼接成单张量，batch 间无 padding。当某 batch 的 q_len 不是 BLOCK_M 倍数时，该 batch 最后一个 Q block 的有效行数 = `q_len - localBx * BLOCK_M`（< BLOCK_M），block 内剩余行在物理上属于下一个 batch 的数据区。
3. **写回点不感知有效行**。若写回按 BLOCK_M 行物理落点（DataCopy `blockCount` / DataCopyPad 不截断、ResetInvalidOutputZero 漏置零、S1OutSplit 尾块按 BLOCK_M 处理、InitOutputSingleCore 未按有效行清零），就把中间结果或初始残留写进了下一个 batch 的输出区。
4. **LoadQ 行偏移错用**。变长序列下当前 batch 在全局 T 维的起始行号 `qRowStart` ≠ `bx * BLOCK_M`（前者按各 batch 累计 q_len 推、后者按 block 序号推）。若 LoadQ 用 `bx * BLOCK_M` 当全局行偏移，读到的 Q 已是下一个 batch 的行，污染方向反过来从读入端进入。

算法层面表现：q_len 全为 BLOCK_M 倍数（如 [64,64,64,64]）的 basic 用例 PASS；只要出现一个非倍数 batch（如 [32,64,64,96] 中 q_len=32 < BLOCK_M=64），全量验证 FAIL，错误集中在 q_len 非 BLOCK_M 倍数 batch 的尾块与紧随其后的下一个 batch 的输出区——"整齐 shape 全过、变长 shape 失败"是本 pattern 的指纹。

## 跨算子命中点（全 manifestations）

| 算子 | 类 | 命中分支 file:line | 失效模式 |
|---|---|---|---|
| dense_lightning_indexer_softmax_lse | attention | `ResetInvalidOutputZero` 声明 `dense_lightning_indexer_softmax_lse.h:133`、调用 `:454`、实现 `:542`（arch35 同名文件 :133/:454/:542） | ResetInvalidOutputZero 需读 `actualSeqLengthsGmQ`(:550) 推 lastAccumSeqS1 → `totalDealSize = storageS1Size - lastAccumSeqS1`(:551) 截断清零；漏截断则 lse 尾块无效行残留 |
| fused_infer_attention_score | attention | TND layout，S1OutSplit TilingKey `fused_infer_attention_score_template_tiling_key.h:114,117,139`（apt 入口 `fused_infer_attention_score_apt.cpp:31,53,62,71`），SplitNBSeq prefill 分支 | TND prefill 尾块 S1 非 BLOCK_M 倍数时 S1OutSplit 写回未按有效行截断，跨 batch 污染 |
| quant_sparse_flash_mla | attention | A5 arch35 CSA path `Bmm2DataCopyOut` `quant_sparse_flash_mla_csa_block_vector.h:939`、`blockCount = vec2MRealSize` `:959`、`CopyOutAttentionOut` 委托 `:970`、`InitOutputSingleCore` `:974-1016`（TND totalOutputSize `:982-983`、SyncAll `:1015`） | Bmm2DataCopyOut blockCount=vec2MRealSize 须是有效行而非 BLOCK_M；InitOutputSingleCore TND 输出区清零 `s1Size*gSize*dSizeV`(:983) 须按有效行边界，否则尾块多写行落进下一 batch |
| sparse_flash_mla | attention | A5 arch35 CSA path `CopyOutAttentionOut` `sparse_flash_mla_csa_block_vector.h:812`、`Bmm2DataCopyOut` 委托 `:816`、`blockCount = vec2MRealSize` `:805`、`InitOutputSingleCore` `:820`（TND totalOutputSize `:829`） | TND 拼接下某 batch q_len < BLOCK_M 时尾块按 BLOCK_M 物理落点写回（DataCopyPad `:807`），多余行写入下一 batch 输出区 |
| sparse_lightning_indexer_grad_kl_loss | attention | arch22 `SetSparseStartIdx` per-core 任务边界 `sparse_lightning_indexer_grad_kl_loss_base.h:412-437`、`bS1Index[]` 推 batch 边界 `:384-385`、`FindBIndex` 声明 `:81`/实现 `:368`、`isValid` 截断 `:189,500,506,522` | per-core 任务边界按 BLOCK_M 切而 bS1Index 按 batch 真实 q_len 推，两者不对齐时尾块行归属错；FindBIndex 定位 batch 边界错则整段读偏 |

> 锚点来源：全部 trace 自权威仓 `../ops-transformer_AI/attention/`。dense/fia 各含 arch22 + arch35 两份同名副本，行号一致。quant/sparse_flash_mla 仅 arch35 CSA path 命中（arch22 无 CSA）。sparse_lightning_indexer_grad_kl_loss 命中在 arch22 base。

## 判据信号

精度特征（强信号）：

- **基础用例 PASS、变长全量用例 FAIL**：q_lens 全为 BLOCK_M 倍数时通过，混入非倍数 batch（典型 [32,64,64,96]，q_len=32 < BLOCK_M=64）即失败。
- **错误集中在 q_len 非 BLOCK_M 倍数 batch 的尾块与紧随其后 batch 的输出区**：被污染的行数 = `BLOCK_M - (q_len % BLOCK_M)`，刚好填满物理块尾部的"逻辑空行"。
- **污染方向有规律**：不是随机噪声，而是"下一个 batch 的前若干行被上一个 batch 的中间结果/初始残留覆盖"，呈系统性跨 batch 错位。
- **DumpTensor 观察**：被污染 batch 的 Q 读入正确、softmax/attn 计算正确，唯独 GM 写回点把数据落进了相邻 batch 区——"读对、算对、写错区"。

排除信号（不是本 pattern）：

- 所有 batch q_len 恰为 BLOCK_M 倍数即失败 → 先查写回字节对齐（AC-008）、转发链 fence（AC-005）、数学逻辑。
- 污染分布不规则、跨多 task 边界 → AC-012（多 task pipeline drain，MTE3_V 反向依赖缺失）。
- 写回尾行字节数非 32B 对齐致丢字节（误差严格在末尾 32B/sizeof(dtype) 行内）→ AC-008。
- 读入端 GM→UB 后立刻 V 消费首拍读旧值 → AC-028（MTE2_V 正向合同）。
- 标准 [B,H,S,D] 四维布局 Flash Attention 不存在此问题——每 batch 输出空间独立，不发生跨 batch 写越界（本 pattern 仅 TND 拼接布局触发）。

判别要点：先确认布局是否 TND / 变长；再确认是否仅 q_len 非 BLOCK_M 倍数 batch 失败、污染是否按"块尾空行 → 下一 batch 头"规律分布；二者皆符即本 pattern。

## 规避

### 有效行截断

1. 对每个 Q block 计算 `qBlockValidRows = min(q_len - localBx * BLOCK_M, BLOCK_M)`，其中 `localBx` 是当前 batch 内的 block 序号，`q_len` 是该 batch 的实际有效行数。block 越界时 `qBlockValidRows` 应自然归零。
2. 将 `qBlockValidRows` 保存为成员变量（典型 `qBlockValidRows_`），供 Vec 侧 FinalizeOutputChunk / CopyOutAttentionOut / Bmm2DataCopyOut 写回时读取。
3. **所有写回点统一用 `qBlockValidRows` 截断**，不要只改一处：
   - `DataCopy` / `DataCopyPad` 的 `blockCount` / `blockLen` 按有效行（×sizeof(dtype) 字节）——对应 sparse_flash_mla `:805` / quant `:959` 的 `blockCount = vec2MRealSize` 必须是有效行；
   - `ResetInvalidOutputZero`（dense `:542`）、`InitOutputSingleCore`（sparse `:820` / quant `:974`）的输出区清零范围按有效行边界；
   - `S1OutSplit` / `SplitNBSeq` prefill 尾块的 S1 处理按有效行截断；
   - A5 CSA path `Bmm2DataCopyOut` 的 `blockCount = vec2MRealSize` 须是有效行而非 BLOCK_M。

### 全局行偏移

4. LoadQ 用当前 batch 在全局 T 维的起始行号 `qRowStart`（按各 batch 累计 q_len 推），不要用 `bx * BLOCK_M`。后者只在"每 batch q_len 恰为 BLOCK_M 倍数"时与前者等价，变长下读偏 Q。
5. TND `FindBIndex`（sparse_lightning_indexer_grad_kl_loss `:368`，按全局行号反查所属 batch）必须与 `qRowStart` 累计逻辑一致，否则 per-core 任务边界（`bS1Index[]` `:384`）与 batch 边界错位，整段读偏。

### 不要这样修

6. **不要靠"所有 q_len 都是 BLOCK_M 倍数"兜底**：basic 用例恰好对齐时通过只是巧合，全量变长用例必失败。截断逻辑必须写进 kernel，不能依赖输入约束。
7. **不要只改 Vec 写回不改 Cube/读入清零**：`InitOutputSingleCore` / `ResetInvalidOutputZero` 同样按 BLOCK_M 落点时，清零会越界写进下一 batch 区；三处（清零、计算、写回）必须同步按有效行截断。
8. **不要把 `bx * BLOCK_M` 当全局行偏移**：变长下这是错的，必须改 `qRowStart`。

### 验证纪律

9. 修复后必须跑**含 q_len 非 BLOCK_M 倍数**的全量用例（[32,64,64,96] 是必跑 shape），不能只验 basic。
10. 即便 TND Q 按 batch 顺序紧密排列无 padding，**仍需此截断**——拼接布局正是本 pattern 的触发条件，padding 不是诱因。

## 关联技巧互引

- **AC-008 datacopypad_blocklen_byte_alignment**：同属尾部对齐类负优化，但 AC-008 是写回**字节粒度**（32B）截断致尾行丢字节，AC-007 是写回**行粒度**（BLOCK_M）越界致跨 batch 污染。两者常叠加：变长 batch 尾块既需按有效行截断（AC-007），又需按有效行×sizeof(dtype) 字节对齐写回（AC-008）。判别按"丢字节 vs 跨 batch 越界写"。
- **AC-005 gm_forward_fence_sparse_attention**：attention 类共享转发链缺 fence 致首拍错位。AC-007 是物理落点越界（边界算错），AC-005 是时序错位（fence 缺失），症状都表现为系统性错位但根因不同；TND 变长 + workspace 转发同时存在时分别定位。
- **AC-012 multi_task_pipeline_drain**：多 task 边界 UB 复用反向依赖。AC-012 关注 task 切换时 UB 被下一轮抢用，AC-007 关注 batch 边界 GM 被下一 batch 抢写；多 task + TND 变长叠加时，task 边界与 batch 边界都要处理。
- **AC-028 mte2_v_forward_hazards**：GM→UB 后首拍 V 消费读旧值的正向合同缺失。AC-028 是读入端时序错位，AC-007 是写回端边界错位；TND 变长下二者症状都可能呈"系统性错位"，按"读旧值 vs 写错区"区分。
- **AC-031 k_padded_65536_a_stride_limit**：尾部对齐的另一面（K 维 padded 致 A stride 超限），同属"整齐 shape 通过、边界 shape 失败"族但维度不同。
- **techniques/ attention TND 变长流水技巧**：TND 布局 / 变长序列 / prefill-decode 混合是 attention 类高发结构，设计 Q block 调度时即应把"有效行截断 + 全局行偏移"作为合同写进 tiling↔kernel 契约（`qBlockValidRows_`、`qRowStart` 进 TilingData），不要事后补。
