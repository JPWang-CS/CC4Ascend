# AC-010 paged_kv_tile_size（AC-010）

适用阶段：AscendC Paged Attention KV 路径（attention 类 read + posembedding 类 KV-cache 写回）。pattern 来源：debug-onboarding pattern 库（候选态，命中 1 / 有效修复 1 / 误用 0）。跨算子命中 12 个（attention 10 / posembedding 2）。

## pattern 本质（什么失效、为什么——硬件/算法根因）

Paged Attention 的 KV cache 在 GM 中按物理 block（block，即 page）离散排布，每个物理 block 含 `blockSize` 行 KV。算子的矩阵分块 `BLOCK_N` 是 Cube/Vector 一次沿 N（序列）维处理的行数，两者是独立概念：

- `blockSize`：运行时 block table 的 page 粒度，可取 `1/2/4/.../128/.../1024`（PA_BBND 常见 16/32/64；MLA BBND base 128；sink PA 可到 1024）。
- `BLOCK_N`：kernel 编译/tiling 期定下的 N 维 tile，常为 64/128。

失效发生在 `blockSize < BLOCK_N` 时仍把 `BLOCK_N` 当作 paged KV 的步进单元。此时 KV 沿序列维的逻辑切分（`kvLoops` / `kvTailValid`）与 KV 在 GM 的物理排布（按 `blockSize` 落 page）失配：

1. **跨物理 block 读**：单次 DataCopy / LoadData2D 的 `nBurst` 按 `BLOCK_N` 发起，超出当前物理 block 的 `blockSize` 行边界，读到相邻 page 或无效内存——硬件不会替你停在 page 边界。
2. **循环跳块**：`kvLoops = seqKV / BLOCK_N`、`kvTailValid = seqKV % BLOCK_N` 把 `seqKV` 行按 `BLOCK_N` 步进切分，但物理上每 `blockSize` 行就换一次 base offset（由 block table 索引）。步进 ≠ page 粒度时，循环要么跳过半个 page 的 KV（漏算），要么读到下一个 page 的头（串算）。
3. **错误分布特征**：因每个 page 都被错误切分，mismatch 不是尾块局部错，而是沿序列维 **均匀/整体偏移** 分布——这与连续 KV 的尾块错（只有最后一块错）截然不同，是本 pattern 的指纹。

本质根因是 **逻辑 tile 步进（BLOCK_N）与物理 page 粒度（blockSize）解耦**：paged 路径的 tile 行数必须同时是逻辑循环步进，又是单次访存不越 page 的上界，故 `kvTileN = min(blockSize, BLOCK_N)`。`blockSize >= BLOCK_N` 时 `kvTileN = BLOCK_N` 退化成立，pattern 不触发。

变体——**paged 写回路径**（posembedding 类 KV-cache update）：写回不沿序列维按 BLOCK_N 切，而是逐 token scatter 到 `blockId*blockSize + offset` 的物理 block（gmOffset 公式带 `blockSize` 乘子）。此时 `kvTileN` 形式不适用（每 token 独立写一行 headDim），但根因同源：**blockSize 是运行时量，必须从 tiling/shape 动态推断，不能在 kernel 内硬编码默认 tile**。若后续把逐 token 写回改成批量写回（一次写多 token 跨 block），则批量行数同样必须走 min。

## 跨算子命中点（表：算子|类|命中分支 file:line|失效模式）

| 算子 | 类 | 命中分支 file:line | 失效模式 |
|---|---|---|---|
| compressor | attention | paged state_cache 更新，`compressor_block_vec_perf.h:618-647`（blockTablebaseOffset；cacheMode=2 ring buffer） | ring buffer 下 blockSize<BLOCK_N 时按 BLOCK_N 步进写/读 cache，跨 page 越界或跳半 block |
| fused_infer_attention_score | attention | PA / pagedCache 路径（KvLayoutType!=0） | paged KV tile 硬编码 BLOCK_N，blockSize<BLOCK_N 时 mismatch 均匀分布 |
| gather_pa_kv_cache | attention (paged-attention KV gather / cache 重排) | paged-attention 类通用 KV gather 路径 | gather DataCopy 行数按 BLOCK_N，超出物理 block 行数读到相邻 page |
| incre_flash_attention | attention | PA 场景，block_size<64（block_size attr） | block_size attr < BLOCK_N(64) 时 kvLoops 按 64 步进跳过/越界物理 block |
| lightning_indexer | attention | PA 分支 | paged KV tile 须=min(blockSize,BLOCK_N)，否则 blockSize 小时跳 block/越界 |
| quant_lightning_indexer | attention | paged KV 路径，两 arch `KeyNd2NzForPA`（`service_cube.h:313-336 / 342-366`） | 本算子已正确：用 while 循环按 `kCacheBlockSize` 物理 block 切分 `s2Mte2Size`，是本 pattern 正确做法的样板 |
| quant_sparse_flash_mla | attention | `ProcessNotSparseKv` paged 路径，blockSize 1~1024（`csa_block_vector.h:597-618` CopyInKvNotSparse） | S2 base=128 但 PA_BBND blockSize 可 1~1024；改 paged 分块若硬编码 BLOCK_N=128 会跳过/越界物理 block，mismatch~37% 均匀分布。本算子已正确：`:607` copyElmenCnt=blockSize-remain |
| sparse_flash_attention | attention | PA 分支 / sink_paged_attention_v2 | blockSize=32/16 时 mismatch≈35%~40%，均匀分布（sink_paged_attention_v2 实测 16/16 修复后全 PASS） |
| sparse_flash_mla | attention (sparse / shared-KV MLA / Flash-Attention-V2 family) | PA_BBND KV_LAYOUT_T（ori_block_table / cmp_block_table） | paged KV tile 硬编码 BLOCK_N 时跨 page 读写 |
| stem_oam_prep_paged_kv | attention | CopyInKVCache + ComputeVFlat | paged KV 搬入/拍平按 BLOCK_N 行切，blockSize 小时越 page |
| kv_rms_norm_rope_cache | posembedding（KV-cache 写回类：RMSNorm + RoPE 双路 + scatter-update KV cache） | PA_BLK_* / PA_NZ 分支（`full_load.h:146-148,182`；recompute `ScatterUpdateV:1001` PA_NZ 同） | gmOffset = `pageId*dk1*blockSize + tokenOffset` 计算；写回按 `blockSize` 步进。debug PA 尾块 mismatch~37% 时，验 blockSize<默认 tile 是否被正确用 |
| qkv_rms_norm_rope_cache_with_k_scale | posembedding（QKV-RMSNorm-RoPE-Quant-Cache fused，PagedAttention KV-Cache update for LLM inference） | K/V cache 写回是 paged scatter（ScatterKOutputs / ScatterVCache，按 `slotMapping[t]/blockSize` 算 blockId+offset）；blockSize 运行时从 `kCache.shape.GetDim(2)` 推断（`base_tiling.cpp:987`）；逐 token 写回 `vec.h:373` | 是 update（写回）而非 attention read，**不按 BLOCK_N 切 KV 序列**——每 token 写一个 block 内连续 headDim（`DataCopyUbToGm2D(vCacheOutGm[cacheBaseOffset], ..., vHeadSize, headDim)`）。AC-010 的 `kvTileN=min(blockSize,BLOCK_N)` 不直接适用，但"blockSize 来自运行时不能硬编码"的精神一致 |

注：
- quant_lightning_indexer / quant_sparse_flash_mla 为本 pattern **正确样板**（已用 `min` 或按物理 block 切），列此供对照。
- qkv_rms_norm_rope_cache_with_k_scale 为 **pattern 精神适用、形式不适用** 的边界算子：写回路径逐 token scatter，无序列维 BLOCK_N 步进，但 blockSize 运行时性同源——若改批量写回（一次写多 token 跨 block）则必须走 min。

## 判据/信号（怎么识别——错误码/现象/精度特征）

- **shape/attr 信号**：`blockSize == BLOCK_N`（如均 64）的用例 PASS；`blockSize < BLOCK_N`（典型 32 / 16）的用例失败。必检 block table 的 page 粒度与 kernel `BLOCK_N` 常量的相对大小。
- **精度特征（指纹）**：mismatch 约 35%~40%，且 **沿序列维均匀或整体偏移分布**，不是只有最后一块错。这是 page 边界被系统性错切的标志，与连续 KV 尾块局部错区分。
- **运行信号**：blockSize 极小（如 1/2）且 page 不连续时，可能触发 GM 越界 / ECC 报错，而非纯精度错。
- **代码静态信号**：搜 `kvLoops`、`kvTailValid`、`nBurst`、`copyElmenCnt`、`s2Mte2Size` 的计算是否出现裸 `BLOCK_N` 而无 `min(blockSize, ...)` 包裹；paged 路径下裸 BLOCK_N 即嫌疑。
- **反例（不适用）**：设计保证 `blockSize >= BLOCK_N`（如 blockSize 固定 256 而 BLOCK_N=64）时 `kvTileN=BLOCK_N` 恒成立，无需引入；连续 KV（非 paged）无 blockSize 概念，不适用。
- **写回路径变体信号**（posembedding 类）：kernel 内出现 `pageId*dk1*blockSize`、`slotMapping[t]/blockSize`、`cacheBaseOffset` 等 gmOffset 公式，且 blockSize 来自 tiling 字段或 `kCache.shape.GetDim(2)` 运行时推断——此时 AC-010 形式不触发，但要确认 blockSize 未被硬编码为编译常量。若把逐 token 写回改成批量写回，批量行数即触发本 pattern。

## 规避（怎么写 kernel 不踩——正向建议）

1. **tiling 结构体新增字段** `kvTileN = min(blockSize, BLOCK_N)`，host 侧赋值后下发 device：
   ```cpp
   tiling.kvTileN = std::min(blockSize, (int32_t)BLOCK_N);
   ```
2. **序列维循环全部用 kvTileN**，不沿用 BLOCK_N：
   ```cpp
   kvLoops     = seqKV / kvTileN;
   kvTailValid = seqKV % kvTileN;
   ```
3. **Cube 侧 paged KV LoadData2DParams.nBurst 与 Vec 侧 GatherKV DataCopy count 均用 `kvTileN * dimAlign`**，不再硬编码 `BLOCK_N * dimAlign`。
4. **按物理 block while 循环切分** 是更稳的写法（quant_lightning_indexer 样板）：沿序列维用 `while (remain > 0)` 按 `kCacheBlockSize` 推进 `s2Mte2Size`，每轮 base offset 由 block table 索引重算，天然不越 page。
5. **causal mask / sparse mask 的 tileN 同步改**：mask 沿序列维的 tile 也派生自同一 kvTileN，否则 mask 列与 KV 行错位。
6. **blockTablebaseOffset 索引**：每次跨物理 block 必须重读 block table 拿新 base，不能假设 KV 连续；ring buffer（cacheMode=2）还要叠 head/tail 折返逻辑。
7. **先证 size 关系再下笔**：写 paged 路径前先确认 `blockSize` 取值范围与 `BLOCK_N` 的相对关系；若运行期 blockSize 可变（1~1024），kvTileN 必走 `min`，不能靠"blockSize 通常是 64"的隐含假设。

Guardrail：
- 不把 `BLOCK_N` 既当编译常量又当 paged 步进——paged 步进是运行期量，须 min 化
- 不靠"page 恰好连续"放过越界读（GM 不报错不代表结果对）
- 修复后必跑 blockSize=16/32/64 三档，确认均匀分布错消失

## 关联优化技巧（与哪些 techniques/ 技巧相关，互引）

- **techniques/X19-paged-kv-block-table-indirect-addressing**（paged KV block table 间接寻址）— 本 pattern 的正向载体：X19 讲 block table 索引与 base offset 重算机制，AC-010 讲该机制下 tile 行数必须 min(blockSize,BLOCK_N)；二者配套
- **attention/base-template.md** — attention 类 base 模板，paged 路径的 KV 搬入循环在此骨架内
- **attention/pipeline.md** — paged KV 搬入与 Cube/Vector 流水衔接，kvTileN 影响每轮 MTE2 burst 大小
- **common/general-techniques.md** — tile/buffer 通用定义
- **attention/neg-optimization.md** AC-010 节 — 同 pattern 的按类摘要视图（本文件是跨算子专篇深化）
- **posembedding/** — KV-cache 写回类算子（kv_rms_norm_rope_cache / qkv_rms_norm_rope_cache_with_k_scale），本 pattern 的写回变体载体

debug pattern 关联：
- **AC-008**（`datacopypad_blocklen_byte_alignment`）— 修 kvTileN 后 DataCopy blockLen 仍须 32B 对齐，小 blockSize 时易同时踩
- **AC-038**（`fetch_eventid_inner_loop_reuse`）— paged KV while 循环内的 event/flag 配对，循环改细后需复核

证据来源：
- `ascendc-debug-onboarding/build/knowledge/patterns/ascendc/paged_kv_tile_size.md`（sink_paged_attention_v2 2026-05-15 实测：blockSize=32/16 mismatch≈37%，引入 kvTileN=min 后 16/16 PASS）
- manifestations 中各算子 file:line（见上表）
