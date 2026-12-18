# TopK / sort 硬件亲和实现 (Radix / 直方图 / Bitonic / MrgSort4 multi-way merge)（X17）

lightning_indexer / sparse attention 一族需要对 attention score 做 TopK 选 block mask，但下游消费的不是分数本身而是"排名/掩码"，因此可以丢掉硬件 sort API 的全排序包袱，改走三类硬件亲和路径：A2A3 Radix TopK（FP16 位翻转 + 多核直方图桶排）、A5 MicroAPI 直方图 TopK（4 段 8-bit 直方图 + LiTopKVF，替代 A2A3 Bitonic Sort）、稀疏 gather 合并搬运（TopK 选出的稀疏 KV 块两两合并成一条 DataCopyPad）。簇同时覆盖 MoE dispatch 的 CountTopK 专家计数 / IndexSort 连续化写窗口、MoE unpermute 反向的 GM 索引预取 + ReduceSum 分档、compressor 的 coff=2 overlap 重排与 KV 离散聚合 MergeKv（topK 输出的随机 KV 块重排成连续 GM）。trunkLen 随 sparseCount 五档自适应（16K/12K/8K/4K/2K）控制 UB 占用与轮次平衡；ReduceSum 按 hiddenSize 分四档（>4096/>512/>64/<=64）二分 + Block/WholeReduceSum。

## 本质：硬件为什么需要 + 数学/算法原理 + 为什么有效（深挖）

### 硬件为什么需要

TopK / sort 在 attention 稀疏化与 MoE 路由里出现五处：选 block mask（score→INT8 掩码，仅需排名）、稀疏 gather（按 topK 索引回拉 KV 块）、MoE dispatch 的专家 token 计数（每专家有多少 token 命中）、MoE dispatch 写窗口连续化（按 expert_id 排序后顺序写对端 RDMA 窗口）、MoE unpermute 反向按 topK 索引回写梯度。硬件 sort API（A2A3 Sort/MrgSort/MrgBasicBlock）是全排序原语，吞吐低、UB 占用大、且把"我只要前 K 个的排名/计数"这层冗余做满了。三类替代路径分别针对：

1. **A2A3 Radix TopK（FP16 位翻转）**：Sort API 不可替代时，用 Radix 按位桶排，但桶排要求"整型可比"。FP16 不能直接比（负数符号位翻转、NaN/0 边界），需要 `TwiddleInB16` 把 FP16 位模式转成字节序可比的可排序整型（sortable key）。
2. **A5 MicroAPI 直方图 TopK**：A5 有原生 `MicroAPI::Histograms` 指令（BIN0/BIN1 分段 8-bit 桶），可用累积分布函数（CDF）找 TopK 阈值，完全省掉 sort 链。
3. **稀疏 gather 合并 / MergeKv 离散聚合**：TopK 输出的 KV 索引在 GM 上随机分布，逐块搬 GM 随机访问开销大；相邻两 topK 索引若满足 stride 不溢出/不降序/不越界，可合并成一条 2-block DataCopyPad；更彻底地，把按 topK 离散读的 KV block 重新聚合成连续 GM（kvMergeGm），cube 侧一次 DataCopy 顺序取，把随机 GM 访问转顺序。
4. **MoE CountTopK 专家计数（向量化替代标量循环）**：每专家 token 数的统计若标量循环极慢，用向量化 `Duplicate(dstExpertId) + Sub + Abs + Mins(逐元素 min(x,1)) + ReduceSum` 三步完成"判等→掩码→求和"。
5. **IndexSort/Sort 连续化写窗口**：按 expert_id 排序后，对端 rank 的 RDMA 窗口写入位置连续，减少跨 rank 散写与 WQE/RDMA 数。

### 数学/算法原理

**sortable key 位翻转（TwiddleInB16 / FloatX2ToSortableKey / FloatToSortableKey）**：
- IEEE754 浮点位序：正数已升序可比；负数反序且符号位为 1。
- 变换：`if sign_bit==1: key = ~bits; else: key = bits | 0x8000`。
- 效果：负数被翻转后变小，正数被抬到高位，全空间变单调升序可比。
- 边界：NaN→ALL_ONE（最大），0→-NAN（最小），避免桶排时 NaN/0 污染阈值。
- bsa 的 A2A3 实现（`bsa_radix_topk_service.h:461`）用标量 `ShiftRight(15)`+`Or(XOR_OP_VALUE_16)`+`And/Or/Not/And` 序列手搓 16-bit 翻转；A5（`vector1_base.h:139` `FloatToSortableKey`）用 MicroAPI `Compare/Select/And/Xor` 指令化，更省周期。

**Radix 按位桶排 + 全局直方图归约**：
- 每轮取 4-bit（16 桶），从高 4-bit 到低 4-bit 迭代。
- 每轮：twiddle→每 tile 算本 tile 直方图（`CalcCumsumHistogram`，`bsa_radix_topk_service.h:504`）→多核把各 tile 直方图归约到全局直方图（`ReduceGlobalHist:75`，跨核 GM 桶累加）→找 TopK 阈值所在桶（`FindBoundaryBin:76`）→淘汰非阈值桶元素→下一轮只在阈值桶内继续。
- 收敛：log16(sortLen) 轮，但实际 4-bit/轮通常 3-4 轮即收敛（FP16=16 位 → 4 轮封顶）。
- int32/uint64 双路径：sortLen 可能 >2^31 时全局直方图桶会溢出 int32，回退 uint64 + SetValue 标量循环（较慢但正确）。`bsa_radix_topk_service.h:869` 的 `sortLen_ <= INT32_MAX` 判定即此分叉。

**A5 直方图 TopK（LiTopKVF）**：
- 输入先转 uint32 sortable key（`UIntToSortableKey`，`vector1_base.h:63`）。
- 4 段 8-bit 直方图：把 32-bit key 拆 4 字节，每字节 256 桶，用 `MicroAPI::Histograms<uint8_t,uint16_t,BIN0/BIN1,ACCUMULATE>`（`vf_topk_gather.h:65-68`）算桶频次，BIN0=0-127/BIN1=128-255 分段。
- CDF 找 TopK 阈值桶（`FindFirstTargetBinVFImpl:81`），从高字节到低字节迭代 4 次。
- 输出：阈值以上的元素索引，按 256 对齐（`LIV2Common::Align(topK, 256)`，`lightning_indexer_v2_topk.h:40`）。

**trunkLen 自适应**：s2（K 序列长）被切成多 trunk，每 trunk 算 local TopK，再 pingpong hisIndex 多 trunk gather 合并（`lightning_indexer_v2_topk.h:86-111`）。trunkLen 大→loop 少但 UB 紧张；trunkLen 小→loop 多但 UB 宽裕。sparseCount 越大 topK 越大，trunkLen 要越小。

**CountTopK 向量化专家计数（moe_distribute_dispatch_setup）**：判等→掩码→求和三步向量化（`arch35.h:491-501`）：`Duplicate(dstExpertIdTensor_, dstExpertId, calCnt)` 填充目标专家 id→`Sub(subExpIdTensor_, expertIdsTensor_, dstExpIdTensor_, calCnt)` 算偏差→`Mins(subExpIdTensor_, dstExpIdTensor_, 1, calCnt)` 把非零偏差压成 1/0 偏差（min(x,1)）→`ReduceSum(tmpoutFp32, tmpFp32, workLocal, calCnt)` 求和得该专家命中 token 数。等价于 `sum(expertIds == dstExpertId)`，但全程 SIMD。

**ReduceSum 分档二分（moe_token_unpermute_with_routing_map_grad）**（`base.h:188-211`）：hiddenSize 越长 WholeReduceSum 越低效（单条指令处理宽度有限），按长度分四档：
- `>4096`：BinaryAddFunc 二分缩到 4096 → BlockReduceSum(64→8) 三级 → WholeReduceSum(8→1)。
- `>512`：二分到 512 → BlockReduceSum(8→64→8) → WholeReduceSum。
- `>64`：二分到 64 → BlockReduceSum(1→8) → WholeReduceSum。
- `<=64`：直接 WholeReduceSum。
halfLen 必须 `AlignUp(CeilDiv(totalLen,2), 8)`（`base.h:178`，BUFFER_32B_CALNUM=8 float），保证二分 Add 对齐 32B。

### 为什么有效

1. **省硬件 sort API**：直方图/Radix 用通用 Vector 指令 + 跨核 GM 归约，吞吐 >> Sort 原语；A5 直方图有原生指令更省。
2. **FP16 位操作避免浮点比较**：浮点 CMP 慢且 NaN/负零边界多坑，转整型后桶排只需整数加减比较。
3. **trunkLen 自适应平衡轮次与 UB**：避免"大 topK 用大 trunk 撑爆 UB"与"小 topK 用小 trunk 浪费 loop"两个极端。
4. **稀疏 gather 合并搬运 / MergeKv 减半甚至消除 GM 随机访问**：两 token 一条指令省一半 GM→UB 带宽；MergeKv 把 topK 选出的离散 KV 块重排成连续 GM，cube 侧顺序取，把 N 次随机 GM 读转成 N 次顺序写 + 1 次顺序读。
5. **CountTopK 向量化替代标量 token 循环**：BS*K 量级的逐 token 标量统计被压成常数条 SIMD 指令。
6. **IndexSort 写窗口连续化**：减少 RDMA WQE 数与跨 rank 散写。
7. **GM 索引预取到标量数组**：外循环一次 GetValue 满 batch 索引，内层 topK×hidden 直接数组读，省去每轮 GM 随机访问延迟。
8. **掩码输出仅需排名**：丢掉"精确分数值"信息，不需要 stable sort，桶排/直方图这种"只关心排名区间"的算法天然契合。

## 跨算子呈现

| 算子 | 类 | arch | 本算子呈现/变体 | 触发条件 | file:line |
|---|---|---|---|---|---|
| ai_infra_kv_quant_sparse_flash_attention | omni-attention (MLA-absorb 量化稀疏) | A2A3 | 离散 KV 聚合 MergeKv（V_TEMPLATE） | TEMPLATE_MODE==V_TEMPLATE 且 sparse 场景（KV 由 sparse_indices 离散选取） | `arch32/ai_infra_kv_quant_sparse_flash_attention_service_vector_mla.h:921`、`arch32/..._kernel_mla.h:1392`、`tiling.cpp:285` |
| bsa_select_block_mask | attention | A2A3/A5 | Radix TopK FP16 位操作（TwiddleInB16） | 输出 INT8 掩码，TopK 仅需排名不需精确值 | `bsa_radix_topk_service.h:461` |
| bsa_select_block_mask | attention | A2A3/A5 | Pooling 三分支 actualLen dispatch | actualLen<blockShapeX/Y（末尾不完整块/仅压有效 token） | `bsa_select_block_mask_base.h:62` |
| bsa_select_block_mask | attention | A2A3/A5 | Radix ReduceGlobalHist int32/uint64 双路径 | sortLen 可能 >2^31 | `bsa_radix_topk_service.h:75`、`:869` |
| bsa_select_block_mask | attention | A2A3/A5 | 小 shape sortLen<=64 标量回退 | score 全相等或小 shape（sortLen<=64） | `bsa_radix_topk_service.h:1156` |
| compressor | attention | A2A3/A5 | coff=2 overlap 重排（OverLap\<true/false\>）+ tail cache 预留 | coff==OVERLAP(2) 场景，score/KV 双路径 | `compressor_block_vec_perf.h:852`、`:875`（OverLap\<true\> / OverLap\<false\>） |
| kv_quant_sparse_flash_attention | attention | A5 | 稀疏 gather 两 token/iter 合并 DataCopyPad | arch35 GetRealCmpS2Idx/CopyInKvSparse 常态（sparse_indices 显式给 topK 块） | `arch35/kv_quant_sparse_flash_attention_service_vector_mla.h:166`（GetRealCmpS2Idx 取 token0/token1）、`:241`（CopyInKvSparse） |
| lightning_indexer | attention | A2A3 | SortedBasicBlock 4 块缓存精排 | arch22 actS1Size<=4 且 sparseCount<=2048 | 未 trace（manifest 无 file:line，arch22 kernel.h 内） |
| lightning_indexer | attention | A5 | trunkLen 分段（sparseCount 阈值） | arch35 sparseCount>2048 | 未 trace |
| lightning_indexer | attention | A2A3/A5 | MIX 1C2V 双 AIV 切 S1 / LD 跨核 Top-K 归约 ProcessLD | arch22 S2 被切多核 | 未 trace |
| lightning_indexer_v2 | attention | A2A3/A5 | A5 MicroAPI 直方图 TopK（LiTopKVF 4 段 8-bit）替代 A2A3 Bitonic | A5 only | `lightning_indexer_v2_topk.h:75`、`vf_topk_gather.h:65` |
| lightning_indexer_v2 | attention | A2A3/A5 | MulWeightAndReduceSum + FloatX2ToSortableKey 单遍出 sortable key | A5 arch35 Vec1 | `lightning_indexer_v2_vector1.h:74`、`:124` |
| quant_lightning_indexer | attention | A5 | FloatToSortableKey 转 sortable key 再存（SCORE_T=uint32/int8/uint16/fp8） | Vec1 arch35 按量化类型选 SCORE_T | `lightning_indexer_v2_vector1_base.h:139`（v2 共享，quant 系列同源） |
| quant_lightning_indexer | attention | A2A3 | Vec1 arch22 跨核 LD MrgSort 归约 | arch22 S2 跨核切分 + ProcessLD MrgSort4 | 未 trace |
| quant_lightning_indexer | attention | A2A3/A5 | TopK 单 trunk vs 多 trunk 自适应 | Vec1 arch35 actS2 small / Vec arch22 尾块 validS2Len<BASE_TOPK | `lightning_indexer_v2_topk.h:73`、`:85` |
| quant_lightning_indexer_v2 | attention | A5 | TopK trunkLen 随 sparseCount 自适应 16K/12K/8K/4K/2K 五档 | arch35 SCORE_T=uint16 特化 | `lightning_indexer_v2_topk.h:42`、`:98` |
| quant_lightning_indexer_v2 | attention | A2A3/A5 | LD Decode 跨核归约 Merge TopK 4 路 MrgSort 迭代+尾块 | S2 被多核切分（两 arch） | `lightning_indexer_v2_topk.h:119`（LdTopK 入口） |
| quant_lightning_indexer_v2 | attention | A2A3/A5 | cmpRatio 压缩 + cmp_residual_k 残余补偿 | 两 arch cmpRatio!=1（K 被压缩） | 未 trace |
| moe_distribute_dispatch_setup | mc2 | A5 | CountTopK 专家计数（Duplicate+Sub+Abs+Mins+ReduceSum 三步） | SetStatus/SendToMoeExpert 里算每专家 token 数 | `moe_distribute_dispatch_setup_arch35.h:491`（Duplicate）、`:493`（Sub）、`:499`（Mins）、`:501`（ReduceSum） |
| moe_distribute_dispatch_v2 | mc2 | A5/A2A3 | IndexSort/Sort 连续化写窗口 | A2（IndexSort）/A5（TokenGatherProcess Sort） | `moe_distribute_dispatch_a2.h:97`（IndexSort 声明 :496 实现）、`moe_distribute_dispatch_v2_a5_ccu.h:81`（TokenGatherProcess 声明 :1066 实现，内部 Sort@`:832`/`:863`） |
| moe_token_unpermute_with_routing_map_grad | moe | A2A3/A5 | GM 索引预取到标量数组（indicesArray/probsArray/probsAddrArray[512]） | prob_not_none_drop_pad_false（key=1/101） | `moe_token_unpermute_with_routing_map_grad_prob_not_none_drop_pad_false.h:70-72`（数组声明）、`:153`（外循环 GetValue 满 batch）、`:233`（内层 indicesArray 读） |
| moe_token_unpermute_with_routing_map_grad | moe | A2A3/A5 | ReduceSum 分档二分（>4096/>512/>64/<=64）+Block/WholeReduceSum | probNotNone 两分支需对 hidden 维做 ReduceSum | `moe_token_unpermute_with_routing_map_grad_base.h:178`（halfLen AlignUp）、`:188`（ReduceSumFunc 四档） |
| sparse_flash_mla | attention (sparse/shared-KV MLA) | A2A3/A5 | CSA merge cache GM staging（MERGE_CACHE_GM_BUF_NUM=3） | CSA 路径（全 arch） | `arch22/sparse_flash_mla_csa_kernel.h:109`、`sparse_flash_mla_tiling.cpp:2072` |
| sparse_lightning_indexer_grad_kl_loss | attention | A2A3/A5 | 稀疏列裁剪 s2SparseLen=max(s2-s1+s1Idx+1,0)+topK 上限 clamp | rightDownCausal 稀疏 s1Idx 小的行 | 未 trace（causal mask 计算） |
| sparse_lightning_indexer_kl_loss_grad | attention | A2A3/A5 | topK<=2K UB 双模板特化（Less2k 单轮 vs MoreThan2k 分 K 轮） | A2A3 kernel 内 topK 阈值 | 未 trace（arch22 vector.h 内模板分叉） |
| sparse_lightning_indexer_kl_loss_grad | attention | A2A3/A5 | ScatterAdd 配对搬运合并 + stride 溢出回退 | Vector2 回写 dk 全程 | `sparse_lightning_..._vector.h:1100` |
| sparse_lightning_indexer_kl_loss_grad | attention | A2A3/A5 | Mm5/Mm6 reluGrad L1 复用（IS_RELUGRAD_REUSE） | topK<=2K 时 | `sparse_lightning_..._service_cube.h:708` |

注：标"未 trace"的算子呈现来自 cluster manifest 但无 file:line 给出或本轮未做源码定位，机制描述沿用 manifest 文字。manifest 给的 `vec_perf.h`/`arch35.h`/`a2.h`/`ccu.h`/`base.h` 为简称，对应实际文件分别为 `compressor_block_vec_perf.h`/`moe_distribute_dispatch_setup_arch35.h`/`moe_distribute_dispatch_a2.h`/`moe_distribute_dispatch_v2_a5_ccu.h`/`moe_token_unpermute_with_routing_map_grad_base.h`。

## shape 驱动选择（阈值 + 为什么）

| shape/条件 | 走哪条路径 | 阈值依据 | 为什么 |
|---|---|---|---|
| sortLen<=64 或 alignLen 非 COMPARES_ALIGN_LEN 对齐 | 标量回退（GetValue/SetValue 逐元素） | `sortLen_<=64`（`bsa_radix_topk_service.h:1156`） | 直方图桶最小 256B 块，64 元素以下 SIMD 桶空转反而慢；标量循环无对齐浪费 |
| sortLen<=INT32_MAX | int32 全局直方图路径 | `sortLen_<=INT32_MAX`（`:869`） | int32 桶累加用 Vector 指令快；sortLen>2^31 时桶频次溢出必须 uint64 |
| sortLen>INT32_MAX | uint64 + SetValue 标量循环 | 同上分叉 | 桶频次不溢出但 SetValue 标量慢，仅极端长序列触发 |
| s2LoopNum==1（actS2 small 或尾块） | 单 trunk 直采 LiTopKVF | `lightning_indexer_v2_topk.h:73` | 整个 S2 装得下，无需 pingpong gather 合并，省一轮 |
| s2LoopNum>1 | pingpong hisIndex 多 trunk gather 合并 | `lightning_indexer_v2_topk.h:85` | 单 trunk UB 装不下，必须切多 trunk 逐块 TopK 再 gather 合并 |
| sparseCount>2048（arch35） | trunkLen 缩小（大 topK 用小 trunk） | manifest：trunkLen 分段 | topK 大→输出 buffer 大→trunkLen 必须缩才不溢 UB；五档 16K/12K/8K/4K/2K |
| topK<=2K（A2A3 sparse_li_kl_loss_grad） | Less2k 单轮模板（sharedUb=32K/resPSYUb=8K） | manifest | 整个 K 一次处理，省 K 循环开销 |
| topK>2K | MoreThan2k 分 K 轮模板（sharedUb=33K/resPSYUb=32K） | manifest | 2048 K_BASE_SIZE 分块，否则单 buffer 越界 |
| 两 topK 索引 stride 不溢出/不降序/不越界 | 合并 2-block DataCopyPad | `vector_mla.h:166`、`vector.h:1100` | 一条指令搬两块省一半 GM 随机访问 |
| stride>=INT32_MAX / stride<0 / sparseBlockSize>1 / topK 降序 / 越界 | 回退 2 条单指令 | `vector_mla.h:255`、`vector.h:1100` | srcStride 取负/溢出 INT32_MAX 会越界写或 hang |
| coff==2（compressor） | OverLap\<true\>(score)/OverLap\<false\>(kv) 双路径 + tail cache 预留 | `compressor_block_vec_perf.h:852/875`、constexpr COMP::coff | coff=2 表示 KV 压缩比 2:1，overlap 把相邻压缩块重排出连续 score/kv，tail cache 预留 cmpRatio×headDim 避免末块越界 |
| coff==1（compressor） | 不预留 vec1TailCacheSize | 同上 constexpr 分支 | 无压缩无需 overlap 重排，预留 cache 反而浪费 UB |
| hiddenSize>4096 / >512 / >64 / <=64（moe unpermute） | ReduceSum 二分到 4096/512/64/直接 | `base.h:188-211` | 长 vector WholeReduceSum 低效，二分 Add 缩到 BlockReduceSum 高效区间再归约 |
| hiddenSize<=64 | 纯 WholeReduceSum 不二分 | `base.h:209` | 二分需 AlignUp padding，64 以下二分反而浪费对齐 |
| moe unpermute topK<=INDICES_RESERVE_MAX_NUM(256) | indicesReserveNum=min(rowIdMapEachCore, AlignDown(256, topK)) | `tiling.cpp:292-294` | 预取数组上限 512，按 topK 向下对齐收敛实际预取量，避免预取过多浪费 |
| moe dispatch BS\*K 小 / 单机(<=8卡) | A2 走 SingleServerSendToMoeExpert 快路径绕过 Sort | manifest neg_when | Sort 开销 > 散写收益时跳过排序 |

## 实现变体对比（A2A3 vs A5 / 算子间差异）

| 维度 | A2A3 (arch22/910B) | A5 (arch35/950) |
|---|---|---|
| TopK 主路径 | Bitonic Sort（Sort/MrgSort/MrgBasicBlock）或 Radix（bsa） | MicroAPI 直方图 TopK（LiTopKVF，4 段 8-bit Histograms 指令） |
| sortable key 位翻转 | 标量 ShiftRight/Or/And/Or/Not/And 序列（`bsa_radix_topk_service.h:461`） | MicroAPI Compare/Select/And/Xor 指令化（`vector1_base.h:63/139/170`） |
| 直方图算 | 通用 Vector 指令 Cast/Cumsum 手搓桶 | 原生 `MicroAPI::Histograms<BIN0/BIN1>`（`vf_topk_gather.h:65`） |
| 跨核归约 | ProcessLD MrgSort4（arch22 S2 多核） | ProcessTopK + LdTopK（arch35 paramBuf） |
| MoE dispatch 写窗口排序 | IndexSort（`moe_distribute_dispatch_a2.h:97`） | TokenGatherProcess + Sort（`moe_distribute_dispatch_v2_a5_ccu.h:81/832`） |
| bank 模型 | 64 banks×4KB=256KB（ub_size=262144，`Ascend910B.ini`） | 16 banks×2KB=32KB（ub_size=32768，`Ascend035.ini`），bank 冲突更敏感，必须 bank-aware 布局 |
| UB 双模板 | topK<=2K 用 Less2k 单轮（sharedUb=32K） | trunkLen 五档自适应（量化类型决定 fp32→16K/uint16→6K） |
| moe unpermute 预清零 race | Duplicate 预清零与 MTE2 同 UB race（AC-049），A2A3 保留（必要） | arch35 主动删除预清零行（识别 race 后移除冗余） |

**算子间差异**：
- **bsa_select_block_mask**：纯 Radix 路径，两 arch 共源（`bsa_radix_topk_service.h` 同时编译 A2A3/A5），无 Bitonic fallback。输出 INT8 掩码。
- **lightning_indexer_v2**：A5 才上 MicroAPI 直方图 TopK（`vf/` 子目录），A2A3 走 Sort 链；MulWeightAndReduceSum 用 RegTensor + brcGather 单遍出 score + sortable key。
- **quant_lightning_indexer（v1）**：SCORE_T 按量化类型动态选（uint32/int8 vs uint16/fp8），影响 trunkLen 选档与 histogram 桶宽。
- **sparse_lightning_indexer_kl_loss_grad**：A2A3 独有的 IS_RELUGRAD_REUSE（mm5→mm6 L1 复用）与 topK<=2K UB 双模板，A5 无此特化（A5 L1 语义不同）。
- **sparse_flash_mla**：CSA 路径独有 merge cache GM staging（MERGE_CACHE_GM_BUF_NUM=3，`csa_kernel.h:109`，workspace 多吃 3×512×512×2×aicNum），非 CSA 模式禁用。
- **compressor**：coff=2 才走 OverLap 重排，coff=1 跳过；score 路径 OverLap\<true\>、kv 路径 OverLap\<false\>（`compressor_block_vec_perf.h:852/875`），双路径分别处理 score 重排与 KV 重排。
- **kv_quant_sparse_flash_attention**：sparse_indices 显式给出 topK 块时，GetRealCmpS2Idx 一次取 token0/token1 两索引，CopyInKvSparse 合并搬运（arch35 常态）。
- **ai_infra_kv_quant_sparse_flash_attention**：V_TEMPLATE 模式做 MergeKv 把离散 KV 聚合成连续 GM（kvMergeGm 512×576×4），cube 侧顺序取；C_TEMPLATE 不做 MergeKv 直接 cube 取，sparse 离散度高时反而更慢；当前 tiling 恒选 V_TEMPLATE（`tiling.cpp:285` perfMode_=V_TEMPLATE_MODE）。
- **moe_distribute_dispatch_setup**：CountTopK 用 Duplicate+Sub+Abs+Mins+ReduceSum 向量化统计每专家 token 数（arch35），arch22 用 SDMA BatchWrite + QueueBarrier 路径。
- **moe_distribute_dispatch_v2**：A2 用 IndexSort 排序后连续写，A5 用 TokenGatherProcess 内部 Sort<float,true>（`ccu.h:832/863`）；单机(≤8卡)A2 走 SingleServerSendToMoeExpert 快路径绕过 Sort。
- **moe_token_unpermute_with_routing_map_grad**：A2A3 保留 Duplicate 预清零（probGradFp32 未全覆盖区域依赖它），A5 arch35 主动删除该行识别到同 UB race。

## 收益

- **A5 直方图替代 A2A3 Bitonic Sort**：吞吐更快、内存更省（manifest：`比 A2A3 的 Sort/MrgSort/MrgBasicBlock 更快、内存更省`，参考 `service_vector.cpp` arch22 Sort 链对比）。
- **稀疏 gather 合并搬运**：两 token 一条 DataCopyPad，省一半 GM→UB 指令数，减少 GM 随机访问（`service_vector_mla.h:166 GetRealCmpS2Idx 一次取 token0/token1`）。
- **MergeKv 离散聚合**：把 N 次随机 GM 读转成 N 次顺序写（kvMergeGm）+ 1 次 cube 顺序读，sparse attention 性能关键。
- **CountTopK 向量化专家计数**：BS×K 量级标量循环压成常数条 SIMD（Duplicate+Sub+Abs+Mins+ReduceSum）。
- **IndexSort 写窗口连续化**：减少跨 rank 散写与 RDMA WQE 数。
- **GM 索引预取到标量数组**：内层 topK×hidden loop 直接数组读，省每轮 GM 随机访问延迟。
- **ReduceSum 分档二分**：长 hidden 用 BlockReduceSum 硬件并行度，避免单次 WholeReduceSum 对超长 vector 低效。
- **trunkLen 自适应**：大 topK 不溢 UB，小 topK 少 loop，整体吞吐曲线平坦。
- **reluGrad L1 复用**（A2A3）：topK<=2K 时省一次 GM→L1 搬运。
- **CSA merge cache**：缓存中间 P/O 避免重复搬运。
- **coff=2 overlap 重排**：KV 压缩比 2:1 时把相邻压缩块重排出连续 score/kv，tail cache 预留避免末块越界。

## 负优化条件

- **小 shape sortLen<=64 走标量回退无 SIMD 加速**：`bsa_radix_topk_service.h:1156`，此时 Radix/直方图空转，标量 GetValue/SetValue 反而更优，但这意味着"TopK 加速"在此 shape 不生效。
- **score 全相等**：所有桶落在同一 bin，FindBoundaryBin 退化，可能反复在同一桶迭代无法收敛（标量回退兜底）。
- **actualLen==0（Pooling 空块）**：填 0 向量正确（不会被 topK 选中），但 `PoolingLen0Impl` 的 SetFlag/WaitFlag 必须与有数据路径配平，否则 flag 计数失配 hang。
- **uint64 直方图路径**：sortLen>2^31 时 SetValue 标量循环较慢（`bsa_radix_topk_service.h:869` 分叉的负侧）。
- **trunkLen 选错**：fp32 用 16K、uint16 用 6K 是量化类型决定的，选错致 UB 溢出或吞吐降；单 loop（s2LoopNum==1）误走 gather 模式 → UB 溢出/结果缺。
- **>2K 误用 Less2k 单轮**：单 buffer 装不下，越界。
- **稀疏 gather 不回退**：stride 溢出 INT32_MAX / 降序 / 越界时不回退为 2 条单指令，DataCopyPad srcStride 取负数或溢出 → 越界写或 hang（AC-008）。
- **CSA merge cache 在非 CSA 模式**：workspace 多吃 3×512×512×2×aicNum 显存，纯浪费。
- **s1Idx 靠后（rightDownCausal 稀疏列裁剪）**：s2SparseLen 接近 1，单 task 极短，流水填充率下降。
- **compressor coff 选错 tail cache 预留**：coff=1 不预留 vec1TailCacheSize，coff=2 才按 cmpRatio×headDim 预留；coff 判错（如 coff=2 误走 coff=1 路径不预留）→ 末块越界。
- **MergeKv C_TEMPLATE 模式 sparse 高离散度**：C_TEMPLATE 不做 MergeKv 直接 cube 取离散 KV，sparse 离散度高时比 V_TEMPLATE 更慢；当前 tiling 恒 V_TEMPLATE 故不触发，但改 C_TEMPLATE 验证时（tiling.cpp:285 需同改）会撞。
- **moe dispatch Sort 在 BS×K 小时**：Sort 本身有开销，BS×K 小时排序开销 > 散写收益；A2 单机(≤8卡)走 SingleServerSendToMoeExpert 快路径绕过 Sort 即此规避。
- **moe unpermute indicesReserveNum 设过大而有效 token 少**：预取本身浪费时间；tiling 用 min(rowIdMapEachCore, AlignDown(256, topK)) 动态收敛。
- **moe unpermute ReduceSum 对 65 元素也二分**：二分需 AlignUp padding，阈值选错（如对 hiddenSize 65 也二分）引入对齐 padding 浪费。
- **moe unpermute A2A3 删除预清零**：probGradFp32 未覆盖区域依赖预清零，删了会读到 garbage；A5 才能删（已验证全覆盖）。

## debug 失效模式（related_neg_optimization 相关 AC-0xx）

| AC | 模式 | 在本簇算子的呈现 |
|---|---|---|
| AC-008 | DataCopyPad 写回 blockLen 32B 字节对齐截断 / datacopypad_blocklen_byte_alignment | sparse_lightning_indexer_kl_loss_grad P 写回 dwOutTensor（`vector.h:1100-1112` 合并搬运回退点）、kv_quant_sparse_flash_attention KV dequant CopyInSingleKv padParams、moe_distribute_dispatch_v2 LocalWindowCopy tripleQueue stride=(hAlignWinSize-hOutAlignUbSize)/UB_ALIGN |
| AC-005 | GM->UB->GM 连续搬运缺 fence 首拍错位 / gm_forward_fence_sparse_attention | sparse_lightning_indexer_kl_loss_grad CopyInKv/ProcessVector2 GATHER、kv_quant_sparse_flash_attention V_TEMPLATE kvMerge 转发、ai_infra_kv_quant_sparse_flash_attention MergeKv 写 kvMergeGm 后 cube 取、sparse_flash_mla A5 CSA path、lightning_indexer_v2 arch22 mm1Res workspace double-buffer + LD vec1ResGm staging |
| AC-016 | MIX AIC/AIV coreIdx、counted flag 与同步后端适用性 / mixed_aic_aiv_coreidx_crosscore_hang | 本簇几乎全 MIX 算子：lightning_indexer / lightning_indexer_v2 / quant_lightning_indexer（全 arch MIX）/ quant_lightning_indexer_v2（1C2V MIX_AIC CrossCore MODE2/MODE4）/ sparse_flash_mla arch35 MIX_1_2 / sparse_lightning_indexer_grad_kl_loss / bsa_select_block_mask mode-2 CrossCore flag 配对 / compressor MIX_AIC_1_2（GetBlockIdx 不是业务 core id，须 GetBlockIdx()/GetSubBlockNum()） |
| AC-037 | scalar_setvalue_cross_pipeline_sync | lightning_indexer_v2 arch22 ProcessVec LD param write（vec1ParamGm）/ arch35 ProcessTopK paramBuf；SetValue(paramBuf) 参与流水交接需 S_MTE3 / MTE3_V；moe_distribute_dispatch_v2 FillTriple/SetStatus SetValue 后接 DataCopy 需 SyncFunc\<V_S\>/\<S_MTE3\>；moe unpermute routingMap GetValue 前 MTE3ToSSync |
| AC-038 | fetch_eventid_inner_loop_wrap | lightning_indexer_v2 arch22 ProcessBaseBlock 5-buffer event dance、bsa_radix_topk_service.h:550,598 V_S/MTE2_S FetchEventID、kv_quant 1C2V aicIdx/aivIdx 双核 id、moe_token_unpermute 用固定 event id(0-7) 管理 4 类 buffer ping-pong（末尾 WaitFlag 全 8 个收尾） |
| AC-012 | multi_task_pipeline_drain | kv_quant_sparse_flash_attention arch35 ProcessVec0 多 task UB 复用、sparse_lightning_indexer_grad_kl_loss deterministic 分支 + 末尾 SyncAll、quant_lightning_indexer Vec1 V_MTE3/MTE3_V 成对 |
| AC-010 | paged_kv_tile_size | quant_lightning_indexer PA KV（`service_cube.h:313-366` KeyNd2NzForPA 按 kCacheBlockSize 切）、sparse_flash_mla PA_BBND KV_LAYOUT_T |
| AC-007 | tnd_valid_row_clamping | sparse_lightning_indexer_grad_kl_loss SetSparseStartIdx 负载均衡 → bS1Index[] per-core 任务边界；sparse_flash_mla TND q_lens 变长 |
| AC-035 | atomic-scatter-add with DataCopyPad | sparse_lightning_indexer_kl_loss_grad Vector2Service.Vector2ScatterAdd deterministic ping-pong + 末尾 atomic add |
| AC-019 | vcv_1c2v_tile_split_dynamic_quant | kv_quant_sparse_flash_attention Cube 做 bmm1+bmm2 两段，V0/V1/V2 三段 Vector |
| AC-017 | vcv_workspace_datacopy_handoff | kv_quant_sparse_flash_attention IS_SPLIT_G V0 结果出核 GM 跨核交接 |
| AC-006 | gqa_group_head_writeback | kv_quant_sparse_flash_attention sparse topk sparseBlockCount 路径、sparse_flash_mla GQA SPLIT_G |
| AC-004 | tail block causal mask workspace stride | sparse_flash_mla SWA/CSA tail s2 块 |
| AC-039 | mix_aic_aiv_collective_wait | quant_lightning_indexer_v2 1C2V MIX_AIC CrossCore MODE2/MODE4、moe_distribute_dispatch_setup arch35 URMA Communication 循环对端 rank（SyncAll + g_timeOut）、moe_distribute_dispatch_v2 SyncAll + WaitStatus 轮询窗口 flag |
| AC-049 | vector_preclear_mte2_same_ub_race | moe_token_unpermute_with_routing_map_grad A2A3 保留 Duplicate 预清零（probGradFp32 未全覆盖依赖它），A5 arch35 主动删除识别 race |
| AC-011 | cast_bf16_roundmode | moe_token_unpermute_with_routing_map_grad 写回 probGrad/permutedTokensGrad bf16 必须 CAST_RINT 非 CAST_NONE |
| AC-001 | workspace_per_core_allocation | moe_token_unpermute_with_routing_map_grad probGradGm 多核并发写须按 unpermutedOutputDStartOffset 分核 |
| AC-009 | ub_duplicate_alignment | moe_token_unpermute Duplicate 偏移须 32B 对齐（indicesReserveNumAlign 已 AlignUp） |

## 硬件约束（ini 真值）

源：`AscendC_platform/*.ini`（本 skill 硬规则：原始数字真值只认 ini）。

| 字段 | A2A3 (Ascend910B.ini) | A5 (Ascend035.ini / Ascend950) | 对本簇影响 |
|---|---|---|---|
| ub_size | 262144 B=256KB | 32768 B=32KB（Ascend035）/ 253952 B（950x） | A5(035) UB 只有 A2A3 的 1/8，trunkLen 自适应与 bank-aware 布局是刚需；950x 接近 A2A3 量级但仍按 248KB PHYADDR_UB_SIZE 阈值切（ai_infra_kv_quant tiling.cpp:42） |
| ubbank_size | 4096 B | 2048 B | A5 bank 更小，UB_BANK_DEPTH_STRIDE/UB_BANK_STRIDE 偏移公式必须按 sizeof(T) 算准否则退化为负优化 |
| ubbank_num | 64 | 16 | A5 bank 数少，高并发读写更易撞 bank |
| ubbank_group_num | 16 | 2 | A5 bank 组少，跨组并发能力弱 |
| ubblock_size | 32 B | 16 B | A5 块更小，DataCopyPad 对齐粒度不同（AC-008 在两 arch 阈值不同） |
| l1_size | 1048576 B=1MB | 0（A5 Regbase 模型，Ascend035）/ 950x 有 L1 | IS_RELUGRAD_REUSE（mm5→mm6 L1 复用）是 A2A3 独有，A5(035) 无对应机制 |

bank 模型推导：A2A3 64×4096=256KB（manifest 称"david 256KB bank 模型"即此），A5(035) 16×2048=32KB。A5 TopK 全程 bank-aware 布局（UB_BANK_DEPTH_STRIDE/UB_BANK_STRIDE 落同 bank）是直接由 32KB/16-bank 的紧约束逼出来的，A2A3 有 256KB 余量则不强制。

l1_size：Ascend910B=1048576 B=1MB，Ascend035=0（A5 L1 语义不同，Regbase 模型）。故 IS_RELUGRAD_REUSE（mm5→mm6 L1 复用）是 A2A3 独有，A5(035) 无对应机制。ai_infra_kv_quant 的 PHYADDR_UB_SIZE=248×1024=253952 恰好==Ascend950DT_950x.ini ub_size=253952（tiling.cpp:42），但同目录 950y/957x 可能 UB 不同，硬编码 248KB 在其他 A5 variant 上可能误启/误禁 vecS2PhyAddr。
