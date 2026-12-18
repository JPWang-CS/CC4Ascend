# Online softmax / 流式 logsumexp 合并 (不物化全 score)（X13）

## 本质

### 硬件为什么需要

Attention 的 softmax 需对每行 score（shape `[M, S]`）做 `softmax(QK)=exp(s-max)/Σexp(s-max)`，再乘 V 得 O。当 S 大（decode 长序列 S2 动辄 10k+、ring attention 跨 chunk 累积、FlashDecode 把 S2 切到多核）时，**整行 score 物化到 UB/GM 既放不下也搬不动**：一行 fp32 score 在 S=32k 时已 128KB，单核 UB（910B 248KB / 950 256KB，见 Ascend310B1.ini:ub_size=253952 / Ascend035B.ini:ub_size=262144）装不了几行，且 GM 往返带宽完全被 score 占满。

硬件层面 softmax 计算本身要求**先得 row-max 再做 exp 再做 row-sum 再除**——这是两遍（max 一遍、sum 一遍），单次物化整行才能完成。但 attention 的 S 维天然可沿 K/S 方向分块（FA 的 inner loop、ring 的 chunk、FlashDecode 的 S2-split），所以唯一可行路径是**流式**：每个分块只算局部 m/l，跨块用递推公式合并，永不物化全行 score。UB 只需常驻 m（1×M）、l（1×M）、O（M×D）三个标量/小矩阵量级 buffer，与块数无关。

进一步在 A5 Cube-Vector 融合架构下，score 的中转不止 UB/GM 二选一：bmm2（P@V）的 fixpipe 输出可走 **CUBE→VEC 跨核 UB 直交付**（`Buffer<UB, CROSS_CORE_SYNC_BOTH>`），P@V 结果不落 GM 直接给 V2 softmax-merge，省一拍 GM round-trip。这是 A5 把"流式"从"省 UB 装行 score"延伸到"省 score 中转往返"的硬件红利。

### 数学/算法原理

Online softmax（又称 FlashAttention 的核心数学）的递推不变量：

```
处理第 k 个 S 块后：
  m_new = max(m_old, m_chunk)                                   # 跨块取 max
  l_new = l_old * exp(m_old - m_new) + l_chunk                   # 旧和按比例缩放后加新和
  O_new = (O_old * l_old * exp(m_old - m_new) + P_chunk @ V_chunk) / l_new
  m = m_new, l = l_new, O = O_new
```

最终 `softmax_lse = m + log(l)`（lse = log-sum-exp）。关键是 `exp(m_old - m_new)` 这一项：当新块引入更大 max 时，旧块的贡献必须按 `exp(m_old - m_new)` 缩放（≤1），否则数值错。这就是 attention_update / FA / ring / FD 共用的 SP 域 logsumexp 合并公式（见 decode_update.h:367-392 的 Max→Sub→Exp→Add→Log→Add 序列）。

**全掩码行保护**：若某行整行被 mask 掉（如 causal/padding），其局部 m 为 -Inf、l 为 0，`log(0)=-Inf` 会污染下游。统一处理是 `INF→-Inf` 替换（ProcessLseInfReplacement, decode_update.h:325-341）：先用 `CompareScalar(EQ, +Inf)` 找出全 +Inf 的 lse 行（表示该 sp 块对该行无有效贡献），再 `Select` 替换为 -Inf。这保证 `exp(s-(-Inf))=0` 不污染 max，lse_m 有限（结构性全零 vs 数值近零是两回事，必须显式区分）。

### 为什么有效

1. **省 N×S score 物化内存**：UB 只需 `O(M×D) + m(M) + l(M)`，与 S 长度解耦。S 从 1k 涨到 32k 不增 UB 占用。
2. **跨核 FlashDecode 末段 LSE 合并让 S2 分核归约成立**：S2 切到多核后每核产 partial (m_i, l_i, O_i)，最后用同一递推公式合并成全局 (m, l, O)。没有这步 S2-split 无法收敛。
3. **INF→-Inf 保证全掩码行 exp_sum 不为 0、lse_m 有限**：数值健壮性兜底，不是性能优化而是正确性必需。
4. **分桶 VF 常量化消除运行时分支**（quant_sparse 三档）：把 s2RealSize 的范围判断提到 host/循环外，VF 内模板特化成编译期常量，消除每行 if 分支（csa_block_vector.h:796-808）。
5. **最小搬运 256B 对齐让 softmax 8-wide 数据填满 repeat**（ring attention）：softmax 输出按 headDim 维仅 8 个 fp32=32B，不足一个 256B repeat，强制 seq/headNum 维单次搬入 ≥32 行凑满 repeat（ring_attention_update_tiling.cpp:415）。
6. **CUBE→VEC 跨核 UB 直交付（A5 common）**：bmm2 P@V 结果 fixpipe 后不落 GM，直接经 `CROSS_CORE_SYNC_BOTH` UB 给 V2 做 softmax-merge，省一次 GM 写 + 一次 GM 读往返（flash_attention_score_block_cube.h:155-162）。让流式合并的"块中转"成本最小化。

## 跨算子呈现

| 算子 | 类 | arch | 本算子呈现/变体 | 触发条件 | file:line |
|---|---|---|---|---|---|
| attention_update | attention | A2A3/A5 | sp 分块累加 + DUMMY_LSE 占位（sp>16 流式合并）| sp>16（host 上限 16，当前分支预留不触发）| decode_update.h:37(MAX_EFFECTIVE_SP=16) :40(DUMMY_LSE=-1e38) :64-97(Process spLoopCount>1 分块) :294-323(SaveAcc/WriteAcc 中间 UB 搬运) |
| attention_update | attention | A2A3/A5 | updateType 分流为独立 kernel 类（A5）| A5 updateType=0 走 WithoutLse、=1 走 WithLse；A2A3 用同一 DecodeUpdate 类靠运行时 if | attention_update_apt.cpp:33-41(TILING_KEY 20000/20001 分流) ; arch35/attention_update_with_lse_regbase.h:66,93,124(outLseMaxQueue_+CopyLseMaxToGm) ; arch35/attention_update_without_lse_regbase.h(无 LSE 写回) |
| bsa_select_block_mask | attention | A2A3/A5 | Online Softmax 两遍法（不物化全 score）| K 方向（yBlocks）大，softmax 需跨 K-chunk 累积 m/l | bsa_vec_sm_service.h:43(OnlineSoftmaxFirstPassChunk) :46(SoftmaxSecondPassAndCast) :287(Muls scale 第一遍) :294(ReduceMax 算 m_chunk) |
| common (attention) | attention-common (FIA/FA/PFA/MLA 共享 tiling+kernel 框架，被 fused_infer_attention_score / flash_attention_score / prompt_flash_attention / *_mla / sparse / quant variants 消费) | A5 | bmm2 直接写 UB（CUBE→VEC 跨核 UB 交付，P@V 不落 GM 直接给 V2 softmax-merge）| arch35 `bmm2Write2Ub=true`，即 `bmm2OutPos==VECCALC`（见条件表）| flash_attention_score_block_cube.h:150(splitD=dV>256) :155-158(bmm2OutPos=GetC2Position) :158(bmm2Write2Ub) :161-162(mm2ResPos UB+CROSS_CORE_SYNC_BOTH) :565-568(IterateBmm2 走 UB WaitCrossCore) ; flash_attention_score_common_regbase.h:204-223(GetC2Position: dV≤128 或 (ubOutCondition 且 dV≤192) 或 isMlaFullQuant 或 isNdS2Size256 → VECCALC) |
| compressor | attention | A2A3 | coff=2 overlap 重排与 tail cache 预留 | coff=2 场景 OverLap<true/false> | compressor_block_vec_perf.h:852(OverLap\<true\> score) :875(OverLap\<false\> kv) ; compressor_tiling.cpp:164-166(coff==2 才 set vec1TailCacheSize=cmpRatio*headDim) |
| dense_lightning_indexer_softmax_lse | attention | A2A3/A5 | MIX 1C2V 跨核握手 + workspace ping-pong | 1C2V, MIX_AIC_1_2, AIV_RATIO=2 | dense_lightning_indexer_softmax_lse.h:511-523(AIC ComputeMm1→SetFlag\<PIPE_FIX\>(syncC1V1); AIV WaitFlag→ProcessVec→SetFlag\<PIPE_MTE3\>(syncV1C1)) |
| flash_attn | attention | A5 | FlashDecode S2 切核 + 跨核 reduce | MIX AIC/AIV 1C2V，本算子恒启用 flashDecodeFlag_=true | flash_attn_tiling.cpp:129(flashDecodeFlag_=true) :247-253(FD workspace: faTmpAttenGmSize+fatmpResLseGmSize max/sum 两份) |
| quant_sparse_flash_mla | attention | A5 | softmax s2RealSize 三档分桶 VF 常量化 | ProcessVec1，likely() 提示分支预测 | quant_sparse_flash_mla_csa_block_vector.h:796-808(EQ_128/GT_0_LTE_64/GT_64_LTE_128 三档 ProcessVec1Vf 模板特化) |
| ring_attention_update | attention | A2A3/A5 | softmax 最小搬运 256B 对齐(repeatNumB32=64) | 全 arch、全分支 | ring_attention_update_tiling.cpp:39(REPEAT_NUM_B32=64) :415(seqNumLoopMin=REPEAT/softmaxTailSize) ; _arch35.cpp:39(REPEAT=256/4=64) :580(tnNumLoopMin) :714(headNumLoopMin) |
| sparse_flash_mla | attention | A2A3/A5 | FlashDecode S2-split 跨核归并 | A5 arch35 + S2 长 + 多核有空闲 | flash_decode.h:33(workspaceNum maxSplits=2) :50(FD_MAX_S2_SPLIT_NUM=2) :185-254(Reduce: ComputeScaleValue_VF 算权重 + ReduceFinalRes_const_VF 加权收敛) ; quant_sparse_flash_mla_csa_kernel.h:484-512(Process IS_SPLIT_G 空核补 CrossCoreSet/Wait 防对端 hang) |

## shape 驱动选择（阈值 + 为什么）

| 阈值 | 触发分支 | 为什么是这个值 |
|---|---|---|
| `sp > MAX_EFFECTIVE_SP(16)` (attention_update) | spLoopCount>1 进 SaveAcc/WriteAcc 流式合并 | UB 容量上限：一次装 `sp*curLength*4`(lse) + `sp*curLength*hDim*4`(in) + broadcast 等会超 UB。16 是 host tiling 钳制值，使 effectiveSp≤16 单轮可装；超 16 才分块（decode_update.h:37,133 spAlloc=MAX_EFFECTIVE_SP）。当前 host 永不喂 sp>16，分支是 UB 爆炸兜底预留 |
| `dV ≤ 256` 且 `splitD=false` (common attention bmm2Write2Ub) | bmm2 fixpipe 写 UB 跨核给 V2 | 实际判据由 GetC2Position（flash_attention_score_common_regbase.h:215-218）细化：`dV≤128` 直走 UB；`dV≤192 且 UbOutCondition`（非 float/无 pse/无 atten/drop/rope 等耗 UB 项）走 UB；`isMlaFullQuant` 或 `isNdS2Size256(s2=256&s1=64)` 强制 UB。否则 dV>256 → splitD=true（L1 切 N，P@V 多轮）且结果落 GM。UB 必须容下 `dVBaseSize*s2BaseSize*sizeof(T)` 一块 P@V，dV 越大越易越界 |
| `s2RealSize == 128 / ≤64 / >64&<128` (quant_sparse 三档) | 三档 VF 模板特化 | s2BaseSize=128 是 base tile，满块(EQ_128)是最常见路径故 `likely()`；尾块(GT_0_LTE_64 / GT_64_LTE_128)按 2 的幂分桶覆盖所有非满块情况，VF 内常量化消除每元素 if |
| `coff == 2` (compressor) | 预留 vec1TailCacheSize=cmpRatio*headDim | coff=2 是 overlap 重排模式（相邻 chunk 共享 tail KV cache），coff=1 无 overlap 不需 tail cache。tiling.cpp:164 `if (coff==2)` 才 set，错了会越界 |
| `mLen == 0` (flash_attn FD) | 该核不参与 SyncAll → 死锁 | FD 把 S2 切到多核，mLen=0 的核无业务但仍须进 SyncAll 凑计数，否则其他核 WaitAll 永等（AC-016）|
| `seqNumLoopMin = REPEAT_NUM_B32/softmaxTailSize` (ring) | 强制 seq 维单次搬入 ≥32 行 | softmax 按 headDim 维仅 8 wide=32B，不足一个 256B repeat。`64/8=32` 行凑满 256B repeat 让 Vector 重复指令不空转 |
| `workspaceNum 1..2` (sparse_flash_mla FD) | S2-split 最多 2 段 | FD_MAX_S2_SPLIT_NUM=2 硬上限（flash_decode.h:50）。S2 小时 FD 反增 staging 开销与 SyncAll 成本，不该启用 |

## 实现变体对比

### A2A3 vs A5

| 维度 | A2A3 (910B) | A5 (950/Regbase) |
|---|---|---|
| attention_update 分流 | 同一 DecodeUpdate 类，运行时 `if (updateType==1)` 判 LSE 写回（decode_update.h）| 拆成两个独立 kernel 类：AttentionUpdateWithoutLse / AttentionUpdateWithLse（arch35/attention_update_*_lse_regbase.h），apt.cpp 按 TILING_KEY(20000/20001) 编译期分流 |
| softmax 计算 | Vector 三段式（Max→Sub→Exp→Add→Log→Add，全 UB LocalTensor，decode_update.h:367-392）| Regbase MicroAPI + VF 模板特化（ProcessVec1Vf，三档常量化）|
| P@V score 中转 | Cube fixpipe → GM → Vec MTE2 读回（GM round-trip）| bmm2Write2Ub 路径：Cube fixpipe → 跨核 UB（CROSS_CORE_SYNC_BOTH）→ Vec 直接 softmax-merge，省 GM 往返（flash_attention_score_block_cube.h:155-162）|
| UB 块大小 | ubblock_size=32B（Ascend310B1.ini）| ubblock_size=16B（Ascend035B.ini/035B.ini）|
| UB 总量 | 253952 B ≈ 248KB | 262144 B = 256KB（035B）|
| FD reduce | Vector LocalTensor reduce | ReduceFinalRes_const_VF（D_ALIGN 编译期常量，flash_decode.h:247）|

**A2A3 照搬 A5 分流的坑**：A5 把 WithLse/WithoutLse 拆成两个类是为了省 WithoutLse 路径的 outLseMaxQueue_ UB 与 CopyLseMaxToGm 的 MTE3 写回。若照搬到 A2A3 会出现 tiling data 结构不匹配（A2A3 用统一 DecodeUpdateTilingData，不分流）、apt entry key 重复定义。

**bmm2Write2Ub 是 A5 独有红利**：A2A3 Cube 与 Vector 共核（cube_vector_combine=fuse），无跨核 UB 直交付语义；A5 Regbase Cube/Vector 分核，`CROSS_CORE_SYNC_BOTH` 让 fixpipe 直接写 V2 可见的 UB，这是流式合并能省 GM 往返的前提。强行在 A2A3 模拟该路径会退化为 GM 中转。

### 算子间差异

| 算子 | 在线合并的"块"是什么 | 合并粒度 |
|---|---|---|
| attention_update | sp 维（多个 partial attention 输出沿 sp 维拼）| 单核内 spLoop 跨块，sp>16 流式 |
| bsa_select_block_mask | K 维（score 矩阵沿 K/yBlocks 切 chunk）| 单核内 K-chunk 跨块，两遍法 |
| common (attention) bmm2Write2Ub | P@V 块（bmm2 单拍 P@V 结果）| CUBE→VEC 跨核 UB 直交付，V2 拿到即 softmax-merge |
| ring_attention_update | 跨 ring chunk（不同 KV 块）+ 跨 headDim 累积 | softmax 输出按 headDim 仅 8-wide，须 256B 对齐凑 repeat |
| flash_attn / sparse_flash_mla (FD) | S2 维切到多核（cross-core）| 跨核 reduce，最多 2 段 |
| dense_lightning_indexer_softmax_lse | S2 维 cube→vec 跨核 | 1C2V 握手 + workspace ping-pong |
| compressor | coff=2 时相邻 chunk 的 score/KV overlap | tail cache 预留 |

## 收益

1. **UB 占用与 S 长度解耦**：online softmax 让 decode 长序列（S2=10k+）可在固定 248/256KB UB 内运行，否则单行 score 都装不下。
2. **跨核并行度**：FlashDecode 把 S2 切到多核后，partial O 在 O(mSingle) 时间内 reduce（flash_decode.h），decode 长序列从单核串行 → 多核并行。
3. **VF 分支消除**：quant_sparse 三档常量化消除每元素 if，softmax 主循环吞吐提升（未给具体数字，未 trace bench）。
4. **repeat 利用率**：ring attention 强制 32 行凑满 256B repeat，避免 Vector 重复指令空转（tiling.cpp:415 注释明示）。
5. **省 GM round-trip（A5 common）**：bmm2Write2Ub 让 P@V 不落 GM 直入 V2 softmax-merge，对 prefill 大 S2 场景省一拍 GM 写 + 一拍 GM 读，是 A5 相对 A2A3 的带宽红利（flash_attention_score_block_cube.h:566-568, 810-815 fixpipe dstStride 在 UB 路径下按 dV 16B 对齐，不写 GM）。

## 负优化条件

| 条件 | 后果 |
|---|---|
| yBlocks 极小（bsa 单 chunk 覆盖全 K）| online 累积多余，且 scale 在 first/second 两遍各 Muls 一次重复（bsa_vec_sm_service.h:287 第一遍 Muls，第二遍再 Muls）|
| coff=1 却预留 vec1TailCacheSize | UB 浪费 + offset 错位越界（compressor_tiling.cpp:164 仅 coff==2 set）|
| coff=2 却不预留 | tail overlap 读越界 |
| S2 小却启用 FD（sparse_flash_mla）| staging 开销 + SyncAll 成本 > 单核串行收益 |
| sp≤16 走 spLoop 分块路径 | 无意义多轮 CopyInSp/SaveAcc/WriteAcc 中间搬运（decode_update.h:70 spLoopCount==1 直走 CopyIn→Compute→CopyOut）|
| `dV>256`（splitD=true）或 UB 不足却强走 bmm2Write2Ub | fixpipe dstStride 越界、UB 容量溢出。UbOutCondition 已把这些情形判回 GM，错判 UB 充足会 UB 越界（flash_attention_score_common_regbase.h:215-218 的否定分支 → GM）|

## debug 失效模式（related_neg_optimization）

| AC 编号 | 模式 | 表现 | 关联算子 |
|---|---|---|---|
| AC-016 | mixed_aic_aiv_coreidx_crosscore_hang | MIX AIC/AIV 下 GetBlockIdx() 不是业务 core id，须 `aiCoreIdx=GetBlockIdx()/GetSubBlockNum()`；mLen=0 核不进 SyncAll → 死锁；tail 裁掉 collective SetFlag/WaitFlag → 对端 hang。bmm2Write2Ub 路径走 `CROSS_CORE_SYNC_BOTH`，Cube 不发 SetFlag / Vec 不 WaitFlag 同样 hang | dense_lightning_indexer_softmax_lse, flash_attn, sparse_flash_mla, compressor, bsa_select_block_mask, quant_sparse_flash_mla, common (attention) bmm2Write2Ub |
| AC-005 | gm_forward_fence_sparse_attention | GM→UB→GM 连续搬运缺 MTE2_MTE3/MTE3_MTE2/FIX_MTE2 fence 致首拍错位（首元素 0/慢一拍）。本簇 softmax/LSE 合并路径大量经 workspace 转发，是高频失效点；bmm2Write2Ub 把中转收到 UB 内反而避开 GM fence 问题，但切回 GM 路径时 fence 易漏 | sparse_flash_mla, quant_sparse_flash_mla, compressor |
| AC-038 | fetch_eventid_inner_loop_wrap | 核内 SetFlag/WaitFlag/HardEvent 必须配对闭合，early-return/tail/inactive-core 分支都要维护 event table。FD reduce 内 V_MTE2/MTE2_V/V_MTE3 内层循环复用（flash_decode.h:215-253）易漏；bsa_radix_topk_service.h:550,598 大量 V_S/MTE2_S FetchEventID 复用 | compressor, bsa_select_block_mask, sparse_flash_mla |
| AC-004 | tail_block_causal_mask | 尾块 workspace stride 错位：Fixpipe dstStride 须保持 s2BaseSize(128) 行 pitch，尾块(非 128 倍 S2)行列错位致 softmax/P@V 错 | quant_sparse_flash_mla, sparse_flash_mla, dense_lightning_indexer_softmax_lse, flash_attn |
| AC-007 | tnd_valid_row_clamping | TND 变长 q_len 非 BLOCK_M 对齐须按有效行截断，多余行属下一 batch | quant_sparse_flash_mla, sparse_flash_mla, dense_lightning_indexer_softmax_lse |
| AC-010 | paged_kv_tile_size | paged KV tile 须 min(blockSize, BLOCK_N)，硬编码 BLOCK_N 在 blockSize<BLOCK_N 时跳半 block/越界 | compressor, quant_sparse_flash_mla, sparse_flash_mla |
| AC-012 | multi_task_pipeline_drain | MTE3 异步写回复用 UB 需反向依赖 MTE3_V，单 task 正常多 task/pingpong 稀疏 mismatch 0.26%~0.70%。attention-common 多 task/多 loop UB 复用（fia_block_vec_nonquant ProcessVec1SingleBuf 内层 mSplit loop、FD combine 复用 softmaxMax/Sum Ub）也属此模式 | quant_sparse_flash_mla, common (attention) |
| AC-013 | tbuf_veccalc_buffer_corruption | softmaxMax/Exp/Sum/default 共 5+ 个 TBuf in fia_block_vec_nonquant InitBuffers:369-374，TBuf 复用错位致 softmax 中间值污染 | common (attention) |
| AC-037 | scalar_setvalue_cross_pipeline_sync | scalar SetValue/GetValue 写 UB 后被 V/MTE3 消费；arch22 learnable-sink / FD combine 标量 | common (attention) |
| AC-034 | fp32_epilogue_multiply_order_relative_error | attention_update Compute Mul 加权收敛的乘法顺序相对误差（decode_update.h:422 Mul、A5 MulAddDst）| attention_update |
| AC-011 | cast_bf16_roundmode | float→bfloat16_t 必须显式舍入（CopyOut 输出 cast）| attention_update |
| AC-003 | dtype_extension_bf16 | 新增 dtype 须独立 cpp + 分发 | attention_update |
| AC-045 | mix_multi_entry_function_key_metadata_mismatch | 多 dtype macro DTYPE_GO / apt entry 双分支 key 不匹配 | attention_update |
| AC-001 | workspace_per_core_allocation | 每核 workspace 分配错位 | flash_attn |
| AC-006 | gqa_group_head_writeback_padding | GQA group-head 写回 padding | sparse_flash_mla |

## 硬件约束（ini 真值）

源：`AscendC_platform/*.ini`（CLAUDE.md §7 规格原始数字只认 ini）。

| 字段 | 910B (Ascend310B1.ini) | 950 (Ascend035B.ini) | 影响 |
|---|---|---|---|
| ub_size | 253952 B (≈248KB) | 262144 B (256KB, 035B) | online softmax 的 m/l/O 常驻量上限；sp 分块阈值 MAX_EFFECTIVE_SP=16 据此推；bmm2Write2Ub 的 UB 单块 `dVBaseSize*s2BaseSize*sizeof(T)` 上限据此推 |
| ubblock_size | 32 B | 16 B | A5 块更小，DataCopy 对齐粒度不同；bmm2Write2Ub fixpipe dstStride 在 A5 按 `((dV+15)>>4<<4)` 16B 对齐 |
| ubbank_size | 4096 B | 2048 B | bank 冲突规避策略不同 |
| ubbank_num | 64 | 16 | A5 bank 数少 4 倍，连续访问更易冲突 |
| l0_a_size | 65536 B | 0 (035 单核视图，950 用 DAV 内置) | A2A3 有独立 L0A/L0B/L0C，A5 Regbase 在寄存器域 |
| l1_size | 1048576 B (1MB) | 0 (同上) | A2A3 L1 可缓存 KV tile，A5 走 regbase |
| cube_vector_combine | fuse,split | (cube_vector_split=0) | A2A3 1C2V fuse 模式是 MIX_AIC_1_2 握手前提；A5 Regbase Cube/Vector 分核是 bmm2Write2Ub CROSS_CORE_SYNC_BOTH 语义前提 |
| memory_size | 34359738368 B (32GB) | (空，单核视图) | GM workspace 上限 |

**A5 UB 块小（16B vs 32B）** 直接影响 online softmax 的 DataCopy Pad 策略：A5 须按 16B 对齐尾块，A2A3 按 32B。FD reduce 的 `OUTPUT_ELEMS_PER_BLOCK = FD_BUFFER_SIZE_BYTE_32B(32) / sizeof(float) = 8`（flash_decode.h:193）在 A5 仍用 32B 块定义，是因为 VF 指令的 repeat 粒度跨代沿用 256B（8 个 fp32），不随 ubblock 变。
