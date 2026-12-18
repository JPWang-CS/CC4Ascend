# omni 类 base 模板（深度版）

omni 类是 ops-transformer_AI 主仓算子在 omni-ops（`AiInfraOps::` 命名空间）的移植物，覆盖 5 个算子 4 种范式。trace 真源 `_traces_omni.json`，源码在 `omni-ops/inference/ascendc/src/ops-transformer/{matmul|attention}/ai_infra_*`。

| 算子 | 子类 | base？ | 范式 |
|---|---|---|---|
| ai_infra_matmul | omni-matmul（稠密 GEMM） | 是（dense matmul base） | A2A3 cube-only / A5 cube+cv |
| ai_infra_kv_quant_sparse_flash_attention | omni-attention（KV 量化稀疏 MLA-absorb） | 衍生（两段 BMM + softmax + sparse gather） | 1C2V MIX 软流水 / A5 Regbase |
| ai_infra_sparse_flash_attention_pioneer | omni-attention（稀疏 MLA-absorb + FlashDecoding） | 衍生（同上 + PA/FD） | 同上 |
| ai_infra_recurrent_gated_delta_rule | recurrent（线性注意力/RGDR 循环门控） | 衍生（time-recursive vector） | A2A3 纯 AIV 单缓冲递推 |
| ai_infra_kv_rms_norm_rope_cache | fused normalize-rotate-cache（RMSNorm+RoPE+KV cache write） | 衍生（elementwise + scatter） | A2A3 Membase / A5 Regbase |

本文件以 `ai_infra_matmul` 为 canonical 基准（覆盖 A2A3/A5 双 arch、ND/NZ/transpose 全组合、最 canonical 的 dense GEMM 模板表），其余 4 算子在其结构上偏离。dense GEMM 的 tiling/buffer/分核细节本类共用；attention/SSM/scatter 各自的偏离点见各算子小节。

## 为什么选 ai_infra_matmul 做基准

覆盖最全（A2A3 arch22 + A5 arch35 双 arch；6 维 TilingKey 编码 LOADMODE/SPLITCOREMODE/FIXOPTI/MIXND2NZ/SPECIALOPT/FP32ADDMM；ND/FRACTAL_NZ/transpose 4 组合；BASE/AL1_FULLLOAD/BL1_FULLLOAD/CvpBase/FixBound 5 模板），是 omni 类「单 cube GEMM + ND2NZ + fixpipe bound」范式的最 canonical 实现。该算子不含量化（与 quant_batch_matmul 的分界），offset_w INT4/INT8 仅占位不参与 tiling 选模板。

## 数学本质（优化出发点）

omni 类无统一数学（4 种范式），各算子数学：

| 算子 | 数学 |
|---|---|
| ai_infra_matmul | C[M,N]=A[M,K]×B[K,N](+bias[N])，4 种 transpose 组合（NO_TRANS/A_TRANS/B_TRANS/AB_TRANS）|
| ai_infra_kv_quant_sparse_flash_attention | softmax(Q @ Dequant(K)^T / √dk) @ Dequant(V) 的 MLA-absorb 稀疏变体；K/V 量化（A2A3=int8，A5=fp8/hifloat8），sparse_indices 选离散 KV block |
| ai_infra_sparse_flash_attention_pioneer | 同上 + PageAttention/FlashDecoding/sink token/rope 分离 |
| ai_infra_recurrent_gated_delta_rule | S_t = α_t·Diag(α_kt)·S_{t-1} + β_t·(v_t − α_t·Diag(α_kt)·S_{t-1}·k_t)·k_t^T；o_t = (S_t·q_t)/√Dk（time-recursive 状态更新，matrix-vector 非 cube）|
| ai_infra_kv_rms_norm_rope_cache | x_norm = x/√(mean(x²)+eps)·gamma；rope 旋转；沿 index 分页散列写 k_cache/ckv_cache（可选静态/动态量化写 INT8/FP8）|

核心矛盾（按算子）：

**ai_infra_matmul**：
1. M/N 切多核 vs L1/L0 容量 vs fixpipe/MTE2 bound
2. ND 输入需 ND2NZ 重排 vs on-the-fly GM2L0 vs Vector 并行 nd2nz（CVP）
3. 小 shape 尾核负载不均 vs L0C 块利用率
4. bias 与 fixpipe 输出非对齐（NeedSolveFixBound）

**omni-attention（两算子）**：
1. sparse KV 离散访存（topK 选块）是主瓶颈 → MergeKv 把离散块聚合成连续 GM
2. K/V 量化反量化（per-tile scale）→ A2A3 vector 先反量化、A5 cube 直吃 fp8
3. MLA-absorb 维度大（qHeadDim=576/kHeadDim=656/vHeadDim=512）→ L1/UB 紧张
4. FlashDecoding（KV 长序列）→ 跨核 S2 切分 + 二阶段 lse 归约

**recurrent_gated_delta_rule**：
1. time-recursive 强依赖（S_t 依赖 S_{t-1}）→ 无法双缓冲掩盖，BUFFER_NUM=1
2. Dv×Dk matrix-vec 非 cube → 纯 AIV Vector MulAddDst/ReduceSum
3. UB 预算 vs Dv 切片步长 vStep → vStep<8 直接报错

**kv_rms_norm_rope_cache**：
1. RMSNorm D 维 reduce 必须 fp32 累加（精度）
2. RoPE elementwise + cache scatter（PA 分页索引散列写）
3. A5 D 全载 vs D recompute 二分（UB 容量决定）

## A2A3 base pipeline 结构（arch22 / Ascend910B）

### ai_infra_matmul 纯 cube 单阶段（BASE 全载）

`AiInfraMatmulBaseKernel`（ai_infra_matmul.cpp:187-191 → base_kernel.h）。AIC-only（`if ASCEND_IS_AIV return`）。pipeline：
```
mm_.Init() → mm_.Iterate()（L0A/L0B→Mmad→L0C→Fixpipe GetTensorC 直写 GM）
```
无 AIV 参与（kernel.cpp 入口 `MMV3_IMPL_CLASS(AiInfraMatmulBaseKernel, format_x1, AiInfraMatmulBaseBlock, MM_CFG_VEC_ND2NZ 或 MM_CFG_NO_PRELOAD)`）。

双 tile 循环（base_kernel.h:161-164）：外 mTileCntL2 × nTileCntL2 reverse 序（`reverse=!reverse` 错位减少相邻核同址写），内 realRound 轮次每核 1 tile。rowOrder==0 时 UpdateBasicIndex 错位分核（base_block.h:194-205）。

CalL1TilingV200（base_tiling.cpp:1397）：A2A3 无 l0c2out，depthA1=16（full L1 经验值），bf16/fp16 走 6；stepKa=depthA1/DB_SIZE(2)。transLength=L0C_SIZE_256_KB/2=128KB（DoLibApiTiling:1953）。supportL12BtBf16 由 910B1.ini `Intrinsic_data_move_l12bt` 含 bf16 → true（小 shape 分支被挡）。

### omni-attention（1C2V MIX_AIC_1_2 三槽软流水）

`AiInfraKvQuantSparseFlashAttentionMla` / `AiInfraSparseFlashAttentionPioneerMla`（kernel.cpp:205-226 arch32）。PROCESS=MIX_AIC_1_2（kernel.cpp:135），aicIdx=tmpBlockIdx(cube)，aiCoreIdx=tmpBlockIdx/2(vec)。

PreloadPipeline 三槽（kernel_mla.h:1374，PRELOAD_NUM=2，SFA_PRELOAD_TASK_CACHE_SIZE=3）软流水：
```
本轮 CalcParams → (AIC:ComputeMm1 / AIV:MergeKv+SetFlag V0C1) → 上两轮(AIV:ProcessVec1L / AIC:ComputeMm2) → 上三轮(AIV:ProcessVec2L)
```
CrossCoreSetFlag/WaitFlag 核间同步（flag 6/7/8/9/4/5，mode2 per-AICore）。

nBufferMBaseSize=256 软切 M（kernel_mla.h:96,1240）：M>256 时再切 nBufferLoopTimes 次 ComputeMm1/Mm2，每切一次 CrossCoreSetFlag 减小 cube↔vec 等待粒度。

V_TEMPLATE 的 MergeKv（service_vector_mla.h:921）把按 topK 离散读的 KV block 聚合成连续 GM（kvMergeGm_ 512*576*4），cube 侧 DataCopy 连续取，把随机 GM 访问转顺序 —— sparse attention 性能关键。

attention-pioneer 还有 RL 模板（service_cube_mla_rl.h:259 'QP 4buff 改 2buff，省下空间给 sink 常驻'）：OP_MODE=RL_XT（无 sink 无 meta 简单路径）。

### recurrent_gated_delta_rule（纯 AIV 单缓冲递推）

`RGDR<bfloat16_t,bfloat16_t>`（arch22/ai_infra_recurrent_gated_delta_rule.h:44-67）。KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY) 纯 Vector 核，无 cube（state·k 是 Dv×Dk 矩阵乘 Dk 向量，host 选 Vector MulAddDst 而非 MMAD，因 shape 小且需逐 token 递推）。

三段式 CopyIn-Compute-CopyOut 但为循环递推型（time-recursive），非 matmul cube 流水。每 head_i：CopyInGamaBeta → CopyInQKV（seqLen 行批量）→ 双重循环 v_i(Dv 按 vStep 切)+seq_i(逐 token 递推)：CopyInState → Compute → CopyOutAttn → CopyOutState。

Compute 内（arch22:254-289）串行 V 指令链全插 PipeBarrier<PIPE_V>：gama_ Muls stateInUb → MatVecMul(state,k) → ReduceSum deltaInUb → v-delta → Muls beta → Broadcast delta → MatVecMul(delta,k,isAdd) 更新 state → MatVecMul(state,q) attn → ReduceSum → Cast RINT bf16 出。

BUFFER_NUM=1（单缓冲，arch22:22）—— 因 time-recursive 强依赖，无双缓冲空间。

### kv_rms_norm_rope_cache（Membase 三段）

DS 全部 1xxx-5xxx（Membase）。Membase TQue 三段 CopyIn→Compute→CopyOut，DataCopyPad MTE2/MTE3 + Vector。无显式 SetFlag/WaitFlag（依赖 TQue 自动 ping-pong）。

CutT vs CutB 二选一（ds_tiling.cpp:514-544）：Skv==Srope → CutT（token-head 折叠切核）；否则 CutB（batch 切，每核 BATCHES_FOR_EACH_CORE=4 batch）。

## A5 base pipeline 结构（arch35 / Ascend950）

### ai_infra_matmul BASE 全载（同 A2A3 结构 + l0c2out）

`AiInfraMatmulBaseKernel`（ai_infra_matmul.cpp:201-221 → MMV3_IMPL_CLASS(..., MM_CFG_NO_PRELOAD)）。supportL0c2out=true，CalL1Tiling（base_tiling.cpp:569）：depthA1=totalL1Size/2/baseM/baseK/dtypeSize，A/B 平分 L1；超 L1-reserveBT 时小边再折半；stepKa=depthA1/DB_SIZE(2)，stepKa/stepKb 互约保证 `depth%(stepK*stepMN)==0`。

btSize=4096（supportL12BtBf16=true）。basicBlockBaseM=BASIC_BLOCK_SIZE_256（L0C 256KB）。

OptimizeLoadBalanceBasicKernel（base_tiling.cpp:679）：baseM*baseN==32768 ∧ aicNum==24 ∧ mCore*nCore<4*aicNum 时 best_tasks 重算 baseM 平衡尾核（限 aicNum==24，A5 8 核不触发）。

### omni-attention（Regbase + Cube-Vec 融合）

`KvQuantSparseFlashAttentionPioneerMla<CubeBlockType,VecBlockType>` / `SparseFlashAttentionPioneerKernelMla`（kernel.cpp:140-201）。Cube/Vec 通过 g_coreType==AIC 编译期二选 Service/Dummy（kernel.cpp:28-53 QSFA_OP_IMPL 宏）。

BuffersPolicyDB<UB,CROSS_CORE_SYNC_BOTH> bmm1Buffers(双缓冲)、BuffersPolicySingleBuffer bmm2Buffers、BuffersPolicy3buff<L1,CROSS_CORE_SYNC_FORWARD> l1RightBuffers(三缓冲)。ProcessMainLoop（kernel_mla.h:658）三槽 runInfo[3] 软流水，PRELOAD_NUM=2，SYNC_MODE=4。

L1 做 cube↔vec 共享桥梁：vec 侧 ProcessVec0 把 dequant 后的 KV 写 L1（outputL1），cube 侧从 L1 取右矩阵 —— 避免经 GM 绕行。

VF 基本块 6 分档（service_vector_mla.h:768-850）：runtime s2RealSize 三档（EQ_128 / GT_0_AND_LTE_64 / GT_64_AND_LTE_128）× isUpdate（首块/续）→ 6 个 vf_basic_block_*.h，constexpr 化去除内层 if。GetKVPhyAddr 用 `__simd_vf__` 在 vec 核预算 PA 物理地址（IS_VEC_S2PHYADDR）。

FD 两阶段（kernel_mla.h:645-654）：Phase1 各核算 S2 分片写 workspace（accumOut/lse），SyncAll 后 Phase2 vec 核 FlashDecodeCompute 用 log-sum-exp 归约。

### recurrent_gated_delta_rule（无 A5）

omni-ops 版仅 A2A3（op_def.cpp:87-88 只注册 ascend910b/ascend910_93，op_kernel 仅 arch22/ 子目录）。A5 路径未实现（trace 标 untraced）。上游 ops-transformer_AI 版有 arch35 _apt + TILING_KEY_RGDR_FP32_STATE/BF16_STATE，本 omni-ops 版无。

### kv_rms_norm_rope_cache（Regbase MicroAPI）

A5（950/950x，AIC-C-310）：KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY)。`__NPU_ARCH__==3510` 时 SetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL>(0) 关溢出模式 + 末尾恢复。

Regbase MicroAPI：RegTensor<float> 寄存器级计算，DataCopy<...,LoadDist::DIST_UNPACK_B16> 直接 B16 解包到 fp32 寄存器（regbase_base.h:227-236）。

FullLoad vs Recompute 两模板（prio 顺序 + GRAPH_PARAM_INVALID fallback）：
- **FullLoad**（prio=2000，regbase_full_load.h:24）：D 全载单趟 WholeReduce 算 RMSNorm
- **Recompute**（prio=3000，regbase_recompute.h）：FullLoad 失败（D 太大 UB 装不下）才走，FindNearestPower2 折叠 reduce 二分累加

## buffer 约定

### L1（A2A3/A5 均 512KB）

**ai_infra_matmul**（CalL1Tiling base_tiling.cpp:569）：A/B 平分（totalL1Size/2），超容时小边折半；stepKa=depthA1/2 双缓冲；stepKa/stepKb 互约保证 `depth%(stepK*stepMN)==0`。AL1_FULLLOAD（depthA1=stepKa 全 K 一次进 L1）/ BL1_FULLLOAD（depthB1=stepN*stepKb B 全 N 全 K）覆盖 GEMV/小 B 场景。

**omni-attention A2A3**（service_cube_mla.h:117/rl.h）：QP 4buff（Normal）/ 2buff（RL，省给 sink 常驻）；L1 三缓冲 mte21KVIds[3]；L0A/L0B pingpong 32KB each；L0C 64KB。L1_BLOCK_SIZE=64*(512+64)*sizeof(Q_T)。

**omni-attention A5**：BuffersPolicy3buff<L1,CROSS_CORE_SYNC_FORWARD> l1RightBuffers（KV 三缓冲）；L0AB_SHARED_SIZE_64K / L0C_SHARED_SIZE_256K（common_arch35.h:23-24）。

**recurrent**：无 L1（纯 AIV，state 在 UB）。

**kv_rms_norm_rope_cache**：无 L1（纯 AIV elementwise）。

### L0A/L0B（A2A3/A5 均 64KB）

ai_infra_matmul STATIC_TILING_DEPTH_A1_B1=8 / STEP_KA_KB=4 / DB=2（A2A3 static tiling，grouped 类风格）；A5 动态算 stepKa=depthA1/DB_SIZE。omni-attention L0A/L0B pingpong 32KB each。

### L0C

A2A3=128KB（ai_infra_matmul transLength=128KB，omni-attention 64KB）；A5=256KB（翻倍，basicBlockBaseM=256，ai_infra_matmul dbL0c=baseM*baseN*4*2≤l0CSize?2:1）。

### UB（A2A3=192KB / A5=248KB-253952B）

**ai_infra_matmul**：mm_.SetLocalWorkspace 占 TOTAL_UB_SIZE（base_kernel.h:87-89）。

**omni-attention A2A3**（kernel_mla.h:572-602）：GM workspace 五段式排布 mm1ResGm(fp32 S)→vec1ResGm(A1,A2)→mm2ResGm(O fp32)→vec2ResGm；dbWorkspaceRatio=PRELOAD_NUM=2 双缓冲。V_TEMPLATE 额外 kvMergeGm_(512*576*4)。

**recurrent**：BUFFER_NUM=1 单缓冲（arch22:22）。一个 TBuf<VECCALC> tmpBuff 承载 7 个 raw LocalTensor<float>（GetWithOffset 手动布局，arch22:118-134）。host CalUbSize 算 vStep=(ubSize-usedUb)/coeff/8*8，vStep<8 直接报错（tiling.cpp:634）。

**kv_rms_norm_rope_cache A5 FullLoad**（regbase_full_load.h:126-142）：BUFFER_COUNT_DOUBLE=2 双缓冲 inQueueX/outQueue；wsBuffer0(VL_FP32)+wsBuffer1。Recompute：预留 UB_RESERVED_BYTE(1024)+reduce_sum(32)+binary_cache(2048)，ubFactor=floor(剩余/(11*2*dtypeSize))。

## 硬件规格参考（已 trace ini）

| SoC | arch | ai_core_cnt | cube/vec | L1 | UB | L0A/L0B | L0C | L2 |
|---|---|---|---|---|---|---|---|---|
| Ascend910B1（A2A3） | arch22 | 24 | 24/48 | 512KB | 192KB(196608B) | 64KB | 128KB | 192MB |
| Ascend910_93（A2A3） | arch22 | — | — | 512KB | — | 64KB | — | — |
| Ascend950DT_950x（A5） | arch35 | 8 | 8/16（CV_RATIO=2） | 512KB | 248KB(253952B) | 64KB | 256KB | 32MB |
| Ascend950PR_9599（A5） | arch35 | 36 | 36 | — | — | — | — | — |

源：`Ascend910B1.ini`（A2A3）/ `Ascend950DT_950x.ini`（A5）。

A5 关键增量：L0C 翻倍（128→256KB）、UB 略增（192→248KB）、L2 缩小（192→32MB）、原生 fp8/hifloat8 cube（Intrinsic_mmad）、Intrinsic_data_move_l12bt bf16（A5=true，btSize=4096；A2A3 910B1=true 但 A3 量级同未验）。

注：A5 950PR 的 L0/L1/UB 真值未单独 trace；ascend910_93 走 IsAdvancedSocVersion 哪条分支未实跑验证（trace 标 untraced）。

## A2A3 vs A5 范式本质差异

| | A2A3（arch22 / 910B） | A5（arch35 / 950） |
|---|---|---|
| 编程范式 | Membase（TQue/TBuf）/ 手写 cube | Regbase MicroAPI / Cube-Vec 融合（BuffersPolicy）|
| 同地址并行 | 不支持（tile reverse + rowOrder 错位规避） | 支持（规则滑窗，无需错位）|
| KV 量化反量化 | vector 先反量化再 cube（GM workspace 中转）| cube 直吃 fp8/hifloat8（A5 MatmulWithScalePolicy）|
| L1 cube↔vec 共享 | 不支持（经 GM 绕行） | 支持（BuffersPolicy3buff<L1> FORWARD）|
| L0C | 128KB | 256KB（翻倍）|
| L2 | 192MB | 32MB（1/6，L2 tiling 更关键）|
| FixDecoding 二阶段 | arch32 fdService（vectorService 驱动）| Regbase Phase1+Phase2（SyncAll lse 归约）|
| recurrent A5 | 未实现（仅 A2A3） | — |
| RMSNorm D 全载 | Membase（elementwise）| Regbase D 全载 / D recompute 二分 |
| inplace-add 写回 | workspace + SetAtomicAdd | cGlobal 直写 GM |

迁移要点：A2A3→A5 attention 类反量化可折叠进 cube（fp8 直吃），省 GM 往返；sparse MergeKv 的 GM 聚合在 A5 可改 L1 共享（BuffersPolicy3buff）省 GM 带宽。L2 从 192MB→32MB，A2A3 的 KV workspace 排布需重估。

## 类层次与 dispatch 链

### ai_infra_matmul
```
host: op_def.cpp:18 OP_ADD → tiling.cpp:41 REGISTER_TILING_TEMPLATE prio0
  → DoOpTiling(base_tiling.cpp:657) → DoBasicTiling(:607) + OptimizeBasicKernelStepK(:720)
  → DoSelectTiling(:1138) → DoTilingKey(:1975) GET_TPL_TILING_KEY
kernel: ai_infra_matmul.cpp:187 #if __CCE_AICORE__<220 (A2A3) / :201 #else (A5)
  → MMV3_IMPL_CLASS(AiInfraMatmulBaseKernel | MatmulBaseKernelAL1FullLoad | BL1FullLoad | CvpBase)
  → base_kernel.h:28 Process:150
```

### omni-attention
```
host: tiling.cpp:229 GenTilingKey → GET_TPL_TILING_KEY(HAS_SINK,FLASH_DECODE,...) :243
kernel: kernel.cpp:140 #if(__CCE_AICORE__==310) arch35 / :202 #else arch32
  arch32: SFA_OP_IMPL → AiInfraSparseFlashAttentionPioneerMla / MlaRl (OP_MODE 选)
  arch35: SFA_OP_IMPL → SparseFlashAttentionPioneerKernelMla<CubeBlock,VecBlock>
```

### recurrent_gated_delta_rule
```
host: tiling.cpp:24 REGISTER prio0 → DoLibApiTiling:115 (key=0 写死)
kernel: ai_infra_recurrent_gated_delta_rule.cpp:24 (AIV_ONLY) → RGDR<bf16,bf16>
```

### kv_rms_norm_rope_cache
```
host: DS prio=1000 (ds_tiling.cpp:644) / Regbase FullLoad prio=2000 (full_load_tiling.cpp:416)
      / Recompute prio=3000 (recompute_tiling.cpp:318) → 首个 IsCapable 命中
kernel: ai_infra_kv_rms_norm_rope_cache.cpp:68 #if __CCE_AICORE__==310 (A5 FullLoad/Recompute) / :97 #else (A2A3 DS 1xxx-5xxx)
```

## 相关

- [分支总表](branches.md)
- 同 skill：`gmm/base-template.md`（GMM 类，grouped matmul）/ `attention/base-template.md`（Attention 类）/ `posembedding/`（PosEmbedding 类）
