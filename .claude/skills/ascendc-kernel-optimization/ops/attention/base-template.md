# Attention 类 base 模板（深度版）

以 FlashAttention 在线 softmax 范式为基准，整合 41 个 attention 类算子的 per_branch_trace。canonical 基准取 `flash_attention_score`（A2A3）/ `prompt_flash_attention`（A2A3+A5）/ `flash_attn`（A5-only），它们最完整地体现了 attention 类的核心矛盾（两次 cube matmul 中间夹一次 vector 在线 softmax 的跨核流水）。

trace 真源：`ops-transformer_AI/attention/${op}/op_kernel/` 与 `op_host/op_tiling/`（含 arch22 / arch35 / arch38 子目录），公共 FA block 在 `attention/common/op_kernel/arch35/`（兄弟仓）。

## 41 算子分类索引

| 子类 | 算子 | 数学骨架 |
|---|---|---|
| FA prefill/训练（base） | flash_attention_score / flash_attention_score_grad / prompt_flash_attention / flash_attn | O=Dropout(Softmax(Mask(scale·(QK^T+pse))))·V，在线 softmax + 两段 BMM |
| FA 推理 decode/infer | incre_flash_attention / fused_infer_attention_score / quant_flash_attn | decode S1=1 + FlashDecode(S2 切核) / 推理统一 noquant/antiquant/fullquant |
| sparse/block-sparse | block_sparse_attention / bsa_select_block_mask / sparse_flash_attention(+_grad) / sparse_flash_mla(+_grad) / kv_quant_sparse_flash_attention / mixed_quant_sparse_flash_mla / quant_sparse_flash_mla | O=Softmax(Q·K̃^T)·Ṽ，K̃/Ṽ 由 sparseIndices 或 blockMask 选块 gather |
| linear/chunked RNN | chunk_gated_delta_rule / recurrent_gated_delta_rule | S_t=α_t·S_{t-1}+β_t·(v_t−α_t·S_{t-1}·k_t)·k_t，门控衰减线性 attention |
| MLA prolog/indexer | mla_prolog / lightning_indexer(_v2) / quant_lightning_indexer(_v2) / dense·sparse_lightning_indexer_(grad_)kl_loss / dense_lightning_indexer_softmax_lse | MLA 四路并行产 Q/Qr/scatter KV；indexer 做 Q·K^T→ReLU→W→TopK 稀疏选择 |
| SP/ring 合并 | attention_update / ring_attention_update | 跨 SP/ring 域的 logsumexp 归并 + 加权求和（无 matmul） |
| KV cache gather/scatter/quant | gather_pa_kv_cache / scatter_pa_kv_cache(_with_k_scale) / indexer_quant_cache | 按 block_table/slot_mapping 间接寻址搬运 + 动态量化写回 |
| Compressor | compressor / quant_compressor | KV-cache 压缩：GEMM→softmax→加权 ReduceSum，每 cmpRatio token 压成 1 |
| Causal Conv1d | fused_causal_conv1d / masked_causal_conv1d(_backward) | 因果一维卷积(K=3)+残差+running cache，纯 Vector |
| Stem OAM | stem_oam_prep_paged_kv / stem_oam_prep_varlen_q | 动态稀疏注意力前置评分，纯 SIMD/Vector |

## 数学本质（优化出发点）

Attention = 两段矩阵乘中间夹一次在线 softmax：

```
S = Mask(scale·(Q·K^T) + pse, atten_mask)        # BMM1 (Cube)
P = Dropout(Softmax(S, keep_prob), keep_prob)     # 在线 softmax (Vector): 沿 S2 累 max/sum/rescale
O = P · V                                         # BMM2 (Cube)
```

变体算子按下列维度叠加：

| 维度 | 代表算子 |
|---|---|
| 量化 | quant_flash_attn(MX-FP8) / kv_quant / mixed_quant / quant_sparse_flash_mla（antiquant 反量化夹在 V→C / fullquant cube 原生 MX） |
| 稀疏 | block_sparse_attention(blockMask) / sparse_flash_*(topkIndices) / lightning_indexer(在线选 topk) |
| GQA 合轴 | fused_infer_attention_score(GS-merge) / quant_flash_attn(DN prefill 合 G 进 N) |
| PagedAttention | incre_flash_attention / fused_infer_attention_score / scatter/gather_pa_kv_cache（block_table 间接寻址） |
| MLA（大 D 吸收） | mla_prolog / sparse_flash_mla / kv_quant_sparse_flash_attention（Q/K 分 nope+rope，KV 共享） |
| FlashDecode（S2 切核） | incre_flash_attention / fused_infer_attention_score / flash_attn（小 batch decode 把 S2 切多核 + 跨核 lse 归并） |
| SP/Ring 合并 | attention_update / ring_attention_update（多域局部 lse/go 加权归并） |
| 线性/RNN 化 | chunk_gated_delta_rule / recurrent_gated_delta_rule（门控衰减状态递推，chunk 内 cube 求逆） |

核心矛盾：

1. **Cube↔Vector 跨核流水 + 在线 softmax 数值稳定** → 必须 CV 1:2（或 1:1）配对，靠 CrossCoreSet/WaitFlag 在 BMM1→softmax→BMM2 三阶段接力；softmax 的 row_max/row_sum 增量 rescale 决定中间 P 不能整段落 GM，须 tile 内 online 累积。
2. **S1/S2/D 三轴 tile + UB/L1/L0C/L2 多级 buffer 预算** → BMM1 输出 (S1×S2)、softmax tmp (S1×S2)、BMM2 输出 (S1×Dv) 三者争 UB；Dv>128/256 时 BMM2 输出溢 UB 走 GM workspace。host 按对齐档（64/128/256/512/576）编进 TilingKey 编译期特化。
3. **量化/稀疏/PA/MLA/GQA 组合爆炸** → TilingKey 空间巨大（IFA/QFA 6+ 域、PFA 8+ flag），host 按 shape/dtype/attr/quantMode/sparseMode/layout 选模板与 tile；decode(S1=1) 与 prefill(S1>1) 分流是注意力推理算子的第一道大闸。

## A2A3 base pipeline 结构（arch22，flash_attention_score / prompt_flash_attention）

### 核型：MIX_AIC_1_2（Cube:Vector=1:2）

`KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2)`（flash_attention_score.cpp:379 / prompt_flash_attention arch22.h:204）。一个 cube 核配两个 vector 核：cube 发 BMM，vec 做 softmax/broadcast/copyout。小 batch（BN2 不足）时 incre_flash_attention 退到 C1_V1（1:1）用满 vec 核（check.cpp:1261 `B*N_kv*2<=aivNum`）。

### 三阶段跨核流水（CV 顺序 / Preload N-Buffer）

**CVDIFF 高阶 API 顺序模板**（prompt_flash_attention 主路径，arch22.h:268-351）：
```
Cube: mm.IterateAll(bmm1) → Fixpipe → GM/UB 交接
CrossCoreSetFlag(MTE3→V) / vec WaitFlag
Vec : softmax(FlashSoftmaxV2 在线 max/sum/rescale)
CrossCoreSetFlag(V→MTE3) / cube WaitFlag
Cube: mm.IterateAll(bmm2) → Fixpipe
Vec : CopyOut
```
靠 `SetFlag/WaitFlag<HardEvent::MTE2_V/MTE3_V>` 与 GM pingpong DB（mm1ResGmDb，x910.h:466）隐藏 cube 写 GM 与 vec 读 GM 延迟。

**Cube-view Preload N-Buffer 模板**（incre_flash_attention CUBE_VIEW_MM，preload.h:85）：内层连续算 PRE_LOAD_NUM=4 个 loop 的 Q preprocess(V0)→mm1(C1)→vec1 softmax(V1)→mm2(C2)→vec2 copyout(V2)，每阶段 CrossCore flag（V0_C1/C1_V1/V1_C2/C2_V2 四组）同步，cube 视角把 1 次 mm 结果切 2 份给 2 个 vec。命中条件 headDim==128 / nNumOfQInOneGroup≤16 / B*N_kv*s2Loop>128（check.cpp:1050-1110）。

### 模板分轴族（flash_attention_score general.cpp，prio 90<94<95<96<97<98）

| 模板 | 切分轴 | 准入条件（IsCapable） | kernel 类 |
|---|---|---|---|
| EmptyTensor | — | KernelTypeKey=1（空输入） | empty_tensor.h（写 -inf/0/0） |
| VarLen (TND) | actual_seq | inputLayout=='TND' | flash_attention_var_len_score(_sab).h |
| SameAB | S1 | FP32 排除；(D%16≠0‖D==96)&S2≥512；或 128<D<196&S2>1024；或 D==64&S2 非对齐 | s1s2_bn2gs1_sab.h |
| S1S2 | S1+S2 | D≠d2Size 或 S2>1024 | s1s2_bn2gs1.h |
| S1 | S1 | S2≤1024 且 (S2>128 或 N2*G*S1*S2 超 L1) | s1_bn2gs1.h |
| B | B（核间） | 兜底，alignedS2≤128 | bn2gs1s2_b.h |

A2A3 base CV 基本块 128×1024(Cube) / 8×1024(Vec)，NRatio 默认 8 可降到 4/5/6（general.cpp:2645-2666）。

### KV L1Reuse（A2A3 独有）

S1 模板 `enableL1Reuse`：Bmm2 右矩阵 (S2×D) 常驻 L1 跨多个 S1 query 块复用，省 GM↔L1 反复搬。准入：S2∈[512,1024] 且 S1≤3840 且 D==64 非 sparse（general.cpp:2645-2666）；与 Bmm2Source=L1 互斥。

## A5 base pipeline 结构（arch35 / arch38，Regbase + Blaze Block/Kernel）

### 目录结构
```
op_kernel/arch35/{fia_arch35_noquant, fia_arch35_fullquant, fia_arch35_antiquant,
                  fia_arch35_empty, fa_tiling_info_parser}.h   # 推理 FA
op_kernel/arch38/{prompt_flash_attention_entry_regbase.h, prompt_flash_attention_tiling_arch38.cpp}  # PFA A5
op_kernel/quant_flash_attn.cpp + arch35/{block_cube_mxfp8.h, kernel_mxfp8.h}  # QFA MX-FP8
attention/common/op_kernel/arch35/{FABlockCube, FABlockVec, FiaBlockVecFlashDecode, ...}  # 公共 Blaze block（兄弟仓）
```

### 核型：MIX_AIC_1_2（A5 同样 1C2V）+ Cube/Vec 编译期分流

A5 entry 内 `#ifdef __DAV_C310_CUBE__`（quant_flash_attn.cpp:92-96）/ `g_coreType==AIC`（fia_arch35_noquant.h:108）二分：cube 编译单元实例化真 CubeBlock + VecDummy，AIV 单元实例化 CubeDummy + 真 VecBlock。两类核同核组配对，靠 CrossCore mode-2/mode-4 flag 接力。

### Blaze Block/Kernel 解耦（A5 单模板全 shape）

A5 FA 不做 A2A3 那种 5 模板拆分，只设计一套模板靠 basic block 静态化（FA算子设计介绍.md:162-164）。`FlashAttentionScoreKernelInferRegbaseV2<FABlockCube, FABlockVecInfer>`（prompt_flash_attention arch38 entry_regbase.h:76-100）：
- `FABlockCube`：CopyIn Q/K → mm.IterateBmm1 → Fixpipe → CrossCore CC_BMM1
- `FABlockVec`：在线 softmax（ProcessVec1VfDn / FlashUpdateNew/Last）→ 写 P 回 L1（DataCopy）→ CrossCore CC_L1P → 等 BMM2 → rescale + CopyOut
- 多级 buffer：UB_MM1/2_RES=2、L1_P=3、L1_KV=4、L0C=4（flash_attn cube_dn.h:87-99）

### A5 常量化档位（PFA arch38）

D / SInner / SOuter 按对齐值编进 TilingKey 高位（1e12 / 1e13 / 1e14 / 1e15）编译期生成特化 kernel（arch38 tiling.cpp:2850-2902 UpdateTilingKeyDSizeConst/SInnerConst/SOuterConst）。DN fast path：`AlignUp(d,64)==128 && !enableIFA && !enableMask` → +4e7（arch38:2339）。

### A5 DN vs ND（编译期）

DN（Direct Normal）：BMM1 用 `MatmulK<KV,Q>`（K 在左、Q 在右），decode 单 query 省转置。准入：`!hasAttenMask && (config==0‖config==2)`（flash_attn.cpp:94-101）。有 mask 或 config∈{1,3,4} 走 ND 标准 Q@K^T。

### A5 basic block（flash_attention_score basic.cpp:81 / fused_infer tiling_impl.cpp:344-379）

```
HIFLOAT8 无 mask/pse/drop/rope → S1=128, S2=512
D==64 且 Dv==64 且无 mask/pse/drop → DN 优化 S1=128, S2=256
D>256 → FP32:S1=64 / 其他:S1=128, S2=128
兜底 → S1=128, S2=128
vHeadDim>128 → softmaxSOuter=32（大 head 缩小 Q 块省 UB）
SmallHeadOptimization → sOuter=32/sInner=256（小 head 增大 K 块提 Cube 利用率）
```

## FlashDecode（decode S2 切核 + 跨核 lse 归并）

decode（S1==1）小 batch 时 BN2 不足核数，把单 head 的 KV（S2）维切成多核并行：每核算 partial O + lse(max+sum) 写 GM workspace（accumOutGm/lseMaxFdGm/lseSumFdGm），SyncAll 后 FlashDecodeCompute→CombineSplitKVRes 用 softmax max/sum 数值稳定合并（fia_block_vec_flashdecode.h:41 SinkMax/SinkExpSumUpdate/ReduceFinalRes）。

准入（fused_infer tiling_impl.cpp:814-845 CheckFlashDecode / incre check.cpp:988）：
```
decode(s1==1) + 无 perblock-quant
noquant 需 maxActualseq>=256; antiquant 需 maxActualseq>=sInnerFactor*2 且无 sysPrefix
BN loop < 0.4*aicNum 且 (G==1 或 maxActualseq>=2048)   # 0.4 / 2048 经验值
PA+910B+非MLA+maxActualseq<=1024 → false（短序列 PA 走普通路径更优）
```
SplitS2 按 kvSplitPart=aicNum/loopTimes，收缩到每核 ≥kvSplitLimit 基本块（SplitS2:847-859）。

## 在线 softmax 数值稳定（attention 全类的正确性前提）

每 S2 tile 内增量维护 row_max / row_sum，新 tile 进来先 `new_max=max(old_max,cur_max)`，再 `rescale=exp(old_max-new_max)` 把历史 O 与 sum 同步缩放，最后累加新贡献（FlashUpdateNew / FlashUpdateLast）。这是 attention 区别于纯 GEMM 的核心：中间 P 矩阵不整段物化，靠 tile 内 online 累积降内存（M×S2 → M×1）。

`attention_update` / `ring_attention_update` 是此机制的跨 SP/ring 推广：把多个域已算好的局部 (lse, go) 加权归并（公式 doc:29-43）：lse_m=lse_max+log(Σ exp(lse_i-lse_max))，O=Σ go_i·exp(lse_i-lse_m)。保护点：lse 含 +Inf（全掩码行）须先替换 -Inf 再 reduce_max（decode_update.h:325 ProcessLseInfReplacement / regbase ComputeMaxVF:211 Compares EQ POS_INF→Select -Inf），否则 max=Inf→exp(-Inf)=0→O 全零。

## TilingData 结构（典型 flash_attention_score / prompt_flash_attention）

```
FATilingData:
  matmulTiling    # bmm1/bmm2 的 baseM/baseN/baseK（A2A3 static 或 A5 basic block）
  s1Params/s2Params/dParams/dvParams   # 各轴 tile / loop / 尾块
  softmaxParams   # scaleValue/keepProb/sparseMode/preTokens/nextTokens
  layoutParams    # inputLayout(BNSD/BSND/TND/BSH) / kvLayout(CONT/PA_BBH/PA_BNBD/PA_NZ)
  antiquantParams # KV antiquant scale/offset/mode（IFA/QFA/PFA 量化分支）
  fdParams        # FlashDecode: splitKVNum/kvSplitLimit/FDMetadata 偏移（仅 FD 启用）
```
变体扩字段：PFA 加 `MmPolicy/IBSHARE_NORM/enableMatmulNorm/MSD`；IFA/QFA 加 `quantMode/sOuterFactor/sInnerFactor`；MLA 加 `ropeSplit512/d576` 私有 tiling 结构。

## 硬件规格参考（已 trace ini）

| SoC | ai_core_cnt | L1 | UB | L0A/L0B | L0C | L2 | AIC:AIV |
|---|---|---|---|---|---|---|---|
| Ascend910B1（A2A3） | 24 | 512KB | 192KB | 64KB | 128KB(131072) | 168-201MB | 1:2（48 vec） |
| Ascend910_9362（A3） | 20 | 512KB | 192KB | — | — | — | 1:2 |
| Ascend310P（arch20/200） | 24 | 512KB | 192KB | — | — | — | 单核 C+V 一体（aicNum==aivNum） |
| Ascend950DT_950x（A5） | 8 AIC | 512KB | 248KB(253952) | 64KB | 256KB(262144) | 32MB | 1:2（16 AIV） |
| Ascend950PR_9599（A5） | 36 | 512KB | 248KB | — | — | — | 1:2 |

注：A5 L0C 比 A2A3 翻倍（128KB→256KB），UB 略增（192→248KB），使 Dv>128 的 BMM2 输出与 FP32-state 累加路径成立（chunk_gated_delta_rule FP32-state 仅 A5：910B L0C 128KB 装 FP32 C 不够，tiling.cpp:360-363 拒绝）。A5 AIC 数骤减（24→8）使 decode/小 batch 切核策略与 A2A3 显著不同（FlashDecode 阈值、SplitK 触发）。

## L0/L1/UB buffer 约定

### UB（A2A3 192KB / A5 248KB）
- BMM1 结果（S1×S2 tile）+ softmax tmp（row_max/row_sum/P tile）+ BMM2 结果（S1×Dv tile）三者争用
- Dv>128/256 时 BMM2 输出溢 UB → 走 GM workspace（flash_attention_score basic.cpp:212-219；QFA bmm2Write2Ub by GetC2Position）
- 非对齐尾长必须 DataCopyPad 补齐 32B（AC-008 / AC-009），否则 EZ9999 UB 地址未对齐

### L1（512KB）
- A2A3 `enableL1Reuse`：Bmm2 右矩阵 S2×D 常驻 L1（prompt_flash_attention IBSHARE_NORM / flash_attention_score KV-L1Reuse）
- A5 L1_P=3×(mBase×s2Base)、L1_KV=4 buffer、Q L1=2 buffer（flash_attn cube_dn.h:87-99）；s2Base==256 时 L1KV_IS_SINGLE 单 buffer 省 L1（cube_nd.h:98）

### L0C（A2A3 128KB / A5 256KB）
- A5 FA 多用 4×64KB 恰满 L0C（flash_attn cube_dn.h:61-68）
- QFA L0CBuffSel：M×S2×4B≤L0C/4 且 M×Dv×4B≤L0C/4 → 单缓冲占 1/4，否则 1/2（block_cube_mxfp8.h:79-80,236-241）

## 调用通路覆盖

attention 类算子覆盖全部 5 条通路：PyTorch binding（torch_npu.npu_fused_infer_attention / npu_prompt_flash_attention 等）、aclnn eager（aclnnFusedInferAttentionScore / aclnnPromptFlashAttention / aclnnFlashAttentionScore 等）、aclnn graph、GE graph、build.sh --run_example eager/graph。IFA/PFA/FAS 有 V1..V5 多版 aclnn（IFA doc V5、PFA/FAS 同目录多份 aclnn md），V2-V4 逐版加 sparseMode/windowSize/softmaxLse/sysPrefix/MLA/ROPE attr。

## A2A3 vs A5 base 差异

| | A2A3（arch22） | A5（arch35/arch38） |
|---|---|---|
| 范式 | Membase（TQue/TBuf + 高阶 API Matmul<>） | Regbase + Blaze Block/Kernel 解耦 |
| 模板拆分 | 5+ 模板（VarLen/SameAB/S1S2/S1/B）按 shape 准入 | 单模板全 shape，靠 basic block 静态化 + D/SInner/SOuter 编进 TilingKey 高位编译期特化 |
| CV 配比 | MIX_AIC_1_2，小 batch 退 C1_V1 | MIX_AIC_1_2（同 1:2） |
| 跨核同步 | SetFlag/WaitFlag<HardEvent::MTE2_V/MTE3_V> + GM pingpong DB | CrossCore mode-2/mode-4 flag（per-AICore AIC↔AIV 作用域）+ L1 P 直写 |
| basic block | 128×1024(C)/8×1024(V)，NRatio 8 可降 | 128×128 / 128×256 / 128×512 按 D/dv 分档 |
| FD reduce | SyncAll + workspace lse 合并 | 同（FiaBlockVecFlashDecode，AICPU 生成 FDMetadata） |
| L1Reuse | Bmm2 右矩阵常驻 L1（KV-L1Reuse / IBSHARE_NORM） | L1 KV 多 buffer（4）+ P 写回 L1 |
| L0C | 128KB（FP32 C 路径受限于 chunk_gdr 等少数算子） | 256KB（FP32-state / FP32 vInner 路径成立） |
| decode 路径 | incre_flash_attention 独立算子 | fused_infer_attention_score 统一（decode/prefill 同入口，host tiling 分流） |

迁移要点：A2A3→A5 模板拆分可收敛为单模板 + 常量化档位；A2A3 的 GM pingpong DB 可被 CrossCore mode-2 + L1 P 直写替代；decode 与 prefill 在 A5 倾向合并到同一算子（IFA）由 host tiling 按 s1==1 分流。量化（MX-FP8/FP4/E8M0）A5 走 cube 原生 MatmulFullMX 省去 A2A3 的 vector 预反量化整轮 GM 往返。

## 相关
- [分支总表](branches.md)
- 优化技巧汇总 / 负优化专篇 / 分核详解（待补）
