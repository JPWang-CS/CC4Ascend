# PosEmbedding 类 TilingKey 分支总表

跨 8 算子的 TilingKey / dispatch 模板 / 选择条件 / trace。按算子分组。

trace 真源：`ops-transformer_AI/posembedding/${op}/op_host/op_tiling/` 设 key，`op_kernel/*.cpp` 读 key。

约定：
- `key 设：file:line` 指 host tiling 调 `SetTilingKey(...)` / `GetTilingKey` / `GET_TPL_TILING_KEY(...)`
- `key 读：file:line` 指 kernel 入口 `TILING_KEY_IS(...)` 或 `ASCENDC_TPL_SEL`
- "未 trace" = trace JSON 明确标 untraced 的项
- priority 数字小者优先（tiling_templates_registry.h:438 注释，本类全部算子一致）

---

## apply_rotary_pos_emb（half 模式 RoPE 原地更新 query/key）

### A2A3（arch22，单点决策 tiling.cpp:Compute:383）

| 分支 | TilingKey | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| SMALL（单核 1 batch） | 1 | arch22 且 `preCoreBatch==1 && speUb<=totalUbSize(192KB)`。preCoreBatch=CeilDiv(B*S,48)。即 B*S≤48 单 batch 装得下（tiling.cpp:439-445） | `ARPESmall<T1,T2>`（apply_rotary_pos_emb_small.h），bufferNum=1 无 double buffer | 设 tiling.cpp:440 → SetTilingData:477/:523；读 apply_rotary_pos_emb.cpp:36 |
| AB（多 mte2 聚合一次 mte3） | 3 | arch22，preCoreBatch>1，`shengMte>0 && !isCast(非 BF16)`。UB 有剩余装下 >0 个额外 batch（:342-346）。仅 FP16/FP32 | `ARPEComputeAB`（apply_rotary_pos_emb_compute_ab.h），qInQueue/cosInQueue/sinInQueue bufferNumdb=2，qOutQueue=1 | 设 tiling.cpp:345 → :523；读 kernel.cpp:40（`#if ORIG_DTYPE_QUERY != DT_BF16` BF16 不进） |
| AB_CAST（搬入搬出一一对应；BF16 强制） | 4 | arch22，preCoreBatch>1，`shengMte==0 \|\| isCast`。BF16 必走（shengMte 强制 0，:337） | `ARPEComputeABCast`（apply_rotary_pos_emb_compute_ab_cast.h），bufferNumdb=2 + BF16 cast 辅助 TBuf cosC/sinC（ab_cast.h:87-88） | 设 tiling.cpp:343 → :523；读 kernel.cpp:44 / BF16 :56 |

### A5（arch35，4 IsCapable + prio，prio 大者优先匹配）

| 分支 | TilingKey | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| AB（prio 10000 兜底） | 20030 | arch35 且 layout∈{BSND & cosb_==b_, SBND & cosb_==b_, SBND & cosb_==1, TND & cosb_==1}（ab_arch35.cpp:142-156）。即 cos 无 B 轴广播或 TND | `ApplyRotaryPosEmbAB`（arch35/apply_rotary_pos_emb_ab.h），TQue bufferNum=1 全部 + DB_FLAG=2（InitBuffer 第三参） | 设 ab_arch35.cpp:158 prio=10000 → PostTiling:95；读 apply_rotary_pos_emb_apt.cpp:35 |
| ABA_AND_BA（prio 20000） | 20010 / 20011 | arch35 且 layout==BNSD。cosb_!=1→20010（ABA 非广播）；cosb_==1→20011（BA，B 广播）（aba_and_ba_arch35.cpp:248） | `ApplyRotaryPosEmbABAAndBA<T,IsBBoardcast>`（aba_and_ba.h），DOUBLE_BUFFER=2，IsBBoardcast=true 时 cos/sin 只分 ubFactorS_ | 设 aba_and_ba_arch35.cpp:271 prio=20000 → GetTilingKey:248；读 _apt.cpp:48（20010）/ :54（20011） |
| BAB（prio 30000） | 20020 | arch35 且 layout==BSND 且 cosb_==1（1S1D 广播，cos 在 B 轴为 1 需 B 广播）（bab_arch35.cpp:47-57） | `ApplyRotaryPosEmbBAB`（bab.h），TQue bufferNum=2 全 double buffer | 设 bab_arch35.cpp:246 prio=30000 → PostTiling:204；读 _apt.cpp:42 |

注：Membase prio=40000 注册但 arch35 时 `GetShapeAttrsInfo:426 IsRegbaseSocVersion==true` 才填 layout/bnsd，arch22 时 b_ 未初始化故 Membase 不可用，实际 arch22 只走 prio=40000。

---

## inplace_partial_rotary_mul（interleave 模式单路 RoPE，partial slice）

### A2A3（arch22，isSpecial 快路径 / DoTilingRegular fallback）

| 分支 | TilingKey | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| ABA special（小 D≤64） | 1（不广播）/ 2（广播） | `isSpecial_(cos.dim1==1 && cos.dim2==1 && (x.dim1==1\|\|x.dim2==1)) && D<=REPEAT_FP32(64)`。CheckInput:434 r1dim1==dim1_→key 1，r1dim1!=dim1_→key 2 | `InplacePartialRotaryMulABA<T,isBrc>`（.h），TQue depth=2，brc 且 headDim≤64 用 BinaryRepeatParams(src1RepStride=0) 单条 Mul | 设 def.cpp:53 → kernel inplace_partial_rotary_mul.cpp:47-52 |
| SplitS（regular，S 轴分核） | 2000/2010/2020（FP16/BF16/FP32 +dtype 偏移） | CalTilingData 失败（D>64 或非 special）→ DoTilingRegular fallback。BASE_KEY(2000)+dtype（tiling.cpp:845-868） | `RotateInterleavedN::InterleavedSplitS<T>`，BUFFER_NUM=1 | 设 tiling.cpp:508 TilingSplitS；读 kernel cpp:60-71 |
| SplitBS（B 轴 UB 二级切） | 2100/2110/2120（+100） | TilingSplitS 内 `bufferSize<totalSeq1Size` 降级 TilingSplitB（:504/547-551） | `InterleavedSplitBS<T>` | 读 kernel cpp:80-91 |
| SplitBSN（N 轴 UB 三级切） | 2200/2210/2220（+200） | TilingSplitB 内 `bufferSize<totalBatch1Size` 再降级 TilingSplitN（:472/490-493） | `InterleavedSplitBSN<T>` | 读 kernel cpp:100-111 |
| SplitSPad（D 未对齐） | 2001/2011/2021（+1） | `isAlign_==false(D%ALIGN!=0)` → TilingSplitS:531 tilingKey+=1（PAD） | `InterleavedSplitSPad<T>` | 设 tiling.cpp:529-532；读 cpp:120-131 |
| mixed-precision 各 split | 2030/2040/2130/2140/2230/2240（+30 BF16/+40 FP16） | `isMixedPrecision_(x=FP16/BF16 + cos/sin=FP32)` → DoTilingMixedPrecision（:827-843） | `InterleavedSplit*Mixed<T>` | 读 kernel cpp:72-79/92-99/112-119 |
| NoOp | 1（A2A3） | sliceStart==sliceEnd（headDim_==0，tiling.cpp:809） | 无计算 kernel 早退 cpp:44 | 设 tiling.cpp:809-819 |

### A5（arch35，dispatcher membase_tiling_class.cpp:62-73，prio 大者优先）

| 分支 | TilingKey | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| AAndB（prio 最高） | 20040（A 全等 NO_BROADCAST）/ 20041（B 全广播 BROADCAST_BSN） | layout==NO_BROADCAST（dy 前3维==cos）或 BROADCAST_BSN（cos 前3维全 1，111D）（a_and_b.cpp:37）。MergeDim 把 B*S*N 合并 | `RotaryPositionEmbeddingAAndB<T,isBrc>`，DOUBLE_BUFFER（NO_BROADCAST depth 2 cos/sin，BROADCAST cos/sin depth 1） | 设 dispatcher:64 → tiling_a_and_b.cpp:207-221；读 apt.cpp:94-109 |
| AB（SBND） | 20030 | layout==SBND（x.S==cos.S, cos.dim2==1，BS1D/S11D/SB1D）（tiling_ab.cpp:181-190） | `RotaryPositionEmbeddingAB<T>`，DB_FLAG=2，bs≤core/2 时启用 N 轴二级分核 | 设 dispatcher:67 → tiling_ab.cpp:168-179；读 apt.cpp:86-93 |
| ABAAndBA（BNSD） | 20010（ABA cosb!=1）/ 20011（BA cosb==1） | layout==BNSD（cos 是 11SD/B1SD）（tiling_aba_and_ba.cpp:229-240） | `RotaryPositionEmbeddingABAAndBA<T,isBrc=cosb==1>` | 设 dispatcher:70 → :229 GetTilingKey；读 apt.cpp:62-77 |
| BAB（BSND cosb==1） | 20020 | layout==BSND && cosb_==1（1S1D 广播，最常见推理路径）（tiling.h:469） | `RotaryPositionEmbeddingBAB<T>`，bufferNum=2 | 设 dispatcher:73 → tiling_bab.cpp:201-212；读 apt.cpp:78-85 |
| mixed 各 layout | 20110-20241（百位 1=BF16/2=FP16 区分） | x=FP16/BF16 + cos/sin=FP32。每 layout 类 GetTilingKey 内按 xDtype/cosDtype 选 mixed key | `RotaryPositionEmbedding*Mixed<T>` | 读 apt.cpp:111-209 |
| NoOp | 20040 | sliceLength_==0（tiling.h:284-301） | 无计算 kernel 早退 apt.cpp:56-61 | 设 tiling.h:284 |

---

## inplace_partial_rotary_mul_grad（interleave 模式 RoPE 反向 inplace）

仅 A5 / arch35 实现（def.cpp 仅注册 ascend950，opFile=_apt）。priority 升序：ABAAndBA(10000) > BAB(20000) > AB(25000) > AAndB(40000)。

| 分支 | TilingKey | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| ABAAndBA（BNSD） | 201（ABA IsBroadCast=false）/ 202（BA IsBroadCast=true） | layout==BNSD（含 11SD/B1SD/BSND-NO_BROADCAST 之外的 BNSD 变体）。cosb_!=1→201；cosb_==1→202（tiling_aba_and_ba.cpp:33-40,260-264） | `InplacePartialRotaryMulGradABAAndBA<DY,COS,IsBroadCast>`（aba_and_ba.h），DOUBLE_BUFFER，BA 时 cos/sin CopyIn 一次跨 B 复用（:261-270） | 设 PostTiling:260-264；读 _apt.cpp:46-51(201)/52-57(202) |
| BAB（BSND cosb==1） | 203 | layout==BSND 且 cosb_==1（1S1D）（tiling_bab.cpp:32-39）。GetShapeAttrsInfo b=dim0 s=dim1 n=dim2 | `InplacePartialRotaryMulGradBAB<DY,COS>`（bab.h），TQue depth 2 全 buffer，N 维 UB 分轮（ubLoopNumN/ubTailFactorN） | 设 PostTiling:197；读 _apt.cpp:58-63 |
| AB（SBND） | 204 | layout==SBND（cosShape2==1 && xShape0==cosShape0 && (cosShape1==1\|\|==xShape1)）（tiling_ab.cpp:33-39） | `InplacePartialRotaryMulGradAB<DY,COS>`（ab.h），DB_FLAG=2 + CONST_TWO=2 显式四缓冲，唯一用 RegbaseTilingDataAb | 设 PostTiling:168；读 _apt.cpp:64-69 |
| A（NO_BROADCAST） | 205 | layout==NO_BROADCAST（dy 前3维==cos，BSND 全等）。MergeDim 把 B*N*S 合并（a_and_b.cpp:73-77） | `InplacePartialRotaryMulGradAAndB<DY,COS,false>`，Compute 走 BatchInterleaveModeGradVF（B 当 S 维） | 设 tiling_a_and_b.cpp:33-42 → MergeDim:70-82 → PostTiling:187-188；读 _apt.cpp:70-75 |
| B（BROADCAST_BSN） | 206 | layout==BROADCAST_BSN（cos 前3维全 1，111D）。MergeDim cosb_=1（:78-79） | `InplacePartialRotaryMulGradAAndB<DY,COS,true>`，cos/sin CopyIn(0,1) 一次跨所有 B 复用，depth 1 单 buffer | 设 PostTiling:189-191；读 _apt.cpp:76-81 |
| EMPTY（无计算） | 403 | sliceLength_==0（partial_slice=[s,s]）。任一模板 DoOpTiling 首 if sliceLength_==0 设 usedCoreNum_=1 提前 return（regbase_tiling.h:75 TILING_KEY_EMPTY=403） | 无 kernel 类直接 return | 设 各模板 PostTiling；读 _apt.cpp:44-45 |

注：build 用 9 种 (dy,cos) dtype 组合 binary config（config/ascend950/inplace_partial_rotary_mul_grad_binary.json:1-464）选 DTYPE_DY/DTYPE_COS 编译期宏注入（_apt.cpp:38），dtype 不进 TilingKey 而进编译期模板实参。

---

## kv_rms_norm_rope_cache（KV-cache 写回：RMSNorm + RoPE 双路 + scatter）

### A2A3（arch22，DS templates priority 1000-5011，ds_tiling.cpp:390）

| 分支 | TilingKey | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| v1 非PA 非量化 | 1000（+1 MTP） | `!isRegbase_ && methodMode==0 && !isPagedAttention_ && !IsB1SD && quantMode==0 && !isMTP_`（ds_tiling.cpp:369） | `KvRmsNormRopeCacheB16MTP<false,DTYPE_KV>`（b16_mtp.h） | 设 ds_tiling.cpp:390 priority 1000；读 cpp:53-58 |
| v2 非PA 量化 | 1010/1011（+MTP） | `!isRegbase_ && methodMode==1 && !isPagedAttention_ && quantMode>0`（ds_tiling.cpp:348）。v1 非PA 量化在 :217 被拒 | `KvRmsNormRopeCacheB16MTPQUANT<false,DTYPE_KV,DTYPE_K_CACHE,DTYPE_CKV_CACHE>`（b16_mtp_quant.h） | 设 ds_tiling.cpp:348-349；读 cpp:65-71 |
| PA / PA_BNSD 非量化 | 2000/2001（+MTP） | `isPagedAttention_(cache_mode in {PA,PA_BNSD}) && !IsB1SD && quantMode==0`（ds_tiling.cpp:336,344） | `KvRmsNormRopeCacheB16MTP<true>`（b16_mtp.h PA=true） | 读 cpp:79-84 |
| B1SD | 3000/3001/3010 | `IsB1SD: batchSize>coreNum*4 \|\| (seqLen>1 && kv.S==cos.S)`（base_tiling.cpp:68-80） | `KernelKvRmsNormRopeCacheB16B1SD`（b16_b1sd.h）/ `B16BNSDQUANT`（b16_pa_bnsd_quant.h） | 读 cpp:91-102（B1SD）/ 130-136（B1SD_NORM_QUANT） |
| PA_BLK_NZ / PA_NZ | 4000/4001/4010/4011 | `currentCacheMode_==PA_BLK_NZ \|\| PA_NZ`（ds_tiling.cpp:271,281） | `KernelKvRmsNormRopeCacheB16PABLKNZ`（b16_pa_blk_nz.h）/ `B16PA`（b16_pa.h PA_NZ_NO_QUANT） | 读 cpp:103-108（PA_BLK_NZ）/ 144-149（PA_NZ） |
| PA_BLK_BNSD / PA+quant | 5000/5001/5010/5011 | PA_BLK_BNSD（ds_tiling.cpp:261）或 PA+quant（:255-258→5011）或 PA+isOutputKv（:293-297→5001） | `B16PA<PA_BLK_BNSD_NO_QUANT/PA_BNSD_NO_QUANT>` / `B16PABLKBNSDQUANT` / `B16BNSDQUANT` | 读 cpp:116-129 / 150-161 |

注：scatterType 模板参数 PA_NZ_NO_QUANT=1/PA_BLK_BNSD_NO_QUANT=2/PA_BNSD_NO_QUANT=3（b16_pa.h:21-23,695-699）。cacheMode/quantMode/MTP/B1SD/methodMode 五维正交，量化判定看 cache 自身 dtype 非 scale 存在性（full_load_tiling.cpp:74-84）。

### A5（arch35，priority FullLoad 2000 < Recompute 3000）

| 分支 | TilingKey | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| FullLoad（整载 D） | 10000（FULL_LOAD_BASE_TILING_KEY） | `isRegbase_(NpuArch==3510) && FullLoad DoOpTiling 算出 ubFactor>0`（full_load_tiling.cpp:373-379）。D(dv+dk) 可整载 UB，一行一次 ReduceSum | `KvRmsNormRopeCacheRegbaseFullLoad<T_KV,T_K_CACHE,T_V_CACHE>`（arch35/..._full_load.h），InitBuffer 双缓冲 BUFFER_COUNT_DOUBLE=2 | 设 full_load_tiling.cpp:391；读 apt.cpp:34-41 |
| Recompute（D 过大 R 轴切片重算） | 20000（NON_FULL_LOAD_BASE_TILING_KEY） | `isRegbase_ && FullLoad 失败(ubFactor<=0) 回退`（recompute_tiling.cpp:349-353）。二分折叠归约（FoldBlockVF） | `KvRmsNormRopeCacheRegbaseRecompute<T_KV,T_K_CACHE,T_V_CACHE>`（arch35/..._recompute.h），12*DOUBLE_BUFFER 份 UB | 设 recompute_tiling.cpp:382；读 apt.cpp:42-49 |

注：A2A3 DS IsCapable=!isRegbase_，arch5 跳过 DS 走 FullLoad/Recompute。量化 dtype（int8/hifloat8/fp8）由 T_K_CACHE/T_V_CACHE 模板参数 + `if constexpr IsSameType` 编译期分流（recompute.h:1159-1182 RmsNorm 5 子函数），不进 TilingKey。

---

## qkv_rms_norm_rope_cache_with_k_scale（QKV-RMSNorm-RoPE-Quant-Cache 全融合，仅 A5）

唯一 tiling 模板（IsCapable 恒 true，base_tiling.cpp:1117-1120），priority 1000（base_tiling.cpp:1185-1186）。无 runtime shape-driven 分核切换，HEAD_DIM/QKV_LAYOUT/Q_OUT_LAYOUT 三维编译期模板参数（ASCENDC_TPL）。

| 维度 | TilingKey 字段 | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| HEAD_DIM | 恒 128（QKV_RMS_NORM_ROPE_CACHE_WITH_K_SCALE_TPL_HEAD_DIM_D128） | headDim==128（其他值 tiling 拒绝，base_tiling.cpp:168-171） | 模板参数实例化，无运行时分支 | 设 tiling_key.h:19-21,33-34；读 apt.cpp:24-31 |
| QKV_LAYOUT | NTD(0) / TND(1) | attr layout_qkv（默认 TND）；禁止 (NTD && layout_q_out=TND)（base_tiling.cpp:157-160） | `if constexpr(QKV_IS_TND)` 切 stride（vec.h:146,189/260/353） | 设 base_tiling.cpp:901-924,1159 第2参数；读 apt.cpp:24 → vec.h:146 |
| Q_OUT_LAYOUT | NTD(0) / TND(1) | attr layout_q_out（默认 NTD） | `if constexpr(Q_OUT_IS_TND)` 切 stride + 选 DynamicQuant VF impl（QDynamicQuantD128NtdVfImpl vs TndVfImpl, vf.h:246/286） | 设 base_tiling.cpp:926-949,1159 第3参数；读 apt.cpp:24 → vec.h:147,268/384/407/429/451 |

注：KERNEL_TYPE_MIX_AIC_1_2（1 AIC + 2 AIV，apt.cpp:37），V→C→V 三段跨核流水（rope UB→L1 给 AIC，AIC Fixpipe→UB 给 AIV 后处理）。tokenTile 搜索（SelectTokenTile base_tiling.cpp:545-573）从 min(MAX_TOKEN_TILE/2=8, 128/Nqk, 160/Nqkv, 80/Nv, cap=4) 起降，不产生 TilingKey 分支。coreTokenTile=CeilDiv(totalTokens, aicNum) 按 aicNum 个 cube 均分 token。

---

## rope_with_sin_cos_cache（RoPE + cos/sin cache 形式）

纯 dtype 驱动 TilingKey（20/21/22），无 shape-driven TilingKey 分支。shape 驱动在 kernel 内部 loop_for_one_token 与 mrope/cacheMode/isNeox 语义分支。

| 分支 | TilingKey | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| BF16 | 20 | queryIn.dtype==DT_BF16（TilingKeyChose tiling.cpp:187-188） | `RopeWithSinCosCacheFP16<bfloat16_t>`（f_bf16.h），双重 buffer（原始 dtype TQue + FP32 TBuf），Cast NONE 输入升 FP32 / CAST_RINT 输出 | 设 tiling.cpp:187 → entry :31(arch22)/:30(A5)；读 f_bf16.h:25 |
| FP16 | 21 | DT_FLOAT16（:195-198） | `RopeWithSinCosCacheFP16<half>`，同 BF16 路径 | 设 tiling.cpp:195 → entry :40/:39；读 f_bf16.h:25 |
| FP32 | 22 | DT_FLOAT（:191-194） | `RopeWithSinCosCacheF32<float>`（fp32.h），全程 FP32 无 Cast | 设 tiling.cpp:191 → entry :49/:48；读 fp32.h:25 |

### kernel 内 shape/语义分支（非 TilingKey）

- **loop_for_one_token**：`numHeadsMax > numHeadsForUb`（tiling.cpp:276-281）。numHeadsForUb=(UB-rotaryDim*10*dtSize)/((rotaryDim*5+headSize*2)*dtSize)（neox）/ ((rotaryDim*6+headSize*2)*dtSize)（非 neox 多 temp1）。超 → Process ComputeAlongHeads（fp32.h:661）逐 token 逐 head 批。
- **arch35 简化**：GetCosSinCache（arch35/fp32.h:147-200）仅保留 cacheMode=0 + mrope_section3==0 的 3-section，删 cacheMode=1 交错与 4-section。PipeBarrier<PIPE_ALL> 替代 arch22 显式 SetFlag/WaitFlag。
- **is_neox_style==1**（NeoX/HALF）：DataCopy strided swap（fp32.h:308-313）；**==0**（GPT-J/INTERLEAVED）：GatherMask+Gather（:294-300/343-347）。
- **mrope_section%8!=0**：copyBuf0 中转 + Copy(V) 紧密搬（fp32.h:179-204）；**==0**：直接 DataCopyPad 快路径（:205-207）。

---

## rotary_position_embedding（RoPE，4 mode + RotateMatrix）

### A2A3（arch22，priority 数字小优先）

| 分支 | TilingKey | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| RotateHalf FP32（mode=0/2/3） | 1011/1021/1031/1041/1051/1061（1000+tilingMode*10+1） | `mode=0(half) OR 非interleave` 且 membase（IsRegbaseSocVersion=false）。tilingMode 1=BNSD/2=BSND/3=SBND/4=NO_BROADCAST/5=BND(S=1)/6=R_B1SD（rope_rotate_half_tiling.cpp:759 GetTilingKey，ChooseTilingMode:305） | `RotateHalf<float>`（rotate_half.h）继承 RotateHalfBase，DOUBLE_BUFFER | 设 rotary_position_embedding_tiling.cpp:69 priority 50000 → rope_rotate_half_tiling.cpp:774；读 cpp:67-90 |
| RotateHalf FP16/BF16 | 1012-1062 / 1013-1063（末位 2=FP16/3=BF16） | 同上 dtype 差异。BF16 在 NPU_ARCH 3003/3113 编译期排除（cpp:115） | `RotateHalfBf16<T,CmpT=float>`（rotate_half_bf16.h）提升到 fp32 算 | 读 cpp:91/116 |
| RotateHalf FullLoadXD（小 shape 加速） | 1111-1163（1100+tilingMode*10+dtype） | `axisR3==1(倒数第二维为1) AND socVersion==910B/910_93 AND cos/sin 广播轴对齐 AND formerCoreNum<=aivNum/2`（rope_rotate_half_tiling.cpp:498 CalcFullLoadXDTiling）。CalcRotateHalfTiling:545 优先级最高命中覆盖常规 key | `RotateHalfRopeFullLoadXd<OriT,CmpT>`（rotate_half_rope_fullLoad_xd.h），SINGLE_BUFFER + TBuf cosBufFp32/sinBufFp32 预广播 | 设 rope_rotate_half_tiling.cpp:494 → :402；读 cpp:49-65 |
| Interleaved（mode=1，非 310P） | 2000-2221（2000+dtype(0/10/20)+pad(0/1)+split(0/100/200)） | `mode=1(interleave) AND soc!=310P`（rope_interleaved_tiling.cpp:352）。TilingSplitS→TilingSplitB→TilingSplitN 三级 UB 切分回退（:202/:171/:148） | `InterleavedSplitS/BS/BSN(+Pad)`（rotate_interleaved_split_*.h），BUFFER_NUM=1，`#if __CCE_AICORE__==200(310P)` 整段编译期排除（cpp:144） | 设 priority 60000 → rope_interleaved_tiling.cpp:369；读 cpp:145-247 |
| RotateMatrix 矩阵化（AIC-C-220 ONLY） | 3011/3012/3013（3000+10+dtype） | `__CCE_AICORE__==220(910B/910_93) AND 提供 rotate 输入 AND x/cos/sin/rotate 全 4D AND rotate 2D 方阵`（rope_rotate_matrix_tiling.h:37）。强制 dbL0C=2/stepKa=4/stepKb=4/depthA1=2/depthB1=2（:473-479） | `RotateMatrixAll`（rotate_matrix.h）用 MatmulImpl，KERNEL_TYPE_MIX_AIC_1_2 + SYNC_AIV_TO_AIC/AIC_TO_AIV（:83-84） | 设 priority 49999 → rope_rotate_matrix_tiling.cpp:516；读 cpp:250 `#if __CCE_AICORE__==220` |

### A5（arch35，priority 升序遍历，IsCapable 用 IsRegbaseSocVersion gate）

| 分支 | TilingKey | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| ABA/BA（BNSD，priority 10000） | 20010（ABA cosB!=1）/ 20011（BA cosB==1） | IsRegbaseSocVersion AND layout==BNSD（cos:11SD=B1 / cos:B1SD=B2）（rope_regbase_tiling_aba_and_ba.cpp:227） | `RotaryPositionEmbeddingABAAndBA<T,IsBBoardcast>`（arch35/rotary_position_embedding_aba_and_ba.h），DOUBLE_BUFFER TQue，BatchHalfAlignVF/BatchInterleaveModeVF/BatchQuarterAlignVF/BatchDeepSeekInterleaveModeVF | 设 priority 10000 → DoOpTiling → SplitCore:70 + ComputeUbFactor:127；读 rotary_position_embedding_apt.cpp:38 |
| BAB（BSND cosB==1，priority 20000） | 20020 | IsRegbaseSocVersion AND layout==BSND AND cosB==1（rope_regbase_tiling_bab.cpp:49）。BSND(1S1D) | `RotaryPositionEmbeddingBAB<T>`（bab.h），bufferNum=2，HalfAlignVF/InterleaveModeVF/QuarterAlignVF/DeepSeekInterleaveModeVF | 设 priority 20000 → SplitUb:149 + SplitCore:103；读 _apt.cpp:50 |
| AB（SBND，priority 25000） | 20030 | IsRegbaseSocVersion AND layout==SBND（rope_regbase_tiling_ab.cpp:154）。qk:bsnd cos:bs1d / qk:sbnd cos:sb1d / qk:sbnd cos:s11d 三种 SBND 广播 | `RotaryPositionEmbeddingAB<T>`（ab.h），DB_FLAG=2，BS+N 双轴分核。用独立 RopeRegbaseABTilingData（tiling.h:162） | 设 priority 25000 → DoOpTiling:54；读 _apt.cpp:56 |
| A/B（NO_BROADCAST/BROADCAST_BSN，priority 40000） | 20040（A 全等）/ 20041（B 全广播 111D） | IsRegbaseSocVersion AND layout==NO_BROADCAST（全等）OR BROADCAST_BSN（cos 全 1，111D）（rope_regbase_tiling_a_and_b.cpp:72）。MergeDim:75 把 B*N*S 合并成 B 单轴 | `RotaryPositionEmbeddingAAndB<T,IsBoardCast>`（a_and_b.h），IsBoardCast 控制 cos/sin 是否广播（DB 单缓冲） | 设 priority 40000 → MergeDim:75 → SplitCore:88；读 _apt.cpp:62/68 |

注：regbase 全 4 路径 priority 10000-40000，membase（RotateHalf 50000 / Interleaved 60000）A5 上 IsCapable 全 false 自动回退。

---

## rotary_position_embedding_grad（RoPE 反向，4 mode，dx/dcos/dsin）

### A2A3（arch22，membase）

| 分支 | TilingKey | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| RotateHalfGrad（mode=HALF） | dtypeKey(0/1/2) + layoutKey(0/10/20) + shapeAlignKey(0/100) + needBackwardKey(0/1000) 加和 | `mode=HALF 且 非regbase`。dtypeKey FP16=0/FP32=1/BF16=2（:528-534）。layoutKey BSND=0/BNSD=10/SBND=20（RopeHalfGradSelectLayout:221-275）。shapeAlignKey D%64==0→0(align) 否则→100(pad)（MASK_NUM_FP32=64, :542-546）。needBackwardKey 有x→0 无x→1000（:547-551） | `RotateHalfGrad<T,LAYOUT,needBackward,cast,align>`（rotate_half_grad.h:23），BUFFER_NUM=1，IF_CAST/IF_ALIGN 模板参。FP32 cast=false 原位算 | 设 rope_half_grad_tiling.cpp:515-554 priority 60000；读 cpp:26-169 |
| RopeInterleavedGrad（mode=INTERLEAVE/QUARTER/DEEPSEEK） | BASE(20000) + dtypeKey(0/10/20) + sizeKey(0/100) + needBackwardKey(0/1000) 加和 | `mode=INTERLEAVE/QUARTER/DEEPSEEK 且 非regbase`。sizeKey UB 能装下整段 seqFront 的 bsnd→0(SMALL)，否则拆 numHeads/batchNumHeads→100(LARGE)（:188-192）。注意：A2A3 强制 mode∈{0,1}（rotary_position_embedding_grad_tiling.cpp:59-65），QUARTER/DEEPSEEK 仅 A5 | `RopeInterleavedGrad<T,LARGE,NEEDBACKWARD>`（rope_interleaved_grad_splits.h:21），BUFFER_NUM=2（rope_interleaved_grad_common.h:20） | 设 rope_interleaved_grad_tiling.cpp:414-457 priority 50000；读 cpp:170-230 |

### A5（arch35，regbase DxTilingKey 201-206，priority 升序）

TilingKey 由 GEN_REDUCE_TILING_KEY 组装：Reduce 框架 key（patternID/loopARCount）⊕ DxTilingKey（8bit）⊕ DcosFlag（1bit, 0 无x/1 有x）（rope_grad_regbase_tiling_base.cpp:641）。DxTilingKey 由各模板 PostTiling 写死（apt.cpp:27-35）。

| 分支 | DxTilingKey | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| ABAAndBA（BNSD，priority 10000） | 201（ABA IsBBoardcast=false）/ 202（BA true） | IsRegbaseSocVersion AND layout==BNSD（aba_and_ba.cpp:53-57）。cosb==1→BA else ABA（:220） | `RotaryPositionEmbeddingGrad::ABAAndBA<T,IsBBoardcast>` + ReduceSch 包裹（apt.cpp:54-65） | 设 rope_grad_regbase_tiling_aba_and_ba.cpp:220-222；读 apt.cpp:54-65 |
| BAB（BSND cosb==1，priority 20000） | 203 | IsRegbaseSocVersion AND layout==BSND AND cosb==1（bab.cpp:40-48） | `BAB<T>` + ReduceSch（apt.cpp:66-70） | 设 bab.cpp:186；读 apt.cpp:66-70 |
| AB（SBND，priority 25000） | 204 | IsRegbaseSocVersion AND layout==SBND（ab.cpp:133-142）。注释列 BSND+bs1d/SBND+sb1d/SBND+s11d 但代码只 return SBND（BSND+bs1d 走 BAB） | `AB<T>` + ReduceSch，独立 RopeGradRegbaseABParams（tiling_data.h:39-56）（apt.cpp:71-75） | 设 ab.cpp:115；读 apt.cpp:71-75 |
| AAndB（NO_BROADCAST/BROADCAST_BSN，priority 40000） | 205（A 全等 false）/ 206（B 全广播 true） | IsRegbaseSocVersion AND (layout==NO_BROADCAST \|\| BROADCAST_BSN)（a_and_b.cpp:56-61）。MergeDim:63-74 合并（apt.cpp:76-87） | `AAndB<T,IsBoardCast>` + ReduceSch。A 模板（无广播）DcosFlag=1 时跳过 ReduceSch 直接 ComputeADcosDsin 逐元素 Mul（apt.cpp:103-113） | 设 a_and_b.cpp:177-179；读 apt.cpp:76-87 |
| RopeGradRotaryX + ComputeADcosDsin/Reduce（追加） | DcosFlag=1 时追加 | 有 x 输入（算 dcos/dsin）。先全核 SyncAll 算 rotary(x)→workspace，再 reduce(grad⊙rotary(x))（apt.cpp:90-141） | `RopeGradRotaryX`（rotary_x.h）+ `ComputeADcosDsin`（A 模板）/ `ReduceSch`（其他）。deepseek_interleave 需第二块 workspace（apt.cpp:107-110/121-130） | 设 SetRotaryXTilingData base.cpp:663-690；读 apt.cpp:90-141 |

注：rotaryMode 驱动 dSplitCoef（HALF/DEEPSEEK=2, QUARTER=4, base.cpp:445-451）→dAlign→UB 可装 D 数。SetScheduleMode(1)=batch mode 全核同启（base.cpp:656-658），因 DcosFlag 阶段需 SyncAll 协调。

---

## 关键阈值汇总（跨算子）

| 阈值 | 值 | 用途 | trace |
|---|---|---|---|
| preCoreBatch==1 | B*S≤48 | apply_rotary_pos_emb arch22 SMALL 触发 | tiling.cpp:439-445 |
| shengMte>0 | UB 剩余可聚合 batch 数 | apply_rotary_pos_emb arch22 AB(key=3) vs AB_CAST(key=4) | tiling.cpp:336-346 |
| q_n+k_n ≤ 255 | UINT8_MAX | arch22 Mul repeatTimes uint8 上限 | apply_rotary_pos_emb tiling.cpp:411 |
| numHeadsMax > numHeadsForUb | UB 装不下所有 head | rope_with_sin_cos_cache loop_for_one_token | tiling.cpp:276-281 |
| IsB1SD | batchSize>coreNum*4 \|\| (seqLen>1 && kv.S==cos.S) | kv_rms_norm_rope_cache B1SD 大 batch 分支 | base_tiling.cpp:68-80 |
| D ≤ 1024 | D_LIMIT（A5）/ ≤896（A2A3 membase） | regbase D 硬上限 | rope_regbase_tiling_base.cpp:37 / rope_rotate_half_tiling.cpp:38 |
| D%64==0 | MASK_NUM_FP32 / REPEAT_FP32 | membase align vs pad 路径 / ABA special 触发 | rotary_position_embedding_grad rope_half_grad_tiling.cpp:542 / inplace_partial_rotary_mul tiling.cpp:202 |
| D%2 / D%4 | dSplitCoef=2(HALF/DEEPSEEK) / 4(QUARTER) | mode 驱动 D 拆分对齐 | base_arch35.cpp:160-178 / base.cpp:445-451 |
| FullLoad ubFactor>0 | D 可整载 UB | kv_rms_norm_rope_cache FullLoad(10000) vs Recompute(20000) | full_load_tiling.cpp:373-379 |
| rotaryDim*10 | cos/sin/negOne/reverse/copyBuf 固定开销 | rope_with_sin_cos_cache numHeadsForUb 预留 | tiling.cpp:276-279 |
| MAX_COPY_BLOCK_COUNT=4095 | DataCopy 单 burst 行数上限 | regbase 全路径 ubFactor cap | regbase_tiling.h:135 |
| MIN_UB_LOAD_D_NUM=4 | 4 缓冲（2cos+2sin / 2dy+2dx） | regbase BAB baseBlockInUb=FloorAlign(UB/4,32)/dSize | bab.cpp:19/131 |
| MAX_TOKEN_TILE/2=8 / 128/Nqk / 160/Nqkv / 80/Nv / cap=4 | qkv tokenTile 搜索上限（每维对应不同硬件瓶颈：128=L0C, 160=UB inputDbPool, 80=UB vOut, 64KB=rope preprocess NZ） | qkv_rms_norm_rope_cache_with_k_scale tokenTile | base_tiling.cpp:545-573 / base_tiling.h:59-71 |
| 128*128*2B=32KB | rotation 矩阵 L1 占用 | qkv rotation 整核复用 L0B | cube.h:46-54 |
| basicBlockLoop=FindNearestPower2(N) | 二分折叠 ReduceSum 次数 | kv_rms_norm_rope_cache Recompute 树形归约 | recompute_tiling.cpp:255-268,364 |
| cubeHalfTokenSize=tokenSize/2 | 1C2V 两 AIV 各处理半 token | qkv_rms_norm_rope_cache_with_k_scale | controller.h:97-102 |

## 未 trace 项（跨算子汇总）

- apply_rotary_pos_emb V2（aclnnApplyRotaryPosEmbV2）接口差异/是否复用同一 tiling kernel 未深 trace（仅确认存在两套 aclnn）
- arch38（CMakeLists.txt 声明 `apply_rotary_pos_emb_mc62_arch_directory arch35 arch38`）目录未在文件树出现，arch38 kernel/tiling 实际不存在或走 arch35 同套代码，未验证
- qkv_rms_norm_rope_cache_with_k_scale 的 28KB aclnn checker / 14KB infershape / aclnn host 实现未逐行 trace（def dtype 规则已覆盖契约）
- rotary_position_embedding_grad 的 arch35/rotary_position_embedding_grad_dag.h（OpDag）/ _rotary_x_vf.h（HalfRotaryVF 等）/ ReduceSch<REDUCE_TPL_VALUE,OpDag> 内部实现未 trace（atvoss/reduce 框架）
- IsRegbaseSocVersion 精确 SoC 判定逻辑（哪些 SocVersion 算 regbase）未 trace 到实现，由 def.cpp opFile 配置反证（ascend950→_apt regbase，910b/910_93→membase）
- ascend910_93（910_93）与 ascend910（老 910A）的实际 kernel 入口 / GetCoreNumAiv / UB 具体值未单独查 ini，推断与 910B 同族
- tests/ut 与 examples 的 golden/ut 用例未读（shape_branch_analysis 阈值来自 tiling 源码推导非用例验证）
- GET_TPL_TILING_KEY / ASCENDC_TPL_ARGS_DECL / ASCENDC_TPL_SEL 宏展开后的数值编码未 trace（属框架侧 register 机制）
