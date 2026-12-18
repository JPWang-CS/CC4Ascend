# shape 特例调优 (narrow special-case baseM/baseN / 网络规模硬编码 fast path)（X22）

> 簇 X22。一类“非通用、靠实测在窄 shape 区间或窄参数组合上挑出来”的 tile 尺寸 / 分支切换：命中已知特化区间（h=5120、N=7168、m=1、n∈{4,6,8}、gSize==1 等）后跳过通用搜索，改用预调好的 baseM/baseN 或专用化路径。共性是触发条件窄、命中即生效、偏离即回退默认，绝不泛化。

## 本质：硬件为什么需要 + 数学/算法原理 + 为什么有效（深挖）

### 硬件为什么需要

Cube 一次吞吐由 L0A/L0B/L0C 三级缓存与硬件“基本块”（basic block，16/32/64 列为单位）决定（见末尾硬件约束真值表）。通用 tiling 在所有 shape 上做“相对均衡”的切分，但它并非全 shape 最优，原因有三类：

1. **M 维退化（decode / GEMV / m==1）时 Cube 横向吃不饱**：Cube 一次基本块横向 16 行，m=1 时空跑 15/16 的 M 维，cube 利用率塌陷。此时要么把单行当向量算（gemm_v3 `LoadCbufToCaVec`），要么整个跳过 cube 走 vector mul（mat_mul_v3 GEMV 退化）。
2. **N 维特化时 L0B/L0C 预算没装满**：特定网络规模（DeepSeekV3 类 N=7168/K=4096）反复出现，通用 baseN 不是经验最优。硬编码 fast path 用查表 / 评分公式直接给最佳 baseN，省 tiling 搜索时间且用满核。
3. **shape 落在窄白名单时 mask/gather 可固定**：mhc_sinkhorn 的 n∈{4,6,8} 把 mask 常量 3 选 1、gather 索引基于 INDEX_BLOCK_LEN=8 固定，无需通用 softmax 的动态尾处理。

### 数学/算法原理

- **attention 两段 cube 的 sOuter-sInner 等面积置换**：MM1=softmax(Q·K^T/√d) shape [sOuter,sInner]，MM2=softmax_out·V shape [sOuter,d]。sOuter 从 64 降到 32、sInner 从 128 升到 256，块面积 32×256=64×128=8192 元素，**L0C 占用不变**——这是“以 M 换 N”的等面积置换，让 N 方向一次吃两倍 KV 列。前提是 Q 行数够小（≤64，sOuter=64 切块浪费）、KV 够长（>128，128 装不满 L0B）、窗口够宽（pre+next>128，否则 sInner=256 后半是掩码无效块）。
- **DN (Direct Normal) 高吞吐**：无 mask/pse/rope/sysPrefix + d<=128 时，QK^T 是直接 normal 矩阵乘无稀疏分支，可走更高吞吐模板；DN+perblock+d<=128 时 sInner 提到 256，DN+perblock+d=64 进一步放大。
- **m==1 向量化**：单行 GEMM 当向量算，`LoadCbufToCaVec`（L1→L0A 向量化 load）+ `Mmad(16,n,k)` 避免空跑 15/16 的 m 维。
- **baseN 评分搜索**：qbmm UpdateSmallMTbeTiling 用 `score=7*computeRatio+10*usedCoreNum-100*blockNumPerCore`（computeRatio≈(baseN*baseM)/(baseN+baseM)），按 64 步进扫描 baseN∈[128,256]，平衡核利用（usedCoreNum）与访存比（computeRatio），惩罚轮次（blockNumPerCore）。

### 为什么有效（且只在该 shape 有效）

有效性来自一组同时成立的窄条件，缺一回退默认：

1. **Q/M 短**：Q 序列 ≤ sOuter（64）或 m==1 / M==1，默认块超过实际行数即浪费。
2. **KV/N 长且宽**：KV 序列 > sInner 默认（128）或 N≥7168，有富余列可放大 N 块。
3. **窗口/掩码宽**（attention 类）：稀疏窗口 pre+next>128，否则 KV 长但可见行 ≤128，sInner=256 一半是无效掩码块。
4. **shape 落白名单**（mhc / 网络规模类）：n∈{4,6,8} 或 K≥4096 且 N≥7168 且 M≤256 等硬条件命中。

四者同时成立才有收益。偏离任一即负优化（见负优化条件）。这是 X22 “obtained by tests / 不该泛化”的核心：它不是基于第一性原理的全局最优，而是特定 shape 窗口的实测硬切。

## 跨算子呈现

| 算子 | 类 | arch | 本算子呈现/变体 | 触发条件 | file:line |
|---|---|---|---|---|---|
| flash_attention_score | attention | A5 (arch35) | DN 优化（D=64 Dv=64 无 mask/pse/drop/rope）| `!hasAttenMask && !hasPse && !hasDropOut && !hasRope` && (D==64&&Dv==64&&s1%128==0&&s2%64==0 && !fp32&&!fp8) 或 fp8(E5M2/E4M3FN) → s1/s2 = 128/256 | `ops-transformer_AI/attention/flash_attention_score/op_host/arch35/flash_attention_score_tiling_basic.cpp:81-100`（DN 分支 90-100） |
| fused_infer_attention_score | attention | A5 (arch35) | SmallHead 优化（sOuter32/sInner256 增大 K 方向分块）| NO_QUANT && s1≤64 && s2>128 && 非 MLA D128(split/combine) && 非 QKV_PER_BLOCK_FULL_QUANT && 非(sparseMode==2 或 pre+next≤128) | `ops-transformer_AI/attention/fused_infer_attention_score/op_host/arch35/fused_infer_attention_score_tiling_impl.cpp:315-342`（守卫 351-353，MXFP8 覆盖 370-373） |
| fused_infer_attention_score | attention | A5 (arch35) | DN (Direct Normal) 高吞吐模式 | 无 mask/pse/rope/sysPrefix + d<=128 + (NO_QUANT 或 QKV_PER_BLOCK) + sOuterFactor_*2>64（CheckEnableDN）| `ops-transformer_AI/attention/fused_infer_attention_score/op_host/arch35/fused_infer_attention_score_tiling_impl.cpp:1188-1198`（DN+perblock+d=64 时 sInner→256 在 1233-1235） |
| sparse_flash_mla | attention (sparse / shared-KV MLA) | A2A3 (DAV_2201) | mBaseSize 自适应（CSA=gSize，其它=(256/gSize)*gSize）| npuArch==DAV_2201；CSA 时 mBaseSize=gSize（须整组），非 CSA 时 mBaseSize=(256/gSize)*gSize | `ops-transformer_AI/attention/sparse_flash_mla/op_host/sparse_flash_mla_tiling.cpp:1994-1997` |
| sparse_flash_mla | attention (sparse / shared-KV MLA) | A2A3 (DAV_2201) | HEAD_RATIO_ONE 优化（MLA decode 跳组内归并）| npuArch==DAV_2201 && perfMode==CSA && gSize==1 | `ops-transformer_AI/attention/sparse_flash_mla/op_host/sparse_flash_mla_tiling.cpp:2130-2132`（编码进 tilingKey 2136-2137） |
| gemm_v3 | nn-matmul (GEMM 类, addmm/baddbmm 累加) | A2A3 | m==1 向量化特化路径（LoadCbufToCaVec）| m_==1 或 (mTileActual==1 && !transA) | `ops-nn/matmul/gemm_v3/op_kernel/gemm_v3_base_kernel.h:125`（CopyTileA 分支）；调用点 `:417-424`（LoadCbufToCaVec） |
| mat_mul_v3 (MatMulV3) | nn-matmul (GEMM/Cube-dense) | A2A3 / A5 | 退化路径（K=0 清零 / GEMV→vector mul）| K==0&!bias 清零；或 M==1/N==1 GEMV；或 batched gemv | `ops-nn/matmul/mat_mul_v3/op_host/.../to_multi_mul_tiling.cpp:41`（TO_MULTI_MUL 拒绝带 bias） |
| quant_batch_matmul_v3 | nn-matmul (量化批量矩阵乘) | A2A3 / A5 | UpdateSmallMTbeTiling baseN 评分搜索 | 910B2/910C + aicNum∈{24,16} + K≥4096 + N≥7168 + M≤256 + ND/FRACTAL_NZ + int8/int8/bf16 + pertoken + batchC==1 | `ops-nn/matmul/quant_batch_matmul_v3/op_host/op_tiling/quant_batch_matmul_v3_tiling.cpp:696-761`（gate 699-717，小 M≤96 反推 727-738，大 M 评分 741-756） |
| mhc_sinkhorn | mhc (Sinkhorn-Knopp 双随机矩阵投影; A5 Regbase 纯 Vector) | A2A3 / A5 | n 维度强约束 n∈{4,6,8} 专用化 | tiling CheckInputShape + aclnn CheckShape 双重卡死 n∈{4,6,8} | `ops-transformer_AI/mhc/mhc_sinkhorn/op_host/mhc_sinkhorn_tiling.cpp:156-160`（tiling 端 N_NUM_4/6/8 校验） |

说明：8 个 manifestation 跨 7 算子，形态可归三类——(a) attention 类的 sOuter/sInner 等面积置换与 DN 高吞吐（flash_attention_score / FIA）；(b) matmul 类的 m/M 退化或窄 shape baseN 评分（gemm_v3 / mat_mul_v3 / qbmm）；(c) shape 硬白名单的专用化（sparse_flash_mla 的 gSize 特例 / mhc_sinkhorn 的 n∈{4,6,8}）。三者本质同属“在窄 shape/参数组合上挑特例分支以省 Cube/Vector 冗余算或省 tiling 搜索”，故归 X22。

## shape 驱动选择（阈值 + 为什么）

### attention 类 sOuter-sInner 置换 / DN

| 默认 | 命中特例 | 阈值 | 阈值依据 |
|---|---|---|---|
| sOuter=64, sInner=128 | sOuter=32, sInner=256 | s1≤64 且 s2>128 | Q 行数够小，64 切块浪费；KV 列够多，128 装不满 L0B |
| — | 同上，且窗口宽 | sparseMode!=2 且 pre+next>128（FIA `tiling_impl.cpp:337`） | 窗口窄时 sInner=256 后半是掩码无效块，反而浪费 |
| — | d=256 硬切 32/256 | vHeadDim>128 && ≤256（FIA `:360-365`） | d 大单元素字节大，sOuter 必降才能装下 sInner=256 |
| — | MXFP8 全量量化 | sOuter=64, sInner=512（FIA `:370-373`） | 量化后单元素小，L0B 可装更大 N 块 |
| — | DN 高吞吐 | 无 mask/pse/rope/sysPrefix + d<=128 + sOuterFactor_*2>64（FIA `:1188-1198`，CV_RATIO=2） | 无稀疏分支可走更高吞吐模板 |
| — | DN+perblock+d=64 | DN && QKV_PER_BLOCK && qkHeadDim==vHeadDim==64（FIA `:1233-1235`） | d=64 时 V 侧 L0B 富余最大，sInner 再放大到 256 |

阈值是硬编码字面量（SOUTER_32=32 / SOUTER_64=64 / SINNER_128=128 / SINNER_256=256 / DSIZE_128=128 / DSIZE_256=256，见 FIA arch35 同名常量与 flash_attention_score `flash_attention_score_tiling_basic.cpp` 的 NUM_64/128/256/512、DN_D_64/MIN_DN_S2/DN_S1_128），不是 TilingKey 下发也不是运行时计算，改阈值等于改源码常量。

### sparse_flash_mla 的 mBaseSize / headRatioOne

| 字段 | 取值条件 | 依据 |
|---|---|---|
| mBaseSize (A2A3 CSA) | gSize | CSA 须按整组切 mBaseSize，否则 gather 越界 |
| mBaseSize (A2A3 非 CSA) | (256/gSize)*gSize | 256 行预算下取最大 gSize 整数倍 |
| headRatioOne (A2A3 CSA) | gSize==1 | MLA decode 典型 gSize=1，无组内多 head 归并；gSize>1 必须做组内 reduce，跳过即错 |
| splitG (A5) | gSize>64 | GQA 大 group 拆分（`sparse_flash_mla_tiling.cpp:2133-2135`） |

注意 A5（DAV_3510）不用 headRatioOne，改用 splitG=(gSize>64)——A5 的 GQA 拆分逻辑按 64 阈值走 splitG，不是按 1 阈值走 headRatioOne。两架构同一“GQA 归并特例”用了不同阈值与不同字段。

### matmul 类 m/M 退化

| 算子 | 路径 | 触发 | 效果 |
|---|---|---|---|
| gemm_v3 | LoadCbufToCaVec | m_==1 或 (mTileActual==1 && !transA)（`base_kernel.h:125/417`） | L1→L0A 向量化 load + Mmad(16,n,k)，单行当向量算 |
| mat_mul_v3 | K=0 清零 | K==0 && !bias | 跳过 cube 走 vector 清零 |
| mat_mul_v3 | GEMV | M==1 或 N==1 | 跳过 cube 走 vector mul |
| mat_mul_v3 | TO_MULTI_MUL 拒绝 | 带 bias（`to_multi_mul_tiling.cpp:41`） | 有 bias 不退化，回正常 cube |

### qbmm UpdateSmallMTbeTiling baseN 评分

| 阈值 | 值 | 依据（`tiling.cpp:696-761`）|
|---|---|---|
| gate | aicNum∈{24,16} && 910B2/910C(supportL0c2Out) && K≥4096 && N≥7168 && M≤256 | DeepSeekV3 类网络规模，小 M 大 N 大 K 场景才进 |
| dtype 守卫 | ND/FRACTAL_NZ + int8/int8/bf16 + pertoken + batchC==1 | 评分公式假设 int8 (1B) + bf16 out (2B) + L0C 不开 db |
| baseM | CeilDiv(mSize,16)*16 | 尽量不切分 M，按 16 对齐 |
| 小 M≤96 baseN | min(l0c/baseM, l0b/64) 向下 32 对齐，且 nSize≤baseN*aicNum | L0C/L0B 用满，最大化计算访存比；1 轮算不完 return |
| 大 M(97-256) baseN | score=7*computeRatio+10*usedCoreNum-100*blockNumPerCore 扫 128/192/256 | 平衡核利用(7) 与访存比(10)，惩罚轮次(100)；baseN 步进 64 |
| baseK | 128（大 M）/ 64 对齐且 ≤128（小 M） | L0A/L0B int8 容纳 128×256 |

## 实现变体对比（A2A3 vs A5 / 算子间差异）

### flash_attention_score vs fused_infer_attention_score：DN / SmallHead 各有差异

| 维度 | flash_attention_score (arch35) | FIA (arch35) |
|---|---|---|
| DN 入口 | `CalcS1S2BasicBlock`（`flash_attention_score_tiling_basic.cpp:81`）DN 分支 90-100 | `CheckEnableDN`（`tiling_impl.cpp:1188`）+ `ApplySinnerSouterOverrides:1231` |
| DN 守卫 | !mask/pse/drop/rope + (D==64&&Dv==64&&s1%128&&s2%64) 或 fp8 | !mask/pse/rope/sysPrefix + d<=128 + (NO_QUANT 或 QKV_PER_BLOCK) + sOuterFactor*2>64 |
| DN 块尺寸 | s1=128/s2=256 | sOuter=64/sInner=128（DN 标志位，不改默认块）；DN+perblock+d=64 时 sInner→256 |
| SmallHead | 无（flash_attn 非量化，单一 DN 分支） | 有（`CheckSmallHeadOptimization:315` + 调用处 `:351-353`）切 32/256 |
| 量化排除 | 无 | NO_QUANT 守卫 + QKV_PER_BLOCK_FULL_QUANT 排除 |
| MLA 排除 | 无 | ROPE_SPLIT_D128 / ROPE_COMBINE_D128 排除 |
| MXFP8 覆盖 | HIFLOAT8 强制 128/512（`:85-89`） | QKV_MXFP8_FULL_QUANT 强制 64/512（`:370-373`） |
| arch 覆盖 | A5 only | A5（arch35）独有；arch22（A2A3）无此逻辑 |

差异本质：FIA 是量化/MLA/PFA 全家桶，必须叠加更多排除条件；flash_attention_score 守卫更简单。但 DN 的核心触发（无稀疏分支 + d 小）与 SmallHead 的 sOuter-sInner 置换同源。

### sparse_flash_mla：A2A3 vs A5 同字段不同阈值

同一 `gSize` 参数，两架构走不同特例（见 shape 驱动选择表）。A2A3 关注“gSize 小到 1”的 decode 极端特例（headRatioOne）与“整组 mBaseSize”的 CSA 特化；A5 关注“gSize 大到 >64”的 prefill 极端特例（splitG）。两者不重叠，反映两代架构 GQA 并行粒度设计不同（未 trace 到 A5 是否也隐含 gSize==1 处理，标“未 trace”）。

### matmul 类：退化路径的 A2A3-only vs 双 arch

gemm_v3 的 LoadCbufToCaVec 是 A2A3 kernel 路径（`gemm_v3_base_kernel.h`，A5 gemm_v3 走 arch35 的 asw/Regbase 不走此 base kernel）。mat_mul_v3 与 qbmm 的退化/评分在 A2A3 与 A5 双 arch 都有对应 tiling 路径，但具体 baseN 步进/评分常量按 arch 的 L0A/L0B/L0C 容量调（qbmm 用 `aicoreParams_.l0aSize/l0bSize/l0cSize` 动态取，非硬编码字面量）。mhc_sinkhorn 的 n∈{4,6,8} 约束与 arch 无关（mask 常量与 gather 索引固定）。

## 收益

- **flash_attention_score / FIA DN**：无 mask/pse/rope 的直接 normal 矩阵乘走更高吞吐模板，省稀疏分支开销（具体百分比未 trace，标“未 trace”）。
- **FIA SmallHead**：小 d(head)（≤128）+ Q 短 + KV 长 + 窗口宽 时，sInner 128→256 让一次 Cube 在 N 方向吃两倍 KV 列，减少 KV 循环次数与 softmax 中间写回。
- **FIA MXFP8 覆盖**：全量 MXFP8 量化时单元素压缩，sInner 直接放大到 512（`:370-373`），N 方向吞吐再翻倍。
- **sparse_flash_mla mBaseSize CSA**：CSA 模式按 gSize 切 mBaseSize，整组处理避免跨组重排（A2A3 only）。
- **sparse_flash_mla HEAD_RATIO_ONE**：MLA decode（gSize=1）跳过组内归并 reduce，省一次 Vector 侧 stage（A2A3 only）。
- **gemm_v3 m==1 向量化**：LoadCbufToCaVec 把单行 GEMM 当向量算，避免 cube 横向 15/16 空跑（A2A3 only）。
- **mat_mul_v3 退化**：K=0 / GEMV 跳过 cube 走 vector，避免 cube 极低利用率（双 arch）。
- **qbmm UpdateSmallMTbeTiling**：小 M 大 N 场景按评分公式自动选 baseN（64 步进 128-256），平衡核利用与访存比；M≤96 用 L0C 容量反推最大化 baseN；省 tiling 搜索时间 + 用经验最优配置（双 arch）。
- **mhc_sinkhorn n∈{4,6,8}**：mask 常量 3 选 1，gather/scatter 索引基于 INDEX_BLOCK_LEN=8 固定，nAlign=8 固定，无需通用 softmax 的动态尾处理。

## 负优化条件

- **FIA SmallHead 不生效**：vHeadDim>128（`tiling_impl.cpp:351`）；MLA ROPE_SPLIT_D128 / ROPE_COMBINE_D128（`:323`、`:351`）；QKV_PER_BLOCK_FULL_QUANT（`:326`）；s1>64 或 s2≤128（`:320`）；sparseMode==2 或 pre+next≤128（`:337`）→ 保持默认 64/128。
- **FIA DN 不生效**：有 attenMask/pse/rope/sysPrefix；d>128；非 NO_QUANT 且非 QKV_PER_BLOCK；sOuterFactor_*2≤64（`CheckEnableDN:1188-1198`）。
- **FIA DN 强行开**：若不满足约束强行 dnFlag_=true 会越界或精度问题，故 gated；DN+perblock+d<=128 时 sInner 才提到 256。
- **flash_attention_score DN 不生效**：有 mask/pse/drop/rope；fp32（inputDtypeBytes==DATA_TYPE_FP32）；不满足 D==64&&Dv==64&&s1%128&&s2%64（`basic.cpp:90-94`）。
- **稀疏窗口强制 sOuter=32 反浪费**：窗口窄（sparseMode2 或 pre+next≤128）时若仍切 32/256，sInner=256 后半被掩码清零，Cube 算的全是无效块 → 算力浪费。这正是 FIA 把窗口宽度作为守卫的原因。
- **sparse_flash_mla mBaseSize CSA 不生效 / 错切**：CSA 必须整组 mBaseSize=gSize，否则 gather 越界；非 CSA 用 (256/gSize)*gSize。
- **sparse_flash_mla HEAD_RATIO_ONE 不启用**：gSize>1（必须组内归并）；A5（不走此分支，走 splitG>64）。
- **gemm_v3 m==1 不生效**：mTileActual>1 时走正常 LoadCbufToCa，此分支不进；transA 时 mTileActual==1 也不进（`:125`）。
- **qbmm UpdateSmallMTbeTiling 不生效**：条件不满足（K<4096 或 N<7168 或 M>256 或 aicNum 不在 {24,16} 或非 910B2/910C）直接 return 走默认 tiling；baseN 非 128 对齐会损 MTE3 带宽（`:713-714` 注释）；小 M 路径若 nSize>baseN*aicNum（1 轮算不完）直接 return（`:733-734`）。
- **mhc_sinkhorn n 不在 {4,6,8}**：直接拒（tiling `:156-160` + aclnn 双重卡死）；若未来要支持 n=16 等需重写 mask/gather 逻辑（mask 需扩到 64 位或拆 block）。

## debug 失效模式（related_negopt AC-0xx）

X22 的特例分支都落在 attention / matmul 类算子的复杂多阶段流水上，特例命中后若上下游交接不对，常见以下失效模式（来自 cluster related_negopt，均为对应算子通用失效，非 X22 独有，但 X22 切换 tile / 跳过 stage 后会更易触发）：

### attention 类

| AC | 模式 | 适用算子/路径 | file:line |
|---|---|---|---|
| AC-001 | vcv_workspace_datacopy_handoff（Cube↔Vec workspace 交接 flag/slot 不配平 → hang）| FIA antiquant（V→C→V 三阶段交接）、flash_attn arch35 | FIA `tiling_impl.cpp` antiquant 路径 |
| AC-004 | tail_block_causal_mask（尾块 Fixpipe stride 错）| flash_attn MM1/MM2 尾块、sparse_flash_mla SWA/CSA 尾 s2 块（s2BaseSize=512）| sparse_flash_mla `tiling.cpp` 尾块 |
| AC-005 | gm_forward_fence_sparse_attention（GM→UB→GM 中间转发 fence）| FIA GM-UB-GM 路径、sparse_flash_mla A5 CSA path（handoff + FlashDecode reduce staging）、flash_attn dropMask/attenMask 转发 | sparse_flash_mla A5 CSA |
| AC-006 | GQA group-head writeback padding | sparse_flash_mla SPLIT_G (gSize>64) 与 arch22 多 group 写回 | sparse_flash_mla `tiling.cpp` GQA |
| AC-007 | tnd_valid_row_clamping | FIA TND layout（S1OutSplit/SplitNBSeq prefill）、sparse_flash_mla TND（q_lens 变长 BLOCK_M 尾块）| FIA/sparse_flash_mla TND |
| AC-010 | paged_kv_tile_size（tile=min(blockSize,BLOCK_N)）| FIA PA/pagedCache（KvLayoutType!=0）、sparse_flash_mla PA_BBND KV_LAYOUT_T | FIA/sparse_flash_mla PA |
| AC-016 | mixed_aic_aiv_coreidx_crosscore_hang（MIX AIC/AIV CrossCore flag）| FIA MIX 全模板、sparse_flash_mla arch35 MIX_1_2 与 arch22 cube/vector、flash_attn MIX | FIA/sparse_flash_mla/flash_attn MIX |

debug 提示：当 X22 attention 特例（sInner 放大或 headRatioOne 或 DN）开了却 hang 或精度掉，先查 AC-001（workspace 交接）与 AC-016（CrossCore flag）——这两个最易被“N 块变大 / 跳过归并 stage”触发。

### matmul 类

| AC | 模式 | 适用算子/路径 | file:line |
|---|---|---|---|
| AC-008 | DataCopyPad 写回 blockLen 32B 字节对齐截断 | mat_mul_v3 fixpipe/VecNZ2ND 非对齐 N 输出路径（VEC_NZ2ND_UNALIGNOUT）| mat_mul_v3 vector 端 DataCopyPad |
| AC-021 | INT8 Cube N/K tiling 必须按 C0=32 对齐 | qbmm W8A8 int8 cube 路径（cube_basic / BmmDequant）；UpdateSmallMTbeTiling baseN 走 64 步进规避了此问题，自定义变体改 baseN 对齐粒度会触发 | qbmm cube 路径 |
| AC-026 | int8(<32B 行) GM->UB DataCopyPad 每行补 32B 致 bulk Cast 错位 | qbmm pertoken DataCopyPad scale/bias（`pertoken_opt.h:427-453` 用单行 DataCopyParams 规避）| qbmm pertoken |
| AC-014 | 小 M 大 N split-N/group 全行归约 | qbmm 小 M 大 N pertoken（AIV 行级归约）；UpdateSmallMTbeTiling 评分公式正是为缓解此问题 | qbmm pertoken 行级归约 |
| AC-035 | atomic scatter-add 需显式 scope + 冲突压测 | mat_mul_v3 DETERMINISTIC_SPLIT_K / MULTI_CORE_SPLIT_K 多核切K归约 | mat_mul_v3 splitK |
| AC-012 | multi-task pipeline drain | mat_mul_v3 MIX_AIC_1_2 多核切K；pingpong 双 event(434-456) 防 drain 不全 | mat_mul_v3 MIX splitK |
| (neg) | CrossCoreSetFlag/WaitFlag 死锁（C_NOTIFY_V/V_NOTIFY_C/INTRA_BLOCK_SYNC）| gemm_v3 A2A3 GemmV3BaseKernel（`base_kernel.h:514/598`）| gemm_v3 cube↔vector flag |
| (neg) | GM workspace 双缓冲越界 / prodDstGap 对齐 | gemm_v3 A2A3（workspaceSize=2*m0*n0*blockDim*sizeof(float)，`base_kernel.h:600-601` offset）| gemm_v3 workspace |
| (neg) | stale binary / 编译指纹（EZ0012 trailing number = 编译进 kernel 的常量）| gemm_v3 改 tiling_key 模板参数须重装 op-api .so | gemm_v3 CMakeLists:16-20 |
| (neg) | GemmV3TilingData 24 字段 8 字节 pack 校验 | gemm_v3 A2A3（PostTiling 强制 sizeof%8==0）| gemm_v3 tiling_data.h |

### mhc 类

| AC | 模式 | 适用算子/路径 | file:line |
|---|---|---|---|
| AC-038 | FetchEventID 放内层循环致 event id 复用/状态残留 | mhc_sinkhorn `mhc_sinkhorn.h:505-527` iter 循环每轮 FetchEventID+Set+Wait<MTE3_V>；OUT_FLAG=0 时 fence 成无意义 Set/Wait | mhc_sinkhorn.h:483-527 |
| AC-037 | Scalar SetValue/GetValue 跨流水缺 S_V/S_MTE3/MTE2_S 同步 | mhc_sinkhorn `mhc_sinkhorn.h:459` Duplicate(maskLocal) 后被读；`:196-215` Arange/Div/Mul 算 rowIndexReg | mhc_sinkhorn.h:196-215/362-367 |
| (ub) | ub_duplicate_alignment / datacopypad_blocklen_byte_alignment | mhc_sinkhorn `mhc_sinkhorn.h:128` handleSize=handleNum*nnSize*4B；n=6 时 nnSize=36 元素=144B 非 32B 对齐；normOut_ 落盘 nAlign=8 保证对齐 | mhc_sinkhorn.h:213/432/461-464 |
| (div) | vector_div_npu_semantic_matching | mhc_sinkhorn `mhc_sinkhorn.h:229/299/372` 多处 Div by sumReg/sumOutReg（+eps 防除零）；eps 失效或 sumReg stale → nan | mhc_sinkhorn.h:CalcColNorm/CalcSoftmax/CalcRowNorm |

debug 提示（mhc）：输出 nan 时先 dump sumReg/divisor 而非 dividend；n=6 落盘/搬入越界或脏数据先核 blockLen 字节对齐；timeout/小 shape 过大 shape hang 时先建 event table 确认 OUT_FLAG=false 分支的 MTE3_V fence 是否多余。

## 硬件约束（ini 真值）

tile 阈值的物理上限由 L0A/L0B/L0C 决定（源：`AscendC_platform/*.ini`）：

| SoC | arch | l0_a_size | l0_b_size | l0_c_size | l1_size | ub_size | l0_c_to_ub_rate |
|---|---|---|---|---|---|---|---|
| Ascend910B1 | A2A3 (DAV_2201) | 65536 (64KB) | 65536 (64KB) | 131072 (128KB) | 524288 (512KB) | 196608 (192KB) | 256 |
| Ascend910B (generic) | A2A3 | 65536 (64KB) | 65536 (64KB) | 262144 (256KB) | 524288 (512KB) | — | 256 |
| Ascend950PR_957c | A5 (DAV_3510) | 65536 (64KB) | 65536 (64KB) | 262144 (256KB) | 524288 (512KB) | 253952 (248KB) | 128 |

约束推导：

- **attention sOuter-sInner 等面积置换**：fp16/bf16=2B，L0B 64KB/2B=32K 元素。sInner=256 时单 KV 块 N 方向 256 列，按 cube 基本块（16 列为单位）装得下，留余量给双缓冲。L0C：sOuter×sInner=32×256=64×128=8192 元素，fp32 累加 4B=32KB，远小于 910B1 的 128KB / 950 的 256KB → 置换不碰 L0C 上限。A5 的 l0_c_to_ub_rate 从 256 降到 128，影响 fixpipe 流水掩盖设计，但 X22 的 32/256 切换不直接依赖该 rate（未 trace 该 rate 与 sInner 的耦合）。
- **qbmm baseN 评分**：int8=1B，L0A/L0B 各 64KB/2(double buffer)=32K 元素；L0C 256KB/4(int32)=64K 元素。M≤96 时 baseN=min(l0c/baseM, l0b/64) 向下 32 对齐，确保 1 轮算完（`tiling.cpp:730-733`）。大 M 时 maxBaseMN=128*256=32K int32 正好填满 L0C（`:743`）。
- **gemm_v3 m==1 向量化**：单行 load，L0A 占用从 16×kFrag 降到 1×kFrag（实质 LoadCbufToCaVec mTileCeil=0 表示向量模式，`:419`），L0A 富余给 kPart 双缓冲。
- **mhc_sinkhorn n∈{4,6,8}**：nAlign=8 固定，UB 内 nnSize=n*n（16/36/64），4B 元素对齐块（n=4→64B / n=8→256B 对齐 OK，n=6→144B 非 32B 对齐，需 DataCopyPad blockLen 字节核对）。

注意：BASIC_BLOCK_BASE_N（cluster hardware_essence 提到的“硬件 cube 整块”）是 matmul 侧概念；attention 侧 sInner 切换不一定命中同名整块常量（未 trace attention 是否引用 BASIC_BLOCK_BASE_N，标“未 trace”）。qbmm 用 `aicoreParams_.l0aSize/l0bSize/l0cSize` 动态取 ini 值，非硬编码字面量，故跨 SoC 自适应。
