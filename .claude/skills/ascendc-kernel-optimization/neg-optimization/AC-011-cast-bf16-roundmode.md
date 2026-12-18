# cast_bf16_roundmode (float->bfloat16_t 必须显式舍入)（AC-011）

> `Cast` 把 fp32 UB 数据下放到 `bfloat16_t` 时 `RoundMode` 不能写 `CAST_NONE`/`UNKNOWN`，否则硬件走未定义舍入路径产出**极大垃圾值**（不是边界 ±1 误差）。fp16 目标可以 `CAST_NONE`，bf16 目标必须显式舍入。A2A3 `Cast(dst,src,RoundMode,count)` 与 A5 MicroAPI `CastTrait{...,RoundMode}` 两套 API 同根同源，规则一致。

## pattern 本质（什么失效、为什么——硬件/算法根因）

`Cast` 指令的 RoundMode 字段不是建议，是 cast 微码的**舍入控制位**：

- **fp16 目标**：硬件实现 `float->half` 时已默认 round-to-nearest，`CAST_NONE` 不追加二次舍入，避免 double-rounding。`CAST_NONE` 合法。
- **bf16 目标**：硬件对 `float->bfloat16_t` 不提供隐式默认舍入，必须软件显式选 `CAST_RINT`/`CAST_FLOOR`/`CAST_CEIL`/`CAST_ROUND`/`CAST_TRUNC`。填 `CAST_NONE`/`UNKNOWN` 时舍入控制位进入未定义状态，硬件按未指定路径产出值——结果不是小幅偏差而是**整片垃圾值**（指数/尾数完全错位）。

算法根因不在数学语义，在**指令字段契约**：bf16 与 fp16 虽同为 16 bit，硬件 cast 单元对二者的舍入路径实现不对称。把 fp16 的 `CAST_NONE` 经验直接迁移到 bf16 是高发踩坑——典型于「先有 fp16 实现、后扩 bf16」的模板化路径（见 AC-003 dtype 扩展）。

A2A3 与 A5 表面 API 不同但底层同一条 cast 指令：

- A2A3：`Cast(dst, src, RoundMode::CAST_RINT, count)`（RoundMode 是函数第 3 参）。
- A5 regbase MicroAPI：`Cast<T, float, castTrait>(dst, src, mask)`，RoundMode 编进 `CastTrait{RegLayout, SatMode, MaskMergeMode, RoundMode}` 结构体的第 4 字段。两套都吃同一条舍入控制位，规则一致。

边界（非 bug）：升精度方向（bf16/half/fp8→fp32）不需要舍入，`UNKNOWN`/`CAST_NONE` 合法（`castTraitB162B32` 见 compute.h:25-30 用 `RoundMode::UNKNOWN`）。MX-FP4 的 `half->bf16` 桥接用 `CAST_TRUNC` 是移植自 cann-recipes moe_init_routing 的刻意语义（截断取指数域），非 bug，勿改。

## 跨算子命中点

### attention 类

| 算子 | 命中分支 file:line | 失效模式 |
|---|---|---|
| attention_update（AttentionUpdate / SP 域 logsumexp 合并） | `decode_update.h:448` CopyOut bf16 分支 `Cast(outLocal16, outLocal, RoundMode::CAST_RINT, ...)` | bf16 输出 cast 若改 `CAST_NONE` → CopyOut 全片垃圾值；fp16 分支（同文件 `:456` 量级）`CAST_NONE` 合法。编译期按 `outType` 选 round mode |
| chunk_gated_delta_rule（chunked linear-attention / gated delta rule；CV-fusion，AIC+AIV 1:2 paired） | stage1/2/3 CopyOut bf16 路径（`arch22/chunk_gated_delta_rule_stage1.h` 等，全算子已合规用 `CAST_RINT`） | stage1 `DataCopyOutBf16`/GBK/VBeta/QPrime 在 arch22+arch35 任一分支若误改 `CAST_NONE` → 垃圾值；当前全合规 |
| indexer_quant_cache（KV-cache in-place dynamic quantization + scatter，MX-FP4 path） | `arch35/indexer_quant_cache_mx_fp4_base.h:111-113,242-244` `castTraitHalf2Bf16={...,RoundMode::CAST_TRUNC}`（half→bf16 桥接，刻意 trunc）；`:239-241` fp4 cast `castTrait={...,CAST_RINT}` | MX-FP4 路径若把 fp16 输入误改 bf16 输出且 cast 填 `CAST_NONE` → 垃圾值。当前 trunc 是算法语义非 bug |
| masked_causal_conv1d | `arch35/vf/masked_conv1d_vf.h:132-135,212-213` `Cast<T, float, castTraitB322B16>(...)`（trait 定义在 backward 的 `compute.h:32-37` 用 `CAST_RINT`） | `castTraitB322B16` 若第 4 字段改 `UNKNOWN` → 输出全片垃圾值 |
| masked_causal_conv1d_backward | `arch35/vf/compute.h:32-37` `castTraitB322B16={...,RoundMode::CAST_RINT}`；同目录 `masked_causal_conv1d_backward.h:409` u8→half `CAST_NONE`（合法，目标 half）+ `:423` half→bf16 `CAST_RINT` | `:423` half→bf16 若跟 `:409` 一样写 `CAST_NONE` → bf16 mask 全片垃圾值。`:409` 目标是 half 故 `CAST_NONE` 不踩本 pattern |
| recurrent_gated_delta_rule | `arch22/recurrent_gated_delta_rule.h:301` stateOut `Cast(..., AscendC::RoundMode::CAST_RINT, ...)` + `:307` attnOut `Cast(..., CAST_RINT, ...)` | stateOut/attnOut 任一 cast 改 `CAST_NONE` → 输出垃圾值；`stateType==float` 分支走 DataCopy 跳过 cast |
| ai_infra_recurrent_gated_delta_rule（线性注意力 / Recurrent RNN 类，循环门控 Delta 规则；与 recurrent_gated_delta_rule 同族） | `arch22/...` Compute 出口 `Cast(stateOutLocal, stateInUb, CAST_RINT, ...)`:284 + `Cast(attnOutLocal, attnInUb, CAST_RINT, ...)`:287；反向升精度入口 `CopyInQKV`:212-214 / `CopyInState`:231 / `CopyInGamaBeta`:318（含 `betaLocal→betaInUb`）均 `CAST_NONE`（升精度合法） | 出口两处 bf16 cast 任一改 `CAST_NONE` → 整片垃圾值；当前正确。入口升精度 `CAST_NONE` 合法，若统一改成 `CAST_RINT` 不影响正确性但属误改。若有人「统一改成 CAST_NONE」是回归 bug |
| stem_oam_prep_varlen_q（Stem OAM block-sparse attention Q-side preprocessing，varlen de-page + weighted group sum） | `arch35/stem_oam_prep_varlen_q.h:300` `Cast<bfloat16_t, float>(qflatLocal, groupSumLocal, RoundMode::CAST_RINT, kflatDim)`（FlattenAndCast + CopyOutBlock） | fp32 group-sum → bf16 输出若改 `CAST_NONE` → 全片垃圾值。同文件 `:244` 是 fp8→fp32 升精度 `CAST_NONE` 合法 |

### MC2 / MoE 类

| 算子 | 命中分支 file:line | 失效模式 |
|---|---|---|
| moe_distribute_combine（MC2 AllToAllV 通信 + token 整合，window-based 点对点通信） | `moe_distribute_combine.h:676` 整合输出 `Cast(sumBufLocal, sumFloatBufLocal, CAST_RINT)` + `:549` `DequantProcess Cast(src, absFloatTensor_, CAST_RINT)` | `ExpandXType=bf16` 且此处误改 `CAST_NONE` → 输出垃圾值。负优化典型：为「省 round」改 `CAST_NONE` 在 bf16 输出会大面积 mismatch |
| moe_distribute_combine_teardown（HCCl window-based AllToAll combine，per-expert token 写 RDMA window + 轮询状态位 + weighted-sum + 可选 shared-expert 相加，cast 回 bf16/fp16） | `arch35.h:367` / `arch22.h:386` `Cast(sumBufLocal, sumFloatBufTensor, CAST_RINT, h)` | 对 bf16/fp16 统一用 `CAST_RINT` 是正解。若有人为 fp16 改 `CAST_NONE`（对 fp16 合法）而误对 bf16 也 `CAST_NONE` 会产大面垃圾值——本算子已正确规避 |

### MoE 类（finalize-routing / unpermute 反向）

| 算子 | 命中分支 file:line | 失效模式 |
|---|---|---|
| moe_finalize_routing_v2_grad（MoE finalize-routing 反向） | `base.h:430` `CopyOutGradScales Cast(gradScalesUb, tempUb1, RoundMode::CAST_RINT, 1)` 把 fp32 gradScalesSum_ 转回 bf16/half + `base.h:285` `ComputeGradExpandedX Cast(gradExpandedXUb, tempUbF32, RoundMode::CAST_RINT, ...)`；arch35 `regbase_cut_h.h:657` `castTraitB322B16(ROUND=CAST_RINT)` | 当前均正确用 `CAST_RINT`。若改回 `CAST_NONE` 在 bf16 输出产垃圾值 |
| moe_token_unpermute_with_routing_map_grad（MoE routing/permutation 反向梯度算子） | `prob_not_none_drop_pad_false.h:258` / `prob_true.h:147`（probNotNone 分支写回 permutedTokensGrad/probGrad，主 dtype 为 bf16 时） | bf16 输出必须 `CAST_RINT`；误用 `CAST_NONE` → bf16 大面积垃圾值。注意输入侧 cast(fp16/bf16→fp32) 用 `CAST_NONE` 是安全的（升精度） |

### nn-matmul 类（量化 / 稀疏 matmul epilogue cast）

| 算子 | 命中分支 file:line | 失效模式 |
|---|---|---|
| quant_batch_matmul_v3（quant batch matmul / 量化批量矩阵乘 + dequant epilogue） | `pertoken_opt.h:463` `Cast(biasFp32, oriBiasBf16, RoundMode::CAST_NONE)`（需按目标 dtype 复查；目标 bf16 时改 `CAST_RINT`） | `CAST_NONE` 对 float→half 可、对 float→bf16 失败。bias cast 点若目标 bf16 误用 `CAST_NONE` → 垃圾值 |
| sparse_tensor_dense_mat_mul（稀疏-稠密矩阵乘，scatter-add 主导非 cube GEMM） | `b16.h:200` `CastY Cast(resultTensor, tempResultTensor, RoundMode::CAST_RINT, ...)` | 输出固定 fp16（`valueTypes` 中 B16 仅 FLOAT16，无 bf16），用 `CAST_RINT` 正确。未来扩 bf16 必须保持显式舍入（`CAST_NONE` 对 bf16 失败） |

### MHC 类

| 算子 | 命中分支 file:line | 失效模式 |
|---|---|---|
| mhc_post | `mhc_post.h:194` / `regbase.h:187` / `nohres.h:175` 回写统一 `CAST_RINT` | 本算子已正确用 `CAST_RINT`（反例证明）；bf16 输出安全。若误改 `CAST_NONE` 则 bf16 case 全垃圾值 |
| mhc_post_backward | arch35 `ComputeGradHOutTile`/`ComputeGradXTile` 的 `Cast<T,float,castB32ToB16>(...)` 用 `RoundMode=CAST_RINT`（`kernel.h:500`/`:544`；trait 第 4 字段定义 `kernel.h:63-65`）+ arch22 CopyOut 前 `Cast(this->dFOutCastUb, this->dFOutUb, RoundMode::CAST_ROUND, ...)`（`arch22.h:278-279`/`:361-362`） | 两处均未踩 AC-011。负优化：若误把任一处改 `CAST_NONE`/`UNKNOWN` 且 T=bf16 → gradX/gradHOut 输出整片垃圾值。debug 定位：输出全错（非小偏差）优先查 cast RoundMode |

### PoseEmbedding 类

| 算子 | 命中分支 file:line | 失效模式 |
|---|---|---|
| rope_with_sin_cos_cache | BF16 路径 `f_bf16.h:356-358`/`451-453`/`583-585`/`658-660` 输出 `Cast` 用 `CAST_RINT`；输入升 FP32 `f_bf16.h:298-313`（half→fp32，`CAST_NONE` 合法） | bf16 输出 cast 若误用 `CAST_NONE` → 大面积 mismatch。升精度入口 `CAST_NONE` 合法 |
| rotary_position_embedding（Rotary Position Embedding / RoPE） | `RotateHalfBf16`（`rotate_half_bf16.h`）+ `FullLoadXD`（`rotate_half_rope_full_load_xd.h:78` fp32 中间结果 cast 回 bf16/half 写回） | bf16 输出 case 若用 `CAST_NONE` 出垃圾值，需 `CAST_RINT`。本算子 fp16/bf16 提升到 fp32（`CmpT=float`）计算后 cast 回，该 cast 点需注意 |
| ai_infra_kv_rms_norm_rope_cache（RMSNorm+RoPE+KV-cache write 融合，可选静态/动态量化写 INT8/FP8 cache） | arch35 `regbase_base.h:39,47,55` 用 `CAST_RINT`；A2A3 `b16_*.h` 各自核 Cast API 的 roundMode | 所有 bf16 输出路径（kv/gamma/cos/sin/k_rope/c_kv 均 FP16/BF16）。RMSNorm fp32→bf16 写出若误用 `CAST_NONE` 出垃圾值。当前 arch35 正确 |

## 判据/信号

命中本 pattern 的识别特征（同时满足即高度怀疑）：

- bf16 输出 case **大面积 mismatch**，fp16 输出 case 正常。同一套模板、同一份 kernel，差别只在输出 dtype。
- 错误值是**极大垃圾值**（指数域完全错位），不是 round 边界 ±1 / 小幅 `1e-6` 偏差。
- 模板里 `float->half` 用 `CAST_NONE` 能过，`float->bfloat16_t` 用 `CAST_NONE` 就崩。
- `grep -n "CAST_NONE\|RoundMode::UNKNOWN"` 在 bf16 输出 cast 点命中 → 嫌疑命中。
- A5 路径 `CastTrait` 第 4 字段（RoundMode）在 fp32→bf16 cast 点是 `UNKNOWN` → 嫌疑命中。

排除信号（不是本 pattern，转其他）：

- 误差是小幅 round 边界 ±1 / `1e-6` 量级 → 量化 round 边界 pattern（AC-015 等）或乘序问题（AC-034）。
- bf16 case 全报 `kernel only supports float16` 运行错误 → AC-003 dtype 扩展未分发，不是本 pattern。
- mismatch 比例很小、接近阈值 → 先排累加顺序 / validator tolerance，勿直接归因本 pattern。

## 规避

正向写 kernel 的纪律：

1. **编译期按输出 dtype 选 round mode**：模板化 Cast 处用 `if constexpr` 分治，bf16 强制 `CAST_RINT`，fp16 留 `CAST_NONE`。
   ```cpp
   constexpr RoundMode roundMode =
       std::is_same<outType, bfloat16_t>::value ? RoundMode::CAST_RINT
                                                : RoundMode::CAST_NONE;
   Cast(dst, src, roundMode, count);
   ```
2. **默认 `CAST_RINT`**：与 IEEE 754 round-to-nearest-even 语义一致，最稳。除非算法明确要求 trunc/floor/ceil（如 MX-FP4 half→bf16 桥接的 `CAST_TRUNC` 是算法语义）。
3. **升精度方向不套本条**：bf16/half/fp8→fp32 升精度用 `UNKNOWN`/`CAST_NONE` 合法（`castTraitB162B32` 即如此），不要无脑全填 `CAST_RINT`。
4. **A5 MicroAPI 用 `CastTrait` 常量化**：把 round mode 编进 `constexpr CastTrait`，编译期定死，杜绝运行时误用。`castTraitB322B16`（fp32→bf16，`CAST_RINT`）与 `castTraitB162B32`（bf16→fp32，`UNKNOWN`）成对定义。
5. **迁移 fp16 实现到 bf16 时复查所有 cast 点**：fp16 的 `CAST_NONE` 经验不能直接复制到 bf16，逐个 cast 点按目标 dtype 重选 round mode。
6. **修复回归顺序**：先回跑原 FAIL 的 bf16 case，再回跑 all correctness；不要在 fp16 case PASS 后直接收。

## 关联优化技巧

- **X15-fp32-accumulate-cast-roundmode** — 本 pattern 的正向技术母簇。fp32 中间累加吸收溢出 + 末段按输出 dtype 选 round mode 一次性 cast 回去。X15 讲「为什么 fp32 bridge + round mode 分治」，本负优化讲「round mode 选错/省掉的具体崩法」。attention_update `decode_update.h:448` 是 X15 与本 pattern 的共同命中点。
- **X05-regbase-register-domain-microapi** — A5 regbase 的 `CastTrait{RegLayout, SatMode, MaskMergeMode, RoundMode}` 结构体机制。本 pattern 在 A5 的落地形态（`castTraitB322B16`/`castTraitHalf2Bf16`）即 X15 与 X05 的交集。
- **AC-034 fp32_epilogue_multiply_order**（负优化）— epilogue 多因子乘序。先排乘序（AC-034）再排 cast round mode（AC-011），mm2/epilogue 输出 cast 两点常同点出现。
- **AC-003 dtype_extension_bf16**（负优化）— bf16 扩展未分发。bf16 case 全 FAIL 时先排 AC-003（运行错误 `only supports float16`），再排本 pattern（垃圾值）；前者是分发缺失，后者是 cast 字段错。
