# AC-029 bias_fp32_preconvert_c2v_epilogue（C2V epilogue 的 BF16 bias 须先转 FP32）

## pattern 本质（根因）

Cube-Vector 融合（C2V）matmul 的 epilogue 在 AIV 侧把 cube L0C 的结果做反量化/激活/bias 加。当 matmul 主路径是 BF16、bias 也是 BF16 时，L0C fixpipe 出来的中间量是 fp32，**bias 必须先 cast 到 fp32 contiguous 后再 `Add` 进 fp32 累加点**——若直接拿 BF16 bias 与 fp32 中间量运算（或 bias 走 `DataCopyPad` 的 blockLen/偏移按 BF16 字节数算而 fp32 累加点按 MAlign 排布），会在两个层面出错：

1. **类型不匹配**：AIV 的 `Add(dst_local_fp32, bias_local_bf16)` 不存在，或隐式走错 round mode，得到垃圾值。
2. **偏移/长度错位**：bias 经 `DataCopyPad` 进 UB 时按 `biasDtypeSize`（BF16=2B）量 blockLen，而 fp32 累加点按 `MAlign`（4B 元素数）排布，`Add(dstFp32[idx*MAlign], dstFp32[idx*MAlign], biasTmp, blockLen/biasDataLen)` 的 blockLen/分母一旦与 `realDataCnt`（`biasCnt*MAlign`）不对齐，with-bias case 即 mismatch，no-bias case 不受影响。

判据特征：**no-bias 全过、with-bias 失败**；或 **only-first-wrapper-call 失败**（首块 bias 偏移尚未对齐时暴露）。这是 bias 路径专属故障，不是 Cube/B layout 问题。

修复正路（debug pattern 已验）：在 Python wrapper / pybind 边界把 BF16 bias 转 FP32 contiguous（`bias.to(torch.float32).contiguous()`）再让 AIV 消费；或在 kernel 内显式 `Cast(biasFp32, biasBf16, CAST_NONE)` 后再 `Add`。两者本质相同：**bias 与 fp32 累加点同型同排布**。

## 跨算子命中点

| 算子 | 类 | 命中分支 file:line | 失效模式 / 触发条件 |
|---|---|---|---|
| allto_all_all_gather_batch_mat_mul | mc2（AllToAll+AllGather+BatchMatMul 融合） | `op_kernel/allto_all_all_gather_batch_mat_mul_shard_h.h:897` `DataCopyPad(biasTmp, biasBaseGM[...], dataCopyInBiasParams, dataCopyInBiasPadParams)`；`:902-903` `if constexpr IsSameType<DataType1,bfloat16_t>` → `Cast(xCastTmp, xTmp, CAST_NONE, realDataCnt)`；`:906-911` `for index<biasCnt { Add(xCastTmp[index*MAlign], xCastTmp[index*MAlign], biasTmp, dataCopyInBiasParams.blockLen/biasDataLen) }`；`biasCnt`/`realDataCnt` 定义在 `allto_all_all_gather_batch_mat_mul.h:936-982`（`realDataCnt = biasCnt * MAlign` `:982`） | BF16 路径才进 Cast→Add 分支；`blockLen/biasDataLen` 分母按 bias dtype 字节数算，与 fp32 dst 的 `MAlign` 元素排布须严格一致，否则偏移错位；仅 `IsNeedBias` case 触发，no-bias 全过。非 arch22 shard 路径（`allto_all_all_gather_batch_mat_mul.h:995/1010-1020`）同构 |
| batch_mat_mul_reduce_scatter_allto_all | mc2（BatchMatMul→ReduceScatter→Add bias→AlltoAll） | `op_kernel/batch_mat_mul_reduce_scatter_allto_all.h:885` `DataCopyPad(biasTmp, biasGM[biasOffset], copyParamsBias, copyPadParamsBias)`；`:890-903` `if constexpr IsSameType<X_T,bfloat16_t>::value { Cast(rsOutCastTmp, rsOutTmp, CAST_NONE, ...) }` → `:896-899`/`:907-910` `Add(rsOutCastTmp[i*alignedH], ..., biasTmp, H)` → `:903` `Cast(rsOutTmp, rsOutCastTmp, CAST_ROUND, ...)` cast 回 bf16；`NEED_BIAS` constexpr 定义 `:53`/`:865` | BF16+NEED_BIAS 路径正是此 pattern 的 in-kernel 版（Cast FP32→Add bias→Cast 回）。bias mismatch 仅 NEED_BIAS 首块暴露，优先隔离 bias 路径（pybind 边界预转 FP32）而非动 Cube/B layout |
| fused_quant_mat_mul | nn-matmul（quant matmul + epilogue activation） | `op_kernel/fused_quant_mat_mul_swiglu.h:83-84` `biasMatmulType = MatmulType<GM, ND, biasType>`、`MatmulImpl<aType,bType,cType,biasMatmulType, CFG_MDL> mm`（bias 经 cube fixpipeline 消费）；`op_kernel/arch35/fused_quant_mat_mul.cpp:30` `#define DTYPE_BIAS float`（A5 默认强制 bias fp32）；A2A3 `op_kernel/fused_quant_mat_mul.cpp:40` `#define DTYPE_BIAS float` | 带 bias 的 BF16 场景。若 with-bias case mismatch（尤其首次 wrapper 调用），先在 pybind/wrapper 边界把 BF16 bias 转 FP32 contiguous 再让 Vector 消费，不要先动 Cube/B layout。A5 路径已强制 DTYPE_BIAS=float，BF16 bias 须在 wrapper 边界提前 cast |
| quant_batch_matmul_v3 | nn-matmul（quant batch matmul + dequant epilogue） | `op_kernel/quant_batch_matmul_v3_pertoken_opt.h:455` `CastBias2Fp32(biasFp32, computedAivN)`；`:461-463` `if biasDtype_==DT_BF16 { Cast(biasFp32, oriBiasBf16, CAST_NONE, computedAivN) }`；`:466-468` fp16 同；`:479-483` `CalBiasAdd` → `Add(dstLocalFp32[mIdx*computedAivN], dstLocalFp32[mIdx*computedAivN], biasFp32, computedAivN)`；调用点 `:540-558`（`PostUbProcess` 内 `CastBias2Fp32` → `:582-583 CalBiasAdd`） | qbmm bias INT32 vs BF16/FP32 路径。biasDtype_!=DT_INT32 才走 CastBias2Fp32（`:535`/`:582`）；BF16 bias 加上后 mismatch 应先转 fp32 连续再让 AIV 消费。这是本 pattern 的 in-kernel 落地范式（已正确实现，可作参照） |

## 判据信号

识别特征（同时满足多条即高度怀疑本 pattern）：

- **no-bias case 全 PASS，仅 with-bias case FAIL**：这是 bias 路径专属故障的强信号。
- **only-first-wrapper-call FAIL**：首块 bias 偏移尚未对齐时暴露，后续块凑巧对齐则过——典型 bias offset/blockLen 错位。
- mismatch 非零、`max_abs` 明显（不是 near-zero 相对放大，是数值错位/垃圾值）。
- 失败与 BF16 输入强绑定：fp16/fp32 输入路径不触发（因不进 `Cast(xCastTmp, xTmp)` 分支）。
- kernel 路径里 bias 直接以 BF16 形态参与 fp32 运算，或 `DataCopyPad` 的 `blockLen`/`biasDtypeSize` 与 fp32 累加点的 `MAlign` 元素数不一致。

排除信号（不是本 pattern，转其他）：

- 全 case FAIL（含 no-bias）→ bias 路径之外的问题，查 Cube/B layout / DataCopy / workspace（AC-008 / AC-017）。
- with-bias 也过、但 near-zero 上 `mismatch 0%` 仍 FAIL → AC-034 fp32_epilogue_multiply_order（乘序）。
- bias cast 出全 0 / 全最大值 → AC-011 cast_bf16_roundmode（round mode 错）。
- bf16 bias 数值正确但量化后 ±1 偏差 → AC-016 dynamic_pergroup_b_quant。

## 规避

1. **首选 wrapper 边界预转 FP32 contiguous**：在 pybind / Python wrapper 把 BF16 bias 提前 `bias.to(torch.float32).contiguous()` 再下发，让 AIV 全程只消费 FP32 bias。这是 debug pattern 验证过的稳定正路（sparse4to2 basic with-bias + general 23/23 全过）。
2. **in-kernel 落地须显式 CastBias2Fp32**：若 wrapper 边界不便改（如 ir-only / graph 路径不能改 attr dtype），在 kernel 内照 qbmm v3 `pertoken_opt.h:455-463` 范式落地——`Cast(biasFp32, biasBf16, CAST_NONE)` 后再 `Add` 进 fp32 累加点。round mode 用 `CAST_NONE`（无舍入信息丢失最小），不用 `CAST_ROUND`。
3. **核对 blockLen/偏移分母与 fp32 累加点排布一致**：`Add(dstFp32[idx*MAlign], ..., biasTmp, blockLen/biasDataLen)` 的 blockLen 须按 bias dtype 字节算、分母按 dst dtype 字节算；`realDataCnt = biasCnt * MAlign` 须与 `Add` 循环覆盖元素数严格相等（a2a2ag_bmm `shard_h.h:982`、bmmrs `batch_mat_mul_reduce_scatter_allto_all.h:873`）。
4. **隔离验证**：先把 bias 置零跑通 no-bias 路径，确认 Cube/B/layout 无误，再单独打 bias 路径；不要在 with-bias 失败时直接动 Cube/B layout。
5. **first-call 失败重点查 bias offset**：若 only-first-wrapper-call FAIL，bias 首块 `blockInnerOffset`/`offsetBias_` 与 `biasCnt`/`realDataCnt` 的对齐关系最可疑，不要怀疑后续块。
6. **不得借精度改语义**：预转 FP32 是让 bias 与累加点同型，不是改 bias 数学定义；不允许为绕过把 bias 折叠进 scale / weight。

## 关联技巧互引

- **AC-011 cast_bf16_roundmode（负优化）** — bf16/fp32 cast 的 round mode 选择。本 pattern 的 `Cast(biasFp32, biasBf16, ...)` 落地时同点出现 round mode 选择；bias cast 用 `CAST_NONE`（不二次舍入），与 AC-011 治 bf16 off-by-1 用 `CAST_RINT` 区分。先定 round mode 再定是否需 wrapper 边界预转。
- **AC-034 fp32_epilogue_multiply_order（负优化）** — 同为 C2V epilogue 失败现场。AC-034 是乘序导致 near-zero relative-only 放大（`mismatch 0%`），本条是 bias 类型/偏移错位（`mismatch` 非零 / 垃圾值）。先排本条（no-bias vs with-bias 隔离），再排 AC-034。
- **AC-016 dynamic_pergroup_b_quant（负优化）** — pergroup 动态量化。quant GMM/MoE 的 bias 与 dequant scale 同在 epilogue，bias cast 与 pergroup scale 计算常同点出现，先定 bias 类型/偏移（本条）再定 pergroup scale 边界。
- **X04-quant-fold-into-cube** — 量化折叠进 cube fixpipeline。fused_quant_mat_mul 的 bias 经 `MatmulImpl<..., biasMatmulType, CFG_MDL>` 直接进 cube fixpipeline（`swiglu.h:84`），是 bias 折叠进 cube 的范式；折叠路径下 bias dtype 由 `biasType` 模板决定，BF16 bias 须 wrapper 边界预转 FP32 才能进 fixpipeline 正确累加。
- **X15-fp32-accumulate-cast-roundmode** — fp32 累加 + cast round mode。本 pattern 的 fp32 累加点（`Add(dstFp32, biasFp32)`）是 X15 的命中点；bias cast round mode（`CAST_NONE`）与累加点 cast round mode（输出回 bf16 用 `CAST_ROUND`）须分别定。
