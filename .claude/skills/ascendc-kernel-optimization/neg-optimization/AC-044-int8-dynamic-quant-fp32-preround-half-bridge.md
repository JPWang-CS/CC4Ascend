# int8_dynamic_quant_fp32_preround_half_bridge (float→int8 经 half 桥须先 fp32 RINT)（AC-044）

> Cube/Vector 产出 fp32 动态量化结果后写 int8/FP8 cache，目标平台无 `float→int8` 直接 Cast，必须经 `float→half→int8`（或 `float→int16→half→int8`）half-bridge 两段式链路。若把缩放后**仍带小数**的 fp32 直接喂给 half 中转，会在整数 `.5` 边界附近发生**双重舍入**：half 把 `63.49` 收成 `63.5`，再 RINT 成 `64`，golden 是 `63`，单点 off-by-1。910B/dav_c220 上 `bit_exact_ratio>=0.99` 阈值下约 1.1% 边界元素命中即 FAIL。规避：缩放后先在 fp32 域 `CAST_RINT` 到整数，再过 half 桥——整数域 `[-127,127]` 内 half 可精确表示，二次 cast 不引入误差。

## pattern 本质（根因）

`float→int8` 在 dav_c220/A2A3 上无可靠直接 Cast，量化写 cache 必走中间 dtype 桥接：

```text
scale = amax(abs(Y)) / 127
q = round(Y / scale)
q = clamp(q, -127, 127)
out = cast(q, int8)
```

可行链路常见有两种：

- `float → half → int8`（910B basic 可过，general 在 `.5` 边界失败）
- `float → int16 → int8`（编译可过或表面可写，dav_c220 运行时产垃圾——本 pattern 的反例路线之一）

根因是**半精度中间表示的舍入边界**：fp32 → half 的精度收窄本身是一次舍入（half mantissa 10 bit，最接近偶数）。若 fp32 值 `63.49` 已带小数，half 把它收成 `63.5`（最接近的 half 可表示值），后续 `half→int8 RINT` 再收成 `64`，与 golden `round(63.49)=63` 偏差 1。

```text
63.49 (fp32) -> half ≈ 63.5 -> int8 RINT -> 64
golden       -> round(63.49)             -> 63   off-by-1
```

数学根因不在算法语义，在**两次舍入的耦合**：fp32→half 与 half→int8 是两条独立 round-to-nearest 路径，对小数部分 `.4x`~`.5x` 的值，两次独立舍入可叠加成 off-by-1。规避核心：**在进入 half 之前把 fp32 强制 RINT 到整数域**，整数 `[-127,127]` 全部是 half 的精确可表示值，第二次 cast 不舍入，双舍入被消除。

FP8 比 int8 更敏感：FP8 动态范围更窄（E4M3 max=448，E5M2 max=57344），量化步长更细，边界元素密度更高，单 pass `x→fp8` 在 FP8 边界附近 off-by-1 概率显著高于 int8，故 FP8 路径同样要求两函数式（InvScale 写 fp32 中间 buffer，Quant 读 fp32 buffer），数值在 fp32 域完整保留，不经 half 桥。

反例路线（编译过、运行垃圾）：

- `float→int8` 直接 Cast：910B 无此 dtype pair（即使 950 也需文档+真机验证才用）。
- `float→int16→int8`：int16→int8 cast 在 dav_c220 运行时产出垃圾值（不是 off-by-1，是整片错位），编译期不报错。除非 API 文档明确列出该 pair 支持，否则勿用。

## 跨算子命中点

### attention 类

| 算子 | 命中分支 file:line | 失效模式 |
|---|---|---|
| indexer_quant_cache（KV-cache in-place 动态量化 + scatter，MX-FP8 路径） | `arch35/indexer_quant_cache_base.h:233-234` InvScale 阶段先写 fp32 中间 buffer `StoreOutputData<float>(yLocalAddr, y0/y1, ...)`（数值 fp32 域完整保留）；`:310-314` Quant 阶段 `LoadInputData<float>(y, yLocalAddr,...)` → `Mul(y, y, invScale)` → `StoreOutputData<TY>` 读 fp32 buffer 再 cast（两函数式 InvScale→Quant 分离）。Cast trait 显式选 `castTraitB162B32Even`/量化 trait，不经 half 桥 | 负优化：若有人为省 UB 把 `yFp32Buf`（yLocal）删了改成 `x→fp8` 单 pass，因 FP8 范围更窄（448/57344）边界元素密度更高，在 fp8 边界附近 off-by-1 概率显著高于 int8。当前已规避（两函数式 + fp32 中间 buffer） |

### MC2 类

| 算子 | 命中分支 file:line | 失效模式 |
|---|---|---|
| moe_distribute_combine（AllToAllV 通信 + token 整合，window-based 点对点通信） | `moe_distribute_combine.h:414` scale 计算 `Cast(scaleDivLocal_, reduceMaxFloatTensor_, CAST_RINT, scaleNum_)`（fp32 先 RINT）；`:420` `Cast(fp16CastTensor_, winTpSendCountFloatTensor_, CAST_RINT, axisH_)`（fp32→half 经 CAST_RINT 预舍入）；`:422` `Cast(castLocal_, fp16CastTensor_, CAST_RINT, axisH_)`（half→int8）；反量化 `:549` `Cast(src, absFloatTensor_, CAST_RINT)` | 负优化：若把 `:420`/`:422` 的 `CAST_RINT` 改 `CAST_NONE`（half 目标看似合法）或去掉 fp32 预舍入，`.5` 边界双舍入致 int8 off-by-1，通信后反量化累加误差放大。当前 `:414`/`:420`/`:422` 三点全用 `CAST_RINT` 正确规避双舍入 |

### nn-matmul 类

| 算子 | 命中分支 file:line | 失效模式 |
|---|---|---|
| rotate_quant（rotation matmul + 动态量化融合；A2A3=per-token symmetric int4/int8 quant） | `op_kernel/rotate_quant.h:318` `Cast(absTmp.ReinterpretCast<int16_t>(), absTmp, CAST_RINT, ubNums)`（fp32→int16 先 RINT 到整数）；`:320` `Cast(absTmp.ReinterpretCast<half>(), absTmp.ReinterpretCast<int16_t>(), CAST_ROUND, ubNums)`（int16→half）；`:335` `Cast(outLocal, absTmp.ReinterpretCast<half>(), CAST_TRUNC, ubNums)`（half→int8）。小 M/N==K marginal shape 易触发 | 负优化：若直接 `float→int8`（910B 无此 pair）或 `float→int16→int8`（int16 cast 运行时垃圾），编译过但结果错。当前正确走 `float→int16→half→int8` 且 fp32 先 RINT。debug 历史：DumpTensor 证明 Cube `Y_ws` 与 golden `Y_rot` 完全一致、scale 也 PASS，错误锁定在 Vector quant cast chain；改 fp32 RINT 预舍入后 general 16/16 连续两次 PASS |

### PoseEmbedding 类

| 算子 | 命中分支 file:line | 失效模式 |
|---|---|---|
| ai_infra_kv_rms_norm_rope_cache（RMSNorm+RoPE+KV-cache write 融合，可选静态/动态量化写 INT8/FP8 cache） | A5 Regbase `arch35/ai_infra_kv_rms_norm_rope_cache_regbase_base.h:28-58` constexpr CastTrait 表（`CAST_FP32_TO_INT16{CAST_RINT}`@44-46 / `CAST_INT16_TO_FP16{CAST_ROUND}`@48-50 / `CAST_FP16_TO_INT8{CAST_TRUNC}`@32-34 / `CAST_FP32_TO_FLOAT8{CAST_RINT}`@52-54）；`:278-280` int8 量化 `Cast<int16_t,float,CAST_FP32_TO_INT16>` → `Cast<half,int16_t,CAST_INT16_TO_FP16>` → `Cast<int8_t,half,CAST_FP16_TO_INT8>`（分支入口 `:273`） | RMSNorm fp32 结果 ×scale 后走 `int16→half→int8` 半桥，`.5` 边界双舍入致 off-by-1。当前 kernel 已用 constexpr CastTrait 表显式 `CAST_RINT`（fp32→int16）缓解（int16 域整数 half 可精确表示）。负优化：若新增 quant 变体未走该表（手写 Cast 不带 RINT）会命中。A2A3 量化路径（`b16_mtp_quant.h`/`b16_pa_blk_nz_quant.h`）同理需查 |

## 判据/信号

命中本 pattern 的识别特征（同时满足即高度怀疑）：

- Cube 输出与 scale 都正确（DumpTensor 逐层对拍 PASS），最终 int8/FP8 `y` 出现约 1% off-by-1。
- fatal error 数为 0，所有错误 `abs<=1`，但 `bit_exact_ratio < 0.99`。
- 小 M 或 N==K 的 marginal shape 更易触发（边界元素占比更高）。
- `float→half→int8` basic PASS、general FAIL；失败集中在 `.5` 边界附近。
- `float→int16→int8` 编译过，运行结果是垃圾（非 off-by-1，是整片错位）——这是反例路线，不是双舍入，但常被误用替代。
- cast 链中 fp32→half 那一步 RoundMode 是 `CAST_NONE`（half 目标看似合法）而非 `CAST_RINT` → 嫌疑命中。

排除信号（不是本 pattern，转其他）：

- 误差是极大垃圾值（指数域错位）→ AC-011（bf16 roundmode 缺失）或 cast dtype pair 不支持（如 `float→int16→int8` 反例）。
- 大面积 mismatch、`abs>>1` → 先用 DumpTensor 分层确认 Cube output / scale / cast chain / DataCopyPad 写回，不要直接归因双舍入。
- bf16 输出 case 全垃圾而 fp16 正常 → AC-011 bf16 roundmode。
- reference 是 CPU IEEE 精确除法 → 先核对 golden 语义，勿机械套用 NPU reciprocal 路径。

## 规避

正向写 kernel 的纪律：

1. **fp32 缩放后先 RINT 到整数再过 half 桥**：
   ```cpp
   AscendC::Muls(yFp32, yFp32, invScale, count);
   AscendC::Cast(yFp32, yFp32, AscendC::CAST_RINT, count);   // fp32 域先 RINT 到整数
   AscendC::Cast(tmpHalf, yFp32, AscendC::CAST_RINT, count); // 整数域 half 可精确表示
   AscendC::Cast(outI8, tmpHalf, AscendC::CAST_RINT, count);
   ```
2. **整数域 `[-127,127]` 是 half 的精确子集**：第二次 cast（half→int8）不舍入，双舍入被消除。这是本 pattern 的数学核心。
3. **FP8 路径走两函数式 + fp32 中间 buffer**：InvScale 阶段把数值完整写 fp32 buffer，Quant 阶段读 fp32 buffer 再 cast。不要为省 UB 改成 `x→fp8` 单 pass——FP8 范围更窄，边界元素密度更高，off-by-1 概率显著高于 int8。
4. **不要用 `int16→int8` 作为替代路线**：除非 API 文档与真机验证都证明该 dtype pair 在目标 SoC 支持（dav_c220 不支持，运行时产垃圾）。
5. **A5 MicroAPI 用 constexpr CastTrait 表**：把 RoundMode 编进 `CastTrait{RegLayout, SatMode, MaskMergeMode, RoundMode}` 常量，编译期定死（regbase_base.h:28-58 范式），杜绝新增 quant 变体时手写 Cast 漏 RINT。
6. **kernel edit 后 clean rebuild**：或验证 `.so mtime > source mtime`；`${VALIDATE_PRECHECK}` 直接导入已有 extension 不能替代构建（stale binary 假 FAIL 是常见干扰）。
7. **修复回归顺序**：先回跑原 FAIL 的 general case（含 `.5` 边界 marginal shape），再回跑 all correctness；不要在 basic PASS 后直接收。

## 关联优化技巧

- **AC-011 cast_bf16_roundmode**（负优化）— bf16 目标必须显式舍入。本 pattern 是 int8/FP8 目标经 half 桥的双舍入，AC-011 是 bf16 目标 cast 字段缺失的垃圾值。两者常在同一 cast 链相邻点出现（如 moe_distribute_combine 的 `:420` 本 pattern 与 bf16 输出 AC-011），但根因不同：AC-011 是字段缺失致硬件未定义路径，AC-044 是字段合法但双舍入致边界 off-by-1。
- **AC-034 fp32_epilogue_multiply_order**（负优化）— epilogue 多因子乘序的相对误差。先排乘序（AC-034）再排 cast 双舍入（AC-044），量化 epilogue 缩放+cast 两点常同点出现。
- **X15-fp32-accumulate-cast-roundmode**（正向母簇）— fp32 中间累加吸收溢出 + 末段按 dtype 选 round mode 一次性 cast。本 pattern 是 X15 在 int8/FP8 动态量化路径的具体落地（fp32 RINT 预舍入是 X15 的子规则）。
- **AC-019 vcv_1c2v_tile_split_dynamic_quant**（负优化）— 动态量化 tile 切分。若量化路径同时命中 tile 切分与本 pattern，先排 tile 切分（结构 correctness），再排 cast 双舍入（精度 correctness）。
