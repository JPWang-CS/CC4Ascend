# datacopypad_blocklen_byte_alignment（P_datacopypad_blocklen_byte）

> 本文件补全 P_datacopypad_blocklen_byte（AC-008 同 pattern）在三个算子上的命中点——`chunk_gated_delta_rule`（arch22 走 GM workspace 布局、arch35 走 UB/寄存器驻留，非对齐 dk/dv/尾 chunk 在 arch22 用 srcGap+padding 处理）、`moe_re_routing`（A5 Regbase 全程 DataCopyPad 字节粒度，FP4 时 tokenSizeOrigin 奇数强制 tokSclFactor=1 规避 byte 跨界）、`mhc_pre_backward`（反向梯度全程 DataCopyPad，blockLen 多为 sizeof(P)*N / sizeof(T)*copySizeD，D 非 64 对齐触发 tiling 拒绝）。与 AC-008（同 pattern 的跨算子总览，覆盖 gmm/attention/mc2/moe/nn-matmul/mhc/posembedding 20+ 算子的经典写回丢字节形态）互补：AC-008 讲"blockLen 整数除截断致尾行静默丢失"的经典写回负优化，本文件讲三个**变体形态**——(1) arch22-vs-arch35 state 数据流的搬运对齐契约随驻留位置变化、(2) FP4 packed byte 布局下字节级对齐决定批量搬运可行性、(3) tiling 时而非运行时提前拒绝非对齐 shape。判别性指纹仍是"非 32B 对齐 shape 才失败 + 误差集中尾行/尾 token"，但触发点从"写回丢字节"扩展到"驻留位置切换"、"FP4 byte 跨界"、"tiling 拒绝"。

## pattern 本质（什么失效、为什么——硬件/算法根因）

失效根因与 AC-008 同源——MTE2/MTE3 搬运路径的**字节粒度对齐契约**（blockLen 按 32B datablock 或 byte 计、srcGap/dstGap 字节语义、硬件 burst 对齐）。本文件三个变体的特殊点：

1. **`chunk_gated_delta_rule` 的对齐契约随 arch22→arch35 切换**。state（hidden state h、attn 逆矩阵等）在 arch22 经 GM workspace 中转（`tiling.cpp:147-148` highState_，kernel 无条件推进 GM offset），故 dk/dv/尾 chunk 的搬运必须走完整 DataCopyPad 字节粒度 + srcGap+padding 处理非对齐尾（stage1 `DataCopyInBf16WithStride`）；arch35 改为 UB/寄存器驻留（state 不经 GM workspace），省一次 GM 往返同时把"非对齐尾 chunk 写回 GM"的对齐风险挪到 stage 边界一次性处理。arch22 workspace 布局下若误把 blockLen 当行数/块数而非字节，非对齐 dk/dv 尾 chunk 会丢字节或错位。

2. **`moe_re_routing` 的 FP4 byte 跨界规避**。A5 Regbase 路径所有 CopyIn/CopyOut/CopyOutIndex 均用 `DataCopyPad + DataCopyExtParams`（`r_regbase.h:240-242,255-260,276-278,283-288`），blockLen=rows*tokenSize*sizeof(T) 字节粒度。FP4 时 `sizeof(T)=1`（int8_t 承载两 FP4 元素），若 `tokenSizeOrigin`（单 token FP4 元素数）为奇数，则 token 起始 byte 落在"两元素 packed 中第二个"，跨 token 边界的批量搬运会 byte 错位。代码强制 `tokSclFactor=1`（`r_regbase.h:184-187`）退化为逐 token 搬运，正是为规避此字节对齐问题——牺牲批量换正确性。

3. **`mhc_pre_backward` 的 tiling 时拒绝**。反向梯度全程大量 DataCopyPad，blockLen 多为 `sizeof(P)*N` 或 `sizeof(T)*copySizeD` 字节。对齐契约要求 D 须 64 对齐保证 `copySizeND*D` stride 对齐，V2 输出 gradX 的 `dstStride=(nD_-copySizeND)*sizeof(T)` 也依赖 D 对齐。与 AC-008 典型形态（运行时静默丢字节）不同：本变体把对齐约束提到 tiling 时——D 非 64 对齐直接触发 `ValidateShapeParams:177` tiling 拒绝，**非运行时错**。即"对齐错被前置拦截，不会静默写坏数据"。

硬件层面：三者都是 MTE2/MTE3 搬运的字节对齐契约，**不涉及跨核同步、不涉及 fence**。算法层面：非 32B 对齐 shape 才失败（FP4 奇数 tokenSizeOrigin、非 64 对齐 D、非对齐 dk/dv 尾 chunk）的判别性指纹三变体都成立。

## 跨算子命中点（算子|类|命中分支 file:line|失效模式）

| 算子 | 类 | 命中分支 file:line | 失效模式 |
|---|---|---|---|
| chunk_gated_delta_rule | attention（chunked linear-attention / gated delta rule；CV-fusion，AIC+AIV 1:2 paired） | stage1 `DataCopyInBf16WithStride`（arch22 workspace 布局 vs arch35 UB/寄存器驻留）；非对齐 dk/dv/尾 chunk 用 srcGap+padding 处理；arch22 state 经 GM workspace `tiling.cpp:147-148` highState_，arch35 不经 GM workspace | arch22 布局下若误把 blockLen 当行数/块数而非字节，非对齐 dk/dv 尾 chunk 丢字节或错位；arch22→arch35 切换时对齐契约随驻留位置变化须重审 CopyIn/CopyOut 字节粒度 |
| moe_re_routing | moe | A5 Regbase 全程 DataCopyPad + DataCopyExtParams CopyIn/CopyOut/CopyOutIndex（`r_regbase.h:240-242,255-260,276-278,283-288`）；FP4 时 sizeof(T)=1（int8_t）且 tokenSizeOrigin 奇数强制 tokSclFactor=1（`r_regbase.h:184-187`） | 已规避：DataCopyPad 字节粒度 blockLen=rows*tokenSize*sizeof(T) 规避整数除截断；FP4 tokenSizeOrigin 奇数时 token 起始 byte 落 packed 元素第二位致跨 token 批量搬运 byte 错位，强制 tokSclFactor=1 逐 token 搬运规避——负优化：误改回 tokSclFactor>1 会复现 byte 错位 |
| mhc_pre_backward | mhc（Manifold-Constrained Hyper-Connections，反向梯度算子；Regbase/MicroAPI + Cube-Vector 融合 1C2V 范式） | 全程大量 DataCopyPad，blockLen 多为 sizeof(P)*N 或 sizeof(T)*copySizeD；V2 输出 gradX dstStride=(nD_-copySizeND)*sizeof(T)；tiling 校验 `ValidateShapeParams:177` | D 非 64 对齐触发 tiling 拒绝（非运行时错）：D 须 64 对齐保证 copySizeND*D stride 对齐；blockLen 字节粒度本身正确，对齐约束被 tiling 前置拦截，不静默写坏数据；调 tiling 放宽 D 对齐须同步验所有 DataCopyPad 写回点 blockLen 仍 32B 对齐 |

> 命中点说明：file:line 取自 manifestations 与 trace 锚点（`r_regbase.h:240-242,255-260,276-278,283-288`、`r_regbase.h:184-187`、`ValidateShapeParams:177`、`tiling.cpp:147-148`）。`chunk_gated_delta_rule` stage1 具体写回行数须在 `chunk_gated_delta_rule_stage1.h` 的 CopyIn/CopyOut DataCopyPad 调用点按"dk/dv 尾 chunk blockLen 是否字节粒度 + srcGap 是否补齐"复核。覆盖 3 算子（attention / moe / mhc），与 AC-008（20+ 算子）合起来无重叠。

## 判据/信号（怎么识别——错误码/现象/精度特征）

精度特征（强信号）：

- **整齐 shape 全过、非整齐 shape 失败**：`chunk_gated_delta_rule` 看 dk/dv 是否 32B 对齐；`moe_re_routing` 看 FP4 tokenSizeOrigin 是否奇数；`mhc_pre_backward` 看 D 是否 64 对齐。
- **误差集中在最后几行/尾 token**：`chunk_gated_delta_rule` 非对齐 dk/dv 尾 chunk 错位；`moe_re_routing` FP4 奇数 tokenSizeOrigin 跨 token byte 错位（错位按 packed pair 规律）；`mhc_pre_backward` 因 tiling 前置拒绝，无运行时精度现象（直接 EZ 报错或 shape 被 tiling 拒）。
- **arch 切换前后行为不一致**：`chunk_gated_delta_rule` arch22 workspace 布局下命中、arch35 UB 驻留下规避，是本变体判别性信号。

排除信号（不是本 pattern）：

- `mhc_pre_backward` D 非 64 对齐被 tiling 拒（`ValidateShapeParams:177`）→ 是本 pattern 的 tiling 前置拦截形态，**非运行时错**；若 D 已 64 对齐仍错 → 查数学公式、反向梯度链路，不属本 pattern。
- `moe_re_routing` FP4 偶数 tokenSizeOrigin 即错 → 查 FP4 packed 偏移（CalTokenOffset `r_regbase.h:99-109`），非 byte 对齐问题；本 pattern 仅 FP4 奇数 tokenSizeOrigin 触发。
- `chunk_gated_delta_rule` arch22+arch35 都错、与 workspace 布局无关 → 查 stage1 求逆/前代数学（X32），非搬运对齐；本 pattern 仅 arch22 workspace 布局下、非对齐 dk/dv 尾 chunk 命中。
- 反向算子梯度跨多 task 不规则稀疏 mismatch → AC-012（多 task pipeline drain），非本 pattern 的尾行集中丢失。

判别要点：先确认是否非 32B 对齐 shape 才失败（FP4 奇数 tokenSizeOrigin / D 非 64 对齐 / 非对齐 dk/dv）；再确认误差是否集中尾行/尾 token 或被 tiling 前置拒绝；`chunk_gated_delta_rule` 额外验 arch22 命中、arch35 规避——三者皆符即本 pattern。

## 规避（怎么写 kernel 不踩——正向建议）

### 通用（三变体共通的 DataCopyPad 字节粒度规则）

1. 所有非整齐搬运用 `DataCopyPad + DataCopyExtParams`，blockLen 直接表达实际字节（`rows*tokenSize*sizeof(T)`），不写 `blockLen = rows*sizeof/32` 整数除。srcStride/dstStride 单位与 API 重载一致（DataCopyExtParams 按 byte/32B datablock，视具体签名）。
2. 尾 chunk / 尾 token 单独处理：主体 32B burst + tail 单独 per-row burst 两段，或全程 DataCopyPad 字节粒度兜底。srcGap+padding 显式补齐非对齐尾（`chunk_gated_delta_rule` arch22 布局模板）。
3. 写回前 `Duplicate(buf, 0, padCount)` 显式清 padding，使 32B 对齐多写出的字节是已知值。

### 变体专属

4. **`chunk_gated_delta_rule` arch22→arch35 切换**：state 数据流从 GM workspace（arch22）切到 UB/寄存器驻留（arch35）时，须重新审计所有 CopyIn/CopyOut 的 blockLen 字节粒度——arch22 多一次 GM 往返、非对齐 dk/dv 尾 chunk 在 GM 边界处理；arch35 省 GM 往返、对齐风险移到 stage 边界一次性处理。切换不可只改驻留位置不动搬运契约。
5. **`moe_re_routing` FP4 byte 跨界**：`sizeof(T)=1`（int8_t 承载两 FP4）下，tokenSizeOrigin 奇数 → 单 token 起始 byte 落 packed pair 第二位，跨 token 批量搬运 byte 错位。保留 `tokSclFactor=1`（`r_regbase.h:184-187`）逐 token 搬运规避；偶数 tokenSizeOrigin 可恢复批量。不可为性能把奇数路径改回批量。
6. **`mhc_pre_backward` tiling 前置拒绝**：D 须 64 对齐的约束写在 tiling 校验（`ValidateShapeParams:177`），是正确性兜底——放宽校验前必须同步验所有 DataCopyPad 写回点 blockLen 仍 32B 对齐、V2 输出 gradX dstStride=(nD_-copySizeND)*sizeof(T) 不越界。tiling 拒绝优先于运行时静默错。

### 不要这样修

7. **不靠"输入恒对齐"兜底**：`mhc_pre_backward` D 非 64 对齐在真实模型（D 非完整 64 倍数）会触发，tiling 校验是必须的；`moe_re_routing` FP4 奇数 tokenSizeOrigin 在真实 MoE 配置会出现，tokSclFactor=1 必须保留。对齐逻辑必须写进 kernel/tiling，不依赖输入约束。
8. **不把 arch22→arch35 切换当纯性能优化**：`chunk_gated_delta_rule` state 驻留位置切换牵动搬运对齐契约，省 GM 往返的同时必须重审 DataCopyPad blockLen 字节粒度，否则非对齐 dk/dv 尾 chunk 在新布局下复现丢字节。
9. **不把 FP4 当普通 int8 处理**：FP4 两元素 packed 1 byte，偏移（`r_regbase.h:99-109` CalTokenOffset）与搬运 tokenSizeOrigin 奇偶决定 byte 是否跨界，普通 int8（1 元素/byte）无此问题。

### 验证纪律

10. 修复后优先复验非对齐 case：`chunk_gated_delta_rule` dk/dv 非 32B 对齐、`moe_re_routing` FP4 tokenSizeOrigin 奇数、`mhc_pre_backward` D 边界（恰 64 对齐 / 64 对齐-1 / 64 对齐+1）。不能只验整齐 shape。
11. `chunk_gated_delta_rule` arch22 与 arch35 两条路径分别验，确认切换后行为一致。

## 关联优化技巧（与哪些 techniques/ 技巧相关，互引）

- **AC-008 datacopypad_blocklen_byte_alignment（同 pattern 总览）**：本文件是其变体补全。AC-008 覆盖 gmm/attention/mc2/moe/nn-matmul/mhc/posembedding 20+ 算子的经典"blockLen 整数除截断致尾行静默丢失"写回形态；本文件补 `chunk_gated_delta_rule`（arch22→arch35 驻留位置切换牵动搬运对齐契约）、`moe_re_routing`（FP4 byte 跨界决定批量搬运可行性）、`mhc_pre_backward`（tiling 时前置拒绝非对齐 shape）三个变体。判别按"非 32B 对齐 shape 才失败 + 误差集中尾行/尾 token"统一指纹；形态按触发点（写回丢字节 / 驻留位置切换 / FP4 byte 跨界 / tiling 前置拒绝）区分。
- **X32 state-timestep-serial-chunked（techniques/）**：`chunk_gated_delta_rule` 的 arch22 GM workspace（`tiling.cpp:147-148` highState_）vs arch35 UB/寄存器驻留是 X32 state 数据流优化的核心。本 pattern 讲驻留位置切换牵动的搬运对齐契约风险，X32 讲 state 数据流的性能收益——两者叠加：做 arch22→arch35 切换（X32）时必须同步审 DataCopyPad blockLen 字节粒度（本 pattern）。
- **X05 regbase-register-domain-microapi（techniques/）**：`moe_re_routing` A5 Regbase 路径全程 DataCopyPad 字节粒度搬运（`r_regbase.h:240-242 / 276-278`）是 X05 范畴。本 pattern 讲该搬运契约下 FP4 byte 跨界的规避（tokSclFactor=1），X05 讲 Regbase/MicroAPI 范式本身——FP4 路径的对齐规避是 X05 范式下的正确性约束。
- **AC-036 datacopy_transport_contract_units**：上位 pattern，统一覆盖 DataCopy/Fixpipe 参数单位（块/字节）与 valid/aligned extent 混用。本 pattern 是 AC-036 在"blockLen 字节对齐截断 + FP4 byte 跨界 + arch 切换搬运契约"维度的具体化。
- **AC-026 int8_sub32b_datacopypad_ub_row_padding**：本 pattern 的对偶面（读入侧）。AC-008/本文件是写回侧字节截断，AC-026 是读入侧 sub-32B 行 UB padding。`chunk_gated_delta_rule` arch22 workspace 布局下 CopyIn（读入）若 sub-32B 也命中 AC-026，须与写回侧分别处理。
