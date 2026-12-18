# AC-052 低精度大 N 归约 golden 参考溢出 → INVALID_REFERENCE（AC-052）

## pattern 本质（根因）

归约把很多元素求和成标量或小张量时，**中间和的动态范围受累加 dtype 限制**，与每元素数值大小无关：

- fp16 max = **65504**；bf16 max ≈ **3.4e38**；fp32 更大。
- 中间和 ≈ **N × 每元素量级**。当 `N × 量级 > dtype_max` → Inf/NaN。

当 case 声明为 **fp16**（动态范围窄）、且含一个**大 N 的归约**（cross_entropy/logsumexp/softmax 的 mean/sum、RMSNorm 的 Σx²、MC2 combine 的 topK 累加、conv1d 反向的 gradWeight 累加），按 case 真实 dtype 计算的 golden 参考会在**归约求和那一步溢出成 Inf**，即便输入范围只有 ±0.1 也照样溢——因为溢出发生在逐元素乘之后的**求和**，不在逐元素运算。

核心根因是 **dtype 动态范围**，不是「数值大不大」：

- 真实结果**有限**：kernel 若按规范用 **fp32 中间累加**（CastPow/Mul 升 fp32 → `ReduceSum<float>` → 末段 cast 回 DT）会算出正确有限值。
- golden 若用 fp16 中间累加 → Inf；正确 kernel 对上 Inf 参考 → 阶段三真机报 `INVALID_REFERENCE` / `[submetrics] out:INVALID:CPU reference contains NaN or Inf`，`bad=0/N`（**kernel 输出本身没错，是参考值非有限**）。
- 症状是**流程级**：case 混过阶段零（合法门只查抛异常）→ 白跑数小时 codegen → 阶段三才暴雷 → `stopped_out_of_scope` 卡死。

判定性质：**这是 case/golden 精度契约问题，不是 kernel bug**。禁止改 kernel、放宽精度阈值、或动 golden/evaluator 来"修"它。修复在 case 层（大 N 归约不配 fp16，用 bf16/fp32 或压 N）与门层（合法门接住 golden 返回值断言有限）。本负优化文件记录的是「kernel 侧如何正确预防」——即任何大 N 归约路径**必须 fp32 中间累加**，否则即便 golden 也 fp32 累加，kernel 自身也会因窄 dtype 累加溢出而错。

边界：bf16/fp32 大 N 归约不触发（range 足够）；小 N 的 fp16 归约也不触发（`N × 量级 < dtype_max`）。A2A3 与 A5 行为一致（IEEE-754 动态范围是 dtype 性质，非架构）。A5 量化路径另需 `SetCtrlSpr<60>` 关溢出饱和模式，避免 cast/量化中间步骤被硬件饱和截断——这是 A5 独有的同族预防。

## 跨算子命中点

| 算子 | 类 | 命中分支 file:line | 失效模式 |
|---|---|---|---|
| masked_causal_conv1d_backward | attention（因果卷积反向，gradWeight 跨 B×N 累加大 N 归约） | `masked_causal_conv1d_backward.h:83` `LocalTensor<float> gwAccF32_[kW]`（fp32 累加器，非 DT）；`:180-199` 三路 `gwAccF32_[0..2]` 映射到 tmpBuf；`:282/:302/:322` 二进制 ws 树 `ReduceSum<float, Pattern::Reduce::RA, true>(sumUb, p{0,1,2}Ub, srcShape, false)`；`:455/:459/:463` 跨 B 末段 `ReduceSum<float>` 再 cast 回 DT 写 GM | 预防式正确：累加全程 fp32。若把 `gwAccF32_` 改回 DT（fp16）累加器、或把 `ReduceSum<float>` 降级为 `ReduceSum<half>`，大 B/N case 中间和超 65504 → kernel 自身溢出 Inf（不止 golden）。fp16 case 的 golden 仍可能溢出 → `INVALID_REFERENCE`，此为 case 层契约 bug 非 kernel bug |
| moe_distribute_combine_v2 | MC2（AllToAllV 通信 + combine 对每 token 在 K(topK) 维累加 `expertScales * ataOut`） | `v2.h:238` `rowTmpFloatBuf_`/`reduceFp32Buf_`（fp32 中间累加缓冲） | combine 对每 token 累加 K 个 expert 贡献。kernel 用 fp32 中间累加（v2.h:238）算出正确有限值。若测试 case 声明 fp16 累加 golden，K 大、scale 大 → golden 溢 Inf → `INVALID_REFERENCE`，非 kernel bug；golden 须改 fp32 累加。kernel 侧若误把 `rowTmpFloatBuf_` 降回 fp16 buf，大 K case 自身溢出 |
| moe_init_routing_v3 | moe（routing：sort expert_idx + gather x + 可选量化 + tokens count/cumsum） | `moe_v3_common.h:34` `constexpr int8_t OVERFLOW_MODE_CTRL=60`；`_apt.cpp:188` 入口 `GetCtrlSpr` 读原始 overflow mode；量化 kernel 内 `SetCtrlSpr<OVERFLOW_MODE_CTRL,OVERFLOW_MODE_CTRL>(0)` 临时关饱和（`moe_v3_gather_fp8_group_quant.h:317`）；`_apt.cpp:265/:293/:308/:652` 出口恢复 | A5(arch35) 量化 gather kernel（mxfp8/fp8_perblock/fp8_group_quant/hif8_pertoken/hif8_pertoken/mxfp4/gather_out_mxfp8）。若 golden 用饱和语义而 kernel 关饱和 → mismatch，与本 pattern 同族（动态范围控制）；同时 cast float→bf16 必须 `CAST_RINT` 非 `CAST_NONE`（AC-011），量化路径 Cast roundMode 须显式。预防：入口读/出口恢复 overflow mode 不省 |
| kv_rms_norm_rope_cache | posembedding（RMSNorm + RoPE 双路 + scatter-update KV cache，RMSNorm 的 Σx² 是大 N 归约 Dv=512） | `recompute.h:115-146` `CastPowVF→fp32→ReduceSum<float>`（fp32 中间累加）+ `SetCtrlSpr<60>` 关溢出模式 | RMSNorm Σx² 当 N=Dv=512，fp16 case 中间和易超 65504。arch35 已用 fp32 中间累加（recompute.h:115-146）+ `SetCtrlSpr<60>` 规避。fp16 case 报 `INVALID_REFERENCE` 先查 golden 是否也 fp32 累加，勿误判 kernel bug。kernel 侧若把 `CastPowVF` 目标降回 fp16、或 `ReduceSum<float>` 降级，Dv 大 case 自身溢出 |

## 判据/信号

命中本 pattern 的识别特征（同时满足即高度怀疑）：

- 阶段三真机报 `INVALID_REFERENCE` / `out:INVALID:CPU reference contains NaN or Inf`，`bad=0/N`——**kernel 输出本身没错，是参考值非有限**。
- 输入范围很小（如 ±0.1）也照样 NaN——溢出不在逐元素乘/matmul（logits 有限），在**归约的求和**那一步。
- 换成 bf16/fp32 的同形状 case 完全正常；同套件更大 N 但 bf16 的 case 也安然无恙——直接证明是 dtype-range 而非数值大小问题。
- 仅 fp16 case 触发，bf16/fp32 case 不触发。
- 症状是流程级：case 混过阶段零 → 白跑数小时 codegen → 阶段三才暴雷 → `final_status=stopped_out_of_scope`。

kernel 侧自溢出（非 golden 问题）的子信号：

- kernel 内归约累加器 dtype 不是 fp32（`LocalTensor<half>` 累加器、`ReduceSum<half>`），大 N case 结果 Inf——这是 kernel bug，不是 case 契约问题，须把累加器升 fp32。
- A5 量化路径输出在 fp16 case 全片垃圾值或饱和截断——查 `SetCtrlSpr<60>` 是否在入口/出口正确配对（`_apt.cpp:188` 读 / `:265/:293/:308/:652` 恢复）。

排除信号（不是本 pattern，转其他）：

- 误差是小幅 round 边界 ±1 / `1e-6` 量级 → 乘序问题（AC-034）或 cast round mode（AC-011）。
- bf16 case 全报运行错误 → AC-003 dtype 扩展未分发，不是本 pattern。
- kernel 输出本身就 NaN/Inf（不止 golden）→ kernel 侧累加器 dtype 错，是 kernel bug 非本 case 契约 pattern；但仍按本文件「规避」升 fp32 累加。

## 规避

正向写大 N 归约 kernel 与 case 的纪律：

1. **kernel 侧归约累加器强制 fp32**：任何跨大 N 的求和/平方和/加权累加，中间缓冲用 `LocalTensor<float>`，归约用 `ReduceSum<float, Pattern::Reduce::RA, true>`，末段才 cast 回 DT 写 GM。典型形态见 `masked_causal_conv1d_backward.h:83` 的 `gwAccF32_` 与 `:455/:459/:463` 的 `ReduceSum<float>`。
2. **升 fp32 bridge 要早**：归约前先 `Cast`/`CastPowVF` 把输入升 fp32（如 RMSNorm 的 `CastPowVF→fp32` 在 recompute.h:115-146），不要在 DT 上先做逐元素平方再升——逐元素结果在 fp16 已可能溢。
3. **A5 量化路径配对 overflow mode 控制**：入口 `GetCtrlSpr` 读原始值，量化 kernel 内 `SetCtrlSpr<OVERFLOW_MODE_CTRL,OVERFLOW_MODE_CTRL>(0)`（`OVERFLOW_MODE_CTRL=60`，`moe_v3_common.h:34`）临时关饱和，出口 `SetCtrlSpr` 恢复（`_apt.cpp:265/:293/:308/:652`）。省略入口读或出口恢复都会污染后续算子。
4. **case 层（治本，推荐）**：大 N 归约**不要配 fp16**——用 bf16（动态范围足够）或 fp32；或把 N 压到 `N × 每元素量级 < dtype_max` 以下。golden 是冻结输入，不改。
5. **门层（防复发）**：合法门接住 golden 返回值并断言有限（`_nonfinite_where`），非有限即判非法——让此类必死 case 在阶段零（几分钟）被拦下，而不是拖到阶段三（数小时后）才 `INVALID_REFERENCE`。老门只查"golden 抛不抛异常"会静默漏过返回 Inf。
6. **禁止改 kernel / 放宽阈值 / 动 golden 修它**：本 pattern 是 case/golden 精度契约问题。门层有限性检查只抓 NaN/Inf；"golden 跑得过但返回有限的错值"仍需人判。
7. **迁移纪律**：fp16 实现→扩 bf16 时，归约累加器必须已是 fp32（fp16 路径若用 fp16 累加器在小 N 时侥幸通过，扩 bf16/fp32 大 N case 即暴雷）。逐个归约点查累加器 dtype 与 `ReduceSum` 模板参数。

## 关联优化技巧

- **X15-fp32-accumulate-cast-roundmode** — 本 pattern 的正向技术母簇。fp32 中间累加吸收溢出 + 末段按输出 dtype 选 round mode 一次性 cast 回去。X15 讲「为什么 fp32 bridge + cast round mode 分治」，本负优化讲「大 N 归约不升 fp32 累加的具体溢法 + golden 同族契约」。`masked_causal_conv1d_backward.h:83/:455`、`recompute.h:115-146`、`v2.h:238` 是 X15 与本 pattern 的共同命中点。
- **AC-011 cast_bf16_roundmode**（负优化，姊妹）— fp32→bf16 cast 必须 `CAST_RINT`。本 pattern 末段 cast 回 DT 的环节吃 AC-011 规则；`moe_init_routing_v3` 量化路径的 Cast roundMode 须显式（与本 pattern 的 overflow mode 控制同点出现）。先排 AC-052（累加器 dtype/归约 Inf）再排 AC-011（cast round mode 垃圾值）。
- **AC-034 fp32_epilogue_multiply_order**（负优化，姊妹）— epilogue 多因子乘序 near-zero 相对误差放大。大 N 归约常与多因子 epilogue 同点（量化 dequant `acc*scale*pertoken` 后再归约），先排乘序（AC-034）再排归约溢出（AC-052）。
- **AC-003 dtype_extension_bf16**（负优化，前置）— bf16 扩展未分发。bf16 case 全报运行错误先排 AC-003，再排本 pattern（归约 Inf）；前者是分发缺失，后者是累加 dtype/动态范围。
