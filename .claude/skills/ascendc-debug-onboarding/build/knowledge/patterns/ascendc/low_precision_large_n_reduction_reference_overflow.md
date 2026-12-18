<!-- 生成物：由 scripts/apply_patches.py 从 vendor/ + patches/overlay/ 重建。
     直接改本文件会被下次重跑静默抹掉——build/ 每次都是 rmtree 后全量重建。
     要改就改 vendor/ 原文、patches/overlay/ 整文件替换，或 apply_patches.py 的变换规则。 -->
# AC-052：低精度大 N 归约 → golden 参考值溢出 → INVALID_REFERENCE

- 状态：候选
- 命中次数：1
- 有效修复次数：1
- 误用次数：0
- 适用阶段：cases 设计 / 精度契约 / 合法性门（非 kernel bug）

## 适用场景

CV / 归约类算子的某条 case 声明为**低精度浮点（尤其 fp16）**，且计算含一个**大 N 的归约**（把很多元素/样本求和成标量或小张量），例如 cross_entropy / logsumexp / softmax 归一化的 mean/sum。当归约的**中间求和超过该 dtype 的最大可表示值**时，按 case 真实 dtype 计算的 golden 参考会溢出成 **Inf/NaN**。

## 典型现象

- 旧版合法门一片绿，但阶段三真机报 `INVALID_REFERENCE` / `[submetrics] out:INVALID:CPU reference contains NaN or Inf`，`bad=0/N`（**kernel 输出本身没错，是参考值非有限**）。
- **输入范围很小（如 ±0.1）也照样 NaN** —— 因为溢出不在逐元素乘 / matmul（logits 有限），而在**归约的求和**那一步。
- 换成 bf16 / fp32 的同形状 case 完全正常。
- 症状是**流程级**：case 混过阶段零 → 白跑数小时 codegen → 阶段三才暴雷 → `stopped_out_of_scope` 卡死。

## 判定 / 根因

- 溢出是 **dtype 动态范围** 问题，不是"数值大不大"问题。fp16 max = **65504**；bf16 max ≈ **3.4e38**；fp32 更大。
- 归约和 ≈ **N × 每元素量级**。当 `N × 量级 > dtype_max` → Inf。
- 真实结果**有限**；Inf 纯属低精度累加假象。kernel 若按规范用 **fp32 中间累加**会算出正确有限值 —— 于是"正确 kernel"对上"Inf 参考" → 被判 `INVALID_REFERENCE`，与 kernel 无关。

## 修复（两层，都不碰 golden）

1. **case 层（治本，推荐）**：大 N 归约**不要配 fp16** —— 用 bf16（动态范围足够）或 fp32；或把 N 压到 `N × 每元素量级 < dtype_max` 以下。golden 是冻结输入，不改。
2. **门层（防复发）**：`check_cases_legal.py` 现已**接住 golden 返回值并断言有限**（`_nonfinite_where`），非有限即判非法 —— 让此类必死 case 在**阶段零（几分钟）**就被拦下，而不是拖到阶段三真机（数小时后）才 `INVALID_REFERENCE`。老门只查"golden 抛不抛异常"，静默返回 Inf 会漏过。

## 验证边界

- **这是 case/golden 精度契约问题，不是 kernel bug**。禁止改 kernel、放宽精度阈值、或动 golden/evaluator 来"修"它。
- 门层有限性检查**只抓 NaN/Inf**；"golden 跑得过但返回**有限的错值**"仍需人判（合法门判据二）。
- bf16 / fp32 大 N 归约不触发（range 足够）；小 N 的 fp16 归约也不触发。相关 kernel 侧 fp32 归约见 AC-046 / gemm_logsumexp 的 fp32 workspace 归约。

## 证据来源

- `linear_cross_entropy_custom`（2026-07-22，Ascend910B3）：case-1 = fp16、N=20480、C=128。golden `cross_entropy` mean 归约先对 20480 个每样本 loss（各 ≈ ln(128)=4.85）求和 ≈ **99,683 > fp16 65504 → Inf** → 阶段三 `INVALID_REFERENCE`，accepted **21/22**（0 custom FAIL、0 runtime ERROR）、`final_status=stopped_out_of_scope`，白跑 ~4h codegen。
- 本地复现：fp16 端到端 `cross_entropy` loss = **inf**；仅把归约升 fp32 → **4.897（有限）**；logits(matmul 输出) finite、max_abs=1.53（证明溢出在归约而非 matmul）。
- 同套件 **case-2**（bf16、N=32768、C=256、Σ ≈ 181,704 比 case-1 还大）**安然无恙** —— 直接证明是 dtype-range 而非数值大小问题。
- 修复：case-1 dtype `float16 → bfloat16`；合法门加有限性检查 `_nonfinite_where`（`OpsDesign/skills/common/opsdesign-to-cases/scripts/check_cases_legal.py`）。归档见 `history_tasks/linear_cross_entropy/ARCHIVE_STATUS.md`。
