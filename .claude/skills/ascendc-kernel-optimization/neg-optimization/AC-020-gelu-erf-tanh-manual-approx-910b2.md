# AC-020 gelu_erf_tanh_manual_approx_910b2（AC-020）

适用阶段：AscendC kernel 实现与精度对齐。pattern 来源：debug-onboarding pattern 库（候选态，命中 1 / 有效修复 1 / 误用 0）。

## pattern 本质（什么失效、为什么——硬件/算法根因）

Cube+Vector 融合算子（quant GMM / fused quant matmul）在 epilogue 阶段要实现 GELU（`gelu_erf` / `gelu_tanh`），但 910B2（A2A3, arch22）的向量单元**没有** `vtanh` / `verf` / `vsigmoid` / `vgelu` intrinsic（`Ascend910B2.ini` 全表无匹配），只暴露 `Intrinsic_vexp` / `Intrinsic_vdiv`（`Ascend910B2.ini:106/:112/:214/:220`）。直接调高层 `Erf` / `Tanh` API **编译失败**（"不支持 / mapping 找不到向量接口"）。

根因是 **intrinsic 缺失**，不是 layout、不是 workspace、不是 DataCopy。修复方向唯一：在 AIV 中用基础向量算子（`Mul/Muls/Add/Adds/Exp/Div/Mins/Maxs`）手写近似，且 **golden 必须按 kernel 实际使用的近似公式（含 clip 范围）复刻，不能直接套 `torch.nn.functional.gelu`**，否则全量 FAIL。

910B3（A5, arch35）两架构 intrinsic 对称缺失（`Ascend910B3.ini` 同样无 vtanh/verf），故"近似"是两架构共同必需，非 A2A3 独有；A5 的优势仅在 MicroAPI 寄存器域表达力，不在 Exp/Div 是否原生（两架构 vexp/vdiv 均原生）。

两种语义的近似形式（实仓代码落地，非 doc 描述）：

- **gelu_tanh**（实仓用 **sigmoid 形式**实现，数学上与 tanh 形式严格等价）：`x / (1 + exp(-1.5957691·(x + 0.044715·x³)))`，其中 `1.5957691 ≈ 2·√(2/π)`。等价性：`0.5x(1+tanh(a)) = 0.5x·2σ(2a) = x·σ(2a)`（`tanh(a)=2σ(2a)-1`）。故 kernel 用 sigmoid 形式而非 `0.5x(1+tanh(...))` 形式，**两者数值应一致**，差异仅来自 fp32 累加顺序与 bf16 cast。注意实仓 **未 clip**。
- **gelu_erf**（实仓用 **有理多项式**实现）：把 erf 近似为 `erf(x) = x·P(x²)/Q(x²)`（Numerator/Denominator 系数见 `quant_batch_matmul_v3_basic_epilogue.h:29-35` 的 `ERF_PARAM1..7`），并在输入域 clip 到 `[ERF_MAX=-13.15, ERF_MIN=5.751]`（`:36-37`，注意命名语义反：MIN 是上界正值、MAX 是下界负值）。

debug pattern 源（`gelu_erf_tanh_manual_approx_910b2.md`）给出的默认 clip 范围 `[-3.92, 3.92]`（gelu_erf）/ `[-8.8, 8.8]`（gelu_tanh）来自 `history_tasks/fused_quant_mat_mul_gelu`（2026-06-03）的早期实现，**与当前 ops-nn 实仓的 erf 路径 clip（`[-13.15, 5.751]`）不一致**；当前实仓 gelu_tanh 路径**不 clip**。引用 clip 范围时须指明是哪一份实现。

> 数学等价性边界：sigmoid 形式 ↔ tanh 形式在实数域严格等价（见上推导），故 doc 措辞"近似"指相对标准 erf-GELU 而言，**非指 sigmoid↔tanh 之间有损**。golden 仍须严格复刻 kernel 的 `Mul→Muls(ALPHA)→Exp→Adds(+1)→Div` 顺序与 fp32 累加顺序，near-zero 区 max_rel 才不放大（见 AC-034）。

## 跨算子命中点（全 manifestations）

| 算子 | 类 | arch | 命中分支 file:line | 失效模式 |
|---|---|---|---|---|
| fused_quant_mat_mul | nn-matmul（fused quant matmul + epilogue activation） | arch22（A2A3）；arch35 走 `MatMulASWKernel<...,FusedOpType::RELU>`（ReLU，无 GELU 近似问题） | kernel 入口 `fused_quant_mat_mul.cpp:110-111`（`FusedOpType fusedOpType = static_cast<FusedOpType>(FUSED_OPTYPE); using epilogueClass = typename EpilogueTypeTraits<fusedOpType>::Type`）；实例化 `fused_quant_mat_mul.cpp:81` 宏 `INVOKE_FUSED_QUANT_MATMUL_DEQUANT_PERTOKEN_BASIC_IMPL`→`BmmDequantPertokenBasic<...,QuantBatchMatmulV3Update,epilogueClass>`；TilingKey 仅编 `BASIC+IS_PERTOKEN+GELU_TANH/ERF`（`fused_quant_mat_mul_kernel_tilingkey.h:66-117` TPL_SEL）；GELU 近似实现复用 QBMMV3 共享 epilogue（`quant_batch_matmul_v3_basic_epilogue.h`） | 初始用 910B2 不支持的 `Erf/Tanh` API 编译失败；改 AIV 手写后 basic 2/2 + all 22/22 PASS。golden 必须按 sigmoid（tanh）/有理多项式（erf）公式复刻，套 `torch.nn.functional.gelu` 全量 FAIL |
| grouped_matmul_activation_quant | gmm | A5（arch35；ops-transformer_AI 仓仅 arch35 目录，无 arch22） | epilogue `VFDoActivationAndQuantForMX`：`Mul(inputSqr=input·input)` → `Mul(inputCub=inputSqr·input)` → `Axpy(inputCub, input, GELU_TANH_APPROX_FACTOR=1/0.044715)` → `Muls(·, GELU_TANH_NEG_SQRT_EIGHT_OVER_PI=-1.595769121·0.044715)` → `Exp` → `Adds(+1)` → `Div(x, 1+exp(...))`；常量 `block_epilogue_activation_mx_quant.h:76-77`，GELU 计算 `:620-648`，未 clip；doc 公式声明 `:39-49`，doc:80 "近似"声明；`activationType=="gelu_tanh"` 是 doc:272 唯一支持值，kernel 无 if 分支硬编码走此路径 | activation 强制 gelu_tanh 但 kernel 用 sigmoid 等价形式实现，golden 必须按 sigmoid 公式（`golden.py:43-44` 常量 / `:171-180` `_gelu_tanh` 同公式）而非标准 tanh torch 公式，否则全量 FAIL |

注：fused_quant_mat_mul 的 GELU 近似实现**不在此算子自己的 op_kernel 目录**，而是经 `EpilogueTypeTraits` 注入复用 `quant_batch_matmul_v3` 的共享 epilogue 类（`quant_batch_matmul_v3_basic_epilogue.h:295` `EpilogueDequantGeluTanh` / `:363` `EpilogueDequantGeluErf`）。改 fused_quant_mat_mul 的 GELU 行为要落到 QBMMV3 共享头，不可单算子改。

QBMMV3 共享 epilogue 的近似实现细节（两个算子共用）：

| 路径 | 类 | 公式 | clip | 关键 file:line |
|---|---|---|---|---|
| gelu_tanh（sigmoid 形式） | `EpilogueDequantGeluTanh`（`quant_batch_matmul_v3_basic_epilogue.h:295`） | `Mul(x²)→Muls(BETA=0.044715)→Add(x)→Muls(ALPHA=-1.5957691)→Exp→Adds(+1)→Div(x,·)`（`:346-358`） | **不 clip** | 常量 `:25-27`（`SCALAR_ONE/BETA/ALPHA`）；`CalGeluTanh` `:333`；`ComputeGeluTanh` `:341-358` |
| gelu_erf（有理多项式） | `EpilogueDequantGeluErf`（`quant_batch_matmul_v3_basic_epilogue.h:363`） | `erf(x)=x·P(x²)/Q(x²)`，7 系数 `ERF_PARAM1..7`（`:29-35`）；最终 `x/(1+exp(...))`（`:459-467`） | clip `[ERF_MAX=-13.15, ERF_MIN=5.751]`（`:36-37`，`Maxs(·,ERF_MAX)` `:414` + `Mins(·,ERF_MIN)` `:416/:453`） | `CalGeluErf` `:401`；`ComputeGeluErf` `:411-467` |

## 判据/信号（怎么识别——错误码/现象/精度特征）

识别特征（同时满足多条即高度怀疑本 pattern）：

- **编译期**：AscendC 编译 arch22 报 `Erf` / `Tanh` 不存在、不匹配，或目标 SoC 不支持；mapping 中找不到对应向量接口。
- **精度全量 FAIL**：basic 少量 case PASS（碰巧 golden 公式与 kernel 在该 shape 数值接近），但 all case 大面积 FAIL，且 FAIL 不集中在尾块 / N 非对齐（尾块 FAIL 先查 AC-008 DataCopyPad 对齐 / AC-021 baseN 对齐）。
- **golden 公式核对**：golden.py 用 `torch.nn.functional.gelu(x)` 或 `0.5*x*(1+torch.erf(x/sqrt(2)))` 而 kernel 用 sigmoid/有理多项式 → **公式族不同**即全量 FAIL。
- **shape 无关**：FAIL 跨 shape 普遍存在，不是某 shape 阈值触发。
- **任务约束**：CV 融合算子，禁止在 aclnn / pybind / host / Python 用 torch 算子完成激活（强制 epilogue 内联）。

排除信号（不是本 pattern，转其他）：

- 编译期 `Erf`/`Tanh` 报错但目标 SoC 明确支持该向量 API → 查 build / stale binary（AC 类 build-error pattern），非手写近似。
- 精度 FAIL 集中在 near-zero 元素、`mismatch: 0.00%`、`max_abs~1e-6` 但 `max_rel` 放大 → **不是**本 pattern（公式族一致），转 AC-034（fp32 epilogue 乘序）。
- int8/round 边界 ±1 偏差 → AC-015 或对应量化 pattern。
- bf16 cast 垃圾值 → AC-011。
- 精度失败集中在尾块或 N 非对齐 → 先查输出写回 / Cube 对齐（AC-008 / AC-021），不要先调 GELU 多项式。

## 规避（怎么写 kernel 不踩——正向建议）

1. **910B2/arch22 写 GELU 不调 `Erf`/`Tanh` 高阶 API**：直接用 `Mul/Muls/Add/Adds/Exp/Div/Mins/Maxs` 拼近似。gelu_tanh 优先用 sigmoid 等价形式（`x/(1+exp(-2√(2/π)(x+0.044715x³)))`，少一次 `Adds(+1)` 与常量 0.5），gelu_erf 用 7 系数有理多项式（`P(x²)/Q(x²)`）。
2. **golden 必须按 kernel 实际公式复刻**：打开 kernel 实仓 epilogue 头（如 `quant_batch_matmul_v3_basic_epilogue.h`），逐行抄常量、clip 范围、`Mul→Muls→Exp→Div` 顺序到 golden.py。不要 `import torch; torch.nn.functional.gelu`。grouped_matmul_activation_quant 的 golden 须用 sigmoid 公式（`golden.py:43-44/:171-180` 已对齐）。
3. **clip 范围固定在 kernel 内**，不从 Python 动态传入；引用 clip 值须指明来源（实仓 `[-13.15, 5.751]` vs history_task `[-3.92, 3.92]`/`[-8.8, 8.8]`，不可混用）。
4. **AIV buffer 覆盖中间张量**：sigmoid 路径至少 `res/tmp`，erf 路径 `res/tmp/tmp2/tmp3/out`（含 `xSquaredTensor`），多个表达式不复用同一 UB buffer 造成覆盖。
5. **输出 dtype 是 fp32 时**：`int32 → float` 后再做 dequant/bias/GELU，最后直接写 fp32 GM；GELU 输入来源于 Cube partial dequant 时，先保证 C→V workspace handoff 与 scale/bias 读取正确，再定位 GELU 近似误差。
6. **不改 doc 措辞**：doc 声明"gelu_tanh"是算子语义对外契约，kernel 内部用 sigmoid 等价形式实现是工程细节，doc 不改"近似"声明（`block_epilogue_activation_mx_quant.h` doc:80 / QBMMV3 doc 同理）。
7. **修复回归顺序**：先回跑原 FAIL case，再回跑 all correctness，最后跑 duration-only 性能门；不在 basic PASS 后直接收。

Guardrail：

- **不为 GELU 把激活移到 Python / torch / aclnn / host 预处理**（CV 融合算子硬约束）。
- 不在 gelu_tanh 路径画蛇添足加 clip（实仓不 clip，加 clip 反而引入与 golden 不一致）。
- 不假设"A5 才需近似"——两架构 vtanh/verf 均缺失，A5 同样要手写（A5 MicroAPI 寄存器域可一条指令完成 cast+算术，差异在表达力不在 Exp/Div 原生性）。
- 不混淆 gelu_tanh 的 sigmoid 形式与 tanh 形式（数学等价但 golden 须逐指令顺序对齐，near-zero max_rel 才稳）。

## 关联优化技巧（与哪些 techniques/ 技巧相关，互引）

- **techniques/X27-high-level-api-approx-substitute**（高阶 API 不可用替代）— **本 pattern 的正向技巧母篇**。X27 根因 A 即本 pattern：vtanh/verf/vsigmoid/vgelu 两架构均无 intrinsic，gelu 近似是六 manifestation 之一。本文件是 AC-020 跨算子专篇深化（含 gelu_erf 有理多项式 / 实仓 clip 真值 / golden 复刻纪律）。
- **AC-034 fp32_epilogue_multiply_order**（负优化）— gelu 近似输出后续接多步量化乘法（scale→perToken→cast FP8），乘序偏离 golden 致 near-zero 放大。grouped_matmul_activation_quant 同时踩 AC-020（公式族）+ AC-034（乘序），须分别排：先确认 golden 用 sigmoid 公式（AC-020），再确认 scale→perToken 逐步乘不预合并（AC-034）。
- **AC-011 cast_bf16_roundmode**（负优化）— gelu epilogue fp32 算完 cast 到 bf16/Fp8 写回，round mode 不对引入垃圾值；先排 AC-020 公式，再排 AC-011 cast。
- **techniques/X03-multi-buffer-pingpong** — 中间张量 pingpong 引用 AC-020 时点名 grouped_matmul_activation_quant 的 sigmoid 近似（epilogue `:637-641`）。
- **techniques/X26-full-load-small-shape** / **techniques/X30-mc2-arn-fusion** / **techniques/X40-address-sliding-window-tile-schedule** — 各自带 AC-020 互引条目（fused_quant_mat_mul arch22 GELU + ASW / grouped_matmul_activation_quant sigmoid）。
- **gmm/neg-optimization.md** AC-020 节 / **nn-matmul/neg-optimization.md** AC-020 节 — 同 pattern 的按类摘要视图（本文件是跨算子专篇深化）。

debug pattern 关联：
- **debug/gelu_erf_tanh_manual_approx_910b2.md**（候选态）— 本文件的上游 debug pattern，修复策略（gelu_erf 有理多项式 + gelu_tanh exp 公式）的原始出处。其默认 clip `[-3.92, 3.92]`/`[-8.8, 8.8]` 与实仓 `[-13.15, 5.751]`/不 clip 不一致，引用须指明来源。

证据来源：
- `../ops-nn/matmul/quant_batch_matmul_v3/op_kernel/quant_batch_matmul_v3_basic_epilogue.h:25-37,295-467`（GELU 近似实现 + 常量 + clip）
- `../ops-nn/matmul/quant_batch_matmul_v3/op_kernel/quant_batch_matmul_v3_pertoken_basic.h:25-34`（EpilogueTypeTraits GELU_TANH/GELU_ERF → epilogueClass 注入）
- `../ops-nn/matmul/fused_quant_mat_mul/op_kernel/fused_quant_mat_mul.cpp:81,110-111,121-160`（fused_quant_mat_mul 复用 QBMMV3 epilogueClass）
- `AscendC_platform/Ascend910B2.ini:106/:112/:214/:220` + `Ascend910B3.ini` 同行（vexp/vdiv 原生，vtanh/verf 缺失）
- `history_tasks/fused_quant_mat_mul_gelu`（2026-06-03）：初始 Erf/Tanh 编译失败 → AIV 手写 → basic 2/2 + all 22/22 + duration 22/22 PASS
- `grouped_matmul_activation_quant` epilogue `block_epilogue_activation_mx_quant.h:76-77,620-648` + doc:39-49,80 + `golden.py:43-44,171-180`（trace 自 X27）
