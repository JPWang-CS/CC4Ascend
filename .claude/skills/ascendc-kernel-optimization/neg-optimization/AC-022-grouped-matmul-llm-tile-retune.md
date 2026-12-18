# AC-022 grouped_matmul_llm_tile_retune（AC-022）

适用阶段：AscendC 性能优化。pattern 来源：debug-onboarding pattern 库（候选态，命中 2 / 有效修复 2 / 误用 0）。

本 pattern 覆盖两类同源但表面不同的 duration-only 劣化：**(A) GMM/MoE 大 shape tile 循环放大固定开销**（4 算子）与 **(B) MC2 融合算子 RMS 标量回读串行点在多 turn 循环内重复触发**（1 算子）。两者共同根因是「一个一轮内必发的固定串行开销，被循环次数线性放大」，区别只在循环放大的来源（tile 循环 vs turn 循环）。

## pattern 本质（什么失效、为什么——硬件/算法根因）

**共同根因**：correctness 已稳定，劣化纯在 duration。一轮 kernel 内有一个不可消除的固定串行开销点，该开销被循环次数线性放大，使固定开销占比失衡。

**(A) GMM 大 shape 路径——tile 循环放大**

GMM / MoE 类 Cube-Vector 融合算子在小 M/N/K shape 上 correctness 与 performance 双 PASS 后，接入 LLM 大 shape（`E=4/8、M=512/1024、K=1024/2560、N=2560/4096`）出现 duration-only 劣化（加速比 0.19x~0.20x，远低于 0.9x 性能门）。根因在固定 baseM/baseN/baseK tile 在大 shape 下放大 tile 循环次数：

- 硬件侧：CV 融合一轮 `V→C→V` 内含多次跨核交接（CrossCoreSetFlag/WaitFlag）、workspace slot 交接、每 tile dequant/output。tile 循环数 ∝ `ceil(M/baseM)×ceil(N/baseN)×ceil(K/baseK)`；大 shape 下固定开销被循环次数线性放大。
- 算法侧：`baseM/baseN` 不仅决定 Cube tile 数，**Vector 后处理 tile 也由 baseM/baseN 派生**——`subTileM_ = baseM / GetSubBlockNum()`、`dequantKernel_.Init(subTileM_, baseN, pipe)`。调大 tile 同时把 Vector tile 从约 `8×128` 放大到约 `32×512`，降低大 shape 下固定开销占比。
- 经验默认值（`baseM/baseN=256`、`BEST_BASEN=256`、`BEST_L1_PARTA=128KB`）是小 shape 标定产物，无 LLM shape 扫参证据，盲目沿用即踩坑。

**(B) MC2 RMS 回读路径——turn 循环放大**

`matmul_all_reduce_add_rms_norm` 的 RMSNorm epilogue 必须把 reduce（`Div` 求倒数）结果从 Vector pipe 经 `HardEvent::V_S` 回读到 Scalar 取标量 `rstd`，再经 `HardEvent::S_V` 回到 Vector 用 `Muls` 广播。这是 RMS 的固有串行点（reduce 依赖整行、回读后才能广播），不可消除。但若该回读点落在 InnerProcess 的多 turn 循环（split_d 的 `for (i_i...)` / single_n 的 turn 循环）内，每个 turn 都触发一次完整 `V→S→V` 串行链，turn 数随大 shape 线性放大，duration 劣化。

注意 (B) 的回读三处 `file:line` 均已配齐 `V_S`/`S_V` flag——是**纯性能串行点**，不是 AC-037 的可见性/stale 问题（AC-037 缺 flag 致 stale，本 pattern flag 配齐但仍慢）。

`E` 是 expert/group 数（来自 `weight.shape[0]`，不是 batch）。报告/扫参表必须显式展示 `E`，否则 grouped matmul 的并行粒度会被误读。

## 跨算子命中点（表：算子|类|命中分支 file:line|失效模式）

| 算子 | 类 | 命中分支 file:line | 失效模式 |
|---|---|---|---|
| grouped_matmul | gmm | fixed-axis 路径（`grouped_matmul.cpp:498`）；A8W4 MSD（`:257` AIV 预处理）；A16W8 MSD（`:462`）；A4W4（`:554`） | 大 shape 下 duration-only 劣化；baseM/baseN/baseK 未扫参，tile 循环放大 V→C→V 一轮内多次跨核交接与 workspace slot 交接的固定开销 |
| grouped_matmul_add | gmm | `grouped_matmul_add_tiling.cpp:29-38`（`BEST_BASEN=256 / MAX_BASEM=256 / BEST_L1_PARTA=128KB` 硬编码） | 无扫参表证据；LLM 大 shape（M=512/1024, K=1024+, N=2560+）接入时固定 baseM/baseN 可能 tile 循环过多 |
| grouped_matmul_swiglu_quant_v2 | gmm | 大 M/K/N 进 `base_tiling` COMMON_TILING_KEY_MODE 或 arch35 MX 路径（`base_tiling.cpp:307-340` DynamicTilingSingleN/TryFullLoadA） | base_tiling 固定 128/256/256，arch35 由 CalBasicBlock 算；大 shape 循环放大固定开销。动态调 singleN+全载 A 仅 A4W4+NZ+tuningConfig>0 触发，未覆盖 LLM shape |
| quant_grouped_matmul_inplace_add | gmm | LLM 大 shape（M/N/K 大、g 多）baseM=256/baseN=256 固定；`CalL1Tiling` 仅按 L1 预算二分 depthA1 | 不做 duration 扫参；baseM/baseN 派生自 `CUBE_BLOCK=16` 对齐与 256 cap（非任意值）。错误倾向：为 LLM 性能把预处理移到 host/python |
| matmul_all_reduce_add_rms_norm | mc2（MatMul + AllReduce + Add + RmsNorm 融合） | RMS 标量回读：`add_rms_norm.h:192` `sqx.GetValue(0)`；`add_rms_norm_split_d.h:250` `rstdLocal.GetValue(i_i_idx)`（在 `ComputeY` 的 `for (i_i)` 循环内，`:213`）；`add_rms_norm_single_n.h:126` `sqxLocal.GetValue(0)`（turn 循环内） | (B) 类：reduce→`V_S`→scalar GetValue→`S_V`→`Muls` 广播的固有串行点，在 split_d/single_n 的多 turn 循环内每 turn 重复触发，turn 数随大 shape 放大，duration 劣化。flag 已配齐（`V_S`+`S_V`），非 stale 问题（区别 AC-037） |

注 1：`grouped_matmul_a8w8o16_pertoken_cv`（同框架旁支算子）是 AC-022 (A) 类有效修复的样板，其扫参结论被本 pattern 复用——非上表各算子实测，需各算子自行复跑确认。

注 2：matmul_all_reduce_add_rms_norm 的 (B) 类 manifestation 是本 pattern 扩展，file:line 为 ops-transformer_AI 真实路径（mc2 仓 `matmul_all_reduce_add_rms_norm/op_kernel/` 下三个分支头各一处回读点）。`add_rms_norm.h:249` / `add_rms_norm_split_d.h:273` / `add_rms_norm_single_n.h:203` 是同函数另一重载的同型回读点，属同 pattern 同算子，不单列。

## 判据/信号（怎么识别——错误码/现象/精度特征）

**（A）GMM 大 shape tile 类**：
- **现象**：correctness 全 PASS，但 LLM 附加 shape 的 duration-only 加速比 <0.5x（典型 0.19x~0.20x）；原始小 shape 22 case 性能门仍 PASS。
- **shape 信号**：从 `M=16/32, K=64/128, N=128` 转向 `M≥512, K≥1024, N≥2560` 后劣化。
- **错误码**：调大 tile 后若出 `TIMEOUT`（如 507014），不是 tile 本身错，先按 **AC-016**（`mixed_aic_aiv_coreidx_crosscore_hang`）查 MIX AIC/AIV coreIdx、flag 配对、workspace offset，再回退上一稳定参数。
- **测量陷阱（必检）**：调 tile 判断前必须证明 measured binary 与 profiler trace 是当前版本——stale trace 会把真实 159/315 us 误报成旧的 590/1034 us，误导 tile 判断。测量完整性见 **AC-041**。

**（B）MC2 RMS 回读串行类**：
- **现象**：correctness 全 PASS，profiler trace 显示 RMSNorm epilogue 的 `V_S`/`S_V` flag wait 段在 turn 循环内重复占空，duration 随 turn 数（≈ M / split 行数）线性增长。
- **代码信号**：grep `GetValue(0)` 或 `GetValue(i_i_idx)` 紧跟 `SetFlag<HardEvent::V_S>` + `Muls` 广播，且回读点在 `for` 循环体内。
- **区分 AC-037**：AC-037 是缺 flag 致 stale / 慢一拍（**精度错**）；本 pattern (B) 是 flag 配齐但串行链仍占空（**纯 duration**）。先看数值对不对：对则走 AC-022 (B)，不对则走 AC-037。

**共同**：
- **精度**：本 pattern 是性能 pattern，不直接产精度错；若 (A) 扫参后出精度问题，转 AC-023 / AC-043（baseK 变体 L1→L0B stride）或 AC-021（baseN 32B 对齐）。

## 规避（怎么写 kernel 不踩——正向建议）

### (A) GMM 大 shape tile 类

correctness 已稳定后，**第一轮性能优化做粗粒度 tile 扫参，不重构数学/不动 pipeline**：

1. **归档当前正确版本**作 baseline，不覆盖。
2. **加 1-2 个 LLM 代表 shape** 作附加性能验证，单独保存结果；不混入原始 22 case 正式门控。
3. **扫 `baseM/baseN/baseK` 少量候选**，目标减少大 shape tile 循环次数。`grouped_matmul_a8w8o16_pertoken_cv` 有效候选序列（debug 源实测）：

   | candidate | baseM | baseN | baseK | LLM-1 speedup | LLM-2 speedup | 结论 |
   |---|---:|---:|---:|---:|---:|---|
   | old stable | 16 | 128 | 64 | 0.19x | 0.20x | 大 shape 明显慢 |
   | A | 32 | 256 | 128 | 0.80x | 0.86x | 仍未达标 |
   | B | 32 | 512 | 128 | 1.15x | 1.23x | 可用 |
   | C | 64 | 256 | 128 | 1.33x | 1.58x | 可用 |
   | D | 64 | 512 | 128 | 1.96x | 2.16x | 采用 |

4. **每个候选先跑 LLM correctness，再跑 duration-only 性能**。
5. **选中参数后回跑原始 22 case** correctness + performance gate，确认未牺牲小 shape 稳定性。
6. **baseM/baseN 派生约束**：`CUBE_BLOCK=16` 对齐 + 256 cap（`host_util.h:50-51`），不是任意值；MX baseK 须 64 对齐（`grouped_quant_matmul_tiling.cpp:1320` `MXFP_BASEK_FACTOR`），INT8 须 32 对齐（AC-021）。
7. **调大 tile 时同步核**：UB 占用、workspace slot 数、tail 写回（AC-008 blockLen 32B 对齐）、CrossCore 协议（AC-016）、L1→L0B stride（AC-023）。

### (B) MC2 RMS 回读串行类

8. **RMS 回读不可消除，只能减触发次数或缩串行链**。优先级：①减少 turn 数（合并行 / 增大每 turn 计算行数，类似 (A) 调大 turn-tile）；②把回读提到循环外批量取（若 rstd 各行不同则无法批量，需保留逐行）；③评估用 Vector 内 reduce + broadcast 原语（如 `WholeReduce` + `Broadcast`）替代 scalar 中转，消除 `V_S`/`S_V` 跨流水往返——需确认目标 arch 原语可用且精度等价。
9. **不要为这点 duration 把 RMSNorm epilogue 拆到 host/python/二次 kernel**——与 (A) 的 guardrail 同源：固定串行开销应通过 tile/turn 结构调整吸收，不外移语义。

### 验收口径（采用新 tile/turn 结构后须同时满足）
- LLM 附加 shape correctness PASS
- LLM 附加 shape duration-only 不再弱区间
- 原始 22 case correctness PASS
- 原始 22 case performance gate 仍 PASS
- 报告区分「正式 22 case 门控」与「附加 LLM shape 验证」

Guardrail：
- 不只看小 M case 判 LLM 收益；benchmark 权重变化后必须补目标 shape
- 不把探索用 LLM shape 混入原始 22 case 正式门控
- **不为 LLM 性能把 A/B/scale 预处理移到 Python / torch / aclnn / host**
- 不无限增大 baseM/baseN/baseK；每次调整核 UB / workspace slot / tail 写回 / CrossCore 协议
- (B) 类不靠删 `V_S`/`S_V` flag 减 duration——flag 是正确性保证，删了转 AC-037 stale

## 关联优化技巧（与哪些 techniques/ 技巧相关，互引）

- **techniques/X07-l1-depth-stepk-stagger**（L1 depth/stepK 错峰）— (A) LLM 大 shape 下 baseK 调整须同步 depthA1/stepKa/DB_SIZE，与 baseK 扫参联动
- **techniques/X22-narrow-special-case-basem-basen**（窄 shape 专用 baseM/baseN）— 与 (A) 互补：X22 处理小 shape 退路，AC-022 处理 LLM 大 shape 升 tile
- **techniques/X25-splitk-splitn-splitg-fill-cores**（SplitK/SplitN/SplitG 填满核）— (A) tile 调大后若核占用率下降，转 SplitG/SplitK 补并行度
- **techniques/X26-full-load-small-shape**（小 shape 全载）— `TryFullLoadA`（`base_tiling.cpp:307-340`）是 (A) 在 swiglu_quant 的动态入口，当前仅 A4W4+NZ+tuningConfig>0 触发
- **common/general-techniques.md** — 通用 tile/depth/DB_SIZE 定义（stepKa=depthA1/DB_SIZE）
- **gmm/branches.md**（shape→tile 关键阈值汇总）— `BASIC_BLOCK_SIZE_256/128`、`AVG_M_THRESHOLD=128`、`A8W4_L1OPT_MAX_K=2048` 等阈值
- **gmm/neg-optimization.md** AC-022 节 — 同 pattern 的按类摘要视图（本文件是跨算子专篇深化）

debug pattern 关联：
- **AC-016**（`mixed_aic_aiv_coreidx_crosscore_hang`）— (A) 调 tile 后 TIMEOUT 先查此
- **AC-023 / AC-043**（baseK 变体 L1→L0B stride / 静态 baseN）— (A) 扫 baseK 后精度错转此
- **AC-021**（INT8 Cube baseN/baseK 32 对齐）— (A) tile 值合法性约束
- **AC-041**（测量完整性）— (A) 判 tile 前证 measured binary 与 profiler trace 是当前版本
- **AC-037**（`scalar_setvalue_cross_pipeline_sync`）— (B) 的**对照 pattern**：AC-037 是缺 flag 致 stale（精度错），AC-022 (B) 是 flag 配齐仍串行占空（纯 duration）。同一段 `V_S`/`S_V`+`GetValue`+`Muls` 代码，先判精度：错走 AC-037，对走 AC-022 (B)。删 flag 是 AC-037 的反方向错修复，但对 AC-022 (B) 仍是破坏正确性

证据来源：
- `history_tasks/grouped_matmul_a8w8o16_pertoken_cv/kernel/grouped_matmul_tiling.h`
- `history_tasks/grouped_matmul_a8w8o16_pertoken_cv/kernel/grouped_matmul.h`
- `reports/grouped_matmul_swiglu_quant_a8w8_tiling0_20260615_curation.md`
- `references/perf_roofline_evaluator/references/cases/grouped_matmul_swiglu_quant_a8w8_tiling0.md`
