<!-- 生成物：由 scripts/apply_patches.py 从 vendor/ + patches/overlay/ 重建。
     直接改本文件会被下次重跑静默抹掉——build/ 每次都是 rmtree 后全量重建。
     要改就改 vendor/ 原文、patches/overlay/ 整文件替换，或 apply_patches.py 的变换规则。 -->
# AC-046：direct MMAD 的 fractal 映射与 L1/CO1 复用依赖

- 状态：已采纳
- 命中次数：6
- 有效修复次数：6
- 误用次数：0
- 适用阶段：AscendC precision / pipeline debug

## 适用场景

kernel 不使用 high-level `MatmulImpl`，而是显式执行 GM ND→L1 NZ、L1→L0A/L0B、顺序 `Mmad`、CO1→Fixpipe。A1/B1 只有单 buffer，并在外层 K tile 循环中重复使用。

## 典型现象

- row-constant 或 one-hot 输入正确，K-varying random 输入大面积错误。
- 相同输入多次运行结果不同，第一次可能为零，后续偶尔正确。
- GM 与 A1/B1 dump 正常，CO1 已错误；盲改 B transpose 或 K order 无稳定效果。
- basic 或单 task 返回，但 persistent groups 只在 K panel/prefetch 深度超过某一边界时 hang；同 B/L/tasks-per-core 下浅窗口返回。

## 可复用判定链

1. 用 N-coded、K-coded、joint `(n,k)` one-hot probe 先证明 B 的逻辑映射。对已验证的 physical B `[N,K]` 路径，ND2NZ B1 `[K1,N1,N0,K0]` 加 contiguous `LoadData` 可以直接得到正确 MMAD 映射；证据反对时才允许 transpose/reorder。
2. 对 A，区分 ND2NZ A1 `[K1,M1,M0,K0]` 与 L0A 消费的 `[M1,K1,M0,K0]`。flat copy 在多 M1/K1 时会把后续 K block 映射到别的 M row；用随机 CO1 与解析重建证明后，显式交换 macro axes。
3. 单 A1/B1 buffer 在下一 K tile 发起 MTE2 覆写前，必须等当前 MTE1 LoadData 完成；`MTE2_MTE1` 只覆盖正向依赖，需补 `HardEvent::MTE1_MTE2` reverse dependency。
4. 顺序累计到同一 CO1 时保留 `PIPE_M`；它是必要依赖，但若输出完全不变，不得把它误报为当前根因。
5. 若一个逻辑输出 tile 被拆成多个顺序 segment，且这些 segment 共享同一个 CO1/L0C buffer，则 `M_FIX` 只保证 MMAD 先于当前 Fixpipe，不能阻止下一 segment 的 MMAD 在当前 Fixpipe 消费完成前覆写 CO1。目标 CANN 支持时，应在每个 segment Fixpipe 后建立 `HardEvent::FIX_M` 的 PIPE_FIX→PIPE_M reverse dependency；event 在 `Init` 中获取一次，不在内层循环反复获取。
6. 必须区分 ND→NZ 的 `dValue` 尾 C0 补零与固定 A1/B1 panel 的外层 M/N 无效行初始化：前者不能证明后者已清零。若 `Mmad` 会消费对齐后的完整 panel，先在 L1 原地 `Fill` 整个 tail panel，再以 ND→NZ 只搬 GM 的 `validM×validK` / `validN×validK` 有效矩形；`Mmad.m` 可使用 `AlignUp(validM,16)`，而 Fixpipe 仍只发布 validM。
7. K-tail 的 physical fragment 宽度必须随 dtype 推导。16-bit Cube K fragment 是 16 个元素，FP32 是 `32/sizeof(float)=8` 个元素；把 FP32 K-tail 固定 `Align16` 会请求一个未写入的第二 fragment。L1 tail span 与 `Mmad.k` 应统一使用 `32/sizeof(T)` 对齐。
8. 若实现从“批量 enqueue 多个 K panel”改为“每 panel 立即取得、MMAD、释放”，host 仍按全部 `kBlocks` 分配深 prefetch window 可能留下不再对应真实 ownership 的 queue/event 生命周期。对 persistent `ComputeBlock`，用 matched controls 同时跨越 `tasksPerCore` 与 prefetch depth；只有深度阈值被复现时才收敛 host window，且不得减少 K panel 数或改变有序累加。

## 验证边界

- 修复 reverse dependency 后应先做 repeated-call bit stability，再跑 standard basic。
- `FIX_M` 只在“多个 segment 顺序复用同一 CO1”条件下命中；单 segment 或不复用 CO1 时不得机械添加。
- layout/tail 修复可以关闭 broad corruption，但未必匹配 reference 的隐藏 shape-dependent reduction schedule；full all 未通过时不得把 ULP delta 沉淀为成功策略。
- persistent hang 的单 case PASS 不能证明深窗口安全；应至少包含浅/深 prefetch、单 task/persistent task 的 factorial controls，并以 clean basic 和标准 all receipt 收口。

## 证据来源

- `gemm_sigmoid_scaling_residual_add_custom`（2026-07-17）：B coordinate probes 跨 N0/N1、K0/K1 与 outer-baseK 边界均精确，反证 B reorder。相同 random 输入修复前每次约 6650/8192 元素变化；加入 `MTE1_MTE2` 后重复调用 bit-exact，basic 2/2 PASS。`Mmad.m=AlignUp(validM,16)` 进一步使 BF16 case19 bit-exact。最终 all 仍为 9/21，剩余 12 个 FP16/FP32 ULP-scale reference-schedule delta 未被本 pattern 宣称解决。
- 同任务 D8 诊断（2026-07-17）：将一个输出 tile 按 reference owner 边界拆成相邻 segment 后，case6 出现集中在 segment 边界的 `NZ=2912/max=3.287348747` 大误差；加入一次获取、逐 segment 配对的 `FIX_M` 后，case2/key99026 与 case6/key66257 均 `NZ=0/max=0/mean=0/sum=0`。该证据只采纳 CO1 reverse dependency；D8 调度本身因 full all 仅 12/21 而被拒绝并回滚，不能作为最终成功策略。
- `gemm_biasadd_hardtanh_mish_groupnorm_custom`（2026-07-20）：physical `[N,K]` 权重经 `LoadDataWithTranspose` 后，one-hot K probe 只在共享同一 modulo-16 坐标的 N channel 出值；改为非转置 512B B1→B2 fragment copy 后，BF16 从大面积 mismatch 到 0 bad，FP16 只剩一个数值误差点。随后 FP32 `K=2049` case 仍有 92.25% mismatch；把 K-tail 对齐从固定 16 改为 `32/sizeof(T)` 后该 case 达到 0 bad、`max_abs=8.821e-06`，最终 full 22/22 PASS。
- `gemm_groupnorm_swish_multiply_swish_custom`（2026-07-21，Ascend910B3）：physical weight 为 `[N,K]`、数学语义为 `A @ weight.T`。随机输入的 Cube workspace 与 CPU raw matmul 首元素即分歧；N-coded one-hot 期望 `[1..16]`，额外 `LoadDataWithTranspose` 实得 `[1,0,...,0]`，直接反证该转置。将 ND2NZ B1 的宏轴按 B2 `[K1,N1]` 目标索引重排并逐 512B fractal 使用普通 `LoadData` 后，workspace 与 CPU `H_mm` 对齐，非插桩 basic 2/2 和权威 all 22/22 PASS。补齐 reverse dependency 使相同输入跨 launch 的 Cube 输出确定，但 bad-count 未随之改善，因此只作为 ownership 修复证据，不冒充本轮 layout 精度根因。
- `gemm_scaling_hardtanh_gelu_custom`（2026-07-21，Ascend910B3）：初次权威 all 为 10/22 PASS；全部 FP32 与一个输出被 hardtanh 等界夹为零的 FP16 case 通过，12 个非退化 FP16/BF16 case 的 error ratio 为 75.317%–99.375%。静态路径命中“显式 B macro-fractal reorder 后再次 transpose”的重复变换；保留显式映射并将所有 dtype 的 B1→B2 改为普通 `LoadData(ifTranspose=false)` 后，权威 all 22/22 PASS、每例 bad=0/error_ratio=0，最大 max_abs=3.906e-03。该证据进一步确认常量或退化输出可以掩盖 direct-MMAD B layout 错误。
- `linear_cross_entropy_custom`（2026-07-21，Ascend910B3）：低阶 direct MMAD 跨多个 baseK panel 顺序累加同一 FP32 CO1；build 完成后 basic fp32 稳定触发 `507015 L0C read/write conflict, fixp_error, blk=10`。在每次 `Mmad` 后加入 `PipeBarrier<PIPE_M>()` 后 basic 2/2 PASS。后续 bounded 复核发现原实现把 ND→NZ 的 `dValue` 尾 C0 补零保证扩大成固定 A1/B1 tail panel 全部已初始化；改为 L1 `Fill` 整个 tail panel 后再 ND→NZ 搬有效矩形，新 source `e7a20b4e...` clean-build basic 2/2 PASS，source-matched 权威 all 为 custom FAIL=0、runtime ERROR=0。终态 ERROR 仅来自独立的 CPU golden `INVALID_REFERENCE`。该证据同时采纳同一 CO1 的 PIPE_M 串行依赖与固定 L1 tail panel 的显式本地初始化，不把 reference validity 失败冒充为 custom 修复失败。
- `bmm_transpose_softplus_custom`（2026-07-22，Ascend910B3）：A1/B1 已改为每 panel 立即消费，但 host 仍给出 `l1Prefetch=min(8,kBlocks)`。matched controls 显示 H64/prefetch2 persistent 返回，H96/prefetch3 与 H128/prefetch4 persistent hang，而 H128 单 task 返回；将窗口收敛为 `min(2,kBlocks)` 后，首个挂起权威 case 从 `>90s` 变为 `0.019125s`，同时保留 baseK=32、全部 K panels 和有序 MMAD。clean basic 2/2 与权威 all 22/22 均 PASS。
