# AC-046 direct_mmad_fractal_layout_l1_reuse (L1/L0C pingpong reverse dep + K-tail 对齐)（AC-046）

## pattern 本质

kernel 不走高阶 `Matmul<>`，而是显式拆解 GM ND→L1 NZ、L1→L0A/L0B（`LoadData2DParamsV2`/`LoadData3DParamsV2`）、顺序 `Mmad`、L0C（CO1）→`Fixpipe` 这条手写 fractal 通路。负优化集中爆发的失效模式，根因都来自**手写 fractal 通路硬件依赖的不可省略性**——任意省略或参数退化都会让 Cube 拿到错矩阵或 CO1 被提前覆写：

1. **L1 pingpong 的 reverse dependency 不可省**：单 A1/B1 buffer 在外层 K tile 循环中复用时，下一 K tile 发起 MTE2（GM→L1 覆写）前必须等当前 MTE1（L1→L0A/L0B LoadData）完成。`MTE2_MTE1` 只覆盖正向依赖（L1 写完才能 L1 读），反向依赖须补 `HardEvent::MTE1_MTE2`。漏补即 GM/A1/B1 dump 正常、CO1 已错，且**相同输入多次运行结果不同**（首次常为 0，后续偶发正确）。

2. **同 CO1 顺序累加须留 PIPE_M**：多个 baseK panel 顺序累加进同一 CO1 buffer 时，`PIPE_M` 是必要依赖。低阶 direct MMAD 跨多 baseK panel 累加同一 FP32 CO1 时，省掉即稳定触发 `507015 L0C read/write conflict, fixp_error`。`isL0CAccum` 且小 tile（`(m/16)*(n/16) < 10`）时显式 `PipeBarrier<PIPE_M>()` 是已验证修法。

3. **segment 共享 CO1 须补 FIX_M reverse dependency**：一个逻辑输出 tile 被拆成多个顺序 segment 且共享同一 CO1 时，`M_FIX`（MMAD 先于 Fixpipe）挡不住下一 segment 的 MMAD 在当前 Fixpipe 消费完成前覆写 CO1。目标 CANN 支持（FixpipeParamsV220）时，每个 segment Fixpipe 后建立 `HardEvent::FIX_M`（PIPE_FIX→PIPE_M reverse dep），event 在 `Init` 一次性获取，不在内层循环反复获取。

4. **dValue 尾 C0 补零 ≠ tail panel 已清零**：ND→NZ 的 `dValue` 尾 C0 补零只保证搬运矩形对齐，**不证明固定 A1/B1 panel 的外层 M/N 无效行已初始化**。若 `Mmad` 会消费对齐后的完整 panel，先在 L1 原地 `Fill` 整个 tail panel，再以 ND→NZ 只搬 `validM×validK`/`validN×validK` 有效矩形；`Mmad.m` 用 `AlignUp(validM,16)`，Fixpipe 仍只发布 validM。

5. **K-tail 对齐随 dtype 推导**：16-bit Cube K fragment 是 16 元素，FP32 是 `32/sizeof(float)=8` 个元素。把 FP32 K-tail 固定 `Align16` 会请求一个未写入的第二 fragment，FP32 `K=2049` 类 case 92% mismatch。L1 tail span 与 `Mmad.k` 必须统一用 `32/sizeof(T)` 对齐。

**同 UB 复用的 MTE3→MTE2 反向隔离**（vector/MC2 侧同源子模式）：UB 同 buf 先 Local→GM 写（MTE3）再 GM→Local 读（MTE2）复用时，靠 `SyncFunc<MTE3_MTE2>` 隔离，省掉则下一轮 MTE2 读到上一轮未写完的 GM 残留，本卡回环数据错位。这是同一类"单 buf 跨轮复用须配反向依赖"根因在 UB 域的体现。

**算法层根因**：高阶 `Matmul<>` 模板内部托管了 fractal 布局映射、L1/L0 缓冲生命周期、reverse dependency 配对、tail 对齐这整套契约；手写 fractal 等于把这套契约逐条重新承担，任何一条漏改即落入本 pattern。常量/退化输入（row-constant、one-hot、hardtanh 夹零）会**掩盖**布局错误，使随机 K-varying 输入才大面积暴露。

## 跨算子命中点

| 算子 | 类 | 命中分支 file:line | 失效模式 |
|---|---|---|---|
| dense_lightning_indexer_grad_kl_loss | attention | Cube 全程 + vector2 `ProcessVectorDk`。`MmadInner`（`sparse_lightning_indexer_grad_kl_loss_enhance_service_cube.h:516-547`）：L0A/L0B/L0C pingpong 声明（`:153/:155-157`）、`isL0CAccum` 小 tile 时 `PipeBarrier<PIPE_M>()`（`:542-544`）；`ComputeMm1Dense`（`:582-673`）：`MTE1_MTE2` reverse dep（`:633/:649`）+ `MTE2_MTE1` 正向 dep（`:643/:644`）、segment 共享 CO1 的 `FIX_M` reverse dep（`:663`）、K-tail `tailLoopDSize` 推导（`:610-614/:623-625/:634-635`） | 漏 `MTE1_MTE2` reverse dep → 相同输入跨 launch bit 漂移、首次为 0；漏 `FIX_M` → 下一 segment MMAD 提前覆写 CO1，错值集中在 segment 边界；漏 `PIPE_M` → `507015 L0C read/write conflict`；K-tail 固定 Align16 在 FP32 case 触发未写第二 fragment |
| quant_compressor | attention | cube 路径（hifp8 direct MMAD + L1 NZ + L0 `LoadData2DParamsV2`）。`CopyXGmToL1`/`CopyWeightGmToL1`（`quant_compressor_block_cube.h:212-244`）ND→NZ，`dstNzC0Stride=Align(copySeqCnt,16)`（`:224/:241`）；L1 双缓冲 `xBufL1`/`wBufL1`（`:152-155`，`L1_X_SIZE*2`/`L1_W_SIZE*2`）依赖 event 配对，`X_EVENT{0,1}`/`W_EVENT{0..3}` 数量与缓冲份数绑定（`AllocEventID` `:174-180`）；`LoadAToL0`/`LoadBToL0` 用 `LoadData2DParamsV2` 显式控 `mStep/kStep/srcStride`（`:247-266`）；`MTE1_MTE2`/`FIX_M` event 配对已就位（`:174-180/:185-188`） | 改 `dBaseSize`/`mBaseSize` 不维持 16/NZ_C0 对齐 → `LoadData` 越界/结果错位；改 L1 缓冲份数不同步改 `X_EVENT`/`W_EVENT` 数量 → event 失配 pingpong 失序 |
| ai_infra_sparse_flash_attention_pioneer | attention（MLA-absorb 稀疏注意力，arch32 cube 显式 fractal） | cube 显式 ND2NZ→L1→L0A/L0B→Mmad→Fixpipe（`ai_infra_sparse_flash_attention_pioneer_service_cube_mla.h`）：`LoadData3DParamsV2` 显式控 L1→L0（`:478/:944/:978`）；`mte21QPIds[2]`/`mte21KVIds[3]` 缓冲 id 声明（`:193/:195`）；`MTE1_MTE2`/`MTE2_MTE1` 正反向 dep 全配对（`:380-386` Init 一次性 set，`:659/:701-702/:728-753/:875/:908-909/:923-927` K 内循环 wait/set，`:794/:817/:1023/:1046` segment 末反向释放 L1 复用安全）；K-tail 按 `32/sizeof(T)`/C0 而非固定 16 对齐 | 漏 `MTE1_MTE2` 反向 dep → QP/KV L1 跨 K tile 覆写竞态、结果 bit 漂移；多 segment 共享 CO1 漏 FIX_M → MLA mm1 段边界错值；K-tail 固定 16 在 FP32 MLA case 触发未写 fragment |
| moe_distribute_combine_setup | MC2（AlltoAllV combine-setup 节点，arch35 `CurRankComm` + `Communication`） | 本卡回环 `CurRankComm`（`moe_distribute_combine_setup_arch35.h:406-437`）：UB `expertTokenTmpQueue_` 同 buf 先 GM→Local（MTE2 `DataCopyPad` `:421/:430`）再 Local→GM（MTE3 `DataCopyPad` `:424/:433`）跨轮复用，每轮末 `SyncFunc<MTE3_MTE2>`（`:426/:434`）隔离；`Communication` 中 `AssistInfoLocalCopy` 后 `DeQue` + `SyncFunc<MTE2_S>`（`:338`）防 assistInfo GM→Local 未完即 scalar `GetValue`（`:353/:356/:386`）；后续 SQE/PI/CI 也靠 `S_MTE3`/`MTE3_S`/`S_MTE2`（`:395/:397/:398`）成对隔离 | 省掉 `:426/:434` 的 `MTE3_MTE2` → 下一 expert 的 MTE2 读到上一 expert 未写完的 GM 残留，本卡回环 token 错位；省掉 `:338` 的 `MTE2_S` → assistInfo 标量读早于 GM→Local 完成，preCount/curTokenNum 取到陈旧值 |
| quant_batch_matmul_inplace_add (QBMMIA) | nn-matmul（A5-only cube basic-API / Blaze-Tensor-API family） | **本算子主路径不命中**：arch35 内 `qbmmia_cube_basic_api_cmct.h:44-47` 委托 `BlockMmadA8W8FixpipeQuant`（Blaze block 模板），Blaze `block_mmad_qbmm_mx_l0c_pingpong.h` 内框架自管 `MTE1_MTE2`/`MTE2_MTE1` 反向 dep（`:74-94` Init set、`:160/:189-190/:202/:204/:370/:397` K 内循环配对）与 L0C pingpong；MX 路径 `qbmmia_mx_*_blaze.h` 同理由 Blaze 管依赖 | 仅当老 devkit 走真正手写 cube MX-Cmct 回退路径（无 Blaze 托管）时才命中：单 A1/B1 buffer 跨 K-tile 复用漏 `MTE1_MTE2` → row-constant 对/random 错；多 segment 共享 CO1 漏 `FIX_M` → `507015 L0C read/write conflict`。当前 A5 工程树未观察到该回退分支 |

## 判据/信号

精度与运行特征（任一命中即高度怀疑本 pattern）：

- **bit 漂移**：row-constant 或 one-hot 输入正确，K-varying random 输入大面积错误；**相同输入多次运行结果不同**，第一次常为 0，后续偶发正确——这是 L1 pingpong 漏 `MTE1_MTE2` reverse dep 的特征签名。
- **GM/A1/B1 正常、CO1 已错**：盲改 B transpose 或 K order 无稳定效果，说明搬运链正确、布局映射或依赖错误。
- **报错码**：低阶 direct MMAD 跨多 baseK panel 累加同一 FP32 CO1 稳定触发 `507015 L0C read/write conflict, fixp_error` → 漏 `PIPE_M` 串行依赖。
- **segment 边界集中错**：按 reference owner 边界拆相邻 segment 后，`NZ` 大误差集中在 segment 边界（如 `NZ=2912/max=3.287`），补 `FIX_M` reverse dep 后 `NZ=0/max=0/mean=0/sum=0`。
- **K-tail dtype 错配**：FP32 `K=2049` 类 case ~92% mismatch；K-tail 从固定 16 改为 `32/sizeof(T)` 后 0 bad、`max_abs~1e-5`。
- **退化掩盖**：全部 FP32 + 被夹为零的 FP16 case 通过、12 个非退化 FP16/BF16 case error ratio 75%~99% → 退化输出掩盖 direct-MMAD B layout 错。
- **MC2 本卡回环错位**：combine 阶段本卡 expert token 数与对端 dispatch 不一致、回环 token 偏移，且仅本卡错而跨卡 RDMA 写正常 → `MTE3_MTE2` UB 同 buf 反向隔离漏（`:426/:434`）。

运行时特征（persistent ComputeBlock）：

- basic 或单 task 返回，但 persistent groups 在 K panel/prefetch 深度超阈值时 hang；同 B/L/tasks-per-core 下浅窗口返回。这是 host 仍按全部 `kBlocks` 分配深 prefetch window、与"每 panel 立即消费"实现失配，queue/event 生命周期不再对应真实 ownership。

**排除信号**（不是本 pattern）：
- 纯 Vector kernel 无 Cube fractal 布局。
- 完全用高阶 `Matmul<>` 自管 L1/L0A/L0B/L0C 搬运的 kernel。
- `MTE2_MTE1` 正向 dep 已配、`MTE1_MTE2` reverse dep 也配，仍错 → 转 AC-023（L1 NZ→L0B stride 维度错）或 AC-021（N/K C0 对齐）。
- Blaze `BlockMmad*` 模板托管依赖的算子（如 QBMMIA A5 主路径）默认不命中，命中前提是存在真正手写 fractal 分支。

## 规避

正向写手写 fractal direct-MMAD kernel 的纪律：

1. **L1 单 buffer 复用必配双 dep**：`MTE2_MTE1`（正向：L1 写完才能读）+ `MTE1_MTE2`（反向：L1 读完才能下一 tile 覆写）成对出现，event 在 `Init` 一次性获取。

```cpp
// K tile 内循环（dense_lightning_indexer_grad_kl_loss ComputeMm1Dense 典型）
WaitFlag<HardEvent::MTE1_MTE2>(SYNC_MTE21_FLAG[pp & 1]);   // reverse: 上一 tile L1 读完
CopyInMm1KeyToL1Dense(kTensor, keyOffset, mmParam, rightStride);  // 才能覆写 L1
SetFlag<HardEvent::MTE2_MTE1>(SYNC_MTE21_FLAG[pp & 1]);   // forward: 写完才能读
WaitFlag<HardEvent::MTE2_MTE1>(SYNC_MTE21_FLAG[pp & 1]);
MmadInner(l0cTensor, qTensor, kTensor, mmParam);
SetFlag<HardEvent::MTE1_MTE2>(SYNC_MTE21_FLAG[pp & 1]);   // 标记本 tile L1 已读完
```

2. **同 CO1 顺序累加留 PIPE_M**：`isL0CAccum && (m/16)*(n/16) < 10` 时 `Mmad` 后显式 `PipeBarrier<PIPE_M>()`；不可把 `PIPE_M` 当可选项或误报为根因（输出完全不变时它不是当前精度根因）。

3. **segment 共享 CO1 补 FIX_M**：每个 segment Fixpipe 后 `SetFlag<HardEvent::FIX_M>`，下一 segment `Mmad` 前 `WaitFlag<HardEvent::FIX_M>`。`M_FIX`（MMAD→Fixpipe 正向）只在单 segment 成立，**不能**替代 segment 间的 `FIX_M`。

```cpp
// dense_lightning_indexer ComputeMm1Dense 的 segment 依赖（已验证）
SetFlag<HardEvent::M_FIX>(SYNC_MMFIX_FLAG[l0cPP & 1]);     // MMAD 先于 Fixpipe
WaitFlag<HardEvent::M_FIX>(SYNC_MMFIX_FLAG[l0cPP & 1]);
Fixpipe<...>(resGm, l0cTensor, fixpipeParams);
SetFlag<HardEvent::FIX_M>(SYNC_MMFIX_FLAG[l0cPP & 1]);     // reverse: Fixpipe 完才能下一 segment MMAD
```

4. **tail panel 显式本地初始化**：ND→NZ 尾 C0 补零只保证搬运矩形对齐。`Mmad` 消费对齐完整 panel 时，先 L1 原地 `Fill` 整个 tail panel，再只搬有效矩形，`Mmad.m=AlignUp(validM,16)`，Fixpipe 只发布 validM。

5. **K-tail 对齐按 `32/sizeof(T)`**：16-bit 用 16、FP32 用 8。L1 tail span 与 `Mmad.k` 必须统一，不要写死 `Align16`。

6. **缓冲份数与 event 数量绑定**：改 L1 双缓冲份数须同步改 `X_EVENT`/`W_EVENT` 数量（`quant_compressor_block_cube.h:152-155` 的 `*2` 对应 `:174-180` 的 `X_EVENT{0,1}`/`W_EVENT{0..3}`）。

7. **persistent 深窗口收敛条件**：实现改"每 panel 立即消费"后，host prefetch window 须收敛（如 `l1Prefetch=min(2,kBlocks)`），用 matched controls 跨 `tasksPerCore × prefetch depth` factorial 验证；不得减少 K panel 数或改变有序累加。

8. **UB 同 buf 跨轮复用配 MTE3_MTE2**：MC2/vector 侧 UB 同 buf 先 Local→GM 写再 GM→Local 读复用（如 `moe_distribute_combine_setup_arch35.h:421-433`），每轮末必发 `SyncFunc<MTE3_MTE2>`；GM→Local 后紧跟 scalar `GetValue` 须插 `SyncFunc<MTE2_S>` 防早读。

9. **probe 驱动定位**：用 N-coded/K-coded/joint `(n,k)` one-hot probe 证明 B 的逻辑映射后再改 transpose；用随机 CO1 与解析重建证明 A 的 macro axes 交换必要性。证据反对时才允许 transpose/reorder。

10. **验证收口**：reverse dependency 修复后先做 repeated-call bit stability，再跑 standard basic；persistent hang 的单 case PASS 不能证明深窗口安全，须浅/深 prefetch、单 task/persistent task factorial controls + clean basic + 标准 all receipt 收口。

## 关联技巧互引

- **X18-direct-mmad-handwritten-fractal**：本 pattern 是 X18「绕过高阶 `Matmul<>` 手写 fractal」路径的核心 debug 失效模式集（L1 pingpong reverse dep、CO1 reuse、K-tail 对齐）。X18 负优化条件明确写明"不熟悉 fractal 布局强行手写 → B 的 macro-fractal 排布错（AC-046），debug 成本远超性能收益"。优先用高阶 `Matmul<>` 模板，shape 驱动选择：不熟悉 fractal 布局应优先高阶。QBMMIA 即典型——A5 主路径委托 Blaze `BlockMmad*` 自管依赖，故不命中本 pattern。
- **X06-l1-matrix-residency-reuse**：L1 矩阵驻留复用。本 pattern 子模式 1（单 buffer 复用 reverse dep）正是 L1 residency 的正确性约束；改 L1 复用策略（depthA1/stepKa）时若动到 K tile 边界，须同步核 `MTE1_MTE2` reverse dep 与 event 数量。pioneer MLA `mte21QPIds`/`mte21KVIds` 即 QP/KV L1 驻留复用的反向依赖编码。
- **X07-l1-depth-stepk-stagger**：depthA1/stepKa 错峰。本 pattern 子模式 2（PIPE_M 累加）即错峰降 baseK 后的正确性约束：错峰可降 baseK，但降后须保 K 在 L0C 跨 tile 累加，`PIPE_M` 串行依赖不可省。
- **AC-023 int8_cube_b_l1_l0b_stride_contract**（负优化，姊妹）：同属手写 fractal 的精确性代价，处理"已对齐但 L1 NZ→L0B stride 参数传错维度"，与 AC-046 的 reverse dep / CO1 reuse 维度正交。
- **AC-021 int8_cube_n_c0_alignment**（负优化，前置）：处理"N/K 未按 C0 对齐"，先排 AC-021（对齐层）再排 AC-023（stride 维度）再排 AC-046（依赖/复用层）。
- **AC-022 grouped_matmul_llm_tile_retune**（负优化）：tile baseM/baseN/baseK 选择；本 pattern 子模式 5 的 K-tail 对齐是 tile retune 的正确性边界——retune 改 baseK 时须同步核 K-tail `32/sizeof(T)` 对齐不破。
