# direct_mmad_fractal_layout_l1_reuse（P_direct_mmad_fractal_layou）

> 本文件补全 P_direct_mmad_fractal_layou 在两个算子上的命中点——`bsa_select_block_mask`（attention 类，手写 fractal direct-MMAD 的 Q 单缓冲 L1 复用）与 `mat_mul_v3`（nn-matmul 类 base 算子，BL1_FULLLOAD 全载 B 矩阵后 fractal 布局跨 round 复用）。与 AC-046（同 pattern 的跨算子总览，覆盖 dense_lightning_indexer_grad_kl_loss / quant_compressor + 原始 debug 证据链 6 例 GEMM）互补：AC-046 讲"手写 fractal 通路硬件依赖不可省（MTE1_MTE2 反向 dep / 同 CO1 PIPE_M / segment 共享 CO1 的 FIX_M / dValue 尾补零 ≠ panel 清零 / K-tail 按 dtype 对齐）"五类经典失效，本文件讲两个**变体形态**——(1) Q 矩阵单缓冲跨整个 N-block 循环复用、K 双缓冲 pingpong 的 attention 场景，反向 dep 必须按 Q/K 各占独立 event 配对（不可复用同一 event）；(2) 高阶 `MatmulImpl` 走 BL1_FULLLOAD 把 B 全载 L1 后跨 round 复用，正确性约束不在 kernel 而在 tiling 的 L1 预算契约（bL1+bias ≤ L1，baseM 反复折半降 loadSize 到 L1 内）。判别性指纹仍是"fractal 布局复用打破时，常量/退化输入掩盖、K-varying 随机输入暴露"。

## pattern 本质（根因）

失效根因与 AC-046 同源——**fractal 布局映射（GM ND→L1 NZ→L0A/L0B NZ→CO1→Fixpipe）与 L1/L0 缓冲生命周期是契约，跨 tile/round 复用同一 L1 驻留矩阵时，复用边界上的 reverse dependency 与缓冲预算不可省**。本文件两个变体的特殊点：

1. **`bsa_select_block_mask` 的 Q 是跨整个 N-block 循环的单缓冲驻留**。`bsa_matmul_service.h:527-531` 的 `CopyInQToL1` 在 N-block 循环外只搬一次，Q 占独立 L1 区，K 用 pingpong 双缓冲（`kBuf[0]/kBuf[1]`，`:272-273`）。Q 与 K 的 L1 生命周期不同步：Q 一次载入跨所有 N-block 复用，K 每 N-block 覆写一次。这要求 Q 的 MTE2→MTE1 配对（`SYNC_MTE21_FLAG_Q`，`:228`）与 K 的 pingpong 配对（`SYNC_MTE21_FLAG_K[2]`，`:229`）**各占独立 event**——Q 的 `MTE1_MTE2`（reverse）只在 N-block 循环开始（`:528`）与收尾（`:567`）各发一次，K 的 `MTE1_MTE2` 每 N-block 翻转（`:544/:553`）。若误把 Q 复用 K 的 event、或在循环内重复发 Q 的 `MTE1_MTE2`，Q 的 L1 区会被 K 的覆写踩踏，导致 CO1 大面积错误且**相同输入多次运行结果不同**（首次常为 0）。同 CO1 顺序累加由 `isL0CInit` 控制（`:550` 传 `true` 仅首块清零 L0C，后续块累加），累加依赖 `MTE1_M`/`FIX_M` 反向 dep 配对（`:450-451`），漏配即 segment 边界集中错。算法层：Q 单缓冲复用是把 AC-046 子模式 1（单 buffer reverse dep）从"K tile 内循环"推广到"M 矩阵跨 N 维全循环"——reverse dep 边界从 tile 级升到 chunk 级。

2. **`mat_mul_v3` BL1_FULLLOAD 的正确性约束不在 kernel 而在 tiling 的 L1 预算契约**。`mat_mul_v3_full_load_kernel_helper.h:149-187` 的 `AswBL1FullLoadKernelCopyInB1` 一次性把整个 B `[K,N]` ND2NZ 搬进单 B1 buffer（`InitBuffer(InQueueBL1, 1, ...)`，`:157`，buffer 数 = 1 即全载不 pingpong），跨所有 round（`AswBL1FullLoadKernelMainLoop` 的 `for j in round`，`:203-227`）复用同一 `bl1Local`（`:212` `mm.SetTensorB(bl1Local, ...)`）。kernel 侧靠高阶 `MatmulImpl` 自管 L0A/L0B/L0C 生命周期，不暴露手写 reverse dep。**负优化爆发在 tiling 边界**：`DoBL1FullLoadTilingBase`（`matmul_v3_base_tiling.cpp:1979-2022`）的 L1 预算检查——`loadSize = baseK*(depthA1*baseM + depthB1*baseN)*dtypeSize + bias`（`:1995-1997`）须 ≤ `compileInfo_.l1Size`（`:2001/:2007`），超限即 `while` 循环反复折半 `baseM /= NUM_HALF`（`:2008-2010`）直到 loadSize 进 L1；若 tiling 误判 bL1+bias 越过 L1 上限仍走 FULL_LOAD（如改 baseN/baseK 不重算 loadSize、或 bias 算成 BF16 而非 FP32——`:1944` 默认 bias 按 `DT_FLOAT` 算最高精度保证），kernel 侧 `InitBuffer(InQueueBL1, 1, kAligned*nAligned*sizeof(B_T))` 会请求超过物理 L1 的 buffer，触发 L1 OOM 或 ND2NZ 越界。`singleCoreN = args_.nValue`（`:2013`，N 全载不分核）与 `singleCoreM = DB_SIZE * baseM`（`:2012`）是全载契约的硬约束，改 baseM 须同步核 singleCoreM。算法层：BL1_FULLLOAD 是"用 L1 全量驻留 B 换 N 维无重复搬运"的优化，正确性代价是 L1 预算契约的精确性——这是 AC-046 子模式（L1 矩阵驻留复用）在高阶 API 路径下的转移形态，debug 时若只查 kernel 不查 tiling 会漏。

硬件层面：两者都是 L1 矩阵驻留复用打破 fractal 布局契约。`bsa_select_block_mask` 是手写 fractal 的 reverse dep 缺失（L1 区踩踏）；`mat_mul_v3` 是高阶 API 背后的 L1 预算契约误判（OOM/越界）。算法层面：常量/退化输入（row-constant、one-hot、hardtanh 夹零）掩盖布局错误的指纹两变体都成立——`bsa` Q 单缓冲踩踏时 row-constant Q 仍正确、随机 Q 才暴露；`mat_mul_v3` FULL_LOAD OOM 时小 M case 仍能进 L1、大 M 才触发。

## 跨算子命中点（算子|类|命中分支 file:line|失效模式）

| 算子 | 类 | 命中分支 file:line | 失效模式 |
|---|---|---|---|
| bsa_select_block_mask | attention | Q 单缓冲 L1 复用 + K pingpong 的手写 fractal direct-MMAD。`bsa_matmul_service.h:527-531`（Q 载入 L1，循环外一次）；`:566-568`（Q L1 释放，N-block 循环收尾）；`:533-564`（K pingpong N-block 循环）；`:228`（`SYNC_MTE21_FLAG_Q = EVENT_ID0`，Q 独立 event）；`:229`（`SYNC_MTE21_FLAG_K[2] = {EVENT_ID1, EVENT_ID2}`，K 双缓冲两 event）；`:272-273`（`kBuf[0]/kBuf[1]` K 双缓冲 InitBuffer）；`:270`（`qBuf` 单缓冲 InitBuffer）；`:426-462`（`MmadInner` 含 `MTE1_M`/`FIX_M` 反向 dep，`:450-451`）；`:465-494`（`FixCopyOut` 含 `M_FIX`/`FIX_M` 配对，`:475-477/:493`）；`:550`（`isL0CInit=true` 仅首块清零 L0C，后续 N-block 累加同一 CO1 pingpong 槽） | Q/K event 复用或循环内误发 Q 的 `MTE1_MTE2` → Q L1 区被 K 覆写踩踏，随机 Q 大面积错、相同输入跨 launch bit 漂移；漏 K pingpong 的 `MTE1_MTE2`（`:544`）/`MTE2_MTE1`（`:546`）配对 → K L1 pingpong 失序，CO1 错；漏 `FIX_M`（`:451`）→ 下一 N-block MMAD 提前覆写 CO1，错值集中在 segment（N-block）边界；漏 `MTE1_M`（`:450`）→ L0A/L0B 读取未就绪 |
| mat_mul_v3（MatMulV3，nn-matmul 类 base；aclnn 入口 aclnnMatmul/aclnnMm/aclnnAddmm/aclnnInplaceAddmm/aclnnMatmulWeightNz/aclnnAddmmWeightNz） | nn-matmul | BL1_FULLLOAD 全载 B 后跨 round fractal 复用。`mat_mul_v3_full_load_kernel_helper.h:149-187`（`AswBL1FullLoadKernelCopyInB1`，B 全载单 B1 buffer，`:157` `InitBuffer(InQueueBL1, 1, ...)` buffer=1）；`:189-230`（`AswBL1FullLoadKernelMainLoop`，跨 round 复用 `bl1Local`，`:212` `mm.SetTensorB(bl1Local, ...)`）；`:203`（`for j in round` 全载复用边界）；`:111-147`（`CalCopyBL1Nd2NzParams`/`CalCopyBL1Nz2NzParams`，B 的 ND2NZ/Nz2Nz 布局参数）；`matmul_v3_base_tiling.cpp:1925-1977`（`DoBL1FullLoadTiling` 全载资格判定）；`:1979-2022`（`DoBL1FullLoadTilingBase` L1 预算契约，`:1995-1997` loadSize 公式，`:2001/:2007` ≤ l1Size 检查，`:2008-2010` baseM 折半循环）；`:1944`（bias 按 `DT_FLOAT` 算）；`:1949`（`bl1SizeValid = (l1Size/NUM_HALF - biasSize) > kAligned*nAligned*bDtypeSize`，3/4 L1 阈值的实际形态是 l1Size 减半再扣 bias）；`:2012-2013`（`singleCoreM = DB_SIZE*baseM` / `singleCoreN = args_.nValue` 全载硬约束） | tiling 误判 bL1+bias 越过 L1 上限仍走 FULL_LOAD（改 baseN/baseK 不重算 loadSize / bias 未按 FP32 算 / `bl1SizeValid` 用错 l1Size 份额）→ kernel `InitBuffer(InQueueBL1,1,...)` 请求超物理 L1，触发 L1 OOM 或 ND2NZ 越界；`bl1SizeValid`（`:1949`）误判（如 dtype size 用错、kAligned/nAligned 对齐参数错）→ 进 FULL_LOAD 路径但 B 实际放不下；改 `singleCoreN`/`singleCoreM` 不维持 N 全载（`:2013`）/M=DB_SIZE*baseM（`:2012`）契约 → round 调度错位、bl1Local 跨 round 复用边界破裂 |

> 命中点说明：file:line 取自 ops-transformer_A4W4 仓 `bsa_matmul_service.h` 与 ops-nn 仓 `mat_mul_v3` 源码 trace 锚点。覆盖 2 算子：1 attention（bsa_select_block_mask）+ 1 nn-matmul（mat_mul_v3）。与 AC-046（2 算子：dense_lightning_indexer_grad_kl_loss / quant_compressor，另含 6 例 GEMM debug 证据链）合起来共覆盖 4 算子 + 6 例 GEMM，无重叠。

## 判据/信号

精度与运行特征（任一命中即高度怀疑本 pattern）：

- **bit 漂移**（`bsa_select_block_mask` 特征）：row-constant 或 one-hot Q 输入正确，K-varying random Q 大面积错误；**相同输入多次运行结果不同**，第一次常为 0，后续偶发正确——这是 Q 单缓冲 L1 区被 K 覆写踩踏（Q/K event 复用或循环内误发 Q 的 `MTE1_MTE2`）的签名。
- **L1 OOM / ND2NZ 越界**（`mat_mul_v3` 特征）：BL1_FULLLOAD 路径下，大 M case 触发 L1 buffer 分配失败或 `DataCopy(bl1Local, bGlobal[offsetB], nd2nzParams)`（`mat_mul_v3_full_load_kernel_helper.h:170`）越界；小 M case（baseM 折半后进 L1）通过。这是 tiling 的 loadSize 误算（bias 未按 FP32 / dtype size 错 / l1Size 份额错）签名。
- **segment（N-block）边界集中错**（`bsa_select_block_mask`）：按 N-block 边界 dump CO1，大误差集中在 N-block 边界（`NZ` 集中、`max` 抬高），补 `FIX_M`（`bsa_matmul_service.h:451/:493`）后归零。
- **退化掩盖**：全部 FP32 + 被夹为零的 FP16 case 通过、非退化 FP16/BF16 case error ratio 75%~99% → 退化输出掩盖 fractal 布局错（两变体都成立）。
- **FULL_LOAD 资格误判信号**（`mat_mul_v3`）：`bl1SizeValid`（`matmul_v3_base_tiling.cpp:1949`）返回 true 但实际 B 放不下；或 `bL1CoreSplitFullLoadCheck`（`:1963-1970`）的硬约束（M∈[30848,98048]、N=K=512、BF16/FP16、BTrans、ND、no bias、no ATrans）被放宽后行为漂移。

**排除信号**（不是本 pattern）：

- 纯 Vector kernel 无 Cube fractal 布局 → 不是本 pattern。
- `bsa_select_block_mask` K pingpong 双缓冲配对完整（`:544/:546/:553`）、Q/K event 独立（`:228/:229`）仍错 → 转 AC-023（L1 NZ→L0B stride 维度错）或 K-tail 对齐（AC-046 子模式 5）。
- `mat_mul_v3` 非 BL1_FULLLOAD 路径（BASE 分核）仍 L1 OOM → base 短阵 tiling 问题，非本 pattern 的全载契约。
- 高阶 `MatmulImpl` 自管 L1/L0A/L0B/L0C、未走 FULL_LOAD 的普通 matmul kernel → 不属本 pattern（契约由模板托管）。

判别要点：先确认是否手写 fractal（`bsa`）或 FULL_LOAD 高阶路径（`mat_mul_v3`）；再确认失效是否在 Q 单缓冲复用边界（`bsa`）或 L1 预算契约（`mat_mul_v3`）；三者皆符即本 pattern。

## 规避

### 手写 fractal 单矩阵 L1 复用（`bsa_select_block_mask` 专属）

1. **复用矩阵与 pingpong 矩阵各占独立 event**：Q 单缓冲（`qBuf`，`:270`）跨 N-block 循环复用，K pingpong 双缓冲（`kBuf[0]/kBuf[1]`，`:272-273`）每 N-block 覆写，Q 与 K 的 `MTE2_MTE1`/`MTE1_MTE2` 配对必须用不同 event（`SYNC_MTE21_FLAG_Q` vs `SYNC_MTE21_FLAG_K[2]`，`:228-229`）。不可复用同一 event，不可在 N-block 循环内重复发 Q 的 `MTE1_MTE2`。

```cpp
// bsa_matmul_service.h ComputeMatmulChunk 的 Q 复用边界（已验证）
// 循环外：Q 一次载入，配完整 MTE2_MTE1/MTE1_MTE2
WaitFlag<HardEvent::MTE1_MTE2>(SYNC_MTE21_FLAG_Q);   // reverse: Q L1 上一 chunk 读完
CopyInQToL1(qChunkStart, qChunkSize);                 // 才能覆写 Q L1
SetFlag<HardEvent::MTE2_MTE1>(SYNC_MTE21_FLAG_Q);     // forward: Q 写完才能读
WaitFlag<HardEvent::MTE2_MTE1>(SYNC_MTE21_FLAG_Q);
for (nBlockIdx ...) {
    // K pingpong 用独立 event，不碰 Q 的 event
    WaitFlag<HardEvent::MTE1_MTE2>(SYNC_MTE21_FLAG_K[pp & 1]);
    CopyInKToL1(...);  SetFlag<MTE2_MTE1>(...);  WaitFlag<MTE2_MTE1>(...);
    MmadInner(...);  // Q 复用，K 每 block 翻转
    SetFlag<HardEvent::MTE1_MTE2>(SYNC_MTE21_FLAG_K[pp & 1]);
    FixCopyOut(...);  pp = (pp+1) & 1;
}
SetFlag<HardEvent::MTE1_MTE2>(SYNC_MTE21_FLAG_Q);     // 收尾释放 Q L1
```

2. **同 CO1 跨 N-block 累加靠 `isL0CInit` + `FIX_M` 配对**：`MmadInner` 的 `isL0CInit`（`:458`）首块传 `true` 清零 L0C、后续传 `false` 累加（`:550`）；累加依赖 `FixCopyOut` 的 `FIX_M`（`:493`，reverse：Fixpipe 完才能下一 N-block MMAD）与 `M_FIX`（`:475`，forward：MMAD 先于 Fixpipe）成对。`M_FIX` 只挡单 segment 内顺序，**不能**替代 N-block 间的 `FIX_M`。

3. **Q buffer 数 = 1 / K buffer 数 = 2 与 event 数绑定**：改 Q/K 缓冲份数须同步改 event 数（Q 单缓冲 → 1 event；K 双缓冲 → 2 event），不可改 buffer 不改 event。

### 高阶 API 全载路径（`mat_mul_v3` BL1_FULLLOAD 专属）

4. **L1 预算契约在 tiling 侧精确算**：`DoBL1FullLoadTilingBase`（`matmul_v3_base_tiling.cpp:1979-2022`）的 `loadSize` 公式（`:1995-1997`）须含 A1（`depthA1*baseM*baseK`）+ B1（`depthB1*baseN*baseK`）+ bias（`hasBias ? baseN*sizeof(FLOAT) : 0`）。bias 按 `DT_FLOAT`（`:1944`，最高精度保证），不可按 BF16/FP16 算。超限即 `while` 折半 `baseM /= NUM_HALF`（`:2008-2010`），不可手动跳过。

5. **`bl1SizeValid` 用对 L1 份额**：`:1949` 的 `(l1Size/NUM_HALF - biasSize) > kAligned*nAligned*bDtypeSize` 是"3/4 L1 阈值"的实际形态（l1Size 减半即预留 A1 区，再扣 bias）。改 dtype size / kAligned / nAligned 对齐参数须同步核 `bl1SizeValid`，不可只改一处。

6. **全载硬约束不可破**：`singleCoreN = args_.nValue`（`:2013`，N 全载不分核）、`singleCoreM = DB_SIZE * baseM`（`:2012`）、`depthB1 = stepN * stepKb`（`:1993`，B 全量 depth）。改 baseM/baseN 须同步核这三个契约；`bL1CoreSplitFullLoadCheck`（`:1963-1970`）的硬约束（M∈[30848,98048]、N=K=512、BF16/FP16、BTrans、ND、no bias）不可随意放宽。

7. **FULL_LOAD 资格判定按 supportNd2NzOnTheFly/alignedBl1FullLoad**：`:1938-1941` 的 `supportNd2NzOnTheFly` 与 `:1950` 的 `alignedBl1FullLoad` 决定走 ND2NZ 还是 GM 直读 L0；改 B format / nd2nzB 标志须重走资格判定，不可跨判定改路径。

### 不要这样修

8. **不靠"Q 单缓冲永远不被覆写"兜底**：Q 跨 N-block 循环复用，但跨 chunk（qChunkStart 变）必须重载 Q——`bsa` 当前 chunk 内 Q 不变（`:527-531` 一次载入），换 chunk 必须重发 Q 的 `MTE1_MTE2`（`:528`）/`MTE2_MTE1`（`:530-531`）。误把 Q 当永不覆写省掉 reverse dep → 跨 chunk Q 踩踏。

9. **不把 `mat_mul_v3` FULL_LOAD 当 kernel 问题查**：FULL_LOAD 路径 kernel 侧靠 `MatmulImpl` 自管，正确性契约在 tiling 的 L1 预算。L1 OOM 先查 `DoBL1FullLoadTilingBase` 的 loadSize/bl1SizeValid，不查 `AswBL1FullLoadKernelCopyInB1`。

10. **不把高阶 API / FULL_LOAD 当黑盒调 baseN/baseK**：改 baseN/baseK 须重算 `loadSize`（`:1995-1997`）+ `bl1SizeValid`（`:1949`）+ `depthB1`（`:1993`），任一项不同步即契约破裂。

### 验证纪律

11. 修复后优先复验 **随机 K-varying Q + 跨 chunk（qChunkStart 变）+ 大 M（FULL_LOAD 边界）** 的 case，不能只验 row-constant 或小 M。
12. `bsa_select_block_mask` 须做 repeated-call bit stability（Q 单缓冲 reverse dep 修复后跨 launch 必 bit-exact）。
13. `mat_mul_v3` 须覆盖 BL1_FULLLOAD 资格边界（M≈30848/98048、N=K=512、BF16/FP16、BTrans、ND、no bias 全组合），任一条件偏移即可能退出 FULL_LOAD 走 BASE，须重测。

## 关联优化技巧互引

- **AC-046 direct_mmad_fractal_layout_l1_reuse（同 pattern 总览）**：本文件是其变体补全。AC-046 覆盖 dense_lightning_indexer_grad_kl_loss / quant_compressor 的手写 fractal 五类经典失效（MTE1_MTE2 reverse dep / 同 CO1 PIPE_M / segment 共享 CO1 FIX_M / dValue 尾补零 ≠ panel 清零 / K-tail 按 dtype 对齐）+ 6 例 GEMM debug 证据链；本文件补 `bsa_select_block_mask`（Q 单缓冲跨 N-block 复用 + K pingpong 的独立 event 配对）与 `mat_mul_v3`（BL1_FULLLOAD 高阶路径的 L1 预算契约）两个变体。判别按"fractal 布局复用打破 + 退化输入掩盖"统一指纹；形态按复用边界（手写 reverse dep 缺失 vs 高阶 API 背后 tiling 契约误判）区分。
- **X06-l1-matrix-residency-reuse（techniques/）**：L1 矩阵驻留复用。本文件两变体都是 L1 residency 的正确性约束——`bsa` Q 单缓冲是 AC-046 子模式 1 推广到 chunk 级；`mat_mul_v3` BL1_FULLLOAD 是 L1 residency 在高阶 API 路径下的 tiling 契约。改 L1 复用策略（depthA1/stepKa/baseM/baseN）须同步核 reverse dep（手写）或 loadSize/bl1SizeValid（高阶）。
- **X07-l1-depth-stepk-stagger（techniques/）**：depthA1/stepKa 错峰。`mat_mul_v3` FULLLOAD 的 `depthA1 = DB_SIZE * stepKa`（`matmul_v3_base_tiling.cpp:1992`）即错峰契约；改 stepKa 须同步核 depthA1 与 loadSize（`:1995-1997`），错峰可降 baseK 但不可破 L1 预算。
- **X18-direct-mmad-handwritten-fractal（techniques/）**：绕过高阶 `MatmulImpl` 手写 fractal。`bsa_select_block_mask` 是 X18 路径的典型；`mat_mul_v3` 反例——用高阶 `MatmulImpl` 把 fractal 契约托管，正确性代价转移到 tiling（FULL_LOAD 资格 + L1 预算）。两路径权衡：不熟悉 fractal 布局优先高阶（X18 负优化条件），shape 驱动选择。
- **AC-022 grouped_matmul_llm_tile_retune（负优化，姊妹）**：tile baseM/baseN/baseK 选择。`mat_mul_v3` FULL_LOAD 的 baseM 折半循环（`:2008-2010`）是 tile retune 的正确性边界——retune 改 baseM 须同步核 L1 预算不破；`bsa` 的 `CUBE_BASE_BLOCK=128`（M/N 分块）同理。
- **AC-023 int8_cube_b_l1_l0b_stride_contract（负优化，姊妹）**：同属手写 fractal 的精确性代价。`bsa_select_block_mask` 的 `LoadDataMmB`（`bsa_matmul_service.h:409-424`，`LoadData2DParams` 的 `repeatTimes/srcStride`）若维度传错即 AC-023；先排 AC-021（N/K C0 对齐）再排 AC-023（stride 维度）再排本 pattern（复用/依赖层）。
