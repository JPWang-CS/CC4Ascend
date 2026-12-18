# ASW (Address Sliding Window) 滑窗 tile 调度 (偶数行 N 反转 / aswt window=4)（X40）

## 本质：硬件为什么需要 + 数学/算法原理 + 为什么有效（深挖）

**硬件动机**。Cube-dense 算子（GMM / 量化 BMM / 转置 BMM / GEMM）的输出由 M×N 个 L1 base 块组成（`mCnt × nCnt`，分别 `CeilDiv(M,baseM)` / `CeilDiv(N,baseN)`）。把这么多 base 块映射到核上的传统办法是"按线性 index 切核"，但有两类硬件痛点：

1. **`count % coreNum` 空转**。线性切核时若 `mCnt*nCnt` 不整除核数，尾核只分到一两个 base 块甚至 0 块，cube 核空转。GMM 大 group + 小 M/N（如 M=baseM、N=nCnt*baseN 极大）时尤其严重。
2. **L2 cache line 乒乓**。相邻 cube 核若按朴素行优先扫描 `(mIdx, nIdx)`，核 0 跑第 0 行 N 方向，核 1 跑第 1 行 N 方向——同一 B 矩阵的 N 行 cache line 被两核轮流驱逐，L2 命中率塌陷。A5 / A2A3 的 L2 容量有限（见硬件约束节 ini 真值），B 矩阵一旦被对端核挤出，下一轮访问即 DDR 回读。

ASW（Address Sliding Window）滑窗 tile 调度同时解这两点：把 M 方向的 `mCnt` 切成长度为 `window`（典型 `WINDOW_LEN=4`）的滑动窗口，窗口内 4 个 cube 核并行吃 M 的相邻 4 行、共享同一 `nIdx` 的 B 行；窗口推进时按"偶数行正扫 / 奇数行 N 反转"的蛇形（snake / boustrophedon）顺序，让相邻两窗口访问的 GM 区域首尾相接、最大化 L2 复用。

**数学原理**。设 M 方向 base 块数 `mCnt`、N 方向 `nCnt`、cube 核数 `aicNum`。朴素线性映射为 `index = blockIdx + round * aicNum`，`mIndex = index / nCnt`，`nIndex = index % nCnt`。ASW 改为按窗口重映射：

```
mCoreNum   = min(WINDOW_LEN, mCnt)         // 窗口核数，最多 4
mainRow    = mCnt / mCoreNum - 1           // 完整窗口轮数
rowIdx     = index / nCnt / mCoreNum       // 当前窗口行
mIndex     = rowIdx * mCoreNum + index % mCoreNum
nIndex     = (index / mCoreNum) % nCnt
if (rowIdx & 1) nIndex = nCnt - 1 - nIndex // 奇数行 N 反转（蛇形）
```

（dual_level_quant `dual_level_quant_batch_matmul_block.h:117/165-172` 原型；transpose_batch_mat_mul `asw_block_advanced.h:139-152` 同构 `mainWindow` 版）。窗口核数 `mCoreNum=min(WINDOW_LEN,mCnt)` 保证 `mCnt<4` 时退化为 `mCnt` 不空转；尾轮 `mTailCoreNum=mCnt-mCoreNum*mainRow` 单独处理（block.h:119-120）。窗口在 B/L2 上的收益来自：同一 `rowIdx` 内 `mCoreNum` 个核的 `nIndex` 是同一列偏移，B 行 cache line 被这 4 核共享；相邻 `rowIdx` 因 N 反转，前一轮尾列 = 后一轮首列，B 行驻 L2 不被中间列冲掉。

**为什么有效**。本质是"把 M 维的小窗口当作一个虚拟大核，再用 N 反转把窗口间的 B 访问缝合成连续 GM 地址流"。三条收益叠加：

1. **负载均衡**：`mCoreNum=min(4,mCnt)` 把 M 维 4 路并行化，单窗口内 `nCnt` 个 base 块均分给 4 核，`count%coreNum` 的尾核空转从"整个 mCnt*nCnt 取模"降到"窗口内 nCnt 取模"，对大 N 小 M 场景几乎消空转。
2. **L2 局部性**：窗口内 4 核读同一 B 行 → B 行 cache line 单窗口内复用 4 次；蛇形扫描让窗口 i 的末列与窗口 i+1 的首列相邻 GM 地址 → B 行跨窗口复用。
3. **片上预算解放**：window=4 是把"M 方向分核"这一维度的并行度上限钉死在 4，让 tiling 自由把 L1/L0 预算更多分给 K/N（stepK、depthA1、baseN），而不是为了填核而把 baseM 做大挤占 L1。

A5 上这套机制被 `BlockGroupedMatmulBuilder`（cgmct 库）/ `BlockSchedulerQuantBatchMatmulV3`（Blaze）/ `GroupedMatmulAswtScheduler`（cgmct aswt）作为内置 scheduler 封装，算子不再手写映射；A2A3 上 grouped_matmul 用 `thresholdDimM=5` 阈值在对角（diagonal）与简单线性两种映射间切换，transpose_batch_mat_mul A2A3 用 `mTileCntL2/nTileCntL2` 蛇形（同一思想的 L2 粒度变体）。

## 跨算子呈现

| 算子 | 类 | arch | 本算子呈现/变体 | 触发条件 | file:line |
|---|---|---|---|---|---|
| grouped_matmul | gmm | A5 + A2A3 | 对角/块均衡分核（diagonal / basic-block core mapping）；A5 non_quant 改由 `BlockGroupedMatmulBuilder` 内 `GroupedMatmulAswtScheduler` 实现等价均衡 | A2A3 `blockDimM>thresholdDimM(5)` 走对角；`blockDimM<=5` 或 `thresholdDimM==1`(310P) 退回 `mIdx=blk/blockDimN` 简单线性；A5 non_quant 恒走 ASWT scheduler | grouped_matmul.h:29（thresholdDimM=5，arch22；arch31 `__CCE_AICORE__==200` :27 =1）/ :92（阈值判）/ grouped_matmul_basic_kernel.h:52（`using BlockScheduler = GroupedMatmulAswtScheduler`） |
| grouped_matmul_add | gmm | A5 | ASWT window(4) + 偶数行 N 反转 block scheduler（cgmct 库内实现） | A5 arch35 `groupNum==1`（tailSplit 仅单组启用） | grouped_matmul_add_basic_cgmct.h:20（include `block_scheduler_grouped_matmul_aswt.h`）/ :46（`using BlockScheduler = GroupedMatmulAswtScheduler`）；window=4 逻辑在 cgmct 库头文件内，未在本仓 trace |
| grouped_matmul_finalize_routing | gmm | A5 | A5 cgmct Blaze basic block + ASWT scheduler with tail split（库外 cgmct 实现） | A5 全量化路径 | 算子内未单独 trace（cgmct basic block 在库外）；basic block 256 固定可能对小 m 浪费，但 scheduler tail-split 兜底 |
| matmul_reduce_scatter_v2 | MC2（matmul-communication fusion，Cube+Vector AIC/AIV） | A5 | Address-Sliding-Window matmul：rank-split M 上滑窗 + tail tile 单独切（`quantBmmV3TileTiling` / `quantBmmV3TailTiling` / `adaptiveSlidingWin` 三段 tiling） | A5 all paths（ASW kernel 在 quant_batch_matmul_v3 共享栈） | quant_bmm_reduce_scatter_tiling.cpp:674-711（`MutableTCubeTileTilingData` / `MutableTCubeTailTilingData` / `MutableAdaptiveSlidingWin`）/ :501（`CheckPerblockM: orgMValue%(PERBLOCK_SIZE*rankDim)==0`；不满足走 perblock 串行）/ :654（`tailM>0` 触发尾块路径）（JSON 原 trace "tiling.cpp:163-169 / :872" 指向同一文件不同锚点，实际为 quant_bmm_reduce_scatter_tiling.cpp，已核） |
| dual_level_quant_batch_matmul | nn-matmul（二级量化 mxfp4 GEMM，CV-fusion 1C2V） | A2A3 + A5 | ASWT 4 行滑窗 + 奇数行 N 反转（L2 局部性），单模板恒适用 | 恒适用（单模板 ASW CubeBound）；`mCoreNum=min(WINDOW_LEN=4, mCnt)` | dual_level_quant_batch_matmul_block.h:90（`WINDOW_LEN=4`）/ :117（`mCoreNum=min(WINDOW_LEN,mCnt)`）/ :119-120（`mTailCoreNum` 尾轮）/ :165-167（`mIndex/nIndex` 重映射）/ :170-172（`if(rowIdx&1) nIndex=nCnt-1-nIndex` 蛇形） |
| fused_quant_mat_mul | nn-matmul（quant batch matmul 融合激活类：fused quant matmul + epilogue activation） | A5 + A2A3 | ASW + epilogue 激活融合（ReLU arch35 / GELU arch22）注入为 `MatMulASWKernel` 模板参数 | arch35 `TPL_OPTYPE==RELU`（`MatMulASWKernel<...,FusedOpType::RELU>`）/ arch22 GELU（`EpilogueTypeTraits<fusedOpType>::Type`） | fused_quant_mat_mul.cpp:79-80（arch35 `MatMulASWKernel<...,FusedOpType::RELU>`，第 4 模板参注激活）/ :86-107（ABL1/AL1/BL1 FullLoad 三 ASW 变体同注 RELU）；MatMulASWKernel 实现位于 quant_batch_matmul_v3 共享栈 `qbmm_cube_on_the_fly.h:61`；swiglu_tiling.cpp:34（shapeInputWhiteList）/ :253（`halfL1=compileInfo_.l1Size>>1`）/ :275（`kSize*baseM*1<=halfL1` 白名单 L1 全载 A 校验） |
| gemm_v3 | nn-matmul（GEMM 类，addmm/baddbmm 累加场景） | A5 | 高阶 `MatmulImpl` API + AIC_ONLY + on-the-fly fixpipe（A5 ASW 栈）；`alpha==beta==1.0` 强制（on-the-fly 无法 fixpipe 阶段加 c）；另含 CalcTailBasicBlock 尾块扩核 + L2CacheHint A/B UNCACHE 两变体 | A5/arch35 `l0c2out=ON_THE_FLY`、`KERNEL_TYPE_AIC_ONLY`；`mCnt*nCnt>aicNum(8)` 触发尾块；`tilingData.l2CacheDisable` 非默认触发 UNCACHE | gemmv3_tiling.cpp:232（`abs(*alphaValue-1.0f)>epsilon \|\| abs(*betaValue-1.0f)>epsilon` 报错，on-the-fly 无 c 加的根因）；CalcTailBasicBlock / L2CacheHint 两变体在 arch35 tiling 内未单独 trace 到独立锚点 |
| quant_batch_matmul_inplace_add (QBMMIA) | nn-matmul（quant matmul + inplace add fusion；A5-only cube basic-API / Blaze-Tensor-API family） | A2A3 + A5 | 自适应滑窗分核（`AdaptiveSlidingWindow`，继承自 QBMMV3 基类）+ Blaze `BlockSchedulerQuantBatchMatmulV3`；`mBlockCnt/nBlockCnt/totalBlockCnt` 动态算，带 `mBaseTailSplitCnt/nBaseTailSplitCnt` 尾块重切 | 所有分支（cube basic / MX basic / MX Blaze / MX Blaze-without-batch）；`windowSize=min(WINDOW_LEN,mBlockCnt)` | quant_batch_matmul_inplace_add_cube_basic_api_tiling.cpp:30（`: AdaptiveSlidingWindowCubeBasicAPITiling`）/ :62（`isAFullLoad_` 选 TPL）/ qbmmia_mx_tensor_api_blaze.h:34（`using BlockScheduler = Blaze::Gemm::Block::BlockSchedulerQuantBatchMatmulV3<...>`）/ qbmmia_mx_basic_api_tiling.cpp:115-116（`mBaseTailSplitCnt/nBaseTailSplitCnt` 透传 withoutBatch）；WINDOW_LEN/windowSize 计算在基类 adaptive_sliding_window_tiling.cpp:576（QBMMV3 仓） |
| transpose_batch_mat_mul | nn-matmul（BatchMatMul-family；transpose-fused BMM） | A2A3 + A5 | A2A3：L2Cache tiling（`mTileCntL2/nTileCntL2` + 蛇形 reverse 扫描）；A5：ASW `aswWindow` 滑窗（偶数 row 反向 `nCntIndex`）替代 L2Cache tiling | A2A3：`mTileCntL2>1 \|\| nTileCntL2>1`（`enableL2Cache`）；A5：恒走 ASW（`mainWindow=min(aswWindowLen,mCnt)`） | transpose_batch_mat_mul_block.h:161（`enableL2Cache = (mTileCntL2>1 \|\| nTileCntL2>1)`）/ transpose_batch_mat_mul.h:224-226（A2A3 蛇形 `reverse=!reverse; nTileIndex=reverse?(nTileCntL2-1-i):i`）/ transpose_batch_mat_mul_asw_block_advanced.h:110-113（A5 `mainWindow=min(aswWindowLen,mCnt)`、`mainRow`、`tailWindow`）/ :139-152（A5 `if(rowIdx%2!=0) nCntIndex=nCnt-1-nCntIndex` 蛇形） |
| weight_quant_batch_matmul_v2 | nn-matmul（weight-only quantized batched matmul：权重伪量化 W8/W4 × 激活，含 antiQuant dequant + 可选 quant/bias） | A5 | arch35 ASW / IterBatch 用 s8s4 intrinsic（adaptive_sliding_window + iterbatch tiling 子类） | arch35 `supportMmadS8S4`（`Intrinsic_mmad s8s4` 平台支持） | weight_quant_batch_matmul_v2_adaptive_sliding_window_tiling.{h,cpp}（ASW 子类）/ weight_quant_batch_matmul_v2_iterbatch_tiling.{h,cpp}（IterBatch 子类，include ASW）/ weight_quant_batch_matmul_v2_tiling.cpp:334（`supportMmadS8S4 = res && mmad.find("s8s4")!=npos`） |

注：表内每条均经 file:line 核实；标注"未 trace"者（cgmct 库内 window=4 逻辑、gemm_v3 尾块/L2CacheHint 独立锚点、grouped_matmul_finalize_routing 库外 basic block）不在本仓可达，按纪律不编。

## shape 驱动选择（阈值 + 为什么）

阈值本质统一为"窗口核数 = min(WINDOW_LEN, 单维 base 块数)"，再叠加尾轮/尾块重切。各算子具体阈值与判定位置：

- **dual_level_quant_batch_matmul**（恒适用）：`mCoreNum=min(WINDOW_LEN=4, mCnt)`（block.h:117）。`mCnt<4` 时窗口退化为 `mCnt`（如 M=baseM 单行 → mCnt=1 → mCoreNum=1 → 无滑窗收益，仅线性映射）；`mCnt>=4` 时 4 核吃 4 行 M、共享 nCnt 列的 B。尾轮 `mTailCoreNum=mCnt-mCoreNum*mainRow`（:119-120），`mCnt%4` 余数进尾核。
- **transpose_batch_mat_mul A5**（恒 ASW）：`mainWindow=min(aswWindowLen, mCnt)`（asw_block_advanced.h:110-111）。`aswWindowLen` 来自 tiling（host 按形状配），`mainWindow>=mCnt` 时 `mainRow=0` 退化为单窗（mainRow=mCnt/mainWindow-1=0），无蛇形收益——这是 JSON `neg_when` 的来源。A2A3 走 L2Cache tiling：`enableL2Cache=(mTileCntL2>1||nTileCntL2>1)`（block.h:161），单维无切时关。
- **grouped_matmul A2A3**（阈值切换）：`thresholdDimM=5`（grouped_matmul.h:29，`5 is obtained by tests`），`blockDimM<=5` 退回 `mIdx=blk/blockDimN` 简单线性不做对角；310P（`__CCE_AICORE__==200`）`thresholdDimM=1` 恒简单线性（:27）。A5 non_quant 恒 ASWT，无阈值。
- **QBMMIA / weight_quant**（自适应，基类算）：基类 `windowSize=min(qmmv3_tiling_const::WINDOW_LEN, mBlockCnt)`（QBMMV3 adaptive_sliding_window_tiling.cpp:576），子类透传。`mBlockCnt<aicNum` 且整除时开 full-load（cube_basic_api:237、streamk:322 `ASWT_A_FULL_LOAD_WINDOW_LEN=4`）。尾块 `mBaseTailSplitCnt/nBaseTailSplitCnt` 重切（cube_basic_api:303-304）。
- **fused_quant_mat_mul SwiGLU**（白名单）：`kSize*baseM*1<=halfL1(=l1Size/2)` 且 shape 在 `shapeInputWhiteList`（17 组 LLM shape）内（swiglu_tiling.cpp:34/:253/:275）。非白名单 GRAPH_FAILED——为保 L1 全载 A 性能牺牲通用性。
- **gemm_v3 A5**（on-the-fly 前置）：`alpha==beta==1.0` 强制（gemmv3_tiling.cpp:232），不满足直接报错——on-the-fly fixpipe 无法在 fixpipe 阶段加 c，故 addmm 累加语义在 A5 退化。尾块 `mCnt*nCnt>aicNum(8)` 触发 `CalcTailBasicBlock` 按 `BASIC_BLOCK_K_128_BYTE`(128B 对齐) 阈值动态扩 mCnt/nCnt。
- **matmul_reduce_scatter_v2**（perblock 整除）：`orgMValue%(PERBLOCK_SIZE*rankDim)==0`（quant_bmm_reduce_scatter_tiling.cpp:501）才公式化切分 M（滑窗 over rank-split M）；不满足走 perblock 串行，禁 M-split。

## 实现变体对比（A2A3 vs A5 / 算子间差异）

**四条 ASW 落地路径**：

- **手写映射 + 蛇形（A5 自有模板）**：dual_level_quant（block.h）、transpose_batch_mat_mul A5（asw_block_advanced.h）。直接在算子 kernel 内写 `WINDOW_LEN=4` + `rowIdx&1` 反转，不依赖外部库。window 常量硬编 4。
- **cgmct / Blaze 内置 scheduler**：grouped_matmul A5 non_quant（`GroupedMatmulAswtScheduler`）、grouped_matmul_add（同）、QBMMIA Blaze 路径（`BlockSchedulerQuantBatchMatmulV3`）。算子只声明 `using BlockScheduler = ...`，窗口/蛇形/尾切逻辑全在库头文件（block_scheduler_grouped_matmul_aswt.h / BlockSchedulerQuantBatchMatmulV3），window=4 在库内（未 trace）。优点是算子侧零代码；缺点是改窗口逻辑要动库。
- **基类自适应 + 子类透传**：QBMMIA / weight_quant 的非 Blaze 路径继承 QBMMV3 `AdaptiveSlidingWindow*BasicAPITiling`（cube_basic_api_tiling.cpp:30 `: AdaptiveSlidingWindowCubeBasicAPITiling`）。基类算 `windowSize/mBaseTailSplitCnt`，子类 `CopyV3BasicApiTilingData` 透传。
- **L2Cache tiling 蛇形（A2A3 同源变体）**：transpose_batch_mat_mul A2A3（block.h:161 + .h:224-226）。思想同 ASW（窗口内复用 + 蛇形），但粒度是 L2 tile（`mTileCntL2/nTileCntL2`）而非 M 行 base 块；A5 改用 `aswWindow` 替代因 L2 容量与核数比例不同（见硬件约束）。

**A2A3 vs A5 差异**：

- **transpose_batch_mat_mul**：A2A3 用 `mTileCntL2/nTileCntL2` L2 tiling + 蛇形（block.h:161、.h:224）；A5 用 `aswWindow` M 行滑窗 + `rowIdx%2` N 反转（asw_block_advanced.h:110-150）。同一蛇形思想，A2A3 在 L2 粒度、A5 在 base 块粒度。迁移时不能照搬 L2 tiling 参数。
- **grouped_matmul**：A2A3 `thresholdDimM=5` 在对角/简单线性间切换（grouped_matmul.h:29/:92）；A5 non_quant 恒 `GroupedMatmulAswtScheduler`（basic_kernel.h:52），无阈值分支。
- **fused_quant_mat_mul**：arch35（A5）ReLU 直接 `MatMulASWKernel<...,FusedOpType::RELU>`（fused_quant_mat_mul.cpp:79-80）；arch22（A2A3）GELU 走 `EpilogueTypeTraits` 注入，且 910B2 不支持内置 Erf/Tanh 须手写有理多项式近似（见负优化 AC-020）。
- **window 常量一致性**：`WINDOW_LEN=4` 跨算子跨 arch 统一（dual_level_quant block.h:90、QBMMV3 mix_basic_api_tiling.cpp:28、streamk `ASWT_A_FULL_LOAD_WINDOW_LEN=4` :35），是 ASW 的经验最优值（"4 行"= 单 L2 cache line 内 B 行复用倍数 vs 窗口推进开销的平衡点）。

## 收益

- **cube 利用率**：大 group + 小 M/N 的 GMM 场景，`count%coreNum` 空转从整 mCnt*nCnt 取模降到窗口内 nCnt 取模，dual_level_quant / grouped_matmul 小 M 大 N 几乎消空转。
- **L2 命中率**：窗口内 4 核共享 B 行 cache line（4 倍复用）；蛇形让窗口间 B 行首尾相接驻 L2。dual_level_quant block.h:169 注释明确"按奇偶行进行蛇形走位，提高 L2 命中率"。
- **片上预算解放**：window=4 钉死 M 方向并行度上限，tiling 可把 L1/L0 预算更多分给 K/N（depthA1/baseN），而非为填核把 baseM 撑大挤 L1。
- **负载兜底**：尾轮 `mTailCoreNum` / 尾块 `mBaseTailSplitCnt` 重切，非整除场景不空转也不越界。
- **融合免费**：ASW 模板化后 epilogue（ReLU/GELU/累加/quant）作为模板参注入，不破坏 tile 调度（fused_quant_mat_mul.cpp:79-107 四个 ASW 变体同注 RELU）。

## 负优化条件

- **mCnt<4 窗口退化无收益**：dual_level_quant `mCnt<4` → `mCoreNum=mCnt` 退化为线性；QBMMIA `mBlockCnt<WINDOW_LEN` 同理（adaptive_sliding_window_tiling.cpp:576 `min`）。M 极小场景 ASW 不优于朴素线性。
- **grouped_matmul_add tailSplit 仅 groupNum==1**：多组时窗口内跨 group 边界 B 不连续，ASWT 不启用尾块重切。
- **grouped_matmul A2A3 大 N 小 M 对角被绕过**：`blockDimM<=5`（如 blockDimM=4 但 blockDimN 极大）时退回 `mIdx=blk/blockDimN` 简单线性（grouped_matmul.h:92），大 N 方向负载不均——对角策略被阈值挡掉。
- **transpose_batch_mat_mul A5 `mainWindow>=mCnt`**：`mainRow=0` 单窗（asw_block_advanced.h:112），无蛇形；`aswWindowLen` 配置不当（tiling 给过小值）会碎片化。
- **gemm_v3 on-the-fly 无法 alpha/beta 累加**：A5 `alpha==beta==1.0` 强制（gemmv3_tiling.cpp:232），addmm/baddbmm 累加语义在 A5 退化为纯 mm + 外部加；为性能（on-the-fly 省 UB 中转）牺牲 fused 累加。
- **gemm_v3 L2CacheHint UNCACHE 误用**：大矩阵避免单次 sweep 撞满 L2 才 UNCACHE；小矩阵本可全驻 L2 时 UNCACHE 反增 DDR 流量。
- **fused_quant_mat_mul SwiGLU 白名单硬卡**：非 17 组白名单 shape 直接 GRAPH_FAILED（swiglu_tiling.cpp:209-212），非通用；新 shape 须扩白名单 + 重验 `kSize*baseM<=halfL1`（:275-281）。
- **fused_quant_mat_mul SwiGLU deqQuantScale 预加载被禁**：swiglu.h:29-30 注释"预加载 deqQuantScale 模板，增量 case 性能恶化，先不使用"，故 `MatmulConfig=CONFIG_NORM`；增量（非典型）case 预加载 scale 反劣。
- **weight_quant 无 s8s4 强走**：910B 无 `Intrinsic_mmad s8s4`，`supportMmadS8S4=false`（tiling.cpp:334）强走 arch35 ASW → illegal intrinsic。
- **matmul_reduce_scatter_v2 perblock 不整除禁 M-split**：`orgMValue%(128*rankDim)!=0`（quant_bmm_reduce_scatter_tiling.cpp:501）走 perblock 串行，禁 M-split 滑窗，性能劣化。
- **debugMode 残留静默杀核**：matmul_reduce_scatter_v2 `MC2_DEBUG_ONLY_CUBE=1` / `MC2_DEBUG_ONLY_AICPU=4` 非 0 时 swap cWork/recvBuffer 或跳计算，是静默 perf killer / no-op kernel。

## debug 失效模式（related_negopt AC-0xx）

ASW 本身是 tile 调度，失效多发生在"调度与下游 epilogue / 跨核交接 / 写回对齐"的接缝处。按 related_negopt 分：

- **AC-016 mixed_aic_aiv_coreidx_crosscore_hang**（grouped_matmul_finalize_routing / matmul_reduce_scatter_v2 A2A / weight_quant / dual_level_quant 1C2V）：ASW 把 tile 分给 cube 核后，下游 V→C→V 或 1C2V 跨核交接若 `GetBlockIdx()` 没折算成业务 core id（AIV 上 `blockIdx/GetTaskRation()`），AIC/AIV 落到不同 workspace slot/flag task → 一侧 Set 一侧 Wait 不上 → 507014 卡死。dual_level_quant controller.h:52-55 已正确折算；matmul_reduce_scatter_v2 a2a_vec_reduce_fp16_bf16.h:295-310 `coreIdx=GetBlockIdx()/GetSubBlockNum()`。tail/early-return 分支（block.h:81 `singleCoreM/N==0 continue`）若跳过 `SetAivToAic` 会让对端 `WaitFlag` 永等。
- **AC-008 datacopypad_blocklen_byte_alignment**（dual_level_quant / grouped_matmul_add / grouped_matmul_finalize_routing）：ASW 尾轮 `mBaseTailMain/mBaseTailLast/nBaseTailMain/nBaseTailLast`（dual_level_quant block.h:128-131）是非 baseM/baseN 倍数的尾块，DataCopyPad 写回时 `blockLen=curSingleN*sizeof(T)` 若非 32B 对齐会整数除截断丢尾行。dual_level_quant 用 `DataCopyPad2D`（tool_arch35.h:50-94）字节粒度兜底；grouped_matmul_add `curSingleN*4` 非 32B 对齐时 yGm 末列丢字节。
- **AC-034 fp32_epilogue_multiply_order**（fused_quant_mat_mul / QBMMIA / dual_level_quant）：ASW + 激活/量化 epilogue 融合时，cube 内 fixpipe 多 fp32 因子串行乘（`MulAddDst(cFp32, cTmp, x1L0*x2L0)`）乘序与 golden 不一致，near-zero 元素 max_rel 放大。须按 golden 顺序逐步乘不预合并标量（dual_level_quant vf.h:102-103/:145 固定乘序；fused_quant_mat_mul 反量化 epilogue scale→perTokenScale→bias/logit）。
- **AC-021 int8_cube_n_c0_alignment**（QBMMIA / weight_quant / grouped_matmul_finalize_routing）：INT8/FP8 cube fractal `C0=32`，`baseN/baseK` 必须 32 对齐，ASW 的 `nCnt=CeilDiv(N,baseN)` 依赖 baseN 整除 32，否则尾列读写错位 → 小 N（N=16/48）shape 精度失败。
- **AC-023 int8_cube_b_l1_l0b_stride_contract**（QBMMIA / weight_quant / grouped_matmul_finalize_routing / dual_level_quant）：ASW 多 K-tile 累加 / K-tail 清理时，B 侧 `LoadNzL1ToZnL0B_2d` 的 `srcStride/colC0Stride` 语义是当前 tile 的 K 维（kLen）不是 baseN，错配 mismatch≈15-39%。dual_level_quant cube_compute_tools.h:116-144 `bL0Load2dParams.srcStride=CeilAlign(nL1Align*ONE_BLK_SIZE, L0AB_OPERATE_UNIT=512)`。
- **AC-012 multi_task_pipeline_drain**（dual_level_quant / grouped_matmul_add / weight_quant）：ASW 单核多 round 复用 UB/TBuf（dual_level_quant `cFp32Ub` 双 slot `cFp32BufId`），MTE3 异步写回期复用须 `SetMte3ToV/WaitMte3ToV` 配对（vec_compute.h:374-383）；Init 预 SetFlag（cube_compute.h:122-129）是 ping-pong 启动惯例，drain 时 EndSync 全部 WaitFlag。
- **AC-038 fetch_eventid_inner_loop_wrap**（dual_level_quant）：ASW K loop 内 flag id 静态 constexpr（cube_compute.h:75-79 `EVENT_MTE1_MTE2_ID=2` 等），按 `%level1ScaleKL1Size` 条件 Set/Wait 无动态分配；改 K loop 边界须保证条件 Set/Wait 数量配对。
- **AC-019 vcv_1c2v_tile_split_dynamic_quant**（dual_level_quant）：1C2V `MIX_AIC_1_2` 双 AIV 切 M（vec_compute.h:129-136 `CalcRealMSizeForVec` subBlockIdx==0/1），ASW tile 与双 AIV M 分治须对齐；`realML0Size<128` 尾块 vec1 可能 return（:349-352）但仍须参与 V2C flag。
- **AC-020 gelu_erf_tanh_manual_approx_910b2**（fused_quant_mat_mul arch22）：910B2 不支持内置 Erf/Tanh，ASW + GELU epilogue 须 AIV 手写 `erf=x*P(x²)/Q(x²)`（clip[-3.92,3.92]）+ `gelu_tanh` exp 公式（clip[-8.8,8.8]），否则编译失败。
- **AC-022 grouped_matmul_llm_tile_retune**（grouped_matmul / grouped_matmul_add）：LLM 大 shape（M=512/1024, K=1024+, N=2560+）下 ASW 的固定 `baseM/baseN`（grouped_matmul_add BEST_BASEN=256/MAX_BASEM=256 硬编）tile 循环过多，须粒度扫参，别盲目信默认。
- **AC-035 atomic_scatter_add_datacopypad**（grouped_matmul_finalize_routing / grouped_matmul_add）：ASW 把 tile 映射到核，多核 blockIdx 的 `(mIdx,nIdx)` 映射到同一 yGm offset（blockDimM>5 错峰时）产生 atomic 串行；high-collision + offset-collision 必测。A5 `cGlobal` 直接写避开此问题。

## 硬件约束（ini 真值）

ASW 的 window=4、A2A3 vs A5 调度差异由 L2 容量与核数比例决定。原始数字真值取 `AscendC_platform/*.ini`：

| SoC（语义 arch） | l2_size (B / MB) | ai_core_cnt | vector_core_cnt | l1_size (B) | ub_size (B) | ASW 相关 |
|---|---|---|---|---|---|---|
| Ascend910B（910B 老 SKU） | 33554432 / 32MB | 30 | 0 | 1048576 / 1MB | 262144 / 256KB | L2 仅 32MB，A2A3 L2Cache tiling 假设不成立 |
| Ascend910B2（A2A3 / 910B 代表） | 201326592 / 192MB | 24 | 48 | 524288 / 512KB | 196608 / 192KB | L2 192MB 容得下 B 行 cache line 多窗口复用，L2Cache tiling（mTileCntL2/nTileCntL2）成立 |
| Ascend910B4 | 100663296 / 96MB | 20 | 40 | 524288 / 512KB | 196608 / 192KB | L2 减半，L2Cache tiling 容量收紧 |
| Ascend910_9362（A5 / 950） | 176160768 / ~168MB | 20 | 40 | 524288 / 512KB | 196608 / 192KB | L2 ~168MB，cube 核数 20（=A2A3 24 的 5/6），ASW window=4 在此核数比例下均衡 |
| Ascend910_9372（A5 / 950 变体） | 201326592 / 192MB | 20 | 40 | 524288 / 512KB | 196608 / 192KB | L2 192MB 同 A2A3，但核数 20，故 A5 用 base 块粒度 aswWindow 而非 L2 tile 粒度 |

**关键修正**：JSON `manifestations.transpose_batch_mat_mul.neg_when` 称"A5 L2 仅 32MB（vs A2A3 192MB）"——按 ini 真值，A5（Ascend910_9362 ~168MB / 9372 192MB）L2 并非 32MB，32MB 是 **Ascend910B**（老 910B SKU，非 A2A3 代表也非 A5）。A5 弃 L2Cache tiling 改 aswWindow 的真实原因是 **核数从 24 降到 20（cube）+ L2/core 比例变化 + base 块粒度调度比 L2 tile 粒度更细更适配 ASWT scheduler**，非单纯 L2 容量。本表为权威真值，JSON 描述在此点失准。

**window=4 的硬件依据**：`WINDOW_LEN=4` 跨算子跨 arch 统一（dual_level_quant block.h:90、QBMMV3 mix_basic_api_tiling.cpp:28、streamk :35），对应 cube 核单 L2 cache line（典型 64-128B）内 B 行被 4 核复用的倍数，是"复用收益 vs 窗口推进开销"的经验最优点（grouped_matmul.h:29 注释 `5 is obtained by tests` 是同源经验，thresholdDimM=5 与 WINDOW_LEN=4 是同族阈值）。
