# GMM 类 base 模板（深度版）

以 `grouped_matmul` 为基准，整合 6 个 GMM 类算子的 per_branch_trace：`grouped_matmul` / `grouped_matmul_activation_quant` / `grouped_matmul_add` / `grouped_matmul_finalize_routing` / `grouped_matmul_swiglu_quant_v2` / `quant_grouped_matmul_inplace_add`。

trace 真源：`ops-transformer_AI/gmm/${op}/op_kernel/` 与 `op_host/op_tiling/`。

## 数学本质（优化出发点）

GMM = 一组矩阵乘，每 group 一个 MatMul，组间 M/N/K 可变。变体算子在此基础上叠加：

| 算子 | 数学 |
|---|---|
| grouped_matmul | y_i[m,n]=x_i[m,k]×weight_i[k,n]，groupList 切 M/K 轴 |
| grouped_matmul_activation_quant | MXFP8 GMM → gelu_tanh → per-block(MX) 在线量化出 FP8 + E8M0 scale |
| grouped_matmul_add | K 轴分组 inplace-add：y_i += x_iᵀ×weight_i，FP32 累加 |
| grouped_matmul_finalize_routing | 量化 GMM + MoE finalize-routing：按 row_index atomic-scatter-add 进 y(batch,n) + shared_input residual |
| grouped_matmul_swiglu_quant_v2 | 量化 GMM → SwiGLU → per-token 动态量化（6 量化场景 × 双芯片） |
| quant_grouped_matmul_inplace_add | 量化 GMM 后原地加，scale 粒度（pertensor/perchannel/MX pergroup）决定融合路径 |

核心矛盾：
1. **多 group 边界 + group 间 M 不均** → cube 利用率不均，需在 M/N block 维做对角/块调度。
2. **量化分支多（A8W8/A8W4/A4W4/MX/FP8/FP4 + perchannel/pertoken/pergroup/MX）** → Vector 预处理/反量化 + Cube matmul 协同决定 AIC:AIV 比例（1:0 / 1:1 / 1:2）与 workspace 交接开销。
3. **weight ND/NZ、transpose 与否、bias/scale/offset 组合** → TilingKey 空间庞大，host 按 shape/量化/dtype 选模板与 baseM/baseN/baseK tile。

## 对角线分核（A2A3 base 核心）

### 阈值（已 trace，含注释）
```
thresholdDimM = 5      // grouped_matmul.h:29 注释 "obtained by tests"，大/小 shape 阈值
thresholdDimM = 1      // 310P 走纯行优先
thresholdBlockNum = 8  // finalize_routing utils.h:19-23 注释 "obtained by tests, basic block threshold in both directions"
```

### 算法（MNBlockIdxCompute，grouped_matmul.h:90-113）

**简单路径**（blockDimM ≤ 5）：行优先线性映射
```
mIdx = (curBlock - count) / blockDimN
nIdx = (curBlock - count) % blockDimN
```
相邻 block 的 (mIdx, nIdx) 在 N 方向连续 → 相邻核写相邻输出列 → A2A3 同地址冲突。仅在 blockDimM 小时用。

**对角线窗口路径**（blockDimM > 5）：相邻 block 沿对角线推进，(m,n) 在 M/N 两方向都错开 → 不写同一 GM 区域。窗口边长含尾部 `blockDimM % 8` 处理。

### 为什么是 5
注释明示 "obtained by tests"。M 维块数 ≤5 时输出区域窄，相邻核冲突概率低，行优先更划算；>5 时冲突成瓶颈，对角线收益超过其计算开销。

### 跨算子差异
- **grouped_matmul_add**：blockDimM>5 错峰映射在 grouped_matmul_add.cpp:187-202，阈值同。无注释说明依据（标 untraced-依据）。
- **grouped_matmul_finalize_routing**：utils.h:143 MNBlockIdxCompute，deterministicFlag=1 强制退回顺序映射（correctness 路径，不走对角）。

## A2A3 base pipeline 结构

### 纯 cube 单阶段（NO_QUANT / QUANT_INT8 / INT32）
A2A3 cube-only（IsIntDataType()，y=INT8/INT32 强制，grouped_matmul_tiling.cpp:1196-1199）。`GMMCompute::Process` 主循环（grouped_matmul.h:278-318）：
```
WaitPreTaskEnd
for group: UpdateMnConfig/SetMNConfig
  while curBlock < curCount: MNBlockIdxCompute; MMCompute(mm.IterateAll 写 yGm); VectorCompute
PostCompute; SetNextTaskStart
```
mm.SetLocalWorkspace 占一半 UB（`__CCE_AICORE__==200` 时 TOTAL_UB_SIZE/2，grouped_matmul.h:472-476）。

### CV 融合（V→C→V）
量化/反量化变体（A8W8O16、antiquant、A8W4、finalize_routing、swiglu_quant、activation_quant、inplace_add 的 T-C 分支）走 1C2V MIX_AIC_1_2：
- **AIV 预处理**（反量化 weight / 拆 int4 / ND→NZ）→ CrossCoreSetFlag C2V
- **AIC cube** mm.Init/IterateAll → GetTensorC → CrossCoreSetFlag C2V
- **AIV epilogue**（dequant / swiglu / per-token quant / scatter-add）→ CrossCoreSetFlag V2C

flag 配对错或 coreIdx 算错即挂死（见 neg-optimization.md AC-016）。

### cube/vector 双发射 prefetch（grouped_matmul_add 独有）
grouped_matmul_add.cpp:236-247 手写 1 级 prefetch：`Process` 循环里先调 `computeOp.MmCompute(lastMnConfig)` 再 `MmComputePrepare(当前)`，即上一 tile 的 cube 计算与当前 tile 的 SetTensorA/B/SingleShape 数据准备重叠。cubeNum 首次==0 时跳过（:338-341），末尾补一次 MmCompute。

## TilingData 结构

grouped_matmul.cpp:123-220：
```
GMMTilingData:
  gmmBaseParams    # group 数 / 各 group M/N/K / 布局
  mmTilingData     # 单 group matmul 的 baseM/baseN/baseK
  gmmArray         # 多 group 偏移地址数组
```
grouped_matmul_finalize_routing / swiglu_quant_v2 在此基础上扩 scale/bias/pertokenScale/logit/rowIndex 等 quant 字段。

## 类层次（grouped_matmul 已 trace :114/:323/:377）
```
GMMProcess<ComputeType>               # :114 单 group 处理（MatMul + 后处理）
  └── GMMGroupMSparseProcess          # :323 group M=0 跳过的稀疏变体
GMMCompute<...>                        # :377 顶层编排（遍历 group + 分核调度）
```
finalize_routing 用 `QuantGroupMatmul<Param<...>>`；swiglu_quant_v2 用 `GMMSwigluQuantPipelineSchedule`；A8W4 用 `GMMA8W4MSDCompute(New)`；A4W4 用 `GMMA4W4Compute`。

## A5 base（arch35 + cgmct Blaze/gmm_infra）

### 目录结构
```
op_kernel/arch35/{non_quant, quant_adaptive_sliding_window_templates,
                  weight_quant_basic_block, weight_quant_vcv_basic_block}/
gmm/common/cgmct/{kernel,block,tile}/   # CUTLASS 式模板库（部分算子在 cgmct sdk 内，本仓未含源）
op_kernel/gmm_infra/{arch/gmm_arch.hpp, gemm/, epilogue/, layout/, detail/}
```

### A5 分核：ASWT + TailSplit
`GroupedMatmulAswtScheduler` / `GroupedMatmulAswtWithTailSplitScheduler`（adaptive sliding window）：按 group 边界 + 4 行滑窗 + 尾块二分再切（`UpdateTailTile` / `CalcTailBasicBlock`）。A5 支持同地址并行，无需 A2A3 错位规避，用规则滑窗减少无效偏移。
- non_quant：`GroupedMatmulAswtScheduler`（grouped_matmul_basic_kernel.h:52）
- weight-quant：`GMMWeightQuantBasicController` / `GMMWeightQuantResplitController` + TailResplit
- swiglu/inplace_add/finalize_routing：`GroupedMatmulAswtWithTailSplitScheduler`

### A5 base tile（CalBasicBlock）
grouped_quant_matmul_tiling.cpp:1293-1327（多算子复用）：
```
baseM = min(mSize, 256)  CeilAlign CUBE_BLOCK(16) 或 L1_ALIGN_SIZE(32)
baseN = min(nSize, 256)  CeilAlign(transB ? CUBE_BLOCK : L1_ALIGN_SIZE)
baseK = min(GetShapeWithDataType(128, aDtype), kSize)  CeilAlign CUBE_REDUCE_BLOCK(32)
MX: baseK 再 CeilAlign MXFP_BASEK_FACTOR(64), baseN 对齐 64
```
non_quant 路径由 L0A/L0B/L0C + DB_SIZE 反推再按 mCnt/nCnt/remainCoreNum 平衡（non_quant_tiling.cpp:45-90）。

### A5 cgmct Blaze 框架（Block/Kernel/Epilogue 解耦）
- `BlockGroupedMatmulBuilder<MatmulMultiBlockBias>` — non_quant（grouped_matmul_add_basic_cgmct.h:30）
- `BlockMxMmAicToAivBuilder` — MX 全量化 AIC↔AIV（swiglu mxquant.h:27）
- `BlockQuantMatmulBuilder<QuantMatmulMultiBlock>` — MX on-the-fly（inplace_add qgmm_inplace_add_cube_on_the_fly.h:49）
- `BlockMmadFixpipeDequant<MatmulWithScale>` — T-T 随路 dequant（inplace_add cube_basic_api.h:49）
- `BlockMmadBuilder + TileCopy<DAV3510>` — T-C mix（inplace_add mix_online_dynamic.h:49）
- `GMMFRWeightQuantResplitController + WeightQuantVcvMatmulBasicBlock` — MxA8W4 伪量化

cgmct 库内部 pipeline（L1/L0 tile、CrossCore flag、UB acquire-release）不在本仓，未逐行 trace。

## L0/L1 buffer 约定

### L0 双缓冲（A2A3 static tiling）
grouped_matmul_utils.h:178-180（已确认）：
```
STATIC_TILING_DEPTH_A1_B1 = 8   # depthA1/depthB1
STATIC_TILING_STEP_KA_KB  = 4   # stepKa/stepKb
DOUBLE_BUFFER_L0A_L0B     = 2   # dbL0A/dbL0B
```
A2A3 static tiling 路径走编译期定（grouped_matmul.cpp:98-103）。

### L0C 双缓冲条件（A5）
grouped_quant_matmul_tiling.cpp:1349-1350：
```
dbL0C = (baseM*baseN*4*2 ≤ l0cSize) ? 2 : 1
```
A5 l0cSize=256KB（950x.ini），即 baseM*baseN ≤ 32768 才双缓冲。

### L1 三缓冲（A5 MXFP8）
activation_quant CanEnableThreeL1Buffer（basic_api_tiling.cpp:90-116）：MX pergroup + !transA + `commonL1Size + max(aL1Size, bL1Size) ≤ l1Size/2` 时 l1BufNum=3，否则 2。三缓冲占更多 L1，大 baseM/baseN 时退化二缓冲（自动）。

### L1 depthA1/depthB1（A5）
grouped_matmul_add CalAswtL1Tiling:169-194：depthA1=l1Size/2/baseM/baseK/dtypeSize，超 L1 时大边减半；stepKa=depthA1/2 对齐 stepKb=depthB1/2 取整互约，保证 `depth%(stepK*stepMN)==0`。

## 硬件规格参考（已 trace ini）

| SoC | ai_core_cnt | L1 | UB | L0A/L0B | L0C | L2 |
|---|---|---|---|---|---|---|
| Ascend910B1（A2A3） | 24 | 512KB | 192KB | 64KB | 128KB | 192MB |
| Ascend910_9362（A3） | 20 | 512KB | 192KB | — | — | — |
| Ascend950DT_950x（A5） | 8（AIC:AIV=1:2，16 AIV） | 512KB | 248KB | 64KB | 256KB | 32MB |
| Ascend950PR_9599（A5） | 36 | 512KB | 248KB | — | — | — |

注：A5 L0C 比 A2A3 翻倍（128KB→256KB），UB 略增（192→248KB）。L0A/L0B/L0C 在 ini 中未直接列名（用 cube_m/n/k_size=16 fractal 粒度），L0 容量真值标 "未从 ini 直接取到"，已从 tiling 公式反推。

## A2A3 vs A5 分核本质差异

| | A2A3 | A5 |
|---|---|---|
| 同地址并行 | 不支持 | 支持 |
| 分核策略 | 对角线错位规避（thresholdDimM=5） | 规则滑窗（ASWT）+ TailSplit |
| 相邻核关系 | 必须错开输出区 | 可直接相邻 |
| 尾块处理 | thresholdBlockNum 取模 | TailSplit 二分再切 |
| inplace-add 写回 | workspace + SetAtomicAdd + DataCopyPad | cGlobal 直接原子写 GM |
| L0C | 128KB | 256KB（翻倍） |
| 范式 | Membase（TQue/TBuf） | Regbase/Blaze（cgmct Block/Kernel/Epilogue） |

迁移要点：A2A3→A5 对角线约束可放开，先功能等价保留 tile，profiling 确认同地址并行生效后再简化。inplace-add 类（grouped_matmul_add / finalize_routing / inplace_add）A5 用 cGlobal 原子直写避开 A2A3 的 workspace+atomic handoff 链路。

## 相关
- [分支总表](branches.md)
- [优化技巧汇总](optimization-techniques.md)
- [负优化专篇](neg-optimization.md)
- [分核详解](split-and-core.md)（2D split / GEMV 阈值）
