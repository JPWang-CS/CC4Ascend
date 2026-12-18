# other 类 base 模板（深度版）

本类收录跨 5 个 op_class 但未单独建子目录的 6 个算子，trace 真源 `_traces_other.json`：

| 算子 | op_class | base 算子？ | 仓真源 |
|---|---|---|---|
| mat_mul_v3 | nn-matmul | 是（GEMM base） | `ops-nn/matmul/mat_mul_v3/` |
| batch_mat_mul_v3 | nn-matmul | 衍生（batched GEMM） | `ops-nn/matmul/batch_mat_mul_v3/` |
| quant_batch_matmul_inplace_add | nn-matmul | 衍生（量化 GEMM + inplace add） | `ops-nn/matmul/quant_batch_matmul_inplace_add/` |
| quant_batch_matmul_v4 | nn-matmul | 衍生（量化 GEMM 多模式） | `ops-nn/matmul/quant_batch_matmul_v4/` |
| allto_all_matmul | mc2 | 通信融合 GEMM | `ops-transformer_AI/mc2/allto_all_matmul/` |
| attention-common（shared FIA/FA/PFA/MLA framework） | attention | 注意力公共 tiling+kernel 框架 | `ops-transformer_AI/attention/common/` |

后两者另有专项知识库：MC2 通算重叠详见 `mc2/base-template.md`（X28/X29/X30/X31），attention 在线 softmax 详见 `attention/base-template.md`（X13/X19）。本文件聚焦四类 GEMM 的共性 base，以 `mat_mul_v3` 为 canonical 基准（trace 自 `mat_mul_v3.cpp` / `op_tiling/matmul_v3_base_tiling.cpp` / `op_tiling/arch35/aswt_tiling.cpp`）。

## 数学本质（优化出发点）

稠密 GEMM：`Y = β·self + α·(A @ B) + bias`，M×K @ K×N → M×N。本类所有算子都基于这条 K 缩减 GEMM，再叠加：

| 算子 | 叠加语义 |
|---|---|
| mat_mul_v3 | α/β(addmm) + transpose(A/B) + bias + WeightNz + FP32 splitK |
| batch_mat_mul_v3 | batch 维（≤4）+ broadcast-batch（A.batch==1 或 B.batch==1）+ biasWithBatch + GEMV 退化（B.lastdim==1）|
| quant_batch_matmul_inplace_add | 量化（MX E8M0 / HIFLOAT8 per-tensor）+ inplace add（yRef 既输入又输出）|
| quant_batch_matmul_v4 | 量化（pertensor/perchannel/pergroup/perblock/MX/perTile/K-C/K-G/int4 非对称）+ offset_w |
| allto_all_matmul | AlltoAll 通信 + permute + matmul 三段融合，comm→trans→compute 序为 MC2 硬约束 |
| attention-common | 两段 GEMM（S=softmax(QK^T/√d+bias+mask)、O=P·V）+ 在线 softmax rescale 跨块合并 |

核心矛盾（四条，所有 base 优化都围绕它们）：

1. **cube 占用率 / L1 驻留 / MTE2 带宽 三者权衡**。MN 大→base 分核；K 大→切 K；MN 小 K 大→stream-K/split-K；MN=1→GEMV 退化；N 非对齐→fixpipe NZ2ND。
2. **量化分支多（pertensor/perchannel/pertoken/pergroup/perblock/MX/FP8/FP4/int4sym/int4asym）+ Cube↔Vector 协同**决定 AIC:AIV 比例（1:0 / 1:1 / 1:2）与 workspace 交接开销。scale 形状/dtype 决定走 cube 折叠（SetQuantVector）还是 vector 后乘。
3. **A2A3 同地址冲突 vs A5 同地址并行**：A2A3 分核必须对角线错位规避（thresholdDimM=5），A5 支持同地址并行可用规则滑窗（ASWT）+ TailSplit。
4. **op-level TilingKey 空间庞大**（mat_mul_v3：A2A3 6 维 / A5 7 维；qbmm_v4：5 维位域 × ~96 dtype 组合）→ host 按 shape/量化/dtype 选模板与 baseM/baseN/baseK tile，静态 kernel 框架按 ORIG_DTYPE 编译期裁剪。

## A2A3 base（arch22，910B）

### 选模板（DoSelectTiling 顺序，base_tiling.cpp:1405-1416，first-match wins）
```
DoBL1FullloadWithFixpipe → DoAL1FullLoad → DoBL1FullLoad → DoCommonTiling
DoSelectTiling 后 DoTilingKey 拼 6 维: LOADMODE / SPLITCOREMODE / FIXOPTI / MIXND2NZ / SPECIALOPT / FP32ADDMM
```
- **全载**（LOADMODE=AL1/BL1_FULLLOAD）：单轴维数 > aicNum 且 aL1+bias<3/4·L1(=393216B)，stationary 矩阵一次驻留 L1，省重复 GM→L1（aswt_tiling.cpp:45-103）
- **切 K**（SPLITCOREMODE=SINGLE/MULTI/DETERMINISTIC/NKM/GM_TO_L1）：K≥aicNum·MULTI_CORE_SINGLE_K 且 ceil(M/128)·ceil(N/128)<aicNum/2 时沿 K 切提占用；DETERMINISTIC 走 per-core 私有 slot 两阶段归约保 batch 一致性
- **fixpipe 非对齐**（FIXOPTI=VEC_NZ2ND_UNALIGNOUT）：N>128 & N%16!=0 走 vec NZ2ND 转换避免 fixpipe 越界
- **MIX ND2NZ**（MIXND2NZ=TRUE 头部串行 / TRUE_PARALLEL CVP 并行）：supportL0c2out 平台 ND 输入随路 nd2nz，内轴 256-512B 收益大

### base pipeline（MatmulBaseKernel，mat_mul_v3.cpp:256）
MatmulImpl 高阶 API 三阶段：
```
CopyIn(MTE2 GM→L1) → Compute(L1→L0A/L0B→L0C mmad) → CopyOut(L0C→fixpipe→GM)
```
tiling 控制 depthA1/depthB1/stepKa/stepKb/dbL0c 双缓冲；mm.SetLocalWorkspace 占一半 UB（`__CCE_AICORE__==200` 时 TOTAL_UB_SIZE/2）。

### cube/vector 双发射 prefetch（部分量化变体 + 独有 batched GEMM）
CV 融合走 1C2V MIX_AIC_1_2：AIV 预处理（反量化 weight / 拆 int4 / ND→NZ）→ CrossCoreSetFlag C2V → AIC cube mm.IterateAll → GetTensorC → CrossCoreSetFlag C2V → AIV epilogue（dequant / inplace add）→ CrossCoreSetFlag V2C。flag 配对错或 coreIdx 算错即挂死（见 neg-optimization AC-016）。

## A5 base（arch35，950，Blaze/Cmct 框架）

### 目录结构
```
op_kernel/arch35/            # Blaze/Cmct 子目录
gmm/common/cgmct/             # CUTLASS 式模板库（部分算子在 sdk 内）
```

### 选模板（按 priority，MatMulV3PrioritiesMap / GetBatchMatMulV3Priorities）
A5 DAV_3510 priority（tiling_strategy.h:39-48，first IsCapable wins）：
```
K_EQUAL_ZERO(0) → TO_MUL(1) → TO_MULTI_MUL(2) → STREAM_K(3) → MERGE_BATCH(4)
  → ITER_BATCH_BROADCAST(5) → ITER_BATCH_BASICAPI(6) → ITER_BATCH(7)
  → AL1_FULL_LOAD_BASIC(8) → BL1_FULL_LOAD_BASIC(9) → BASIC_ASWT(10) → BASE(999)
```
DAV_RESV（supportMmadS8S4 → A8W4 int8 cube 路径）是 5 元素子集，复用 arch35 模板。

### base pipeline（Blaze Gemm，CUTLASS 式 kernel/block/tile/epilogue 解耦）
- **API_LEVEL=BASIC**（MatMulActKernel）：通用 Act kernel，layout 弱类型
- **API_LEVEL=TENSOR**（MatMulBasicKernel）：Blaze layout-aware，Te::NDExtLayoutPtn 显式 layout，L0A/B 利用率更优；fp32 splitK / 非连续 view / DAV_RESV 强制回 BASIC（aswt_tiling.cpp:317-331）

### base tile（ResetBaseDav3510，tiling_helper.cpp:147）
```
baseM 默认 256；L1 512KB；abL1TensorSize*4≤l1Size 时 l1BufferNum=4 否则 2（4-db 升级）
dbL0C = (baseM·baseN·4·2 ≤ l0cSize=262144B) ? 2 : 1
```

### L0C2Out 三档（aswt_tiling.cpp:336 GetL0C2Out）
- **ON_THE_FLY**：对齐 N 直出，K≤256 & M≥256 & 多轮 & N·cDtype%128==0
- **ND_FIXPIPE_1_1**：1cube:1vec（fp16/bf16 对齐 fixpipe）
- **ND_FIXPIPE_1_2**：1cube:2vec（非对齐 N，需 NZ2ND 转换，强制 aivNum==2·aicNum）

## buffer 约定（跨四类 GEMM 共性）

### L0/L1 双缓冲（A2A3 static tiling，grouped_matmul_utils.h:178-180）
```
STATIC_TILING_DEPTH_A1_B1 = 8   # depthA1/depthB1
STATIC_TILING_STEP_KA_KB  = 4   # stepKa/stepKb
DOUBLE_BUFFER_L0A_L0B     = 2
```

### L0C 双缓冲条件（A5，grouped_quant_matmul_tiling.cpp:1349-1350）
```
dbL0C = (baseM·baseN·4·2 ≤ l0cSize) ? 2 : 1
```
A5 l0cSize=256KB → baseM·baseN ≤ 32768 才双缓冲；A2A3 l0cSize=128KB → baseM·baseN ≤ 16384。

### L1 四缓冲（A5 ASW_BASIC，asw_basic_tiling.cpp:65）
`abL1TensorSize·4≤l1Size` 时 l1BufferNum=4 否则 2。qbmm_inplace_add MX 路径 CanOpenFourBufferByL1Estimate 同判据。

### depthA1/stepKa（精确语义）
- `stepKa = depthA1 / DB_SIZE`（单缓冲槽 baseK 数）
- `DB_SIZE=2` 双缓冲
- `depthA1 = L1 总 baseK 数`（含双缓冲）
- 错峰 stepKa 8→4（OptimizeLoadBalanceBasicKernel base_tiling.cpp:870-872）：aicNum==24 & baseM·baseN==32768 & baseK==128/dtype & 轮次<4·aicNum & !ATrans & fp16/bf16 时

### L1 depthA1（A5 grouped_matmul_add CalAswtL1Tiling:169-194）
`depthA1=l1Size/2/baseM/baseK/dtypeSize`，超 L1 时大边减半；stepKa=depthA1/2 对齐 stepKb=depthB1/2 取整互约，保证 `depth%(stepK·stepMN)==0`。

### L1 三缓冲（A5 MXFP8 / activation_quant，basic_api_tiling.cpp:90-116）
MX pergroup + !transA + `commonL1Size + max(aL1Size, bL1Size) ≤ l1Size/2` 时 l1BufNum=3 否则 2；大 baseM/baseN 自动退二缓冲。

## 硬件规格参考（已 trace ini / tiling 公式反推）

| SoC | ai_core_cnt | L1 | UB | L0A/L0B | L0C | L2 |
|---|---|---|---|---|---|---|
| Ascend910B1（A2A3） | 24（cube=24,vec=48） | 512KB | 192KB(196608B) | 64KB | 128KB(131072B) | 192MB（B4 物理 168MB，tiling 端反纠正）|
| Ascend910_9362（A3） | 20 | 512KB | 192KB | — | — | — |
| Ascend910_93 | （AICPU 通信后端）| 512KB | 192KB | — | — | — |
| Ascend950DT_950x（A5） | 8（AIC:AIV=1:2，16 AIV） | 512KB(524288B) | 248KB(253952B) | 64KB | 256KB(262144B) | 32MB |
| Ascend950PR_9599（A5） | 36 | 512KB | 248KB | — | — | — |

注：A5 L0C 比 A2A3 翻倍（128KB→256KB），UB 略增（192→248KB）。L0A/L0B/L0C 在 ini 中未直接列名（用 cube_m/n/k_size=16 fractal 粒度），L0 容量真值从 tiling 公式反推。

## A2A3 vs A5 base 本质差异

| | A2A3（910B） | A5（950） |
|---|---|---|
| 同地址并行 | 不支持 | 支持 |
| 分核策略 | 对角线错位规避（thresholdDimM=5）+ calOrder L2 cache 对角 | 规则滑窗（ASWT）+ TailSplit 二分再切 |
| inplace-add 写回 | workspace + SetAtomicAdd + DataCopyPad | cGlobal 直接原子写 GM |
| L0C | 128KB（baseM·baseN≤16384 双缓冲）| 256KB（≤32768 双缓冲，翻倍）|
| 通信后端（MC2） | AICPU（HCCL，需 batch_mode=1 SetScheduleMode SyncAll） | CCU1.0（低时延，Eager NnopbaseSetHcclServerType/Graph CreateCcuTask）|
| 范式 | Membase（TQue/TBuf）+ Catlass（910B AlltoAllMatmul 手写） | Regbase/Blaze（cgmct Block/Kernel/Epilogue）+ Cmct（cube 手写回退） |
| ND2NZ | 头部串行 V_HEAD / CVP 并行（MIXND2NZ_TRUE_PARALLEL） | DEPTH_MAXIMIZED L1 深缓冲 + AdaptiveSlidingWindow |
| fixpipe 非对齐 | VEC_NZ2ND_UNALIGNOUT（base_tiling.cpp:1863/1872/2632） | ND_FIXPIPE_1_1/1_2（Blaze L0C2Out） |
| dtype int4 cube | int4b_t mmad 原生（MSD A8W4） | supportMmadS8S4 → DAV_RESV 走 arch35 cube 模板 |

迁移要点：A2A3→A5 对角线约束可放开，先功能等价保留 tile，profiling 确认同地址并行生效后再简化。inplace-add 类（quant_batch_matmul_inplace_add / grouped_matmul_add）A5 用 cGlobal 原子直写避开 A2A3 的 workspace+atomic handoff 链路。MC2（allto_all_matmul）A5 走 CCU 替 AICPU，CrossCore flag 同步机制（pipeline.h:75-93 CrossCoreSetFlag<0,PIPE_MTE3>(8) + WaitFlag(8) + SetFlag<2>(9)）保持。

## 相关
- [分支总表](branches.md)
- `gmm/base-template.md`（GEMM 同源，GMM = 多 group GEMM）
- `mc2/base-template.md`（allto_all_matmul 通算重叠 X28/X29/X30/X31）
- `attention/base-template.md`（attention-common 在线 softmax X13/X19）
- `common/general-techniques.md`（通用 cube/vector 协同、L1 驻留、stream-K）
