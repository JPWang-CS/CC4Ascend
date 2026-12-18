# L2 cache hint 自适应 (单核独占禁 / 多核共享开)（X08）

## 本质：硬件为什么需要 + 数学/算法原理 + 为什么有效（深挖）

**硬件事实**。A2A3（910B）SoC L2 = 192MB（FA compileInfo 读到 B4=96MB / B4_1=168MB，单核 ini 的 `l2_size=4194304` 是核内 L1.5 作用域不是全片 L2），A5（950）SoC L2 = 128MB。L2 是**全片核间共享**的最后一级 cache，所有 AIC/AIV 共争。`GlobalTensor::SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE)` 是 per-tensor 的软件 hint：命中后该 tensor 的 GM 访问绕过 L2（直接 GM↔L1/UB），不再占用/污染 L2 行。

**数学/算法原理**。矩阵乘 C[M,N]=A[M,K]×B[K,N]（含 GMM/FR 的 B=weight）的访存复用度由 M 维分核决定：

- 单核独占整 M（blockDimM==1，或 M<=baseM / curBaseM>=mSize / mL1Size>=mSize）：每个 weight 列只被本核读一次，复用度=1。L2 缓存它毫无收益——读完后该 cache 行立即被驱逐，且驱逐过程挤掉别的热数据（thrash）。此时**禁 L2**净省 cache 占用与驱逐带宽。
- 多核切 M（blockDimM>1，或 M>baseM / mL1Size<mSize）：同一 weight 列被多个 M-tile 复用，复用度=blockDimM。L2 缓存它让第二核起命中，省 GM 带宽。此时**开 L2 normal**。

A5 FR 把这条原理推广成两个判据的析取（resplit_controller.h:159 `weightL2Cacheable = (mL1Size < mSize) || isCacheLineUnaligned`）：M 跨 L1 pass（mL1Size<mSize）即等价多核切 M 的"权重被多次读"；`isCacheLineUnaligned`（kSize%128!=0，int4 时 %256!=0）是 cache 行对齐补偿——K 不齐时 L2 行末填充浪费大，关 L2 让 GM 顺序读更优。

**为什么有效**。单 M 场景 weight 只读一次 → L2 是纯开销（写进即驱逐，且占热数据位置）；多 M 场景 weight 跨核复用 → L2 命中省 GM 重读。attention 类（IFA/QLI）另有一条独立逻辑：KV 张量在 paged/分块访问下碎片化，单 KV 量超 L2（IFA: `kvSize*kvTypeSize*2 >= l2CacheSize*1.2`）或布局不友好（NZ/BNSD 或 BSH 且 numKvHeads==1）时，KV 进 L2 只会持续 thrash，关掉让每个分页块直读 GM 反而稳。

MC2 类（AllGather+MatMul / MoE distribute）走的是第三条路：通信窗口区（window）是跨卡/跨核 streaming 写入的数据，被并发写且**无跨 tile 复用**，缓存会污染 L2 且无收益，显式关 cache。AllGather-MatMul 另用 swizzle（Zn/Nz block 重排）让相邻核读相邻 block，**主动利用** L2 局部性（与 disable 相反的正向优化）。

FA B4_1 走第四条路：不直接 SetL2CacheHint，而是**通过缩小 nRatio（8→4）缩小 bmm1 单 tile 的 S2 步长**让单核 active 工作集（`origDataPerCore`/`totalAttnData`）适配 per-core L2 分区（`l2CacheSize/max(aicNum,aivNum)`），属间接 L2 适配。

## 跨算子呈现

| 算子 | 类 | arch | 本算子呈现/变体 | 触发条件 | file:line |
|---|---|---|---|---|---|
| grouped_matmul_add | gmm | A2A3 | weight `SetL2CacheHint(DISABLE)` 当 blockDimM==1 | `mnConfig.blockDimM == 1`（单 M 列独占） | op_kernel/grouped_matmul_add.cpp:329-330 |
| grouped_matmul_finalize_routing | gmm | A2A3 | weight `SetL2CacheHint(DISABLE)` 当 blockDimM==1（三处变体：base/a8w4_msd/a8w4_msd_l1_opt） | `mnConfig.blockDimM == 1` | op_kernel/grouped_matmul_finalize_routing.h:362-364 / _antiquant_a8w4_msd.h:368-369 / _antiquant_a8w4_msd_l1_opt.h:375-376 |
| grouped_matmul_finalize_routing | gmm | A5 | weight `SetL2CacheHint(DISABLE)` 当 `!weightL2Cacheable` | `weightL2Cacheable = (mL1Size < mSize) \|\| isCacheLineUnaligned` 为假 | op_kernel/arch35/weight_quant_basic_block/gmm_fr_weight_quant_vec_compute.h:191-193（消费者）/ gmm_fr_weight_quant_resplit_controller.h:159（判据源）/ :138/:141（cache 行对齐） |
| grouped_matmul_activation_quant | gmm | A5(arch35) | bGlobal + x2ScaleGlobal 二元自适应 `SetL2CacheDisableIfNeeded`（DISABLE/NORMAL 二选一） | `curBaseM >= mSize`（M 单 tile 装下整 M 维）→ DISABLE；否则 NORMAL | gmm/common/cgmct/kernel/kernel_gmm_activation_mxquant.h:204-213（定义）/ :322（调用 `SetL2CacheDisableIfNeeded(Get<MNK_M>, baseM)`） |
| quant_batch_matmul_v3 | nn-matmul | A2A3 | weight `SetL2CacheHint(DISABLE)` 当 M<=baseM（四处变体：bf16/bf16_opt/cube_basic/pertoken_opt） | `m_ <= baseM_`（bf16/bf16_opt/pertoken_opt）/ `matmulTilingData.M <= baseM`（cube_basic，禁 x2Global weight） | ops-nn/.../quant_batch_matmul_v3_bf16.h:74-75 / _bf16_opt.h:77-78 / _cube_basic.h:82-83 / _pertoken_opt.h:78-79 |
| all_gather_matmul_v2 | MC2 | A2A3 | L2 swizzle（Zn/Nz block 重排）主动利用 L2 局部性（非 disable，正向优化） | aiv_mode：`swizzlCount`/`swizzlDirect` 由 CoC code 表驱动 GetBlockIdx→MnBlockIdxCompute 重排 m/n tile 迭代序 | op_kernel/all_gather_matmul_aiv_mode.h:173-174（字段）/ :247-248（"家里tiling写死"）/ :251（GetBlockIdx）/ :436-437/:463-464/:509（swizzle 传入 MnBlockIdxCompute）；host：op_host/.../all_gather_matmul_aiv_mode_tiling.cpp:64-66（code 掩码解析） |
| moe_distribute_dispatch | MC2 | A2A3,A5 | tokGlobal（window 区）`SetL2CacheHint(DISABLE)` | LocalWindowCopy 读 window（跨卡 AllToAll streaming 写入）；非 OOM 模式 | op_kernel/moe_distribute_dispatch.h:772（消费）/ :720（LocalWindowCopy 定义）/ :896（调用点） |
| moe_distribute_dispatch_v3 | MC2 | A2A3,A5 | tokGlobal（window 区）`SetL2CacheHint(DISABLE)`（v3 复用 v2 kernel） | LocalWindowCopy 读 window 区；无 OOM 守卫（恒设） | op_kernel/moe_distribute_dispatch_v2.h:1428（消费）/ :1384（LocalWindowCopy 定义）/ :1625（调用点）；另 :478（winDouble，OOM 路径） |
| flash_attention_score | attention | A2A3 | nRatio 8→4 间接适配 L2（B4_1=168MB 专属） | `IsB41L2CacheOptimizable()`：l2CacheSize==168MB 且 BF16/FP16 且 (origDataPerCore>=perCoreL2 \|\| totalAttnData>=perCoreL2) 且 (BSND 或 SBH 特定 shape) | op_host/arch22/flash_attention_score_tiling_general.cpp:3237-3239（nRatio）/ :897-916（IsB41L2CacheOptimizable）/ :2767-2769（s1BasicBlock） |
| incre_flash_attention | attention | A2A3 | keyGm/valueGm `SetL2CacheHint(DISABLE)` 当 l2CacheOffFlag_ | 二选一：(a) KV 量超 L2：`kvSize*kvTypeSize*2 >= l2CacheSize*1.2`；(b) perfMode==CUBE_VIEW_MM_DD 且 (KV 布局 NZ/BNSD 或 BSH 且 numKvHeads==1) | op_host/incre_flash_attention_tiling.cpp:368-375（KV 量）/ :729-743（布局，UpdateL2CacheOffFlag）/ :2969（写 tilingData）；消费 op_kernel/incre_flash_attention_allvec_new.h:698-704 / 855-862 |
| quant_lightning_indexer | attention | A5(arch35) | keyGm/kScaleGm `SetL2CacheHint(DISABLE)` 当 setL2DisableFlag | `tSize / batchSize <= s1BaseSize`（短序列：单核一次读完 key/scale） | omni-ops/.../ai_infra_quant_lightning_indexer_kernel.h:194（flag 读 constInfo）/ :183（s1BaseSize）/ :444-446（kScale）/ :457-459（key）；flag 定义 op_kernel/quant_lightning_indexer_common.h:122 |
| mhc_post | mhc | A2A3(arch22) | x/hOut/hRes/hPost 四张量恒设 `SetL2CacheHint(DISABLE)`（arch22 base 无条件） | arch22 Membase 路径（标量 GetValue 读 GM，禁 L2 避免标量读污染大块 x/hOut 的 L2 行） | op_kernel/arch22/mhc_post.h:115-118（xGm/hOutGm/hResGm/hPostGm 四行）；arch35 同名文件**未设**（未 trace 是否遗漏） |
| mhc_pre_backward | mhc | A2A3,A5 | gradXPostOptionalGm `SetL2CacheHint(DISABLE)` 当 withGradXPost_ | `withGradXPost_`（initParams.grad_x_post != nullptr，即配置了 gradXPost workspace） | omni-ops/.../ai_infra_manifold_constrained_hyper_connection_pre_grad.h:365（消费，cluster 标 kernel.h:260 为旧路径行号）/ :361/:363（withGradXPost_ 判定） |

> 注 1：QLI 此技巧**仅 arch35**，arch22 QLI 无 `setL2DisableFlag`/`SetL2CacheHint`（未 trace 到，cluster 标 "A2A3,A5" 实际只在 A5 落地）。IFA 此技巧 arch20(310P)/arch22 均有消费者（arch20 cube_310P_kvquant.h:1116 同样消费 l2CacheOffFlag），host 判据在公共 tiling.cpp。
> 注 2：mhc_post arch35 base 未设 L2CacheHint，cluster 标注 "可能因 A5 L2 语义不同或遗漏——未验证 A5 是否需要"，列为 untraced。
> 注 3：moe_distribute_dispatch_v3 的 op_kernel 目录复用 v2（v3 仅 op_host/op_api 独立），故 trace_refs 指向 `moe_distribute_dispatch_v2.h`。
> 注 4：incre_flash_attention 不在 cluster v2 的 ops_covered(11 算子) 内（cluster 已重构剔除），但旧文件已验证其真实存在两条独立判据，作为补充保留。
> 注 5：grouped_matmul_activation_quant 的 `SetL2CacheDisableIfNeeded` 在公共 cgmct kernel 定义（arch35 独占文件 `grouped_matmul_activation_quant_mxquant.h` 仅 93 行无此函数），cluster 简写为 `mxquant.h` 实指公共 `kernel_gmm_activation_mxquant.h`。

## shape 驱动选择（什么 shape 触发、阈值、为什么是这些阈值）

**GMM/QBMM 类（M<=baseM 或 curBaseM>=mSize）**。baseM 是单核单 tile 的 M 步长。当 M<=baseM（qbmm）/ curBaseM>=mSize（activation_quant）即一个 M-tile 装下整 M 维，单核独占。典型：MoE routing 输出 M=单 token / 极小 batch。无硬阈值，由 tiling 的 baseM/singleM 自然决定。qbmm 四变体（bf16/bf16_opt/cube_basic/pertoken_opt）判据统一 `m_ <= baseM_`（cube_basic 用 `M <= baseM`），命中即禁 weight（cube_basic 禁 x2Global=weight）。

**GMM FR A5（L1 M-split + cache line）**。两个独立判据：
- `mL1Size < mSize`：mL1Size = ceil(mSize, ceil(mSize, M_L1))（resplit_controller.h:154-156），M_L1=256。等价 mSize>256 时 mL1Size<mSize 必然成立（多 L1 pass → weight 复用 → 开 L2）；mSize<=256 时 mL1Size==mSize → 关 L2。
- `isCacheLineUnaligned`：`kSize % 128 != 0`（int8 cache 行 128B=128 元素）/ `kSize % 256 != 0`（int4 256 元素，:138/:141）。K 不齐 → L2 行末填充浪费 → 开 L2 反而劣化。

析取为假（即 mSize<=256 且 K 对齐）才禁 L2。注释根因："缓存大小128B，对应8bit为128个元素 / 4bit为256个元素"。

**GMM activation_quant（curBaseM>=mSize）**。与 GMM_add 的 blockDimM==1 同构——curBaseM 是当前 group 切出的 baseM（受 groupList 的 splitValue 影响），mSize 是该 group 的 M 维。curBaseM>=mSize 即"当前 tile 的 M 已覆盖整 group M"=单核独占整 M。命中后 bGlobal（weight）+ x2ScaleGlobal（weight 的 MX scale）**同步**禁/开——因 scale 与 weight 同生命周期同复用度。

**FA B4_1（per-core L2 工作集）**。阈值链（general.cpp:897-916）：
- perCoreL2 = l2CacheSize / max(aicNum, aivNum)
- origDataPerCore = 8 × min(128, alignedS1) × alignedS2 × calcTypeSize × 2（bmm1+bmm2 双 pass 工作集估算）
- totalAttnData = alignedS1 × alignedS2 × calcTypeSize
- 触发：l2CacheSize == 168MB（B4_1 硬筛）且 (origDataPerCore>=perCoreL2 或 totalAttnData>=perCoreL2) 且 dtype∈{BF16,FP16} 且 (BSND 或 SBH 特定 shape)。命中后 nRatio 4（默认 8）、s1BasicBlock 64（默认 128），让单 tile 步长适配 per-core L2 配额。

**IFA KV 量阈值**。`kvSize*kvTypeSize*2 >= l2CacheSize*1.2`（tiling.cpp:372）。系数 1.2 注释根因："考虑K、V，1.2为关闭L2Cache的系数"——KV 双张量加上 20% 安全余量，超 L2 即 thrash 必然，关掉。

**IFA 布局阈值**。仅 perfMode==CUBE_VIEW_MM_DD（即 gqaKvNZFlag_ 触发的 NZ KV 量化路径，:708-709）下：KV 布局 NZ/BNSD（碎片化分形访问不友好），或 BSH/BSND 且 numKvHeads==1（无 GQA 复用，KV 每核独读）。实测经验型，无解析阈值。

**QLI 短序列阈值**。`tSize / batchSize <= s1BaseSize`（kernel.h:183）。tSize/batchSize 即单 batch token 数，s1BaseSize 是单核 M-tile（S1_BASE_SIZE，tSize<=64 时减半 :178-180）。短序列单核一次读完 key/kScale → 无复用 → 禁 L2。等价"单核独占 M"的 attention 版。

**MC2 window 区（无条件）**。moe_distribute_dispatch / v3 的 window 区是跨卡 AllToAll 写入的 streaming 数据，被多核/多卡并发写且每个 token 只读一次，无任何复用判据——直接恒设 DISABLE。all_gather_matmul_v2 的 swizzle 则相反：B-matrix 跨 M-tile 复用高，用 swizzle（CoC code 表写死的 swizzlCount/swizzlDirect）重排迭代序提升 L2 命中。

**MHC 类（标量读污染）**。mhc_post arch22 对 x/hOut/hRes/hPost 全设 DISABLE：hRes/hPost 用 GetValue 标量读 GM（小粒度），禁 L2 避免标量读污染大块 x/hOut 的 L2 行（标量读会占满 cache 行但只用 4B）。mhc_pre_backward 的 gradXPost 单次顺序读（每 bsChunk 一次），禁 L2 避免污染 h_mix_grad/x_rs 等复用高的 workspace。

## 实现变体对比（A2A3 vs A5 / 算子间差异，本质区别）

**A2A3 直 hint vs A5 推导 hint**。A2A3（gmm_add/FR base/qbmm/mhc_post）直接读 `blockDimM==1` 或 `m_<=baseM_` 调 `SetL2CacheHint`，单点判定。A5（FR weight_quant_basic_block / activation_quant）把判据拆成布尔经参数下传或封装成 `SetL2CacheDisableIfNeeded`：FR A5 走 1C2V MIX 架构 weight 在 V 侧消费、判据在 C 侧 controller 算，必须参数化传递（resplit_controller.h:157-159 → vcv_basic_block.h:222 → vec_compute.h:191-193）；activation_quant 的 `SetL2CacheDisableIfNeeded` 在 cgmct 公共 kernel 内自包含判据（kernel_gmm_activation_mxquant.h:204-213），调用点 :322 传 mSize+baseM。本质逻辑一致（M 是否多 pass 复用 weight），A5 多了 cache-line 对齐判据与参数化传递。

**GMM 类（M 独占）vs Attention 类（KV 工作集）vs MC2 类（streaming window）**。本质区别在禁 L2 的目标张量与动机：
- GMM/QBMM：禁 **weight**（B 侧）+ 同步 weight scale。动机=单核独占 M 时 weight 复用度=1。
- IFA：禁 **key+value**（KV 侧）。动机=KV 量超 L2 或布局碎片化导致 thrash。
- QLI：禁 **key+kScale**。动机=短序列单核读完，无复用。
- FA：**不直接禁**，而是缩 nRatio 适配 per-core L2 工作集。
- MC2 distribute：禁 **tokGlobal/window**（通信窗口区）。动机=streaming 数据无复用，缓存纯污染。
- MC2 AllGather-MatMul：**不禁反开**，用 swizzle 重排迭代序主动利用 L2（B-matrix 跨 M-tile 复用）。
- MHC：禁 **标量读路径张量**（hRes/hPost/gradXPost）。动机=避免小粒度标量读污染大块复用数据的 L2 行。

**IFA host-kernel 分离 vs 其他 kernel 内判**。IFA 判据在 host tiling（UpdateL2CacheOffFlag）算成 `l2CacheOffFlag_` uint32 写进 TilingData（:2969），kernel 侧（allvec_new.h:698/855）读 flag 后调 SetL2CacheHint，并用 `#ifndef ASCENDC_OOM` 包裹（OOM 模式禁用此优化省编译体积）。GMM/QBMM/QLI/MHC 则判据直接在 kernel 内算（blockDimM/m_<=baseM_/setL2DisableFlag 是 constInfo 字段或 tiling 常量），无需 host 介入。activation_quant 介于二者之间：判据在 kernel 内但封装成命名函数。MC2 distribute 的 window disable 是无条件（moe_distribute_dispatch.h:772 有 OOM 守卫，v2.h:1428 无），不涉 host 判据。

**QBMM 四变体统一性**。bf16/bf16_opt/pertoken_opt 判据同为 `m_ <= baseM_` 禁 weightGm_；cube_basic 用 `M <= baseM` 禁 x2Global_（即 weight，cube_basic 命名 x1=act/x2=weight）。四变体本质同一优化在不同 epilogue 路径（bf16 vs pertoken vs cube）的复制粘贴落地。

## 收益（能定量定量）

- GMM_add / activation_quant / qbmm 单 M 场景：避免 weight/scale 进 L2 后被立即驱逐的无效占用，省 cache 行与驱逐带宽（无公开 msprof 数字，定性"避免 thrash"）。
- FR A5：`weightL2Cacheable` 为假时禁 L2，等价 GMM_add 收益；为真时开 L2 让多 pass 复用命中。
- MC2 distribute：定性"window 区 streaming 数据缓存会污染 L2 且无复用，关 cache 提升其他数据命中率"。
- MC2 AllGather-MatMul swizzle：提升 L2（910B 192MB）对 B-matrix 跨 M-tile 的命中率（cluster 标注，无具体百分比）。
- IFA KV 量超 L2：定性"避免 KV 分页块碎片化的 L2 抖动"（cluster 标注实测经验，无具体百分比）。
- QLI 短序列：定性"短序列时 key/kScale 只读一次，disable L2 避免驱逐其它热数据"。
- MHC 标量读：定性"避免标量 GetValue 读污染大块 x/hOut 的 L2 行"。
- FA B4_1：缩 nRatio 适配 per-core L2 配额，定性"提升 L2 命中"。

> 本簇收益多为定性 thrash 规避或工作集适配，无 msprof 公开百分比。负优化侧（大 shape 下 disable 反劣化）见下节。

## 负优化条件（什么时候反而变差）

- **GMM/QBMM M>baseM 时误禁**。weight 跨核/跨 tile 复用，禁 L2 → 每核重读 GM → 带宽暴涨。GMM_add/FR/activation_quant/qbmm 严格 `M<=baseM`/`curBaseM>=mSize`/`blockDimM==1` 才禁，否则走 NORMAL 分支。activation_quant 的 else 分支显式设 NORMAL（:210-211）即为此防护。cluster: "blockDimM>5 时走另一分支"指 MnBlockIdxCompute 的错峰映射（gmm_add.cpp:183），非 L2 分支。
- **IFA 大 KV 误开 / 小 KV 误关**。小 KV（量<<L2）时 KV 本可全驻 L2 高命中，关掉反而每次重读 GM。IFA 的 1.2 系数阈值专为筛"必然 thrash"的大 KV，小 KV 不触发。
- **IFA 非 CUBE_VIEW_MM_DD 路径误设 flag**。UpdateL2CacheOffFlag 第一行 `if (perfMode_ != CUBE_VIEW_MM_DD) return;`（:731-733）——其他 perfMode 的 KV 访问模式不同，布局判据不适用。
- **QLI 大 T 误禁**。tSize/batchSize > s1BaseSize（长序列）时 key 跨核复用高，L2 命中率高；disable 后 GM 重复访问增多 → 带宽负优化。cluster 明确："该分支只在 tSize/batchSize<=s1BaseSize(=4/2) 时开"。
- **FA 非 B4_1 平台误用 nRatio=4**。IsB41L2CacheOptimizable 硬筛 l2CacheSize==168MB，其他平台 per-core L2 配额不同，nRatio=4 会让 tile 过小、循环开销增大。
- **MC2 AllGather-MatMul swizzle 表项错配**。swizzlCount/swizzlDirect 是 CoC code 表写死（aiv_mode.h:247-248 注释"家里tiling写死"），非动态调优——某 shape band 命中错误表项 → tile 迭代序次优 → L2 局部性退化，且无运行时纠正机制。
- **MC2 distribute 误对复用数据禁 L2**。若同一 token 被多次读（moe_distribute_dispatch_v3 当前不），关 cache 反劣——v3 注释明确"若同一 token 被多次读(本算子不)，关 cache 反劣"。
- **MHC arch35 遗漏**。mhc_post arch35 base 未设 L2CacheHint，若 A5 同样存在标量读污染（regbase 路径已优化为 CopyInHRes/CopyInHPost 搬 UB 后寄存器广播，避开了 GetValue），但 arch35-base 路径若仍有标量读则需补——未验证列为 untraced。

## debug 失效模式（related_neg_optimization 里相关 AC-0xx，怎么在本技巧算子上失效+规避）

- **AC-008 datacopypad_blocklen_byte_alignment（GMM_add / FR / qbmm / moe_v3 / mhc_post）**。本簇 GMM_add MmCompute 用 DataCopyPad+SetAtomicAdd scatter-add 回 yGm（grouped_matmul_add.cpp:347-365）；moe_v3 LocalWindowCopy 写 expandX/scale/expandIdx/performanceInfo 均用 DataCopyPad+blockLen（v2.h:1448/1452/1459）。L2 hint 只影响读路径不影响写回；但若禁 L2 后 weight/window 读延迟变化改变了 MTE2/MTE3 时序，需复查 tail N 块的 blockLen 32B 对齐（curSingleN×sizeof(CT) 可能非 32 倍数）。规避：baseN=256 固定但 tail curSingleN 任意值，需单独验。
- **AC-035 atomic_scatter_add_datacopypad（GMM_add / FR / mhc_pre_backward）**。blockDimM>1 错峰映射（gmm_add.cpp:183-203）下多核 (mIdx,nIdx) 可能映射到同一 yGm offset，atomic 串行；mhc_pre_backward ProcessV1 bias_grad 跨核 atomicAdd（kernel.h:762-770）。L2 hint 关 weight 与 atomic 写无关，但若误把 L2 hint 逻辑改到 yGm/gradXPost 侧会破坏 atomic scope。规避：L2 hint 只对 weight/window/标量读 tensor 设，不扩散到输出/累加 workspace。
- **AC-016 mixed_aic_aiv_coreidx_crosscore_hang（IFA / QLI / FR / activation_quant / moe）**。IFA/QLI/FR/activation_quant 是 MIX 1C2V 架构。L2 hint 在 V 侧（IFA allvec / QLI vec / FR vec_compute）或 C 侧（GMM cube / activation_quant mxquant）调，若 CrossCore flag 协议未配对（alloc/free 内逐 slot Set/Wait）会 hang。IFA 的 l2CacheOffFlag 经 TilingData 下传不涉 flag 协议，安全；moe_distribute_dispatch/v3 的 tokGlobal SetL2CacheHint 在 LocalWindowCopy（dispatch.h:772 / v2.h:1428）早于 flag 协议建立，需确认 GlobalBuffer 设置不依赖 cross-core sync。规避：SetL2CacheHint 是纯本地 hint 不跨核，无 hang 风险；但 activation_quant 的 `SetL2CacheDisableIfNeeded` 调用点（:322）须在 Init/ProcessSingleGroup 的 flag 协议配对区间内。
- **AC-010 paged_kv_tile_size（IFA / QLI PA 路径）**。IFA 关 KV 的 L2 后，paged KV 的 DataCopy 行数仍须 min(blockSize, BLOCK_N)。L2 hint 不改变搬运粒度，但关 L2 后每个 paged block 都走 GM，blockSize<64 时 GM 访问放大。规避：small blockSize 场景单独验 L2-off 收益。
- **AC-012 multi_task_pipeline_drain（moe_distribute / QLI）**。moe window 读后 MTE3 写回窗口/读 status 需 MTE3_V/V_S/S_V 反向依赖（v2.h:1018-1042 每处 SetValue 后 SyncFunc 包裹）。L2 hint 改变 window 读延迟可能影响 pipeline 排空时序，若禁 L2 后 window 读变慢导致 flag 轮询窗口扩大，需复查 WaitDispatch 上限（moe_distribute_dispatch.h:653 while 无上限）。规避：禁 L2 后单独跑通信压测确认无 deadlock。

## 硬件约束（ini 真值 bound，UB/L1/核数）

- **L2 SoC 总量**：A2A3（910B）= 192MB（FA compileInfo 读到 B4 变体 96MB / B4_1 变体 168MB，取决于具体 SoC 型号）；A5（950）= 128MB。单核 ini（Ascend310B4.ini）`l2_size=4194304`（4MB）是核内 L1.5 作用域，**不是**全片 L2，FA/IFA 通过 `GetCoreMemSize(L2)` 读的是全片 compileInfo 值。
- **核数**：A2A3（910B）AIC/AIV 各 24（FA 用 max(aicNum,aivNum) 算 per-core L2 配额；all_gather_matmul aiv_mode GetBlockIdx 0-48 核）；A5（950）核数见 ascendc-hardware。
- **L1**：A2A3 512KB/核；A5 1MB/核。FR A5 的 M_L1=256（resplit_controller.h:94）受 L1 预算约束。
- **UB**：A2A3 192KB/核；A5 256KB/核（IFA/QLI vec 侧 buffer 预算，与 L2 hint 无直接约束）。
- **cache 行**：128B（GMM FR isCacheLineUnaligned 的判据基准），int8=128 元素，int4=256 元素。
- **window 区**：MC2 distribute 的 peer-mem 204MB（all_gather_matmul aiv_mode.h:61 FLAG_OFFSET=180MB 标志区），window 数据 streaming 不进 L2 由本簇 hint 保证。
