# MHC 类 TilingKey 分支总表

跨 8 算子的 TilingKey / dispatch 模板 / 选择条件 / trace。按算子分组。

trace 真源：`ops-transformer_AI/mhc/${op}/op_host/op_tiling/` 设 key，`op_kernel/*.cpp` 读 key。

约定：
- `key 设：file:line` 指 host tiling 调 `GET_TPL_TILING_KEY(...)` 或 `SetTilingKey(...)`
- `key 读：file:line` 指 kernel 入口 `TILING_KEY_IS(...)` 或 `ASCENDC_TPL_SEL` / `if constexpr`
- "未 trace" = trace JSON 明确标 untraced 的项

---

## mhc_post（post-mapping 残差融合）

### A2A3（arch22，ascend910b/910_93）

| TilingKey | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|
| `GET_TPL_TILING_KEY(usePermanentX_)` 单 bool | usePermanentX∈{0,1}：fullyBytesPerTileD·dInner ≤ UB(196608B→dInner≤4096) 时置 1，n 行 x 全常驻 UB | `MhcPostKernel<DTYPE_X, usePermanentX>` (arch22/mhc_post.h) | 设 mhc_post_tiling_base_arch22.cpp:592-596；读 mhc_post.cpp:24-36；prio=0 REGISTER_TILING_TEMPLATE_WITH_ARCH(DAV_2201) :598-599 |

### A5（arch35，ascend950）三级 prio 模板

| TilingKey | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|
| `GET_TPL_TILING_KEY(0, 1, 0)` nohres prio=5 | aclnn hRes 传 nullptr→框架 input 前移，IsCapable(input3 非 fp32 + input1 为 fp32 判定) | `MhcPostNoHRes<DTYPE_X>` (arch35/mhc_post_nohres.h) | 设 mhc_post_tiling_nohres_arch35.cpp:505-508；读 mhc_post_apt.cpp:35-40；prio=5 :510-511 |
| `GET_TPL_TILING_KEY(0, 1, 1)` regbase prio=10 | totalItems≥AIV/2(8) 且 n≥4 且 ubMin<UB(regbase_arch35.cpp:105-155) | `MhcPostRegbase<DTYPE_X>` (arch35/mhc_post_regbase.h)，n==4 走 DoMulAndAdd_N4 全展开 | 设 mhc_post_tiling_regbase_arch35.cpp:599-602；读 mhc_post_apt.cpp:47-53；prio=10 :604-605 |
| `GET_TPL_TILING_KEY(usePermanentX_, 0, 1)` base prio=20 | regbase IsCapable 返 false 时回退(totalItems<AIV/2 或 n<4 或 UB 放不下) | `MhcPostKernel<DTYPE_X, usePermanentX>` (arch35/mhc_post.h，与 arch22 同构) | 设 mhc_post_tiling_base_arch35.cpp:560-564；读 mhc_post_apt.cpp:41-46；prio=20 :566-567 |

---

## mhc_post_backward（post-mapping 反向）

### A2A3（arch22，ascend910b/910_93）

| TilingKey | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|
| `GET_TPL_TILING_KEY(0)` SCHMODE=0 单值 | 无条件（npuArch != DAV_3510）；SCHMODE 列表仅声明 0；hRes 在 A2/A3 必传 | `MhcPostBackwardTilingDataArch22` + AIV_ONLY 纯 Vector(无 Cube)，SetFlag/WaitFlag 拼 MTE2/MTE3/V 三档 slot | 设 tiling.cpp:93-96/244-250；读 mhc_post_backward.cpp:23 |

### A5（arch35，ascend950）

| TilingKey | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|
| `GET_TPL_TILING_KEY(1, 1)` IS_HRES=1 主分支 | npuArch==DAV_3510 且 hRes 非空(ShapeSize!=0) | `MIX_AIC_1_2`(1C2V) + `MhcPostBackwardTilingDataArch35`(含 TCubeTiling)，AIC 算 grad_h_res MatmulImpl，AIV 算其余三梯度，AIC/AIV 写独立 GM 无 CrossCore | 设 arch35 tiling:852-855；读 mhc_post_backward_apt.cpp:26；prio=0 :877-878 |
| `GET_TPL_TILING_KEY(1, 0)` IS_HRES=0 省略分支 | npuArch==DAV_3510 且 hRes nullptr/ShapeSize==0（aclnn op_api 仅 DAV_3510 放行 nullptr） | 同上 MIX_AIC_1_2，grad_x=DataCopy(gradXTile, gradOutTile) 恒等，跳 ComputeGradXTile/CopyInHRes/InitBuffer hResQueue_ | 设 arch35 tiling:854；读 mhc_post_backward_apt.cpp:26 |

---

## mhc_pre（pre-mapping 融合 RmsNorm+Matmul+Sigmoid）

仅 A5(ascend950)。无 A2A3 实现。

| TilingKey | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|
| `GET_TPL_TILING_KEY(SPLIT_BS=0, HAS_RESI=0)` | totalLength > DECODE_BS_THRESHOLD(512) 且 alpha=[3](hasResi_=true)。注意 GetTilingKey 反极性：hasResi_?0:1，true→kernel HAS_RESI=MHC_PRE_HAS_RESI(0) | `MIX_AIC_1_2` MhcPreKernelSplitBS<T,float32_t,HAS_RESI>，M-axis 切核 chunkTSize_，ND_LENGTH=256 K-strip | 设 tiling.cpp:784-787；读 mhc_pre_apt.cpp:35-43 |
| `GET_TPL_TILING_KEY(SPLIT_BS=0, NO_RESI=1)` | totalLength > 512 且 alpha=[2](hasResi_=false, pRes=0, 无 hRes 输出) | 同上 HAS_RESI=MHC_PRE_NO_RESI(1)，constexpr 跳 residual path | 读 mhc_pre_apt.cpp:45-51 |
| `GET_TPL_TILING_KEY(SPLIT_ND=1, HAS_RESI=0)` | totalLength ≤ 512(decode/小批) 且 alpha=[3] | `MIX_AIC_1_2` MhcPreKernelSplitND，K-axis(nD)切核 chunNDSize_=ceil(nD,coreNum)，partial mmRes block 在 V 侧 Add-reduce(split_nd.h:607-613)，ND_LENGTH=2048 | 读 mhc_pre_apt.cpp:53-61 |
| `GET_TPL_TILING_KEY(SPLIT_ND=1, NO_RESI=1)` | totalLength ≤ 512 且 alpha=[2] | 同上 NO_RESI，constexpr 跳 residual | 读 mhc_pre_apt.cpp:62-70 |

注：DECODE_BS_THRESHOLD=512(tiling.cpp:82)，N∈{4,6,8}，D∈[16,16384] D%16==0。outFlag_(invRms&hMix&hPre 三者全 null 或全非 null)是 runtime 开关非 TilingKey。

---

## mhc_pre_backward（pre-mapping 反向）

仅 A5(ascend950)。无 A2A3 实现。

| TilingKey | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|
| `GET_TPL_TILING_KEY(MHC_PRE_BACKWARD_DEFAULT=0)` 唯一 | 无条件——所有 N∈{4,6,8}/D/BSD-TND/gamma 有无/gradXPostOptional 有无 全走此 key | `MIX_AIC_1_2`(1C2V) MhcPreBackwardKernel<DTYPE_X, float32_t>，1C2V 流水 + CrossCore flag(C0↔V2↔C1)，alpha_grad/bias_grad 跨核 atomicAdd | 设 tiling.cpp:414-417；读 mhc_pre_backward_apt.cpp:16-48；tiling_key.h:21-26 UI_LIST=[DEFAULT] |

注：N 阈值(LARGE_N_THRESHOLD=6, V2_CHUNK)是 runtime 内核分支非 TilingKey。hasGamma/hasGradXPost 编译期模板特化非 key。

---

## mhc_pre_sinkhorn（RmsNorm+Matmul+Sinkhorn 融合）

### A2A3（arch22，ascend910b/910_93）

| TilingKey | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|
| `SetTilingKey(0)` M-split | 无条件——所有 membase shape 都走 key=0(PostTiling 硬编码)；SoC 路由 IsRegbaseSocVersion(950)→arch35，else arch22 | `MhcPreSinkhornStage1`(RmsNorm+xCast+cube matmul)+`MhcPreSinkhornStage2`(Sinkhorn)，CrossCore SYNC_MODE2 flag 8/9，CV-fused | 设 tiling.cpp:588；读 mhc_pre_sinkhorn.cpp:45 |
| `SetTilingKey(1)` RESERVED K-split | 未 trace 到——当前 PostTiling 永不设 key=1，注释标"reserved: split M K"；HcCubeComputeSplitK 融合 MmadA2(square-sum)+MmadAB(x@phi) 双 L0C 路径代码存在但死 | 设：未 trace；读 mhc_pre_sinkhorn.cpp:62-83 |

### A5（arch35，ascend950）4 key

| TilingKey | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|
| `1000` K-split no-gradout | isKSplit(kDimNum>1，即 bs ≤ 256·aicCoreNum 致 mDimNum 小) 且 !needBackward | MKSplitCorePart1+Part2(arch35)，Part1 AIC cube K-split + AIV cast/rmsnorm 写 GM partial，Part2 AIV-only Add-reduce kBlockFactor partials + Sinkhorn，末 SyncAll | 设 tiling_arch35.cpp:506-511；读 mhc_pre_sinkhorn_apt.cpp:46 |
| `1001` M-split no-gradout | kDimNum==1(bs 大铺满 cube core) 或 deterministic_level==3 强制 kDimNum=1，且 !needBackward | MSplitCorePart1 单 fused，AIC+AIV 同物理 core(CV_RATIO=2 blockIdx/2)，AIC Fixpipe 写 mmXLocal UB AIV in-place 消费，无 SyncAll 无 GM round-trip | 读 mhc_pre_sinkhorn_apt.cpp:59 |
| `2000` K-split with-gradout | isKSplit 且 needBackward | MKSplitCorePart1Gradout+Part2Gradout，Part2 额外写 hPre/invRms/sumOut/normOut 中间态供反向 | 读 mhc_pre_sinkhorn_apt.cpp:66 |
| `2001` M-split with-gradout | !isKSplit 且 needBackward | MSplitCorePart1Gradout，Sinkhorn 每轮 dump normOut/sumOut | 读 mhc_pre_sinkhorn_apt.cpp:81 |

注：M_L1_MAX_SIZE=256 决定 mDimNum=min(aicCoreNum, ceil(bs/256))，kDimNum=aicCoreNum/mDimNum。deterministic_level==3 强制 kDimNum=1 保 batch 一致性(K-split 需跨核部分和归约非确定)。needGrad 默认 true。

---

## mhc_pre_sinkhorn_backward（pre-sinkhorn 反向）

### A2A3（arch22）

| TilingKey | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|
| `GET_TPL_TILING_KEY(false)=0` DEFAULT | context->GetDeterministic()!=1 | MhcPreGradKernel<...,false>，V→C→V 单 task 交接，mm2 IterateAll(gradWeight_,1) AtomicAdd，ComputeScaleBias SetAtomicAdd 跨核累加 | 设 arch22_tiling.cpp:454-460；读 mhc_pre_sinkhorn_backward.cpp:49-50 |
| `GET_TPL_TILING_KEY(true)=1` DETERMINISTIC | context->GetDeterministic()==1（GE 运行时下发，非 OpDef attr） | MhcPreGradKernel<...,true>，额外 workspace(+aicNum·(2N+N²)·N·C·4)，Process 末 SyncAll + 3×ComputeDeterministic 跨核规约 gradHcBase/gradHcScale/gradWeight | 读 mhc_pre_sinkhorn_backward.cpp:39-40 |

### A5（arch35）双 prio 模板

| TilingKey | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|
| `GET_TPL_TILING_KEY(true)=0` DETERMINISTIC prio=0 | 默认即选——prio=0 最高优先(IsCapable 恒 true deterministic.cpp:69)，与 arch22 opt-in 相反 | MhcPreSinkhornBackwardDeterministic，两轮 BS 循环 PhaseA/B + SyncAll + InitPhase2Buffers(pipe_->Reset UB 二次切分) + PhaseE/F + AddAlphaAndBias(MicroAPI Reduce<SUM> 跨核归约)，mm1/mm2 SetHF32(false,1) 关 HF32 保确定 | 设 deterministic.cpp:335 prio=0；读 mhc_pre_sinkhorn_backward_apt.cpp:45-48 |
| `GET_TPL_TILING_KEY(false)=1` BASE prio=10 | 兜底——deterministic DoTiling 返 GRAPH_PARAM_INVALID 时(实际不触发) | MhcPreSinkhornBackwardOneStage，单轮 task，SIMT warp-shuffle Sinkhorn(LAUNCH_BOUND 1024 asc_shfl_xor N=4)，SIMD VF 三函数(ComputeGradSigmoidVf/PreVf/XVf)，mm1/mm2 SetHF32(true,1) AtomicAdd 累加 | 设 base.cpp:525 prio=10；读 mhc_pre_sinkhorn_backward_apt.cpp:57-60 |

注：本算子 key 是(SoC × deterministic flag)驱动非 shape 驱动。N==4 硬约束(arch22/35base)，arch35 deterministic 放宽 N≤8。sk_iter_count==20 硬约束。

---

## mhc_sinkhorn（Sinkhorn-Knopp 双随机投影）

仅 A5(arch35 独占)。无 A2A3/310P/910 实现。

| TilingKey | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|
| `GET_TPL_TILING_KEY(0)` TEMPLATE_MODE=0 | outFlag=0(normOut==nullptr \|\| sumOut==nullptr) | `MhcSinkhornSimd<float, false>` AIV-only，编译期剪除所有 OUT_FLAG 落盘 DataCopyPad，sumRowQue 缩到 blockDataNum_ | 设 mhc_sinkhorn_tiling.cpp:229-236；读 mhc_sinkhorn_apt.cpp:33 |
| `GET_TPL_TILING_KEY(1)` TEMPLATE_MODE=1 | outFlag=1(normOut!=nullptr && sumOut!=nullptr，aclnn 默认 1) | `MhcSinkhornSimd<float, true>` 保留落盘 normOut/sumOut，sumRowQue 按 tUbFactor·nAlign 全量分配 | 读 mhc_sinkhorn_apt.cpp:38 |

注：outFlag 由 aclnn 隐式决定(OP_ATTR(eps,numIters,outFlag))。TilingKey 无 shape 分支——shape 驱动 BaseSplitCores 切 tNormCore/usedCoreNum/tUbFactor，n∈{4,6,8} 选 mask 常量非 key。

---

## mhc_sinkhorn_backward（Sinkhorn 反向）

仅 A5(arch35 独占)。无 A2A3 实现——A2A3 无 MicroAPI RegTensor 支持无法迁寄存器级迭代范式。

| TilingKey | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|
| `1` 唯一分支 | 硬编码 GetTilingKey 直接返 1(tiling.cpp:364-368)；tiling_key.h:21 UI_LIST={1}；无 shape/dtype 驱动 TilingKey 分支 | `MhcSinkhornBackwardSimd` AIV-only SIMD Regbase，寄存器级 Sinkhorn 逆序迭代，DataCopyGather/Scatter 行列重排，CreateGatherIndex 算索引 | 设 tiling.cpp:364-368；读 mhc_sinkhorn_backward_apt.cpp:20-35；tiling_key.h:20-29 |

注：n∈{4,6,8} 选 MASK_4/6/8 是 kernel runtime switch(simd.h:535-542)非 TilingKey。perloopSize%8==0 决定 CalcRow 走 CopyInNormAndSum/Padded 是 runtime 分支非 key。bw/fw tUbFactor 取较小值(base_tiling.cpp:46)对齐。

---

## shape→key 驱动汇总（跨算子）

| 驱动量 | 算子 | 阈值/语义 | trace |
|---|---|---|---|
| UB 预算 | mhc_post arch22 | usePermanentX：48·dInner ≤ 196608B | base_arch22.cpp:538-541 |
| totalItems vs AIV/2 | mhc_post arch35 regbase | totalItems≥AIV/2(8) 才开 regbase，否则回退 base | regbase_arch35.cpp:105-155 |
| n>=4 | mhc_post arch35 regbase | regbase DoMulAndAdd_N4 全展开硬条件 | regbase.h:128 |
| hRes 存在性 | mhc_post arch35 nohres | aclnn 传 nullptr→框架 input 前移，dtype 判定 | nohres_arch35.cpp:100-112 |
| totalLength vs 512 | mhc_pre SPLIT_BS/ND | M>512 prefill M-axis，M≤512 decode K-axis + V allreduce | tiling.cpp:645, DECODE_BS_THRESHOLD:82 |
| alpha.size 2 vs 3 | mhc_pre HAS_RESI | alpha=[3] hasResi true，alpha=[2] no resi | tiling.cpp:147, hasResi_?0:1:786 |
| hRes ShapeSize==0 | mhc_post_backward IS_HRES | DAV_3510 才允许 nullptr | arch35 tiling:183 |
| bs vs 256·aicCoreNum | mhc_pre_sinkhorn arch35 | mDimNum=min(aicCoreNum, ceil(bs/256))，kDimNum=aicCoreNum/mDimNum | tiling_arch35.cpp:481-483 |
| deterministic_level==3 | mhc_pre_sinkhorn arch35 | 强制 kDimNum=1 杀 K-split 保 batch 一致性 | tiling_arch35.cpp:489-494 |
| needBackward | mhc_pre_sinkhorn arch35 | 1000↔2000 / 1001↔2001 额外写中间态 | tiling_arch35.cpp:508-510 |
| context->GetDeterministic()==1 | mhc_pre_sinkhorn_backward arch22 | opt-in 确定路，GE 运行时下发非 OpDef attr | arch22_tiling.cpp:454 |
| template priority | mhc_pre_sinkhorn_backward arch35 | prio=0 deterministic IsCapable 恒 true 默认即选 | deterministic.cpp:335 / base.cpp:525 |
| outFlag(normOut/sumOut null) | mhc_sinkhorn | aclnn 隐式 OP_ATTR 下发 | mhc_sinkhorn_tiling.cpp:229 |
| 无 shape 驱动 key | mhc_pre_backward / mhc_sinkhorn_backward | 唯一 TilingKey，shape 仅驱动 tile 尺寸 | tiling.cpp:414-417 / :364-368 |

## 未 trace / 硬约束

- `GET_TPL_TILING_KEY` / `REGISTER_TILING_*` / `GET_TILING_DATA` 宏的 TilingKey bit-encoding：仅按 ASCENDC_TPL_ARGS_DECL/SEL 声明反推(bool→0/1 单字段)，未展开 template_argument.h 宏源码逐 token 核验（多算子标此 untraced）。
- IsRegbaseSocVersion：仅按 SoC 路由调用点与 def.cpp ascend950 vs ascend910b config 交叉验证语义，未读 tiling_util.h:23 的 .cpp 实现。
- GetDeterministic 下发通路：GE 运行时 ctx 接口非 OpDef attr（与项目 memory 中 fused_causal_conv1d maxDraftTokens 必须进 OpDef IR 属不同机制，本类算子走 gert 运行时 ctx 未深挖）。
- mhc_pre_sinkhorn arch22 key=1(K-split reserved)：当前 PostTiling 永不设，代码存在但死，未 trace 实际激活路径。
- 性能 profiling(msprof/cannsim 流水图)：未跑，优化 payoff 描述基于静态代码分析(指令计数/访存量推导)非 profile 实测。
- mhc_pre_sinkhorn arch22 aivCoreNum_=40/aicCoreNum_=20(tiling.cpp:75-76) 硬编码覆盖平台查询——per-chip tuning 常数非 ini 真值，未验证 910B1 实际核心数(24/48)的影响。
