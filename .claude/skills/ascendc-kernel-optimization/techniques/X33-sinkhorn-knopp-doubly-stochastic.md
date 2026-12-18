# Sinkhorn-Knopp 双随机矩阵投影 (CV-fused 迭代归一化)（X33）

## 本质

### 数学/算法原理
Sinkhorn-Knopp 把任意非负方阵 M 迭代投影为双随机矩阵（每行和、每列和都为 1）。一轮迭代等价于：

```
M := diag(row_sum^{-1}) · M      // 行归一
M := M · diag(col_sum^{-1})      // 列归一
```

前置 softmax（MhcSinkhorn 先做 `CalcSoftmax` 把 h_res 投影成概率矩阵）后，再交替做 num_iters 轮行/列归一即得双随机矩阵。反向梯度按 softmax-jacobian 反传，再沿 num_iters 倒序回放行列归一的雅可比（`mhc_sinkhorn_backward_simd.h:557-570`）。

本簇四个算子是这个投影的前向/反向，外加 `mhc_pre_sinkhorn` 把 RmsNorm+三分支线性投影(x@phi)+sigmoid 门控+h_in reduction 与 Sinkhorn 融成一个 CV-fused 算子。

### 硬件为什么需要
Sinkhorn 是**小矩阵(n∈{4,6,8})、大批次 T、深迭代(num_iters 可至上百)** 的密集 Vector 计算。关键尺寸特征：

- n 硬约束 {4,6,8}：一个 n×n 块在 fp32 下最多 256B（n=8），整块能进单个 VReg（A5 VReg=256B/64fp32，见下文硬件真值）。
- 迭代轮次多：num_iters 越大，朴素实现的"每轮回 UB/GM 往返"成本线性放大，是本簇最大性能杠杆点。
- n 非 2 的幂(6) 或 n<8 时，n×n 与 n 都不是 VReg/32B 对齐，尾部块有无效元素，需要掩码精确控制。

A5 Regbase/MicroAPI 正好匹配：寄存器化迭代让行列归一只动 RegTensor(Mul/Sub/Div/ReduceSum)，整轮不读写 UB；DataCopyGather/DataCopyScatter 用算术生成的索引把行主序 strided 数据连续化喂 VReg，省独立的 transpose/reshape 搬运。A2A3(arch22) 也有 Vector 路径但无 SIMT 单元、无 MicroAPI 全寄存器化能力，走 Membase UB 迭代。

### 为什么有效（深挖）
1. **寄存器化吃掉迭代常数**。num_iters 轮迭代若每轮回 UB，单矩阵搬入搬出 2×(n×n×4B)×num_iters；寄存器化后全在 VReg 内做 ReduceSum/Div，往返归零。mhc_sinkhorn_backward 的 gradY 跨 num_iters 复用（一次 CopyIn，num_iters 轮 in-place 改写 UB 同一块，最后一轮才 AllocTensor 输出）进一步把 GM 往返从 num_iters 压到 1。
2. **DataCopyGather 替代 transpose**。行主序 [T,n,n] 逐行做行和 reduce，朴素要 transpose 把一行 n 个元素连续化。代码用 `Arange→Div(nnSize)→Mul(8)→Sub` 在寄存器里算出 rowIndexReg（每 8 元素一组：[0,1,...,7,16,17,...]），单条 `DataCopyGather(inputReg, src, rowIndexReg, mask)` 即把 strided 行元素连续化进 VReg，零 UB 中转、零 MTE2。
3. **掩码预生成 + UpdateMask 双重交**。n<8 时尾部 block 只有 n 个有效元素，预生成常量 mask（`mhc_sinkhorn.h:451-457` 按 n∈{4,6,8} 选 MASK_4/6/8）Duplicate 到 UB，每轮运行时 `maskRegFresh=UpdateMask(handleSize) ∩ LoadAlign(maskAddr)` 把"硬件动态 mask"与"形状静态 mask"相交，保证 Reduce 不污染、Div 不除到越界垃圾。
4. **CV-fused（仅 pre_sinkhorn）**。Cube 算 x@phi matmul 的同时，Vector 算 cast/rmsnorm/reduce/iterate，AIC/AIV 并行隐藏 RmsNorm 与 Sinkhorn 的延迟。
5. **HF32 保精度不增带宽（仅 pre_sinkhorn）**。Cube 用 `SetHF32Mode(1)+SetHF32TransMode(1)`，L0C 仍 fp32 累加但 L0A/L0B 走 2 字节，比 fp16 matmul 精度高、不增 L0 带宽。

## 跨算子呈现

| 算子 | 类 | arch | 呈现/变体 | 触发条件 | file:line |
|---|---|---|---|---|---|
| mhc_pre_sinkhorn | mhc (融合 RmsNorm+Matmul+Sinkhorn, CV-fused) | A5/A2A3 | HF32 cube matmul 模式 | cube 路径恒开 | arch35 `mhc_pre_sinkhorn_cube_compute_arch35.h:86-87` SetHF32Mode(1)+SetHF32TransMode(1)；arch22 `mhc_pre_sinkhorn_cube_compute.h:538` mm1_.SetHF32(true,1)、`:468-469` MmadAB 内 SetHF32Mode(1)+SetHF32TransMode(1) |
| mhc_pre_sinkhorn_backward | mhc (反向, Sinkhorn 梯度) | A5 | SIMT warp-shuffle Sinkhorn 反向 | arch35 base prio=10 路径 | `mhc_pre_sinkhorn_backward_simt_vf.h:28` SinkhornKnoppSimt，LAUNCH_BOUND(1024) Dim3{n*n,yBlockDim} |
| mhc_pre_sinkhorn_backward | mhc (反向) | A5 | Regbase SIMD VF 寄存器化三函数 + 确定性路 Sinkhorn/ExpGrad 子函数 | arch35 两路（base + deterministic） | simd_vf.h ComputeGradSigmoidVf(:29)/ComputeGradPreVf(:104)/ComputeGradXVf(:174)；deterministic.h SinkhornGradSimdVf(:120)/ExpGradSimdVf(:125) + 5 Sinkhorn 子(:128-139)+3 ExpGrad 子(:142-148)，WS_BUFFER_INTERVAL=1024(:73) |
| mhc_sinkhorn | mhc (纯 Vector 双随机投影) | A2A3/A5 | DataCopyGather + 算术生成索引 rowIndexReg | 逐行 softmax/行和，行主序 [T,n,n] | `mhc_sinkhorn.h:196-202` Arange/Div/Mul/Sub/Add 算 rowIndexReg；ScatterOutFromNorm `:435` DataCopyScatter 对称写回 |
| mhc_sinkhorn | mhc | A2A3/A5 | mask 预生成 + UpdateMask/LoadAlign/MaskAnd 组合 | n∈{4,6,8}, n<8 尾部 block 有无效元素 | `mhc_sinkhorn.h:451-459` 按 n 选 MASK_4/6/8 Duplicate 到 maskBuffer_；CalcSoftmax:205-207/CalcColNorm:281-283/CalcRowNorm:349-351 每轮 maskRegFresh∩maskRegCalc |
| mhc_sinkhorn | mhc | A5 | 编译期 OUT_FLAG 剪枝 (if constexpr) | out_flag=0（normOut/sumOut 为空）时 TEMPLATE_MODE=0 | `mhc_sinkhorn_apt.cpp:31-41` 按 TEMPLATE_MODE 选模板参数 false/true；`mhc_sinkhorn.h:110-114` OUT_FLAG=false 时 sumRowQue_ 从 tUbFactor·nAlign 缩到 blockDataNum_(8) |
| mhc_sinkhorn | mhc | A2A3/A5 | TQue DOUBLE_BUFFER 双缓冲 | 全 inputQue/outputQue/normOutQue/sumColQue/sumRowQue | `mhc_sinkhorn.h:106-114` InitBuffer(..., DOUBLE_BUFFER=2, ...)；backward 同 `mhc_sinkhorn_backward_simd.h:138-145` |
| mhc_sinkhorn | mhc | A2A3/A5 | 手写 MTE3_V fence 精确插点 | OUT_FLAG=1 落盘 normOut_/sumOut_(MTE3) 后复用 UB 做 VEC | `mhc_sinkhorn.h:483-485` 外层 loopIdx 首 fence；`:506-508` 内层 iter 循环每轮重 Fetch+Set+Wait<MTE3_V> |
| mhc_sinkhorn | mhc | A2A3/A5 | Backward/Forward split 取小（公共 base tiling） | 同模板服务前向，base_tiling 同时算 Forward/Backward | `mhc_sinkhorn_base_tiling.cpp:44-46` ForwardSplitCore+BackwardSplitCore，`:46` return forwardInfo.tUbFactor<=backwardInfo.tUbFactor?forwardInfo:backwardInfo |
| mhc_sinkhorn_backward | mhc | A5 | 寄存器级 Sinkhorn 迭代 (Regbase RegTensor) | n×n 小矩阵 + num_iters 大迭代，n≤8 | `mhc_sinkhorn_backward_simd.h:148-310` CalcRowBackward/CalcColBackward/CalcSoftmaxBackward 全 __VEC_SCOPE__+RegTensor |
| mhc_sinkhorn_backward | mhc | A2A3/A5 | gradY 一次搬入跨多轮迭代复用 | num_iters>1, gradY 在多轮作 in-place curr 梯度 | `mhc_sinkhorn_backward_simd.h:552` CopyInGradY 一次搬入；`:557-564` iter 倒序 CalcCol/CalcRow 在 UB 上 DeQue 同块就地改写；`:565-570` 末轮 CalcCol+CalcSoftmax 才 AllocTensor 输出 |
| mhc_sinkhorn_backward | mhc | A2A3/A5 | bw/fw tUbFactor 取较小值对齐 | mhc_sinkhorn 与 backward 共享 base tiling | `mhc_sinkhorn_base_tiling.cpp:44-46`（与 mhc_sinkhorn 同条；两算子共用 mhc_sinkhorn_common 的 base tiling） |

共 4 算子 / 12 manifestations。

## shape 驱动选择（阈值+为什么）

- **n∈{4,6,8} 硬约束**：硬件 VReg=256B=64fp32，blockCnt=VReg/32B=8。一个 n×n 块最多 256B（n=8），整块进单 VReg；n>8 块跨 VReg，Gather/Scatter 行重排的"每 8 元素一组"假设失效。源码 `mhc_sinkhorn.h:37-39` 与 `:451-457` 三档掩码仅覆盖 4/6/8，n 取其他值直接 mask=0（全屏蔽，结果全错）。
- **nAlign_ = CeilAlign(n, blockDataNum=8)**：n=4/6 对齐到 8，n=8 不变。这决定 normOut/sumCol/sumRow 队列元素数与 GM 落盘 stride（`mhc_sinkhorn.h:92-94`）。
- **tUbFactor 阈值（前向）**：`mhc_sinkhorn_base_tiling.cpp:129-136`。先用 tUbFactor=tNormCore 试算 ForwardCalOccupySize，超 availableUbSize(=ubSize-maskBuf-maxBuf)/2 则按 onePice 重算并 FloorAlign 到 8（kernel 约束，nAlignSize=8）；为 0 时兜底 8。T 极大时 tUbFactor 被压到 8 兜底。
- **tUbFactor 阈值（反向）**：`:70-96`。反向额外多 normInQueue(2·n·t·align_n)+sumInQueue(2·t·align_n)，UB 预算更紧，tUbFactor 一般小于前向。
- **perloopSize 对齐分支（反向 CalcRow）**：`mhc_sinkhorn_backward_simd.h:427-432`。perloopSize%8==0 走 CopyInNormAndSum（blockLen 字节直拷），否则走 CopyInNormAndSumPad（行间 pad 到 8 对齐，perloopSizePad=CeilDiv(perloopSize,8)·8）。
- **OUT_FLAG（前向 normOut/sumOut 是否落盘）**：out_flag=1 反向必需（反向要 norm/sum 作输入），out_flag=0 编译期剪枝省 UB 与 GM 写带宽。

## 实现变体对比

### A2A3(arch22) vs A5(arch35)
| 维度 | A2A3 (Ascend910B) | A5 (Ascend950) |
|---|---|---|
| 算子覆盖 | mhc_sinkhorn / mhc_sinkhorn_backward 有 arch22 路径 | 四算子全有 arch35 路径；pre_sinkhorn_backward base+SIMT+deterministic 三路 |
| Sinkhorn 主体 | Membase UB 迭代（无 MicroAPI 全寄存器化） | Regbase __VEC_SCOPE__ RegTensor 全寄存器化；可选 SIMT warp-shuffle |
| cube HF32 | `cube_compute.h:468-469` MmadAB 内 SetHF32Mode(1) | `cube_compute_arch35.h:86-87` 构造期 SetHF32Mode(1)+SetHF32TransMode(1) |
| n=4 非对齐 | LoadUnAlign/StoreUnAlign 处理（无 UpdateMask 硬件掩码寄存器，靠软件 mask） | UpdateMask<float>(maskLenN)+LoadUnAlign+StoreUnAlignPost |
| SIMT 单元 | 无（mhc_pre_sinkhorn_backward 不能走 simt_vf） | 有，`simt_vf.h:28` SinkhornKnoppSimt 用 asc_shfl_xor 两步行/列 reduce |

### 算子间对比
| 变体 | mhc_sinkhorn(前向) | mhc_sinkhorn_backward | mhc_pre_sinkhorn | mhc_pre_sinkhorn_backward |
|---|---|---|---|---|
| 纯 Vector / 融合 | 纯 Vector | 纯 Vector | CV-fused(Cube+Vector) | CV-fused 反向 |
| Sinkhorn 迭代主体 | MicroAPI RegTensor + DataCopyGather/Scatter | MicroAPI RegTensor + DataCopyGather/Scatter，gradY 跨 iter 复用 | Cube 算 x@phi，Vector 算 RmsNorm/reduce/iterate | SIMD-VF 寄存器化 + SIMT warp-shuffle + deterministic 三路 |
| mask 机制 | 预生成常量 mask Duplicate 到 UB，UpdateMask∩LoadAlign | 同前向 | （Sinkhorn 部分同） | UpdateMask<float>(maskLenN=4/8/16)+LoadUnAlign/StoreUnAlign |
| tiling 共享 | mhc_sinkhorn_common base_tiling（与 backward 共享 ForwardSplitCore/BackwardSplitCore 取小） | 同左 | 独立 tiling（含 K-split key 1000/2000） | 独立 tiling（arch22/arch35 base/deterministic） |

## 收益

- **寄存器化迭代**：num_iters=100 时省约 100× 单矩阵块 UB/GM 往返，是 mhc_sinkhorn_backward 最大性能杠杆（`mhc_sinkhorn_backward_simd.h:148-310` 全 __VEC_SCOPE__）。
- **DataCopyGather/Scatter**：单条指令完成 strided→连续重排，省一次 transpose/reshape 的 MTE2 带宽与 UB 中转（`mhc_sinkhorn.h:196-202` 索引计算 + `:214` Gather + `:435` Scatter）。
- **gradY 跨 iter 复用**：省 num_iters-1 次 gradY GM 往返（`mhc_sinkhorn_backward_simd.h:552` CopyIn 一次，`:557-564` 倒序 in-place 改写）。
- **OUT_FLAG 编译期剪枝**：out_flag=0 时 4 块 DataCopyPad(normOut_/sumOut_) 编译期删除，sumRowQue_ 从 tUbFactor·nAlign 缩到 blockDataNum_(8)，显著省 UB 与 GM 写（`mhc_sinkhorn_apt.cpp:31-41` + `mhc_sinkhorn.h:110-114`）。
- **DOUBLE_BUFFER 双缓冲**：MTE2 搬入与 VEC 计算、VEC 与 MTE3 落盘重叠隐藏延迟，迭代密集型场景相邻 pass 并行（`mhc_sinkhorn.h:106-114`）。
- **CV-fused（pre_sinkhorn）**：AIC/AIV 并行隐藏 RmsNorm+Sinkhorn 延迟。
- **HF32（pre_sinkhorn）**：L0C fp32 累加保精度，L0A/L0B 仍 2 字节不增带宽。
- **bw/fw split 取小**：反向复用同 tile 契约无需重新 tiling，省一份 tiling 实现与 workspace 布局对齐风险。

## 负优化条件

- **DOUBLE_BUFFER 缩 tile**：双缓冲使 UB 占用×2，T 极大时 tUbFactor 被压到 8 兜底，双缓冲收益被 tile 缩水抵消（不至于负优化，但收益打折，`mhc_sinkhorn_base_tiling.cpp:127` availableUbSize/DOUBLE_SIZE）。
- **bw/fw 取小拖累前向**：前向实际 UB 更宽裕时，被反向更紧预算（额外 gradIn/gradOut queue）拉低 tUbFactor，略牺牲前向 tile 大小；属保守非负优化（`mhc_sinkhorn_base_tiling.cpp:46`）。
- **OUT_FLAG=1 翻倍**：out_flag=1 时 UB 占用与 GM 写翻倍（反向必需，语义要求非退化）。
- **DataCopyGather n=8 退化**：n=8（32B 对齐）时 gather 退化为连续拷贝，索引计算(rowIndexReg)仍跑，少量标量开销浪费（`mhc_sinkhorn.h:196-202`）。n=4/6 时 mask 丢弃高位元素，gather 利用率<100%。
- **mask 每轮重 LoadAlign**：每次 loop 都 LoadAlign(maskAddr)+MaskAnd 有固定开销；若 handleSize 恒为 8 倍数可省，但 tailHandelSize_ 不保证（`mhc_sinkhorn.h:205-207`）。
- **HF32 精度墙**：HF32 在 L0B 把 operand 舍到 bf16-equivalent mantissa，Sinkhorn 迭代放大近零相消时可能撞 MARE 墙（当前 R 轴=4 很小未触发，详见 debug AC-027）。
- **n>64 失效**：寄存器化 Gather/Scatter 假设单块进 VReg，n>64 元素/256B 时失效；但本簇 n 硬约束 4/6/8 不触发。

## debug 失效模式（related_negopt）

- **AC-016 MIX AIC/AIV coreIdx/CrossCore flag 配对**：pre_sinkhorn/pre_sinkhorn_backward 全程 KERNEL_TYPE_MIX_AIC_1_2，CrossCoreSetFlag/WaitFlag 的 tag(0x2/0x5/0x6) 与 pipe 类型必须 AIV/AIC 两侧精确匹配，ping=(ping+1)%10 用 10 槽循环防 flag 复用污染。调试方向：kernel hang/watchdog kill 先查 CrossCoreSet/Wait tag 是否对称、ping 是否被跨 task 误重置。pre_sinkhorn arch22 Stage1 `mhc_pre_sinkhorn_m_split_core.h:97-98` CrossCoreSetFlag 无条件调，tail task 跳内层 block 破坏 Set/Wait 对（未 trace 该行确证，按 cluster 描述）。
- **AC-027 fp16x2/HF32 精度墙**：cube 跑 HF32，Sinkhorn 迭代放大近零相消。MARE fail 但 mismatch 0% 而 max_rel 高时，疑 phi 在 L0B 被舍到 bf16 mantissa。诊断：golden 把 phi 舍到 bf16 再 matmul，若 MARE 与 kernel 一致即 HF32 墙。修法候选：phi 的 fp16x2 split 成 hi+lo Mmad。当前未观测但高风险。
- **AC-034 fp32 epilogue 乘法顺序**：ProcessPre/ProcessPost 的 `Muls(scale)→Add(bias)→Sigmoid→Adds(eps)` 与 ProcessY 的 broadcast-mul→reduce 顺序必须与 golden 一致。颠倒标量 alpha 乘与 rsqrt broadcast，近零 hPre/hPost abs 误差小但 rel 误差大。
- **AC-001 workspace per-core 分配**：K-split(key 1000/2000) 把 partial mm/rms 写 GM workspace，按 (mBlkDimIdx,kBlkDimIdx) 索引带 stride。cubeBlockDimM/K 算错致两逻辑块映同物理核则 partials 互相覆盖，mismatch 约 98%。
- **AC-038 FetchEventID 内层循环复用**：mhc_sinkhorn 的 iter 循环（`mhc_sinkhorn.h:506-508`）每轮重 Fetch+Set+Wait 同 MTE3_V；OUT_FLAG=0 时无 MTE3 落盘却仍 fence，若 event 状态机未闭合可能 WAIT on UNSET。pre_sinkhorn_backward deterministic 多 flag 在 n_ 内层循环 ping-pong，改 tile 切分或加 early return 漏 Release 致 timeout/507014。
- **AC-037 Scalar SetValue/GetValue 跨流水缺同步**：maskBuffer_ 用 Duplicate(maskLocal) 写后 LoadAlign 读，同 VEC pipe 一般无碍，但若 maskBuffer_ 被其他 pipe 消费需核验。rowIndexReg/indexReg 寄存器内算术不落 UB 不涉此。
- **AC ub_duplicate_alignment / datacopypad_blocklen_byte_alignment**：n=6 时 nnSize=36 元素=144B 非 32B 对齐，DataCopyPad blockLen 须按字节核对（`mhc_sinkhorn.h:128` handleSize=handleNum·nnSize·4B，`:213/432` gather/scatter 偏移按 n·n 跨步）。调试 n=6 落盘/搬入越界或脏数据先核 blockLen 字节对齐。
- **AC vector_div_npu_semantic_matching**：多处 `Div(normReg, normReg, sumReg/sumOutReg)`，divisor 是 reduce 出的 sum+eps。eps 防除零失效或 sumReg 读 stale 致 Div 全错或 nan。输出 nan 先 dump sumReg/divisor 而非 dividend（`mhc_sinkhorn.h:229/299/372`）。
- **SetAtomicAdd/SetAtomicNone 闭合**：pre_sinkhorn_backward 默认路跨核 AtomicAdd 累加 gradHcBase/gradHcScale/gradWeight/gradAlpha/gradBias，AtomicAdd 块必须紧跟 SetAtomicNone，漏 None 污染后续 DataCopyPad（`mhc_pre_grad_kernel.h:970-992` arch22 / one_stage.h:479-484 arch35 / deterministic.h:482-485）。
- **LoadUnAlign/StoreUnAlign/UpdateMask 非 VL 对齐**：arch35 N=4 或 N≤8 远小于 VL(64 fp32)，Sinkhorn/ExpGrad 子函数全用 UpdateMask<float>(maskLenN=4/8/16)+LoadUnAlignPre/LoadUnAlign/StoreUnAlign+StoreUnAlignPost。maskLenN 算错或 StoreUnAlignPost 漏调致尾部脏数据/越界写。deterministic.h:1222-1228 有 for(k<n_)StoreUnAlign 重复写同槽的退化写法（bcast 落地非 bug）。
- **workspace 链式 offset 越界**：pre_sinkhorn_backward deterministic 八段 offset（gradAlphaOffset/gradBiasOffset/gradXFromHinOffset/gradXFromRmsOffset/gradXFromMatmulOffset/gradHcBeforeNormOffset/gradNormOutOffset 等）逐段累加 +WS_BUFFER_INTERVAL=1024。改任一段大小（如 N 从 4→8）必须重算后续 offset，否则后段 buffer 起点错位读脏数据，表现 gradPhi/gradX 局部错乱而非 NaN。
- **DataCopyGather/Scatter 跨步索引越界**：indexReg 步长=n·n，nSize_ 与 CreateGatherIndex(n) 传入 n 不一致，或 gradYAddr 偏移 j·repeatSize·n·n 算错，Scatter 写回越界写穿相邻 T 块。调试梯度串行错位 dump indexAddr 与 gradYAddr 偏移验证（`mhc_sinkhorn_backward_simd.h:517` indexReg 构造，`:182/235/293` Gather 偏移）。

## 硬件约束（ini 真值）

权威源 `AscendC_platform/*.ini`。

| 字段 | A2A3 (Ascend910B3.ini) | A5 (Ascend950DT_9572.ini) | 设计影响 |
|---|---|---|---|
| ai_core_cnt | 20 | 28 | mhc_pre_sinkhorn tiling 硬编码 aivCoreNum=40/aicCoreNum=20（cluster 述 tiling.cpp:75-76，未独立 trace）是 smell，真实核数不同则 stride 假设破 |
| ub_size | 196608 (192KB) | 253952 (248KB) | tUbFactor 上限；DOUBLE_BUFFER 后实际可用减半，T 极大压到 8 兜底 |
| l0_a_size / l0_b_size | 65536 / 65536 | 65536 / 65536 | pre_sinkhorn cube HF32 的 L0A/L0B 2 字节布局 |
| l0_c_size | 131072 | 262144 | HF32 fp32 累加在 L0C；A5 翻倍 |
| vector_reg_width | (arch22 无此字段，靠 GetVRegSize() 运行期取) | 256 | 256B=64 fp32，blockCnt=256/32=8，决定 n 对齐到 8 与 Gather 每 8 元素一组 |
| predicate_reg_width / wide_reg_width | — | 32 / 768 | MaskReg/UpdateMask 32B 谓词寄存器，wide_reg 768B |
| l1_size | (arch22 L1) | 524288 | pre_sinkhorn cube L1 pingpong buffer |

注：Ascend910B3.ini 仅暴露 ai_core_cnt/ub_size/l0_*/l0_c_to_ub_rate，vector_reg_width 等字段在 910B 系 ini 不直接列出，A2A3 VReg 宽度由 kernel 运行期 GetVRegSize() 取（代码 `mhc_sinkhorn.h:166-167` GetVRegSize/GetUbBlockSize 均运行期查）。Ascend035.ini 为精简 stub(ub_size=32768/ai_core_cnt=1)，A5 真值以 Ascend950DT_95xx 为准。
