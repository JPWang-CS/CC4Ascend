# MHC 类 base 模板（深度版）

以 `mhc_post` 为基准，整合 8 个 MHC（Manifold-constrained Hyper-Connection）类算子的 per_branch_trace：`mhc_post` / `mhc_post_backward` / `mhc_pre` / `mhc_pre_backward` / `mhc_pre_sinkhorn` / `mhc_pre_sinkhorn_backward` / `mhc_sinkhorn` / `mhc_sinkhorn_backward`。

trace 真源：`ops-transformer_AI/mhc/${op}/op_kernel/` 与 `op_host/op_tiling/`。

## 数学本质（优化出发点）

mHC 架构把每层 hidden state 拆成 n 个流（n∈{4,6,8}，A2/A3 部分场景强制 n=4），用一个小双随机矩阵 H_res 做流间残差融合、用标量门 hPre/hPost 控制注入/保留比例。8 个算子围绕该语义的 pre/post 前向 + 反向 + Sinkhorn 投影分四组：

| 算子 | 数学 |
|---|---|
| mhc_post | x_{l+1}[i]=Σ_j(H_res[j,i]·x_l[j]) + hPost[i]·hOut，n 流残差融合 |
| mhc_post_backward | grad_h_post=h_out·grad_y，grad_h_out=h_post·grad_y，grad_h_res=x_l·grad_y^T，grad_x=H_res·grad_y |
| mhc_pre | invRms 归一 → xGamma @ phi^T 小 GEMM(M=totalLen,K=n·D,N=2n+n²) → split/pre/post/res 门控 → n 轴加权归约出 hIn |
| mhc_pre_backward | mhc_pre 反向：三路门控 sigmoid 反、RMSNorm 反、两次 matmul 反(x_rs_grad=H_mix·phi, phi_grad=G^T·x_rs)、gamma/RMS 归一反 |
| mhc_pre_sinkhorn | mhc_pre 前段 + Sinkhorn-Knopp 双随机投影（交替行列归一，num_iters=20） |
| mhc_pre_sinkhorn_backward | mhc_pre_sinkhorn 反向：Sinkhorn 逆序迭代 + 门控反 + RMSNorm 反 + 双 matmul 反 |
| mhc_sinkhorn | n×n 矩阵做 num_iters 次 Sinkhorn-Knopp 迭代到双随机矩阵 |
| mhc_sinkhorn_backward | mhc_sinkhorn 逆序迭代梯度，末轮用 softmax-jacobian 收尾 |

核心矛盾：
1. **计算密度两极** —— pre 系列含小 GEMM(phi^T)，cube 受益于 K 轴并行；post/sinkhorn 系列是纯 Vector(n 次 Axpy + 标量广播 + ReduceSum)，Memory-Bound 主导。tiling 必须按算子类型切 1C0V/1C2V/0C2V。
2. **n 极小(n=4/6/8) + D 极大(典型 5120~16384)** —— 小 M/N 大 K 的细长 GEMM 与跨 D 维归约。n×n/n×1 是寄存器友好小张量，A5 上可全展开进单 VReg；D 靠 tileD 分块覆盖 UB。
3. **determinism vs AtomicAdd** —— 反向算子的 gradPhi/gradAlpha/gradBias 跨核累加，默认路用 AtomicAdd 高吞吐但非确定，确定路落 workspace 分核 + V 侧规约消 AtomicAdd，代价是 +workspace 与额外规约段。
4. **多模板 regbase/nohres/membase + prefill/decode 切分** —— A5 三级 prio 模板按 totalItems vs AIV/2、n>=4、hRes 存在性、UB 容量选；mhc_pre 还按 totalLength>512 切 prefill(M-axis)/decode(K-axis)。

## mHC 三类 base pipeline 结构

### 1. post/sinkhorn 系：纯 Vector 或 1C2V(Vector-dominant)

无 Cube 或 Cube 边缘化。post 是 n 次 Axpy + 标量广播，sinkhorn 是 ReduceSum + 逐元素除法 + Exp 迭代。

- **A2A3 Membase**(mhc_post arch22)：TQue<VECIN/VECOUT, depth=2> 双缓冲(mhc_post.h:32)，无显式三段流水函数，CopyInHOut→ComputeCopyOutAllX→CopyOutTile 内联在 Compute。fp32 中间累加(hOutF32Buf_/xF32Buf_/outF32Buf_ TBuf VECCALC, mhc_post.h:128-130)。arch22 在 ComputeCopyOutAllX 内有 PipeBarrier<PIPE_V>() 包 Axpy(mhc_post.h:223-225) 防 V 内依赖；arch35 同名函数去掉该 barrier(arch35/mhc_post.h:213-215)——A5 Vector 调度不需显式 V 内 barrier。
- **A5 Membase Vector fallback**(mhc_post arch35 base prio=20)：与 arch22 同构(mhc_post.h)，regbase 不胜任时回退。
- **A5 Regbase MicroAPI**(mhc_post arch35 regbase prio=10 / nohres prio=5)：__VEC_SCOPE__ + RegTensor<float>，DataCopy<float,DIST_BRC_B32> 标量广播 hPost/hRes 到寄存器，Mul+MulAddDst 链，n==4 走 DoMulAndAdd_N4 全展开 4 路 xReg/hResReg(regbase.h:128-129/256-260)。Cast<float,T,castB16ToB32>(RegLayout::ZERO) 升 fp32，CAST_RINT 回 bf16/fp16。
- **mhc_sinkhorn/mhc_sinkhorn_backward(arch35 独占)**：AIV-only SIMD，TQue DOUBLE_BUFFER=2 隐式流水，无显式 SetFlag/WaitFlag。DataCopyGather + 算术生成 rowIndexReg(Arange+Div+Mul+Sub) 把 n×n 行/列重排进 VReg，DataCopyScatter 写回。mask 预生成 MASK_4/MASK_6/MASK_8(Duplicate 到 maskBuffer)解决 n<8 时尾部 padding。

### 2. post_backward 系：AIC 与 AIV 任务正交分割

mhc_post_backward arch35 用 MIX_AIC_1_2，AIC 算 grad_h_res(n×n 小方阵乘)、AIV 算 grad_h_out/grad_h_post/grad_x。两侧写完全独立 GM 输出无交集，共享输入只读，无 CrossCore Set/Wait flag，天然规避 AC-016 crosscore-hang(kernel.h:224-258)。

arch22 反向用 SetFlag/WaitFlag 拼 MTE2/MTE3/V 多向(arch22.h)，flag slot 0/1/2 三档管理时序，关键反向依赖 MTE3_V 在 CopyOut 后下一轮 CopyIn 前建立。HLPost[n]/HLRes[n·n] 单 task 内 UB 驻留跨 channel 块累加 dHLPost/dHRes 不回 GM(arch22.h:191 注释"Hlpost 和Hlres 驻留")。channel 维按 BLOCK_C=1024 分块(arch22 tiling:60)。

### 3. pre/sinkhorn-pre 系：1C2V Cube-Vector 流水 + CrossCore flag

mhc_pre/mhc_pre_sinkhorn 用 KERNEL_TYPE_MIX_AIC_1_2，AIC 做 phi^T matmul，AIV 做 RmsNorm/cast/split/gate/reduce/Sinkhorn。pre 前向用 prefill/decode 切分(SPLIT_BS vs SPLIT_ND, threshold totalLength>512)，sinkhorn-pre 用 M-split/K-split(arch35 key=1000~2001)。

- **CrossCore flag 握手**：AIV V0Prologue 写 xFloat 到 workspace → CrossCoreSetFlag SYNC_V2C → AIC cube mm.IterateAll(hMixGm, partialAccum) → SYNC_C2V → AIV1 消费。flag 配对错或 coreIdx 算错即挂死(AC-016)。mhc_pre 用 SYNC_V2C=0x1/SYNC_C2V=0x2/SYNC_C2V1=0x3(split_bs.h:216)；mhc_pre_sinkhorn 用 SYNC_MODE4 4-flag(flag+FLAG_ID_MAX=16 pingpong)。
- **Cube partial-K accumulation**：mm.IterateAll(..., offsetNd==0?0:1) 复用 hMixGm 作 in-place accumulator(split_bs.h:268)，省 N workspace 拷贝。
- **M-split fusion(arch35 M-split key 1001/2001)**：AIC Fixpipe 直写 UB 的 mmXLocal，AIV in-place 消费，无 SyncAll 无 GM round-trip。K-split(key 1000/2000)需 SyncAll 在 Part1 末做跨核 K 部分和归约——这是 determinism 代价。

反向 pre/mhc_pre_backward/mhc_pre_sinkhorn_backward：1C2V，C0(x_rs_grad=H_mix·phi) 与 C1(phi_grad=G^T·x_rs) 在 AIC，V0/V1/V2/V3 向量梯度在 AIV，C0 输出经 workspace 喂 V2，V2 输出喂 C1，CrossCore flag(index 0x2/0x8/0x9)握手。

## buffer 约定

### TQue 双缓冲
- post 系：DOUBLE_BUFFER_DEPTH=2(mhc_post.h:32) 全队列，MTE2/V/MTE3 三段重叠。
- pre/sinkhorn：kDoubleBufferCount=2 主队列(split_bs.h:158-159)，kSingleBufferCount=1 单缓冲(invRmsOutQueue/biasInQue_/alphaBuf_)。
- workspace ping-pong(PARALLEL_NUM=2)：cube of iter k+1 与 vector of iter k 重叠(split_bs.h:204/370, m_k_split_arch35.h)。

### fp32 中间累加
- post：bf16/fp16 输入 → Cast 到 fp32(hOutF32/xF32/outF32 TBuf) → Muls/Axpy/MulAddDst → CAST_RINT 回写。
- pre/post/sinkhorn 反向：bf16 输入 ctHalf2Fp32Zero(ZERO layout) 升 fp32，输出 CAST_RINT 回 bf16(规避 AC-011 cast_bf16_roundmode)。

### UB 预算反推 tile
- post arch22 dInner 上限：fullyBytesPerTileD=(n+2)·(2·2B+4B)，maxTileD=UB/(3·24)≈8192 elem(base_arch22.cpp:538-541)。USE_PERMANENT_X 阈值：48·dInner ≤ UB(196608→dInner≤4096) 则 usePermanentX=1。
- post arch35 regbase：REG_ALIGN_N=8(寄存器广播粒度)、REG_ALIGN_D=16(VL_FP32=64 fp32/reg)。n 维切分(nInner 对齐 4，buf 对齐 8)与 d 维切分(dInner 对齐 16，下限 32)独立 UB 适配(regbase_arch35.cpp:503-549 两段 for)。
- pre arch35 tileD：bytesPerTileD=(2n+2)·2+(n+3)·4 精确估每 tile 字节，maxTileD=AlignDown(freeUB/bytesPerTileD, 16)(arch35 tiling:747-761)。
- sinkhorn arch35：(ubSize-64-768)/2 单边 UB，n=8/outFlag=1 单 pass tUbFactor≈FloorAlign8(126560/832)=152。
- mhc_pre_backward arch35：fp32TBuf_ 占 151KB(utils.h:66 FP32_BUF_SIZE=(248-32·3-1)KB)，3 队列各 32KB。

### L0/L1 (pre 系 matmul)
- mhc_pre：dbL0C=dbL0A=dbL0B=2, stepKa=stepKb=1, depthA1=depthB1=2(tiling.cpp:64-69)。
- mhc_pre_sinkhorn arch22 K-split(reserved)：L1 双缓冲 256KB·2(cube_compute.h:155-160)，L0A/L0B/L0C 全 2-buffer。
- mhc_pre_sinkhorn arch35：HF32 cube 模式(SetHF32Mode(1) cube_compute_arch35.h:86)保 fp32 累加，2-byte L0A/L0B traffic。
- mhc_pre_backward：baseM=256/baseN=128/baseK=32(C0 matmul tiling)，SINGLE_M=1024，ND_BLOCK_SIZE=128。

## 硬件规格参考（已 trace ini）

| SoC | ai_core_cnt | vector_core_cnt | L1 | UB | L0A/L0B | L0C | VReg |
|---|---|---|---|---|---|---|---|
| Ascend910B1(A2A3) | 24 | 48 | 512KB | 196608B(192KB) | 64KB | 128KB | — |
| Ascend910_9362(A3) | 20 | — | 512KB | 192KB | — | — | — |
| Ascend950DT_950x(A5) | 8 | 16 | 512KB | 253952B(248KB) | 64KB | 256KB | 256B(64 fp32/reg) |
| Ascend950PR_9599(A5) | 36 | — | 512KB | 248KB | — | — | 256B |

注：A5 L0C 比 A2A3 翻倍(128→256KB)，UB 略增(192→248KB)，新增 vector_reg_width=256B(单 VReg 64 fp32)。1C2V MIX_AIC_1_2 拆 1 AIC:2 AIV。mhc_pre_sinkhorn arch22 硬编码 aivCoreNum_=40/aicCoreNum_=20(tiling.cpp:75-76) 覆盖平台查询——属 per-chip tuning 常数非 ini 真值。

## A2A3 vs A5 范式差异

| | A2A3 | A5 |
|---|---|---|
| 范式 | Membase(TQue/TBuf) | Regbase/Blaze(MicroAPI RegTensor) |
| 寄存器编程 | 无 | __VEC_SCOPE__/RegTensor/LoadAlign/MaskReg |
| 同地址并行 | 不支持 | 支持(M-split in-UB CV fusion) |
| n=4 全展开 | 无(V Axpy 链) | DoMulAndAdd_N4 4 路寄存器(regbase.h:256-260) |
| 标量广播 | GetValue 重复读 GM 慢路径 | DataCopy<float,DIST_BRC_B32> 寄存器广播 |
| Sinkhorn 迭代 | 每轮回 UB/GM(MhcPreSinkhornStage2) | 寄存器级 Mul/Sub/Div/Reduce，num_iters=100 不回 UB |
| determinism | 显式 opt-in(GetDeterministic==1) | 默认即确定(mhc_pre_sinkhorn_backward arch35 prio=0 deterministic 模板) |
| post backward flag | SetFlag/WaitFlag MTE2/MTE3/V 三档 slot | AIC/AIV 任务正交无 CrossCore(规避 AC-016) |
| CrossCore flag | SYNC_MODE2(flag 8/9) | SYNC_MODE4(4-flag + flag+16 pingpong) |
| HRes 缺省 | 无(mhc_post A2/A3 必传 hRes) | nohres prio=5 fast path(aclnn 传 nullptr 时) |

迁移要点：mhc_post/sinkhorn 系 A5 用 Regbase 全展开省搬运，A2A3 无法迁移寄存器级迭代，性能差一档。pre 系 matmul 路径可 A2A3/A5 共用框架，A5 多 prefill/decode 切分。backward 系 A5 默认确定路，A2A3 默认 AtomicAdd——迁移训练确定性场景时注意 opt-in 差异。

## 类层次（已 trace）

- mhc_post：MhcPostKernel<DTYPE_X, usePermanentX>(arch22/arch35-base Membase) / MhcPostRegbase<DTYPE_X>(arch35 regbase) / MhcPostNoHRes<DTYPE_X>(arch35 nohres)。
- mhc_post_backward：KernelMhcPostBackward(arch22 Vector SetFlag/WaitFlag) / MhcPostBackwardKernel<T, IS_HRES>(arch35 MIX_AIC_1_2)。
- mhc_pre：MhcPreKernelSplitBS<SPLIT_BS> / MhcPreKernelSplitND<SPLIT_ND>(template × HAS_RESI)，KERNEL_TASK_TYPE_DEFAULT(MIX_AIC_1_2)。
- mhc_pre_backward：MhcPreBackwardKernel<DTYPE_X, float32_t>(唯一分支 MIX_AIC_1_2)。
- mhc_pre_sinkhorn：MhcPreSinkhornStage1+Stage2(arch22) / MKSplitCorePart1+Part2[Gradout](arch35 K-split) / MSplitCorePart1[Gradout](arch35 M-split fusion)。
- mhc_pre_sinkhorn_backward：MhcPreGradKernel<...,TILINGKEY>(arch22) / MhcPreSinkhornBackwardOneStage(arch35 base prio=10) / MhcPreSinkhornBackwardDeterministic(arch35 prio=0 默认)。
- mhc_sinkhorn：MhcSinkhornSimd<float, OUT_FLAG>(arch35 独占 AIV-only)。
- mhc_sinkhorn_backward：MhcSinkhornBackwardSimd(arch35 独占 AIV-only Regbase)。

## 相关
- [分支总表](branches.md)
- 通用优化技巧/neg-optimization 见 skill 根目录与 gmm/ 同名文件
