# PosEmbedding 类 base 模板（深度版）

以 `rotary_position_embedding` 为骨架基准，整合 8 个 PosEmbedding 类算子的 per_branch_trace：`apply_rotary_pos_emb` / `inplace_partial_rotary_mul` / `inplace_partial_rotary_mul_grad` / `kv_rms_norm_rope_cache` / `qkv_rms_norm_rope_cache_with_k_scale` / `rope_with_sin_cos_cache` / `rotary_position_embedding` / `rotary_position_embedding_grad`。

trace 真源：`ops-transformer_AI/posembedding/${op}/op_kernel/` 与 `op_host/op_tiling/`。

选 `rotary_position_embedding` 作基准理由：它最完整地体现 PosEmbedding 类「elementwise 旋转 + 一维重排 + cos/sin 广播复用 + layout 维度判定」四要素，A2A3/A5 双轨齐全，覆盖 HALF/INTERLEAVE/QUARTER/DEEPSEEK_INTERLEAVE 全 4 种 rotary_mode 与 RotateMatrix 矩阵化路径；其 membase RotateHalf（1xxx）+ FullLoadXD（11xx）+ Interleaved（2xxx）+ RotateMatrix（3xxx）+ regbase ABA/BA/BAB/AB/A-B（20010-20041）九路分流是本类算子的核心分流骨架，其余算子均为其 layout 广播子集或融合变体（RMSNorm/Quant/scatter）。

## 数学本质（优化出发点）

PosEmbedding 类算子围绕「旋转位置编码 y = x·cos + x_rotate·sin」展开，按 x_rotate 的构造与融合后处理分族：

| 族 | 代表算子 | 数学本质 |
|---|---|---|
| 纯 RoPE 正向 | rotary_position_embedding / apply_rotary_pos_emb | 对 x 末维 D 做旋转，4 种 mode（HALF/INTERLEAVE/QUARTER/DEEPSEEK_INTERLEAVE）决定 x_rotate 的拆分重排方式，cos/sin 沿 B/S/N 广播 |
| cos/sin cache 形式 | rope_with_sin_cos_cache | 同上，但 cos/sin 来自 cosSinCache[positions[i]] 非连续 gather，支持 mrope 多维分段 cat 与 cacheMode=1 交错 |
| inplace partial slice | inplace_partial_rotary_mul / _grad | 仅对 D 的子区间 [start,end) 做旋转，slice 外原样保留 inplace 写回；反向是 2x2 旋转矩阵伴随 [dx_lo;dx_hi]=[[cos,sin],[−sin,cos]]·[dy_lo;dy_hi] |
| KV-cache 写回融合 | kv_rms_norm_rope_cache | 左半 Dv 做 RMSNorm scatter ckv_cache，右半 Dk 做 interleaveRoPE scatter k_cache，含 PagedAttention 与量化 cache |
| 全融合推理算子 | qkv_rms_norm_rope_cache_with_k_scale | Q/K 走 RMSNorm→RoPE→rotation GEMM→动态量化 FP8→paged scatter；V 走静态 scale 量化→scatter，V→C→V 三段跨核流水 |

核心矛盾：
1. **纯 elementwise 主导，瓶颈在搬运而非算力**——除 RotateMatrix（矩阵化）/ qkv（含 rotation GEMM）外，全族无 matmul 无归约（kv/qkv 的 RMSNorm Σx² 是唯一归约），性能瓶颈在 cos/sin 非连续 gather + Q/K 的 GM 访问 + UB 装载分级。
2. **cos/sin 广播模式主导 layout 分流**——cos 与 x 各维的相等/为 1 关系枚举出 6 类 layout（NO_BROADCAST / BROADCAST_BSN / BSND / SBND / BNSD + 1SND 退化），每类对应一个独立 kernel 模板（regbase A/B/BAB/AB/ABA/BA），决定 UB 内 cos/sin 是否需 B/S/N 维复制、能否一次搬复用。
3. **rotary_mode 驱动 D 维重排指令选择**——HALF/DEEPSEEK 用 DataCopy strided swap 或 LoadTwo 前后半（dSplitCoef=2），INTERLEAVE 用 Gather offset 或 MicroAPI DeInterleave/Interleave 硬件指令，QUARTER 四等分（dSplitCoef=4）。A2A3 软件重排 vs A5 硬件指令是范式分水岭。
4. **A2A3 与 A5 异构**——A2A3（membase，TQue/TBuf + 显式 SetFlag/WaitFlag MTE2/V/MTE3 同步 + Duplicate/Broadcast 高阶 API）；A5（regbase，MicroAPI RegTensor<float> + LoadTwo/StoreOne 寄存器内旋转 + Interleave/DeInterleave 硬件重排 + PipeBarrier<PIPE_ALL> 替代精细 event），两套范式并存且由 IsRegbaseSocVersion（DAV_3510/DAV_5102）门控互斥。
5. **半精度升 FP32 累加**——BF16/FP16 输入统一 cast 到 FP32 算（CmpT=float / RegTensor<float>），规避累乘精度损失；输出 cast 回需显式 CAST_RINT（float→bf16 不可 CAST_NONE）。

## layout 判定（全族通用，regbase 分流基础）

各算子 regbase 路径均由 `JudgeLayoutByShape`（如 rope_regbase_tiling_base.cpp:138 / tiling_base_arch35.cpp:144-177）按 (x, cos) 前 3 维关系判 6 类，互斥线性 if-else：

| layout | 判定条件（cos 维 vs x 维） | regbase 模板 | 典型 key |
|---|---|---|---|
| NO_BROADCAST | x 前 3 维 == cos 前 3 维（全等） | AAndB<IsBoardCast=false> | 20040 / 205 |
| BROADCAST_BSN | cos 前 3 维全 1（111D 全广播） | AAndB<IsBoardCast=true> | 20041 / 206 |
| BSND | cos.dim2==1 && cos.dim0==1 && x.dim1==cos.dim1（1S1D） | BAB | 20020 / 203 |
| SBND | cos.dim2==1 && x.dim0==cos.dim0 && (cos.dim1==1 \|\| ==x.dim1)（S11D/SB1D/BS1D） | AB | 20030 / 204 |
| BNSD | cos.dim1==1 && x.dim2==cos.dim2 && (cos.dim0==1 \|\| ==x.dim0)（11SD/B1SD） | ABAAndBA（cosb==1→BA else ABA） | 20010/20011 / 201/202 |
| BNSD+is1snd_ | cos.dim0==1 && x.dim1==cos.dim1 && x.dim2==cos.dim2（1SND 退化） | 归入 BNSD | 同 BNSD |

priority 升序遍历（数字小优先）：ABAAndBA(10000) > BAB(20000) > AB(25000) > AAndB(40000)。因 layout 判定互斥，同一 shape 实际只一个模板 capable，priority 仅决定遍历顺序。

membase 路径（rotary_position_embedding / rotary_position_embedding_grad）另有 6 种 membase layout（ChooseTilingMode rope_rotate_half_tiling.cpp:305）：NO_BROADCAST(4)/BND(5,S=1)/BNSD(1)/BSND(2)/SBND(3)/R_B1SD(6)。

## A2A3 base pipeline 结构（membase 三段式）

### 三段式 CopyIn-Compute-CopyOut（全族通用）

```
MTE2(DataCopy/DataCopyPad GM→UB) → MTE2ToVSync → V(Gather/Mul/Add/Broadcast/Cast) → VToMTE3Sync → MTE3(DataCopy UB→GM)
```

- **同步**：显式 `SetFlag<HardEvent::MTE2_V>` / `WaitFlag`（base.h:121-190）。rope_with_sin_cos_cache 在 per-token 内层循环反复 FetchEventID（AC-038 隐患点）。
- **BF16/FP16 双重 buffer**：原始 dtype TQue（inQQueBeforeCast/outQueAfterCast）+ FP32 TBuf（reverseBuf/negOneBuf/cosSinBuf/temp1）升精度计算缓冲（f_bf16.h:99-110）。FP32 路径无 cast。
- **BUFFER_NUM**：默认 1（split 系列，D 全量常驻 UB 紧张）；DOUBLE_BUFFER=2 掩盖搬运（RotateHalf rotate_half.h:33-36 / apply_rotary_pos_emb AB 的 qInQueue 等）。

### 关键 trick（全族复用）

1. **DataCopy strided swap 实现 rotate_half**（HALF mode）：2 次 DataCopy（srcStride=calBlockLen, dstStride=calBlockLen）把 [前半,后半] swap 成 [后半,前半] 存入 reverseQ，比 Gather 逐行重排快（fp32.h:308-313 / bf16.h:316-321）。仅 NeoX/HALF 可用；INTERLEAVE 必须用 GatherMask+Gather（fp32.h:294-300/343-347）。
2. **cos/sin 镜像 + Broadcast 到所有 head**：GM 只搬 rotaryDim/2（半份 cos），UB 内 DataCopy 镜像补出后半 sin，再 `Broadcast<float,2,0,false>` 复制到 num_heads_max 行（fp32.h:244-245）。N head 只读 1 份 cos/sin。
3. **negOne buffer 预构 + Broadcast**：Duplicate 一次构造 [-1...-1,+1...+1]（rotaryDim），Broadcast 到 negOneRows 行，再 bulk Mul(reverseQ,negOne) 完成 sin 项取负，避免逐元素 Muls（fp32.h:317-322）。
4. **Gather-offset 偶奇交换**（INTERLEAVE，inplace_partial_rotary_mul / rotary_position_embedding A2A3）：用 `SetGatherSrcOffset` 生成 i^1 XOR offset table（common.h:97-115），一次 Gather 完成偶奇位置交换，避免额外 UB 拷贝做 cat(-x2,x1)。
5. **sub-32B cos/sin DataCopyPad+Copy(V) 中转**（mrope_section%8!=0）：直接 DataCopyPad 会补 32B 浪费；先 DataCopyPad 到 copyBuf0Local 再用 Copy(V 指令按元素) 紧密搬到正确偏移（fp32.h:179-204，注释 :189「避免旧版 16 24 24 场景性能劣化」）。
6. **BSND/SBND strided DataCopy 跳维**：srcStride=(N-1)*dBytes / (BN-1)*dBytes 直接跳过 N/BN 维，避免 Gather 重排（rotate_half.h:257/268/323/333）。

### RotateMatrix 矩阵化（仅 AIC-C-220 / rotary_position_embedding）

提供 rotate 2D 方阵输入时，把 rotate_half 重写成 X @ rotate 矩阵乘（rotate 是 DxD 旋转矩阵），走 KERNEL_TYPE_MIX_AIC_1_2 Cube+Vector 融合（rotate_matrix.h:83-84 SYNC_AIV_TO_AIC/AIC_TO_AIV）。强制 dbL0C=2/stepKa=4/stepKb=4/depthA1=2/depthB1=2（rope_rotate_matrix_tiling.cpp:473-479）。A5 无此路径。

## A5 base pipeline 结构（regbase / MicroAPI）

### 寄存器内旋转（核心范式）

A5 用 MicroAPI RegTensor<float> 把 q/x 前后两半 + cos/sin 前后两半全部 Load 进寄存器，Mul/Sub/Add 全在寄存器内完成无中间 UB store，消除 UB 读写往返（apply_rotary_pos_emb common.h:82-123 HalfAlignVF）。

```
CopyIn(DataCopyPad GM→UB, TQue depth=2) → DeQue → MicroAPI __VEC_SCOPE__
  LoadTwoTensorForDtypeT (q前半/q后半 + cos/sin 进 RegTensor<float>)
  寄存器内 Mul/Sub/Add（HalfAlignVF / InterleaveModeVF / QuarterAlignVF / DeepSeekInterleaveModeVF）
  StoreOneTensorForDtypeT → EnQue(out) → DeQue(out) → DataCopyPad(UB→GM)
```

- **Batch 批量化 VF**：BatchHalfAlignVF / BatchInterleaveModeVF 等（apply_rotary_pos_emb_common.h:455/616/522）一次处理 bLength*sLength*nLength 立方体，IsBBoardcast/IsBoardCast 模板参数控制 cos/sin 是否带 bIdx 偏移（common.h:484-490）。
- **Interleave/DeInterleave 硬件指令**（INTERLEAVE/DEEPSEEK mode）：`Reg::DeInterleave(even,odd,in0,in1)` + `Reg::Muls(odd,-1)` + `Reg::Interleave` 一条指令链完成偶奇分离/取负/合并，无需 Gather table 无额外 UB 中转（apply_rotary_pos_emb_common.h:206）。A2A3 无此指令只能 Gather+mask。
- **同步**：TQue(depth 2) 协议隐式建 MTE2↔V↔MTE3 依赖（无需手写 SetFlag/WaitFlag），或 PipeBarrier<PIPE_ALL> 替代（rope_with_sin_cos_cache arch35）。

### 分核策略（SplitCore 双方案择优）

BAB（bab_arch35.cpp:108-147）/ ABA（aba_and_ba_arch35.cpp:83-133）当 B/S 都不能整除核数时：分别尝试 B 优先分核与 S 优先分核，比较 `usedCoreNum1*ubFactorS1` vs `usedCoreNum2*ubFactorS2` 取大者（BAB）或 usedCoreNum 大者（ABA），综合分核利用率与 UB 切分粒度。BAB 进一步把 UB 切分（ubFactorS）纳入分核决策——不只看 usedCoreNum 还看 usedCoreNum*ubFactorS（bab.cpp:110-126）。

AB（SBND）二维 BS×N 分核：bs≤core/2 时启用 N 轴二级分核（blockNumN=core/blockNumBS）提升并行（ab.cpp:62-66）。AAndB（NO_BROADCAST/BROADCAST_BSN）用 MergeDim 把 B*N*S 拍扁成单 B 维降维（a_and_b.cpp:63-74），最简模板最高吞吐。

### dSplitCoef 与 dAlign（mode 驱动的 D 切分对齐）

rotary_mode 驱动 dSplitCoef：HALF/DEEPSEEK_INTERLEAVE=2，QUARTER=4，INTERLEAVE=1（base.cpp:445-451 / CheckRotaryModeShapeRelation:350-357）。D 按 dSplitCoef 切后对齐：`dAlign=CeilAlign(D/dSplitCoef, 32/sizeof(T))*dSplitCoef`（aba_and_ba.h:144 等），强制 32B 块对齐满足向量 load/store。

## 融合算子的 pipeline 扩展

### kv_rms_norm_rope_cache（A2A3 DS 模板 1000-5011 / A5 FullLoad 10000 + Recompute 20000）

逐 seqLen 行 Loop{RopeK→ScatterUpdateK→RmsNorm→ScatterUpdateV}，TQue VECIN/VECOUT 单/双缓冲。A5 FullLoad 整载 D 一行一次 ReduceSum；Recompute（Dv 过大）R 轴切片 + 二分折叠归约（FoldBlockVF recompute.h:148 把右半块 x² 加到左半块再归约，UpdateCache 树形合并，basicBlockLoop=FindNearestPower2 降 ReduceSum 次数）。cache_mode（Norm/PA/PA_BNSD/PA_NZ/PA_BLK_BNSD/PA_BLK_NZ）决定 scatter 写回布局，NZ 分形须 C0 对齐。

### qkv_rms_norm_rope_cache_with_k_scale（V→C→V 三段跨核，1C2V MIX_AIC_1_2）

唯一含 Cube 的全融合算子。Per-tile：AIV 先 CopyPreprocessInputs + BuildRopeBf16NzUb（RMSNorm+RoPE scatter 成 NZ 布局 UB）；MTE3 把 rope 结果 UB→L1 交 AIC；AIC ComputePreprocessedQkToL0C（rotation 在 L0B 已转置预加载，Mmad 做 Q/K 各一段 rotation GEMM 到 L0C）；Fixpipe L0C→UB；AIV PostprocessQk（DynamicQuant FP8 + StoreQOutputs + ScatterKOutputs）。4 路 cross-core flag（A_ready/A_consumed/C_ready/C_consumed）+ offset 16 区分 AIV0/AIV1（basic_block.h:183-229）。

## buffer 约定（UB 预算）

### UB 阈值公式（典型）

- apply_rotary_pos_emb arch22 SMALL 触发：`preCoreBatch==1 && speUb<=totalUbSize`，`speUb=qPart1Ub*2+cosPart1Ub*2+q2q1Part1Ub*2+(isCast?sin1UbSize*2)`（tiling.cpp:434-436）。preCoreBatch=CeilDiv(B*S, totalCoreNum=48)。
- rope_with_sin_cos_cache loop_for_one_token：`numHeadsForUb=(UB-rotaryDim*10*dtSize)/((rotaryDim*5+headSize*2)*dtSize)`（neox）/ `((rotaryDim*6+headSize*2)*dtSize)`（非 neox，多 temp1）（tiling.cpp:276-279）。numHeadsMax 超 numHeadsForUb → 切逐 token 逐 head 批。
- regbase baseBlockInUb：`FloorAlign(ubSize/MIN_UB_LOAD_D_NUM=4, 32)/dSizeDy`（bab.cpp:131 / a_and_b.cpp），`numOfDAvailable=FloorDiv(ubSize, UB_FACTOR(4)*dSize)`（aba_and_ba.cpp:147）。MIN_UB_LOAD_D_NUM=4 即 4 缓冲（2 cos+2 sin 或 2 dy+2 dx）等价 UB/4 预算。
- inplace_partial_rotary_mul mixed 精度：`effectiveCosOverhead=CeilDiv(dSizeCos,dSizeDy)` 把 cos 行折算成 dy 行等价物，一套 UB 公式覆盖 9 种 dtype 组合（aba_and_ba.cpp:142）。
- MAX_COPY_BLOCK_COUNT=4095（regbase_tiling.h:135）限 DataCopy 单 burst 行数，ubFactorB/S/N ≤ 4095/dSplitCoef。

### bufferNum 选择

- A2A3 SMALL / split 系列（D 全量常驻 UB 紧）：BUFFER_NUM=1 单 buffer 换更大 tile。
- A2A3 AB/AB_CAST / RotateHalf：DOUBLE_BUFFER=2 掩盖搬运。
- A5 全路径：TQue depth=2（ABA/BAB/AAndB）或 DB_FLAG=2（AB InitBuffer 第三参）；cos/sin 在 IsBBoardCast/IsBoardCast=true 时单 buffer（depth 1，只搬一次 B 循环复用，省 B 倍 cos 带宽）。
- A2A3 FullLoadXD（小 shape 加速）：SINGLE_BUFFER + TBuf(VECCALC) cosBufFp32/sinBufFp32 预广播到 axisX3 行。

## 硬件规格参考（已 trace ini）

| SoC | ai_core_cnt | AIC:AIV | L1 | UB | vec_calc | vector_reg_width |
|---|---|---|---|---|---|---|
| Ascend910B1（A2A3 / arch22 / dav-c220） | 24 | — | 512KB | 192KB（196608B） | 128 | — |
| Ascend910_93（A3） | — | — | 512KB | 192KB | 128 | — |
| Ascend950DT_950x（A5 / arch35 / DAV_3510） | 8 | 1:2（8 AIC + 16 AIV） | 512KB（524288B） | 248KB（253952B） | 128 | 256（→ VL_FLOAT32_SIZE=64） |

注：A5 UB 比 A2A3 增（192→248KB），vector_reg_width=256 → VL_FLOAT32_SIZE=64 float/拍，repeatTimes=CeilDiv(halfD, 64)（common.h:76）。A5 cube_vector_combine=split，算子在 VectorCore 跑（AIC 核入口直接 return，apply_rotary_pos_emb_apt.cpp:31-33 / inplace_partial_rotary_mul_apt.cpp:51 / rotary_position_embedding_apt.cpp:34）。

## A2A3 vs A5 范式本质差异

| | A2A3（membase） | A5（regbase） |
|---|---|---|
| 旋转计算位置 | UB（mul1/mul2 中间 tensor） | 寄存器（RegTensor<float>，无中间 UB store） |
| INTERLEAVE 重排 | Gather offset table（i^1 XOR）+ GatherMask | Interleave/DeInterleave 硬件指令 |
| 同步 | 显式 SetFlag/WaitFlag MTE2/V/MTE3 | TQue 协议隐式 / PipeBarrier<PIPE_ALL> |
| cos/sin 广播 | Duplicate + Broadcast 高阶 API / DataCopy stride=0 | vreg 内按 s/b 偏移读取，不预复制 |
| layout 分流 | membase ChooseTilingMode 6 种 | regbase JudgeLayoutByShape 6 种 + 独立 kernel 类 |
| 分核 | S/B 单轴或 front/tail 不均分 | SplitCore 双方案择优 + UB 切分纳入决策 |
| 矩阵化 | RotateMatrix（AIC-C-220 ONLY） | 无（A5 不走矩阵化路径） |
| inplace slice | DataCopy srcGap/dstGap 跳过 slice 外 | DataCopyPad DataCopyExtParams.blockLen 字节粒度 |
| Cube 融合 | RotateMatrix（rotation GEMM） | qkv_rms_norm_rope_cache 1C2V（rotation GEMM + DynamicQuant） |

迁移要点：A2A3→A5 时，DataCopy strided swap 与 Gather offset 可替换为 Interleave/DeInterleave 硬件指令（更优）；membase 显式 event 同步替换为 TQue depth=2 隐式协议或 PipeBarrier<PIPE_ALL>；分核策略可从单轴升级为 SplitCore 双方案择优。BF16/FP16 路径 A2A3 用显式 cast buf（inQQueBeforeCast/inQueCalBuf），A5 用 RegTensor<float> 自动提升（LoadTwoTensorForDtypeT<T> 内部按 T 加载但 float 计算），cast 回需 CAST_RINT。

## 相关
- [分支总表](branches.md)
- 全局优化技巧与负优化（DataCopyPad blockLen 字节对齐 AC-008 / Cast float→bf16 必显式 roundMode AC-011 / TBuf GM→UB 立即 V 消费需 MTE2_V 事件 AC-028 / 同 UB Vector 预清零与 MTE2 race AC-049 / DataCopy 参数单位混用 AC-036 / fused fp32 epilogue 乘加顺序 AC-034 / MIX AIC/AIV cross-core hang AC-016/AC-019 / Paged KV tile AC-010 / 低精度大 N 归约参考溢出 AC-052）见 common/ 与 ascendc-debug-onboarding patterns
