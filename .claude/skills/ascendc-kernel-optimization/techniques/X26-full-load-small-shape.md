# 全载 / FULL_LOAD 小 shape 模板 (整 batch 一次 load)（X26）

## 本质：硬件为什么需要 + 数学/算法原理 + 为什么有效（深挖）

**硬件动机**。小 shape 场景下整 batch 的有效数据量极少（recurrent_gated_delta_rule 推测期 per-batch seqlen 典型 1~8；quant_compressor 的 FULL_LOAD 触发阈值为 `seqSize<=4 且 tokenSize<=256`；moe_init_routing_v2 全载条件 `totalLength<=sortLoopMaxElement` 且 `cols<=MAX_COLS_ONE_LOOP`）。此时若仍走"每 token / 每 M 基本块 / 每分核段"的 NORMAL 模板，会付出三类固定开销：

1. **动态 batch 跳转 / 多核同步开销**：NORMAL 模板在 host 把 batch 的 M 段切给核间，kernel 内逐段 `SkipOneLoop` 跳转、逐段重发 GM→L1 DMA、段间 `SyncAll` 归并。FULL_LOAD 把 `mStart=0、mEnd=tokenSize`（kBaseNum>1 分支）或整 token 段钉死在单核，`loopTimes=1` 单趟跑完，省跳转与多核归并（moe_init_routing_v2 fullload.h:362-387 把 Sort+ExpertToken+SrcToDst+Gather 四阶段融单核）。
2. **GM 延迟掩盖缺口**：小 shape 单趟 MMAD/vector 工作量不足以填满 MTE2（GM→L1/UB）延迟，流水空泡。FULL_LOAD 用 L1/L0 手动多缓冲（quant_compressor）或一次性 UB 全搬（recurrent_gated_delta_rule / moe_init_routing rowIdx 预搬）把 GM 搬运与计算深度重叠。
3. **重复 GM 读放大**：rotation/常驻矩阵（MLA 的 sink、SwiGLU 的 A、weight 的 B）若按内层循环每次重搬，GM↔L1 带宽浪费在重复数据上。FULL_LOAD 让一侧矩阵整 tile 常驻片上（mla_prolog AFullLoad / sparse_flash_attention_pioneer sink 常驻 L1 / fused_quant_mat_mul SwiGLU 双段共享 A），K/N 循环只重 LoadL1B。

**数学原理**。FULL_LOAD 不改变算子语义，仅改变"一次喂给硬件的 M/N/K/D tile 边界"或"中间数据是否落 GM"。三种数学形态：
- **tile 尺寸放大到全 shape**：loopTimes=1，单核单趟跑完（quant_compressor `mLoopNum=1`、moe_init_routing_v2 sort 单核一次）。
- **常驻复用**：rotation 矩阵整核复用，省 GM 重复读（mla_prolog A 矩阵在 L1 内 K/N 循环只重 LoadL1B；sparse_flash_attention_pioneer sink token 全程驻 L1 每 K 块 mm1 都累加）。
- **整 D 全载 UB**：Dv+dk 一次 CopyIn 一次 WholeReduce（kv_rms_norm_rope_cache Regbase FullLoad），无 R 轴切片无重算。

**为什么有效**。小 shape 下"GM 搬运时间 / 计算时间"比值高（小 batch decode 场景单核工作量小、DMA 启动开销占比大），全搬后 GM 访问次数从 O(token)/O(K 分段) 降到 O(1)，把固定 DMA 启动开销摊薄到最大；常驻复用把 O(K) 的重搬降到 O(1)。代价是 UB/L1 须容得下整 batch/整侧矩阵，这正是阈值条件要保证的——超出阈值会 UB/L1 溢出或被 IsCapable 主动拒绝回退。

## 跨算子呈现

| 算子 | 类 | arch | 本算子呈现/变体 | 触发条件 | file:line |
|---|---|---|---|---|---|
| quant_compressor | attention | A5 | cube 段 L1/L0 手动多缓冲 FULL_LOAD：`K_L1_BASE=256`、`mStart=0/mEnd=tokenSize`、`mLoopNum=1`，X/W 双缓冲 L1、L0A/L0B 双缓冲、L0C 四缓冲 + per-buffer EVENT_ID | `LAYOUT_BSH && seqSize<=4 && tokenSize<=256`（host 硬判），大 shape 走 NORMAL（`K_L1_BASE=512`，M 段切核间） | quant_compressor_tiling.cpp:192-194（阈值）/ :202-242（splitCoreParam）/ quant_compressor_block_cube_full_load.h:341-433 / block_cube.h:341（NORMAL） |
| recurrent_gated_delta_rule | attention | A2A3 + A5 | `MAX_MTP=8` 常量钉死 UB 队列容量，`CopyInQKV`/`CopyInQK` 以 `dealRowCount=seqLen` 一次性 ND→ND/ND→NZ 搬整 batch q/k/v/gamaK/beta/gama 进 UB，`ProcessHead` 内 token 循环纯 vector 不再访 GM 取这些张量 | per-batch seqlen<=MAX_MTP=8（编译期常量约束，tiling 无显式 guard） | arch22 recurrent_gated_delta_rule.h:28（MAX_MTP）/ :110-120（InitBuffer）/ :180-225（CopyInQKV）/ :356-382（ProcessHead）/ arch35 :286-309 / :459-472 |
| compressor | attention | A2A3 + A5 | MIX_AIC_1_2 + 业务 core idx=`GetBlockIdx()/GetSubBlockNum()`，cube GEMM 与 vector softmax/reduce 并行，cube 写 workspace→flag→vec 读 | 所有 NORMAL/FULL_LOAD 路径（host blockDim=aicNum_；kernel KERNEL_TYPE_MIX_AIC_1_2；AIV aiCoreIdx=`GetBlockIdx()/2`） | compressor.cpp:51 / arch22 compressor_kernel_perf.h:432-454 / arch35 compressor_kernel.h:415-436（未 trace 到 host splitCoreParam 单一锚点，机制依据 negopt AC-016 描述 + kernel entry） |
| mixed_quant_sparse_flash_mla | attention | A2A3 + A5 | mm1 左矩阵 Q 全载 L1 且 GS1 内复用，`mm1LeftSize=64*512*2B=64KB`（L1=512KB 容纳），仅 s2LoopCount==0 时 MTE2 搬运，其余 `l1QBuffers.GetPre` 复用，末拍释放 | 常驻且无需重传（Q 矩阵 L1 预算成立） | csa_block_cube.h:161（mm1LeftSize）/ :232-281（s2LoopCount 复用/末拍释放） |
| mla_prolog | attention | A2A3 + A5 | L1 A 矩阵全载（AFullLoad），A(rmsNormCqRes) 在 L1 内常驻，K/N 循环只重 LoadL1B；int8 m<=64 时 baseN 可放到 256 提高 L0A/L0B 利用率 | mmQcQrParam_.m<=64（INT8）或 <=32（BF16） | split_n.h:1046-1054（AFullLoad 阈值）/ :486-487（int8 baseN=256）/ :1097-1099 |
| quant_compressor（同算子多呈现，L1/L0 多缓冲变体） | attention | A2A3 + A5 | L1/L0 手动多缓冲 + per-buffer EVENT_ID，MTE2(搬GM→L1) 与 MTE1(L1→L0) 与 M(MMAD) 与 FIX 三级流水并行 | always（cube L1_X/L1_W/L0A/L0B 双缓冲，L0C 四缓冲） | quant_compressor_block_cube_full_load.h:172-209（AllocEventID/FreeEventID 始末）/ :393（l0cBufId 复合索引） |
| ring_attention_update | attention | A5 | ND 小时 UB 全载多 Seq + UB 内重排，`seqNumLoopEach>1` 一次搬多 Seq 进 UB；softmax scale layout 需 seq-major→head-major 重排 | A5-TND 且 `dimN*dimD` 小到 UB 可全载 | tiling_arch35.cpp:704（全载判定）/ arch35/*_tnd.h:311-317（DataCopy 重排） |
| moe_finalize_routing_v2 | moe | A2A3 + A5 | rowIdx 预搬进 UB（PrepareData 一次性），`expandedSrcToDstRow` 全量搬 UB TBuf + MTE2_S event | FpCuthK2Optimized | optimized.h:226-278（PrepareData）/ :277（MTE2_S event） |
| moe_finalize_routing_v2 | moe | A5 | regbase 三级 UB 全载判定（RowKH→KH→H→SplitH），IsCapable 三级粒度 UB 容量探测 | arch35 IsCapable 三级粒度 | moe_finalize_routing_v2_tiling_arch35.cpp:84-88（IsCapable/IsRowKHFullLoad/IsKHFullLoad/IsHFullLoad）/ :698（CalcRowFactorForKHFullLoad）/ :721（CalcRowFactor） |
| moe_finalize_routing_v2 | moe | A5 | K<=4 特化路径（KHFullLoad K1/K4 分支） | arch35 KHFullLoad：k<=BATCH_COPY_EXPERT_NUM=4 | moe_finalize_routing_v2_tiling_arch35.cpp:63（BATCH_COPY_EXPERT_NUM=4）/ k_h_full_load.h:283,457（ProcessYWithInputK1/K4） |
| moe_finalize_routing_v2 | moe | A5 | 二分搜 rowFactor/kFactor 填满 UB | arch35 CalcRowFactor/CalcRowFactorForKHFullLoad/DoOpTilingHFullLoad | moe_finalize_routing_v2_tiling_arch35.cpp:698（指数+二分搜）/ :721 / :814（DoOpTilingHFullLoad，未 trace 单独锚点，依据类方法声明 :111） |
| moe_gating_top_k_softmax | moe | A2A3 + A5 | 双缓冲(Double Buffer) 隐藏 MTE2，EKFullLoad 一行 E 能进 UB/2 时 key 末位 1/3/5（bufferNum=2），Perf 恒 DB_BUFFER_NUM=2，KFullLoad 恒 bufferNum=2 | EKFullLoad 一行 E 能进 UB/2（getDoubleBufferFlag） | perf.h:24（DB_BUFFER_NUM=2）/ moe_gating_top_k_softmax_tiling_e_k_full_load.cpp:200-205（getDoubleBufferFlag） |
| moe_gating_top_k_softmax | moe | A2A3 + A5 | FlashV2 增量 softmax 支持超大 E，逐行+列分块，每次只存 1 行 gating+32B 的 max/sum/expMax | KFullLoad 兜底（col>1024 或 E 一行进不了 UB） | k_fullload.h:196-207（KFullLoad 判定）/ :254-265（SoftmaxFlashV2 跨列块累积） |
| moe_gating_top_k_softmax | moe | A5 | bf16 统一 cast fp32 中间计算（EKFullLoad/KFullLoad/A5 regbase 全路径） | 所有变体 BF16 路径 | e_k_fullload.h:59-63（gatingQueue fp32 分配+CastComputeAlignment）/ k_fullload.h:163-224 / fullload_generalized_regbase.h:156-160（softmaxBuf_/calcTmpBuf_ float） |
| moe_gating_top_k_softmax | moe | A2A3 + A5 | VectorDup 尾部掩 -1 防 topK 选 pad | EKFullLoad/Perf/KFullLoad 当 colAlign-col!=0 | e_k_fullload.h:208-225 / k_fullload.h:122-130 / perf.h:392-406（DuplicatePad） |
| moe_gating_top_k_softmax | moe | A5 | hasFinished 模板参数编译期消除分支，hasFinished=false 时整段 finished cast/Muls/Max 编译期删除 | A5 FullloadGenerlized<T,hasFinished,needPad> 4 实例化 | apt.cpp:44-57（4 实例化）/ fullload_generalized_regbase.h:408-413/426-428/444-446（if constexpr） |
| moe_gating_top_k_softmax_v2 | MoE gating | A2A3 + A5 | doubleBufferFlag 按 UB 余量自适应（EKFullLoad），1 行数据+临时区能塞 UB/2→开双缓冲（key 末位 1）否则单缓冲（末位 0） | EK 分支（scene=1），key 末位由 getDoubleBufferFlag 决定 | ek_fullload.cpp:175-180 |
| moe_init_routing | moe | A5 | ArithProgressionPerf 向量化等差数列（arch35 fullload），手写 8 元素种子+Adds(diffValue*offset) 倍增替代库 ArithProgression 标量循环 | arch35 fullload key0 路径 | fullload.h:80-110（ArithProgressionPerf） |
| moe_init_routing_quant_v2 | moe (Routing) | A2A3 | Full-Load 单 kernel 融合（sort+token+src2dst+gather+quant），中间结果全程 UB，省 3 次 GM 往返 | A2A3 dropless 规模小到 UB 装得下（TILING_KEY 20000/21000） | fullload_quant_base.h:269-283（ProcessBase）/ tiling.cpp:298-312（IsFullLoad）/ tiling_base.cpp:399-401（A5 regbase 强制关闭） |
| moe_init_routing_quant_v2 | moe (Routing) | A2A3 + A5 | dtype 特化量化 cast 链（fp16 Muls+Adds+Cast / bf16 多 fp32 中转 / fp32 先 Cast half） | 各 dtype 量化路径 | fullload_quant.h:60-91 / :72-76（int32→int8 双 Cast RINT）/ gather_quant.h:100-131 / gather_quant_simt.h:150-172 |
| moe_init_routing_quant_v2 | moe (Routing) | A5 | ArithProgressionPerf 自写等差数列（sort 阶段生成 rowIdx） | arch35 sort 阶段 | common.h:115-152 / moe_v2_fullload_quant_base.h:90（A2A3 仍用库 ArithProgression）/ sort_one_core.h:53 |
| moe_init_routing_quant_v2 | moe (Routing) | A2A3 + A5 | 动态 quant 单 loop（ifOneLoop），省 row 多 loop，一次 ReduceMax 全行 | 动态 quant 且（cols==7168 FULLLOAD_H_LIMIT 且 smoothType==NONE）或 int4 | tiling.cpp:461-472 |
| moe_init_routing_v2 | moe (routing) | A2A3 + A5 | 单核全量融合（FullLoad, key=20000），Sort+ExpertToken+SrcToDst+GatherX 四阶段融单核一次走完 | non-regBase + 小规模 dropless（totalLength<=sortLoopMaxElement 且 cols<=16376 且 UB 装得下） | fullload.h:362-387（Process）/ moe_init_routing_v2_tiling.cpp:994-998（IsFullLoad） |
| moe_init_routing_v2 | moe (routing) | A2A3 | SrcToDstOp assist[256] GM 查表替代 scalar 乘法，assist 预存稀疏索引，Adds(assistTensor,blockIdx*perCoreRows) 算每核基址 | A2A3 generic/310P dropless 反演 | common.h:61-69（assist 预存）/ src_to_dst_op.h:59-90 |
| moe_init_routing_v2_grad | moe | A5 | FullLoad 整 K 一次归约（arch35），SequenceReduceSum currentK=td_->k 全量一次，省 K 分段调度+跨段累加同步；DB inputQueue 隐藏 MTE2 | H 能全载入 UB（canHiddenSizeFullLoad）或 topK<=10 | moe_init_routing_v2_grad_full_load_tiling_arch35.cpp:116-117（canHiddenSizeFullLoad）/ :126（topK>MAX_FULL_LOAD_CNT→GRAPH_PARAM_INVALID 降级） |
| moe_init_routing_v3 | moe (routing) | A5 | 全载模板（FullLoad）规避多核同步与多次 GM 往返，decode 小 batch 排序+gather 单核完成 | totalLength<=sortLoopMaxElement 且 UB 装得下 | moe_init_routing_v3_tiling.cpp:760（IsFullLoad）/ :777（DropPad 强制不全载 return false）/ moe_init_routing_v3_tiling_arch35.cpp:2118（arch35 IsFullLoad） |
| moe_re_routing | moe | A5 | UbFullLoad vs UbOverLoad 自适应，整 token 能进 UB 时一次搬 tokenFactor 个连续 token；token 过大时退单 token 内按 ubFactor 切片 | A5 R/Re kernel ProcessTokenScale，按 tokSclSize 与 ubFactor 比较 | r_regbase.h:203-215（UbFullLoad）/ re_regbase.h:188-242（UbOverLoad） |
| moe_re_routing | moe | A5 | FP4 2:1 压缩存储偏移，GM 中 FP4 两元素 packed 1 byte，偏移=(tokenOffset*tokenSizeOrigin)/2 | FP4 token（tokenSizeOrigin>0） | r_regbase.h:99-109（CalTokenOffset）/ :184-187（奇数强制 tokSclFactor=1）/ re_regbase.h:103-114 / :220-224 / re_tiling.cpp:114-115（tokenSize_ PostTiling 除 2） |
| batch_mat_mul_v3 (BatchMatMulV3 / aclnnBatchMatMul / aclnnBatchMatMulWeightNz / aclnnAddbmm / aclnnBaddbmm / aclnnEinsum) | nn-matmul | A5 + A2A3 | L1 4-buffer(4-db) promotion，arch35 ASW_BASIC/AL1/BL1 当 abL1TensorSize*4<=L1 或 bL1*4+aL1<=L1 时 l1BufferNum=4；arch22 用 depthA1=stepKa*2(DB=2) | arch35 4 缓冲预算成立（abL1*4<=L1 或 bL1*4+aL1<=L1），否则回退 2 | batch_matmul_v3_asw_basic_tiling.cpp:65（4-db 条件）/ :88（AL1 bL1*4+aL1<=L1）/ :937（dbL0C auto-drop，未单独 trace 锚点） |
| fused_mat_mul | nn-matmul | A2A3 + A5 | Fixpipe 1v2 双块输出，一次 fixpipe 搬两块 L0C→UB/OUT 减半 fixpipe 指令数 | none/relu/16cast32 + NO_FULL_LOAD/B_FULL_LOAD；add/mul 的 iterbatch/mergebatch 强制 | fused_mat_mul.cpp:256（MatMulFixpipeOptiActKernel）/ :266（A_FULL_LOAD 仅 ON_THE_FLY 无 fixpipe 子分支）/ :564 / :446 |
| fused_mat_mul | nn-matmul | A2A3 + A5 | AL1/BL1 全载，一侧矩阵整 tile 常驻 L1，UpdateBFullLoadDepth 重算 stepKa/depthA1 | 一侧矩阵整 tile 能常驻 L1 | fused_matmul_asw_basic_tiling.cpp:164（maxBaseM 校验）/ :200（UpdateBFullLoadDepth）/ :223（l1BufferNum 降级） |
| fused_mat_mul | nn-matmul | A2A3 + A5 | MixWithoutQue（不经 TQue 直达 L1），跳过 TQue 队列层 GM↔L1 直接搬运省 UB 中转 | add/mul 的 FOR_FUSED_BATCH+ON_THE_FLY / GELU | fused_matmul_asw_basic_tiling.cpp:251（GELU 固定 NONE_FULL_LOAD+ON_THE_FLY）/ fused_mat_mul.cpp:170（FusedBatchBasicAddMulMatMul） |
| fused_quant_mat_mul | nn-matmul | A5 | SwiGLU 双段 matmul 共享 A 全载 L1，A 一次 Nd2Nz 进 L1 后供两次 mm.Iterate 复用（SetTensorA 一次，两次 SetTensorB 不同段） | arch35 swiglu 路径，x2_ori=(2,k,n)；kSize*baseM*1<=halfL1(256KB) 白名单校验 | swiglu.h:79（注释典型 shape 全载 A）/ Process:432-435（SetTensorA）/ :443/:451（两段 SetTensorB）/ fused_quant_matmul_swiglu_tiling.cpp:275（halfL1 预算校验） |
| mat_mul_v3 (MatMulV3) | nn-matmul | A2A3 + A5 | L1 矩阵驻留（BL1/AL1 Full Load），消除该矩阵重复 GM→L1 搬运，B 全载利于多次复用权重 | 单轴维数(nCnt 或 mCnt)>aicNum 且全载数据+bias<3/4 L1(393216B) | matmul_v3_basic_aswt_tiling.cpp:79-101（CheckBL1FullLoad/CheckAL1FullLoad，全载<3/4 L1）/ :59（nCnt<=aicNum）/ :89（mCnt<=aicNum） |
| quant_batch_matmul_v4 (aclnnQuantMatmulV5) | nn-matmul / quant | A5 | L1 depth+stepK 动态自适应（DEPTH_MAXIMIZED），K/M/N 越大 stepK 自适应越小避免 L1 溢出；小 shape 时 depth 拉满复用 | arch35 PERGROUP（stepK=l1Size/(2*(baseM+baseN)*groupSizeK)）/ LUT_ASW/AL1FULL | msd_tiling.cpp:478-479（MSD pergroup 硬编 depthA1=1/depthB1=1）（L1TilingDataCalculator 锚点未单独 trace，依据 JSON 描述） |
| mhc_post | mhc | A5 + A2A3 | USE_PERMANENT_X 全 n 行 x 常驻 UB，内层 j 循环省 n 次 CopyInX+DeQue/FreeTensor，改用 xF32[j*dNumAlign] 直接索引复用；n=4 时搬运次数从 O(n²) 降到 O(n) | UB 能同时容纳 n 行 x（双缓冲）+hOut+out，tiling base 算 fullyBytesPerTileD*dInner<=UB_SIZE 时置 1 | mhc_post_tiling_base_arch22.cpp:538-541（fullyBytesPerTileD*dInner<=UB_SIZE）/ mhc_post_tiling_base_arch35.cpp:506-509 |
| kv_rms_norm_rope_cache | posembedding | A5 | D 全载避免重算（FullLoad 整载 D），一行 kv 一次 CopyIn 一次 ReduceSum 完成，无 R 轴切片无重算 | arch35 FullLoad(10000)，Dv+dk 整载 UB 装得下 | kv_rms_norm_rope_cache_regbase_full_load_tiling.cpp:238（DoOpTiling）/ full_load_tiling.cpp:376-379（ubFactor<=0→GRAPH_PARAM_INVALID 回退 Recompute，未单独 trace 该文件锚点） |
| kv_rms_norm_rope_cache | posembedding | A2A3 + A5 | cacheRowLimit 下发防越界写，kernel 只拿到 tiling 下发的上界，ScatterUpdate 里 seqIndex<cacheRowLimit 才写 | 全 arch，Norm=cacheLength，PA 系=BlockNum*BlockSize | kv_rms_norm_rope_cache_base_tiling.cpp:108-128（GetCacheRowLimit）/ full_load.h:139（ScatterUpdate 守卫） |
| ai_infra_matmul | omni-matmul | A2A3 + A5 | L1 depthA1/depthB1 平分 + 双缓冲 stepKa=depthA1/DB_SIZE，L1 A/B 平分（totalL1Size/2），超容时小边折半；stepKa/stepKb 互约保证 depth%(stepK*stepMN)==0 无碎片 | BASE 全载默认路径 | base_tiling.cpp:569（CalL1Tiling 平分，omni-ops 仓 ai_infra_matmul，未单独 trace 该文件锚点） |
| ai_infra_matmul | omni-matmul | A2A3 + A5 | L2 cache hint（SetL2CacheFlagBase），singleCoreM<mValue→bEnableL2(B 复用)，singleCoreN<nValue→aEnableL2(A 复用) | BASE split-core，m/n 切多核时 | l2_cache.cpp:30-58 |
| ai_infra_matmul | omni-matmul | A2A3 + A5 | HF32 / force-group-acc（opImplMode attr），hf32 用 hf32 累加；forceGrpAcc K≥2048 时阻断 AL1/BL1/FixBound 全载路径走保守 base | fp32 + opImplMode=0x40(hf32) / 0x4(forceGrpAcc) | base_kernel.h:156-159（SetHF32）/ base_tiling.cpp:227-228 |
| ai_infra_kv_quant_sparse_flash_attention | omni-attention | A2A3 | nBufferMBaseSize=256 软切 M，把大 M 块切成 256 粒度，每切一次 CrossCoreSetFlag 让 vec 提前开工 | M(actMBaseSize)>256 | kernel_mla.h:96 / :1235-1244 / :1249-1260 |
| ai_infra_sparse_flash_attention_pioneer | omni-attention | A5 | sink 常驻 L1（bufSinkL1），sink token(128 行 D=576) 全程驻 L1，每 K 块 mm1 都与 sink 累加无需重搬 | has-sink 且非 RL 路径 | service_cube_mla.h:227（bufSinkL1）/ arch35 IterateBmm1SFA:265-273 |
| ai_infra_kv_rms_norm_rope_cache | PoseEmbedding | A5 | D 全载（Regbase FullLoad），dv(512)/dk 一次性入 UB，单趟 WholeReduce 算 RMSNorm，避免分块累加误差与重算开销 | A5 且 UB 能装下 dv/dk 全 reduce：ubFactor>0 | full_load_tiling.cpp:378-386（ubFactor>0 判定） |
| ai_infra_kv_rms_norm_rope_cache | PoseEmbedding | A5 | D recompute 二分累加，FindNearestPower2 折叠 reduce 循环，D 分块入 UB 累加；重算一次避免 UB 来回搬 | FullLoad 失败（D 太大），A5 Recompute 模板 | recompute_tiling.cpp:264-296 |

## shape 驱动选择（阈值 + 为什么）

阈值本质统一为"全载数据量 <= 单核片上预算（UB 或 L1）的保守上界"。各算子的具体阈值与判定位置：

- **quant_compressor**（host 动态切换）：`socVersion==ASCEND950 && LAYOUT_BSH && seqSize<=4 && tokenSize<=256`。`seqSize<=4` = batch 维极小；`tokenSize<=256` = 整 batch 累计 token 数 <= mBaseSize(256)，单核一口吞。`tokenSize>256` 走 NORMAL（M 按 mBaseSize=256 切核间）。K 切分支（`kBaseNum>1`）时 `mStart=0/mEnd=tokenSize/mLoopNum=1` 才完整成立 M 全载。
- **recurrent_gated_delta_rule**（编译期固定）：`MAX_MTP=8` 是 kernel 头常量，tiling 按 MAX_MTP 静态预算 UB，per-batch seqlen<=8 自动全载，seqlen>8 则 UB 越界（无 guard）。MAX_MTP=8 对应 MTP 推测场景单步 draft token 上限。
- **moe_init_routing_v2 / v3**（host IsFullLoad）：`totalLength<=sortLoopMaxElement && cols<=MAX_COLS_ONE_LOOP(16376) && remainUbAfterSort>0`。sortLoopMaxElement = `(ubSize)/oneEleSizeFactor` 按 dtype 对齐，是"单核 sort 一次能装下的行数"上界。大规模或 DropPad 强制 false（DropPad 需 capacity 截断单 kernel 难融合）。
- **moe_init_routing_v2_grad**（arch35 FullLoad）：`canHiddenSizeFullLoad=(rowsSizeForOneToken*hiddenSizeAlign)<=ubSizeCanUse` 或 `topK<=MAX_FULL_LOAD_CNT(10)`。topK>10 且 H 放不下时返 GRAPH_PARAM_INVALID 触发模板降级（非失败，落 prio 40000）。
- **moe_finalize_routing_v2**（arch35 三级）：IsRowKHFullLoad→IsKHFullLoad→IsHFullLoad→SplitH 逐级 UB 容量探测，二分搜 rowFactor 填满 UB；边界 shape 抖动致 key 频繁切换（binary cache 失效）。K<=4 走 KHFullLoad K1/K4 特化。
- **moe_gating_top_k_softmax**（双缓冲自适应）：`getDoubleBufferFlag` 判一行 E 能进 UB/2 → key 末位 1/3/5（bufferNum=2）；否则 0/2/4（bufferNum=1，maxRow 翻倍但失去搬运掩盖）。KFullLoad 兜底（col>1024 或 E 一行进不了 UB）。
- **kv_rms_norm_rope_cache / ai_infra_kv_rms_norm_rope_cache**（Regbase FullLoad）：`ubFactor>0`（Dv+dk 整载 UB 装得下）。ubFactor<=0 → GRAPH_PARAM_INVALID 回退 Recompute（D 分块二分累加）。
- **mla_prolog**（AFullLoad）：`mmQcQrParam_.m<=64(INT8)` 或 `<=32(BF16)`。m 超阈值仍 AFullLoad 会 L1 溢出；FP8+MXFP8 不可全载（scale 占 L1B）。
- **mat_mul_v3 / batch_mat_mul_v3 / fused_mat_mul**（BL1/AL1 Full Load）：单轴维数>aicNum 且全载数据+bias<3/4 L1(393216B)。cubeBound 已成立（搬运非瓶颈）或全载挤占 bias/L0C 空间时 CheckBL1FullLoad 返 false。
- **fused_quant_mat_mul SwiGLU**（白名单）：`kSize*baseM*1<=halfL1(256KB)` 且 shape 在 shapeInputWhiteList（17 组 LLM shape）内。非白名单直接 GRAPH_FAILED（牺牲通用性保 L1 全载 A 性能）。
- **mhc_post**（USE_PERMANENT_X）：`fullyBytesPerTileD*dInner<=UB_SIZE`，其中 `fullyBytesPerTileD=(n+NON_X_BUFFER_COUNT)*(DOUBLE_BUFFER_DEPTH*SIZE_OF_16BIT+SIZE_OF_32BIT)`。d 大或多 dtype 占用 UB 时无法开启，回退逐行搬。
- **ring_attention_update**（A5-TND 多 Seq）：`dimN*dimD` 小到 UB 可全载时 seqNumLoopEach>1。ND 不小却强行多 Seq 会重排 DataCopy 次数 == seqNumLoop*headNum 暴涨，劣于 OneSeq。

## 实现变体对比（A2A3 vs A5 / 算子间差异）

**载体差异（四条落地路径）**：
- **cube 路径全载 L1+L0**（quant_compressor / mla_prolog / SwiGLU / mat_mul_v3 BL1）：L1+L0 手动多缓冲 + per-buffer EVENT_ID，全载边界=M/K tile 一次性入 L1，计算侧 MMAD 在 L0 内循环。
- **vector 路径全载 UB**（recurrent_gated_delta_rule / moe_init_routing_v2 fullload / kv_rms_norm_rope_cache）：UB 一次性全搬 q/k/v/sort buffer/D，计算侧循环纯 vector，零或近零 GM。
- **常驻复用路径**（mixed_quant_sparse_flash_mla Q / sparse_flash_attention_pioneer sink / mhc_post USE_PERMANENT_X）：一个矩阵/token 全程驻 L1 或 UB，内层循环只搬另一侧，省重复 GM 读。
- **单 kernel 多阶段融合**（moe_init_routing_quant_v2 / moe_init_routing_v2 fullload）：把 sort/gather/quant/src2dst 多阶段融到单核单 kernel，中间结果全程 UB，省跨阶段 GM workspace 往返与多核 SyncAll。

**A2A3 vs A5 差异**：
- **recurrent_gated_delta_rule**：A2A3 用 TQue + MAX_MTP 大小动态分配（arch22 :110-120），A5 用固定大小 TBuf（BUFFER_SIZE_BYTE_16K/32K，arch35 :192-201）靠 vStep 切 DV 维而非 MAX_MTP 容量上限——A5 UB 上限收紧（253952<262144）故改静态。
- **moe_init_routing_quant_v2**：A2A3 droppad+dynamic 用融合单 kernel，A5 用两段（SrcToDstAndGather + GatherDynamicQuant 两段式），A5 SIMT scatter 单独 + GatherDynamicQuant 两段在 A5 更优但 A2A3 不适用。
- **moe_finalize_routing_v2**：A2A3 membase 用 raw TBuf + FetchEventID 手管 event；A5 regbase 用三级 IsCapable（RowKH→KH→H→SplitH）+ 二分搜 rowFactor，数据大时逐级降级。
- **moe_gating_top_k_softmax**：bf16 cast fp32 中间计算是 A2A3+A5 共性；A5 额外用 hasFinished 模板参数编译期消除分支（if constexpr），A2A3 用 runtime exitFinished。
- **mhc_post**：A2A3（arch22）+ A5（arch35-base）都用 Membase USE_PERMANENT_X，阈值判定位置两 arch 对称（base_arch22.cpp:538-541 / base_arch35.cpp:506-509）。

## 收益

- **GM 访问次数降阶**：recurrent_gated_delta_rule O(B·H·T)→O(B·H)；quant_compressor O(token)→O(1) per batch per head；moe_init_routing fullload 省 3 次跨阶段 GM 往返。
- **多核同步开销归零**：小 shape 单核跑完无 SyncAll、无 coreSync workspace（moe_init_routing_v2/v3 decode 小 batch 排序+gather 单核）。
- **流水深度掩盖**：L1/L0 手动多缓冲 + per-buffer EVENT_ID（quant_compressor）让 MTE2/MTE1/M/FIX 三级流水深度并行；double buffer（moe_gating）掩盖 CopyIn 与 Compute。
- **常驻复用省重复读**：mla_prolog A 矩阵 L1 常驻 K/N 循环只重 LoadL1B；sparse_flash_attention_pioneer sink 全程驻 L1；mhc_post USE_PERMANENT_X 把 x 搬运从 O(n²) 降到 O(n)；SwiGLU 双段共享 A 省第二段 GM→L1。

## 负优化条件

- **seqlen 恒=1 仍按 MAX_MTP=8 分配 UB**：recurrent_gated_delta_rule decode 期 seqlen 恒=1 时 UB 浪费 7/8，vStep 因此偏小 DV 循环次数偏多。
- **quant_compressor 缓冲份数改但 EVENT_ID 数没同步**：X/W/L0AB/L0C 的 Set/Wait flag 数量与 buffer 份数强绑定（block_cube_full_load.h:172-209）。改 L0C 四缓冲→三缓冲而漏改 L0C_EVENT3 的 Alloc/Free → M_FIX 永等。
- **K_L1_BASE 改动须同步 L1 预算注释**：FULL_LOAD `K_L1_BASE=256` vs NORMAL `512`，`L1_X_SIZE=128K` 注释预算按 mBase*kL1 算，改 K_L1_BASE 须同步改 L1_X_SIZE 否则 L1 越界。
- **边界 shape 抖动致 binary cache 失效**：moe_finalize_routing_v2 三级 IsCapable，row 略增越过 IsRowKHFullLoad 阈值会 key 频繁切换。
- **fullload 临界 UB 余量趋 0 双缓冲失效**：moe_init_routing_quant_v2 cols 接近 8192 或 totalLength 接近 sortLoopMaxElement 时 fullload 仍触发但 UB 几乎用满，quant Space 余量趋 0，bufferNum=1 双缓冲失效反劣。
- **A5 SwiGLU 白名单硬卡 shape**：非白名单直接 GRAPH_FAILED 而非降级 on-the-fly，是性能保护但牺牲通用性；若 shape 非白名单(kSize*baseM 超 halfL1)直接 fail。
- **UbFullLoad vs UbOverLoad 拐点**：moe_re_routing ubFactor<tokSclSize 时 UbOverLoad 每 token 内还要切多片，DataCopy 次数=currTokenNum*CeilDiv(tokSclSize,ubFactor)，大 token 小 UB 时性能差无法掩盖。
- **ring_attention_update ND 不小却强行多 Seq**：重排 DataCopy 次数 == seqNumLoop*headNum 暴涨 + 额外 UB 抢预算，劣于 OneSeq。
- **USE_PERMANENT_X 误判**：mhc_post UB 紧张（d 大或多 dtype 占用）时无法开启，误判开 PermanentX 会 UB 溢出。

## debug 失效模式（相关负优化 AC-0xx）

| AC | 算子 | 模式 | 失效点 |
|---|---|---|---|
| AC-049 | recurrent_gated_delta_rule (arch22) | vector_preclear_mte2_same_ub_race | CopyInQKV 路径 gamaK Duplicate 预清零与 MTE2 DataCopyPad 同 UB 竞争（recurrent_gated_delta_rule.h:198-206），须 V_MTE2 event 隔离 |
| AC-008 | recurrent_gated_delta_rule (arch22) | datacopypad_blocklen_byte_alignment | CopyInState/CopyOutState/CopyInQKV 的 DataCopyPad blockLen 须按 dtype 字节对齐 |
| AC-011 | recurrent_gated_delta_rule (arch22) | cast_bf16_roundmode | stateOut/attnOut Cast 须 CAST_RINT 非 NONE（:301,307） |
| AC-037 | recurrent_gated_delta_rule (both) | scalar_setvalue_cross_pipeline_sync | Process/ProcessHead 对 cuSeqlensGm_/ssmStateIndicesGm_/betaGm_/gamaGm_ 的 GetValue 跨流水同步 |
| AC-034 | recurrent_gated_delta_rule (arch22) | fp32_epilogue_multiply_order_relative_error | MatVecMul+ReduceSum 融合 state/attn 更新的 fp32 乘加顺序相对误差（:270-308） |
| AC-009 | recurrent_gated_delta_rule (arch35) | ub_duplicate_alignment | CopyInGamaK/CopyInState/CopyInQK 的 Duplicate 当 DK_!=alignDK_ 须对齐（arch35 :269-272） |
| AC-038+AC-037 | quant_compressor | fetch_eventid_inner_loop_wrap | L1/L0 多缓冲 SetFlag/WaitFlag 每轮内层循环严格配对按 bufId%N 轮转，把 event 管理挪进内层或漏 tail buf 的 Set→Wait 致 MTE1_M/M_FIX 永等；AllocEventID/FreeEventID 始末预置/收尾是正确范式（block_cube_full_load.h:95-112, :172-209） |
| AC-046+AC-021 | quant_compressor | direct_mmad_fractal_layout_l1_reuse + int8_cube_n_c0_alignment | direct MMAD 的 A/B 须 NZ fractal 入 L1，N/K 按 C0=32/hifp8 NZ_C0 对齐；CopyXGmToL1/CopyWeightGmToL1 用 Nd2Nz 转 NZ（full_load.h:212-244），改 mBaseSize/dBaseSize 不维持 16/NZ_C0 对齐 → LoadData 越界 |
| AC-016 | quant_compressor / compressor / ai_infra_matmul | mixed_aic_aiv_coreidx_crosscore_hang | MIX AIC_1_2 下 GetBlockIdx 非业务核 id，须按 AIV GetBlockIdx()/2 折算；host 强制 SetScheduleMode(BATCH_MODE) 全核同时启动；改 blockDim 不维持 AIC-AIV 1:2 配对 + 末端 CrossCoreWaitFlag 会挂死 |
| AC-001 | quant_compressor | workspace_per_core_allocation | workspace 须按物理核数 + coreGroupNum 分区，InitWorkspace 按 curGroupIdx*mm1KvResSize 偏移每核独立区 + dbWorkspaceRatio=2 双缓冲，host 分配不足或 kernel 偏移越界 → AIC 写跨核区污染 AIV |
| AC-005 | compressor / sparse_flash_attention_pioneer | gm_forward_fence_sparse_attention | cube→vec workspace handoff GM→UB→GM 连续搬运缺 MTE2_MTE3/MTE3_MTE2/FIX_MTE2 fence 致首拍错位 |
| AC-010 | compressor / kv_rms_norm_rope_cache | paged_kv_tile_size | paged KV tile 须 min(blockSize,BLOCK_N)，硬编码 BLOCK_N 在 blockSize<BLOCK_N 时跳半 block/越界 |
| AC-028 | moe_finalize_routing_v2 / moe_init_routing | gm_to_ub_tbuf_mte2_v_event | 直接 TBuf GM→UB 后立即 Vector 消费需 MTE2_V 事件；本算子用 SetFlag<MTE2_V> 显式同步（fp_db.h:359,372 / optimized.h:277）规避 |
| AC-033 | moe_init_routing_v2 / moe_re_routing | ops_guided_finalize_routing_atomic_scatter | scatter-write 语义（非 atomic-add）；若改 routing 语义引入重复 dst 须改 SetAtomicAdd |
| AC-035 | moe_init_routing_v2 / mat_mul_v3 | atomic_scatter_add_datacopypad | atomic scatter-add 需显式 scope + 冲突压测 + SetAtomicAdd/SetAtomicNone guardrail |
| AC-045 | moe_init_routing_v2 / kv_rms_norm_rope_cache | mix_multi_entry_function_key_metadata_mismatch | MIX 单 entry 必须与 host function-key/metadata 一一对应；同 opFile 两 arch entry 由 opFile.value 路由，stale binary 跑错 entry |
| AC-052 | kv_rms_norm_rope_cache | low_precision_large_n_reduction_reference_overflow | RMSNorm Σx² 大 N 归约 fp16 中间和易溢 65504，arch35 已 fp32 累加 + SetCtrlSpr<60> 关溢出模式；golden 须 fp32 累加否则误判 kernel bug |
| AC-044 | ai_infra_kv_rms_norm_rope_cache | int8_dynamic_quant_fp32_preround_half_bridge | float→half→int8 量化桥需 fp32 RINT 预舍入，.5 边界双舍入致 off-by-1 |
| AC-016 | ai_infra_matmul / grouped_matmul_activation_quant | mixed_aic_aiv_coreidx_crosscore_hang | CrossCoreSetFlag/WaitFlag + ScheduleMode；split-K 或 V_HEAD_ND2NZ 而忘改 ScheduleMode 即挂死 |
| AC-023 | grouped_matmul_activation_quant | int8_cube_b_l1_l0b_stride_contract | LoadData2DMxParams.srcStride 与当前 tile K 不匹配，K=64 单 tile 过、K=128 多 tile 错；FP8 c0=16/last=32 与 int8 c0=32 不同勿照抄 |
| AC-020 | fused_quant_mat_mul / grouped_matmul_activation_quant | gelu_erf_tanh_manual_approx_910b2 | 910B2 GELU Erf/Tanh 必须手写多项式近似，golden 须按 sigmoid 近似（grouped_matmul_activation_quant 用 gelu_sigmoid 非 tanh） |

## 硬件约束（ini 真值）

FULL_LOAD 的可行性边界由片上存储容量决定（源 AscendC_platform/*.ini）：

| SoC | ai_core_cnt | l1_size | ub_size | memory_size |
|---|---|---|---|---|
| Ascend910B（arch22, A2A3）| 30 | 1048576 (1 MiB) | 262144 (256 KiB) | — |
| Ascend910B1 | 24 | 524288 (512 KiB) | 196608 (192 KiB) | 64 GiB |
| Ascend910B3 | 20 | 524288 (512 KiB) | 196608 (192 KiB) | 64 GiB |
| Ascend950（arch35, A5，quant_compressor FULL_LOAD 目标）| 8~32（按变体）| 524288 (512 KiB) | 253952 (~248 KiB) | 24~144 GiB |

约束映射：
- quant_compressor `L1_X_SIZE = L1_W_SIZE = 128 KiB`（full_load.h:77-78），双缓冲占 256 KiB/类，Ascend950 的 512 KiB L1 容得下（X+W 各两份 + L0A/L0B/L0C 共 32+32+64=128 KiB×份数）。`K_L1_BASE=256`、hifp8 (1 byte) 下 `256×256×1=64 KiB <= 128 KiB` 单缓冲预算成立。
- recurrent_gated_delta_rule A2A3 UB 全载预算（tiling :630-640）：`MAX_MTP=8` × `(4·aDk + 2·aDv + 2·aNv + 8·aDk + 4·aDv + 4·aNv)` 字节，典型 dk=dv=nv=128 时约 18.4 KiB 队列 + state queue，远小于 910B 的 256 KiB UB。
- Ascend950 ub_size=253952 < Ascend910B ub_size=262144，故 A5 recurrent_gated_delta_rule 改用固定 16K/32K TBuf（arch35 :192-201）而非 MAX_MTP 动态分配，规避 UB 上限收紧。ai_infra_kv_quant_sparse_flash_attention A5 PA 路径 PHYADDR_UB_SIZE=248*1024=253952（tiling.cpp:42）恰好==950x.ini ub_size，但 950y/957x 可能 UB 不同，硬编码 248KB 在其他 A5 variant 上可能误启/误禁。
- mat_mul_v3 BL1/AL1 Full Load 阈值"全载数据+bias<3/4 L1(393216B)"：3/4 × 524288 = 393216，对应 arch35 l1_size=512 KiB。
- fused_quant_mat_mul SwiGLU halfL1=256KB（swiglu_tiling.cpp:253 `compileInfo_.l1Size>>1`），kSize*baseM*1<=halfL1 即 256 KiB。
- moe_init_routing sortLoopMaxElement = `ubSize/oneEleSizeFactor` 按 dtype 对齐，910B ubSize=262144 / 950 ubSize=253952 直接决定单核 sort 一次行数上界。

## 跨算子共性总结

27 算子/45 manifestations 的"全载"是同一思想的四条落地路径：
- **cube 路径全载**（quant_compressor / mla_prolog / SwiGLU / mat_mul_v3 / batch_mat_mul_v3 / ai_infra_matmul / quant_batch_matmul_v4）：L1+L0 手动多缓冲 + per-buffer EVENT_ID，全载边界=M/K tile 一次性入 L1，计算侧 MMAD 在 L0 内循环。
- **vector 路径全载**（recurrent_gated_delta_rule / moe_init_routing_v2/v3 fullload / moe_init_routing_quant_v2 / kv_rms_norm_rope_cache / moe_finalize_routing_v2 rowIdx 预搬 / moe_gating EKFullLoad）：UB 一次性全搬，计算侧循环纯 vector，零或近零 GM。
- **常驻复用**（mixed_quant_sparse_flash_mla Q / sparse_flash_attention_pioneer sink / mhc_post USE_PERMANENT_X / moe_init_routing assist[256] 查表）：一个矩阵/token 全程驻片上，内层循环只搬另一侧或查表，省重复 GM 读。
- **单 kernel 多阶段融合**（moe_init_routing_quant_v2 / moe_init_routing_v2 fullload）：多阶段融单核单 kernel，中间结果全程 UB，省跨阶段 GM workspace 往返与多核 SyncAll。

共性硬约束：全载要求片上存储容得下整 batch 切片/整侧矩阵，故所有阈值（tokenSize<=256 / seqlen<=8 / totalLength<=sortLoopMaxElement / ubFactor>0 / m<=64 / kSize*baseM<=halfL1 / fullyBytesPerTileD*dInner<=UB_SIZE）本质都是"全载数据量 <= 单核片上预算"的保守上界。超出阈值走 NORMAL/逐 token/Recompute/多核模板，全载模板失效——部分算子（moe_init_routing_v2_grad / kv_rms_norm_rope_cache）的 GRAPH_PARAM_INVALID 主动降级是设计内的负优化保护，debug 时不应误判为"tiling 失败"。
