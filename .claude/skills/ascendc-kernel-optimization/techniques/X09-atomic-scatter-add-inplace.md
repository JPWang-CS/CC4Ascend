# 原子累加 / scatter-add 输出 (省 second finalize pass)（X09）

## 本质

### 硬件为什么需要

梯度回传天然是 Σ 累加：attention 反向 dK/dQ/dV 把多个时间步 t 的 partial 贡献累加到同一 (head, seq, dim) 槽；grouped_matmul_add / finalize_routing 的 K 方向分组把多 group 的 partial 累加到同一 (m,n)；sparse_tensor_dense_mat_mul 把多个稀疏非零元对同一输出格 (i,j) 的贡献累加；MC2 反向把多 rank/多 token 引用同一 embedding entry 的梯度累加。多核并行执行时，不同核的 cube/vector/通信结果会命中同一 GM 地址。硬件靠 `SetAtomicAdd<T>()`（cube L0C→GM）/ `asc_atomic_add(__gm__ T*, val)`（SIMT scalar 级）/ Hccl WriteWithNotifyNbi（跨 rank）把这些并发写串行化为 read-modify-write，否则后写覆盖先写丢梯度。

### 数学/算法原理

inplace scatter-add 把"算 partial → 存 contrib[M,N] workspace → 二阶段读回 finalize 加回 y"三步压成一步：cube/vector/通信直接把 partial 原子加到最终 y。数学等价于把归约树从两层（核内 finalize + 核间 finalize）塌缩成一层（核间 atomic 直接累加），省掉中间全精度 workspace 与一次 GM 写回读回。

### 为什么有效（深挖）

省的不是浮点加法，是 GM 带宽与生命周期。非 atomic 路径要：每个核写 contrib[M,N] float partial（GM 写）→ barrier → 二阶段 kernel 读所有 contrib 累加（GM 读 + GM 写 y）。atomic 路径：每个核直接 atomic-add 到 y（一次 GM RMW）。对大 M*N，contrib workspace = M*N*4B 级别（如 M=N=4096 即 64MB），二阶段 pass 还要再扫一遍；AC-033 实测退回 contrib+finalize 的惩罚是 4.5x~24x duration 劣化——即 inplace atomic 比之快 4.5x~24x（证据：finalize_routing VectorAtomicProcess combine=true 非 deterministic 分支 op_kernel/grouped_matmul_finalize_routing.h:388 SetAtomicAdd<float>→per-row DataCopyPad→:396 SetAtomicNone；deterministicFlag==1 分支退回 DataCopyPad2D 写 mmQuantOutGm contribution 即 second finalize 路径，正是 pattern 禁止路径）。

代价是硬件把并发命中串行化：同一 (m,n) 被多核同时 atomic 时，RMW 链成串行临界区，high-collision 下延迟随并发度线性涨。所以本技巧的正确表述是"省 finalize pass"，不是"无条件更快"。另一类收益是"换精度"而非"省 pass"：sparse_tensor_dense_mat_mul 对 fp16 输入不直接 half atomic（half 每步舍入丢精度），改在 fp32 workspace atomic 累加、末段 SIMD Cast 写回——atomic 在这里同时承担"省中间矩阵"与"保累加精度"两职。

## 跨算子呈现

| 算子 | 类 | arch | 本算子呈现/变体 | 触发条件 | file:line |
|---|---|---|---|---|---|
| grouped_matmul_add | gmm | A2A3 | workspace + AtomicAdd inplace：cube 先写 yRefGm（核私有），DataCopyPad scatter-add 回 yGm[outOffset] | A2A3 全场景，groupType=K 分组 | op_kernel/grouped_matmul_add.cpp:359-365（SetAtomicAdd→DataCopyPad→SetAtomicNone） |
| grouped_matmul_add | gmm | A2A3 | FP32 累加 + SetOverflow(1)：L0C fp32 累加防 inplace add 数值溢出 | A2A3 全场景（correctness 必需） | op_kernel/grouped_matmul_add.cpp:393；output DT_FLOAT def.cpp:46-53 |
| grouped_matmul_finalize_routing | gmm | A2A3 | CV atomic-scatter-add 融合（省 contrib workspace + second pass）：VectorAtomicProcess combine=true 非 deterministic 分支按 row_index per-row atomic 写 yGm[outRow*n] | A2A3 全量化 combine=true 路径，deterministicFlag=0 | op_kernel/grouped_matmul_finalize_routing.h:388（SetAtomicAdd<float>）→ :392-394（per-row DataCopyPad，outRow=tokenRanksGm.GetValue）→ :396（SetAtomicNone）；weight_quant 变体 op_kernel/arch35/weight_quant_basic_block/gmm_fr_weight_quant_vec_compute.h:509-519；A8W4 MSD 变体 op_kernel/grouped_matmul_finalize_routing_antiquant_a8w4_msd.h:413-421 / _l1_opt.h:428-436 |
| grouped_matmul_finalize_routing | gmm | A2A3 | deterministic 路径退回 contribution workspace（second finalize，pattern 禁止路径，correctness-only）：deterministicFlag==1 分支 DataCopyPad2D 写 mmQuantOutGm | deterministicFlag=1（强确定诉求） | op_kernel/grouped_matmul_finalize_routing.h:380-386（deterministicFlag==1 → DataCopyPad2D 写 mmQuantOutGm 跳过 atomic） |
| quant_grouped_matmul_inplace_add | gmm | 无arch(A5 MIX) | MIX 1C2V V→C→V 动态反量化 (BlockEpilogueDequant)：cube 出 fp32 partial，Vector 按列乘 scale2*scale1 再 inplace add | T-C 量化或 mix 路径，AIC:AIV=1:2 | gmm/common/cgmct/epilogue/block_epilogue_dequant.h:87；op_kernel/arch35/qgmm_inplace_add_mix_online_dynamic.h:53 |
| dense_lightning_indexer_kl_loss_grad | attention | A2A3/A5 | dK 直接 atomicAdd 累积（非确定性路径）：cube/vector 把 dK=Σ_t(dS_t)^T@q_t 直接 atomic 加到 key 位置，aclnn 文档显式说明"无需 scatter-add" | dK 梯度天然 Σ_t 累加到 key 位置 | docs/aclnnDenseLightningIndexerKLLossGrad.md:90-93（"dK 直接累积到对应 key 位置上，无需 scatter-add"）；op_kernel/arch35/dense_lightning_indexer_kl_loss_grad_cube_block.h:250（SetAtomicAdd<T>）；op_kernel/arch35/dense_lightning_indexer_kl_loss_grad_vector_block.h:477（SetAtomicAdd<T>） |
| dense_lightning_indexer_grad_kl_loss | attention | A2A3/A5 | deterministic 路径 per-AIC 私有 dKeyIndex 槽 + 按 aicIdx 顺序 atomic add 汇总（消除跨核 atomic 顺序非确定性）；loss 走 scalar 顺序 deterLossAcc_+= | deterministic=true，per-AIC 局部 dKeyIndex 需汇总到全局 | op_kernel/arch35/dense_lightning_indexer_grad_kl_loss_base.h:679-689（maxLoopSize 补齐无效轮，SyncAll<false> 栅栏对齐全核轮数）；op_kernel/arch35/dense_lightning_indexer_grad_kl_loss_service_cube.h:828-829（mm3 atomicFlag 由 n1IndexId!=0 控制，GM 初始清零不累加）+ :842（dstGm=dKeyIndexDeterGmFloat[dKeyGmOffset]，per-AIC 私有槽写）；op_kernel/arch35/dense_lightning_indexer_grad_kl_loss_vector.h:1063（DeterAddKIndexGrad 入口）+ :1110（SetAtomicAdd<T> 按 aicIdx 顺序累加）；:783（deterLossAcc_ += reduceSumResTensor_.GetValue(0)）+ :785-786（SetAtomicAdd<float>+DataCopyPad(lossGm)） |
| sparse_flash_mla_grad | attention | A2A3 | dk/ori_kv 用 L0C→GM AtomicAdd 累加：ori 分支 atomicAdd=true，cmp 分支非 atomic | ori_kv 路径（多核不同 s1 写同一 dk GM 区） | op_kernel/arch22/basic_modules/cube_modules/cube4.h:93-96（ori atomic）/ :98-100（cmp 非 atomic） |
| sparse_flash_mla_grad | attention | A5 | Pre/Post 三 TPipe 分阶段 + workspace 预清零：Pre 清 dq/dk/dv/dsink/softmax_l1 workspace → SyncAll → cube+vec → Post cast | A5 regbase（保证 atomic 起点=0） | op_kernel/arch35/sparse_flash_mla_grad_entry_regbase.h:34-73；预清零 pre_regbase.h:157-163 |
| sparse_flash_mla_grad | attention | A5 | SoftmaxL1 atomic-add scatter + sparse 分支特化：SetAtomicAdd→DataCopyPad 写 ori/cmpSoftmaxL1Gm→SetAtomicNone；ScatterAdd<true/false> 按 isSparse 模板特化 | A5, isSparse=true | op_kernel/arch35/sparse_flash_mla_grad_block_vec.h:841（SetAtomicAdd<CALC_TYPE>）→ :843-848（ori/cmp 分支 DataCopyPad）→ :849（SetAtomicNone）；op_kernel/arch35/sparse_flash_mla_grad_kernel.h:206-210（ScatterAdd<isSparse> 模板特化） |
| sparse_lightning_indexer_kl_loss_grad | attention | A2A3/A5 | AtomicAdd ScatterAdd + 精确 scope + DataCopyPad 尾块：Vector2ScatterAdd 把 mm5 结果 atomic scatter-add 到最终 dk GM | Vector2 回写 dk 全程 | op_kernel/arch22/sparse_lightning_indexer_grad_kl_loss_vector.h:800-863（SetAtomicAdd:800 / DataCopyPad:857 / SetAtomicNone:863）；调用点 :943,:974 |
| sparse_lightning_indexer_kl_loss_grad | attention | A2A3/A5 | ScatterAdd 配对搬运合并：相邻两 topK 的 kv gather 合并成一条 2-block DataCopyPad（省一半指令），仅 stride 溢出/降序/越界回退为 2 条单指令 | Vector2 回写 dk 全程（两 arch 都用） | op_kernel/arch22/sparse_lightning_indexer_grad_kl_loss_vector.h:1100-1112 |
| engram_fetch_grad | mc2 | A2A3/A5 | bitmap 去重 unique entry 再累加（MarkBitmap→ExtractUnique→ScatterAddGrad）：先扫 numRecv 个 recvLocalEntry 标记落在本核 entry 段的 bit，extract unique 列表，只对 unique entry 做 O(hiddenDim) 累加 | numRecv>0 全场景（embedding 反向 recv 常大量重复 entry） | op_kernel/arch35/engram_fetch_grad_arch35.h:613-619（MarkBitmap：Duplicate(bitmap,0)+PipeBarrier<PIPE_V>）+ :662（ExtractUniqueEntries：segUniqueAddr=segUniqueEntryGM_+aivId_*stride）+ :740-779（ScatterAddGrad：Duplicate(gradSumFp32,0,hiddenDim) 后 AccumulateGradForEntry） |
| engram_fetch_grad | mc2 | A2A3/A5 | 跨 rank scatter 用 Hccl RDMA + busy-poll 反压（非 SetAtomicAdd）：WriteWithNotifyNbi 写远端 commBuffer token 槽 + WriteRemoteCounter 反压 + ReadLocalCounter busy-poll | 多 rank embedding 反向（纯 AIV，coreIdx 不折算） | op_kernel/arch35/engram_fetch_grad_arch35.h:476-518（SendGradRemote：WriteWithNotifyNbi :505-507 + ascendc_assert ret==0）+ :520-569（RecvGradFromPeers：ReadLocalCounter busy-poll :550-552 + WriteRemoteCounter :568）+ :159-164（TimeoutCheck：GetSystemCycle/1000 超 ENGRAM_GRAD_TIMEOUT_US=5s ascendc_assert） |
| moe_distribute_dispatch_teardown | MC2 | A2A3/A5 | Gather Mask + Sum 跨核 prefix-sum 替代原子操作：SyncCntOnCore 把本核 recv cnt sum 写 workspace，GetCumSum 算前缀和 | GetCumSum/SyncCntOnCore 算每核之前所有核 recv cnt 前缀和 | op_kernel/arch35/moe_distribute_dispatch_teardown_arch35.h:343（SyncCntOnCore）+ :373-378（Duplicate maskArray=0x0101010101010101 一指令广播 sumOfRecvCnt 到 workCoreNum 个 datablock）+ :385-388（V_MTE3 sync + DataCopy 写 workspace）+ :431（GetCumSum）+ :442（copyStride=16*aivNum_-1 跨 stride DataCopy 收前缀和）；arch22 同名 .h:314/:402/:413 |
| sparse_tensor_dense_mat_mul | nn-matmul | A2A3/A5 | B16：fp32 workspace 累加器 + 末段 Cast 回 fp16（换精度）。每核 asc_atomic_add 到 workspaceGmAddr[i*p+j]（T_SUM=float），ProcessYResult 末段 CopyInYWorkspace→CastY(CAST_RINT)→CopyOutY 写回 fp16 | x1_values/x2=FLOAT16（B16 path） | op_kernel/arch35/sparse_tensor_dense_mat_mul_b16.h:128-136（v1/v2 cast 到 T_SUM=float + asc_atomic_add(outAddr,v1*v2) :136）+ :160-182（ProcessYResult：CopyInYWorkspace→CastY→CopyOutY，resultGmOffset=blockIdx*FormerCoreElemNum+loop*UbFactor）+ :200（Cast(resultTensor,tempResultTensor,CAST_RINT)） |
| sparse_tensor_dense_mat_mul | nn-matmul | A2A3/A5 | B32：直接 atomic-add 到 y（dtype 本身够精度且 atomic 原生支持），不加 fp32 workspace | x1_values/x2=float/int32（B32 path） | op_kernel/arch35/sparse_tensor_dense_mat_mul_b32.h:51-53（asc_atomic_add(outAddr,v1*v2) 直写 y） |
| ffn_worker_batching | ffn | A2A3/A5 | 32B 对齐 atomic-add 前整块清零 + V→S→MTE3 逐级同步：CopyOutValidCount 把有效计数 atomic 加到 rsvdCntGm[0]（actual_token_num 源），Duplicate(outLocal,0,CNT_BLK_ELEM=8) 整块清零避免脏字节累加 | 多核累加有效计数到 workspace[0] 场景 | op_kernel/arch35/ffn_wb_sort_multi_core_arch35.h:348（CopyOutValidCount）+ :355（CNT_BLK_ELEM=BLOCK_BYTES/sizeof(int32)=8）+ :356（Duplicate<int32>(outLocal,0,CNT_BLK_ELEM) 整块清零）+ :361（DataCopy(rsvdCntGm[0],outLocal,CNT_BLK_ELEM)）+ :396-408（core0 InitGlobalMemory(rsvdCntGm,0)+DataCacheCleanAndInvalid<SINGLE_CACHE_LINE> flush+SyncAll）；scan_sort 同名 .h:399-411 |

注：
- 簇 manifest 给 sparse_lightning `vector.h:1052` 实为 P-reduce 的 Muls(gRec) 路径，非 dk writeback；真实 dk scatter-add 在 arch22 vector.h:780-863，调用点 :943/:974。本表已订正。
- 簇 manifest 给 dense_lightning grad_kl_loss `service_cube.h:837-842` 实为 arch35/dense_lightning_indexer_grad_kl_loss_service_cube.h:828-842（mm3 atomicFlag + dstGm 私有槽写），本表已对齐真实文件。
- engram_fetch_grad 不用 SetAtomicAdd 做跨核累加（与 attention/gmm/sparse_tensor 不同），改用 Hccl RDMA + busy-poll + 5s assert 反压；其 UB 内累加是 ScatterAddGrad 的 Duplicate(gradSumFp32,0)+AccumulateGradForEntry，非 GM atomic。本表分两行呈现其"bitmap 去重"与"跨 rank RDMA"两条独立机制。

## shape 驱动选择

| shape 条件 | 阈值 | 为什么是这个阈值 |
|---|---|---|
| groupType=K 分组（gmm） | K 维被切多 group，同一 (m,n) 被多 group 累加 | K 分组语义即"多贡献相加"，天然命中 atomic 场景；M/N 分组不会跨核撞同一输出 |
| finalize_routing combine=true（gmm） | combine=true 走 atomic scatter-add，combine=false 走直写 DataCopyPad2D | combine 语义即"多 expert 路由到同一 token 行需累加"，combine=false 单 expert 直写无撞 |
| blockDimM 错峰映射碰撞（gmm） | blockDimM > thresholdDimM 时 MnBlockIdxCompute 走错峰分支，多核可能映到同 (mIdx,nIdx) 区 | grouped_matmul_add.cpp:183-202：blockDimM 大时映射复杂化，blockDimM>5 的错峰会产生同 (m,n) 多核命中 |
| high-collision（rowIndex 集中，finalize_routing） | 同一 (m,n) block 被多核并发命中比例高（tokenRanksGm 多 token 映同一 expert） | atomic 串行化延迟随并发度线性涨，此时不退回 contrib，而调 tileN/AIV 分工（AC-033） |
| ori_kv sparse 多核写同 dk GM 区（attention） | ori 路径 + 多核不同 s1 命中同 dk 行 | cube4.h:93-96 仅 ori 分支开 atomic，因 ori 的多核 s1 写同 dk 区；cmp 分支无此撞 |
| sparse_tensor half 输入（nn-matmul） | value dtype=fp16/bf16 | half 每步舍入累加丢精度，必须 fp32 workspace；float/int32 直写 y |
| embedding recv 重复度（engram） | recvLocalEntry 有 d 个 unique（d<=numRecv） | d<<numRecv 时 bitmap 去重收益显著（O(numRecv*segLen)→O(numRecv+d*hiddenBytes)）；d==numRecv 全 unique 时 bitmap 多扫一遍无收益 |
| aivNum 大（moe_teardown） | aivNum=16（950） | sumCoreBuf_=aivNum*32B 占 UB；copyStride=16*aivNum-1 跨 stride DataCopy 碎片化 |
| 非确定性诉求 | deterministic flag=0 | 确定性路径走 second finalize / ScatterAddDeter（核私有槽 + 二阶段归约），是 correctness-only 非主性能路径；dense_lightning grad_kl_loss deter 用 aicNum×S2×n2Idx×dIdx float 私有槽换跨核顺序确定 |

实测依据：gmm 的 baseM/baseN=256、BEST_L1_PARTA=128KB 是硬编码经验值（grouped_matmul_add_tiling.cpp:29-32），无 duration 扫参表；LLM 大 shape（M=512/1024, K=1024+, N=2560+）下固定 256 可能 tile 循环过多——见 AC-022，需先粗粒度扫 baseM/baseN/baseK 候选。

## 实现变体对比

### A2A3 vs A5

| 维度 | A2A3（arch22/910B） | A5（arch35/950 regbase/SIMT） |
|---|---|---|
| atomic 落点 | L0C→GM AtomicAdd（cube 直出 atomic）或 Vector DataCopyPad+SetAtomicAdd | cGlobal 原子累加 / Vector ScatterAdd<isSparse> 模板特化 / SIMT asc_atomic_add |
| inplace 加机制 | cube 写 yRefGm（核私有）→ DataCopyPad SetAtomicAdd scatter 回 yGm（gmm_add）/ per-row atomic 写 yGm[outRow*n]（finalize_routing）/ cube4 MmadInnerWithSync<atomicAdd=true>（sparse_flash） | entry 三 TPipe：Pre 预清 workspace → cube+vec → Post cast fp32→bf16 |
| workspace 预清 | 由 host 保证或显式 InitOutput | Pre 阶段 InitOutput<float>(...,0) + SyncAll 保证 atomic 起点=0（pre_regbase.h:157-163）；core0 清零后 DataCacheCleanAndInvalid flush 再 SyncAll（ffn_wb sort arch35.h:396-408） |
| 多核同步 | SetFlag/WaitFlag<MTE2_MTE3> 夹 scatter | CrossCoreSetFlag/WaitFlag + SyncAll 阶段闸；moe_teardown 用 SyncAll<true> + 全核 polling Window status（无 AIC 故无 AC-016 coreIdx 坑） |
| 跨 rank scatter | （mc2 不在 A2A3 主路径） | engram Hccl WriteWithNotifyNbi + busy-poll ReadLocalCounter + WriteRemoteCounter 反压（非 SetAtomicAdd） |
| 性能 | high-collision atomic 串行瓶颈 | cGlobal 直接写避开 GM atomic 串行，优于 A2A3 |

### 算子间差异

- **grouped_matmul_add inplace-add**：先写核私有 yRefGm 再 DataCopyPad atomic 回 yGm，两跳（核私有 GM + atomic 回原）。比 attention 的 cube 直出 atomic 多一次 GM 写，但避免 yRefGm 与 y 撞布局。
- **grouped_matmul_finalize_routing**：不写核私有 yRefGm，VectorAtomicProcess 直接 per-row DataCopyPad atomic 到 yGm[tokenRanksGm.GetValue()*n]（.h:388-396）。row_index 由 tokenRanksGm 驱动，是动态 scatter，比 gmm_add 的静态 outOffset 更灵活；deterministic 退路写 mmQuantOutGm contribution（second finalize）。
- **sparse_flash_mla_grad A2A3**：cube4 直接 MmadInnerWithSync<atomicAdd=true>，L0C→GM 一跳，最彻底。仅 ori 分支开 atomic，cmp 分支因布局无同 dk 行撞故关。
- **dense_lightning_kl_loss_grad**：dK 直接 atomic 累积（cube_block.h:250 / vector_block.h:477），aclnn 文档显式声明"无需 scatter-add"——最简形态。
- **dense_lightning grad_kl_loss deter**：唯一为确定性牺牲 atomic 顺序的形态——per-AIC 私有 GM 槽（dKeyIndexDeterGmFloat）+ 二阶段 DeterAddKIndexGrad 按 aicIdx 顺序 atomic；loss 用核内 scalar deterLossAcc_+=（无跨核 atomic）。
- **sparse_lightning**：Vector2ScatterAdd 是纯 Vector 路径（mm5 结果已在 GM），SetAtomicAdd scope 精确夹 scatter 循环（:800-863），不跨无关 DataCopy；并叠加"相邻 topK 配对搬运合并"省一半 GM→UB 指令。
- **engram_fetch_grad**：bitmap 去重把 O(numRecv*segLen) 降到 O(numRecv+d*hiddenBytes)；跨 rank scatter 走 Hccl RDMA 不走 GM atomic（与 attention/gmm 不同体系）。
- **moe_teardown**：用 Gather Mask + Sum prefix-sum 替代原子操作算前缀和，Duplicate maskArray=0x0101010101010101 一指令广播 int32 到 8 datablock 是指令压缩巧技。
- **sparse_tensor_dense_mat_mul**：唯一"atomic 兼换精度"形态——B16 走 fp32 workspace + 末段 Cast，B32 直写 y。dtype 驱动选 fp32 workspace 与否。
- **ffn_worker_batching**：atomic 加的是 int32 计数而非 fp partial；32B 粒度 atomic 必须整块清零（CNT_BLK_ELEM=8）否则脏字节累加进计数区。
- **quant_gmm MIX**：在 inplace-add 上叠加 V→C→V 反量化，cube 出 fp32 partial 后 Vector 按列乘 scale（perchannel 覆盖 T-C），是本技巧与量化折叠（X-quant）的复合。

本质区别在于 atomic 在哪条流水落点（cube L0C 直出 vs Vector DataCopyPad vs SIMT asc_atomic vs Hccl RDMA）与预清零责任在 host 还是 kernel Pre 阶段。

## 收益

- **workspace 节省**：省完整 float contrib[M,N] workspace（M=N=4096 即 64MB 量级）。
- **pass 节省**：省一次 GM 写回 + 读回 finalize pass。
- **加速**：AC-033 实测退回 contrib+finalize 的惩罚 4.5x~24x（即 inplace atomic 比之快 4.5x~24x）。
- **指令压缩**：moe_teardown Duplicate maskArray=0x0101010101010101 一指令广播 int32 到 8 datablock（:373-378），省 workCoreNum 次 SetValue；sparse_lightning 相邻 topK kv gather 合并成一条 2-block DataCopyPad（省一半 GM→UB 指令）。
- **精度收益**：sparse_tensor B16 fp32 workspace 累加保 half 累加精度（避免每步舍入丢 ULP）。
- **scope 收益**：sparse_lightning Vector2ScatterAdd 的 SetAtomicAdd scope 精确夹循环，避免长 atomic scope 阻塞无关 DataCopy。

## 负优化条件

- **high-collision atomic 串行化**：同一 (m,n) 多核并发命中时延迟线性涨。此时不退回 contrib，应调 tileN/AIV 分工（AC-033）。
- **强开确定性退回 contrib+finalize**：非确定性诉求下强开 deterministic，duration 与 workspace 大幅涨（AC-033：不要把 second finalize pass 当主性能路径）。finalize_routing deterministicFlag=1 分支即此路径（.h:380-386）。
- **sparse_tensor B32 强加 fp32 workspace**：dtype 本身够精度且 atomic 原生支持，强行加 fp32 workspace + Cast 是纯负优化（多一次 pass + workspace，零精度收益），故 B32 直写 y（b32.h:51-53）。
- **engram 全 unique 加 bitmap**：numRecv 全 unique（d==numRecv）时 bitmap 多扫一遍无收益（仅多 O(segLen/8) 位图操作）；segLen 极小时 MarkBitmap 仍扫 numRecv 浪费。
- **V→C→V 改全 Vector dequant（quant_gmm MIX）**：不融 cube 直接全 Vector 反量化会劣化；裁剪 AIV collective queue 参与数（AC-016）直接 300s timeout。
- **LLM 大 shape 固定 256 tile**：baseM/baseN=256 硬编码无扫参，大 shape tile 循环过多（AC-022）。
- **省略 prologue 初始化**：ffn_wb core0 清零漏 DataCacheCleanAndInvalid flush（A2 sort_multi_core.h:382-385 漏此步是 bug），其他核 atomic-add 读到未清零脏基（arch35 sort arch35.h:396-408 补）。

## debug 失效模式

- **AC-035 atomic_scatter_add_datacopypad**：漏 `InitOutput` 预清零 → atomic 累加到脏值（sparse_flash_mla_grad dk 路径典型 / sparse_tensor_sparse `init+SyncAll` 解耦 b16.h:85-93 b32.h:103-111 是正向）；`SetAtomicAdd` 后忘 `SetAtomicNone` → atomic scope 跨越无关 DataCopy 阻塞；blockLen 当逻辑元素数误用。规避：Pre 阶段强制 InitOutput+SyncAll（A5）/ host 保清零（A2A3）；SetAtomicAdd/SetAtomicNone 严格夹写回区间；必测 high-collision + offset-collision（普通 no-collision 过不代表对）。dense_lightning grad_kl_loss mm3 用 atomicFlag=(n1IndexId!=0) 控制 GM 初始清零不累加（service_cube.h:828-829）是正向范式。
- **AC-005 gm_forward_fence_sparse_attention**：省略 prologue 初始化与 scatter-add 之间 sync → GM→UB→GM 连续搬运首拍错位（sparse_lightning CopyInKv/ProcessVector2 GATHER 路径）。规避：scatter-add 前必须有 CrossCoreWaitFlag/SyncAll fence。
- **AC-016 mixed_aic_aiv_coreidx_crosscore_hang**（quant_gmm MIX / finalize_routing MIX 1C2V）：valid-only AIV consumer patch / 仅 subValidM>0 的 AIV acquire/release / 仅 AIV0 InitFreeSlots → 300s timeout / cross-core barrier mismatch。规避：1C2V 全 AIV 集体队列规则，不裁剪 AIV 参与数。注：moe_teardown / engram_fetch_grad 是纯 AIV，GetBlockIdx() 直接当 aivId_，无 1C2V coreIdx 坑。
- **AC-008 datacopypad_blocklen_byte_alignment**：DataCopyPad blockLen 非 32B 对齐（tail N 块 curSingleN*4 非 32B 倍数）→ yGm 末列丢字节。规避：字节粒度 DataCopyExtParams（finalize_routing .h:389 blockLen=curVecBaseN*sizeof(float)；sparse_tensor b16.h:175）。
- **AC-012 multi_task_pipeline_drain**（grouped_matmul_add）：末次写回后未加 PipeBarrier<PIPE_ALL>，且同核多 group 复用 queIn 单槽 → MTE3 未排空即被覆写。
- **AC-034 fp32_epilogue_multiply_order_relative_error**：fp32 epilogue 乘法顺序相对误差（sparse_flash_mla_grad / dense_lightning KL Loss epilogue Σ 顺序）。
- **AC-037 scalar_setvalue_cross_pipeline_sync**（moe_teardown）：SetValue/GetValue 跨 MTE2/MTE3/V 交接 status/scale/count 缺 S_*/MTE2_S 同步 → stale data/慢一拍/首轮失败二轮通过。规避：SyncFunc<HardEvent::MTE2_V/S_V/V_S/MTE3_S> 显式配对（arch35.h:404-411），不靠 PipeBarrier<PIPE_ALL> 兜底。
- **AC-049 ub_duplicate_mte2_writerace**（engram_fetch_grad 变体）：MarkBitmap 的 Duplicate(bitmap) 在 PIPE_V，DataCopyPad(entryUb) 在 PIPE_MTE2，写不同 UB(bitmapBuf_ vs indicesBuf_) 故无同 UB race；若误把 bitmap 与 entry 复用同一 TBuf 会触发 AC-049。
- **AC-038 fetch_eventid_inner_loop_wrap**（engram_fetch_grad）：ppEvtMte2ToMte3_/ppEvtMte3ToMte2_ 在 Init 一次 FetchEventID 后内层 while 循环只用 bufIdx%2 轮转，频次高但 id 不跨语义复用。
- **跨 rank counter 配对失效**（engram_fetch_grad，非 AC-0xx 标号但实测高频）：kernel 运行阶段卡死无输出/被 watchdog kill → 先查 sender 漏 WriteWithNotifyNbi 的 remoteCounterAddr 或 receiver 漏 WriteRemoteCounter 反压致 sender 永远 poll 到 NUM_SLOTS 上限（arch35.h:476-569）→ 再查 rankId/channelsPerRank/hcommHandle 配置 → 最后查 commBuffer window offset（tokenDataOffset/slotOffset 错致写越界或读错槽）。TimeoutCheck GetSystemCycle/1000 超 5s ascendc_assert（:159-164）。
- **32B 粒度 atomic 脏字节累加**（ffn_worker_batching CopyOutValidCount）：DataCopy(rsvdCntGm,outLocal,CNT_BLK_ELEM=8) 把 8 个 int32 一起 atomic-add，若 outLocal 仅 [0] 写计数其余脏则脏字节累加进计数区 → actual_token_num 偶发变负/减半（高频非确定）。修法：outLocal 先 Duplicate<int32>(0,8) 整块清零再 SetValue[0] + V_S_S_MTE3 逐级同步（sort arch35.h:356-361）。同根因：UB AllocTensor 脏数据复用（长 batch 连跑残留）→ VBSCopyIn 整块 Duplicate 预置 sentinel 再 DataCopyPad 覆盖。

## 硬件约束

- **atomic 真值**：AscendC_platform/*.ini 无 atomic 专用字段——atomic-add 是架构级能力（A2A3 arch22 / A5 arch35 均支持 L0C→GM SetAtomicAdd<T>、Vector DataCopyPad atomic、SIMT asc_atomic_add），约束在 dtype 支持（float/int；half 不直接累加）与 scope 配对，不在 ini 数值。
- **UB（scatter-add 缓冲）**：sparse_lightning scatterAddUbSize = 16KB（vector.h:228/246 / common.h），按 dSizeQueryIndex 切 kSplitSize；MTE3_MTE2 ping-pong 双缓冲（eventIdScatterAdd/eventIdScatterAddPong）。engram bitmapBuf_/indicesBuf_/gradSumBuf_ 各自独立 TBuf 物理隔离（InitBuffer 各自独立）。moe_teardown sumCoreBuf_=aivNum*UB_ALIGN（950 aivNum=16 即 512B）。
- **核数（collision 上界）**：gmm blockDimM/blockDimN 由 MnBlockIdxCompute（grouped_matmul_add.cpp:180-203）映射；blockDimM>5 错峰时同 (m,n) 多核命中是 atomic 串行主因。finalize_routing collision 由 tokenRanksGm 多 token 映同 expert 决定。
- **L1 预算（cube tile）**：gmm BEST_L1_PARTA=128KB / BEST_L1_PARTB=256KB（tiling:29-30），CalL1Tiling 按此二分 depthA1，决定单核 cube partial 大小进而影响 atomic 频率。
- **MIX 核比**：quant_gmm T-C 走 MIX_AIC_1_2（1 cube : 2 vector），collective queue 须全 AIV 参与（AC-016 硬约束）。finalize_routing MIX 同此。
- **workspace 物理布局**：sparse_tensor workspace 按 y 的 [m,p] 行主序整体分配（m*p*sizeof(float)），各核按 FormerCoreElemNum 偏移访问自己的段，init 与 output 用同一偏移（b16.h:81/176）——按物理核数 usedCoreNum 而非 totalBlocks（AC-001）。engram segUniqueEntryGM_/segCountGM_ 按 aivId_*stride 偏移，host tilingData.aivNum 与 kernel totalBlocks_ 必须同源（host tiling.cpp:585-587 vs kernel arch35.h:373）。
- **核间同步模式**：涉及核间原子累加必设 SetScheduleMode(1)（sparse_tensor tiling_arch35.cpp:319），漏设致 SyncAll 不生效→init/atomic 竞争或 compute/output 阶段乱序。
