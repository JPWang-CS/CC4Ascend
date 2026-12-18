# multi_task_pipeline_drain（AC-012）

> MTE3 异步写回期间复用 UB/TBuf 需要反向依赖（MTE3_V）。多 task / 多 loop UB 复用边界的高发负优化，单 task / 大 shape 常不触发，多 task / 多 group / 多 pingpong 边界出稀疏 mismatch。

## pattern 本质（什么失效、为什么——硬件/算法根因）

MTE3（UB→GM 搬运单元）的写回是异步流水操作。发起一次 `DataCopy` / `DataCopyPad`（UB→GM）只建立 Vector/Scalar→MTE3 的生产者可见性，**不证明 MTE3 已读完源 UB**。当 `Process()` 返回或下一轮 Vector 计算复用该块 UB/TBuf 时，MTE3 仍可能在读旧值，捕获的是被覆写后的新值。

根因是本地 buffer ownership 的**反向依赖缺失**，不是跨核 flag 配对错误：

- `V_MTE3` 方向只覆盖「Vector 写好结果、MTE3 何时可以读」的正向合同。
- 复用点真正需要的是 `MTE3_V` 反向合同——「MTE3 已读完源 buffer、Vector 才能改写」。
- 多 task 边界若用 `SetFlag/WaitFlag<MTE2_MTE3>` 拼凑，覆盖的是 MTE2→MTE3 方向，**仍不覆盖 MTE3→Vector**，故不修复。

已验证两类触发边界：

1. 同核连续处理多 task（`tasksPerCore > 1`），`Process()` 返回后下一 task 复用 UB/TQue 单槽。
2. 同一 Vector 内层循环逐行/逐 tile 写 compact scalar workspace，下一迭代复用保存归约标量的 TBuf（partial max/sum）。

## 跨算子命中点

attention / gmm / mhc 类（多 task UB 复用与归约循环 TBuf 复用）：

| 算子 | 类 | 命中分支 | 失效模式 |
| --- | --- | --- | --- |
| grouped_matmul | gmm | `grouped_matmul_quant_mixcore.h` quantMixCore / A8W4 FakeQuantPreProcess 逐行/tile 写 compact workspace 后下迭代复用 TBuf | 内层循环变体：多 group/group_list 长时复现，compact partial 标量错位 |
| grouped_matmul_add | gmm | `grouped_matmul_add.cpp:347-365`（MmCompute DataCopyPad+SetAtomicAdd+SetAtomicNone scatter-add 回 `yGm[outOffset]`）；`queIn` 单槽 :312 复用 `tensorIn` | 同核多 group 边界：`SetFlag/WaitFlag<MTE2_MTE3>`(:357-358) 覆盖 MTE2→MTE3，未见 MTE3→Vector 反向依赖；多 group 出现稀疏 mismatch 应按本 pattern 复查 |
| attention-common（共享 FIA/FA/PFA/MLA tiling+kernel） | attention | CV1:2 多 task / multi-loop UB 复用；`fia_block_vec_nonquant` ProcessVec1SingleBuf 内层 mSplit loop、FD combine 复用 softmaxMax/Sum Ub | 多 task UB 复用变体 |
| flash_attention_score_grad | attention | AIV Pre/Post 路径写回 dq/dk/dv 后复用 UB buffer | 多 task(shape)/小 shape 不复现；末尾加 `PipeBarrier<PIPE_ALL>` 修复 |
| incre_flash_attention | attention | allvec / split_Bbn2s2（C+V 分支，多核/多 task） | 多 task UB 复用变体 |
| kv_quant_sparse_flash_attention | attention | arch35 ProcessVec0 多 task UB 复用；`kvDequantOutQue` DeQue 后复用 | 多 task UB 复用变体 |
| lightning_indexer | attention | MTE3 异步写回后复用 UB/TBuf（多 task 边界） | 缺 MTE3_V 反向依赖 |
| quant_lightning_indexer | attention | Vec1 arch22 ProcessVec1 循环 `SetFlag<V_MTE3>/WaitFlag<V_MTE3>`(:696)；Vec1 arch35 多 pingpong 写 vec1ResGm/scoreGm `V_MTE3/MTE3_V` 成对(:411-412/:422) | 本算子已遵守正反向合同（成对使用），列为正向范例 |
| quant_sparse_flash_mla | attention | ProcessSparseKv/ProcessNotSparseKv 内 UB→GM（`v0ResGm` workspace）后 pingpong 复用；`csa_block_vector.h:571` `stage0InBuf/stage0OutBuf` `pingPongV0^=1`；`mte3ToVV0Id/vToMte3V0Id` 配对 | 误用表现：单 task 正常，多 task/multi-pingpong 稀疏 mismatch 0.26%~0.70%；`WaitFlag<MTE3_V>(mte3ToVV0Id[pingPongV0])(:561)` 配对正确；不得用 `PIPE_ALL` 凑 |
| sparse_lightning_indexer_grad_kl_loss | attention | deterministic 分支 ProcessDeter / ProcessDeterVector2 + 末尾 SyncAll | 多 task 边界 |
| stem_oam_prep_varlen_q | attention | multi-task loop（`tasksPerCore` 可>1），UB/TQue 跨 task 复用 | 多 task UB 复用变体 |
| mhc_post_backward | mhc | arch22.h channel 内层循环 flag slot 0/1/2 三档管理时序：CopyOut 前 `SetFlag<V_MTE3>(2)+WaitFlag`(:378-379)；CopyIn 前 `SetFlag<V_MTE2>+WaitFlag`(:193-194)；循环内 MTE3_V 反向依赖(:202-203/:213-214/:237-238/:298-299/:324-325/:378-379)；grad_h_post/grad_h_res 末尾 CopyOut(:380-381) | 多 task 边界若 `dHLPost/dHLRes` 累加器或驻留 buffer 被 MTE3 未读完覆写 → 稀疏 mismatch；当前链路闭合（V_MTE3 flag slot 2 与循环内 0/1 不冲突）；反例：把末尾 V_MTE3 flag slot 改成与循环内复用档冲突会丢依赖 |

mc2 类（集合通信+计算融合，跨 task / 跨 E 块 / 跨 token 循环 UB 复用）：

| 算子 | 类 | 命中分支 | 失效模式 |
| --- | --- | --- | --- |
| allto_all_all_gather_batch_mat_mul | mc2 | `transposeTmp/xTmp` 单 TBuf 复用(h:237)；while 循环 `DataCopyPad(transposeTmp,GM)`→`SetFlag(MTE2_MTE3)`→`DataCopyPad(GM,transposeTmp)` 复用同 buffer(h:870-873)；i>1 时 `SetFlag(MTE3_MTE2)` 建立反向依赖(h:865-869) | 跨 task（TPipe Reset 重切）边界若 MTE3 未排空，下一 task InitTpipe 覆盖 buffer；多 E 块/多 tile case 稀疏不规则 mismatch；i==1 首轮无反向依赖但 buffer 未被先写故安全 |
| attention_to_ffn | mc2 | `SendTokenToFFN` 循环(h:530) 每 token 复用 `xOutQueue_/statusTensor_` 等 UB 写对端 window(MTE3)；Process(h:636) SendTokenToFFN 后插 `PipeBarrier<PIPE_ALL>+SyncAll<true>` 排空 | 负优化风险：把 `SyncAll<true>` 改成 `SyncAll<false>` 或移除 → 多 token 间 MTE3 未读完 UB 被覆写 → 稀疏 mismatch；本算子已遵守多 task 边界排空规范（正向范例） |
| batch_mat_mul_reduce_scatter_allto_all | MC2 | Shard0 `ReshapeAfterBmm/AddTranspose` 内层循环 DataCopyPad 写 GM 后复用 `bmmOutTmp/rsOutTmp`(shard_zero.h:735-738,880-893)；Shard1 AddTranspose 多行 Add 复用 `transposeOutTmp`；显式 `SetFlag/WaitFlag MTE2_MTE3/MTE3_MTE2`(shard_zero.h:731-737)/`MTE3_MTE2+MTE2_V+V_MTE3`(shard_zero.h:818-875) | 负优化风险：误加宽泛 `PIPE_ALL` 或自拼 `V_MTE3/MTE3_V` 可能让 corruption 更严重；改 buffer ownership 必须先做 producer/consumer 边界定位 |
| engraph_fetch_wait | mc2 | 本算子无 MTE3 写回、无 UB 复用竞争（drain-only，`hcommBuf_` 只 Init 一次不被覆写）→ 不触发 | wait 端伪 hang 实际根因在 fetch 端：fetch 端 relay buffer（`TILE_BYTES*RELAY_BUFFER_NUM`）+ workspace 写回，生产/消费链解耦不彻底在 wait 端表现为 drain 永不返回；按 AC-012 在 fetch 端 Process 末尾补 `PipeBarrier` |
| moe_distribute_combine_v2 | MC2 | A3 MTE token 循环每轮复用 `tokenBuf_/rowTmpFloatBuf_/sumFloatBuf_`(v2.h:1340-1342)；MTE3 回写 GM(v2.h:1400-1401) 异步，下一 token 须等 V_MTE3 完成才能复用 buf；A2 flag-pong `WaitFlag<MTE3_MTE2>` 同理（等 window 写完才能读） | 误把 V_MTE3 SyncFunc 当冗余删除 → 多 token case 稀疏 mismatch（buffer 被覆盖） |

nn-matmul / omni-matmul 类（splitK / workspace GM 中转 / AIC-AIV 任务流水）：

| 算子 | 类 | 命中分支 | 失效模式 |
| --- | --- | --- | --- |
| dual_level_quant_batch_matmul | nn-matmul | `cFp32Ub` 双 slot（`cFp32BufId`）复用，`vec_compute.h:374-383` `SetMte3ToV/WaitMte3ToV` 按 `cFp32BufId` 配对；Init 预 `SetFlag`（cube_compute.h:122-129 for `DOUBLE_BUFFER_NUM` 预置 `MTE1_MTE2/M_MTE1` flag）是 ping-pong 启动惯例；EndSync:281-288 `WaitFlag` drain | 多 tile 切 C 边界若 ping-pong slot 在 MTE3 完成前回绕 → 稀疏 mismatch；Init 预置 flag 是 ping-pong 启动合同，drain 时必须 EndSync 全部 WaitFlag |
| mat_mul_v3 | nn-matmul | MIX_AIC_1_2 多核切 K：AIC 与 AIV 任务流水必须在结尾 drain，否则尾核 partial sum 丢失；`deterministic_splitk_kernel.h:434-456` pingpong 双 event 防 drain 不全 | 尾核 partial sum 丢失 → deterministic 与非 deterministic 结果不一致；多 task/AIC-AIV 跨核任务边界 |
| weight_quant_batch_matmul_v2 | nn-matmul | CUSTOM 分支 weight 反量化产物写 workspace GM 后 AIC 复用；AIV post-process 写 y 后下一 task 复用 UB | 多 task（`tasksPerCore>1`）时 Process() 末尾须 `PipeBarrier<PIPE_ALL>()` 或 `PIPE_MTE3`；负优化：单 task 测通就上线 → 多 task 稀疏 mismatch 0.26%~0.70% |
| ai_infra_matmul | omni-matmul | `NeedSolveFixBound` ALIGNOUT/UNALIGNOUT 分支：C 先写 workspace 再 `DataCopyPad` 回 GM，多 tile 复用 workspace UB 需 drain；CvpBase 分支 AIV/Cube 共享 workspace slot 同理 | 多 tile 边界 workspace UB 复用缺 drain → 稀疏 mismatch |

> 命中点标注说明：表中 file:line 取自各算子 manifestation 给出的源码锚点。gmm / attention-common 等只给函数名/分支名的，意味着该分支命中本 pattern 但具体行需在源码内定位（Process 函数末尾、内层归约循环边界、pingpong 切换点）。

## 判据/信号（怎么识别——错误码/现象/精度特征）

精度特征（强信号）：

- 单 task / 小 shape / 单 pingpong 全 PASS；多 task（`tasksPerCore > 1`）、多 group、多 pingpong 出现**稀疏 mismatch**。
- mismatch 比例低、分布不规则（典型 `0.26% ~ 0.70%`），不集中在 tail 行/tail 列/单一 blockLen 对齐边界。
- compact partial 场景：同一 tile 的 max/sum 来自**不同的后续行**；前几次循环正确，后续值按流水延迟错位——same-seed partial probe 可见 tile 5~7 max/sum 错位。
- 生产端 Vector dump 正确，但 MTE3 写入 GM 时捕获的是 buffer 被下一迭代覆盖后的值。

按算子类的特异性信号：

- attention / gmm / mhc：多 task UB 复用边界，mismatch 集中在 `tasksPerCore > 1` 的 task 切换处；mhc channel 内层循环的累加器（`dHLPost/dHLRes`）或驻留 buffer 被覆写。
- mc2（A2A3/A3 集合通信+计算融合）：多 E 块 / 多 token / 多 tile case 的稀疏不规则 mismatch；首轮（i==1 / 首 token）通常正确，后续按流水延迟错位；token 循环内 `V_MTE3 SyncFunc` 被误删后多 token case 出 mismatch（`moe_distribute_combine_v2`）；wait 端伪 hang 实际根因在 fetch 端（`engraph_fetch_wait`）——按本 pattern 在 fetch 端 Process 末尾补 drain。
- nn-matmul / omni-matmul：splitK / MIX_AIC_1_2 多核切 K 尾核 partial sum 丢失（`mat_mul_v3`），表现为 deterministic 与非 deterministic 结果不一致；ping-pong workspace UB 双 slot 在 MTE3 完成前回绕（`dual_level_quant_batch_matmul`）；workspace GM 中转（C 先写 workspace 再 DataCopyPad 回 GM）多 tile 边界（`ai_infra_matmul`）。

排除信号（不是本 pattern）：

- 只在 `validRows * sizeof(dtype)` 非 32B 对齐的写回点失败 → AC-008（blockLen 字节对齐）。
- 表现为 kernel hang / 等 flag 超时 → CrossCoreSetFlag / CrossCoreWaitFlag 配对（AC-016 类）。
- 同址 UB 先 `Duplicate`（PIPE_V 预清零）后被 MTE2 `DataCopyPad` 覆写，`PIPE_ALL` 只让 FP16 部分收敛 → AC-049（同址 V→MTE2 writer race），不是末尾 MTE3 未排空。
- GM→UB 后立刻由 Vector 消费（相反搬运方向）→ AC-028（MTE2_V 合同）。
- 多核 partial sum 在 GM workspace 用 `SetAtomicAdd` scatter-add 出现偶发丢失（原子写冲突而非 UB 复用竞争）→ AC-035（atomic scatter-add DataCopyPad 合同）。

误用信号（修复反推错误）：

- 误用宽泛 `PIPE_ALL` 或自行拼接 `V_MTE3/MTE3_V` event 当通用修复 → corruption 反而更严重（gemm_biasadd_hardtanh_mish_groupnorm 反例：显式 V_MTE3/MTE3_V 把最大误差放大到 67.95/57.15）。出现回退必须撤销并重做 producer/consumer 边界定位。
- mc2 类把显式 `SetFlag/WaitFlag<MTE2_MTE3/MTE3_MTE2/MTE3_MTE2/MTE2_V/V_MTE3>` 拆解时漏掉任一向（`batch_mat_mul_reduce_scatter_allto_all` shard_zero.h:731-737/818-875 是 4 向合同）→ 任一 task 切换/ReshapeAfterBmm 边界出错；改 buffer ownership 必须先定位 4 向 producer/consumer 边界。
- attention_to_ffn 类把 `SyncAll<true>` 改成 `SyncAll<false>` 或移除 → 多 token 间对端 window MTE3 写未读完 UB 被覆写。

## 规避（怎么写 kernel 不踩——正向建议）

1. 多 task 边界：Vector 侧 `Process()` 最后一次 GM 写回之后、函数返回之前加 `PipeBarrier<PIPE_ALL>()`。默认推荐 `PIPE_ALL`，避免遗漏同函数尾部其它 pipeline 依赖。
2. 若能严格确认只需等 MTE3，可用更窄的 `PipeBarrier<PIPE_MTE3>()`；非确定时仍用 `PIPE_ALL`。
3. 内层循环边界：相关 MTE3 store 发起后建立 `HardEvent::MTE3_V`，在下一迭代首次复用源 TBuf 前 WaitFlag；同一逻辑值由多次 scalar store 组成时，依赖必须覆盖全部 store。
4. 正反向 flag 配对书写：`vToMte3V0Id` / `mte3ToVV0Id` 成对定义，`pingPongV0 ^= 1` 切换前后 Set/Wait 都点一次。范例：`quant_lightning_indexer` Vec1 arch22 `SetFlag<V_MTE3>/WaitFlag<V_MTE3>`(:696)，arch35 `V_MTE3/MTE3_V` 成对(:411-412/:422)；`quant_sparse_flash_mla` `WaitFlag<MTE3_V>(mte3ToVV0Id[pingPongV0])(:561)`。
5. 用 pingpong / 多 slot TBuf 把生产与消费 buffer 物理隔离，使 slot 在 MTE3 完成前不回绕复用——结构上规避比加 flag 更稳。
6. 修复后重跑触发多行、多 tile、`tasksPerCore > 1` 的 shape，完成全量 correctness，不能只验单 task。
7. producer dump + 同 seed CPU 分块结果先证生产端数学值正确，再比较 workspace scalar 的 row/tile ownership；错位值属于稳定后续行时可区分本竞争与规约公式错误。

按算子类的特异性规避：

- mc2（跨 token / 跨 E 块 / 跨 rank window 写回）：token 循环内每轮 GM 写回或对端 window 写回后，下一 token 复用同一 UB 前，必须保证 `V_MTE3`（A3）或 `WaitFlag<MTE3_MTE2>`（A2 flag-pong，等 window 写完才能读）完成；首轮（i==1 / 首 token）buffer 未被先写故无反向依赖也安全，i>1 起显式建反向依赖（`allto_all_all_gather_batch_mat_mul` h:865-869 范式）。多 task 跨核写对端 window 的场景（`attention_to_ffn`），Process 末尾 `PipeBarrier<PIPE_ALL>+SyncAll<true>` 排空是正向范例；不得把 `SyncAll<true>` 改成 `SyncAll<false>` 或移除。wait 端伪 hang（`engraph_fetch_wait`）的根因在 fetch 端 relay buffer 生命周期，按本 pattern 在 fetch 端 Process 末尾补 drain，而非改 wait 端。
- nn-matmul / omni-matmul（splitK / workspace GM 中转 / ping-pong C slot）：splitK 多核切 K 必须在结尾 drain（`mat_mul_v3` MIX_AIC_1_2，deterministic 用 pingpong 双 event 防尾核 partial sum 丢失）；ping-pong workspace UB 双 slot（`dual_level_quant_batch_matmul` `cFp32BufId`）按 slot 配对 `SetMte3ToV/WaitMte3ToV`，Init 预置 flag 必须在 EndSync 全部 WaitFlag drain；workspace GM 中转（C 先写 workspace 再 `DataCopyPad` 回 GM）多 tile 边界须 drain（`ai_infra_matmul` NeedSolveFixBound）。
- mhc（channel 内层循环多档 flag slot）：用 3 档 flag slot（0/1/2）管理时序时，循环内复用档（0/1）与末尾 V_MTE3 档（2）必须不冲突（`mhc_post_backward` arch22.h:193-214/237-238/378-379 范式）；改 flag slot 编号前先确认档位隔离。

边界识别（何时本 pattern 不触发，避免误改）：

- `tasksPerCore` 恒为 1 且单 task 内循环不复用同一源 buffer → 多 task 变体不触发。
- 循环中每次用不同 buffer slot，且 slot 在 MTE3 完成前不回绕 → 通常不触发。
- wait 端纯 drain-only（如 `engraph_fetch_wait` 的 `hcommBuf_` 只 Init 一次不被覆写）→ 本身不触发，伪 hang 根因在生产端。

## 关联优化技巧（与哪些 techniques/ 技巧相关，互引）

- AC-028 gm_to_ub_tbuf_mte2_v_event：相反搬运方向（GM→UB→Vector）的正向合同。本 pattern 是 UB→GM→复用（MTE3_V 反向），AC-028 是 GM→UB→消费（MTE2_V 正向），二者构成 UB ownership 双向合同，排查时成对考虑。
- AC-049 vector_preclear_mte2_same_ub_race：同址 UB 先 PIPE_V 预清零、后 MTE2 覆写的 writer race。本 pattern 的多 task 末尾 `PIPE_ALL` 修复在 AC-049 场景下只表现为部分收敛，必须改查 V→MTE2 writer race——二者症状相近、根因不同，是最高频误判对。
- AC-008 datacopypad_blocklen_byte_alignment：写回点 `validRows*sizeof(dtype)` 非 32B 对齐的稀疏失败，与本 pattern 的不规则 mismatch 容易混淆，先按对齐判。
- AC-016 mixed_aic_aiv_coreidx_crosscore_hang：跨核 flag 配对问题表现为 hang/超时，与本 pattern 的稀疏精度 mismatch 区分；多 task 边界误拼跨核 flag 不修复本 pattern。
- AC-035 atomic_scatter_add_datacopypad：多核 partial sum 在 GM workspace 用 `SetAtomicAdd+DataCopyPad` scatter-add 的写合同。`grouped_matmul_add.cpp:347-365` 的 atomic scatter-add 路径若出偶发丢失（非 UB 复用竞争）走 AC-035；本 pattern 关注的是同一 scatter-add 的源 UB 被下一 task 覆写。
- AC-017 vcv_workspace_datacopy_handoff：1C2V / VCV 链路通过 GM workspace DataCopyPad 交接 AIC↔AIV。本 pattern 的 workspace GM 中转场景（`weight_quant_batch_matmul_v2` CUSTOM、`ai_infra_matmul` NeedSolveFixBound）若 handoff 边界缺 drain，AC-017 关注交接合同、AC-012 关注复用 UB 的反向依赖，二者在同一算子可同时命中。
- AC-019 vcv_1c2v_tile_split_dynamic_quant：1C2V 动态量化分 tile 流水。`dual_level_quant_batch_matmul` 的 cube↔vector ping-pong C slot 与 AC-019 的 1C2V 分 tile 同源；AC-012 关注 MTE3_V 反向依赖、AC-019 关注 1C2V tile 切分，配套看。
- AC-037 scalar_setvalue_cross_pipeline_sync：跨 pipeline 的 scalar SetScalarValue 同步。本 pattern 的 ping-pong flag event 启动惯例（`dual_level_quant_batch_matmul` Init 预 SetFlag）与 AC-037 的 scalar 跨 pipeline 同属 ping-pong 启动合同。
- attention/gmm/mhc 流水技巧（pipeline.md）：CV1:2 多 task UB 复用、内层归约循环 partial max/sum 的 TBuf 复用、mhc channel 循环多档 flag slot，是本 pattern 的三类高发结构。优化时优先选 pingpong/多 slot 结构规避，而非事后补 flag。
- mc2 流水技巧（HCCL window / token 循环 UB 复用）：跨 rank window MTE3 写回 + 多 token UB 复用是本 pattern 在 mc2 类的高发结构（`attention_to_ffn` / `moe_distribute_combine_v2` / `batch_mat_mul_reduce_scatter_allto_all`），优先用 pingpong window buffer / 多 token UB slot 物理隔离规避。
