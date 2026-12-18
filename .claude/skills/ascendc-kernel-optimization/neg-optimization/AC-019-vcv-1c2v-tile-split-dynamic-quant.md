# vcv_1c2v_tile_split_dynamic_quant（AC-019）

> 1C2V（`KERNEL_TYPE_MIX_AIC_1_2`）下做 per-token 动态量化归约切分的两类高发负优化：① 只改入口宏不做完整双 lane 分工，AIV 段静默挂起 / flag 计数不匹配；② per-token absmax 跨 AIV partial split，没设计跨核 reduction 协议。pattern 来源：debug-onboarding pattern 库（已采纳，命中 6 算子 / 有效修复 1 / 误用 1）。

## pattern 本质（什么失效、为什么——硬件/算法根因）

1C2V（1 AIC + 2 AIV）的 Cube+Vector 融合算子在 1C1V 已 22/22 精度 PASS 后，为榨小 M / Vector 占比高 case 的 duration-only 性能，常切到 `KERNEL_TYPE_MIX_AIC_1_2`。但 1C2V 不是「入口宏从 `MIX_AIC_1_1` 改成 `MIX_AIC_1_2`」一行改动，它要求**两个 AIV 的计算分工、workspace 生命周期、V2C/C2V flag 协议同时重构**。

根因有三层：

- **跨核握手协议层（硬件）**：AIC 等 V2C 时按 lane 数等 flag——AIC 必须**同时**收到两个 AIV 的 `CrossCoreSetFlag<0x2, PIPE_MTE3>(V2C_SIGNAL_ID)` 才进入 Cube compute。即使 AIV1 仅复用 B/S2/Bq 不做真实量化，也必须**为每个 Cube compute 参与 V2C**；漏参与即 AIC 永等，表现为 basic validation kernel 阶段长时间不返回（TIMEOUT，AC-016 类）。
- **workspace ownership 层**：`Aq/S1/Bq/S2/partial/out` 的 segment offset 必须按 lane 划分；两个 AIV 共享同一 workspace slot 时，下一 K group 覆盖前一组 dequant 仍在读的数据，生命周期间不一致即撕裂读。
- **归约切分层（算法）**：per-token absmax `S[n]=max(abs(B[k_group,n]))` / `scale[m]=max(abs(A[m,:]))` 是**跨 reduction 维的归一化**。若把 reduction 维（K）切到两个 AIV 各算 partial，则两 lane 各持 partial max，最终还需 `S[n]=max(S_part0[n],S_part1[n])` 跨 AIV reduction——这要额外 workspace + 同步协议，**不能靠简单 flag 微改完成**。相反，elementwise 段（cast / dequant / output）只按 M row 切，两 lane 写不重叠段，无需互相归约。

为什么 1C1V 22/22 PASS 仍可能踩：1C1V 单 lane 吃完所有 Vector 工作，握手协议退化为 AIC↔单 AIV 的成对 flag，天然不存在「漏 lane 参与」与「跨 AIV partial reduction」问题。切到 1C2V 后协议维度上升，旧 1C1V 的 flag 数量、workspace 划分、归约切分全部失效，编译照过、运行静默挂或精度撕裂。

## 跨算子命中点（表：算子|类|命中分支 file:line|失效模式）

| 算子 | 类 | 命中分支 | 失效模式 |
|---|---|---|---|
| grouped_matmul_swiglu_quant_v2 | gmm | arch35 MX/pertoken 全量化路径（V→C→V 一轮多次跨核交接）；scheduler=`GroupedMatmulAswtWithTailSplitScheduler`，kernel=`KernelGmmSwiGluMixOnlineDynamic`/`KernelGmmSwiGluPertokenQuant`；当前用 BlockEpilogue 封装，未手写双 lane 分工 | 预防性命中：若放开 1C2V 手写双 lane，per-token absmax 不可跨 AIV partial split（冗余算同 scale / 缺跨核 max reduction 协议）；elementwise 段（SwiGLU / output）须按 M row 切 |
| kv_quant_sparse_flash_attention | attention | Cube 做 bmm1 + bmm2 两段，V0/V1/V2 三段 Vector（C→V→C→V 多轮跨核交接） | 预防性命中：多轮跨核交接下若切 1C2V，须逐轮核双 lane flag 配对 + absmax 不跨 AIV partial split；与 AC-024 双 matmul 串联同构 |
| dual_level_quant_batch_matmul | nn-matmul（二级量化 mxfp4 GEMM，CV-fusion 1C2V） | `op_kernel/arch35/dual_level_quant_batch_matmul_vec_compute.h:129-136`（`CalcRealMSizeForVec`，subBlockIdx==0 取 `min(mUbSize,totalM)`、==1 取 `totalM-mUbSize`）；`:338-355`（`CopyUbToGm`，vec0/vec1 按 `mOutSize` 分治，vec1 `realML0Size<mUbSize` 时 `:341/:350` return） | 正向范式命中：本算子非动态量化（level0/level1 scale 预计算传入），但 1C2V 双 lane 分工同源。风险：`realML0Size<128` 尾块时 vec1 提前 return（`:341/:350`），**仍须参与 V2C flag**，否则 AIC 等不到双 lane。dequant/output 按非重叠 M 行分治符合 AC-019 正向范式 |
| rotate_quant | nn-matmul（rotation matmul + dynamic quant fusion；A2A3=per-token symmetric int4/int8，A5=MX per-group fp4/fp8+e8m0） | `op_kernel/rotate_quant.h:255`（`CrossCoreSetFlag<SYNC_MODE,PIPE_FIX>(SYNC_C2V_0)` 前 `:232` `mm_.End()` + `:253` `CubeProcessRows`）；`:389`（`CrossCoreSetFlag<SYNC_MODE,PIPE_MTE3>(SYNC_V2C_0)` 前有 `:346` `DataCopyPad`） | AC-019/AC-024 同源：生产者（cube Fixpipe / vec DataCopyPad）写 GM 后若直接 `CrossCoreSetFlag` 不排空 → ~30% 非确定撕裂读（同 .so 重跑结果跳变）。负优化：假设同 C++ 语句顺序自然约束 V→flag，不加 `PipeBarrier<PIPE_ALL>()` |
| transpose_quant_batch_mat_mul | nn-matmul（量化 BMM：FP8/MXFP8/HIFP8 quantized batched matmul with transpose-axes） | `op_kernel/arch35/transpose_quant_batch_mat_mul_asw_kernel_advanced.h:309-347`（`DequantCompute` 按 M row 切 2 AIV）；`:311-312`（`halfSingleM=CeilDiv(singleCoreM,2)`，subBlockIdx==1 取 `singleCoreM-halfSingleM`）；`:450-451`（`perTokenScale` 在 V 端 `DataCopy<...,LoadDist::DIST_BRC_B32>` 按单行广播） | 正向范式命中：当前实现正确（按 M 切、perTokenScale 单行广播不跨 AIV 归约）。风险：若改 1C2V 把 K 归约切到两 AIV 各算 partial max 即撕裂读 / 精度错。规避：dequant 按 M rows 切不重叠，perTokenScale 不可跨 AIV partial split |
| qkv_rms_norm_rope_cache_with_k_scale | posembedding（QKV-RMSNorm-RoPE-Quant-Cache fused，PagedAttention KV-Cache update for LLM inference） | `op_kernel/arch35/qkv_rms_norm_rope_cache_with_k_scale_controller.h:88`（`cubeHalfTokenSize=tile.cubeTokenSize/QKV_K_SCALE_MIX_AIV_PER_AIC`）；`:101`（`aivTokenSize`：aiv0 取 `cubeHalfTokenSize`、aiv1 取 `tokenSize-cubeHalfTokenSize`）；`op_kernel/arch35/..._vec.h:86-89` 与 `:121-123`（`aivTokenSize==0` 早退防半 token 越界）；`op_host/op_tiling/arch35/qkv_rms_norm_rope_cache_with_k_scale_base_tiling.cpp:48`（`TOKEN_TILE_PER_AIV_CAP=4`）、`:553`（`initialTokenTilePerAiv=min(resourceTokenTilePerAiv, TOKEN_TILE_PER_AIV_CAP)`） | 正向范式命中：本算子即 V→C→V 动态量化（rotation 是 GEMM，Q/K 后 DynamicQuant 到 FP8）。1C2V 切分点 `cubeHalfTokenSize` 两 AIV 各处理半 token，AIC 拼回完整 `cubeTokenSize` 做 rotation GEMM。tokenTile 搜索 cap=4 per AIV 即此协议设计的一部分 |

> 命中点说明：本仓 6 条命中里，3 条为**预防性 / 正向范式命中**（`grouped_matmul_swiglu_quant_v2` / `kv_quant_sparse_flash_attention` / `dual_level_quant_batch_matmul` / `transpose_quant_batch_mat_mul` / `qkv_rms_norm_rope_cache_with_k_scale` 因具备 V→C→V / C→V→C→V 多轮跨核交接 + per-token 动态量化结构，列入回归风险点，放开 1C2V 手写双 lane 时须主动按本 pattern 核）；`rotate_quant` 是已暴露的 AC-019/AC-024 同源 barrier 缺失风险。本 pattern 唯一有效修复与唯一误用均发生在仓外归档 `quant_batch_matmul_v4_gb_dynamic_pergroup`（见证据来源）。

## 判据/信号（怎么识别——错误码/现象/精度特征）

失效现象（核心信号，按两类失效分）：

1. **flag 计数不匹配 / 漏 lane 参与**：
   - build PASS，`${VALIDATE_basic}` 在 kernel 阶段**长时间不返回**（TIMEOUT），不是 nan/inf，是 AIC 等不到双 lane V2C 或某 AIV 未进入对应 wait/set。
   - 同 .so 重跑结果跳变（如 `evaluate_ascendc.sh` 0/2 → 1/2 → 2/2）——这是**生产者 GM 写对消费者尚未全局可见时消费者已被唤醒**的撕裂读，强化判据是**每个 CrossCoreSetFlag 前必须有 `PipeBarrier<PIPE_ALL>()`** 排空（AC-024 强化项；`rotate_quant.h:389` V2C 前的 `DataCopyPad` 即此风险点）。
   - 尾块提前 return 仍漏 V2C：如 `dual_level_quant_batch_matmul_vec_compute.h:341/:350` 在 `realML0Size<128` 尾块 vec1 return，若不同步 V2C，AIC 等不到双 lane。
   - TIMEOUT 上下文按 AC-016 + `ascendc-timeout-watchdog` 记录并回退。

2. **跨 AIV partial split 归约**：
   - 编译过、不挂、但精度错——两 lane 各算 partial max 没合并，scale 错；表现为 per-token 量化 scale 偏大（用 partial 而非全局 absmax），输出整体偏小 / clip 到 0 的比例异常。
   - 与「全错」不同：matmul 数学正确，错在量化 scale 的归约域。
   - `transpose_quant_batch_mat_mul` 的 `perTokenScale` 走 `LoadDist::DIST_BRC_B32` 单行广播（`asw_kernel_advanced.h:450`）即正向规避——若误改成跨 AIV 各算 partial 即踩本判据。

误用信号（修复反推错误）：

- 误把 1C2V 简化为「A/B lane 分工」（AIV0 做 A quant、AIV1 做 B quant）后，仍共享单 C2V 消费协议和单 output path，没定义 dequant 分治和复用时的 per-compute V2C 参与 → 不是完整 1C2V tile 分治，basic 挂住。

排除信号（不是本 pattern）：

- 只在 `validRows*sizeof(dtype)` 非 32B 对齐的写回点失败 → AC-008（blockLen 字节对齐）。
- kernel hang / 等 flag 超时且无 per-token 归约语义 → AC-016（coreIdx/SubBlockNum + crosscore flag 配对）。
- 多 task 边界稀疏 mismatch（无 1C2V 切分） → AC-012（MTE3_V 反向依赖）。
- 双 matmul 串联中间量 cast 误放 cube / 同核 Fixpipe 回读 → AC-024（C→V→C→V 数据流）。

## 规避（怎么写 kernel 不踩——正向建议）

可切原则（按风险从低到高）：

1. **dequant/output 按 M rows 切**——两 AIV 写不同 output row 区域，永不重叠；不可让两 AIV 都写完整 output。正向范式：`transpose_quant_batch_mat_mul asw_kernel_advanced.h:311-312`（`halfSingleM=CeilDiv(singleCoreM,2)` 按 subBlockIdx 切 M）、`dual_level_quant_batch_matmul vec_compute.h:129-136`（`CalcRealMSizeForVec` 同切法）、`qkv_rms_norm_rope_cache_with_k_scale controller.h:88/101`（token 维同理切 `cubeHalfTokenSize`）。
   ```
   int32_t splitM = (validM + 1) / 2;
   int32_t rowBegin = (subBlockIdx_ == 0) ? 0 : splitM;
   int32_t rowEnd   = (subBlockIdx_ == 0) ? splitM : validM;
   ```
2. **A quant / B quant 按独立数据依赖切**——A scale 依赖 M row（可按 M row 再切或单 lane）；B scale 依赖 `(K group, N tile)` 不依赖 M（可单 lane 化或 stage 化复用）。
3. **B quant 按 N columns 切**——`S2[n]=max(abs(B[k_group,n]))/127` 不跨 N，每 N segment 独立。
4. **perTokenScale 走单行广播**——`DataCopy<...,LoadDist::DIST_BRC_B32>(reg, perTokenScale+mIdx)`（`transpose_quant_batch_mat_mul asw_kernel_advanced.h:450`），单 lane 不跨 AIV 归约。

不可切（红线）：

1. **per-token absmax 归约不可跨 AIV partial split**——除非另设跨 AIV max reduction 协议（额外 workspace + 同步）。两 lane 各自冗余读全量算同一 scale 是安全做法（牺牲算力换正确）。
2. **不可只改入口宏**——1C2V 至少明确：① 两 AIV 的 `GetSubBlockIdx()` 分工；② `Aq/S1/Bq/S2/partial/out` segment offset；③ AIC 等两 lane 完成（生产或复用确认）后才消费；④ AIC 写 partial 后两 AIV 按自己 segment 消费；⑤ 每 task / 每 K group / 每 M tile 的 V2C/C2V flag 数量严格配对；⑥ 共享 workspace slot 时防下一 K group 覆盖前组 dequant 仍在读的数据。

握手与同步硬约束：

1. `coreIdx_ = GetBlockIdx() / AscendC::GetSubBlockNum()`，否则 AIC/AIV 用不同 workspace/flag slot。
2. `subBlockIdx_==0` 负责 A/S1/Aq；`subBlockIdx_==1` 负责 B/S2/Bq。
3. **每个 `CrossCoreSetFlag` 前必须 `PipeBarrier<PIPE_ALL>()` 排空**——生产者写 GM 后 GM 写对消费者全局可见前唤醒消费者即 ~30% 非确定撕裂读（AC-024 强化根因；`rotate_quant.h:255` Cube→V、`:389` V→Cube 两处 SetFlag 均需核）。
4. loop 组织为 `N tile → M group → K group → M tile`，使 B/S2/Bq 在一组 M tile 内复用；AIV1 即使复用 B/S2/Bq、不做真实 B quant，**也必须为每个 M tile 的 Cube compute 参与 V2C**——尾块（如 `dual_level_quant_batch_matmul vec_compute.h:341/:350`、`qkv_rms_norm_rope_cache_with_k_scale vec.h:88/122` 的 `aivTokenSize==0` / `realML0Size<mUbSize` 早退路径）尤其要确认 return 前是否补了对应 lane 的 flag，否则 AIC 永等。
5. `vecBuf1_/vecBuf2_` 等 Vector UB buffer 按 `max(baseN, baseK)` 配置，避免 BASE_N/BASE_K 调整后隐式越界。

落地顺序（强约束，不可跳）：

1. 先 archive 1C1V 正确版本。
2. 新建 1C2V 分支先修 `coreIdx_/subBlockIdx_` 与双 lane flag 协议，不急着调 tile。
3. 先让 dequant/output 按 M rows 分治，确认两 AIV 都能消费 C2V 并正常返回。
4. 再把 A/B quant 放不同 lane 或按 M/N segment 切。
5. 若 B/S2 不依赖 M，loop 改 N tile + M group 复用 B/S2/Bq；复用时 AIV1 仍每 M tile 参与 V2C。
6. 每步跑 basic accuracy → all accuracy → performance gate。
7. 任一阶段 TIMEOUT，按 AC-016 + `ascendc-timeout-watchdog` 记录并回退上一稳定版。
8. **验证确定性必须 stress（同 case 跑 50×）**，禁止信单次 PASS——撕裂读表现为同 .so 重跑结果跳变。

Guardrail：

- 不把 B/A scale 移到 Python/torch 侧预处理。
- 不让两 AIV 都写完整 output。
- 不让两 AIV 用同一 flag 表示不同含义。
- 不在 K reduction 上做 partial split（除非已设计跨 AIV max reduction）。
- 未确认 basic 可返回前不进入 full/gate。
- 不把探索用大 shape 的性能门覆盖原始 shape 稳定归档，二者分开命名保存。

## 关联优化技巧（与哪些 techniques/ 技巧相关，互引）

- **techniques/X02-cube-vector-crosscore-handshake**（CV 融合跨核握手）—— 1C2V 双 lane flag 协议的正向技巧，本 pattern 是其负向边界。
- **techniques/X10-deterministic-path-isolation-per-core-private-slot-two-stage-reduction**（确定性路径 / 跨核两段归约）—— 若必须在 per-token absmax 上做跨 AIV reduction，按此技巧的两段式设计，不可简单 partial split。
- **techniques/X21-multi-slot-task-level-pingpong-runinfos-rolling**（多 slot / task 级 pingpong）—— workspace ownership 冲突的结构性规避（多 slot 物理隔离优于事后补 flag）。
- **techniques/X25-splitk-splitn-splitg-fill-cores**（splitK/N/G）—— 切分维度的选择，per-token 归约维不可切的判据同源。

debug pattern 关联：

- **AC-016**（`mixed_aic_aiv_coreidx_crosscore_hang`）—— 1C2V 收敛后若出 TIMEOUT / hang，转此查 `coreIdx_` / `SubBlockNum` / flag 配对 / workspace offset。本 pattern 的「漏 lane 参与 V2C」是 AC-016 的子集。
- **AC-024**（`cvcv_pertoken_quant_1c2v_correctness`）—— 双 matmul 串联 + per-token 动态量化的正确性落地链，强化了「每个 CrossCoreSetFlag 前 `PipeBarrier<PIPE_ALL>`」这一根因，与本 pattern 互为正反；C→V→C→V 算子（`rotate_quant` / `kv_quant_sparse_flash_attention`）必同查。
- **AC-012**（`multi_task_pipeline_drain`）—— MTE3_V 反向依赖；本 pattern 的 GM 撕裂读在多 task 边界易与 AC-012 混淆，先按 stress 复现率分流。
- **AC-008**（`datacopypad_blocklen_byte_alignment`）—— 写回点非 32B 对齐的稀疏失败，与本 pattern 的 flag 挂起 / 撕裂读区分。

证据来源：

- debug pattern 原文：`ascendc-debug-onboarding/build/knowledge/patterns/ascendc/vcv_1c2v_tile_split_dynamic_quant.md`
- 仓外有效修复 + 误用归档：`history_tasks/quant_batch_matmul_v4_gb_dynamic_pergroup`（2026-06-04，1C2V 稳定归档，22 shape duration-only gate PASS，19/22 >0.9x，最差 0.86x，平均 1.51x）；参考实现 `kernel/quant_batch_matmul_v4_init.h:110`（`PipeBarrier<PIPE_ALL>()` 紧接 `CrossCoreSetFlag<0x2,PIPE_MTE3>`）、`kernel/quant_batch_matmul_v4_dequant.h`、`kernel/quant_batch_matmul_v4_vector_quant.h`
- 同任务早期负例：简单 1C2V A/B lane 分工缺完整 C2V/dequant 分治与复用握手，basic validation 挂住，作 TIMEOUT guardrail 保留
- skill 约束升级：`grouped_matmul_swiglu_quant_a8w8_tiling0`（2026-06-15）要求 GMM/SwiGLU/A8W8 融合任务默认保留 1C2V 与 CUBE+VECTOR，不允许核长期空闲或用标量/向量路径替代 matmul
- 本仓跨算子 manifestations 真机 file:line trace：
  - `dual_level_quant_batch_matmul`：`op_kernel/arch35/dual_level_quant_batch_matmul_vec_compute.h:129-136`（`CalcRealMSizeForVec`）、`:326-355`（`CopyUbToGm` vec0/vec1 mOutSize 分治 + `:341/:350` 尾块 return）
  - `rotate_quant`：`op_kernel/rotate_quant.h:232`（`mm_.End()`）、`:255`（`CrossCoreSetFlag<...,PIPE_FIX>(SYNC_C2V_0)`）、`:346`（`DataCopyPad` 写回）、`:389`（`CrossCoreSetFlag<...,PIPE_MTE3>(SYNC_V2C_0)`）
  - `transpose_quant_batch_mat_mul`：`op_kernel/arch35/transpose_quant_batch_mat_mul_asw_kernel_advanced.h:309-347`（`DequantCompute`）、`:311-312`（`halfSingleM` 按 subBlockIdx 切 M）、`:450-451`（`perTokenScale` `LoadDist::DIST_BRC_B32` 单行广播）
  - `qkv_rms_norm_rope_cache_with_k_scale`：`op_kernel/arch35/qkv_rms_norm_rope_cache_with_k_scale_controller.h:87-88`（`cubeTokenSize`/`cubeHalfTokenSize`）、`:101`（`aivTokenSize` 按 aivLocalId 切）、`op_kernel/arch35/..._vec.h:86-89` 与 `:121-123`（`aivTokenSize==0` 早退）、`op_host/op_tiling/arch35/qkv_rms_norm_rope_cache_with_k_scale_base_tiling.cpp:48`（`TOKEN_TILE_PER_AIV_CAP=4`）、`:553`（搜索 cap 应用）
- 本仓预防性命中：`gmm/neg-optimization.md:195-205` AC-019 节、`gmm/neg-optimization.md:275` 跨 pattern 复核清单第 10 项
