# AscendC Error Pattern Index

本索引是 AscendC bug knowledge 的唯一路由入口。它只保存 error pattern cluster、signals 和候选 AC pattern，不保存完整修复正文。

读取规则：

1. 先由 `failure-classifier.md` 锁定 `failure_class / subtype`，并给出可选 `operator_topology_hint`。
2. 再由所选 strategy 用当前 signals 和已 refine 的 topology 选择最匹配的 cluster。
3. 从 cluster 中挑选候选 AC pattern；默认最多读取 5 个正文，记录原因后最多 8 个。
4. 若 pattern 不适用，必须在 `knowledge_usage.rejected_patterns` 或 `debug_state.json.iterations[].knowledge_read_summary` 中写明原因。
5. 禁止为了找灵感扫描整个 `knowledge/patterns/ascendc/`。

## compile_build / api_or_contract

Signals:

- AscendC API 不存在或不可用。
- 910B2 / arch220 上 `Erf`、`Tanh` 等高层 API 编译失败。
- dtype 扩展、pybind dispatch、custom symbol 链不完整。
- 一个源文件含多个 MIX `__global__` entry；generated host func_key 与 AIC/AIV metadata key 不一致，出现部分 entry 启动或 107000/507000。

Candidate patterns:

- **AC-020** `knowledge/patterns/ascendc/gelu_erf_tanh_manual_approx_910b2.md`
  - 状态：候选
  - 场景：910B2/arch220 上 Cube+Vector fused kernel 需要 GELU，但内置 `Erf/Tanh` API 不可用或编译失败。
- **AC-003** `knowledge/patterns/ascendc/dtype_extension_bf16.md`
  - 状态：候选
  - 场景：新增 bf16 等 dtype 后，float16 通过但 bf16 分支 assertion/import/dispatch 失败。
- **AC-045** `knowledge/patterns/ascendc/mix_multi_entry_function_key_metadata_mismatch.md`
  - 状态：候选
  - 场景：同一 source translation unit 声明多个 dtype-specific MIX global entry，host key 为 0/1/2 但 metadata section 都是 key 0，造成部分 AIC-only 输出或 launcher 失败。
- **AC-051** `knowledge/patterns/ascendc/direct_custom_pod_tiling_gm_copy.md`
  - 状态：候选
  - 场景：低阶 direct custom kernel 由 Host 直接传入固定 POD tiling，但当前 include 链没有 `CopyTiling`、也不适用注册式 `GET_TILING_DATA` 时，需要显式收敛 GM→栈标量元数据复制合同。

## execution / timeout_hang / crosscore_collective

Signals:

- TIMEOUT、507014、accuracy 长时间无输出。
- MIX AIC/AIV、`KERNEL_TYPE_MIX_AIC_1_2`。
- V2C/C2V flag 配对、workspace/flag slot 错位、非工作 AIV lane 未参与 collective。
- direction/slot flag 被双向复用，或全局 AIV identity 未映射为本组 lane 0/1。
- 所有 MIX role 进入 hard `SyncAll`，但 active AIC group 数超过目标实际可同时驻留的 Cube core 数。
- 尝试 IB fallback；目标 arch2201 AIC 侧 `IBSet/IBWait` 实际不发信号。
- generated high-level-Matmul MIX wrapper 的 system/user workspace prefix 分配或偏移不完整。

Candidate patterns:

- **AC-016** `knowledge/patterns/ascendc/mixed_aic_aiv_coreidx_crosscore_hang.md`
  - 状态：候选
  - 场景：MIX AIC/AIV 管线中 CrossCore flag 等待不匹配、business core id 错、collective lane 参与不完整、direction/slot 复用，或误选目标架构不支持的同步后端。导入 `MatmulCrossCoreSync` 符号不能单独证明 flag 冲突。
- **AC-019** `knowledge/patterns/ascendc/vcv_1c2v_tile_split_dynamic_quant.md`
  - 状态：已采纳
  - 场景：V->C->V 动态量化 matmul 从 1C1V 切到 1C2V 后，需要 lane 分工、数据复用和双 AIV V2C/C2V 配对。
- **AC-024** `knowledge/patterns/ascendc/cvcv_pertoken_quant_1c2v_correctness.md`
  - 状态：已采纳
  - 场景：C->V->C->V 多阶段 1C2V 管线中，CrossCoreSetFlag 前需要排空，避免非确定撕裂读或 hang。

## execution / timeout_hang / incore_sync_eventid

Signals:

- `SetFlag` / `WaitFlag` / `AllocEventID` / `FetchEventID` 密集。
- WAIT on UNSET、HardEvent 类型不一致、函数 entry/exit flag 状态不闭合。
- 长 inner loop 中持续 FetchEventID，或同一 event id 在多种语义下复用。

Candidate patterns:

- **AC-038** `knowledge/patterns/ascendc/fetch_eventid_inner_loop_wrap.md`
  - 状态：候选
  - 场景：核内同步在内层循环中持续获取 event id 或复用状态不闭合，导致 WAIT on UNSET、状态残留或后续 task hang。
- **AC-046** `knowledge/patterns/ascendc/direct_mmad_fractal_layout_l1_reuse.md`
  - 状态：已采纳
  - 场景：direct MMAD 已改为每 K panel 立即消费，但 host 深 prefetch/queue window 仍按全部 K blocks 分配，导致只有 persistent 多 task 且 depth>2 时 hang。

## execution / runtime_error / memory_access

Signals:

- illegal read/write、out of bounds、misaligned access、multi-core overwrite。
- mssanitizer ERROR/WARNING、dirty data、未初始化 workspace/output GM、NaN 注入后失败。
- AI Core Error 同时伴随 GM/UB/L1 offset、blockLen、core ownership 可疑。

Candidate patterns:

- **AC-039** `knowledge/patterns/ascendc/runtime_memory_mssanitizer_signatures.md`
  - 状态：候选
  - 场景：运行时错误或 memcheck 类输出指向非法读写、越界、misaligned、多核覆盖或未初始化内存。
- **AC-047** `knowledge/patterns/ascendc/vector_cast_ring_row_pitch_alignment.md`
  - 状态：候选
  - 场景：16-bit C→V ring 逐行 Cast 中 row 0 正常、后续行触发 VEC UB unaligned，需要把逻辑有效宽度与目标验证过的物理 UB row pitch 分离。

## execution / runtime_error / crash_coredump

Signals:

- coredump、`.dumpi`、`err_pc`、`pc_start`、`error_device`、plog/atrace。
- 运行时快速崩溃但没有数值 mismatch 指标。
- 需要从 dumpi 指令地址回溯到源码变量和边界条件。

Candidate patterns:

- **AC-040** `knowledge/patterns/ascendc/coredump_errpc_dumpi_source_mapping.md`
  - 状态：候选
  - 场景：已有 coredump/dumpi/err_pc 证据，需要定位崩溃指令并回到源码 offset、dtype 或 bounds 根因。

## precision / scalar_contract_alias

Signals:

- stage 保存 caller-local tiling aggregate 的 pointer/reference。
- 逻辑 extent 稳定塌缩为另一个 tiling 字段值，例如 tileCount 或 active core count。
- Vector API、TBuf 容量、raw tiling 载入或 Cube 算法大改后失败签名精确不变。

Candidate patterns:

- **AC-048** `knowledge/patterns/ascendc/device_stage_tiling_snapshot_lifetime.md`
  - 状态：候选
  - 场景：device stage 跨方法保存 caller-local tiling 指针后字段读取别名；通过字段映射探针确认后改为 by-value snapshot。

## precision / data_copy_alignment

Signals:

- tail rows missing、validRows 非 8/16/32 倍数。
- sub-32B 行读写、偶奇行异常、scale/y int8 尾部未刷新。
- DataCopy/DataCopyPad blockLen 单位或 32B datablock padding 可疑。

Candidate patterns:

- **AC-008** `knowledge/patterns/ascendc/datacopypad_blocklen_byte_alignment.md`
  - 状态：已采纳
  - 场景：写回 per-row scale 或量化 y 时，`blockLen` 按 32B 整数除截断，导致尾部不足 32B 的行未刷新。
- **AC-026** `knowledge/patterns/ascendc/int8_sub32b_datacopypad_ub_row_padding.md`
  - 状态：已采纳
  - 场景：int8 或 sub-32B 行 GM->UB DataCopyPad 后每行落到 32B datablock，bulk Cast 按紧凑布局读取导致偶奇行错位。
- **AC-036** `knowledge/patterns/ascendc/datacopy_transport_contract_units.md`
  - 状态：候选
  - 场景：`DataCopy` / `DataCopyPad` / `Fixpipe` 参数单位、stride 位置依赖、uint16 上限，或 valid extent 与 aligned physical pitch 混用；包括 CO1 M-tail 的 Fixpipe `srcStride=AlignUp(validM,16)`。

## precision / pipeline_stale_read

Signals:

- 生产端 dump 正确、消费端 dump 旧值/全 0/慢一拍。
- `GM -> UB -> GM` 转发、TBuf GM->UB 后立即 Vector 消费。
- 多 task 连续执行后稀疏 mismatch 或同一 `.so` 多次运行结果跳变。
- direct MMAD 外层 K 循环复用单份 A1/B1；相同输入多次调用结果不同或首轮为零。

Candidate patterns:

- **AC-005** `knowledge/patterns/ascendc/gm_forward_fence_sparse_attention.md`
  - 状态：候选
  - 场景：连续搬运前后存在数据依赖，缺少 MTE/FIX fence 导致首拍全 0、旧值或慢一拍。
- **AC-012** `knowledge/patterns/ascendc/multi_task_pipeline_drain.md`
  - 状态：候选
  - 场景：MTE3 异步写 GM 尚未读完源 UB/TBuf 时，同 core 下一 task 或 Vector 下一轮复用并覆盖该 buffer；task 边界用 drain，内层循环用 MTE3_V reverse dependency 保护 ownership。
- **AC-017** `knowledge/patterns/ascendc/vcv_workspace_datacopy_handoff.md`
  - 状态：候选
  - 场景：V->C->V 共享 A/B/scale/partial workspace，host dump 看似正确但 Cube partial 或 dequant 输出消费 stale 数据。
- **AC-028** `knowledge/patterns/ascendc/gm_to_ub_tbuf_mte2_v_event.md`
  - 状态：候选
  - 场景：Vector kernel 直接 `TBuf` GM->UB 读取 scale/bias/yRef 后马上 `Mul/Add/Cast`，需要 `HardEvent::MTE2_V`。
- **AC-024** `knowledge/patterns/ascendc/cvcv_pertoken_quant_1c2v_correctness.md`
  - 状态：已采纳
  - 场景：多阶段 C->V->C->V 中，CrossCoreSetFlag 前未排空导致消费者读取尚未全局可见的数据。
- **AC-037** `knowledge/patterns/ascendc/scalar_setvalue_cross_pipeline_sync.md`
  - 状态：候选
  - 场景：Scalar `SetValue/GetValue` 参与 UB/GM handoff，缺少 `S_MTE3`、`S_V` 或 `MTE2_S` 同步导致 stale read。
- **AC-046** `knowledge/patterns/ascendc/direct_mmad_fractal_layout_l1_reuse.md`
  - 状态：已采纳
  - 场景：直接 ND2NZ→LoadData→Mmad 路径中，A/B macro-fractal 解释、固定 A1/B1 tail panel 初始化、单 buffer reverse dependency、CO1 顺序累计、Fixpipe segment 复用，或 immediate panel ownership 与 host prefetch window 不一致，导致 tail 脏读、507015/L0C conflict、随机错误、重复调用不稳定或 persistent task hang。
- **AC-049** `knowledge/patterns/ascendc/vector_preclear_mte2_same_ub_race.md`
  - 状态：候选
  - 场景：同一 VECIN UB 先被 PIPE_V `Duplicate` 预清零、再被 MTE2 `DataCopyPad` 覆写，只有 PIPE_V barrier，导致多 task 稀疏零值或随机 corruption；pad 已覆盖无效区时优先移除冗余 writer。

## precision / cube_tiling_fractal_contract

Signals:

- INT8 Cube N/K 非 32 对齐失败。
- 多 K tile、tail-K、N<K、小 N 非方阵时 partial 或 reduction 错。
- `LoadNdGmToNzL1` / `LoadNzL1ToZnL0B` / `Mmad` stride、C0 fractal、baseM/N/K 可疑。

Candidate patterns:

- **AC-021** `knowledge/patterns/ascendc/int8_cube_n_c0_alignment.md`
  - 状态：候选
  - 场景：INT8 Cube matmul 中 N/K 非 32 对齐 case 精度失败，尤其 N=16、N=48 等 tail N。
- **AC-023** `knowledge/patterns/ascendc/int8_cube_b_l1_l0b_stride_contract.md`
  - 状态：候选
  - 场景：B 侧 L1 NZ 到 L0B 的 `colC0Stride` 被误设为 `baseN`，应匹配当前 `kLen`。
- **AC-043** `knowledge/patterns/ascendc/int8_cube_n_static_baseN_load_tail_in_vector.md`
  - 状态：候选
  - 场景：INT8 Cube N tail 或 `N < baseN` 时，把 `validN` 传进 L0B/Mmad 导致只填部分 N-fractal；Cube 主路径用静态 `baseN`，validN 只在 Vector epilogue/writeback 处理。
- **AC-025** `knowledge/patterns/ascendc/half_zn_b_load_channelsize_k_reduction_truncation.md`
  - 状态：已采纳
  - 场景：half/bf16 matmul 中 reduction K > free N 时只累加每个 K tile 的前 16 行。
- **AC-046** `knowledge/patterns/ascendc/direct_mmad_fractal_layout_l1_reuse.md`
  - 状态：已采纳
  - 场景：direct MMAD 中 A1 `[K1,M1,M0,K0]` 与 L0A `[M1,K1,M0,K0]` 需要证据化映射；B 不应凭猜测转置；`dValue` 尾 C0 补零不能代替固定 A1/B1 tail panel 的外层 M/N 无效行初始化，必要时先 L1 `Fill` 再搬有效矩形；单 L1 buffer 跨 K tile 复用必须有 `MTE1_MTE2`，同一 CO1 顺序 MMAD 累计必须保留 `PIPE_M`，相邻 segment 共享 CO1 时还必须有 Fixpipe→M 的 `FIX_M` reverse dependency。
- **AC-031** `knowledge/patterns/ascendc/k_padded_65536_a_stride_limit.md`
  - 状态：候选
  - 场景：INT8 Cube `K_padded=65536`，小 K/tail 通过但 M>1 后续行 mismatch 或 `baseM=1` 触发 illegal config。

## precision / dtype_rounding_precision_wall

Signals:

- bf16 case 大面积垃圾值但 fp16 正常。
- int8 +/-1 systematic 偏差、rounding 边界不一致。
- mismatch=0 但 MARE/max_rel FAIL，near-zero reference 放大。
- reference 使用 fp32 操作数，kernel 只能存 fp16/bf16。

Candidate patterns:

- **AC-011** `knowledge/patterns/ascendc/cast_bf16_roundmode.md`
  - 状态：候选
  - 场景：`Cast` 从 `float` 转 `bfloat16_t` 使用 `CAST_NONE`，bf16 输出垃圾值。
- **AC-015** `knowledge/patterns/ascendc/vector_div_npu_semantic_matching.md`
  - 状态：候选
  - 场景：per-token quantization 中需要用 Vector `Div` 匹配 torch NPU reference 的 reciprocal approximation。
- **AC-027** `knowledge/patterns/ascendc/fp16x2_double_fp16_matmul_precision.md`
  - 状态：已采纳
  - 场景：fp16/bf16 精度墙导致 MARE 过高，需要 fp16x2 / double-fp16 逼近 fp32。
- **AC-034** `knowledge/patterns/ascendc/fp32_epilogue_multiply_order_relative_error.md`
  - 状态：候选
  - 场景：fused epilogue 中 FP32 因子乘法顺序不同，导致 near-zero max_rel FAIL。
- **AC-044** `knowledge/patterns/ascendc/int8_dynamic_quant_fp32_preround_half_bridge.md`
  - 状态：候选
  - 场景：动态 int8 量化只能走 `float -> half -> int8` bridge 时，约 1% off-by-1 导致 bit-exact ratio 未达标；先在 fp32 中 `CAST_RINT` 到整数再过 half bridge。
- **AC-050** `knowledge/patterns/ascendc/fp16_small_groupnorm_dtype_materialization.md`
  - 状态：候选
  - 场景：FP16 融合 GroupNorm 仅在极小 group（尤其 `groupSize=2`）失败，上游一个 ULP 被近零方差放大，需要按证据恢复 golden 可观察 tensor 的原 dtype 物化边界并保留独立统计语义。
- **AC-052** `knowledge/patterns/ascendc/low_precision_large_n_reduction_reference_overflow.md`
  - 状态：候选
  - 场景：低精度（尤其 fp16）配大 N 归约（cross_entropy / logsumexp / softmax 的 mean/sum）时，归约中间和超过 dtype max（fp16=65504）→ golden 参考溢出 Inf/NaN → 阶段三 `INVALID_REFERENCE`（kernel 无错）。治本改 case dtype（bf16/fp32）或降 N，非 kernel bug；合法门已加返回值有限性检查在阶段零拦截。

## precision / logical_boundary_tail_padding

Signals:

- basic PASS 但 general/all tail 或 group case FAIL。
- padding 行/列写回污染下一个 logical block。
- TND/paged/attention 变长序列、validRows/validCols/tailValid/qBlockValidRows 可疑。

Candidate patterns:

- **AC-004** `knowledge/patterns/ascendc/tail_block_causal_mask.md`
  - 状态：候选
  - 场景：Flash/Causal Attention 中 seq_len 非对齐，`S/P` workspace tail block stride 错位。
- **AC-006** `knowledge/patterns/ascendc/gqa_group_head_writeback.md`
  - 状态：候选
  - 场景：GQA 按 kv_group 分任务时，padding 出来的 head 行写回污染下一个 group。
- **AC-007** `knowledge/patterns/ascendc/tnd_valid_row_clamping.md`
  - 状态：候选
  - 场景：TND 变长序列中 q_len 非 BLOCK_M 对齐时输出被下一个 batch 污染。
- **AC-010** `knowledge/patterns/ascendc/paged_kv_tile_size.md`
  - 状态：候选
  - 场景：Paged Attention KV tile size 应为 `min(blockSize, BLOCK_N)`，否则 paged tail 读写错位。

## precision / ub_layout_buffer_corruption

Signals:

- 大面积 mismatch、相邻 buffer 污染、Duplicate/Fill 后数据异常。
- TBuf/VECCALC 多 buffer、UB 物理布局、32B 对齐可疑。

Candidate patterns:

- **AC-009** `knowledge/patterns/ascendc/ub_duplicate_alignment.md`
  - 状态：已采纳
  - 场景：向量填充操作目标地址未按 32B 对齐，或不是从对齐基地址操作。
- **AC-013** `knowledge/patterns/ascendc/tbuf_veccalc_buffer_corruption.md`
  - 状态：候选
  - 场景：`TBuf<VECCALC>` 分配多个 buffer 后，某 buffer 的向量操作覆盖相邻 buffer。

## precision / wrapper_pybind_stream

Signals:

- pybind 创建 NPU temporary 后立即 launch。
- run_accuracy 首轮失败，direct ext 或第二次调用通过。
- dtype dispatch 或 wrapper 边界预处理可疑。

Candidate patterns:

- **AC-030** `knowledge/patterns/ascendc/pybind_preprocess_stream_sync.md`
  - 状态：候选
  - 场景：padded/transpose/float 临时 NPU tensor 与 custom launch 缺少 stream dependency。
- **AC-029** `knowledge/patterns/ascendc/bias_fp32_preconvert_c2v_epilogue.md`
  - 状态：候选
  - 场景：C2V BF16 bias epilogue 中 no-bias 通过但 bias mismatch 或首轮 wrapper 调用失败。
- **AC-003** `knowledge/patterns/ascendc/dtype_extension_bf16.md`
  - 状态：候选
  - 场景：新增 dtype 支持时 pybind11 分发或独立 cpp 缺失。

## validation / device_selection_drift

Signals:

- 手写 debug 或 direct Python 调用 PASS，但官方脚本 FAIL。
- 官方脚本默认 `ASCEND_RT_VISIBLE_DEVICES=3`，手写诊断未设置设备。
- 同一 debug case 在 device 0/1/2/3 上结果不同，或只在某个 device 复现随机大误差。

Candidate patterns:

- **AC-042** `knowledge/patterns/ascendc/device_visible_validation_drift.md`
  - 状态：候选
  - 场景：验证结果随 `ASCEND_RT_VISIBLE_DEVICES` 或设备编号变化时，先固定设备复现并记录设备矩阵，再进入 kernel debug。

## precision / atomic_or_dynamic_scatter

Signals:

- 多 token/core 写同一输出 row。
- `rowIndex + offset` 动态 scatter-add。
- collision case 丢更新，普通 DataCopyPad 覆盖累加结果。

Candidate patterns:

- **AC-035** `knowledge/patterns/ascendc/atomic_scatter_add_datacopypad.md`
  - 状态：候选
  - 场景：多个 token/core 动态写同一 GM row，需要 `SetAtomicAdd/DataCopyPad/SetAtomicNone` 作用域和 collision stress。
- **AC-033** `knowledge/patterns/ascendc/ops_guided_finalize_routing_atomic_scatter.md`
  - 状态：已采纳
  - 场景：Grouped Matmul / MoE finalize-routing 中使用 OPS-like AIV prologue + AIC matmul + AIV atomic scatter-add。

## design_reference / flash_attention_pipeline

Signals:

- 需要理解 Flash Attention / PageAttention pipeline skeleton。
- 不是具体 failure pattern，而是设计参考。

Candidate patterns:

- **REF-FA** `knowledge/patterns/ascendc/flash_attention_pipeline_ascendc.md`
  - 状态：参考
  - 场景：Flash Attention 类流水结构理解与设计参考；正常 debug 不作为首选 bug pattern。
- **AC-001** `knowledge/patterns/ascendc/workspace_per_core_allocation.md`
  - 状态：候选
  - 场景：Flash Attention workspace/ring buffer 必须按物理核数分配，避免跨核覆盖。

## performance / correctness_pass_perf_fail

Signals:

- correctness 已通过，仅 duration-only / profiler performance gate FAIL。
- 小 M 大 N、LLM 大 shape、layout materialize、标量 GM 路径、tile 粒度可疑。

Candidate patterns:

- **AC-014** `knowledge/patterns/ascendc/split_n_rowwise_reduce_quant.md`
  - 状态：候选
  - 场景：小 M 大 N / 多 group case 只按 M 分核导致性能差，且 Vector 后处理依赖 row-wise 全行统计量。
- **AC-041** `knowledge/patterns/ascendc/profiler_trace_mtime_measurement_integrity.md`
  - 状态：已采纳
  - 场景：性能门或 targeted slow-case 结果与 raw op_summary / binary constants 矛盾，怀疑 stale profiler trace 或旧 `.so`。
- **AC-018** `knowledge/patterns/ascendc/dynamic_pergroup_b_quant_scalar_perf.md`
  - 状态：已采纳
  - 场景：动态 per-group B scale/quant 使用大量标量 GM GetValue，accuracy 通过但 duration-only 性能门失败。
- **AC-019** `knowledge/patterns/ascendc/vcv_1c2v_tile_split_dynamic_quant.md`
  - 状态：已采纳
  - 场景：V->C->V 动态量化 matmul 的 1C2V 性能结构，同时有 timeout 回归风险。
- **AC-022** `knowledge/patterns/ascendc/grouped_matmul_llm_tile_retune.md`
  - 状态：候选
  - 场景：Grouped Matmul / MoE 大 shape 因 baseM/baseN/baseK 太小导致 tile loop 和固定开销过高。
- **AC-032** `knowledge/patterns/ascendc/matmul_transpose_permy_view_perf.md`
  - 状态：已采纳
  - 场景：Batch/Quant Matmul 前后 permute 被 materialize，应用 Matmul transpose flag 和 output view 避免物理转置。
- **AC-033** `knowledge/patterns/ascendc/ops_guided_finalize_routing_atomic_scatter.md`
  - 状态：已采纳
  - 场景：MoE/finalize-routing 性能风险高时，采用 fused epilogue atomic scatter-add 结构。
