# AC-045 mix_multi_entry_function_key_metadata_mismatch（AC-045）

适用阶段：AscendC build / runtime launch debug。pattern 来源：debug-onboarding pattern 库（候选态，命中 2 / 有效修复 2 / 误用 0）。跨算子扫描覆盖 9 算子（gmm / attention / mc2 / moe / nn-matmul / posembedding）。

## pattern 本质（什么失效、为什么——硬件/算法根因）

一个 AscendC source translation unit（单 `.cpp`）内声明多个 dtype-specific 的 `__global__` MIX entry 时，AscendC 编译框架生成的 host stub 为每个 entry 分配不同 `func_key`（host function key），但 AIC/AIV `.ascend.meta` section 没有按 entry 对应区分——所有 metadata section 都挂在同一个 key（如 key 0）。launch 时 host 按 `func_key=0/1/2` 注册/拉起，device 侧 metadata 只认 key 0，导致 **host↔device launch contract 不一致**：

- **硬件侧**：MIX（AIC+AIV）binary 内 Cube 段与 Vector 段各自有 metadata section（`.ascend.meta`），按 `func_key` 索引。host launcher 用 `RegisterAscendBinary=107000` / `LaunchAscendKernel=507000` 拉起对应 key 的 entry；若 key 错位，只有 Cube 段（AIC）被实际启动，Vector 段（AIV）的 epilogue marker 完全不可见，输出退化为 raw Cube 结果。
- **算法侧**：单 cpp 多 global entry 的写法把「dtype/stage 分治」从编译期模板（`if constexpr` / 宏）挪到了「多 device symbol」，但 metadata section 的 key 命名没跟着同步拆——这是工程链缺陷，不是数学/精度问题。
- **为什么 build PASS**：编译器不为 host↔metadata key 一致性做断言；build 全绿，输出稳定，只是 AIV 永不执行。pybind 的 void `_do` wrapper 不传播返回值，更掩盖了 launch 注册失败。

本质：**单 translation unit 内多 device symbol 时，host function-key 与 device AIC/AIV metadata-key 必须一一对应**；错位即部分 MIX component 静默不启动。

## 跨算子命中点（表：算子|类|命中分支 file:line|失效模式）

| 算子 | 类 | 命中分支 file:line | 失效模式 |
|---|---|---|---|
| grouped_matmul_activation_quant | gmm | 单 cpp 单 `__global__` 模板 entry（`op_kernel/grouped_matmul_activation_quant_apt.cpp:30`），由 `<int8_t QUANT_B_TRANS, int8_t QUANT_A_TRANS>` 模板 + `ASCENDC_TPL_SEL` 编译期实例化 NO_TRANS/TRANS 两 TilingKey 实例 | 当前**理论上无此风险**（单 entry）。失效模式为「未来回归」：若在同一 cpp 内为 FP4/新 dtype 加多 global entry，即触发 host func_key 与 AIC/AIV metadata-key 不对齐，AIV epilogue 静默失效 |
| quant_grouped_matmul_inplace_add | gmm | MIX 分支（T-C）单 cpp 单 global 模板 entry；T-C 走 mix、T-T/MX 走 AIC-only，由编译期宏 `V310_QGMM_QUANT_MX` + 模板 `if constexpr` 控制（`op_kernel/quant_grouped_matmul_inplace_add_apt.cpp:18-23` `#if defined(V310_QGMM_QUANT_MX)`、`:42-48` `if constexpr (QUANT_B_TRANS==... )` 分流） | 当前**不涉及多 global entry function-key**。失效模式为「未来回归」：若按 dtype 拆 entry，须守单 entry 或独立 binary+metadata 对齐规则 |
| attention_update | attention（AttentionUpdate / SP 域 logsumexp 合并） | 多 dtype macro `DTYPE_GO` + 单 apt entry 内双 updateType 分流（`op_kernel/attention_update_apt.cpp:24` entry `__global__ attention_update`；`:29` `KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY)`；`:34`→`AttentionUpdateWithoutLse<DTYPE_GO>`；`:38`→`AttentionUpdateWithLse<DTYPE_GO>`） | `DTYPE_GO` 由编译框架按 op_def 输出 dtype 列表 multi-instantiate；单 entry 内按 TilingKey 分流 updateType 符合 AC-045 推荐。失效模式为「未来回归」：若为双 updateType 拆成两个 global entry 须守 launch contract，否则 AIV 段静默不执行 |
| inplace_matmul_all_reduce_add_rms_norm | mc2（matmul-allreduce + add + rmsnorm fusion，MC2 通算融合类） | 单 cpp 单 `__global__` entry（`op_kernel/arch22/inplace_matmul_all_reduce_add_rms_norm.cpp:46`），`:70` `KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2)`，按 `REGISTER_TILING_FOR_TILINGKEY` 多 struct 分发（`:73` key==8‖4104→`QuantMatmulAllReduceAddRmsNormTilingData`；`:76` key>10000→`WeightQuantMatmulAllReduceAddRmsNormTilingData`） | 当前**符合单入口合同**。失效模式为「未来回归」：若拆成多 `__global__` entry（如量化/权重量化各一）须保证 host func_key 与 AIC/AIV metadata 一一对应，否则只 cube raw 生效、AIV epilogue（rmsnorm/add）不生效 |
| moe_init_routing_v2 | moe（MoE routing） | 单 cpp 单 `__global__` entry（`op_kernel/moe_init_routing_v2.cpp:43`），`:48` `KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0)`，按 TilingKey 在 entry 内分发（`:65`-`:266` `TILING_KEY_IS(10001/11001/... )` 多分支） | 当前**符合 AC-045 推荐**（单 entry 内按 tiling 分发）。失效模式为「未来回归」：若误拆多 `__global__` entry，host stub func_key 与 AIC/AIV metadata 不匹配，AIV epilogue（routing scatter）不生效，输出退化为 cube raw |
| quant_batch_matmul_inplace_add（QBMMIA） | nn-matmul（quant matmul + inplace add fusion；A5-only cube basic-API / Blaze-Tensor-API） | 单 cpp 单模板 `__global__` entry（`op_kernel/arch35/quant_batch_matmul_inplace_add.cpp:125` `template<int TPL_ATRANS,int TPL_BTRANS,int TPL_KERNEL_TYPE> __global__ ...`），entry 内 `if constexpr (TPL_KERNEL_TYPE==...)` 多模板分流（`:132/136/140/143/148/151` 等）；CMake `op_kernel/CMakeLists.txt:11-12` 仅 `add_kernel_sources(KERNEL_SRC arch35/quant_batch_matmul_inplace_add.cpp)` 单源 | 当前**规避此 pattern**（单源 + 模板内分流，非多 global entry）。失效模式为「未来回归」：generated host_stub 的 func_key 与 AIC metadata 不对齐→build PASS 但只跑出 cube raw、epilogue（add）不生效、yRef 不变 |
| quant_batch_matmul_v3（QBMM） | nn-matmul（quant batch matmul + dequant epilogue） | A2A3 单模板 `__global__` entry（`op_kernel/quant_batch_matmul_v3.cpp:212` `template<int TRANS,int KERNEL_TEMPLATE_TYPE,int PERTOKEN,int OPTIONATTR> __global__ quant_batch_matmul_v3`），由 macro `INVOKE_QUANT_BATCH_MATMUL_PERTOKEN_ARCH20_IMPL`（`:190`）多模板实例化；CMake `op_kernel/CMakeLists.txt:11/16/23` arch20/arch35 各 `add_kernel_sources` 单源 | 当前**规避此 pattern**（arch35 单 entry 内按 TPL 分发）。失效模式为「未来回归」：qbmm CV 融合 / pertoken / mx 若拆多 entry build，单 cpp 多 global MIX entry 导致 host func_key 与 AIC/AIV metadata 不匹配，输出只剩 cube raw |
| weight_quant_batch_matmul_v2 | nn-matmul（weight-only quantized batched matmul：W8/W4 × 激活 + antiQuant dequant + 可选 quant/bias） | arch35 单 `__global__` entry（`op_kernel/arch35/weight_quant_batch_matmul_v2.cpp:142`），`:154` `KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2)`，entry 内大量 `if constexpr (SUB_ALGORITHM==...)` / `SOC_VERSION_TYPE==...` 分流（`:159/183/195/207/219/237/248/260/272/292/302/312` 等）；A2A3 plain 同构（`op_kernel/weight_quant_batch_matmul_v2.cpp:130/145/150`） | 当前**规避此 pattern**（同一 `__global__` entry 内 `if constexpr` 分流）。失效模式为「未来回归」：若按 dtype 拆多 entry，host stub func_key 必须与 AIC/AIV metadata 一一对应。负优化：用 `KERNEL_TASK_TYPE` 猜 func_key 不等价于 metadata 合同 |
| kv_rms_norm_rope_cache | posembedding（KV-cache 写回类：RMSNorm + RoPE 双路 + scatter-update KV cache） | 两 entry 各占独立源：A2A3 `op_kernel/kv_rms_norm_rope_cache.cpp:46`、A5 `op_kernel/kv_rms_norm_rope_cache_apt.cpp:20`（`:30` `KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY)`）；`op_host/kv_rms_norm_rope_cache_def.cpp:359` `.ExtendCfgInfo("opFile.value", "kv_rms_norm_rope_cache_apt")` 把 950 config 绑到 apt 入口 | 两 entry 在不同 arch/config 编译成**独立 binary**，func_key 不撞——**pattern 不适用**。debug 信号：若 A5 上跑出 A2A3 行为（stale binary），查 def.cpp:359 opFile 绑定与编译产物是否匹配 |

注：上表 9 算子均无本项目内「实测触发」记录——两次有效修复发生在仓外 CANN sample（`gemm_sigmoid_scaling_residual_add_custom` / `gemm_biasadd_hardtanh_mish_groupnorm_custom`）。本仓 9 算子的 entry 结构（单 entry + 模板/宏/TilingKey 内分流，或跨 arch 独立 binary）均**主动规避**此 pattern；列为命中点是因为它们具备回归风险，须在加 dtype/stage 分支时主动核 host func_key 与 AIC/AIV metadata 一一对应。

## 判据/信号（怎么识别——错误码/现象/精度特征）

- **现象（核心信号）**：build PASS，输出逐元素等于 raw Cube `z`，AIV epilogue（activation / quant / cast / lse 写回 / rmsnorm / add / routing scatter）**完全不生效**。
- **launcher 打印**：generated host stub 打印 `RegisterAscendBinary=107000`、`LaunchAscendKernel=507000`（注册/拉起返回码非 0）；pybind void `_do` wrapper 不传播该返回值，须直接读 generated artifacts。
- **marker 不可见**：在 AIV 段插 `PRINTF` / DumpTensor marker，全核全迭代无输出——不是 C2V visibility 问题，是 AIV 段根本没启动。
- **精度特征**：非 nan/inf 垃圾，而是「正确但缺 epilogue」的中间结果（如缺 activation、缺 scale 还原、缺 cast、缺 rmsnorm、缺 routing scatter）；与「全错」不同。
- **证据化判定（必做三步）**：
  1. 读 generated `host_stub.cpp`，记录每个 entry 的 host `func_key`。
  2. 对照 AIC/AIV `.ascend.meta` section 名称/config：若 host 为 key 0/1/2 而所有 metadata 都挂 key 0，launch contract 不一致。
  3. 不要用 `KERNEL_TASK_TYPE` 猜修 function key——它是 tiling-key/task-type 合同，不等价于 generated entry metadata。
- **反例边界**：多 entry 位于独立 source/binary 且 host key 与 metadata 一致时（如 kv_rms_norm_rope_cache 跨 arch 各一 binary），本 pattern 不适用。`aclrtSynchronizeStream` 成功**不排除** registration/metadata 不一致，必须看 generated artifacts 与完整 MIX 输出。

## 规避（怎么写 kernel 不踩——正向建议）

1. **单 translation unit / device binary 只放一个精确 custom global entry**。dtype/stage 分治优先走编译期手段，不走多 device symbol——本仓 9 算子全部采用以下三种范式之一：
   - **TilingKey 模板实例 + `ASCENDC_TPL_SEL`**：如 `grouped_matmul_activation_quant` 的 NO_TRANS/TRANS（`grouped_matmul_activation_quant_apt.cpp:29-30` 模板 entry）。
   - **编译期宏 + 模板 `if constexpr`**：如 `quant_grouped_matmul_inplace_add` 的 `V310_QGMM_QUANT_MX` + `if constexpr`（`quant_grouped_matmul_inplace_add_apt.cpp:18-23/42-48`）；`weight_quant_batch_matmul_v2` 的 `if constexpr (SUB_ALGORITHM==...)`（`weight_quant_batch_matmul_v2.cpp:159/183/...`）；`quant_batch_matmul_inplace_add` 的 `if constexpr (TPL_KERNEL_TYPE==...)`（`quant_batch_matmul_inplace_add.cpp:132/136/140/143`）。
   - **entry 内 TilingKey `if/else if` 分流 + macro multi-instantiate**：如 `attention_update` 的 `DTYPE_GO` × TilingKey updateType 分流（`attention_update_apt.cpp:34/38`）；`moe_init_routing_v2` 的 `TILING_KEY_IS(10001/...)` 分流（`moe_init_routing_v2.cpp:65-266`）；`inplace_matmul_all_reduce_add_rms_norm` 的 `REGISTER_TILING_FOR_TILINGKEY` 多 struct（`inplace_matmul_all_reduce_add_rms_norm.cpp:73/76`）；`quant_batch_matmul_v3` 的 `INVOKE_QUANT_BATCH_MATMUL_PERTOKEN_ARCH20_IMPL` macro（`quant_batch_matmul_v3.cpp:190`）。
2. **若必须多 entry，则每个 dtype/stage 独立 source/binary**，并保证 host symbol、`func_key` 与该 binary 的 AIC/AIV metadata 一一对应。跨 arch 多 entry 须绑 opFile——如 `kv_rms_norm_rope_cache_def.cpp:359` `ExtendCfgInfo("opFile.value","kv_rms_norm_rope_cache_apt")` 把 950 config 绑到 apt 入口，A2A3/A5 两 entry 各占独立源编译独立 binary，func_key 不撞（`gemm_biasadd_hardtanh_mish_groupnorm_custom` 的收敛路径：九个 global → 每 dtype/stage 一个独立 source/entry）。
3. **交付前读 generated artifacts**：build 后查 `host_stub.cpp` 的 `func_key` 列表 vs `.ascend.meta` section 名称，确认一一对应；不靠 build PASS / sync 成功下结论。
4. **单 entry 收敛后暴露的同步 timeout 是新独立故障**（典型 `507015` L0C conflict / `507014` cross-core hang），不能回退到旧部分启动结果，按 AC-016（MIX coreIdx/cross-core）独立定位。
5. 单入口修复**只关闭 launch contract**，不自动证明同步或精度 PASS；收敛后须重跑标准 basic + full MIX 输出核。

## 关联优化技巧（与哪些 techniques/ 技巧相关，互引）

- **techniques/X02-cube-vector-crosscore-handshake**（CV 融合跨核握手）— 本 pattern 的「AIV 静默不执行」与 AC-016 的「AIV 启动但 coreIdx 错挂死」是 CV 融合的两类失效，须先按 AC-045 排除 launch contract，再按 AC-016 排除运行时同步
- **techniques/X15-fp32-accumulate-cast-roundmode**（fp32 累加 / cast roundmode）— dtype 分治（AC-003 / AC-045）是 round-mode 分治正确的前提；attention_update A2A3 多 dtype 分发 + A5 `DTYPE_GO` 实例化即此 pattern 的正向做法
- **common/general-techniques.md** — TilingKey 模板实例化与 `ASCENDC_TPL_SEL` 编译期分流机制（单 entry 多模板的标准范式）

debug pattern 关联：
- **AC-016**（`mixed_aic_aiv_coreidx_crosscore_hang`）— 单 entry 收敛后若出 `507014`/`507015` TIMEOUT，转此查 MIX coreIdx、flag 配对、workspace offset
- **AC-003**（`dtype_extension_bf16`）— 新增 dtype 须独立 cpp + 分发；与 AC-045 同源（多 dtype 工程链约束），AC-003 管 round-mode 分治，AC-045 管 launch contract

证据来源：
- debug pattern 原文：`ascendc-debug-onboarding/build/knowledge/patterns/ascendc/mix_multi_entry_function_key_metadata_mismatch.md`
- 仓外有效修复 sample：`gemm_sigmoid_scaling_residual_add_custom`（CANN 9.0.0，host stub key 0/1/2 vs metadata 全 key 0）、`gemm_biasadd_hardtanh_mish_groupnorm_custom`（2026-07-20，单 cpp 九 global → 每 dtype/stage 独立 source/entry）
- 本仓预防性命中（已 trace file:line）：gmm/neg-optimization.md:233 AC-045 节、techniques/X15-fp32-accumulate-cast-roundmode.md、techniques/X13-online-softmax-streaming-lse.md
- 本仓 9 算子 entry trace（均在规避态）：grouped_matmul_activation_quant_apt.cpp:30、quant_grouped_matmul_inplace_add_apt.cpp:18-23/42-48、attention_update_apt.cpp:24/34/38、inplace_matmul_all_reduce_add_rms_norm.cpp:46/70/73/76、moe_init_routing_v2.cpp:43/48/65-266、quant_batch_matmul_inplace_add.cpp:125/132-153、quant_batch_matmul_v3.cpp:190/212、weight_quant_batch_matmul_v2.cpp:130/142/154、kv_rms_norm_rope_cache.cpp:46 + kv_rms_norm_rope_cache_apt.cpp:20/30 + kv_rms_norm_rope_cache_def.cpp:359
