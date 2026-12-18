---
name: ascendc-kernel-optimization
description: AscendC kernel 优化知识库，双轴组织——主轴 techniques/ 跨算子优化技巧（同一个技巧深析硬件本质/数学原理/各算子呈现/shape 驱动/负优化，38 篇），副轴 ops/{cls}/ 每类 base+TilingKey 分支速查（10 类），neg-optimization/ 跨算子 debug 负优化 pattern（46 篇）。覆盖 ops-transformer_AI/ops-nn/omni-ops 共 127 算子，每算子经真实路径 trace（op_def→TilingFunc→kernel→函数，带 file:line）。当要优化某类算子 kernel、查某技巧跨算子的呈现、判断优化值不值得、查 base 模板或 debug 失效模式时调用。
---

# Kernel 优化知识库

**双轴组织**：同一个优化技巧在不同算子里反复出现——按技巧（跨算子）深析，而不是每个算子各写一遍浅的。

- **主轴 `techniques/`**：跨算子优化技巧，每个技巧一篇深析（硬件本质 / 数学原理 / 为什么有效 / 跨算子呈现表 / shape 驱动选择 / A2A3-vs-A5 变体 / 收益 / 负优化 / debug 失效 / 硬件约束）
- **副轴 `ops/{cls}/`**：每算子类的 base kernel 模板 + TilingKey 分支总表（速查）
- **`neg-optimization/`**：跨算子 debug 负优化 pattern（AC-0xx，每 pattern 跨算子命中点 + 判据 + 规避）
- **`common/`**：通用计算范式（ops-nn elementwise/reduce/simt/foreach/quant）+ 怎么读 base 模板

**每条都经真实路径 trace**（op_def → TilingFunc 设 TilingKey → kernel 入口读 key 选分支 → 每 arch kernel 类 → 具体函数），带 file:line，不凭文件名或记忆猜测。真实源：`ops-transformer_AI/` / `ops-nn/` / `omni-ops/`。

## 怎么用

- **优化某类算子** → 先 `ops/{cls}/base-template.md` 看 base，再按瓶颈维度查 `techniques/`（如分核瓶颈→X01、流水→X03、跨核同步→X02、量化→X04）
- **查某技巧跨算子怎么呈现** → 直接 `techniques/{id}-*.md` 的跨算子呈现表
- **判断优化值不值得** → `techniques/{id}` 的负优化条件 + debug 失效模式节
- **排查失效/精度错** → `neg-optimization/{AC}` 按错误码/现象判据找 pattern，再看跨算子命中点
- **写新算子 kernel** → 先读 `common/how-to-read.md` + 同类 `ops/{cls}/base-template.md`

## techniques/ 索引（38 跨算子技巧）

通用类（X01-X27，多数算子适用）：

| id | 技巧 | id | 技巧 |
|---|---|---|---|
| X01 | 多核输出块调度/分核策略 | X15 | FP32 中间累加/cast round-mode |
| X02 | Cube↔Vector 跨核握手同步 | X16 | UB/workspace 公式化预算 |
| X03 | 多级缓冲 ping-pong/流水掩盖 | X17 | TopK/sort 硬件亲和（Radix/直方图/Bitonic/MrgSort） |
| X04 | 量化/反量化折叠进 Cube（MSD/MX） | X18 | Cube 直连 Mmad/绕过高阶 Matmul<> |
| X05 | A5 Regbase/SIMD_VF 寄存器域 | X19 | KV-cache/paged 间接寻址 |
| X06 | L1 矩阵驻留复用 | X21 | 三槽/多槽 task 级乒乓 |
| X07 | L1/L0 depth、stepKa 错峰 | X22 | shape 特例调优（窄 fast path） |
| X08 | L2 cache hint 自适应 | X23 | bmm2 结果跨核直写 UB |
| X09 | 原子累加/scatter-add 输出 | X24 | KV merge/复用 key 作 value |
| X10 | 确定性路径隔离（per-core 私有槽） | X25 | SplitK/SplitN/SplitG 凑满核 |
| X11 | 静态 kernel/编译期常量模板 | X26 | 全载/FULL_LOAD 小 shape 模板 |
| X12 | 稀疏/掩码早退与负载均衡 | X27 | 近似实现/高阶 API 不可用替代 |
| X13 | Online softmax/流式 logsumexp | | |
| X14 | 非连续/变长布局搬运（TND/ND2NZ/varlen） | | |

特定域类（X28-X40，通信/MoE/RoPE/Mamba 等新增）：

| id | 技巧 | 适用域 |
|---|---|---|
| X28 | 通信-计算 overlap/AllGather-ReduceScatter 通算融合 | mc2 分布式 matmul |
| X29 | HCCL Window/RDMA 点对点通信（poll-not-collective） | mc2 MoE 跨卡 token 分发 |
| X30 | MC2-ARN 通算融合（matmul+AllReduce+Add+RmsNorm） | mc2 |
| X31 | MC2 公式化 tiling/FitBalance 流水配平 | mc2 |
| X32 | Mamba/线性注意力 state 时步循环 | mhc/linear-attention |
| X33 | Sinkhorn-Knopp 双随机矩阵投影 | mhc |
| X35 | MoE gating top-k + softmax | moe |
| X36 | Token routing/permutation sort-merge | moe/mc2 |
| X37 | RoPE cos/sin 缓存 + gather/interleave | posembedding |
| X38 | NZ 分形 scatter/MX fp4-packed/dual-level quant | 量化 matmul |
| X39 | Cache line 显式刷/跨核跨 rank fence | 通信/可见性 |
| X40 | ASW 滑窗 tile 调度（A5 同地址并行） | A5 grouped matmul |

## ops/ 索引（10 算子类，每类 base + branches）

| 类 | base canonical | 内容 |
|---|---|---|
| `ops/gmm/` | grouped_matmul | A2A3 对角分核 + A5 ASWT + gmm_infra |
| `ops/attention/` | flash_attention_score | 在线 softmax + MIX_AIC_1_2 + FA/PFA/MLA/sparse/linear-RNN 子类 |
| `ops/mc2/` | matmul_all_reduce | 通算融合 + window 通信子类 |
| `ops/nn-matmul/` | quant_batch_matmul_v3 | nn-matmul BLAZE/CMCT/HIGH-ASW |
| `ops/moe/` | moe_init_routing_v2 | sort+gather/routing/gating/permute |
| `ops/posembedding/` | rotary_position_embedding | RoPE + cos/sin cache |
| `ops/mhc/` | mhc_post | Mamba/state + sinkhorn |
| `ops/ffn/` | ffn_worker_batching | FFN worker sort+grouping |
| `ops/omni/` | ai_infra_matmul | omni-ops AiInfraOps fork |
| `ops/other/` | mat_mul_v3 | matmul 基座变体（mat_mul_v3/BMM/QBMM/allto_all_matmul/attention-common） |

## neg-optimization/ 索引（46 跨算子 debug pattern）

按 AC-0xx 错误模式组织，每 pattern 跨算子命中点 + 判据/信号 + 规避 + 关联技巧互引。高频：AC-016 跨核交接挂死 / AC-008 DataCopyPad 对齐 / AC-012 multi-task 流水 drain / AC-034 fp32 epilogue 乘序 / AC-005/038 跨核 stale-read / AC-035 atomic-scatter / AC-028 矩阵搬运 / AC-031 K-padded-65536 stride 上限。完整列表见 `neg-optimization/` 目录。

## common/（通用范式）

`how-to-read.md`（base 模板与优化偏离读法）/ `general-techniques.md` / `elementwise.md` / `reduce-norm.md` / `simt-index.md` / `foreach-batch.md` / `quant-tools.md`（ops-nn elementwise/reduce/norm/simt-index/foreach/quant 范式）。

## 内容准则

1. 每条优化经真实路径 trace（op_def→tiling→kernel→函数，带 file:line）后才写入；trace 不到标"未 trace"，不编
2. 跨算子通用技巧进 `techniques/`，算子类独有 base/分支进 `ops/{cls}/`
3. 写当前真值，不写"与旧版区别"
4. 真实详细，具体到函数/变量/数值/ini 真值

## 覆盖范围

- **127 算子全 trace**（ops-transformer_AI 7 类：attention 42 / mc2 30 / moe 13 / posembedding 8 / mhc 8 / gmm 6 / ffn 1；ops-nn matmul 14；omni-ops AiInfraOps fork 5）
- 每算子 7 点：aclnn 契约 / TilingKey 分支 / per-arch kernel trace / shape→分支选择 / 优化技巧 / 硬件约束 / debug 负优化
- 跨算子聚类：38 优化技巧 + 46 负优化 pattern
- 原始 trace 和本地任务清单不随公开版本发布。
