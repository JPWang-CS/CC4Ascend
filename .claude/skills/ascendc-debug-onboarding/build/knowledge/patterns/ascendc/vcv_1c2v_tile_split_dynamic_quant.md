<!-- 生成物：由 scripts/apply_patches.py 从 vendor/ + patches/overlay/ 重建。
     直接改本文件会被下次重跑静默抹掉——build/ 每次都是 rmtree 后全量重建。
     要改就改 vendor/ 原文、patches/overlay/ 整文件替换，或 apply_patches.py 的变换规则。 -->
# AC-019：V->C->V 动态量化 matmul 的 1C2V 切分必须同时设计计算分工与握手协议

- 状态：已采纳
- 命中次数：3
- 有效修复次数：1
- 误用次数：1
- 适用阶段：AscendC 性能优化 / TIMEOUT 回归防护

## 适用场景

Cube+Vector 融合算子已经 22/22 正确，但 `KERNEL_TYPE_MIX_AIC_1_1` 的 duration-only 性能仍受 Vector 固定开销、B 侧重复动态量化或 output dequant 串行影响。典型信号：

- `M=1/4`
- `N=64/128`
- `K=128`
- accuracy 已经 PASS
- performance gate 接近通过，但弱 case 集中在小 M 或 Vector 占比高的形状

此时可以切到 `KERNEL_TYPE_MIX_AIC_1_2`，但必须同步设计两个 AIV 的计算分工、workspace 生命周期和 V2C/C2V flag 协议。

## 已验证稳定结构

`quant_batch_matmul_v4_gb_dynamic_pergroup` 的稳定 1C2V 版本采用以下结构：

```text
kernel type: MIX_AIC_1_2
logical core: GetBlockIdx() / GetSubBlockNum()
lane id: GetSubBlockIdx()

outer loop: (N tile, M-group chunk)
  for each K-group:
    AIV1: quantize B/S2/Bq once for this (N tile, K-group)
    for each M tile in chunk:
      AIV0: quantize A/S1/Aq for this (M tile, K-group)
      AIV1: after first M tile, only joins V2C handshake while reusing B/S2/Bq
      AIC : wait both V2C lanes, run Cube
      AIV0/AIV1: wait C2V, split dequant/output by M rows
```

关键点：

1. `coreIdx_ = GetBlockIdx() / AscendC::GetSubBlockNum()`，否则 AIC/AIV 会使用不同 workspace/flag slot。
2. `subBlockIdx_ == 0` 负责 A/S1/Aq；`subBlockIdx_ == 1` 负责 B/S2/Bq。
3. loop 按 `N tile -> M group -> K group -> M tile` 组织，使 B/S2/Bq 在一组 M tile 内复用。
4. AIV1 即使复用 B/S2/Bq、不做真实 B quant，也必须为每个 Cube compute 参与 `CrossCoreSetFlag<0x2, PIPE_MTE3>(V2C_SIGNAL_ID)`，否则 AIC 等不到双 lane V2C。
5. Cube 完成后两个 AIV 都等待同一个 C2V，再按 M rows 分治 dequant/output：

```cpp
int32_t splitM = (validM + 1) / 2;
int32_t rowBegin = (subBlockIdx_ == 0) ? 0 : splitM;
int32_t rowEnd = (subBlockIdx_ == 0) ? splitM : validM;
```

6. `vecBuf1_/vecBuf2_` 等 Vector UB buffer 按 `max(baseN, baseK)` 配置，避免 `BASE_N` 或 `BASE_K` 调整后产生隐式越界。

## 性能证据

归档稳定版：`history_tasks/quant_batch_matmul_v4_gb_dynamic_pergroup`

原始 22 个 shape、duration-only gate：

| 版本 | 裁决 | >0.9x | 最小 | 平均 | 最大 |
| --- | --- | ---: | ---: | ---: | ---: |
| 1C1V reverify | NEEDS_OPTIMIZE | 17/22 | 0.81x | 1.29x | 1.91x |
| 1C2V stable | PASS | 19/22 | 0.86x | 1.51x | 2.27x |

仍弱的 case 都是极小 M：

- `basic[0]`: M=4, N=128, K=128, 0.86x
- `basic[1]`: M=1, N=64, K=128, 0.86x
- `general[10]`: M=1, N=64, K=128, 0.87x

因此这条是稳定架构优化，不是所有 shape 的最终性能答案。若后续目标换成大 M/N/K 的 LLM shape，需要单独重开性能分析，不能把原始小 shape gate 的收益外推。

## 可选切分原则

1C2V 可以加速，但两个 AIV 应处理互不重叠、无需互相归约的 tile 子块。

可优先切：

1. **dequant/output 按 M rows 切**
   - 两个 AIV 写不同 output row 区域。
   - 不允许两个 AIV 同时写完整 output。

2. **A quant / B quant 按独立数据依赖切**
   - A scale 依赖 M row，可由一个 lane 或按 M rows 进一步切。
   - B scale 依赖 `(K group, N tile)`，不依赖 M，可单独 lane 化或 stage 化复用。

3. **B quant 按 N columns 切**
   - `S2[n] = max(abs(B[k_group, n])) / 127` 不跨 N，因此每个 N segment 独立。
   - 两个 AIV 写 `Bq`/`S2` 的不同列区域。

不建议第一版切 K reduction：

```text
S2[n] = max(abs(B[k_group, n]))
```

如果把 K 切成两段，每个 AIV 只能得到 partial max，还需要跨 AIV 归约：

```text
S2[n] = max(S2_part0[n], S2_part1[n])
```

这需要额外 workspace、同步和 reduction 协议，不能靠简单 flag 微改完成。

## 必须重构的协议

不能只把入口宏从 `KERNEL_TYPE_MIX_AIC_1_1` 改成 `KERNEL_TYPE_MIX_AIC_1_2`。

1C2V 版本至少要明确：

1. 两个 AIV 的 `GetSubBlockIdx()` 分工。
2. `Aq/S1/Bq/S2/partial/out` workspace 的 segment offset。
3. AIC 等待两个 AIV 都完成生产或复用确认后再消费。
4. AIC 写 partial 后，两个 AIV 按自己的 output segment 消费。
5. 每个 task、每个 K group、每个 M tile 的 V2C/C2V flag 数量严格配对。
6. 如果两个 AIV 共享一个 workspace slot，需要防止下一 K group 覆盖前一组 dequant 仍在读的数据。

已有可参考的成功模式：

- `history_tasks/quant_batch_matmul_v4_gb_dynamic_pergroup/kernel/quant_batch_matmul_v4_init.h`
- `history_tasks/quant_batch_matmul_v4_gb_dynamic_pergroup/kernel/quant_batch_matmul_v4_dequant.h`
- `history_tasks/quant_batch_matmul_v4_gb_dynamic_pergroup/kernel/quant_batch_matmul_v4_vector_quant.h`

## 负例

早期一次受控 1C2V 试验：

- 入口从 `KERNEL_TYPE_MIX_AIC_1_1` 改为 `KERNEL_TYPE_MIX_AIC_1_2`
- 只做 A/B lane 分工，没有完整定义 dequant 分治和复用时的 per-compute V2C 参与
- AIC 等两个 V2C flag
- 只让 AIV0 做 dequant

结果：

- 编译通过
- `${VALIDATE_basic}` 在 kernel 阶段长时间不返回
- 精准停止当前 task 的 `${VALIDATE_PRECHECK} current_task --impl ascendc --case basic` 后回退

原因判断：A/B 两个 lane 简单分工仍共享单 C2V 消费协议和单 output path，不是完整 1C2V tile 分治。它容易造成 flag 计数不匹配、某个 AIV 未进入对应 wait/set、或 AIC/AIV 对同一 workspace 生命周期理解不一致。

## 推荐落地顺序

1. 先保持 1C1V 正确版本作为 archive。
2. 新建 1C2V 分支时先修正 `coreIdx_/subBlockIdx_` 和双 lane flag 协议，不急着调 tile。
3. 先让 dequant/output 按 M rows 分治，确认两个 AIV 都能消费 C2V 并正常返回。
4. 再把 A/B quant 放到不同 lane 或按 M/N segment 切分。
5. 若 B/S2 不依赖 M，把 loop 改为 N tile + M group，复用 B/S2/Bq；复用时 AIV1 仍必须为每个 M tile 参与 V2C。
6. 每一步都跑：
   - basic accuracy
   - all accuracy
   - performance gate
7. 任一阶段 TIMEOUT，按 AC-016 和 `ascendc-timeout-watchdog` 记录 timeout 上下文并回退到上一稳定版本。

## 大 shape 后续策略

如果新 benchmark 侧重 LLM 大 shape，不要继续只用小 M 原始 gate 判断收益。后续优先分析：

- B/S2/Bq 是否已经跨足够多 M tile 复用，是否还存在每个 M tile 重算；
- `BASE_M/BASE_N/M_GROUP_BLOCKS` 是否导致 Cube 利用率下降或 workspace 生命周期冲突；
- output accumulation 是否通过 GM 反复读写，成为大 K group 的主要开销；
- AIV1 是否只做握手而非有效量化/后处理工作；
- B 侧是否应升级为单 kernel 内分阶段 preprocess + `SyncAll`，再进入 M/N tiled Cube。

这些策略必须用新 shape 的 duration-only gate 单独验证，不能覆盖原始 shape 归档报告。

## Guardrail

- 不要把 B scale 或 A scale 移到 Python/torch 侧预处理。
- 对 MatMul/GMM/BMM 类 CV 融合算子，1C2V 和 CUBE+VECTOR 是默认性能约束；纯 AIV 或标量/向量替代矩阵乘法主计算应 hard stop，除非 `desc.md` 明确证明不适用。
- 不要让两个 AIV 都写完整 output。
- 不要让两个 AIV 用同一个 flag 表示不同含义。
- 不要在 K reduction 上做 partial split，除非已经设计好跨 AIV max reduction。
- 不要在未确认 `basic` 可返回前进入 full/gate。
- 不要把探索用大 shape 的性能门覆盖掉原始 shape 稳定归档，二者要分开命名保存。

## 证据来源

- `history_tasks/quant_batch_matmul_v4_gb_dynamic_pergroup`（2026-06-04）：1C2V 稳定归档。原始 22 个 shape duration-only gate PASS，19/22 >0.9x，最差 0.86x，平均 1.51x。
- 同任务早期负例：简单 1C2V A/B lane 分工但缺少完整 C2V/dequant 分治和复用握手，basic validation 挂住，已作为 TIMEOUT guardrail 保留。
- `grouped_matmul_swiglu_quant_a8w8_tiling0`（2026-06-15）：skill 约束升级，要求 GMM/SwiGLU/A8W8 融合任务默认保留 1C2V 与 CUBE+VECTOR，不允许让核长期空闲或用标量/向量路径替代 matmul。
