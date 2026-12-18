<!-- 生成物：由 scripts/apply_patches.py 从 vendor/ + patches/overlay/ 重建。
     直接改本文件会被下次重跑静默抹掉——build/ 每次都是 rmtree 后全量重建。
     要改就改 vendor/ 原文、patches/overlay/ 整文件替换，或 apply_patches.py 的变换规则。 -->
# 精度调试器

**仅当验证命令正常返回、正式 verdict 为 `FAIL_CUSTOM` 或 `FAIL_CUSTOM_DIVERGENCE`，且带有用例级 `bad_count/error_ratio` 指标时**，才使用本策略。`WARNING_BASELINE_DIVERGENCE` 禁止进入。

## 适用范围

**本策略负责处理：**

- `bad_count` / `error_ratio` / `max_abs` / `bit_exact` mismatch。
- basic/general/all 用例失败且有返回的数值指标。
- dtype 特定的数值 mismatch。
- 尾块（tail）、mask、broadcast、stride、padding、非连续输入、workspace handoff mismatch。

**本策略不处理：**

- 编译/构建/import 错误（→ `compile-build-debugger`）。
- 无数值指标的运行时错误（→ `execution-debugger`）。
- timeout/hang（→ `execution-debugger` 路径二）。
- 仅性能门失败（正确性已通过）。

## 反作弊红线（修复约束，非停止路径）

若失败用例误差落在 `${TEST_SCRIPT}` 验证函数声明的容差内（如 `int8_three_tier` 下无 fatal 且 `bit_exact_ratio` 达标，或浮点 `error_ratio <= 1e-5`），属验收容差内的已知 delta——**不得为消除它而改变算子数学语义、降精度、或把 matmul 移出 Cube / 引入 torch 计算**。继续按真正超出规格的失败定位，但绝不为容差内 delta 违规改写。

投入定位前必做：读取 `${TEST_SCRIPT}` 的验证函数，弄清它的阈值、比较方式与per-dtype 规则，手动验算一次，确认当前 verdict 是硬 FAIL 而不是 WARNING。调试器禁止读取或 grep `utils/` 源码；若验证输出与精度规格明显矛盾，或疑似 validator 未支持某个 `threshold_rule`，在事件中写明疑似 validator/验收口径问题后停手并上报，**不投入 kernel 代码改动**。

---

## 阶段一：轻量检查（进入 kernel 之前）

**读取顺序：**

1. 确认失败用例范围和 case id。
2. 读取对应 CSV 行（`${BUG_CASES}`（③ 提供的 bug case 清单） 或 `${FULL_CASES}`（golden.py 的全量 case 集合））。
3. 读取 `${MECHANISM_DOC}`，**按失败形态路由到具体章节**，不要只读 §2 就走：

   | 失败形态 | 至少读 |
   |---|---|
   | 一律 | §2 五分钟摘要（精度规格、threshold_rule、容差） |
   | 布局 / stride / workspace handoff | §6 图2（tile 级数据流边表，带行号）、§7.4（写侧/读侧/申请侧公式）、§9（存储层级）、§11（泛化规格与兼容矩阵） |
   | 同步 / 时序 / 槽位复用 | §6 图3（AIC/AIV 同步时序）、§10（同步协议） |
   | 尾块 / 对齐 / padding | §8b（核内切分）、§11（三者边界语义对照） |

   **只读 §2 是不够的**：已实证 agent 因此在重新推导 §7.4 / §11 里现成的结论。
   反过来，被未关闭 Q 阻塞的章节（见 `debug_state.json.blocked_sections`）与标了
   `[未确认]` 的条目**只能当线索，不能当依据**——那些结论没经过复验。
4. 读取 `${TEST_SCRIPT}`（只读，已冻结）——仅用于理解失败 case 的参考语义，禁止修改。
5. 读取 `${INTERFACE_LAYER}`（aclnn / PTA 调用契约层，见机制文档 §4b）——理解调用契约。
6. 只读与失败 case 相关的 `${MECHANISM_DOC}` §8b/§9b 文件。
7. 形成 1–3 个按优先级排序的假设，每个假设必须写明预期验证现象。

**轻量检查可以解决的问题：**

- Python 参数顺序不匹配。
- 输出 shape/dtype 构造不正确。
- 缺少 dtype dispatch 分支。
- 明显的尾块边界 bound 错误。
- attr 或标量参数传递错误。

### 轻量静态检查清单

形成假设后，按失败信号只读取相关 kernel 文件，先做一轮静态检查。不要把这张清单当成全仓扫描任务。

| 方向 | 检查点 |
| --- | --- |
| transport/alignment | `DataCopy` 与 `DataCopyPad` 的 `blockLen/stride` 单位是否匹配 API；`count * sizeof(T)` 是否 32B 对齐；GM 搬入是否用实际 valid bytes，而不是 UB 对齐后 bytes。 |
| dtype/cast | `Cast` roundMode 是否适合目标 dtype；fp16/bf16/int8 路径的临时 buffer size、offset、vector length 是否按目标 dtype 重算。 |
| mask/tail | mask 连续模式范围是否匹配 dtype；tail rows/cols、padding 区是否被错误纳入 reduce/quant/scatter。 |
| TBuf/TQue | `InitBuffer` size、`AllocTensor/EnQue/DeQue/FreeTensor` 生命周期是否每条路径配对。 |
| sync/fence | `DataCopy` 后立即 Vector/Cube/Scalar 消费时是否有对应 `MTE2_V`、`MTE2_S`、`V_MTE3`、`S_MTE3` 或 CrossCore 前排空。 |
| Cube/Mmad | 多 K tile 是否只首 K `cmatrixInitVal=true`；按 N tile 独立初始化；M/N/K 参数单位是元素；L0A/L0B/L0C 对齐是否满足约束。 |
| index/offset | GM offset 乘法是否用 64-bit；多维展开/折叠公式是否包含所有内层维；scatter/gather/atomic 是否处理 collision。 |
| initialization/output | 所有输出/workspace 路径是否先写后读；非 active core、tail 分支、early return 是否仍维护必要写回或同步。 |

可构造输入时，优先用递进用例缩小问题：全 1 输入验证基本通路，简单构造输入验证索引/累加，随机输入验证数值精度。每次只放开一个维度或一个分支；FAIL 后先停下定位，不继续叠加更复杂 case。

**不要一开始就通读 `${EDITABLE_ROOTS}/`。** 形成假设后，再按假设读取相关 kernel 文件。

---

## 阶段二：DumpTensor 升级定位

轻量检查不足以解释 mismatch，或出现以下任意情形时，升级为 DumpTensor 定位：

- 怀疑失败在 Cube、Vector、workspace handoff、DataCopy 或同步内部；
- 一轮轻量修复后仍失败；
- 输出分布提示 stale data、缺少 epilogue、tail pollution 或 dtype 特定的内部错误；
- 连续多轮只读代码猜测（此时必须切换为 DumpTensor）。

**插桩前必须先读 `dump-tensor-workflow.md` 的对应拓扑章节**（见下方「拓扑路由」）。它是**选点位**的规则；`dumptensor-api.md` 只讲 API 怎么写，两者不能互相替代。门 G1 会在出现 DumpTensor 类 `evidence_action` 的那一轮校验这一条。

缺了它会丢掉：生产端(desc 300)与消费端(desc 400)成对看、最小样本先 `bx=0,t=0,tile=0`、类型 C 先画 staged CV graph 再按 producer/consumer 边选点。

**DumpTensor API 参考本包 `dumptensor-api.md`。** 关键用法摘要：

```cpp
// 对 UB（LocalTensor）dump
DumpTensor(localTensor, desc, dumpSize);

// 对 GM/Workspace 上 ND 数据直接 dump（无需先搬入 UB）
DumpTensor(wsGm_[wsOffset], desc, dumpSize);
```

desc 编号约定（同 `dumptensor-api.md`）：

| 范围 | 阶段 | 典型内容 |
|------|------|----------|
| 100-199 | C 输入 | 当前 Cube stage 的直接输入，可能来自 GM 或上一段 Vector workspace |
| 300-399 | C 输出 | Cube 写到 Workspace/GM 的 C_raw、partial、matmul 结果 |
| 400-499 | V 输入 | Vector 从 Workspace/GM 读入后 |
| 500-599 | V 中间 | activation、scale/round/clamp、dequant、accumulator、routing/logit 等中间步骤 |
| 600-699 | V 输出 | 写 GM 前后的结果，或写给下一段 Cube / scatter 的 workspace/contribution |

**最小样本优先：** 首轮只看首核首 tile，`bx=0, t=0, tile=0`，`dumpSize=8/16/32`；确认 debug case 可复现后再扩大。

**证据规则：**

1. 将测试用例缩到最小可复现（`debug_case.csv` 只保留 1 条）。
2. 先确认生产端输出正确，再确认消费端读入是否一致：Cube 输出 (desc 300) → Vector 输入 (desc 400)；Vector 输出 (desc 600) → 下一段 Cube 输入。
3. 如果某段中间数据错误，先检查其直接输入，不要直接修改公式。
4. 生产端 dump 正确、消费端 dump 错误时，优先怀疑同步缺失、offset 计算或 slot 读写错位；按 `ascendc_index.md` 选择 `pipeline_stale_read` 或 `crosscore_collective` 等最匹配 cluster。
5. 将 DumpTensor 插桩点位、关键中间结果和结论持续追加到 `${TASK_ROOT}/ascendc_debug_trace.md`。
6. **定位完成后移除所有 DumpTensor 插桩，再进行最终验证。**

插桩前向 `${TASK_ROOT}/subagent_chain.log` 追加 hook（格式见本文末）。

### 可选 heavy evidence

以下动作只在直接证据不足、且用户或任务环境允许时使用：

- 怀疑未初始化 workspace/output GM：可考虑故障注入（NaN 填充）验证是否存在先读后写路径；默认不注入。
- 怀疑底层内存越界、misaligned、多核覆盖：转入 `execution-debugger.md` 的 memory signal 路径，不继续按纯 precision 处理。
- 怀疑 TTK/MTE/UB trace 才能解释时：先记录需要的 trace 类型和原因，再由用户决定是否启用外部工具。

---

## 拓扑路由（DumpTensor 工作流选择）

根据 `classification.operator_topology_hint`、轻量检查结果和相关 design/kernel 证据选择 `dump-tensor-workflow.md` 中的对应章节。若 hint 为 `unknown` 或被证据推翻，先 refine topology，再读点位：

| 算子类型 | 描述 | DumpTensor 工作流 |
|----------|------|-------------------|
| `type-A-vector` | 纯 Vector 算子（elementwise / activation / quant-only / LayerNorm 等） | `dump-tensor-workflow.md` §Topology A |
| `type-B-cube-vector` | Cube+Vector 线性融合（MatMul+Activation、MatMul+Quant 等） | `dump-tensor-workflow.md` §Topology B |
| `type-C-multistage` | 两段以上 C/V stage，V→C→V dynamic quant、C→V→C、C→V→C→V、workspace handoff loop，或动态 routing/scatter/gather/atomic add/collision writeback 等类似算子 | `dump-tensor-workflow.md` §Topology C |

**重要约束：** 不要把类型 C 写成固定 attention 模板。先画当前算子的 staged CV graph，再按 producer/consumer 边选择点位；类型 B 只读线性 Cube→Vector 链路。

---

## 错误模式锁定

进入 `precision_debug` 后，不在本文件内维护独立 error pattern 表。按以下顺序锁定本轮候选知识：

1. 用 `playbooks/ascendc.md` 的 precision shape hints 归纳现象。
2. 用 `ascendc_index.md` 选择最匹配的 `precision / <error_pattern_cluster>`。
3. 从该 cluster 中选择候选 AC pattern，默认最多读取 5 个正文；证据不足时最多 8 个，并记录扩展原因。
4. 将 refined `operator_topology`、`error_pattern_cluster`、`candidate_patterns`、`patterns_read`、`rejected_patterns` 写入 `debug_state.json.iterations[]`、`knowledge_read_summary` 或 `knowledge_usage`。

常见 cluster 示例：

| Signal | Prefer cluster |
| --- | --- |
| tail 行丢失、sub-32B、偶奇行异常 | `precision / data_copy_alignment` |
| 生产端 dump 正确、消费端旧值/全 0/慢一拍 | `precision / pipeline_stale_read` |
| INT8 Cube N/K tail、多 K tile、fractal stride 可疑 | `precision / cube_tiling_fractal_contract` |
| bf16 垃圾、int8 +/-1、少量点越过 `torch.isclose` | `precision / dtype_rounding_precision_wall` |
| basic 过但 general/all tail/group 污染 | `precision / logical_boundary_tail_padding` |
| 大面积 buffer 污染、Duplicate/VECCALC 异常 | `precision / ub_layout_buffer_corruption` |
| DataCopy/DataCopyPad API 单位、stride 或 uint16 上限可疑 | `precision / data_copy_alignment` |
| scalar `SetValue/GetValue` 参与 workspace/输出 handoff | `precision / pipeline_stale_read` |
| NaN/Inf 疑似来自未初始化输出或 workspace | 先确认是否应切到 `execution / runtime_error / memory_access` |

若无法匹配任何 cluster，在 `${TASK_ROOT}/ascendc_debug_trace.md` 记录"现象→假设→验证→结论"，并在 `knowledge_read_summary` 写明"index 无充分匹配"。

---

## 必需 Hook

执行策略动作前，向 `${TASK_ROOT}/subagent_chain.log` 追加：

```bash
echo "[$(date -Iseconds)] [CHECKPOINT] [SUBAGENT:ascendc-opdebug-agent] [STAGE:debug] [HOOK:precision-debugger] [STATUS:triggered] [REASON:topology=<type-A-vector|type-B-cube-vector|type-C-multistage>;case=<case_id>]" >> ${TASK_ROOT}/subagent_chain.log
```

实际插入 DumpTensor 前，额外追加：

```bash
echo "[$(date -Iseconds)] [CHECKPOINT] [SUBAGENT:ascendc-opdebug-agent] [STAGE:debug] [HOOK:ascendc-cv-dumptensor] [STATUS:triggered] [REASON:<case_id+suspected_segment>]" >> ${TASK_ROOT}/subagent_chain.log
```

