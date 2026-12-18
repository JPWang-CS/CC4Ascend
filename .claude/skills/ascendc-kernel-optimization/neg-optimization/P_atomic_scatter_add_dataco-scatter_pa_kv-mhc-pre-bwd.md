# atomic_scatter_add_datacopypad（P_atomic_scatter_add_dataco）

> 补全 `atomic_scatter_add_datacopypad` 在两算子上的**变体形态**命中点：`scatter_pa_kv_cache_with_k_scale`（A5 SIMT paged KVCache scatter 写回，**覆盖写假设 slotMapping 唯一**，无 SetAtomicAdd）与 `mhc_pre_backward`（A5 1C2V 反向，bias_grad 走 Vector `SetAtomicAdd<float>+DataCopyPad+SetAtomicNone` 三件套、gradPhi 走 cube `mm1.IterateAll(...,enAtomic)` L0C→GM atomic）。与 AC-035（同 pattern 总览，覆盖 gmm/attention/moe/nn-matmul/posembedding 类经典 `SetAtomicAdd+DataCopyPad` 三件套形态）互补：本文件两变体一是「scatter 不开 atomic、靠唯一性假设兜底」的**条件触发**形态，一是「cube IterateAll 内建 atomic flag」的**高阶 API 隐式 atomic**形态，均不在 AC-035 现有命中表内。

## pattern 本质（根因）

失效根因与 AC-035 同源——**多生产者把结果落到同一 GM 输出位时，要么靠 atomic-add 串行化保护、要么靠目标唯一性假设兜底；一旦假设破裂或 atomic scope/gate 失配即丢更新**。本文件两变体的特殊点：

1. **`scatter_pa_kv_cache_with_k_scale` SIMT 路径走「覆盖写 + 唯一性假设」，不开 atomic**。A5 SIMT scatter（`scatter_pa_kv_cache_with_k_scale_simt.h`）按线程粒度经 `slotMapping[token]` 二级间接定位物理 cache 块后**直接赋值覆盖写** K/V/keyScaleCache（`:82-85` KV、`:114-115` Key、`:144-145` Value、`:169-170` KeyScale）。没有 `SetAtomicAdd`、没有 `asc_atomic_add`——它假设「同一 cache slot 在一次调用内不被多 token 重复路由」。slot guard（`:76-77` `slot<0 || slot>=maxSlot continue`）只防 slot 越界，不防 slot 重复。**若 slotMapping 出现重复（多 token 映到同 page+off 物理槽），后写覆盖前写丢更新**——与 AC-035「scatter-add 漏预清零/漏 scope」是同族「scatter 到共享目标」负优化，但触发条件不同：AC-035 是 atomic 写法错，本变体是**该开 atomic 没开**（设计假设 slotMapping 唯一，上游违约即崩）。这是 AC-035 规避章「KV-cache 覆盖写 vs atomic-add」边界的真实算子落地。

2. **`mhc_pre_backward` 的 atomic 落在两条独立路径，机制不同**。MHC 反向 1C2V（cube+vec）算子，bias_grad 与 gradPhi 各走一条 atomic 通路：
   - **ProcessV1 bias_grad（Vector 三件套）**：`mhc_pre_backward_kernel.h:762-766`，gate `vecRuntimesId != 0` 时 `SetAtomicAdd<float>() → DataCopyPad(workSpaceGm_[GetBiasGradOffset(coreId)]) → PipeBarrier<PIPE_MTE3>() → SetAtomicNone()`。同一 coreId 的多个 chunk 把 bias 局部贡献累加到该核私有 workspace 槽（offset 按 coreId 切片），首块（`vecRuntimesId==0`）走 `:768` 普通 DataCopyPad 不开 atomic。负优化点：gate 写反（首块开 atomic、后续块覆盖写）→ 首块累加到未清零脏值/后续块丢更新；scope 漏 `SetAtomicNone` 污染后续 `:778/:793/:805/:815` 等无关 DataCopyPad；workspace 槽漏预清零（host 或 Pre `InitOutput`）。
   - **ProcessC1 gradPhi（cube IterateAll 内建 atomic flag）**：`:1003-1004`，`bool enAtomic = (offsetBS != 0); mm1.IterateAll(gradPhiGm_[offsetND], enAtomic)`。这是**高阶 API 隐式 atomic**——`Matmul` 的 `IterateAll` 第 2 参数 `enAtomic=true` 让 cube L0C→GM 写回走 AtomicAdd，非首 BS 块把当前块 gradPhi 累加到首块结果。负优化点：`enAtomic` gate 漏配（非首块不开 atomic → 覆盖写丢更新）/ scope 漂移（Matmul 对象复用、End 后未清 atomic 隐含状态影响下一矩阵）/ gradPhiGm 漏预清零（首块写前 GM 有残留）。

硬件层面：scatter_pa 是 GM/cache 覆盖写越权（无 atomic 参与，纯唯一性假设）；mhc ProcessV1 是 Vector DataCopyPad atomic（UB→GM RMW），ProcessC1 是 cube L0C→GM atomic（Matmul `enAtomic` 参数）。算法层面：scatter_pa 的「唯一性假设」与 AC-035「kv_rms_norm_rope_cache 覆盖写」同构（indexGm/slotMapping 唯一性兜底）；mhc 的「按 offsetBS/vecRuntimesId 切片累加」与 AC-035「finalize_routing 按 rowIndex scatter-add」「mat_mul_v3 splitK enAtomic gate」同构（非首块开 atomic 累加）。

## 跨算子命中点

| 算子 | 类 | 命中分支 file:line | 失效模式 |
|---|---|---|---|
| scatter_pa_kv_cache_with_k_scale | attention | A5 SIMT KVCache scatter 覆盖写，`scatter_pa_kv_cache_with_k_scale_simt.h:82-85`（KV scatter 写 `keyCache[blk*kcStride0+head*kcStride1+off*kcStride2+elem*kcStride3]=key[...]`，同步写 valueCache）/ `:114-115`（Key-only scatter）/ `:144-145`（Value-only scatter）/ `:169-170`（KeyScale scatter）；slot guard `:76-77`（`slot<0 \|\| slot>=maxSlot continue`）；slot→物理块间接寻址 `:79-80`（`blk=UintDiv(slot,mBlk,sBlk); off=slot-blk*blockSize`）；末尾 `SetFlag<HardEvent::V_S>(0)+WaitFlag<HardEvent::V_S>(0)` `:315-316` 仅做 VF launch 后 V→S fence，不防 slot 重复 | slotMapping 出现重复（多 token 映同 page+off 物理槽）时覆盖写丢更新；slot guard 只防越界不防重复；唯一性假设未在 kernel/tiling 契约强制，上游违约即 lost update；DumpTensor 须沿 slotMapping 反向 trace 才见 slot 撞车；当前是「该开 atomic 没开」的条件触发负优化点 |
| mhc_pre_backward | mhc（反向梯度，1C2V Cube-Vector 融合） | ProcessV1 bias_grad（Vector 三件套）：`mhc_pre_backward_kernel.h:762-766`（gate `vecRuntimesId!=0` → `SetAtomicAdd<float>():763` → `DataCopyPad(workSpaceGm_[GetBiasGradOffset(coreId)],BiasOutBuf):764` → `PipeBarrier<PIPE_MTE3>():765` → `SetAtomicNone():766`；首块 `vecRuntimesId==0` 走 `:768` 普通 DataCopyPad）；ProcessC1 gradPhi（cube IterateAll 内建 atomic）：`:1003-1004`（`bool enAtomic=(offsetBS!=0); mm1.IterateAll(gradPhiGm_[offsetND],enAtomic)`，非首 BS 块 L0C→GM AtomicAdd）；调用点 ProcessV1Pipeline `:491`、ProcessC1Pipeline 循环 `:939-956` | ProcessV1：atomic gate 写反/首块误开 atomic 累加脏值；scope 漏 SetAtomicNone 污染 `:778/:793/:805/:815` 等无关 DataCopyPad；workspace 槽（per-coreId 切片）漏预清零；PipeBarrier 漏致 MTE3 未排空即覆写。ProcessC1：enAtomic gate 漏配（非首块不开 atomic→覆盖写丢 gradPhi）；gradPhiGm 漏预清零；mm1 对象复用下 atomic 隐含状态漂移影响后续 IterateAll；flag 配对 `CrossCoreWaitFlag(CROSS_CORE_WAIT_FLAG_C1):992` 与 1C2V 跨核同步失配致 hang（参 AC-016） |

> 锚点说明：两算子 file:line 均经源码 trace 锚定（`scatter_pa_kv_cache_with_k_scale_simt.h` 320 行、`mhc_pre_backward_kernel.h` ProcessV1 `:735-770` / ProcessC1 `:988-1006`）。scatter_pa 路径**当前无 SetAtomicAdd/DataCopyPad/asc_atomic_add**，是「覆盖写 + 唯一性假设」形态；mhc 是「Vector 三件套 + cube IterateAll enAtomic」双路径形态。覆盖 2 算子，与 AC-035（10 算子经典三件套形态）合起来无重叠。

## 判据信号

精度特征（强信号）：

- **scatter_pa_kv_cache_with_k_scale（覆盖写丢更新）**：slotMapping 有重复 token 时，cache 槽内容 = 最后一个写入 token 的值，前序 token 贡献全丢。指纹：**逐 token 单独跑 PASS、多 token 同 slot 才 FAIL**；DumpTensor 沿 slotMapping 反向找重复 slot 即可定位。区别于 AC-035 经典形态「累加结果偏大（脏值+partial）」，这里是「累加结果偏小（丢部分 token）」——因为根本没累加。
- **mhc_pre_backward ProcessV1 bias_grad**：bias_grad 输出系统性偏大（workspace 槽漏预清零 → 脏值+partial）或首块/非首块错位（gate 写反 → 首块累加到脏值、非首块覆盖写丢更新）。指纹：**仅多 chunk 场景失败**（单 chunk `vecRuntimesId==0` 全程不开 atomic，全过）；`vecRuntimesId>0` 才触发。
- **mhc_pre_backward ProcessC1 gradPhi**：gradPhi 输出在 BS 切块边界系统性错（非首块 enAtomic 漏配 → 覆盖首块结果）或全错（gradPhiGm 漏预清零）。指纹：**仅多 BS 块场景失败**（单块 `offsetBS==0` 全程 `enAtomic=false`，全过）；`totalLength_>SINGLE_M` 切多块才触发。
- **两者共有**：误差分位 p50=0、p90 小、p99/p99.9 抬高（仅边界 chunk/重复 slot 污染）；FP32 累加顺序差异（mhc 多块 atomic 顺序非确定）致 near-zero relative 差异。

排除信号（不是本 pattern）：

- scatter_pa 单 token 调用即失败 → 先查 SIMT 间接寻址/stride/head 维（参 gqa_group_head_writeback 的 head 维 guard），不属本 pattern；本 pattern 仅 slotMapping 重复触发。
- scatter_pa slot 越界（`slot>=maxSlot`）报错而非数值错 → slot guard（`:76-77`）问题，非 slot 重复；guard 已对仍数值错才回到本 pattern。
- mhc 反向 hang / 等 flag 超时 → AC-016 跨核 flag 配对（`CROSS_CORE_WAIT_FLAG_C1` 与 SetFlag 失配），不是 atomic scope 问题。
- mhc 单 chunk/单 BS 块即失败 → 数学公式/矩阵布局/cube tile 对齐问题，不属本 pattern；本 pattern 仅多块累加触发。
- gradPhi/bias_grad 写回字节非 32B 对齐致丢字节 → AC-008（blockLen 字节对齐），维度是写回粒度而非 atomic。

误用信号（修复反推错误）：

- scatter_pa 为「防丢更新」退回完整 contrib workspace + second finalize → AC-033 禁止路径，duration 大幅劣化；应改为 `asc_atomic_add`（SIMT 内建）而非退回 contrib。
- mhc ProcessV1 把 atomic gate 写成 `vecRuntimesId==0`（首块开 atomic）→ 首块累加到未清零 workspace 脏值，整块偏大；正确是首块普通写、非首块 atomic-add。
- mhc ProcessC1 把 `enAtomic` 写成恒 true（首块也开 atomic）→ 首块累加到 gradPhiGm 残留，须首块 `enAtomic=false` 写基线。

判别要点：scatter_pa 先确认 slotMapping 是否有重复（`np.unique(slotMapping).size < slotMapping.size`）；mhc 先确认是否多 chunk/多 BS 块（`vecRuntimesId>0` / `totalLength_>SINGLE_M`）；二者皆符即本 pattern。

## 规避

### scatter_pa_kv_cache_with_k_scale（唯一性假设 → 条件升级 atomic）

1. **slot 唯一性假设写进 tiling↔kernel 契约**：host tiling 校验 slotMapping 无重复（`slotMapping.unique().size == slotMapping.size`），或显式声明「允许重复则须走 atomic 路径」分流 TilingKey。不靠「上游恰好不重复」隐式兜底。
2. **若 slot 可能重复，scatter 写改 `asc_atomic_add`（SIMT 内建）**：`scatter_pa_kv_cache_with_k_scale_simt.h:82-85/114-115/144-145/169-170` 的直接赋值覆盖写，改成 SIMT `asc_atomic_add(__gm__ T*, val)` 线程粒度 RMW。但 KV cache 是「覆盖语义非累加语义」（新 K/V 覆盖旧 cache 行，不是累加），转 atomic-add 语义错——正确升级路径是**先按 slot 清零 cache 槽再覆盖写**，或**scatter 前对重复 slot 做唯一化预处理**（host 侧 dedup），而非无脑 atomic-add。
3. **slot guard 补 head 维（与 gqa_group_head_writeback 互引）**：`:76-77` 的 slot guard 只防 slot 越界；若 scatter 按 head 物理块粒度写回，须补 head 维 guard 防 head 越界（参 P_gqa_group_head_writeback）。
4. **末尾 fence 保留**：`:315-316` 的 `SetFlag<HardEvent::V_S>(0)+WaitFlag<HardEvent::V_S>(0)` 是 SIMT VF launch 后 V→S 收尾，必须保留（防 VF 未完成即返回），但此 fence 不防 slot 重复，不要误以为加了 fence 就防丢更新。

### mhc_pre_backward（双路径 atomic 纪律）

5. **ProcessV1 bias_grad 三件套 scope 严格夹**：`SetAtomicAdd<float>():763 → DataCopyPad:764 → PipeBarrier<PIPE_MTE3>():765 → SetAtomicNone():766`，scope 不跨 `:778/:793/:805/:815` 等无关 DataCopyPad。gate `vecRuntimesId!=0`（非首块才 atomic）不可写反。
6. **ProcessC1 enAtomic gate 与首块对齐**：`enAtomic=(offsetBS!=0)` 首块（offsetBS==0）`enAtomic=false` 写基线，非首块 `enAtomic=true` 累加；`mm1.End():1005` 后若 mm1 对象复用，确认 atomic 隐含状态不漂移到下一 IterateAll。
7. **workspace 槽与 gradPhiGm 预清零**：bias_grad 的 per-coreId workspace 槽（`GetBiasGradOffset(coreId)`）与 gradPhiGm 在首块写前必须清零——host 侧 `at::zeros` 或 kernel Pre 阶段 `InitOutput+SyncAll`。mhc 是 1C2V 算子，Pre 清零后须 `SyncAll` 保证 cube+vec 起点=0（参 AC-016 1C2V 集体队列规则）。
8. **PipeBarrier 不可省**：`:765` 的 `PipeBarrier<PIPE_MTE3>()` 确保 atomic DataCopyPad 排空再 `SetAtomicNone`，否则 atomic 写未落地就关 scope 致丢更新。

### 不要这样修

9. **scatter_pa 不要无脑改 atomic-add**：KV cache 是覆盖语义（新 K/V 替换旧行），atomic-add 会把新值加到旧 cache 上语义错。正确是 host dedup slotMapping 或先清槽再覆盖写，不是 atomic-add。
10. **mhc ProcessV1 不要把 scope 跨出 DataCopyPad**：`:763-766` 的 atomic scope 若跨到 `:778`（invRms 读）/`:793`（hMix 读）/`:805`（hMixGrad 写）/`:815`（invRmsGrad 写），这些无关搬运被错误串行化为 RMW，性能劣化甚至数据错。
11. **mhc ProcessC1 不要靠「mm1.IterateAll 自带 atomic 不用管」**：`enAtomic` 是参数非默认，漏传或恒传 true 都错——必须按 `offsetBS!=0` 动态判定。
12. **不退回完整 contrib workspace + second finalize**：scatter_pa/mhc 的丢更新问题应修 atomic 落点/gate/预清零，不应退回 second finalize（AC-033 禁止）。

### 验证纪律

13. scatter_pa 修复后必测 **slotMapping 有重复** 的 case（多 token 映同 page+off），不能只测 slotMapping 唯一的普通 case；须沿 slotMapping 反向 trace 物理槽归属验证无丢更新。
14. mhc 修复后必测 **多 chunk（`vecRuntimesId>0`）+ 多 BS 块（`totalLength_>SINGLE_M`）** 的 case，不能只测单 chunk 单块；bias_grad 与 gradPhi 分别验证（两条独立 atomic 路径）。

## 关联技巧互引

- **AC-035 atomic_scatter_add_datacopypad（同 pattern 总览）**：本文件是其变体补全。AC-035 覆盖 gmm/attention/moe/nn-matmul/posembedding 10 算子的经典 `SetAtomicAdd+DataCopyPad+SetAtomicNone` 三件套形态；本文件补 `scatter_pa_kv_cache_with_k_scale`（SIMT 覆盖写 + 唯一性假设，**该开 atomic 没开**的条件触发形态）与 `mhc_pre_backward`（Vector 三件套 + cube IterateAll `enAtomic` 高阶 API 隐式 atomic 双路径形态）。判别按「丢更新 vs 累加脏值」+「slotMapping 重复 / 多块切分才触发」统一指纹；形态按 atomic 落点（无 atomic / Vector DataCopyPad / cube L0C）区分。
- **techniques/X09-atomic-scatter-add-inplace**：本 pattern 的正向技巧侧。X09 讲「inplace scatter-add 何时选、A2A3 vs A5 落点差异、shape 驱动阈值」；mhc ProcessV1/ProcessC1 是 X09「Vector DataCopyPad atomic」与「cube L0C atomic」两条落点的真实双路径算子。scatter_pa 是 X09「覆盖写 vs atomic-add」边界的条件触发案例（KV cache 覆盖语义不直走 atomic-add，须 host dedup 或清槽）。
- **P_gqa_group_head_writeback（attention scatter 写回族）**：scatter_pa_kv_cache_with_k_scale 在两文件中均出现，但角度不同——本文件讲「slotMapping 重复致 scatter 覆盖写丢更新」（atomic 视角），P_gqa 讲「head 维 guard 缺失致 scatter 跨 group 污染」（group 边界视角）。scatter_pa 的 slot guard（`:76-77`）与 head 维 guard 是两个独立维度，须分别处理（slot 唯一性 + head 边界）。
- **AC-016 mixed_aic_aiv_coreidx_crosscore_hang**：mhc_pre_backward 是 1C2V（cube+vec）算子，ProcessC1 的 `CrossCoreWaitFlag(CROSS_CORE_WAIT_FLAG_C1):992` 与 1C2V 跨核 SetFlag 配对失配致 hang/507014。本 pattern 讲 atomic 纪律（scope/gate/预清零），AC-016 讲跨核 flag 配对——atomic 与跨核 flag 是两个独立维度，hang 走 AC-016，丢更新走本 pattern。
- **AC-033 ops_guided_finalize_routing_atomic_scatter**：姊妹 pattern。scatter_pa 若为防丢更新退回完整 contrib + second finalize 即 AC-033 禁止路径（duration 4.5x~24x 劣化）；正确是修 atomic 落点/host dedup，不退回 finalize。
- **AC-008 datacopypad_blocklen_byte_alignment**：mhc ProcessV1 `:764` 的 DataCopyPad 写回若 blockLen（`:761 fusionSize_*sizeof(P)`）非 32B 对齐致丢字节，先按 AC-008 字节对齐判，再回到本 pattern 的 atomic scope。两维度独立（写回粒度 vs atomic 纪律）。
