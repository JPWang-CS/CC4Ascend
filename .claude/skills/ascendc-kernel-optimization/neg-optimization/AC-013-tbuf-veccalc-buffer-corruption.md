# tbuf_veccalc_buffer_corruption（TBuf<VECCALC> 多 buffer 物理相邻被向量操作越界覆盖）（AC-013）

> `TBuf<VECCALC>` 在同一 `TPipe` 内按连续 UB 地址分配多个 buffer。某 buffer 上的 `Duplicate`/`Cast`/`Add`/`Muls` 按对齐粒度（32B / `UB_ALIGN`）写入时，物理写入范围可超出该 buffer 的逻辑大小，覆盖物理相邻 buffer 的数据。被覆盖 buffer 后续读到脏数据，表现为**全片垃圾值 / 大面积 mismatch（70%+）**，不是 tail 边界小误差。这是 TBuf 内存布局的隐式陷阱——开发者以为各 buffer 相互独立，实际物理相邻且无保护。

## pattern 本质（什么失效、为什么——硬件/算法根因）

`TBuf<QuePosition::VECCALC>` 是**持久化、无队列语义**的 UB 工作区：`TPipe::InitBuffer(TBuf, bytes)` 把各 TBuf 在同一 UB 段内背靠背切分，物理地址连续、中间无 guard page、无越界检测硬件。Vector 指令（`Duplicate`/`Cast`/`Add`/`Muls`/`Axpy`）按 32B 元素粒度发起写事务，逻辑 `count` 不是元素数对齐而是物理写事务对齐：当 `count*sizeof(T)` 不是 32B 整数倍时，硬件向上取整到 32B 边界，多写的尾拍落到**相邻下一个 TBuf 的头几个元素**。

根因不在算法语义，在**TBuf 物理布局契约 + Vector 写对齐粒度**两层叠加：

- **TBuf 物理相邻无隔离**：`TPipe` 把同次 `InitBuffer` 序列的 TBuf 顺序贴排，`pipe->InitBuffer(A, sizeA)` 后紧接 `pipe->InitBuffer(B, sizeB)`，B 的物理首地址 = A 的物理尾地址。无 padding、无越界 trap。
- **Vector 写对齐向上取整**：`Duplicate(buf, val, count)` 当 `count*sizeof(T) % 32 != 0` 时，实际写事务覆盖 `ceil(count*sizeof(T), 32)` 字节，多出的字节写到下一个 TBuf 头部。
- **持久化放大**：TBuf 跨方法调用持久化（`softmaxMaxBuff`/`scaleBuf_`/`xF32Buf_` 类），被覆盖的脏数据在后续多次迭代中反复读用，错误扩散到全片。

这与 AC-012（MTE3 异步写回复用 UB）症状相近但根因不同：AC-012 是流水线反向依赖缺失（时序问题），AC-013 是物理布局越界（空间问题）。AC-013 单 task / 单迭代就触发，不依赖多 task 边界。

非 bug 边界：

- TBuf 数量少（≤4）且各 buffer 逻辑大小都是 32B 整数倍时，物理间距通常足够，本 pattern 不触发。
- `TQue`（VECIN/VECOUT）有队列语义与 ping-pong 隔离，`AllocTensor/DeQue/EnQue` 提供 buffer ownership 轮转，**不易触发本 pattern**——这是 arch35 把部分 TBuf 改 TQue 降低风险的原理。
- 错误集中在 tail row / tail col / 单一 blockLen 边界 → 转 AC-008（字节对齐截断）或 AC-006（逻辑边界截断）。

## 跨算子命中点（全 manifestations）

### attention 类（共享 FIA/FA/PFA/MLA tiling+kernel framework）

| 算子 | 类 | 命中分支 file:line | 失效模式 |
| --- | --- | --- | --- |
| attention-common（共享 FIA/FA/PFA/MLA tiling+kernel；被 fused_infer_attention_score / flash_attention_score / prompt_flash_attention / *_mla / sparse / quant variants 消费） | attention | `attention/common/op_kernel/arch22/fia_block_vec_nonquant.h:355-385` `InitBuffers` 在同一 TPipe 分配 6 个 TBuf：`tmpBuff1`(:366/`:199`)、`softmaxMaxBuff`(:369/`:200`)、`softmaxExpBuff`(:370/`:201`)、`softmaxSumBuff`(:371/`:202`)、`softmaxMaxDefaultBuff`(:373/`:203`)、`softmaxSumDefaultBuff`(:374/`:204`)；紧接 `Duplicate(softmaxMaxDefaultUb, SOFTMAX_MIN_NUM, SOFTMAX_TMP_BUFFER_SIZE/sizeof(COMPUTE_T))`(:383) + `Duplicate(softmaxSumDefaultUb, 0.0, ...)`(:384) | `SOFTMAX_TMP_BUFFER_SIZE` 若非 32B 整数倍（COMPUTE_T=fp32 时 SOFTMAX_TMP_BUFFER_SIZE%4≠0）→ `Duplicate` 写事务向上取整覆盖相邻 `softmaxSumDefaultBuff`/`softmaxMaxBuff` 头部；后续 `softmaxMaxDefaultUb`/`softmaxSumDefaultUb` 在 `ElewiseCompute` 多次复用读脏数据 → softmax 全片垃圾值。`preLoadNum` 倍数(:369-371)放大各 buffer 物理占用但不改变对齐风险。该 InitBuffers 被 FIA/FA/PFA/MLA/sparse/quant variants 共享，一处错全族崩 |

### MC2 类（HCCl window-based AllToAll combine teardown）

| 算子 | 类 | 命中分支 file:line | 失效模式 |
| --- | --- | --- | --- |
| moe_distribute_combine_teardown（HCCl window-based AllToAll combine：per-expert token 写 RDMA window + 轮询状态位 + weighted-sum(expertScales*dataOut) + 可选 shared-expert add，cast 回 bf16/fp16） | MC2 | arch22 `mc2/moe_distribute_combine_teardown/op_kernel/arch22/moe_distribute_combine_teardown.h:242-253` `AlltoAllBuffInit` 在同一 TPipe 分配 9+ TBuf：`statusBuf_`(:242/`:148`，`sendRankNum_*UB_ALIGN`)、`expertIdsBuf_`(:243/`:141`，`axisBS_*axisK_*4`)、`expandScalesBuf_`(:244/`:142`)、`tokenBuf_`(:245/`:147`，`axisH_*sizeof(ExpandXType)`)、`rowTmpFloatBuf_`(:246/`:143`)、`mulBuf_`(:247/`:144`)、`sumFloatBuf_`(:248/`:145`)、`indexCountsBuf_`(:249/`:146`)、`gatherMaskOutBuf_`(:251/`:149`)、`gatherTmpBuf_`(:252/`:150`)、`statusSumOutBuf_`(:253/`:151`)；Vector 写点 `Duplicate(sumFloatBufLocal, 0, axisH_)`(:342)、`Muls(mulBufLocal, rowTmpFloatLocal, scaleVal, processLen)`(:358)、`Add(sumFloatBufLocal, sumFloatBufLocal, mulBufLocal, processLen)`(:360)、`Add(sumFloatBufLocal, sumFloatBufLocal, rowTmpFloatLocal, processLen)`(:381)、`Cast(sumBufLocal, sumFloatBufLocal, CAST_RINT, processLen)`(:386) | arch22 路径：当前 `moeExpertPerRankNum=1` 且 shape 白名单固定，`axisH=7168` 时各 buf 物理间距够（`:245` tokenBuf 14336B、`:246-248` 三个 float buf 各 28672B），未触发。若扩 shape（axisH 增大 → float buf 占满 UB 挤近）或加 buf，`Duplicate/Muls/Add` 的 `processLen` 非 8 元素对齐（fp32 32B=8 元素）→ 尾拍覆盖相邻 buf。arch35 `arch35/moe_distribute_combine_teardown_arch35.h:222-232` 已把 `indexCountsQueue_/expertIdsQueue_/expandScalesQueue_`(:111-113) 改 TQue + `AllocTensor/EnQue/DeQue`(:299-316) 轮转，降低该风险（但仍留 `rowTmpFloatBuf_/sumFloatBuf_/mulBuf_/tokenBuf_/statusBuf_` 5 个 TBuf 物理相邻）。若在 arch22 路径误把 `Duplicate(sumFloatBufLocal,0,axisH_)`(:342) 的 `axisH_` 改成非 8 对齐值或紧邻 `mulBuf_` 头部写 → 触发 |

### MHC 类（multi-head circular post-processing）

| 算子 | 类 | 命中分支 file:line | 失效模式 |
| --- | --- | --- | --- |
| mhc_post（MHC post：hPost·hOut + 可选 hRes·x 加权求和，cast 回 bf16/fp16） | mhc | Membase 路径 `mhc/mhc_post/op_kernel/arch22/mhc_post.h:66-68` 声明 3 个 VECCALC TBuf `hOutF32Buf_`/`xF32Buf_`/`outF32Buf_`，`:128-130` `InitBuffer(hOutF32Buf_, dInner*sizeof(float))` + `InitBuffer(xF32Buf_, xFactor_*dInner*sizeof(float))` + `InitBuffer(outF32Buf_, dInner*sizeof(float))`；`xFactor_=1` 默认，`USE_PERMANENT_X==1` 时 `xFactor_=tilingData_->n`(:103-105) 放大 xF32Buf_；Vector 写点 `Cast(hOutF32, hOutTile, CAST_NONE, dNum)`(:180/`:215`)、`Cast(xF32, xTile, CAST_NONE, dNum)`(:189)/`Cast(xF32, xTile, CAST_NONE, n*dNumAlign)`(:216)、`Muls(outF32, hOutF32, scalar, dNum)`(:185/`:221`)、`Axpy(outF32, xF32[...], scalar, dNum)`(:190/`:224`)、`Cast(outputTile, outF32, CAST_RINT, dNum)`(:194/`:228`)。Regbase 路径 `arch35/mhc_post_regbase.h:61-68` 5 个 TQue(`hOutTileQueue_/xTileQueue_/hResTileQueue_/hPostTileQueue_/yTileQueue_`)+ 1 个 `yTileBuf_`(:68/`:112`)，`InitBuffer(yTileBuf_, nInner*dInner*sizeof(float))`(:112)；regbase 用 `Cast(yTileLocal, yTileBuf, CAST_RINT, nTimes*dAlign)`(:187/`:271`) 写回 | Membase：`USE_PERMANENT_X=1` 且 `n` 大时 `xF32Buf_`=`n*dInner*4` 字节接近 UB 上限，与相邻 `outF32Buf_`(物理排在 xF32Buf_ 后)物理间距收紧；`Cast(xF32, xTile, CAST_NONE, n*dNumAlign)`(:216) 中 `dNumAlign` 非 8 元素对齐 → 尾拍覆盖 `outF32Buf_` 头部 → `Muls/Axpy` 读到脏 `outF32` 初值 → 输出全片偏差。regbase：`yTileBuf_` 单 TBuf 物理独占（5 个 TQue 有队列隔离），但 `nInner*dInner*sizeof(float)` 大时挤占 UB；`nTimes*dAlign` 非 8 对齐 → Cast 尾拍越过 yTileBuf_ 边界进入相邻 TQue slot → 若该 slot 正被 ping-pong 复用 → 稀疏 mismatch。n=4/d 大时 xF32Buf_(Membase)/yTileBuf_(regbase) 接近 UB 上限需警惕 |

## 判据/信号（怎么识别——现象/精度特征）

精度特征（强信号）：

- 基础 case 偶尔通过、偶尔**大面积 mismatch（70%~80%）**，误差绝对值极大（`abs_max > 70`），远超正常精度误差。
- 错误**不与 tail/boundary case 关联**，所有元素全面偏差——区别于 AC-008（tail 行/列）/ AC-006（逻辑边界截断）的局部性。
- 局部数学修正（改公式、改 stride、改 round mode）无效；只有在某 buffer 内容被"刷新/重新加载"后才恢复正确（`RefreshX2ScaleFp32` 类修复范式）。
- 对怀疑被覆盖的 buffer 在两次使用间各插 `DumpTensor`，值莫名改变但代码中无对该 buffer 的显式写入 → 高度命中。

按算子类的特异性信号：

- attention-common：softmaxMax/Exp/Sum/Default TBuf 复用密集，全族算子（FIA/FA/PFA/MLA/sparse/quant）共享同一 `InitBuffers`，一处错全族崩；mismatch 表现为 attention 输出全片 NaN/Inf 或极大值。
- MC2 teardown：单 rank / `moeExpertPerRankNum=1` / 固定 shape 白名单 PASS；扩 shape（axisH 增大）或加 buf 后稀疏不规则 mismatch，典型于 `Duplicate(sumFloatBuf_,0,axisH_)` 或 `Muls/Add` 的 `processLen` 非 8 元素对齐时。
- mhc：`USE_PERMANENT_X=1` 且 `n` 大（xF32Buf_ 放大 n 倍）时触发；`n=4`/`d` 大时 xF32Buf_(Membase)/yTileBuf_(regbase) 接近 UB 上限；表现为 hOut·hPost 加权求和结果全片偏差。

排除信号（不是本 pattern）：

- 错误集中在 tail row / tail col / 单一 blockLen 边界 → AC-008（字节对齐截断）或 AC-006（逻辑边界截断）。
- bf16 case 全片垃圾值但 fp16 正常 → AC-011（Cast roundMode），先排 cast round mode 再排本 pattern。
- 单 task PASS、多 task（`tasksPerCore>1`）/ 多 pingpong 稀疏 mismatch → AC-012（流水线排空 MTE3_V 反向依赖）。
- 表现为 kernel hang / 等 flag 超时 → AC-016（跨核 flag 配对）。
- 同址 UB 先 `Duplicate`（PIPE_V 预清零）后 MTE2 `DataCopyPad` 覆写，`PIPE_ALL` 只让 fp16 部分收敛 → AC-049（同址 V→MTE2 writer race）。

## 规避（怎么写 kernel 不踩——正向建议）

1. **buffer 逻辑大小强制 32B 整数倍**：`pipe->InitBuffer(buf, alignUp(logicalBytes, 32))`，杜绝 Vector 写事务向上取整越界。对 `SOFTMAX_TMP_BUFFER_SIZE`/`dInner*sizeof(float)` 等动态值先对齐再传 `InitBuffer`。
2. **`count` 强制 8 元素对齐（fp32）/ 16 元素对齐（fp16/bf16）**：`Duplicate`/`Cast`/`Add`/`Muls`/`Axpy` 的 count 参数按 `sizeof(T)` 对齐到 32B 边界，避免尾拍。注意：count 对齐不能越界写入目标 buffer 自身（先保证逻辑大小 ≥ 对齐后 count）。
3. **降低持久化 buffer 内存占用**：跨多次迭代保持数据的 buffer 用更紧凑 dtype 存（bf16 代替 fp32），减少物理占用、增大与相邻 buffer 间距。范例：x2Scale 以 bf16 存 `scaleBf16Buf_`，每次 `ProcessOneBatch` 前 `Cast(scaleFp32Buf_, scaleBf16Buf_, CAST_RINT, count)` 重新生成 fp32 版本（`RefreshX2ScaleFp32` 范式）。
4. **使用前重新加载，不依赖 UB 跨方法持久化**：每次使用前从 GM 或紧凑格式 buffer 重新 Cast/Copy 到工作 buffer，避免脏数据跨调用累积。
5. **TBuf → TQue 改造**：把持久化 TBuf 改 `TQue<VECIN/VECOUT, depth>`，用 `AllocTensor/EnQue/DeQue` 提供 buffer ownership 轮转与 ping-pong 隔离。arch35 moe_distribute_combine_teardown 把 `indexCountsQueue_/expertIdsQueue_/expandScalesQueue_` 改 TQue 即此范式（`arch35/moe_distribute_combine_teardown_arch35.h:111-113,222-224,299-316`）。
6. **减少同时活跃 buffer 数**：部分 buffer 合并分时复用（time-shared），减少 TBuf 中同时分配数量。
7. **验证**：怀疑被覆盖的 buffer 使用前后各插 `DumpTensor`，对比两次 dump 值是否一致；不一致即命中。
8. **修复回归顺序**：先回跑原 FAIL 的基础 case，再回跑全量 correctness；不能在缩小 shape PASS 后直接收——本 pattern 在大 shape / 多 buf 时才暴露。

按算子类的特异性规避：

- attention-common（softmaxMax/Exp/Sum/Default 6 TBuf 共享 InitBuffers）：`SOFTMAX_TMP_BUFFER_SIZE` 编译期定死为 32B 整数倍；改 `preLoadNum` 倍数时同步复核各 buffer 物理占用总和 ≤ UB。改 `InitBuffers` 必须全族（FIA/FA/PFA/MLA/sparse/quant）回归。
- MC2 teardown（arch22 9+ TBuf / arch35 5 TBuf+3 TQue）：扩 axisH / 加 buf 前先做 UB 预算（各 buf 字节数累加 + 32B 对齐余量），物理间距不够的 buf 优先改 TQue。`Duplicate(sumFloatBuf_,0,axisH_)` 的 `axisH_` 先对齐到 8（fp32）。
- mhc（Membase 3 TBuf / Regbase 5 TQue+yTileBuf_）：`USE_PERMANENT_X=1` 时 `xF32Buf_=n*dInner*4` 先 32B 对齐；`n` 大时优先评估改 TQue 或分时复用 `xF32Buf_` 与 `outF32Buf_`（二者不同时活跃）。Regbase `yTileBuf_=nInner*dInner*4` 同理对齐。

## 关联优化技巧（与哪些 techniques/ 技巧相关，互引）

- **AC-012 multi_task_pipeline_drain** — 症状最易混淆的负优化对。AC-012 是 MTE3 异步写回 UB 复用的**时序**问题（多 task 边界稀疏 mismatch），AC-013 是 TBuf 物理相邻 Vector 写越界的**空间**问题（单 task 全片垃圾值）。排查顺序：先看是否单 task 触发（AC-013）/ 多 task 触发（AC-012），再看 mismatch 分布（全片 vs 稀疏不规则）。`fia_block_vec_nonquant.h:383-384` 的 `Duplicate` 同时是两 pattern 的潜在命中点——AC-013 关注其写越界覆盖相邻 TBuf，AC-012 关注其异步排空时序。
- **AC-008 datacopypad_blocklen_byte_alignment** — 同为字节对齐类陷阱。AC-008 是 `DataCopyPad` 写回 GM 的 `blockLen`/`validRows*sizeof(dtype)` 非 32B 对齐截断，AC-013 是 Vector 写 UB 的 count 非 32B 对齐越界。前者写 GM、后者写 UB；前者丢数据（截断）、后者毁数据（覆盖相邻）。二者对齐纪律同源，写 kernel 时一并检查。
- **AC-011 cast_bf16_roundmode** — Cast 操作的两类失效。AC-011 是 Cast 的 RoundMode 字段错（bf16 用 CAST_NONE → 垃圾值），AC-013 是 Cast 的 count 越界（尾拍覆盖相邻 TBuf）。同一处 `Cast(dst, src, RoundMode, count)` 调用，RoundMode 错走 AC-011，count 越界走 AC-013；bf16 全片垃圾值先排 AC-011，count 对齐再排 AC-013。
- **AC-049 vector_preclear_mte2_same_ub_race** — 同址 UB 复用的另一形态。AC-049 是同址先 PIPE_V `Duplicate` 预清零、后 MTE2 `DataCopyPad` 覆写的 writer race（同 buffer 不同 pipeline），AC-013 是不同 buffer 物理相邻的越界覆盖（不同 buffer 同 pipeline）。`PIPE_ALL` 修复在 AC-049 只部分收敛、在 AC-013 完全无效——区分二者看是否同址。
- **X15-fp32-accumulate-cast-roundmode**（techniques）— fp32 中间累加 + 末段 cast 回输出 dtype 的正向范式。本 pattern 的"紧凑 dtype 存储持久化 buffer、用前重新 Cast"规避（`RefreshX2ScaleFp32` 范式）即 X15 的反向应用：X15 讲为什么 fp32 bridge，本负优化讲持久化 buffer 用 fp32 占 UB 过大引发的物理相邻覆盖，二者权衡 fp32 中间精度 vs UB 物理布局。
- **TQue ping-pong / buffer ownership**（pipeline.md / quebuf.md）— 本 pattern 的核心规避手段。把持久化 TBuf 改 TQue + AllocTensor/EnQue/DeQue 轮转，用队列语义替代裸 TBuf 物理相邻布局。arch35 moe_distribute_combine_teardown 的 TBuf→TQue 改造（`indexCountsQueue_/expertIdsQueue_/expandScalesQueue_`）即此范式落地。
