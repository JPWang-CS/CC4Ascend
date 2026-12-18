# DumpTensor 调试流程

本文件覆盖 `precision-debugger.md` 中的三类拓扑：

- `type-A-vector`：纯 Vector 算子，如 elementwise、activation、quant-only、LayerNorm。
- `type-B-cube-vector`：线性 Cube+Vector 融合，如 MatMul+Activation、MatMul+Quant。
- `type-C-multistage`：两段以上 C/V stage，V→C→V dynamic quant、C→V→C、C→V→C→V、workspace handoff loop，或动态 routing/scatter/gather/atomic add/collision writeback 等类似算子。

核心原则：先缩小 case，再沿数据流分段验证。不要看到最终输出错就只改最后一步；某个阶段输出错误时，先回查该阶段输入，再查公式、API 参数、offset、同步和 tail 分支。

## 进入条件

只在以下条件同时满足时使用：

1. validation 命令能正常返回；
2. 失败是数值 mismatch，而不是 compile/import/runtime/timeout；
3. 轻量检查不能解释问题，或一轮轻量修复后仍失败；
4. 需要用中间张量证据确认 Cube、Vector、workspace handoff、DataCopy、同步或 tail 行为。

**命令未能返回前禁止插入 DumpTensor。** timeout/hang 先交 `execution-debugger.md`。

## 通用流程

1. 将失败用例缩到最小可复现，`debug_case.csv` 只保留 1 条 case。
2. 先确认 debug case 仍然复现：

```bash
<SKILL_DIR>/scripts/evaluate_ascendc.sh current_task debug
```

3. 按 topology 选择点位，首轮只看首核、首轮、首 tile/slot，`dumpSize=8/16/32`。
4. 同一轮只插少量 probe，优先验证相邻生产端/消费端是否一致。
5. 运行时将输出重定向到日志，按 `desc` 过滤：

```bash
<SKILL_DIR>/scripts/evaluate_ascendc.sh current_task debug > debug_dump.log 2>&1
grep -B1 "desc=300" debug_dump.log
```

6. 将 probe 点位、关键数值和结论追加到 `current_task/ascendc_debug_trace.md`。
7. 定位完成后移除所有 DumpTensor，再跑 debug/basic/general/all 回归。

```bash
<SKILL_DIR>/scripts/evaluate_ascendc.sh current_task debug
<SKILL_DIR>/scripts/evaluate_ascendc.sh current_task basic
<SKILL_DIR>/scripts/evaluate_ascendc.sh current_task general
<SKILL_DIR>/scripts/evaluate_ascendc.sh current_task all
```

## Desc 编号约定

| 范围 | 阶段 | 典型内容 |
| --- | --- | --- |
| 100-199 | C 输入 | 进入 Cube 的 A、B、bias；多阶段中用于当前 C stage 的直接输入。 |
| 200-299 | C 中间 | Cube 内中间量，只有确实需要时才 dump。 |
| 300-399 | C 输出 | Cube 写到 Workspace/GM 的结果，如 C_raw、S、O_tmp。 |
| 400-499 | V 输入 | Vector 从 GM/Workspace/queue 读入后的数据。纯 Vector 主输入也从 400 开始。 |
| 500-599 | V 中间 | activation、scale、round、clamp、mask、routing/logit 等中间步骤。 |
| 600-699 | V 输出 | Vector 写 GM 或写下一阶段 workspace 前后的结果。 |

多阶段算子使用 `desc + slot` 区分同类点位，例如 `300+slot` 表示第 `slot` 段 Cube 输出。第二条 Cube 链路可用 `310+slot`，最终输出可用 `650+slot`，避免 desc 冲突。

## Topology A：纯 Vector

适用于单核或线性 Vector 数据流，不涉及 Cube/MMAD。

### A1：验证输入

在 GM→UB 的 DataCopy 后、Compute 前 dump：

```cpp
LocalTensor<T> inputLocal = inQueue.DeQue<T>();
DumpTensor(inputLocal, 400, 32);       // V输入：主数据
DumpTensor(scaleLocal, 410, 16);       // V输入：scale，可选
DumpTensor(zeroPointLocal, 420, 16);   // V输入：zero_point，可选
```

若 `desc=400/410/420` 已错误，先查 GM offset、shape/stride、DataCopy/DataCopyPad 参数、dtype 和 tiling。

### A2：验证中间计算

每个复合步骤后 dump，不要跳到最终输出：

```cpp
Muls(tmpLocal, inputLocal, 1.702f, tileLength);
DumpTensor(tmpLocal, 500, 32);   // V中间：1.702 * x

Sigmoid(sigLocal, tmpLocal, tileLength);
DumpTensor(sigLocal, 510, 32);   // V中间：sigmoid

Mul(outputLocal, inputLocal, sigLocal, tileLength);
DumpTensor(outputLocal, 600, 32); // V输出
```

Quant/Dequant 重点拆开 scale、round、zero_point、clamp、cast：

```cpp
Muls(scaledLocal, inputLocal, scaleVal, tileLength);
DumpTensor(scaledLocal, 500, 32);

Cast(roundedLocal, scaledLocal, RoundMode::CAST_RINT, tileLength);
DumpTensor(roundedLocal, 510, 32);

Adds(shiftedLocal, roundedLocal, (float)zeroPoint, tileLength);
DumpTensor(shiftedLocal, 520, 32);

Mins(clampedLocal, shiftedLocal, 127.0f, tileLength);
Maxs(clampedLocal, clampedLocal, -128.0f, tileLength);
DumpTensor(clampedLocal, 530, 32);
```

### A3：验证输出

在写回 GM 前 dump：

```cpp
DumpTensor(outputLocal, 600, 32);
outQueue.EnQue(outputLocal);
```

`desc=600` 正确但 GM 输出错误时，优先查 CopyOut offset、DataCopy/DataCopyPad、queue 生命周期和 V→MTE3 同步。

## Topology B：Cube+Vector 线性融合

典型数据流：

```text
[GM: A, B] --Cube/MMAD--> [Workspace/GM: C_raw]
       --Vector read--> [UB: C_raw]
       --Activation/Quant/Dequant--> [UB: Output]
       --DataCopy--> [GM: Output]
```

### B1：验证 Cube 输入

在 LoadData 中，搬到 L1/L0 前直接 dump GM 上的 ND 数据：

```cpp
uint64_t aOffset = bx * tileM * K;
uint64_t bOffset = t * tileK * N;
DumpTensor(aGm_[aOffset], 100, 32);   // C输入：A
DumpTensor(bGm_[bOffset], 101, 32);   // C输入：B
```

不要优先 dump L1/L0 的 NZ 格式，ND 格式更容易和 CPU golden 对齐。

### B2：验证 Cube 输出

在 MMAD/Fixpipe 写 Workspace/GM 后、通知 Vector 前 dump：

```cpp
Fixpipe(dstGm_[wsOffset], cL0, fixParams);
DumpTensor(dstGm_[wsOffset], 300, 32);  // C输出：C_raw
```

`desc=300` 错误时，按顺序查：

1. `desc=100/101` 输入是否正确；
2. LoadNdGmToNzL1 / MMAD / Fixpipe 参数；
3. M/N/K、stride、tail、bias/scale；
4. Fixpipe 是否在 CrossCoreSetFlag 前完成。

### B3：验证 Vector 读入

Vector 从 Workspace/GM 读入后 dump：

```cpp
CrossCoreWaitFlag<0x2>(SIG_C_READY);  // 如存在跨核同步
DataCopy(cUb, wsGm_[wsOffset], tileSize);
DumpTensor(cUb, 400, 32);  // V输入：读入 C_raw
```

`desc=300` 正确但 `desc=400` 错误时，优先怀疑同步、offset、slot、DataCopy 参数，而不是数学公式。

### B4：验证 Vector 后处理与最终输出

Activation/Quant 每个步骤后用 500-599，写 GM 前用 600-699：

```cpp
Muls(scaledUb, cUb, scaleVal, tileSize);
DumpTensor(scaledUb, 530, 32);

Cast(roundedUb, scaledUb, RoundMode::CAST_RINT, tileSize);
DumpTensor(roundedUb, 540, 32);

DumpTensor(outUb, 600, 32);  // 写 GM 前
DataCopy(outGm_[outOffset], outUb, copySize);
```

若 `desc=600` 正确但最终输出错误，查 CopyOut offset、tail 写回、DataCopyPad、V→MTE3 依赖。

## Topology C：多阶段 CV Graph

适用于两段以上 C/V stage，V→C→V dynamic quant、C→V→C、C→V→C→V、workspace handoff loop，或动态 routing/scatter/gather/atomic add/collision writeback 等类似算子。不要按固定形状套模板，先画当前算子的 stage graph，再在每条边上布 producer/consumer probe。

常见 CV graph：

```text
V->C->V dynamic quant:
[GM: A/B] --V0 quant/scale--> [Workspace: int8 A/B + s1/s2]
          --C1 MMAD-->        [Workspace: int32 partial]
          --V1 dequant-->     [GM: output]

C->V->C staged matmul:
[GM: A/B] --C0 MMAD-->        [Workspace: C0_raw]
          --V1 quant/pack-->  [Workspace: next C input]
          --C2 MMAD-->        [Workspace/GM: C2_raw]

C->V routing/scatter:
[GM: A/B] --C0 MMAD-->        [Workspace: int32 tile]
          --V1 dequant/scale/logit--> [UB: contribution]
          --atomic scatter--> [GM: y[rowIndex + offset]]
```

### C0：先画 Stage Graph

在插 DumpTensor 前，用 3-6 行写入 `current_task/ascendc_debug_trace.md`：

```text
stage0=V0 dynamic quant: GM x1/x2 -> wsA/wsB/wsS1/wsS2
edge0=V0->C1: wsA/wsB/wsS1/wsS2 visible before CrossCoreSetFlag(V2C)
stage1=C1 MMAD: wsA/wsB -> wsPartial
edge1=C1->V1: wsPartial visible before CrossCoreSetFlag(C2V)
stage2=V1 dequant/accum: wsPartial + wsS1/wsS2 -> out
```

如果无法画出 stage graph，先回到 `precision-debugger.md` 的轻量检查，不要盲插。

### C1：V→C 边，验证 Vector 产物是否被 Cube 正确消费

用于 dynamic quant、pack、preprocess 后进入 Cube 的路径。

```cpp
// V0: quantize A/B and materialize scales to workspace
DataCopy(wsAGm[aOffset], aInt8Ub, aSize);
DumpTensor(wsAGm[aOffset], 600 + slot, 32);   // V0输出 / C1输入：A_int8
DataCopy(wsS1Gm[s1Offset], s1Ub, s1Size);
DumpTensor(wsS1Gm[s1Offset], 610 + slot, 16); // V0输出 / C1输入：scale
CrossCoreSetFlag<0x2, PIPE_MTE3>(SIG_V2C_READY);

// C1: before MMAD, dump the same workspace GM slice
CrossCoreWaitFlag<0x2>(SIG_V2C_READY);
DumpTensor(wsAGm[aOffset], 100 + slot, 32);   // C1输入：A_int8
DumpTensor(wsS1Gm[s1Offset], 110 + slot, 16); // C1输入：scale
```

`600/610` 正确但 `100/110` 错误时，先查 V→MTE3 drain、CrossCore flag pairing、workspace offset、slot 和 subBlock lane 分工，不要先改 quant 公式。

### C2：C→V 边，验证 Cube 输出与 Vector 读入一致

用于 C->V、V->C->V、C->V->C 中任意 Cube 产物交给 Vector 的边。

```cpp
Fixpipe(wsPartialGm[pOffset], cL0, fixParams);
DumpTensor(wsPartialGm[pOffset], 300 + slot, 32); // C输出：partial/raw
CrossCoreSetFlag<0x2, PIPE_FIX>(SIG_C2V_READY);

CrossCoreWaitFlag<0x2>(SIG_C2V_READY);
DataCopy(partialUb, wsPartialGm[pOffset], tileSize);
DumpTensor(partialUb, 400 + slot, 32);            // V输入：partial/raw
```

`300+slot` 正确但 `400+slot` 错误时，先查 C→V 同步、DataCopy 长度、workspace slot、tailN/tailM 和 consumer subBlock 切分。

### C3：V→C→V 闭环，验证 scale、partial、accumulator

V->C->V dynamic quant 通常不是只看 partial。至少对齐三类数据：

```cpp
DumpTensor(wsS1Gm, 610 + slot, 16);       // V0 scale A
DumpTensor(wsS2Gm, 611 + slot, 16);       // V0 scale B
DumpTensor(wsPartialGm, 300 + slot, 32);  // C1 int32 partial

DataCopy(partialUb, wsPartialGm, partialLen);
DumpTensor(partialUb, 400 + slot, 32);    // V1 input partial
DumpTensor(dequantUb, 520 + slot, 32);    // V1 dequant result
DumpTensor(accUb, 530 + slot, 32);        // V1 accumulator after group
DumpTensor(outUb, 650 + slot, 32);        // V1 final output before GM
```

若 partial 正确但 dequant 错，优先查 scale materialize、Vector Div/Round 语义、s1/s2 offset 和 dtype cast。若 dequant 正确但 accumulator 错，查跨 K-group 的 GM accumulator 读取、MTE2→V 依赖和末尾 MTE3 drain。

### C4：C→V→C 边，验证 Vector 输出是否适合作为下一段 Cube 输入

用于先 Cube 得到 raw/score，再 Vector quant/pack/filter，随后第二段 Cube 消费的路径。

```cpp
// V1 produces next Cube input
DumpTensor(v1OutUb, 600 + slot, 32);             // V1输出
DataCopy(wsNextCGm[nextOffset], v1OutUb, nextLen);
DumpTensor(wsNextCGm[nextOffset], 620 + slot, 32); // GM中的C2输入
CrossCoreSetFlag<0x2, PIPE_MTE3>(SIG_V1_TO_C2);

// C2 consumes it
CrossCoreWaitFlag<0x2>(SIG_V1_TO_C2);
DumpTensor(wsNextCGm[nextOffset], 120 + slot, 32); // C2输入
```

`600` 正确但 `620/120` 错误时，查 DataCopyPad、V→MTE3、workspace physical layout。`620` 正确但 C2 输出错时，再查 C2 的 LoadData/MMAD/Fixpipe 契约。

### C5：Routing / Scatter / Atomic Writeback

用于 finalize routing、MoE routing、dynamic rowIndex scatter-add 等路径。不要只 dump contribution，还要 dump 目标行。

```cpp
DumpTensor(contribUb, 650 + slot, 32);       // atomic 前 contribution
DumpTensor(rowIndexGm[rowOffset], 660 + slot, 8); // rowIndex/offset，可直接 dump GM

SetAtomicAdd<float>();
DataCopyPad(yGm[dst * outStride + nOffset], contribUb, copyParams);
SetAtomicNone();

DumpTensor(yGm[dst * outStride + nOffset], 670 + slot, 32); // atomic 后目标行
```

若 `650` 正确但 `670` 错，查 rowIndex、shared offset、prologue 初始化、atomic scope、`SetAtomicNone`、collision case 和 DataCopyPad 有效字节数。

## Tail 和抽样策略

按下面顺序扩大范围：

1. 首轮只看 `bx=0, t=0, tile=0`；多阶段用 `slot=0`。
2. 首轮正常时，改看失败 case 对应的 block/tile/slot。
3. 只怀疑尾块时，直接保留最后一个 tile/slot 和 tail 分支附近的 probe。
4. 输出太多时，重定向到日志并按 `desc`、`bx`、`tile`、`slot` 过滤。

尾块重点检查：

- `tailM` / `tailN` / `tailK` / `validRows` / `validCols` 是否正确；
- padding 元素是否被清零或 mask；
- DataCopyParams 的 `blockLen` 是否按 32B 语义错误截断；
- DataCopyPad 的 pad value 和有效字节数是否正确；
- tail 分支是否跳过了另一个核仍在等待的 signal。

## 同步判断规则

生产端 dump 正确、消费端 dump 错误时，优先查同步和地址；生产端已经错误时，再查公式、参数和输入。

常见同步边：

- Cube Fixpipe 写 Workspace/GM → Vector MTE2 读：检查 `PIPE_FIX` / `PIPE_MTE2` 与 CrossCore flag pairing。
- MTE2 搬入 UB → Vector 消费：检查 `MTE2_V` 或等价 pipeline dependency。
- Vector 计算 → MTE3 写回 GM/Workspace：检查 `V_MTE3`。
- 同一 UB buffer 同时搬入/搬出：检查 buffer 生命周期和 TQue/TBuf 配对。

同步 API 语义不确定时，使用 `ascendc-sync` skill；不要凭感觉替换 HardEvent 或 CrossCore flag。

## CPU Golden 对照

CPU 侧只打印与 desc 对应的同一块数据，避免全量输出。

纯 Vector 示例：

```python
print(f"[CPU-400] input[:8]: {x[:8]}")
tmp = x * 1.702
print(f"[CPU-500] tmp[:8]: {tmp[:8]}")
out = x * torch.sigmoid(tmp)
print(f"[CPU-600] out[:8]: {out[:8]}")
```

MatMul+Activation 示例：

```python
a_block = A[m_start:m_end, :]
print(f"[CPU-100] A[0,:8]: {a_block[0, :8]}")
c_raw = torch.matmul(a_block, B)
print(f"[CPU-300] C_raw[0,:8]: {c_raw[0, :8]}")
out = torch.nn.functional.gelu(c_raw)
print(f"[CPU-600] Output[0,:8]: {out[0, :8]}")
```

Quant 示例：

```python
c_raw = torch.matmul(A.float(), B.float())
scaled = c_raw / scale  # 或 c_raw * scale，取决于算子定义
rounded = torch.round(scaled) + zero_point
clamped = torch.clamp(rounded, -128, 127)
print(f"[CPU-530] scaled[0,:8]: {scaled[0, :8]}")
print(f"[CPU-540] rounded[0,:8]: {rounded[0, :8]}")
print(f"[CPU-600] output[0,:8]: {clamped.to(torch.int8)[0, :8]}")
```

多阶段 CV graph 示例按 stage/slot 打印。下面以 V→C→V dynamic quant 为例：

```python
a_scale = a_block.abs().amax(dim=1, keepdim=True).clamp_min(torch.finfo(torch.float32).tiny) / 127.0
b_scale = b_block.abs().amax(dim=0, keepdim=True).clamp_min(torch.finfo(torch.float32).tiny) / 127.0
a_i8 = torch.clamp(torch.round(a_block / a_scale), -127, 127).to(torch.int8)
b_i8 = torch.clamp(torch.round(b_block / b_scale), -127, 127).to(torch.int8)
partial = torch.matmul(a_i8.float(), b_i8.float())
dequant = partial * a_scale * b_scale
print(f"[CPU-600-{slot}] V0 A_i8[0,:8]: {a_i8[0, :8]}")
print(f"[CPU-610-{slot}] V0 a_scale[:8]: {a_scale.flatten()[:8]}")
print(f"[CPU-300-{slot}] C1 partial[0,:8]: {partial[0, :8]}")
print(f"[CPU-520-{slot}] V1 dequant[0,:8]: {dequant[0, :8]}")
```

## 定位完成后

- 删除所有 DumpTensor 和临时 CPU print。
- 确认 `current_task/ascendc_debug_trace.md` 写明：点位、观测、结论、修复点。
- 重新运行 debug/basic/general/all。
- 若只修复了 debug case，不能宣称全量通过。
