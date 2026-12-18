<!-- 生成物：由 scripts/apply_patches.py 从 vendor/ + patches/overlay/ 重建。
     直接改本文件会被下次重跑静默抹掉——build/ 每次都是 rmtree 后全量重建。
     要改就改 vendor/ 原文、patches/overlay/ 整文件替换，或 apply_patches.py 的变换规则。 -->
# DumpTensor API Reference

> **本文只讲 API 怎么写。选点位看 `dump-tensor-workflow.md`。**
>
> 只读本文会漏掉：生产端(desc 300)与消费端(desc 400)成对看、最小样本先
> `bx=0, t=0, tile=0`、类型 C 先画 staged CV graph 再按 producer/consumer 边选点。
> 已实证有 agent 读完本文就直接插桩，点位选择没有任何方法论依据。
> 门 G1 会在出现 DumpTensor 类 `evidence_action` 的那一轮校验 workflow 文档是否读过。

## 常见调用形态

```cpp
DumpTensor(const LocalTensor<T> &tensor, uint32_t desc, uint32_t dumpSize)
```

```cpp
DumpTensor(globalTensor[offset], uint32_t desc, uint32_t dumpSize)
```

第一种是对 LocalTensor/UB 中的数据进行 dump，第二种是对 GM/global tensor 上某个偏移位置的数据进行 dump。复杂 CV graph 里经常直接 dump GM 或 Workspace 上的 ND 数据，便于和 CPU golden 一一对齐。

API 调用形态不决定算子拓扑。`DumpTensor(wsGm_[offset], ...)` 既可能是 Cube 输出，也可能是 Vector 写给下一段 Cube 的输入，必须结合 `dump-tensor-workflow.md` 的 stage graph 判断。

本 API 只用于 validation 正常返回且存在 numerical mismatch 的 precision debug。timeout/hang、507014、无输出场景先走 `execution-debugger.md`，不要靠插 DumpTensor 试探。

## Parameters

| Parameter  | Type | Description |
|------------|------|-------------|
| `tensor`   | LocalTensor 或 GM/global tensor 位置 | The tensor slice to dump |
| `desc`     | `uint32_t` | Unique identifier (use systematic numbering) |
| `dumpSize` | `uint32_t` | Number of elements to dump |

## Desc Numbering Convention

| Range   | Stage | 典型内容 |
|---------|-------|----------|
| 100-199 | C输入 | 当前 Cube stage 的直接输入（A、B、bias，或上一段 Vector 写出的 workspace） |
| 200-299 | C中间 | Cube 内中间量（一般不 dump，除非必要） |
| 300-399 | C输出 | Cube 写到 Workspace/GM 的结果（C_raw、partial、matmul 结果） |
| 400-499 | V输入 | Vector 从 Workspace/GM 读入后的数据，或纯 Vector 算子的 CopyIn 后数据 |
| 500-599 | V中间 | Vector 计算中间步骤（activation、scale/round/clamp、dequant、accumulator、routing/logit 等） |
| 600-699 | V输出 | Vector 写到 GM 前后的结果，或写给下一段 Cube / scatter 的 workspace/contribution |

约定说明：

- 没有 Cube 的简单算子（activation-only、quant-only、elementwise），直接从 `400-699` 用起。
- 只有单段 Cube 后处理的算子（matmul+activation、matmul+quant）按 `C -> V` 六段走。
- 两段以上 C/V stage，V→C→V dynamic quant、C→V→C、C→V→C→V、workspace handoff loop，或动态 routing/scatter/gather/atomic add/collision writeback 等类似算子，先画 stage graph，再按每条 producer/consumer 边布点。
- 同一大段里需要多个点位时，用 `+10`、`+20` 这类子号区分，不要再创造新的阶段名。
- 多输入场景（主数据 +00、scale +10、zero_point +20、bias +30）。
- 多阶段场景可使用 `desc + slot`，例如 `300+slot` 表示某段 Cube 输出，`600+slot` 表示某段 Vector 输出，`650+slot` 表示最终写回前数据。

## Best Practices

### 基本用法

```cpp
// Control dump size - dump subset for large tensors
uint32_t dumpSize = std::min(tileLength, 32u);
DumpTensor(outputLocal, 600, dumpSize);

// Dump GM/global tensor directly when the ND layout there is easier to inspect
DumpTensor(wsGm_[wsOffset], 300, 32);

// Avoid dumping entire large tensors
DumpTensor(outputLocal, 600, 8192);  // ❌ Too much
DumpTensor(outputLocal, 600, 32);    // ✅ Better
```

### 单段 C->V Epilogue 场景

```cpp
// Cube 输入
DumpTensor(aGm_[aOffset], 100, 32);   // A 矩阵
DumpTensor(bGm_[bOffset], 101, 32);   // B 矩阵

// Cube 输出
DumpTensor(wsGm_[wsOffset], 300, 32); // C_raw / partial / matmul result

// Vector 读入
DumpTensor(cUb, 400, 32);             // 从 Workspace 搬入 UB

// Vector epilogue 中间步骤，按实际算子选择：
DumpTensor(tmpUb, 510, 32);           // activation 中间，如 GELU/tanh/sigmoid
DumpTensor(scaleUb, 520, 16);         // scale / bias / per-token scale
DumpTensor(roundedUb, 530, 32);       // quant round
DumpTensor(clampedUb, 540, 32);       // quant clamp

// Vector 输出
DumpTensor(outUb, 600, 32);           // activation / dequant / quant 结果
```

说明：

- Activation、dequant、quant 都属于单段 C->V epilogue；不要拆成三套编号。
- 若 `300` 正确但 `400` 错，优先查 C→V handoff；若 `400` 正确但 `500-599` 错，再查 epilogue 公式、dtype、RoundMode、scale/bias offset。

### 多阶段 CV Edge 场景

V→C→V、C→V→C、C→V→C→V 都按同一个 edge 规则布点：生产端输出 + 消费端输入。不要为每个排列维护独立编号体系。

```cpp
// V -> C edge: V0 materializes next Cube inputs
DumpTensor(wsAGm[aOffset], 600 + slot, 32);    // V0输出 / C1输入：A_int8
DumpTensor(wsBGm[bOffset], 601 + slot, 32);    // V0输出 / C1输入：B_int8
DumpTensor(wsS1Gm[s1Offset], 610 + slot, 16);  // V0输出 / C1输入：scale A

// C1 consumes the same workspace slices
DumpTensor(wsAGm[aOffset], 100 + slot, 32);
DumpTensor(wsBGm[bOffset], 101 + slot, 32);
DumpTensor(wsS1Gm[s1Offset], 110 + slot, 16);

// C -> V edge: C1 partial handed to V1
DumpTensor(wsPartialGm[pOffset], 300 + slot, 32);
DumpTensor(partialUb, 400 + slot, 32);

// V epilogue after C1
DumpTensor(dequantUb, 520 + slot, 32);
DumpTensor(accUb, 530 + slot, 32);

// V -> C edge again: V1 output becomes C2 input in C->V->C paths
DumpTensor(v1OutUb, 600 + slot, 32);
DumpTensor(wsNextCGm[nextOffset], 620 + slot, 32);
DumpTensor(wsNextCGm[nextOffset], 120 + slot, 32);
```

判断：

- `600/610` 正确但 `100/110` 错：查 V→MTE3、CrossCore flag、workspace offset 和 lane 分工。
- `300` 正确但 `400` 错：查 C→V handoff、DataCopy 长度、slot 和 subBlock 切分。
- `600` 正确但 `620/120` 错：查 DataCopyPad、V→MTE3 和 workspace physical layout。

### Routing / Scatter / Atomic 场景

用于 finalize routing、MoE routing、dynamic rowIndex scatter-add 等路径。不要只 dump contribution，还要 dump 目标行。

```cpp
DumpTensor(contribUb, 650 + slot, 32);           // atomic 前 contribution
DumpTensor(rowIndexGm[rowOffset], 660 + slot, 8); // rowIndex/offset

SetAtomicAdd<float>();
DataCopyPad(yGm[dst * outStride + nOffset], contribUb, copyParams);
SetAtomicNone();

DumpTensor(yGm[dst * outStride + nOffset], 670 + slot, 32); // atomic 后目标行
```

判断：`650` 正确但 `670` 错，优先查 rowIndex、shared offset、prologue 初始化、atomic scope、`SetAtomicNone`、collision case 和 DataCopyPad 有效字节数。

### 纯 Vector Quant/Dequant 场景

```cpp
// Vector 输入
DumpTensor(inputLocal, 400, 32);       // 主数据
DumpTensor(scaleLocal, 410, 16);       // scale
DumpTensor(zpLocal, 420, 16);          // zero_point

// Vector 中间
DumpTensor(scaledLocal, 500, 32);      // scale 后
DumpTensor(roundedLocal, 510, 32);     // round 后
DumpTensor(clampedLocal, 520, 32);     // clamp 后

// Vector 输出
DumpTensor(outputLocal, 600, 32);      // 最终量化/反量化结果
```

### 条件 Dump（只在特定 tile/block 触发）

```cpp
// 只 dump 首 tile
if (tileIdx == 0) {
    DumpTensor(outputLocal, 600, 32);
}

// 只 dump 尾块（调试 tail 逻辑）
if (isTail) {
    DumpTensor(inputLocal, 400, 32);  // tail 前
    // ... tail 处理
    DumpTensor(outputLocal, 500, 32); // tail 后
}

// 多阶段 / 1C2V 场景需要显式限定 stage、slot、lane
if (taskIdx == 0 && slot == 0 && AscendC::GetSubBlockIdx() == 0) {
    DumpTensor(wsPartialGm[pOffset], 300 + slot, 32);
}
```

1C2V 或 subBlock split 场景不要只看 AIV0。若怀疑 lane 分工、collective participation 或 subBlock 切分，分别给 AIV0/AIV1 使用不同 desc 子号或在 trace 中记录 `GetSubBlockIdx()`。

### 常见误判

- 误判：只要有 Cube 和 Vector 就按 `C -> V` 六段走。修正：V→C→V、C→V→C、routing/scatter 要先画 stage graph。
- 误判：GM dump 一定是最终输出或 Cube 输出。修正：同一 GM/workspace 可能是 Vector 输出、下一段 Cube 输入、partial、accumulator 或 scatter 目标。
- 误判：`desc=300` 正确就说明后续数学错。修正：还要对齐消费端 `desc=400`；生产端正确、消费端错误时先查同步/offset/slot/DataCopy。
- 误判：timeout/hang 可以先插 DumpTensor。修正：命令不能返回时走 `execution-debugger.md`，先保留 timeout context。
- 误判：只 dump 首核首 lane 就能覆盖 1C2V。修正：lane/subBlock 相关问题必须记录或区分 `GetSubBlockIdx()`。

### 输出采集

```bash
# 重定向到文件便于 grep
${VALIDATE_debug} > debug_dump.log 2>&1

# 按 desc 过滤
grep -B1 "desc=300" debug_dump.log      # 只看某个 Cube 输出
grep -E -B1 "desc=5[0-9][0-9]" debug_dump.log  # 看 V 中间(500-599)
```
