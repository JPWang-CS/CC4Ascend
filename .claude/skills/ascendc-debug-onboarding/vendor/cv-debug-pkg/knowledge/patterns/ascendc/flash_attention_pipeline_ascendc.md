# Flash Attention Pipeline 通用模板

## 标准 Pipeline（Flash Attention / Paged Attention）

Flash Attention 和 Paged Attention 共用相同的 pipeline 结构：C1 → V1 → C2 → V2。

区别只在 KV 加载来源：Flash Attention 从连续 `[B, H, S, D]` 加载，Paged Attention 通过 `block_table` 做 direct page load。两者都没有额外的 gather 步骤。

```
时间轴 →

        ┌─────────┐     ┌─────────┐     ┌─────────┐     ┌─────────┐
KV块0   │   C1    │────►│   V1    │────►│   C2    │────►│   V2    │
        │  QK^T   │  0  │ Softmax │  1  │   PV    │  2  │  Merge  │
        └─────────┘     └─────────┘     └─────────┘     └─────────┘

                  ┌─────────┐     ┌─────────┐     ┌─────────┐     ┌─────────┐
KV块1             │   C1    │────►│   V1    │────►│   C2    │────►│   V2    │
                  │  QK^T   │  0  │ Softmax │  1  │   PV    │  2  │  Merge  │
                  └─────────┘     └─────────┘     └─────────┘     └─────────┘

prelaunch=2 实现 C/V 流水重叠：
- V1 处理 KV块0 时，C1 可以处理 KV块1
- V2 处理 KV块0 时，V1 可以处理 KV块1，C1 可以处理 KV块2
```

PA 的 KV 加载在 C1/C2 内部完成，通过 `block_table` 做 direct page load：

```text
C1 内部:  加载 Q → 根据 block_table 加载 K tile → Q @ K^T → 写 score
C2 内部:  加载 P → 根据 block_table 加载 V tile → P @ V   → 写 output
```

## Sparse Attention Pipeline

Sparse Attention 根据 indices 从 KV 中 gather topK token，每个 query 只关注 indices 选出的一组 token，而不是遍历完整 KV 序列。

### K/V 来自不同行：两次 Gather

K 和 V 存储位置不同（如 MLA 中 K 和 V 是 cache row 的不同切片），需要分别 gather。

```
        ┌──────────┐    ┌─────────┐    ┌─────────┐    ┌──────────┐    ┌─────────┐    ┌─────────┐
topK块0 │ Gather K │───►│  C1     │───►│  V1     │───►│ Gather V │───►│  C2     │───►│  V2     │
        │  by idx  │ 10 │ QK^T    │  0 │ Softmax │  1 │  by idx  │ 11 │ PV      │  2 │ Merge   │
        └──────────┘    └─────────┘    └─────────┘    └──────────┘    └─────────┘    └─────────┘
```

### K == V：一次 Gather

K 和 V 是同一个 tensor（`K is V`），gather 一次即可，C1 做 QK^T 和 C2 做 PV 共用同一份 workspace。

```
        ┌──────────┐    ┌─────────┐    ┌─────────┐    ┌─────────┐    ┌─────────┐
topK块0 │ Gather KV│───►│  C1     │───►│  V1     │───►│  C2     │───►│  V2     │
        │ by idx   │ 10 │ QK^T    │  0 │ Softmax │  1 │ PV      │  2 │ Merge   │
        └──────────┘    └─────────┘    └─────────┘    └─────────┘    └─────────┘
```

省掉一次 gather 和一个同步信号，workspace 也只需要一份。

### Gather 的职责

按 indices 逐行从 KV 中读取 topK token 对应的行，拼成规则 `[BLOCK_N, D]` tile 写入 workspace。由 AIV 完成（逐行 DataCopy），完成后通知 AIC 做矩阵乘。

```cpp
for row in 0..BLOCK_N-1:
    idx = indices[base + row]   // indices 选出的 topK token 位置
    if idx >= 0 && idx < actual_kv_len:
        workspace[row, :] = K[b, idx, kv_head, :]  // K == V，只 gather 一次
    else:
        workspace[row, :] = 0  // invalid index 填 0，score 侧 mask 成 -inf
```

### KV 来源

Gather 的 KV 来源与 pipeline 无关，取决于 K/V 的存储方式：

| KV 来源 | Gather 读取方式 |
| --- | --- |
| 连续 `[B, Skv, Hkv, D]` | `K[b, idx, kv_head, :]` |
| Paged cache `[num_blocks, block_size, Hkv, D]` | 先 `block_table` 映射再读 |

Paged 场景下 gather 只是把 page 映射封装在逐行读取内部，pipeline 结构不变。

## 阶段职责

### 标准/PA Pipeline

| 阶段 | 输入 | 输出 | 说明 |
|------|------|------|------|
| C1 | Q, K | workspace_s | Q @ K^T，mma 循环 |
| V1 | workspace_s | workspace_p, meta | scale → softmax → workspace_p + max/sum |
| C2 | workspace_p, V | workspace_o | P @ V，mma 循环 |
| V2 | workspace_o, meta | Output | merge 累加器，normalize，写回 |

### Sparse Pipeline（额外阶段）

**K == V（一次 Gather）**：

| 阶段 | 输入 | 输出 | 说明 |
|------|------|------|------|
| Gather KV | KV + indices | workspace | 一次 gather，C1/C2 共用 |

**K != V（两次 Gather）**：

| 阶段 | 输入 | 输出 | 说明 |
|------|------|------|------|
| Gather K | K + indices | workspace_k | 按 indices 逐行 gather topK K |
| Gather V | V + indices | workspace_v | 按 indices 逐行 gather topK V |

## 同步信号

```
标准/PA 模式：
C1 ─────[0]────► V1 ─────[1]────► C2 ─────[2]────► V2
     FIX          MTE3          FIX          MTE3

Sparse 模式（K == V，一次 Gather）：
GatherKV ─[10]─► C1 ─[0]─► V1 ─[1]─► C2 ─[2]─► V2
    MTE3        FIX       MTE3       FIX      MTE3

Sparse 模式（K != V，两次 Gather）：
GatherK ─[10]─► C1 ─[0]─► V1 ─[1]─► GatherV ─[11]─► C2 ─[2]─► V2
    MTE3        FIX       MTE3        MTE3          FIX      MTE3

注意：K != V 时 C2 等待两个信号（1 和 11）
```

## prelaunch 流水重叠原理

```
t=0:  C1(KV0)  V1(KV0)
t=1:  C1(KV1)  V1(KV1)  C2(KV0)  V2(KV0)
t=2:  C1(KV2)  V1(KV2)  C2(KV1)  V2(KV1)
...

关键：V1 处理当前块时，C1 已经开始处理下一块
      同步信号确保数据依赖正确
```

Sparse 模式下 prelaunch 类似，但 Gather 阶段也需要纳入流水：

```
t=0:  GatherK(KV0) C1(KV0)  V1(KV0) GatherV(KV0) C2(KV0) V2(KV0)
t=1:  GatherK(KV1) C1(KV1)  V1(KV1) GatherV(KV1) C2(KV1) V2(KV1)
...
```

## 变体扩展

| 变体 | 扩展点 |
|------|--------|
| GQA | kv_by = by // nGroups（C1/C2 用映射后的 head） |
| Mask | V1 在 softmax 前应用 mask |
| Sink | Sink token 单独处理一轮，初始化 running state，再进入主 KV loop |
