<!-- 生成物：由 scripts/apply_patches.py 从 vendor/ + patches/overlay/ 重建。
     直接改本文件会被下次重跑静默抹掉——build/ 每次都是 rmtree 后全量重建。
     要改就改 vendor/ 原文、patches/overlay/ 整文件替换，或 apply_patches.py 的变换规则。 -->
# AC-025：half Zn B-load 在 N<K 时把 K 归约截断到单个 16-fractal

- 状态：已采纳
- 命中次数：1
- 有效修复次数：1
- 误用次数：0
- 适用阶段：AscendC 转译 / 阶段三正确性

## 适用场景

手写 Cube matmul `C[M,N] = A[M,K] @ B[K,N]`，**B 是 fp16/bf16（2-byte）**，且 **reduction K > free N（非方阵，N 较小）**。代表：`weight_quant_batch_matmul_v2_antiquant`（x[M,K] @ w_dq[K,N]，N=16/32 而 K=64..512）。典型信号：

- 结果只累加了 **每个 K-tile 的前 16 行**（一个 C0 fractal），其余 K 行不进 Mmad。
- **均匀权重/常量值的 case 看起来对**（任意 16 行都给同一值），**只有列内值随行变化或随机权重才暴露**（典型“减半 / 减到 1/N”）。
- K-sweep：贡献行数恒为 16（K=16→16, K=64→16, K=128→32=16×2/tile）。

## 根因

`LoadNzL1ToZnL0B_2B` 的 half 版本设 `channelSize = n`（free N）、`mExtension = k`、`kExtension = n`。对 half Zn（c0 沿 N）布局，**`channelSize` 决定沿 K 方向的归约 fractal 数（C1 = channelSize/16）**。当 `channelSize = validN = 16` 时 C1=1 → 只归约一个 16 宽 K-fractal。

为什么 `matmul_leakyrelu` / `flat_quant` 从不暴露：
- `matmul_leakyrelu` 用 `baseK = DEFAULT_BASE_K = 128` 单发，且其 case **方阵 baseN=baseK=128**，`channelSize=baseN=128=reduction`，巧合成立。
- `flat_quant` mm2 是 **N×N 方阵**（reduction N == free N），同样巧合。
- weight_quant 是首个 **reduction K(64) > free N(16)** 的 half matmul，巧合破裂。

把 `channelSize=k` 直接改大 **更糟**（c0 沿 N 只有 1 个 N-fractal，channelSize=64 会越界读 → MARE 反而恶化、归约更乱）。所以 channelSize 必须保持 = N。

## 已验证修复（weight_quant，22/22 精度 PASS，真机）

**按 16 宽 K-chunk 逐块处理，每 chunk 从 GM 重新 load 到 L1（offset 恒 0）+ 累加 Mmad**：

```cpp
const int32_t KC0 = 16;                              // half C0
int32_t kChunks = (kValid + KC0 - 1) / KC0;
for (int32_t j = 0; j < kChunks; ++j) {
    int32_t kc = min(KC0, kValid - j*KC0);
    int32_t kRow = kStart + j*KC0;
    // 每 chunk 重新 GM->L1（不要在大 L1 里用 base-pointer offset 选子块！）
    LoadNdGmToNzL1(l1a, xGm_[kRow], M_, kc, K_);          // x
    LoadNdGmToNzL1(l1b, wDqGm_[kRow*blockN_], kc, validN_, blockN_);  // B
    LoadNzL1ToZzL0A(l0a, l1a, M_, kc, M_);
    LoadNzL1ToZnL0B_2B(l0b, l1b, kc, validN_, kc);       // channelSize=n 不动
    Mmad(l0c, l0a, l0b, {m=M_, n=validN_, k=kc, init=firstChunk});  // 累加
    firstChunk = false;
}
```

关键：**不要**把整个 kValid 一次 load 进 L1 再用 `l1b[j*KC0*KC0]` base-pointer offset 选 chunk —— base offset 会和 Load3D 的 `l1W`（feature-map 宽度，2D 寻址）冲突，导致 j≥1 的 chunk 读到错位/越界（表现：偶数 chunk 对、奇数 chunk 读 0）。`matmul_leakyrelu` 因 baseK=128 单发（count=1，offset 恒 0）**从未测过 offset≠0 的路径**，不可照抄它的 `i*baseK*C0` offset 公式。逐块 fresh-load 让 L1 offset 恒为 0，彻底规避。

## 诊断方法（可复用）
- **K-sweep + 常量权重**：weight=2 常量扫 K，看贡献行数（y/2）是否随 K 线性增长；恒为 16/tile 即命中。
- **列内变值探针**：`weight[k,n]=n`（col=n）或行段定位（rows[0:16]/rows[16:32] 各置 n），常量权重永远测不出归约截断/行错位。
- import 已编译 `.so` 直接喂构造输入，绕开 harness 快速二分。

## Guardrail
- channelSize 保持 = N（c0 沿 N 的真实通道数），别改成 K。
- 多 fractal K 必须 chunk（每 chunk ≤ C0=16），不要指望单发 mExtension=K 归约全 K。
- chunk 用 fresh GM→L1，不要用 L1 base-pointer offset。
- 修完务必跑列内变值/行段定位，别被常量权重的假 PASS 骗过。

## 证据来源
- `history_tasks/weight_quant_batch_matmul_v2_antiquant`（2026-06-08）：阶段三 22/22 PASS。
- 关联：AC-021 / AC-023（int8 Cube C0=32 对齐，本条是 half/bf16 版的 reduction 截断）、AC-027（同算子的 fp16×2 精度修复）、AC-026（同算子的 int8 读 UB padding）。
