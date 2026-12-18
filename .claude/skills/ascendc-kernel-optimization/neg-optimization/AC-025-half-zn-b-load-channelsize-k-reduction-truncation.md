# AC-025 half_zn_b_load_channelsize_k_reduction_truncation（half Zn B-load K 归约截断）

## pattern 本质（根因）

手写 half（fp16/bf16，2-byte）Cube matmul `C[M,N] = A[M,K] @ B[K,N]`，B 侧 L1→L0B 走 `LoadNzL1ToZnL0B_2B`（half Zn 版本，c0 沿 N）。该调用第三段 `channelSize` 在硬件内部决定**沿 K 方向的归约 fractal 数**：`C1 = channelSize / C0_half`（half C0=16）。实现常把 `channelSize = validN`（free N）摆进去，当 **reduction K > free N** 且 **validN = 16** 时 `C1 = 1` —— Cube 只归约一个 16 宽 K-fractal，其余 K 行不进 Mmad。

失效的几何判据：

- half Zn B 的 c0 沿 N（与 INT8 Zn c0 沿 K、AC-021/AC-023 的 C0=32 语义不同）。
- `channelSize` 在 half Zn 版本里语义是 **K 方向的 fractal 计数源**，不是 free N。
- N ≥ K 的方阵 case（`channelSize = N ≥ K`）`C1 ≥ K/16`，巧合覆盖全 K；reduction K > free N 的非方阵 case 巧合破裂。

为什么若干历史 half matmul 不暴露（debug 源 pattern 原文佐证）：

- `matmul_leakyrelu`：`baseK = DEFAULT_BASE_K = 128` 单发，case 是方阵 `baseN=baseK=128`，`channelSize=baseN=128=reduction`，巧合成立。
- `flat_quant`：mm2 是 N×N 方阵（reduction N == free N），同样巧合。
- weight_quant antiquant 是首个 **reduction K(64) > free N(16)** 的 half matmul，巧合破裂。

**负优化陷阱**：把 `channelSize` 直接改大（如改 `= K`）**更糟**——half Zn c0 沿 N 只有 1 个 N-fractal，`channelSize=K` 会让 LoadData3D 越界读，MARE 反而恶化、归约更乱。channelSize 必须保持 = N，K 归约靠**外层 chunk 循环**完成（每 chunk ≤ C0=16，逐块从 GM fresh-load 进 L1，L0C 累加）。

判据数值特征：

- 结果只累加了每个 K-tile 的前 16 行（一个 C0 fractal），其余 K 行不进 Mmad。
- **均匀权重 / 常量值 case 看起来对**（任意 16 行都给同一值），**只有列内值随行变化或随机权重才暴露**（典型"减半 / 减到 1/N"）。
- K-sweep：贡献行数恒为 16（K=16→16，K=64→16，K=128→32=16×2/tile）。
- 编译过、不 TIMEOUT，纯数值 mismatch。

## 跨算子命中点

| 算子 | 类 | 命中分支 file:line | 失效模式 / 触发条件 |
|---|---|---|---|
| weight_quant_batch_matmul_v2（WQBMM antiquant half 变体） | nn-matmul（weight-only quantized batched matmul：W8/W4 × 激活，含 antiQuant dequant + 可选 quant/bias） | 项目侧 `weight_quant_batch_matmul_v2_antiquant` kernel 的手写 half Zn B-load（debug history `history_tasks/weight_quant_batch_matmul_v2_antiquant` 2026-06-08，阶段三 22/22 PASS 修复点）；同结构警惕点：仓内 NZ splitK `weight_quant_batch_matmul_v2_custom_nz_splitk.h:970`（`loadData3DV2_.channelSize = computeParams.curSingleK` 是 A-load 正确范式，B-load 走 LoadData2D `:947` `bL0Load2dParams_.repeatTimes = cubeBaseK/BLOCK_CUBE * curCubeSingleN/BLOCK_CUBE`） | half antiquant 反量化后 w_dq[K,N] 进 L0B：当 WeightNz 分支 + 反量化后是 fp16/bf16 + reduction K > free N（perChannel/perGroup 小 N 场景，N=16/32 而 K=64..512）时，`LoadNzL1ToZnL0B_2B` 的 channelSize=validN 致只归约前 16 行 K-fractal。仓内 NZ splitK/int8 MSD 路径走 LoadData2D 或 mmObj 高阶模板不触本 pattern；命中点是项目侧手写 half Zn antiquant cube。负优化警示：把 channelSize 直接改大 → 越界读 MARE 更糟，须保持=N + 外层 16 宽 K-chunk |
| prompt_flash_attention（PFA arch22 KV antiquant） | attention（arch22 MSD / KV antiquant 路径） | KV antiquant 反量化本身是 Vector：`prompt_flash_attention_s1s2_bns1_x910.h:262 / :390`（`AscendAntiQuant<KV_T,T,false>(dstLocal, srcLocal, offsetLocal, scaleLocal, ...)`，产 half 写回 `valueGmAntiquant`/`keyGmAntiquant` `:269 / :397`）；反量化后 bmm1/bmm2 half cube 走 ND service matmul `pfa_service_matmul_kv_nd.h`：B-load `LoadDataBTransposeToL0` `:496-511`（`mm1LoadDataBTransposeToL0Params.srcStride=1` `:277`，`repeatTimes = CeilDiv(subKSize,BLOCK_CUBE)*CeilDiv(subNSize,GetC0Num)` `:502`）与 `LoadDataBToL0` `:514-527`（`mm2LoadDataBToL0Params.srcStride = kL1Size/ROWS_PER_FRAC` `:519`）；MSD 路径 `mmOutputType=int32_t` `:34`（INT8 cube，归 AC-021/023 非 AC-025） | PFA 现网 KV antiquant 反量化走 Vector、bmm half cube 走 ND matmul 的 LoadData2D B-transpose（srcStride=1 + 按 K/N fractal 计 repeatTimes），**不触** channelSize=N 截断。本条对 PFA 是**结构性警惕点**：若后续把 arch22 KV antiquant half cube 改写成手写 Zn B-load（绕过 ND service matmul / 高阶模板），且 headDim(K) > N-group 的非方阵 half Zn 场景，即落入本 pattern 命中面 |

## 判据信号

识别特征（同时满足多条即高度怀疑本 pattern）：

- half/bf16（2-byte）B 操作数的手写 Cube，且 **reduction K > free N**（非方阵，N 较小，典型 N=16/32 而 K=64..512）。
- **K-sweep + 常量权重**：weight=2 常量扫 K，看贡献行数（y/2）是否随 K 线性增长；**恒为 16/tile 即命中**（K=16→16，K=64→16，K=128→32）。
- **均匀权重 / 常量值 case 全 PASS**，**列内变值或随机权重才 FAIL**（典型"减半 / 减到 1/N"）。这是本 pattern 最具欺骗性的特征——常量探针永远测不出归约截断。
- 数值 mismatch，非编译错、非 TIMEOUT、非越界崩溃。
- L1/L0B buffer 与 Fixpipe stride 都查不出问题；B 侧 fractal 装载参数（channelSize）是唯一可疑点。

排除信号（不是本 pattern，转其他）：

- INT8 Cube（B 是 int8、L0C int32）→ AC-021（C0=32 对齐）/ AC-023（L1 NZ→L0B stride 维度）/ AC-043（尾块静态化）。
- bf16 cast 出垃圾值 → AC-011 cast_bf16_roundmode。
- fp16 MARE 卡物理上限（`mismatch 0% 却 FAIL`、ideal-fp16 仿真相等）→ AC-027 fp16x2。
- 高阶 `Matmul<>` 模板 / mmObj 自管 B 搬运的 kernel 不适用（模板内部已正确处理 channelSize 语义）。

判别示例（debug 源）：weight_quant antiquant 接手时 K=16 看对、K=64 贡献行恒 16、随机权重 MARE 爆；常量权重 22 case 全 PASS 假阳性。改 channelSize=K 直接越界 MARE 更糟；保持 channelSize=N + 16 宽 K-chunk 外层累加后 22/22 PASS。

## 规避

错误写法（channelSize 误传 K，越界读更糟）：

```cpp
LoadNzL1ToZnL0B_2B(l0b, l1b, mExtension=K, nExtension=N, channelSize=K);  // 越界读，MARE 恶化
```

错误写法（单发 mExtension=K 指望一次归约全 K，C1=1 截断）：

```cpp
LoadNzL1ToZnL0B_2B(l0b, l1b, mExtension=K, nExtension=N, channelSize=N);  // C1=N/16，N=16 时只归约 16 行
Mmad(l0c, l0a, l0b, {m=M, n=N, k=K, init=true});                           // K 行只进前 16
```

正确写法（按 16 宽 K-chunk 逐块，每 chunk fresh GM→L1 + L0C 累加，channelSize=N 不动）：

```cpp
const int32_t KC0 = 16;                                   // half C0
int32_t kChunks = (kValid + KC0 - 1) / KC0;
for (int32_t j = 0; j < kChunks; ++j) {
    int32_t kc   = min(KC0, kValid - j * KC0);
    int32_t kRow = kStart + j * KC0;
    LoadNdGmToNzL1(l1a, xGm_[kRow],           M_,      kc, K_);            // A 每 chunk fresh GM->L1
    LoadNdGmToNzL1(l1b, wDqGm_[kRow * blockN_], kc, validN_, blockN_);     // B 每 chunk fresh GM->L1
    LoadNzL1ToZzL0A (l0a, l1a, M_,      kc, M_);
    LoadNzL1ToZnL0B_2B(l0b, l1b, kc, validN_, validN_);                    // channelSize=N 不动
    Mmad(l0c, l0a, l0b, {m=M_, n=validN_, k=kc, init=firstChunk});         // L0C 累加
    firstChunk = false;
}
```

落地规则：

1. **channelSize 保持 = N（c0 沿 N 的真实通道数），别改成 K**。half Zn c0 沿 N，channelSize 决定 K 方向 fractal 计数源，传 K 会越界读。
2. **多 fractal K 必须 chunk，每 chunk ≤ C0_half=16**。不要指望单发 `mExtension=K` 归约全 K——N=16 时 C1=1 截断。
3. **chunk 用 fresh GM→L1，不要用 L1 base-pointer offset 选子块**。`matmul_leakyrelu` 的 `i*baseK*C0` offset 公式仅因 baseK=128 单发（count=1，offset 恒 0）从未测过 offset≠0；照抄到多 chunk 会让 j≥1 的 chunk 与 Load3D 的 `l1W`（feature-map 宽度，2D 寻址）冲突，读到错位/越界（偶数 chunk 对、奇数 chunk 读 0）。逐块 fresh-load 让 L1 offset 恒为 0，彻底规避。
4. **修完务必跑列内变值 / 行段定位 / 随机权重，别被常量权重的假 PASS 骗过**。诊断探针：`weight[k,n]=n`（col=n），或 rows[0:16]/rows[16:32] 各置 n；常量权重永远测不出归约截断 / 行错位。
5. **优先用高阶 `Matmul<>` 模板 / mmObj**。模板内部已正确处理 half Zn channelSize 语义，本 pattern 是"绕过高阶模板手写 fractal"路径的主要 debug 失效模式之一。
6. **最小复现双 case 验证**：一个 `K=16` 单 fractal case + 一个 `K=64` 多 fractal case（随机权重）做最小复现；通过后再跑 full correctness gate。

## 关联技巧互引

- **AC-021 / AC-023 / AC-043（int8_cube 簇）** — INT8 版的 fractal 装载精确性失效（C0=32 对齐 / L1 NZ→L0B stride 维度 / 尾块静态化）。本条是 **half/bf16（C0=16）版的 reduction 截断**，与 int8 簇正交：int8 簇失效在 stride/对齐/尾块，本条失效在 channelSize 把 K 归约截断到单 fractal。手写 Cube 先排 int8 簇（int8 操作数），再排本条（half 操作数 + K>N）。
- **AC-027 fp16x2_double_fp16_matmul_precision** — 同在 half matmul 精度域，但 AC-027 是操作数 2-byte rounding 的 MARE 物理墙（`mismatch 0% 却 FAIL`、ideal-fp16 仿真相等），本条是归约截断的结构 bug（常量权重假 PASS、随机权重爆 MARE、贡献行恒 16）。先排本条（结构正确性），再排 AC-027（精度极限）。
- **AC-046 direct_mmad_fractal_l1_co1_reuse** — 同属"绕过高阶 Matmul<> 手写 fractal"路径的 debug 失效模式。本条是 half Zn B-load channelSize 维度的具体排布错，AC-046 是 L1/L0C pingpong reverse dep + K-tail 对齐。优先用高阶模板规避整簇。
- **AC-022 grouped_matmul_llm_tile_retune** — tile 选择（baseM/baseN/baseK）。本条的 16 宽 K-chunk 即 baseK=16 的一种极小 tile retune，但动机是 half Zn channelSize 的正确性（C1=N/16 截断），非 duration。
