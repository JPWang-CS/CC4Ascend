<!-- 生成物：由 scripts/apply_patches.py 从 vendor/ + patches/overlay/ 重建。
     直接改本文件会被下次重跑静默抹掉——build/ 每次都是 rmtree 后全量重建。
     要改就改 vendor/ 原文、patches/overlay/ 整文件替换，或 apply_patches.py 的变换规则。 -->
# AC-024：C->V->C->V 双 matmul + per-token 动态量化算子的正确性与 1C2V 落地链

- 状态：已采纳
- 命中次数：1
- 有效修复次数：1
- 误用次数：0
- 适用阶段：AscendC 转译 / 阶段三正确性 / 阶段四性能

## 适用场景

算子形如 `out = quantize(P_left @ x @ P_right)` 的**双 matmul 串联 + per-token 动态量化**。代表：`flat_quant_pertoken_int4`（`P1[M,M] @ x[K,M,N] @ P2[N,N]` 后按 K 维对整块 `M*N` 做 absmax 动态量化到 int8 承载逻辑 INT4，`[-7,7]`，`quantScale[K]` fp32）。典型信号：

- 两段 cube matmul 串联，第一段输出（中间量）需要再喂回 cube
- 按 token（batch / K）做 absmax 归约 + 归一化 + round + clip 的动态量化
- fp16 / bf16 输入，小 shape（K<=16, M<=32, N<=64）
- 要求真 Cube+Vector 融合 + 1C2V 性能

## 已验证落地链（flat_quant_pertoken_int4，22/22 精度 + perf PASS，真机）

### 1. fp32 不进 cube
V220 `Mmad` 仅接受 2B 输入（fp16/bf16）。两段 matmul 都必须 `aType×aType`；中间量（第一段输出）的 fp32→fp16 cast 交给 **vector**，不要在 cube 里做 fp32 matmul，也不要用 casting Fixpipe 在**同核内** Fixpipe(fp32 L0C)→MTE2 回读自身 GM（无强制 GM 可见性，会读到 stale）。

### 2. 数据流 C->V->C->V（中间量 cast 在 vector）
`mm1(P1@x → fp32 ws1) → AIV cast(fp32→fp16 ws_tmp) → mm2(tmp@P2 → fp32 ws2) → AIV quant`。三段跨核交接，与 flash_attention / quant_batch_matmul_v4 的 V->C->V 同构（见 AC-019）。

### 3. 1C2V 切分（见 AC-019 / AC-016）
`coreIdx_=GetBlockIdx()/GetSubBlockNum()`，`laneId=GetSubBlockIdx()`。两 AIV **全程参与 collective flag**（AC-016）。**elementwise 段按行切**（cast 按 alignedM 行、output 按有效 M 行，两 lane 写不重叠段）；**per-token 归约（absmax）不切**——两 lane 各自冗余读全量 `M*N` 算同一 scale，规避跨 AIV 归约（AC-019 红线）；**仅 lane0 写 quantScale**。

### 4. ★ 每个 CrossCoreSetFlag 前 PipeBarrier<PIPE_ALL> 排空（强化 AC-019）
**本类算子最隐蔽的根因。** 生产者（cube Fixpipe / vector DataCopyPad）写 GM 后，若直接 `CrossCoreSetFlag` 而不先 `PipeBarrier<PIPE_ALL>()` 排空，GM 写对消费者**尚未全局可见**时消费者已被唤醒 → **~30% 非确定撕裂读**（表现为 `evaluate_ascendc.sh` 同一 .so 重跑结果跳变：0/2→1/2→2/2，极易误判成环境/并发问题）。AC-019 的 `quant_batch_matmul_v4_init.h:110`（`PipeBarrier<PIPE_ALL>()` 紧接 `CrossCoreSetFlag<0x2,PIPE_MTE3>`）即此。**验证确定性必须 stress（同 case 跑 50×），禁止信单次 PASS。**

### 5. 非 16 对齐 N 要补 alignedN（cube C0 对齐；区别于 int8 的 AC-021）
N 不是 16 倍数时（如 N=24），mm2 的 contraction 维 `k=N` 与 free 维 `n=N` 不满足 fp16/bf16 的 `C0=16` fractal → **确定性**大面积错（非竞态，76%+ mismatch，5 次复现一致）。补 `alignedN=ceil(N/16)*16`：x 补到 `[K,alignedM,alignedN]`、P2 补到 `[alignedN,alignedN]`（补 0）、ws 全用 alignedN；quant 用 `srcStride=alignedN` 跨步读有效 N 列。padding 列/行为 0，对 absmax 与 matmul 累加均无贡献。

### 6. bf16 输入路径 cube 中间量用 fp16（精度）
中间量 tmp 与第二段权重 P2 用 **fp16**（10 尾数位）而非 bf16（7 尾数位）做 mm2：bf16 输入值在 fp16 中精确表示，fp16 中间量比 bf16 少约 8× 误差，修复 bf16 路径 `bit_exact_ratio < 0.995` 的 off-by-1。mm1 仍用 `aType`（匹配 reference 第一段 bf16 语义）。即 `mm2_ = SmallMatmulKernel<half,half,float,float>`、`p2GM_`/`wsTmpGM_` 恒为 half、pybind `p2_padded.to(at::kHalf)`。

## 诊断方法（可复用）
- **隔离实验**：绕开 harness，直接 import 已编译 `.so` + 用 `${TEST_SCRIPT}` 同款 fp32 公式，喂 `P1=I/P2=I`、单随机、双随机 —— 全 `match=1.000` 即锁定「matmul/quant 数学对、问题在同步」，避免在算法上空转。
- **stress 50×/case**：戳穿单次 PASS 假阳性，量化非确定率。
- **shape 相关性**：把失败 case 按 shape 维度归类（N=24 全 catastrophic→tail-N；bf16 全 borderline→精度），快速分流。

## Guardrail
- 不要把中间量 cast 或 absmax 移到 host / torch。
- 不要让两个 AIV 都写完整 output。
- 不要在 per-token 归约上做跨 AIV partial split（除非另设 reduction 协议）。
- 不要省略 SetFlag 前的 `PipeBarrier<PIPE_ALL>`。
- 共享容器并发构建会污染 `kernel/build`，eval 跳变时先查 `ps` 有无别的算子在编译，等安静 + 干净重建再信裁决。

## 证据来源
- `history_tasks/flat_quant_pertoken_int4`（2026-06-06）：接管阻塞阶段三 → 22/22 精度 PASS（stress 确定性：basic 50×、N=24/bf16/K>1 各 5× 逐次一致）+ perf gate PASS（duration-only 22/22 ≥0.9x，最差 3.44x，平均 6.32x，最大 10.81x）。
- 关联：AC-019（1C2V 切分 + 握手 + barrier）、AC-016（coreIdx/SubBlockNum + collective flag）、AC-021（int8 C0 对齐，本条是 fp16/bf16 版）。
