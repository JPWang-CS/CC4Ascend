<!-- 生成物：由 scripts/apply_patches.py 从 vendor/ + patches/overlay/ 重建。
     直接改本文件会被下次重跑静默抹掉——build/ 每次都是 rmtree 后全量重建。
     要改就改 vendor/ 原文、patches/overlay/ 整文件替换，或 apply_patches.py 的变换规则。 -->
# AC-036：DataCopy/Fixpipe 参数单位与 valid/aligned extent 混用

- 状态：候选
- 命中次数：2
- 有效修复次数：2
- 误用次数：0
- 适用阶段：AscendC 精度 / 运行时调试

## 适用场景

CV kernel 中使用 `DataCopy`、`DataCopyPad`、`DataCopyExtParams` 或 ND/NZ 搬运，尤其是 GM↔UB、GM↔L1、UB↔GM 的 tail、sub-32B row、scale/bias 小张量、dynamic quant workspace handoff。

## 典型现象

- tail 行/列缺失，整齐 shape 通过，非 32B 对齐 shape 失败。
- runtime error 指向非法访问或 OOB，但代码中没有明显越界下标。
- `srcStride=0` 被误判后改坏，或真正的 stride 单位错误导致行间错位。
- Cube M-tail 只错最后一行；每个 N tile 的首个 16-column fractal 正确、后续 fractal 错，而 N-tail 本身正确。
- GM 搬入尾块时读取了 padding 区，随机输入失败但构造输入不容易复现。
- FP32 strided column 以 4B valid block 搬入 UB 后，每个值实际占独立 32B 槽；直接按紧凑 LocalTensor 写回会读到 padding，错误集中在 mirror/tail 行列。

## 根因

DataCopy 族的参数单位不是只看结构体名，而要同时看 API 和操作数位置：

- `DataCopyParams.blockLen` 配合 `DataCopy` 时按 32B datablock；配合 `DataCopyPad` 时按 byte。
- `DataCopyExtParams.blockLen` 始终按 byte。
- `DataCopyExtParams` 的 stride 单位依赖操作数位置：UB 侧常按 32B datablock，GM 侧按 byte。
- `DataCopy(dst, src, count)` 中 `count * sizeof(T)` 不是 32B 倍数时可能静默截断或要求改用 Pad 路径。
- GM→UB 搬入的 `blockLen` 应表达实际 valid bytes，不应使用 UB 对齐后的 bytes；否则尾块会越界读 GM。
- `uint16_t` 参数上限可能被大 shape 触发，超出时要拆分或使用更合适的参数结构。

Fixpipe 的 `srcStride` 还要匹配当前 CO1 NZ 物理 M pitch，而不是队列的静态 `baseM` 容量。`SetSingleShape(validM, validN, K)` 生成尾块时，这个 pitch 以 C0_Size 为单位，应使用 `AlignUp(validM, 16)`。例如 `validM=1` 却填写 `baseM=128`，会出现每个 N tile 首 16 列正确、后 112 列读取错误 CO1 位置的稳定签名。

`srcStride=0` 不一定错：UB 侧 `blockLen <= 32B` 且布局按 32B datablock 排布时，连续 data block 下 stride 可能自然为 0。`srcStride = -blockLen` 也可能是有意重复读取同一 scale/offset 的技巧，不能机械修。

## 修复清单

1. 对每个 DataCopy 调用写出方向、API、参数结构体、blockLen 单位、stride 单位。
2. 区分 `validBytes` 与 `alignedBytes`：GM 读写用 valid，UB 布局和 vector 计算可用 aligned。
3. 若路径在 `DataCopy` / `DataCopyPad` 间切换，条件必须同时覆盖 blockLen 对齐、stride 对齐和参数上限。
4. 遇到 sub-32B row，先确认 UB 每 row 是否实际占 32B datablock，再决定是否按紧凑布局读取。
5. 对大 shape 检查 blockLen/srcGap/dstGap 是否超过 `uint16_t`。
6. 对 `CO1 -> Fixpipe -> GM`，把 `mSize`、`nSize`、`srcStride`、`dstStride` 分开审计：valid size 控制可见区域，`srcStride` 必须匹配当前 16 对齐 M-fractal pitch，不能机械使用静态 tile capacity。
7. 若 GM strided sub-32B 读在 UB 中形成 32B 槽而消费者需要紧凑向量，不能把 Local stride 猜成字节；可用 `CreateVecIndex+Muls` 生成 `[0,32,...]` byte offsets，经 `Gather` 压紧，再以单个 valid-byte block 写回。

## 不适用场景

- 生产端 dump 正确、消费端 dump stale，且搬运参数已证实正确时，优先读 pipeline stale-read cluster。
- Cube fractal stride、Mmad `cmatrixInitVal` 错误不由本 pattern 单独覆盖。

## 证据来源

- `ascendc-transport-review/references/Checklist.md`
- `ascendc-transport-review/references/DataCopy.md`
- CV debug 已有 AC-008、AC-026 的 DataCopyPad tail/sub-32B 案例。
- `gemm_sigmoid_scaling_residual_add_custom`（2026-07-17）：BF16 `M=257,N=1025,K=2050` 仅最后一行失败，每个 128-column tile 呈首 16 列正确/后 112 列错误。将 Fixpipe `srcStride` 从静态 `baseM` 改为 `AlignUp(validM,16)` 后，basic 2/2 不回退，case19 与后续 all 中该 case 均 bit-exact。
- `bmm_transpose_softplus_custom`（2026-07-22，Ascend910B3）：FP32 对称 mirror 的 4B strided column 由 DataCopyPad 落入 32B UB 槽。把 Local `srcStride` 当字节设为 28 后，case_id8 bad 从 45 回退为 111，直接反证单位假设；改为 offsets `[0,32,...,480]` 的 `CreateVecIndex+Muls+Gather` 压紧后 basic 2/2 PASS。与逐 panel Cube ownership 及后续 bounded prefetch 修复合并后，权威 all 22/22 PASS、全部 bad=0。
