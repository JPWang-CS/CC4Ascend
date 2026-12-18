<!-- 生成物：由 scripts/apply_patches.py 从 vendor/ + patches/overlay/ 重建。
     直接改本文件会被下次重跑静默抹掉——build/ 每次都是 rmtree 后全量重建。
     要改就改 vendor/ 原文、patches/overlay/ 整文件替换，或 apply_patches.py 的变换规则。 -->
# AC-050：FP16 极小 GroupNorm 组的可观察 dtype 物化边界

- 状态：候选
- 命中次数：1
- 有效修复次数：1
- 误用次数：0
- 适用阶段：AscendC precision debug

## 适用场景

CV fusion 在 MatMul/activation 后执行 GroupNorm；输入输出为 FP16，`groupSize` 极小（尤其 2），实现为了精度或 API 可用性把中间量长期保留在 FP32，而 golden 的每个 PyTorch tensor operation 会把结果物化回 FP16。

## 典型现象

- 一般 shape、BF16/FP32 和较大 group 全过，只有 FP16 `groupSize=2` 有少量 mismatch。
- 上游 H 仅差一个 FP16 ULP，但两元素方差接近零，归一化把该差异放大到数倍容差。
- 只调 Rsqrt、只舍入 mean/variance 或把完整路径改成 half `Sqrt/Div` 都可能回退。
- 精确 stage dump 可显示 C0 与 Vpre 已匹配，而 mean/variance/eps/sqrt/normalize/affine 的第一个可观察 tensor 边界开始偏离。

## 可复用判定链

1. 先用 exact failing group 的 C0、activation 输出和 GroupNorm stats 对比，定位第一个差异；不得仅凭最终误差猜测 Rsqrt。
2. 区分独立统计语义：golden 的 mean 与 variance 可能各自从原输入计算，variance 不一定消费已经舍入的公开 mean。
3. 只在被证据限定的 dtype/极小 group 分支物化 golden 可观察边界，包括 mean、variance、variance+eps、sqrt/div、normalize 和 affine；其它 dtype/group 保留已验证的通用路径。
4. 每个候选都跑 full correctness；CPU emulation 若使用的 H 与 device H 不同，不能单独证明舍入策略有效。

## 反例和边界

- `groupSize>=8` 且误差首先出现在 low-level `Rsqrt` 时，优先验证一次 Newton refinement，不应套用极小组分支。
- 如果 C0 或 activation 输出已有结构性大误差，先修上游 layout/算术，GroupNorm dtype 物化不能掩盖它。
- 不允许通过放宽 tolerance、修改 golden 或改 validator 接受误差。

## 证据来源

- `gemm_biasadd_hardtanh_mish_groupnorm_custom`（2026-07-20）：full gate 从 20/22 收敛到仅 case13 FP16 `groupSize=2` 失败，基线为 110/8192 bad、`max_abs=0.007080`。两版未经边界证据的 S=2 特化分别回退到 112 bad/0.01489 和 106 bad/0.01501。精确 C0/Vpre probe 与对齐的 stage dump证明 Vpre H 最终匹配 CPU 后，保留 variance 的独立 FP32 mean，同时按 golden 物化 FP16 mean、var、var+eps、sqrt、normalize 和 affine，case13 达到 0 bad、`max_abs=0.0004883`，full 22/22 PASS。
