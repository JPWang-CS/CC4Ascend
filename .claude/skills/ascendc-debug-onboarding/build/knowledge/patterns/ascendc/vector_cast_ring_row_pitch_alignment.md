<!-- 生成物：由 scripts/apply_patches.py 从 vendor/ + patches/overlay/ 重建。
     直接改本文件会被下次重跑静默抹掉——build/ 每次都是 rmtree 后全量重建。
     要改就改 vendor/ 原文、patches/overlay/ 整文件替换，或 apply_patches.py 的变换规则。 -->
# AC-047：C→V ring 行 Cast 的逻辑宽度与物理 UB 行距分离

- 状态：候选
- 命中次数：1
- 有效修复次数：1（仅运行时对齐故障）
- 误用次数：0
- 适用阶段：AscendC 运行时调试

## 适用场景

- C→V 或 workspace→Vector 路径把 16-bit ring 行逐行 `Cast` 为 FP32。
- row 0 从对齐基址执行正常，row 1 及后续行触发 `507015` / `VEC UB address not aligned`。
- 逻辑行宽和可见字节跨度看似已满足 32B 对齐，但故障仍稳定复现。

## 容易出错的假设

只检查工作 TBuf 的基址，或只确认逻辑行跨度是 32B 的整数倍，就认为每一行都满足目标 Vector 转换路径的有效起址约束。这样会混淆逻辑 `validN` 与队列中实际供 Vector API 消费的物理 UB 行距。

## 证据化定位与修复

1. 保留 queue、workspace 写回和跨核同步协议，只临时隔离到逐行输入 `Cast`。
2. 对比“所有行执行”与“仅 row 0 执行”：前者异常、后者正常时，把检查点收敛到动态源行距，不继续修改后续 Add、激活或 Reduce。
3. 将逻辑有效宽度与物理 UB row pitch 分离；调整物理 pitch 时同步更新队列容量、搬运目的 stride 和行 offset，逻辑 `validN` 不变。
4. pitch 必须由目标 API/架构的实际验证确定。单次证据中 16-bit ring 从 128B pitch 调整为 256B 后消除了 507015；这不是“所有 Cast 必须使用 256B”的通用常量。
5. 运行时异常消失后重新进入精度验证；该修复只证明对齐故障闭环，不代表算子正确性通过。

## 反例和不适用场景

- row 0 也失败时，先检查 LocalTensor 基址、TBuf 分区和 launch/offset 合同。
- 异常消失但只剩 case-level mismatch 时，转入 precision debug，不继续把数值问题归因于对齐。
- 不得通过 host fallback、修改 reference、放宽精度或绕过 Cube 来规避验证。

## 证据来源

- `matmul_sigmoid_sum_custom`（2026-07-17/18）：逐段隔离证明每行 `ringLocal` 输入 Cast 可复现 507015，而仅 row 0 正常；把物理 UB row pitch 调整为 256B 后，两条 basic case 均不再出现运行时异常并进入稳定 `FAIL_CUSTOM`。后续通过独立的 tiling snapshot、物理槽同步与 target core-cap 修复，任务最终达到 authoritative 22/22 PASS；本条仍只把 256B pitch 计作运行时对齐修复，不把后续整体 PASS 错归因于它。
