<!-- 生成物：由 scripts/apply_patches.py 从 vendor/ + patches/overlay/ 重建。
     直接改本文件会被下次重跑静默抹掉——build/ 每次都是 rmtree 后全量重建。
     要改就改 vendor/ 原文、patches/overlay/ 整文件替换，或 apply_patches.py 的变换规则。 -->
# AC-045：同源多 MIX entry 的 function-key 与 metadata 不一致

- 状态：候选
- 命中次数：2
- 有效修复次数：2
- 误用次数：0
- 适用阶段：AscendC build/runtime launch debug

## 适用场景

一个 AscendC source translation unit 内声明多个 dtype-specific `__global__` MIX entry，generated host stub 为它们分配不同 `func_key`，但 AIC/AIV metadata section 没有对应区分。

## 典型现象

- build PASS，输出稳定但只包含 Cube raw result，AIV epilogue 完全不生效。
- generated launcher 打印 `RegisterAscendBinary=107000`、`LaunchAscendKernel=507000`，而 pybind 的 void `_do` wrapper 不传播返回值。
- marker、DumpTensor 或 stream synchronize 容易把问题误判为 C2V visibility；实际可能只有部分 MIX component 启动。

## 证据化判定

1. 读取 generated `host_stub.cpp`，记录每个 entry 的 host function key。
2. 对照 AIC/AIV `.ascend.meta` section 名称或 config；若 host 为 0/1/2 而所有 metadata 都是 key 0，launch contract 不一致。
3. 不要用 `KERNEL_TASK_TYPE` 猜修 function key；它是 tiling-key/task-type 合同，不等价于 generated entry metadata。
4. 收敛为“每个 translation unit / device binary 只有一个精确 custom global entry”。可以在单 entry 内按 tiling dtype tag 分发模板，也可以让 dtype/stage 使用各自独立 source/binary；关键是 host symbol、function key 与该 binary 的 AIC/AIV metadata 一一对应。
5. 重新生成并检查 host/metadata 后，再跑标准 basic。单入口后暴露出的同步 timeout 是新的独立故障，不能回退到旧部分启动结果。

## 反例和边界

- 多个 entry 位于独立 source/binary 且 host key 与 metadata 一致时，本 pattern 不适用。
- `aclrtSynchronizeStream` 成功不排除 generated registration/metadata 不一致；必须看 generated artifacts 和完整 MIX 输出。
- 单入口修复只关闭 launch contract，不自动证明同步或精度 PASS。

## 证据来源

- `gemm_sigmoid_scaling_residual_add_custom`（CANN 9.0.0）：host stub 为 BF16/FP16/FP32 发出 key 0/1/2，而所有 AIC/AIV metadata section 为 key 0。旧输出逐元素等于 raw Cube `z`，AIV marker 全部不可见。收敛为单 entry 后旧的 107000/507000 与 AIC-only 假结果消失；后续在独立修复 D3 后 full MIX basic 达到 2/2 PASS。
- `gemm_biasadd_hardtanh_mish_groupnorm_custom`（2026-07-20）：单个 cpp 通过宏定义九个 global 后，两个受控 probe 均打印 `RegisterAscendBinary=107000`、三段 `LaunchAscendKernel=507000` 并返回全零。先拆为每 dtype 一个独立 source/entry 后注册错误消失并暴露真实 507015 L0C conflict；最终交付进一步使用每 dtype/stage 一个独立 source/entry，full 22/22 PASS。该证据只证明注册合同修复，不把后续精度问题归因于 AC-045。
