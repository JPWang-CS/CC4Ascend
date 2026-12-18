<!-- 生成物：由 scripts/apply_patches.py 从 vendor/ + patches/overlay/ 重建。
     直接改本文件会被下次重跑静默抹掉——build/ 每次都是 rmtree 后全量重建。
     要改就改 vendor/ 原文、patches/overlay/ 整文件替换，或 apply_patches.py 的变换规则。 -->
# fused_quant_mat_mul_gelu Timeout Case

This reference is a compact case study for `KERNEL_TYPE_MIX_AIC_1_2` hangs where only one AIV lane does real Vector work. Use it during the `execution-debugger.md` timeout/hang path when validation returns `507014`, all cases timeout, or a workspace queue uses `CrossCoreSetFlag/WaitFlag<0x2>`.

## Case Snapshot

- Operator: `fused_quant_mat_mul_gelu`
- Symptom: `${VALIDATE_all}` returned `0/22 PASS`, `22 ERROR`, then timeout.
- Error signature: `RuntimeError: ACL stream synchronize failed, error code:507014`; watchdog classified it as kernel execution hang.
- Kernel shape: `KERNEL_TYPE_MIX_AIC_1_2`; AIC writes int32 matmul workspace, AIV0 dequantizes + bias + GELU, AIV1 has no real compute.
- Final result after fix: all accuracy `22/22 PASS`; performance gate PASS.

## Root Cause

The workspace queue used mode `0x2` CrossCore sync between AIC and AIV:

```cpp
CrossCoreSetFlag<0x2, PIPE_FIX>(cubeNotifyVecId);
CrossCoreWaitFlag<0x2>(cubeNotifyVecId);
CrossCoreSetFlag<0x2, PIPE_MTE2>(vecNotifyCubeId);
CrossCoreWaitFlag<0x2>(vecNotifyCubeId);
```

In this mode, the protocol behaved as a collective AIC/AIV handoff:

- AIC -> AIV data-ready signal is observed by all AIV lanes in the core.
- AIV -> AIC slot-free/release signal must be contributed by all AIV lanes before AIC can safely continue.

The broken version let only AIV0 participate because only AIV0 did GELU. AIV1 exited or skipped queue calls. AIC then waited for a complete release that never arrived.

## Fix Pattern

Even if only AIV0 computes, all AIV lanes must participate in queue flags:

```cpp
if ASCEND_IS_AIV {
    if (GetSubBlockIdx() == 0) {
        vecKernel.Init(...);
    }
    wsQueue.InitFreeSlots();  // all AIVs
}

...

if ASCEND_IS_AIV {
    auto slot = wsQueue.ConsumerAcquire();  // all AIVs wait
    if (GetSubBlockIdx() == 0) {
        vecKernel.Process(slot, ...);       // only AIV0 computes
    }
    wsQueue.ConsumerRelease();              // all AIVs release
}
```

Do not "fix" this by making AIV1 return before acquire/release. That can remove compute overlap but preserve the deadlock.

## Watchdog Checklist

When a `MIX_AIC_1_2` kernel hangs:

1. Search for `KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2)`.
2. Search all `CrossCoreSetFlag<0x2` and `CrossCoreWaitFlag<0x2`.
3. Identify which calls are producer acquire, producer release, consumer acquire, consumer release.
4. If only `GetSubBlockIdx()==0` enters queue calls, suspect deadlock.
5. Require all AIV lanes to execute the queue protocol; guard only the real compute block.
6. After the hang is gone, rerun all accuracy. In this case the next failures were ordinary tail-N precision errors, not more timeout.

## Evidence Source

- `history_tasks/fused_quant_mat_mul_gelu/timeout_context.md`: captured `507014`, all 22 cases erroring, and kernel execution hang classification.
- `history_tasks/fused_quant_mat_mul_gelu/kernel/workspace_queue.h`: final version documents mode `0x2` collective behavior and all-AIV participation.
- `history_tasks/fused_quant_mat_mul_gelu/kernel/fused_quant_mat_mul_gelu.h`: final version keeps AIV1 in `InitFreeSlots`, `ConsumerAcquire`, and `ConsumerRelease`, while only AIV0 calls `vecKernel.Process`.
