<!-- 生成物：由 scripts/apply_patches.py 从 vendor/ + patches/overlay/ 重建。
     直接改本文件会被下次重跑静默抹掉——build/ 每次都是 rmtree 后全量重建。
     要改就改 vendor/ 原文、patches/overlay/ 整文件替换，或 apply_patches.py 的变换规则。 -->
# quant_batch_matmul_v4_gb_dynamic_pergroup Timeout Case

This reference is a compact, self-contained case study for AscendC validation hangs in a V->C->V dynamic-quant matmul. It is intended for agent use during the `execution-debugger.md` timeout/hang path; do not read external workspace files to apply it.

## Case Snapshot

- Operator: `quant_batch_matmul_v4_gb_dynamic_pergroup`
- Remote task directory used during the debug session: `<task-dir>`
- Symptom: `${VALIDATE_basic}` appeared to hang during AscendC validation.
- Final correctness state after debug: `22/22 PASS`.
- Follow-up stable state: the 2026-06-04 archive uses a `KERNEL_TYPE_MIX_AIC_1_2` implementation and original-shape duration-only gate `PASS` (`19/22 >0.9x`, min `0.86x`, avg `1.51x`).
- This document is still primarily a timeout/hang reference. For the stabilized 1C2V performance recipe, read `knowledge/patterns/ascendc/vcv_1c2v_tile_split_dynamic_quant.md`.

## Effective Debug Order

1. Audit process and logs first.
   - Identify whether the outer agent is stuck, validation is stuck, or an old process is still running.
   - Backup current generated files before taking over.
   - Record process snapshot before killing anything.
2. Treat no-output validation as a kernel-hang risk before treating it as precision mismatch.
3. Split dataflow into boundaries:
   - `A_ws`: A-side int8 quant workspace.
   - `B_ws`: B-side int8 quant workspace.
   - `S1_ws`: A scale.
   - `S2_ws`: B scale.
   - `P_ws`: Cube partial int32 result.
   - `out`: final dequantized output.
4. Only after basic validation returns should precision debug compare these layers.
5. Run the full correctness gate before performance. Do not mix performance rewrites with hang/accuracy fixes.

## Hang-Specific Checks

### Mixed AIC/AIV Core Index

In MIX AIC/AIV kernels, `GetBlockIdx()` is not always the business logical core id. Account for sub-blocks before mapping task ownership, workspace slots, or flag slots:

```cpp
coreIdx_ = GetBlockIdx() / AscendC::GetSubBlockNum();
```

If this is wrong, AIC and AIV can disagree on which tile/slot they are producing or consuming. The symptom often looks like a dead wait, but the root is offset/flag ownership mismatch.

### V2C and C2V Flags

Check every producer/consumer edge:

- AIV writes A/B/S workspace -> AIC waits before Cube consumes.
- AIC writes P workspace -> AIV waits before Vector dequant consumes.
- Each active producer path reaches the matching `CrossCoreSetFlag`.
- Each active consumer path waits on the same flag id and same stage number.
- Tail branches and inactive-core branches do not skip a signal that another core still waits for.

Do not judge only by the main aligned case. The hang may only appear when `M/N/K/group_size` changes active-core or tail behavior.

### 1C2V Follow-Up Check

If the timeout appears after switching to `KERNEL_TYPE_MIX_AIC_1_2`, verify these before changing formulas:

- `coreIdx_ = GetBlockIdx() / AscendC::GetSubBlockNum()`;
- `subBlockIdx_ = AscendC::GetSubBlockIdx()`;
- both AIV lanes reach one V2C signal for every Cube compute;
- AIV1 still signals V2C when it reuses B/S2/Bq and does not run B quant for the current M tile;
- both AIV lanes wait C2V, then split dequant/output by non-overlapping M rows;
- no early return skips a signal that AIC or the other AIV lane expects.

### Pipe Direction

Common intended directions:

- AIC FixPipe writes workspace then notifies AIV:
  - producer context: `CrossCoreSetFlag<0x2, PIPE_FIX>(flag)`
  - consumer read context: `CrossCoreWaitFlag<0x2, PIPE_MTE2>(flag)`
- AIV reads/finishes workspace consumption then releases AIC:
  - producer/release context: usually the pipe tied to the read/consume path
  - AIC wait context: the pipe that must not advance before release
- UB vector compute to GM copy:
  - `SetFlag<HardEvent::V_MTE3>(ev)`
  - `WaitFlag<HardEvent::V_MTE3>(ev)`

Use `ascendc-api` for exact API semantics when the pairing is unclear.

### Queue and Loop Progress

For any suspected hang, inspect:

- `AllocTensor` / `EnQue` / `DeQue` / `FreeTensor` balance in each loop path.
- loop termination for every `for`/`while` over M, N, K, groups, and slots;
- early `return` or `continue` between wait and set;
- active-core predicates that differ between producer and consumer;
- flag slot reuse across iterations without a clear drain.

## Workspace Handoff Lesson

Host-visible final workspace correctness does not prove the Cube stage consumed correct data. In this case, workspace looked plausible from host/debug views while Cube partials still disagreed with the reference.

High-risk handoff pattern:

```cpp
workspace.SetValue(offset + i, value);
auto v = workspace.GetValue(offset + i);
```

This scalar GM handoff can behave differently from the intended vectorized producer -> Cube consumer path and can expose stale/visibility issues. For shared A/B/S/partial buffers that the next hardware stage consumes densely, prefer UB-buffered `DataCopy` paths with explicit synchronization.

## After the Hang Is Gone

Then use precision evidence:

- Compare `A_ws` and `B_ws` with the torch/NPU quant reference.
- Compare `P_ws` with `A_ws @ B_ws`.
- Compare `out` with `P_ws * S1 * S2 + bias`.

For this operator family, matching torch NPU reference required vector `Div` semantics for dynamic quantization and `Cast(CAST_RINT)` for rounding. Scalar IEEE fp32 division was not a safe replacement for the vector path.

## Do Not Generalize Too Far

- This case supports the timeout/handoff strategy for complex V->C->V and dynamic quant operators.
- It does not prove a blind 1C2V switch is safe. The stable version required explicit AIV0/AIV1 work division, B/S2/Bq reuse, and dequant/output row split.
- It does not replace the main sync guide or DumpTensor workflows. Use it to choose the first debug boundary when validation cannot return.
