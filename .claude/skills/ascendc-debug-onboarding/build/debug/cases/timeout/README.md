<!-- 生成物：由 scripts/apply_patches.py 从 vendor/ + patches/overlay/ 重建。
     直接改本文件会被下次重跑静默抹掉——build/ 每次都是 rmtree 后全量重建。
     要改就改 vendor/ 原文、patches/overlay/ 整文件替换，或 apply_patches.py 的变换规则。 -->
# Timeout Cases

只在 `execution_debug` 且 `execution_subtype=timeout_hang` 时读取。

## 读取上限

- 默认读取本 README + 最匹配的 1 个 case。
- 证据不足时最多读取 2 个 case，并在 `debug_state.json.iterations[].knowledge_read_summary` 记录原因。
- 禁止为找灵感扫描整个 `cases/timeout/` 目录。

## Case Index

| Case | Signals | Primary lesson |
| --- | --- | --- |
| `fused_quant_mat_mul_gelu__mix_aic_aiv_collective_wait.md` | `KERNEL_TYPE_MIX_AIC_1_2`、`507014`、only AIV0 computes | all AIV lanes must participate in mode `0x2` queue acquire/release。 |
| `quant_batch_matmul_v4_gb_dynamic_pergroup__coreidx_crosscore_hang.md` | V->C->V dynamic quant matmul、no output、1C2V / MIX AIC/AIV | 使用业务 `coreIdx = GetBlockIdx() / GetSubBlockNum()`，并配对 V2C/C2V flags。 |

## Add New Cases

命名格式：`<op>__<short_signature>.md`。

每个 case 保持紧凑，建议只包含：

- Snapshot：算子、症状、错误码、相关 kernel type。
- Root cause：最小根因。
- Fix pattern：可复用修复方式。
- First checks：下次遇到同类问题时优先检查什么。
- Evidence source：来自哪个任务或验证记录。
