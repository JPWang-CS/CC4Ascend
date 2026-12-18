<!-- 生成物：由 scripts/apply_patches.py 从 vendor/ + patches/overlay/ 重建。
     直接改本文件会被下次重跑静默抹掉——build/ 每次都是 rmtree 后全量重建。
     要改就改 vendor/ 原文、patches/overlay/ 整文件替换，或 apply_patches.py 的变换规则。 -->
# AC-030: Synchronize pybind NPU preprocessing before custom launch

- Status: candidate
- Source: sparse4to2quant_matmul_dequant_weight_nz

## When to use

pybind creates padded, transposed, or dtype-converted NPU temporaries such as xPadded, weightKn, or biasFloat, then immediately launches a custom kernel. run_accuracy first call fails, but direct extension calls or a second call pass.

## Pattern

Treat this as a first-call/input-copy race. Check H2D copy, copy_, dtype conversion, and custom launch stream dependencies. Move dtype conversion to the Python wrapper when useful and synchronize the NPU boundary before launch.

## Evidence

The candidate path initially read unstable bias/preprocess temporaries. Python-side FP32 bias plus pre-launch synchronization made basic/general accuracy stable.
