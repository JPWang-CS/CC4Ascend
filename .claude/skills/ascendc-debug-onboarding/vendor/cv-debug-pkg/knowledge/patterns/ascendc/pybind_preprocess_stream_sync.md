# AC-030: Synchronize pybind NPU preprocessing before custom launch

- Status: candidate
- Source: sparse4to2quant_matmul_dequant_weight_nz, 2026-06-09

## When to use

pybind creates padded, transposed, or dtype-converted NPU temporaries such as xPadded, weightKn, or biasFloat, then immediately launches a custom kernel. run_accuracy first call fails, but direct extension calls or a second call pass.

## Pattern

Treat this as a first-call/input-copy race. Check H2D copy, copy_, dtype conversion, and custom launch stream dependencies. Move dtype conversion to the Python wrapper when useful and synchronize the NPU boundary before launch.

## Evidence

The candidate path initially read unstable bias/preprocess temporaries. Python-side FP32 bias plus pre-launch synchronization made basic/general accuracy stable.
