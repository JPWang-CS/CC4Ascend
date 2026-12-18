# AC-029: Preconvert BF16 bias to FP32 for C2V epilogue

- Status: candidate
- Source: sparse4to2quant_matmul_dequant_weight_nz, 2026-06-09

## When to use

A C2V matmul epilogue adds bias[N]. No-bias cases pass, but with-bias cases mismatch or only fail on the first wrapper invocation.

## Pattern

Do not start by changing Cube/B layout. Isolate the bias path first. A stable route is to convert BF16 bias to FP32 contiguous at the Python wrapper or pybind boundary, then let AIV consume only FP32 bias with DataCopy + Add.

## Evidence

This fixed sparse4to2 basic with-bias mismatch and the final implementation passed basic 2/2 and general 23/23.
