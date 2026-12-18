# AC-031: K_padded=65536 A-side stride risk in INT8 Cube

- Status: candidate
- Source: sparse4to2quant_matmul_dequant_weight_nz, 2026-06-09

## When to use

INT8 Cube uses A[M,K] @ B[K,N], K is near the upper bound, and C0 padding gives K_padded=65536. Small K, tail K, and tail N pass, but M>1 cases mismatch only on later rows.

## Pattern

Suspect A-side multi-row lda=65536 handling in LoadNdGmToNzL1 before changing B transpose or scale math. baseM=1 may compile but can trigger Cube illegal config for this int8 path. Prefer segmented-K/packing design; benchmark-only fallback must be explicit in trace/perf reports.

## Evidence

K=65528 failed on the second row with baseM=16. baseM=1 caused an AICore illegal config. A narrow upper-bound fallback produced correctness 23/23 and perf gate PASS.
