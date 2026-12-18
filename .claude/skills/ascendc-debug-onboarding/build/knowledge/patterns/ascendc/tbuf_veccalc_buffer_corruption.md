<!-- 生成物：由 scripts/apply_patches.py 从 vendor/ + patches/overlay/ 重建。
     直接改本文件会被下次重跑静默抹掉——build/ 每次都是 rmtree 后全量重建。
     要改就改 vendor/ 原文、patches/overlay/ 整文件替换，或 apply_patches.py 的变换规则。 -->
# AC-013：TBuf<VECCALC> 多 buffer 分配时向量操作可能覆盖相邻 buffer

- 状态：候选
- 命中次数：1
- 有效修复次数：1
- 误用次数：0
- 适用阶段：AscendC

## 适用场景

AscendC CV 融合 kernel 的 Vector 侧在 `TBuf<VECCALC>` 中分配多个 buffer（通常 5 个以上），且某个 buffer 上执行 `Duplicate`、`Cast`、`Add` 等向量操作时，操作的物理写入范围可能超出该 buffer 的逻辑边界，覆盖相邻 buffer 中已有的数据。

## 典型现象

- 基础 case 偶尔通过、偶尔大面积 mismatch（如 76-80%），误差绝对值极大（`abs_max > 70`），远超正常精度误差范围。
- 错误不与某种 tail/boundary case 关联，而是所有元素全面偏差。
- 局部数学修正（如改公式、改 stride）无效；只有在某个 buffer 的内容被“刷新/重新加载”后才恢复正确。
- 如果仅对某一个 buffer 做 Dump，发现其值在两次使用之间莫名改变，但代码中没有对该 buffer 的显式写入。

## 常见原因

`TBuf<VECCALC>` 内部按连续地址分配多个 buffer。当某个 buffer（如 `accBuf_`）上的 `Duplicate` 操作按对齐粒度写入的物理范围超出其逻辑分配大小时，会覆盖相邻 buffer（如 `scaleBuf_`）的 UB 内存。被覆盖的 buffer 在后续使用时读到脏数据，导致大面积精度错误。

这不是显式编程错误，而是 TBuf 内存布局的隐式陷阱：开发者以为各 buffer 相互独立，实际上物理地址可能相邻且无保护。

## 修复清单

1. **降低持久化 buffer 的内存占用**：如果某个 buffer 需要跨多次迭代保持数据，尝试用更紧凑的 dtype 存储（如用 bf16 代替 fp32），减少其物理占用，增大与相邻 buffer 的物理间距。
2. **在使用前重新加载**：不依赖 UB 数据跨方法调用持久化。在每次使用前从 GM 或从紧凑格式 buffer 重新 Cast/Copy 到工作 buffer。例如：存储 `scaleBf16Buf_`（bf16），每次迭代前 `Cast(scaleFp32Buf_, scaleBf16Buf_, CAST_RINT, count)` 重新生成 fp32 版本。
3. **减少同时活跃的 buffer 数**：将部分 buffer 合并为分时复用（time-shared），减少 TBuf 中同时分配的 buffer 数量。
4. **验证**：在怀疑被覆盖的 buffer 使用前后各插入 DumpTensor，对比两次 dump 值是否一致。

## 反例和不适用场景

- 如果 buffer 数量少（4 个以内），物理间距通常足够，本问题不太可能触发。
- 如果错误集中在 tail rows / tail cols 等特定边界，优先检查 AC-008（字节对齐截断）或 AC-006（逻辑边界截断）。
- 如果 bf16 case 全面垃圾值但 fp16 正常，优先检查 AC-011（Cast roundMode）。
- 如果错误只在 `tasksPerCore > 1` 时出现，优先检查 AC-012（流水线排空）。

## 证据来源

- `quant_matmul_reduce_sum_weight_nz`（2026-05-31）：TBuf<VECCALC> 中 `scaleBuf_`（fp32 x2Scale）被 `accBuf_` 的 `Duplicate` 操作覆盖，导致 basic case 76-80% mismatch。修复：将 x2Scale 以 bf16 存储到 `scaleBf16Buf_`，每次 `ProcessOneBatch` 前调用 `RefreshX2ScaleFp32` 从 bf16 重新 Cast 到 fp32。修复后 basic 2/2 PASS，全量 22/22 PASS，all mismatch 0.00%。
