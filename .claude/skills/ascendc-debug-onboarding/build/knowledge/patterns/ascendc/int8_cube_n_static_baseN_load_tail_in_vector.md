<!-- 生成物：由 scripts/apply_patches.py 从 vendor/ + patches/overlay/ 重建。
     直接改本文件会被下次重跑静默抹掉——build/ 每次都是 rmtree 后全量重建。
     要改就改 vendor/ 原文、patches/overlay/ 整文件替换，或 apply_patches.py 的变换规则。 -->
# AC-043：INT8 Cube N-fractal 装载使用静态 baseN，validN 只在 Vector 尾块处理

- 状态：候选
- 命中次数：1
- 有效修复次数：1
- 误用次数：0
- 适用阶段：AscendC 精度调试

## 适用场景

手写 INT8 Cube matmul 使用 `LoadNdGmToNzL1 -> LoadNzL1ToZnL0B -> Mmad -> Fixpipe -> Vector epilogue` 的 C->V 融合路径，并且同一个 kernel 需要处理 `N < baseN` 或 N tail。

典型算子：

- A8W8 grouped matmul；
- per-token / per-channel dequant grouped matmul；
- Cube 产出 int32 partial，Vector 再做 scale / cast / output。

## 典型现象

- kernel 能编译运行，没有 TIMEOUT 或 runtime error；
- basic case 中一部分元素 bit-exact，一部分列大面积错误；
- `N=32` 这类看似已按 INT8 C0 对齐的 case 仍然失败；
- DumpTensor 发现 Cube workspace 的后半段 N 列为 0、旧值或错列；
- 将 `validN` 传入 INT8 B 侧 L0B 装载后失败，撤回到静态 `baseN` 后通过。

## 根因

INT8 B 侧 L0B 的 NZ/Zn fractal 装载按 C0=32 和静态 tile 形状组织。`validN` 是逻辑尾块宽度，不是低阶 L0B 装载的稳定 tile 宽度。

错误倾向：

```cpp
LoadNzL1ToZnL0B(bL0, bL1, kLen, validN, ...);
Mmad(cL0, aL0, bL0, validM, validN, kLen, ...);
```

当 `validN < baseN` 或正好触发小 N/tail 时，L0B repeat / split 只填充了部分 N-fractal。后续 Fixpipe 或 Vector 消费仍按 workspace tile 读取，导致半列正确、半列错误。

正确策略：

```cpp
LoadNzL1ToZnL0B(bL0, bL1, kLen, baseN, ...);
Mmad(cL0, aL0, bL0, baseM, baseN, kLen, ...);
```

然后只在 Vector epilogue / writeback 处使用 `validM` / `validN`：

```text
Cube: static baseM/baseN/baseK fractal tile
Vector: clamp logical validM/validN, DataCopyPad only valid output
```

## 修复清单

1. 检查 B 侧 `LoadNzL1ToZnL0B`、`Mmad`、Fixpipe 的 N 参数是否被 `validN` 污染。
2. 对 INT8 Cube 主路径恢复静态 `baseN`，并保证 `baseN % 32 == 0`。
3. workspace slot stride 仍按 `baseN`，不要因为尾块改成 `validN`。
4. Vector dequant/output 根据 `validN` 读取和写回逻辑列，避免 padded 列污染用户输出。
5. 用 `N=32`、`N<baseN`、`M` 非 16 对齐和多 expert ragged groupList case 做回归。

## 不适用场景

- 纯 Vector kernel；
- 完全使用高阶 Matmul API 管理 fractal 装载的 kernel；
- N/K 未按 C0=32 对齐时，先读 AC-021；
- L1 NZ 到 L0B 的 K stride 参数错误时，优先读 AC-023。

## 证据来源

- `history_tasks/grouped_matmul_a8w8o16_pertoken_cv`：`basic[0] N=32` 出现约半数元素正确、半数错误。DumpTensor 发现 Cube 只算出前 16 N-cols。修复为 L0B/Mmad 静态 `baseN`，尾块只在 Vector 消费端处理后，basic 2/2、general 20/20 bit-exact PASS。
- 关键文件：`history_tasks/grouped_matmul_a8w8o16_pertoken_cv/kernel/matmul.h`、`history_tasks/grouped_matmul_a8w8o16_pertoken_cv/kernel/matmul_tile.h`、`history_tasks/grouped_matmul_a8w8o16_pertoken_cv/kernel/dequant_scale.h`。
