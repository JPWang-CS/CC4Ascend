<!-- 生成物：由 scripts/apply_patches.py 从 vendor/ + patches/overlay/ 重建。
     直接改本文件会被下次重跑静默抹掉——build/ 每次都是 rmtree 后全量重建。
     要改就改 vendor/ 原文、patches/overlay/ 整文件替换，或 apply_patches.py 的变换规则。 -->
# AC-008：DataCopyPad 写回 blockLen 32B 字节对齐截断

- 状态：已采纳
- 命中次数：2
- 有效修复次数：1
- 误用次数：0
- 适用阶段：AscendC

## 适用场景

AscendC 阶段，使用 `DataCopyPad` / `DataCopy` 写回任意 dtype 的连续小张量（含 scale fp32、量化 int8 输出、per-row 标量等）到 GM 时，存在 `blockLen` 字节数按 32B 对齐截断的风险。典型表现为 cube+vector 融合算子里 vector 末段写回 per-row scale / 量化 y 时尾块行被丢弃。

## 典型现象

- 整齐 case（行数为 8/16/32 倍数，或写回字节数为 32B 整数倍）全部通过。
- 非整齐 case（如 `validRows % (32B/sizeof(dtype)) != 0`）失败，bit_exact_ratio 跌破阈值；误差集中在最后几行。
- 末尾 `(validRows % (32B/sizeof(dtype)))` 个行未写入 GM；scale/y 末尾几行残留旧值或初始 0。
- 同一 task 内部其他列方向的归约/计算路径无异常（rowMax、Muls 等已正确按 validRows 截断）。

## 常见原因

- 用 `DataCopyParams.blockLen = validRows * sizeof(dtype) / 32` 这类整数除得到的 32B 块数：当 `validRows*sizeof(dtype)` 不是 32 的整数倍时小数部分被截断。
- 误以为 `DataCopyPad` 会自动补齐到 32B 边界并写入剩余字节——实际仍按 `blockLen` 指定的字节/块数写出，padding 语义仅作用于 dst 越界保护。
- 把 `blockLen` 与「行数」混淆：DataCopyParams 的 `blockLen` 单位是 32B 块（或字节，视 API 重载），不是逻辑行数。

## 修复清单

1. 在尾块/非整齐写回路径上，把 `blockLen` 按 32B 字节向上取整：`blockLen_bytes = ((validRows * sizeof(dtype) + 31) / 32) * 32`，或拆为「主体按 32B burst + tail 单独 burst」两段。
2. 优先改用 `DataCopyPad` 系列字节粒度 API + `DataCopyExtParams`，以 `blockLen` 字节为单位直接表达实际行字节数，避免整数除截断；同时利用其 padding 语义防止写越界。
3. 在 vector 写回前对补尾位置显式 `Duplicate(buf, 0, padCount)`，使 32B 对齐多写出的字节内容是已知值；配合 GM 端预留 padding 区或确保下游不读那几个 byte。
4. 验证：对每个写回点 dump GM[lastRow-2 : lastRow+2] 与上一 task 同位置的差值，确认无脏数据残留。

## 反例和不适用场景

- 整齐 shape 路径：`validRows * sizeof(dtype) ≡ 0 (mod 32)` 时本 bug 不触发，无需引入 DataCopyPad。
- 普通 `DataCopy`（不带 Pad）下整数除截断同样存在，但本 pattern 的修复建议（改用 DataCopyPad）需评估硬件/PIPE 支持；若不支持 Pad，应采用"主体 burst + tail per-row burst"两段策略。
- 与 Flash Attention / sparse / causal mask / GQA / TND 等 attention 类尾块错位 pattern 无关：那些 pattern 描述的是 workspace stride 计算或 KV tile 同步语义，与本 pattern 的「字节粒度对齐截断」机制不同，不应互相替代。

## 证据来源

- `history_tasks/rotate_quant/kernel/rotate_quant_vector.h`：曾出现 `validRows*sizeof(float)/32` 整数截断类写回风险。
- `history_tasks/quant_batch_matmul/kernel/dequant_scale.h`：真实 NPU 任务中将非对齐 GM 写回改为 `DataCopyPad + DataCopyExtParams`。
- 注：rotate_quant 是模拟链路证据；quant_batch_matmul 是真实 NPU 修复证据，因此本条升级为已采纳。
