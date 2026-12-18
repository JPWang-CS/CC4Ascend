<!-- 生成物：由 scripts/apply_patches.py 从 vendor/ + patches/overlay/ 重建。
     直接改本文件会被下次重跑静默抹掉——build/ 每次都是 rmtree 后全量重建。
     要改就改 vendor/ 原文、patches/overlay/ 整文件替换，或 apply_patches.py 的变换规则。 -->
# AC-026：int8(<32B 行) GM→UB DataCopyPad 把每行补到 32B datablock 导致 bulk Cast 错位

- 状态：已采纳
- 命中次数：1
- 有效修复次数：1
- 误用次数：0
- 适用阶段：AscendC 转译 / 阶段三正确性

## 适用场景

用 `DataCopyPad` 把 **多行 int8（或任意 <32B 行宽）张量从 GM 读入 UB**，`blockCount = rows`、`blockLen = validCols * sizeof(int8) < 32B`，随后用**一次 bulk `Cast`** 按 `r*validCols` 连续步长读这块 UB。代表：`weight_quant` 反量化里读 weight[rowCount, validN] int8（validN=16 → blockLen=16B）。典型信号：

- **偶数行（r=0,2,4…）数值对、奇数行读到 0/垃圾**（或等价的“每隔一行丢一行”）。
- **均匀/常量值看起来对，列内随行变值才暴露**（与 AC-025 类似的“假 PASS”陷阱）。
- 行段定位：rows[0:16] 对、rows[16:32] 读 0。

## 根因

`DataCopyPad` 写 UB 时，**dst 的 `dstStride` 单位是 32B datablock**，且每个 block 占 **ceil(blockLen/32) 个 datablock**。当 `blockLen < 32B`（int8 validN=16 → 16B）时，`dstStride=0` 不是“紧密 16B 相邻”，而是**每行落在下一个 32B 边界**：行 r 在 UB 的 `r*32` 字节（= r*32 个 int8），前 16B 真值、后 16B 是 padding。

而 bulk `Cast(wHalf, wInt8, cnt)` 假定行距 `r*validN = r*16` 连续 → 偶数“计算行”命中真值、奇数“计算行”命中 padding。均匀权重时 padding 区恰好等于真值（或被均匀值掩盖），故只有列内变值才暴露。

这是 AC-008（“写回 32B 对齐截断”）的对偶面：AC-008 是**写回** sub-32B 行的字节截断；本条是**读入** sub-32B 行时 UB 目的端的 32B-datablock padding。

## 已验证修复（weight_quant，22/22 精度 PASS，真机）

**按 32B 对齐的真实行距做 per-row Cast 去 padding**，写入连续的 wHalf：

```cpp
int32_t int8Row = ((validN_ + 31) / 32) * 32;   // 每行在 UB 的真实步长(int8 elems)
for (int32_t r = 0; r < rowCount; ++r) {
    Cast(wHalf[r * validN_], wInt8[r * int8Row], RoundMode::CAST_NONE, validN_);
}
```

之后的 f32 cast / per-row Add·Mul / 写回都在**连续的 wHalf/wF32**（行距 validN）上做即可。
（写回 wDq 是 fp16，validN=16 → 32B，本身对齐，无此问题。）

## 诊断方法（可复用）
- **列内变值 + 行段定位**：常量权重测不出；用 `weight[k,n]=n` 或把非零只放在 rows[16:32] 看是否丢失。
- 与 AC-025（归约截断）症状相似（都“减半 / 隔行丢”），用 import `.so` + DumpTensor 分清是**反量化写 w_dq 错**（本条）还是**cube 读 w_dq 错**（AC-025）：均匀权重对、cube 侧 K-sweep 对而列内变值错 → 看反量化 UB padding。

## Guardrail
- 任何 `blockLen < 32B` 的 DataCopyPad 多行读入 UB，**不能假设行紧密相邻**；按 `ceil(blockLen/32)*32` 字节的行距访问，或 per-row 处理。
- 别用均匀/常量输入验收这类反量化；至少跑一组列内变值。

## 证据来源
- `history_tasks/weight_quant_batch_matmul_v2_antiquant`（2026-06-08）：阶段三 22/22 PASS。
- 关联：AC-008（写回 32B 对齐，本条是读入 UB padding 的对偶）、AC-025（同算子 cube 侧的归约截断，症状相似需区分）、AC-013（TBuf/UB 物理布局越界）。
