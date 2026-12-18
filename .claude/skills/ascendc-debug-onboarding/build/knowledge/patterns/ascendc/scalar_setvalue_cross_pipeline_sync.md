<!-- 生成物：由 scripts/apply_patches.py 从 vendor/ + patches/overlay/ 重建。
     直接改本文件会被下次重跑静默抹掉——build/ 每次都是 rmtree 后全量重建。
     要改就改 vendor/ 原文、patches/overlay/ 整文件替换，或 apply_patches.py 的变换规则。 -->
# AC-037：Scalar SetValue/GetValue 参与流水交接时缺少 S_* / MTE2_S 同步

- 状态：候选
- 命中次数：0
- 有效修复次数：0
- 误用次数：0
- 适用阶段：AscendC 精度 / 运行时调试

## 适用场景

kernel 中使用 scalar `SetValue` / `GetValue` 写读 LocalTensor 或 GlobalTensor，并且这些值随后被 MTE3 写回、Vector 消费，或在 MTE2 搬入后由 scalar 读取。

典型场景：

- small scale / bias / flag / reduction scalar 先由 scalar 写 UB，再参与 Vector epilogue。
- scalar 写 UB 后直接 CopyOut 到 GM。
- GM->UB 后用 scalar `GetValue` 读取某个参数或统计值。

## 典型现象

- 偶发 stale data、慢一拍、首轮失败第二轮通过。
- 构造输入或小 shape 通过，随机/general case 出现少量错位。
- DumpTensor 显示 producer 端值正确，但 consumer 端读到旧值、0 或上一 task 残留。
- 加普通 `PipeBarrier` 后仍不稳定。

## 根因

Scalar pipe 与 MTE/Vector pipe 是不同执行序列。Scalar 写入 UB 或读取 MTE2 搬入数据时，需要对应 HardEvent 建立依赖，不能假设程序顺序自动保证可见性。

常见依赖：

| 数据路径 | 需要的同步 |
| --- | --- |
| Scalar 写 UB -> MTE3 写 GM | `HardEvent::S_MTE3` |
| Scalar 写 UB -> Vector 读取 | `HardEvent::S_V` |
| MTE2 搬入 UB -> Scalar 读取 | `HardEvent::MTE2_S` |

## 修复清单

1. 找出所有 scalar `SetValue/GetValue` 与后续 MTE/Vector/Scalar 消费关系。
2. 在 producer 完成后、consumer 之前插入匹配 HardEvent 的 `SetFlag/WaitFlag`。
3. 同一 event id 的 entry/exit 状态必须闭合，不要让函数返回时 flag 仍为 SET。
4. 若该值是主 handoff 数据，优先改为批量 `DataCopy/DataCopyPad` + 明确同步，避免大量 scalar GM 访问。
5. 修复后用最小失败 case + repeated run 验证确定性。

## 不适用场景

- 纯 Vector/MTE 数据路径没有 scalar 读写时，优先读 AC-028 或 AC-005。
- CrossCore collective hang 优先读 AC-016 / AC-019 / AC-024。

## 证据来源

- `ascendc-api/references/common-pitfalls.md`
- `ascendc-sync-incore-debug/SKILL.md`
