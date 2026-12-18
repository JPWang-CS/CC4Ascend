<!-- 生成物：由 scripts/apply_patches.py 从 vendor/ + patches/overlay/ 重建。
     直接改本文件会被下次重跑静默抹掉——build/ 每次都是 rmtree 后全量重建。
     要改就改 vendor/ 原文、patches/overlay/ 整文件替换，或 apply_patches.py 的变换规则。 -->
# AC-038：FetchEventID 放在内层循环导致 event id 复用或状态残留

- 状态：候选
- 命中次数：0
- 有效修复次数：0
- 误用次数：0
- 适用阶段：AscendC timeout / hang 调试

## 适用场景

kernel 中大量使用核内 `SetFlag/WaitFlag`、`FetchEventID`、`AllocEventID`，并且 event id 在 K loop、tile loop、row loop 等内层循环中反复获取或复用。

## 典型现象

- timeout、507014、长时间无输出。
- 某些 shape 或 loop 次数变大后才 hang，小 shape 通过。
- 静态看 Set/Wait 数量大致平衡，但运行仍卡住。
- 改动 unrelated 数学代码后 hang 位置变化，实际是 event 状态污染。

## 根因

核内 event 是状态机：`UNSET -> SET -> WAIT consumes -> UNSET`。`SetFlag` 与 `WaitFlag` 的 HardEvent 类型和 event id 必须完全一致，并且函数 entry/exit 状态应闭合。

`FetchEventID` 的可用池很小。若在长 inner loop 中每轮 Fetch，或同一 event id 在未消费干净时被赋予新语义，可能出现：

- WAIT on UNSET。
- SET 未被 WAIT 消费，后续轮次误通过。
- HardEvent 类型不一致，两个看似同 id 的 flag 实际不是同一个同步对象。
- 函数返回时事件状态残留，影响下一个 task 或下一个算子。

## 修复清单

1. 建 event table：event id、HardEvent 类型、分配位置、每个函数内 Set/Wait 顺序、entry/exit 状态。
2. 避免在长内层循环中持续 FetchEventID；能固定分配就固定分配，能把同步移出循环就移出。
3. 同一个 event id 不要跨不同业务语义复用；必须复用时确保上一语义已 WAIT 消费。
4. `SetFlag<HardEvent::A_B>(id)` 与 `WaitFlag<HardEvent::A_B>(id)` 模板参数必须完全一致。
5. 每个 early return、tail 分支、inactive core 分支都要维护相同状态闭合。

## 不适用场景

- 使用 CrossCoreSetFlag/CrossCoreWaitFlag 的 AIC/AIV collective hang，优先读 crosscore cluster。
- 命令能返回且只是精度 mismatch，优先进入 precision pipeline stale-read。

## 证据来源

- `ascendc-sync-incore-debug/SKILL.md`
- `ascendc-sync-incore-tracker/SKILL.md`
- `ascendc-api/references/common-pitfalls.md`
