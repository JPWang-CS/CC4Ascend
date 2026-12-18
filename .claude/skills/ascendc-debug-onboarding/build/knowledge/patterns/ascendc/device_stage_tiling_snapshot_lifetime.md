<!-- 生成物：由 scripts/apply_patches.py 从 vendor/ + patches/overlay/ 重建。
     直接改本文件会被下次重跑静默抹掉——build/ 每次都是 rmtree 后全量重建。
     要改就改 vendor/ 原文、patches/overlay/ 整文件替换，或 apply_patches.py 的变换规则。 -->
# AC-048：Device stage 的 tiling snapshot 生命周期与字段别名

- 状态：候选
- 命中次数：1
- 有效修复次数：1
- 误用次数：0
- 适用阶段：AscendC 精度调试

## 适用场景

- 一个 MIX/Cube/Vector kernel 在入口构造小型 tiling struct，再把它传给多个长期存活的 stage 对象。
- stage 保存的是 caller-local struct 指针或引用，而不是自己的值快照。
- 输出稳定地只覆盖完整 extent 的某个小前缀；前缀大小恰好等于另一个 tiling 字段，如 tileCount、active core count 或 lane count。
- 大幅修改 Vector API、TBuf 容量、GM tiling 载入或 Cube 算法后，最终签名仍精确不变。

## 容易出错的假设

把 host/C++ 常规生命周期直觉直接套到 device 编译后的跨 stage 方法边界，认为保存 caller-local aggregate 的地址后，所有后续字段读取都必然保持原值。稳定的小 extent 又容易被误判为 Vector repeat、UB overlap、raw tiling 读取或 core-role 映射问题。

## 证据化定位

1. 先排除 role 映射：记录物理 AIC/AIV identity，确认 owner/lane 公式。
2. 同时探测调用点传入的 expected extent、stage 入口实际 extent，以及 tiling struct 中相邻字段。
3. 若 stage extent 与另一个字段逐值一致，记录完整别名映射，例如 logical H 读成 active-core count；不要继续随机修改数学/API 路径。
4. 将 stage 成员改为 by-value tiling snapshot，或在 stage 初始化时显式复制全部必需标量；不要继续保存 caller-local aggregate 地址。
5. 清理探针后，以同一 source hash 先跑 basic，再跑 authoritative all。

## 准入证据

- 失败现象：要求 64 元素时，BF16/FP16 stage 实际 extent 稳定塌缩为 16/8，输出 100% mismatch。
- 反证：官方 `GetBlockIdx` 与 DumpHead 排除了 AIV role 映射；显式 Vector repeat、固定 TBuf、raw tiling 绕过等修改均不改变签名。
- 有效策略：Kernel/CubeStage/VectorStage 从持久 pointer 改为 by-value snapshot。
- 验证结果：basic 2/2 PASS；后续同源 authoritative 22/22 PASS。

## 反例和边界

- 如果 extent 随运行随机变化，先查未初始化内存、越界和同步，不优先套用本 pattern。
- 如果 stage 直接按值接收所有标量，或 caller 对象生命周期明确覆盖整个 kernel，需先寻找其他证据。
- 不得通过固定某个 case 的 extent、修改 reference、放宽精度或 host fallback 规避问题。

## 证据来源

- `matmul_sigmoid_sum_custom`（2026-07-18）：stored tiling pointer 的字段读取别名到后续 struct words，形成 BF16 16 / FP16 8 的稳定范围塌缩；改为 by-value snapshot 后 basic 与最终 22-case all 均 PASS。
