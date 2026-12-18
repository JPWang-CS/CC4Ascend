<!-- 生成物：由 scripts/apply_patches.py 从 vendor/ + patches/overlay/ 重建。
     直接改本文件会被下次重跑静默抹掉——build/ 每次都是 rmtree 后全量重建。
     要改就改 vendor/ 原文、patches/overlay/ 整文件替换，或 apply_patches.py 的变换规则。 -->
# AC-051：direct custom kernel 的 POD tiling 读取合同

- 状态：候选
- 命中次数：1
- 有效修复次数：1
- 误用次数：0
- 适用阶段：AscendC compile/build debug

## 适用场景

Host 以 direct custom launch 把少量、固定大小、仅含标量控制字段的 POD tiling payload 放入 GM；kernel 使用低阶 direct-MMAD include 链，没有注册 Host tiling，也没有提供样例中的 `CopyTiling` helper。

## 典型现象

- AIC/AIV 编译同时报告 `use of undeclared identifier CopyTiling`。
- 去掉 `AscendC::` 命名空间后错误签名不变。
- `GET_TILING_DATA` 依赖的注册式 Host tiling 合同与 direct custom launcher 不匹配。

## 可复用判定链

1. 先确认 launcher 传入的是自定义 POD tiling GM 地址，而不是已注册 Host tiling；两者不能仅凭函数名互换。
2. 若当前 include 链没有定义 `CopyTiling`，不要假设它属于全局或 `AscendC` 命名空间；编译器对未声明符号的反证优先。
3. 仅对固定大小、对齐且只含标量元数据的 POD，实现局部 GM→栈复制 helper；复制宽度和循环上界必须由 payload 大小推导，不能把 scalar `GetValue` 扩展到 tensor hot path。
4. 修改后执行 clean build；编译合同闭合与数值正确性分别验收，不能把“成功编译”写成精度 PASS。

## 验证边界

- 已注册 Host tiling 的算子继续使用其正式 tiling API，不适用本 pattern。
- 动态长度、含指针、非 trivially-copyable 或未确认对齐的 payload 不适用。
- helper 只解决 tiling 元数据可见性与编译合同，不解释独立的 Cube/Vector 数值错误。

## 证据来源

- `gemm_scaling_hardtanh_gelu_custom`（2026-07-21，Ascend910B3/CANN 9.0）：去除错误命名空间后 `CopyTiling` 在 AIC/AIV 仍未声明；按已验收 direct-kernel history 实现固定 96-byte POD 的局部 GM→栈复制后 clean build 完成，basic 2/2 PASS。该 helper 保留在最终 source-hash `aad8b019bd6a91c53aac9126a6a1635b0d979ff037d37ba5c4dc0d603e00cab2` 中，最终 all 22/22 PASS；后续 b16 layout 修复是独立精度问题。
