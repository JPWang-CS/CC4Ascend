<!-- 生成物：由 scripts/apply_patches.py 从 vendor/ + patches/overlay/ 重建。
     直接改本文件会被下次重跑静默抹掉——build/ 每次都是 rmtree 后全量重建。
     要改就改 vendor/ 原文、patches/overlay/ 整文件替换，或 apply_patches.py 的变换规则。 -->
# TileLang Playbook

本文件是 TileLang 阶段的 L0 方法论和全局红线。它只回答“如何使用 TileLang 知识”和“什么不能做”，不承载具体 bug 知识正文。

具体 TileLang bug knowledge 的入口是 `knowledge/index/tilelang_index.md`；正文在 `knowledge/patterns/tilelang/*.md`。

## 使用协议

1. 仅在阶段一 TileLang 设计/静态校验，或用户显式要求 TileLang runtime 验证时读取本文件和 `knowledge/index/tilelang_index.md`。
2. AscendC debug 默认不读取 TileLang playbook/index/patterns，除非问题明确来自 TileLang 设计合同或转译输入。
3. 禁止启动时全文读取 `knowledge/patterns/tilelang/`。
4. 禁止读取 `knowledge/events/`；事件和报告只由 `cv-fusion-trace-curate-agent` 维护长期知识时使用。
5. 每次真实 TileLang 验证失败后，先按 `failure_class / subtype / signals` 查询 index，再读取匹配 pattern 正文。
6. 默认最多读取 3 条 TileLang pattern；证据不足时停止并记录“index 无充分匹配”，不要扫描目录找灵感。
7. 必须把读取、采用、拒绝或不适用的知识记录到 `${TASK_ROOT}/tilelang.jsonl` 的 `knowledge_usage` 字段。

## 阶段定位

当前 workflow 中，TileLang 阶段默认是静态设计校验，不追求 runtime 精度 PASS：

- `skipped_static_only`：默认路径，结构可信即可交给 AscendC。
- `SKIPPED/env_missing`：用户 opt-in runtime 验证，但环境缺失。
- `PASS`：用户 opt-in 且 runtime 验证跑通。

环境缺失、`python` 缺失、TileLang/CANN 工具链缺失不能沉淀为 kernel bug pattern。只有真实编译、运行或数值验证输出才能触发知识路由。

## Failure Redirect Guards

这些 guard 只用于防止走错路径，不是 bug pattern 索引：

| Signal | Route | Rule |
| --- | --- | --- |
| Python import、脚本解释器、TileLang 环境缺失 | `environment_or_static_only` | 标记 skipped/static-only；不读取 pattern，不改算子语义。 |
| TIR lowering、AST visitor、类型不匹配、DSL 语法限制 | `compile_build` | 查 `tilelang_index.md` 的 compile cluster。 |
| runtime/aicore exception、D-cache/UB 访问错误 | `runtime_error` | 查 runtime cluster；优先确认是否是输入 tensor/shape/地址约束问题。 |
| case-level numerical mismatch | `precision` | 先核 reference 语义和 case 构造，再查 precision cluster。 |
| 结构自检失败、不可转译、C/V stage 不清晰 | `design_contract` | 回到 tile-design 模板修结构，不把它伪装成 runtime bug。 |

## 设计纪律

- TileLang 阶段产出的是可转译的 C/V 设计合同：stage graph、split primitive、workspace intent、logical sync name 和 tile-level skeleton。
- 不得在 TileLang 里用 torch/aclnn/host fallback 代替 kernel 主计算。
- 不得为了 runtime 通过而改变 `${TEST_SCRIPT}`、`${MECHANISM_DOC}` §2 或 reference 数学语义。
- 禁止用标量逐元素 host/Python 写法绕过 TileLang block/tile 原语。
- 本 skill 的 TileLang active knowledge 只保留 CV design/debug 相关 pattern。不要把 FlashAttention / PageAttention / causal mask 模板套到普通 CV 算子；例如 rotate_quant、quant matmul、grouped matmul 默认走通用 C/V stage graph。

## Pattern 使用边界

- `design_reference` pattern 只用于理解结构，不作为 bug 根因直接采用。
- `design_contract` pattern 用于修正阶段一结构合同，不代表 runtime 精度已经验证通过。
- `compile_build` pattern 只处理 TileLang/TIR 语法、类型、lowering 限制，不进入数值修复。
- `runtime_error` pattern 只处理真实 runtime/aicore 错误，不处理环境缺失。
- `precision` pattern 必须能解释当前 case-level mismatch signal；不匹配时记录 rejected reason。

被人工撤回、环境模拟、静态链路测试或验证反证的策略不得沉淀为成功 pattern。
