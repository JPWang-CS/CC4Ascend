# 已知环境因果规则库

探测与验证过程中遇到的失败，能对上下表的就**自动补救一次**；补救失败或对不上的，按 `probe_remote.classify_failure()` 的三类退法处理。

这类映射不该每次让人猜。规则可增量补充——未命中的失败会落到算子侧项目本地的 `unknown_failures.jsonl`，由 skill 维护者定期人工合入本文件。**算子侧不改这里。**

## 可自动补救（命中后重试一次）

| 错误特征 | 原因 | 补救 |
|---|---|---|
| `ImportError: libhccl.so: cannot open shared object file` | 没 source CANN 环境 | 先执行 `${ENV_SETUP}` 再重跑 |
| `libascendcl.so ... cannot open` | 同上 | 同上 |
| `Could not find a package configuration file provided by "ASC"` | cmake 找不到 CANN 包，同样是没 source | 同上 |
| `Permission denied` 且目标是 `.run` 包 | run 包没有执行权限 | `chmod +x` 后重试 |

## 停下报告（不是 agent 能修的）

| 错误特征 | 原因 | 说明 |
|---|---|---|
| `no such file: .../set_env.sh`、`ascend-toolkit not found` | CANN 环境缺失 | 需要人去装，agent 装不了 |
| `Cannot connect to the Docker daemon`、`No such container` | 容器不存在或未启动 | 同上 |
| `CMakeCache.txt directory does not match the source directory` | build 目录来自复制，缓存指向旧路径 | 清缓存是写操作且可能误删，**必须人确认**再动 |
| `error: 'X' was not declared in this scope` 等编译器诊断 | **算子侧代码自身的编译错误** | 不是配置问题，让他改自己的代码。**不要重试** |

最后一条特别重要。「编译失败」有两种截然不同的成因：我们的配置错（可以补救）和他的代码错（只能报告）。混为一谈会导致 agent 在别人的编译错误上反复重试，浪费机时还得不出结论。

## 判定顺序

`classify_failure()` 按固定顺序判，不可调换：

```
1. 先判"不是 agent 能修的"    → 停下报告
2. 再判已知因果               → 有补救就自修，没补救就报告
3. 最后判算子侧自身编译错误    → 停下报告
4. 都对不上                   → 问人，并记入 unknown_failures.jsonl
```

第 1 步必须最先——环境根本没装时，任何补救都是白费。

## 补救只做一次

命中已知因果自动补救**一次**。补救后仍失败就转为问人，附上两次的输出。

理由：能自动修的都是确定性问题，一次不成说明判断错了。反复重试只会把日志刷满，并让人以为 agent 在工作。

## 增量补充格式

新规则加进上面对应的表即可。同时更新 `scripts/probe_remote.py` 的 `DEFAULT_CAUSALITY`——两处要一致，文档给人看，代码给机器跑。

补充新规则时问自己两件事：

- **这个补救是幂等的吗？** 不幂等的（比如删缓存）不该进"可自动补救"表
- **误判的代价是什么？** 代价高的宁可归入"停下报告"

## 来源

初始规则来自两轮真实 debug 的踩坑记录。例如「直接 `python Test.py` 报 `ImportError: libhccl.so` 说明没 source CANN 环境」这条，在 FusedMatmul 那轮是写在交接文档里让人记的——现在它是规则库的一条，不用记了。
