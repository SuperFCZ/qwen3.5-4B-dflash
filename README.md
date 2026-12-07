# Qwen3.5-4B DFlash

本分支保存 Ascend 310P3 / CANN 9.0.0 的组合方案：五层 Draft 使用 W8A8 词表投影与 Top‑16 FP16 复排，Target 的四档 Prefill 共用权重，M128/M512 使用优化后的 Down。C++ runner 按剩余输入长度选择档位，使用 K15 Chunk Verify。

在已有模型资产的服务器上运行 `bash framework/custom_ops/ascend310p3/verify.sh "$DFLASH_RUN_ROOT/runs/draft-head-down-aGuoSJ"`。追加 `--rebuild` 可从本分支的算子和组图源码重新编译两档 Draft 与两档 Target，再执行同样的 20 题验收。详见 [310P3 构建与验证](framework/custom_ops/ascend310p3/README.md)。

Ascend310P 投机解码：OM 使用 W8A8 Target，Draft 可选 FP16、W4A16、W8A16；
支持 GDR Chunk 与 MTP 验证。所有 Draft 共用导出、编译、测试入口和 C++ runner。

| 文档 | 内容 |
|---|---|
| [整体架构](docs/ARCHITECTURE.md) | 模型、Draft 数据流、验证与状态、OM 划分 |
| [配置、使用与测试](docs/USAGE.md) | 环境配置、统一 AIR/OM 命令、测试参数、profiling |
| [测试结果](docs/RESULTS.md) | 原版基线、20 条逐题及数据集结果、阶段与单次 OM 时延 |
| [未来优化](docs/OPTIMIZATION.md) | W8 Draft ≤13.33 ms 目标、自定义算子接口、实现与收益预算 |

所有模型权重、构建、日志和测试产物放在源码外的 `AI_RUN_DIR` 中。
第三方来源与许可见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
