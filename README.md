# Qwen3.5-4B DFlash

本分支用于 Ascend 310P3 / CANN 9.0.0。五层 Draft 使用 W8A8 词表投影，Top‑16 复排共享已有的 FP16 embedding。Target 的 M64/M128/M256/M512 Prefill 共用权重，M128 和 M512 使用优化后的 Down。C++ runner 按剩余输入长度选档，使用 K15 Chunk Verify。

在已有模型资产的服务器上运行下面的命令。验收只加载组合版的九张 OM，用固定指纹核对 20 道题的输出、停止原因和逐轮轨迹。

```bash
bash framework/custom_ops/ascend310p3/verify.sh "$DFLASH_RUN_ROOT/runs/draft-head-down-aGuoSJ"
```

追加 `--rebuild` 可从源码重建 C16/C64 Draft 和 M128/M512 Target Prefill，再执行相同的验收。依赖和输出说明见 [310P3 构建与验证](framework/custom_ops/ascend310p3/README.md)。
第三方来源与许可见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
