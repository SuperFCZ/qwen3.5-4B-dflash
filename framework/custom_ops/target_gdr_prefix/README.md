# Target 的 GDR 状态接口

当前组合方案使用带 `effective_length` 的 Chunk Gated Delta Rule。Prefill 按有效输入行数更新状态；Verify 从本轮起始的 FP32 递归状态出发，按 `accepted_count + 1` 行提交下一轮使用的状态。

完整模型的构建与设备验收见[310P3 构建说明](https://github.com/SuperFCZ/qwen3.5-4B-dflash/blob/2e8ea18bb5d29c173a34068ce4c4379e3f72cfa6/framework/custom_ops/ascend310p3/README.md)。前端与 OPP 的接口检查见 [GDR 接口说明](../draft_ac/GDR_INTERFACE.md)。
