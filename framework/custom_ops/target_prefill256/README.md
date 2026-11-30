# Four-page Target Prefill on 310P3

```bash
bash framework/custom_ops/target_prefill256/run.sh --from-run target-prefill128-2vVP6A
```

The physical Target projections take 256 rows. Four ordered 64-row transitions publish the recurrent and paged KV state. The Draft consumes the four feature pages in order. The full vocabulary Head runs at the last valid prompt row. Prompts and residual chunks requiring one, two or three pages use the existing M64 and M128 graphs.

The dedicated Gate/Up operator stages two M128 activation tiles in L1. Each B1 weight panel serves both Cube calls before release. The tiler tries 128 columns, then 64 if the first schedule does not fit. Both schedules use the same N128 weight file. The report identifies the variant measured. A second path uses two verified M128 Gate/Up operators if the new build, device execution or full-state comparison fails.

The device comparison reads the measured M128 K15 runs. It checks a four-page block, the 193-row boundary and a partial block sized like the archived long-prompt tail against sequential M128 executions. It compares the four feature outputs, final Head input, complete published states and reference-buffer writes. Long and short prompts are timed in separate processes as in the control, using one warmup and three measured generations per prompt. Independent msprof captures compare the same two M128 invocations with one M256. Use `--resume target-prefill256-RUN` to reuse completed stages.
