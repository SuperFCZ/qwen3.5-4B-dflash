# Long-prompt Target Prefill on Ascend 310P3

Run from the 310P3 checkout.

```bash
bash framework/custom_ops/target_prefill128/run.sh --from-run target-gate-up-e2e-VTFFTR
```

The candidate takes up to 128 input IDs per Target body call. The 184 native W8 projections and 32 Gate/Up pairs operate on 128 rows. The Gate/Up kernel uses verified N128 weight panels and its Cube dequantization path. Within a call, each recurrent and paged-attention layer processes the first 64 rows, then the valid rows of the second page using the updated state. Only the last valid row reaches the separate vocabulary Head.

The opt-in plan also includes the original M64 body. Prompts with at most 64 rows remaining use it. Draft consumes one 64-row feature page at a time. The device copy for the second page and the context-only Draft calls are included in request Prefill latency.

The guarded replay checks 128 real tokens and a 65-token tail at a nonzero position against two sequential M64 executions on identical input state. It compares both complete feature pages, the Head input, all published state tensors and the effects on input cache pages. The runner then measures the 12 long and 8 short archived prompts in separate processes, keeping only the required body weights resident in each batch. Both cohorts use K15, one warmup and three formal repetitions. The control comes from VTFFTR. Per-request statistics combine the measured requests from both cohorts and exclude model loading. Three separate msprof captures compare the same two full M64 pages with one M128 invocation.

Use `--resume target-prefill128-RUN` to reuse finished stages in a new output directory. If the wide package build or ATC command fails, the experiment also tries the 184 native M128 projections with the original M64 Gate/Up in each half. The report records the compiler error and the measured variant. `--split-gate` selects that diagnostic directly.
