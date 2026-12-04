# Target MLP Down on Ascend 310P3

```bash
bash framework/custom_ops/target_down/run.sh --from-run prefill-four-Rvoa5Q
```

The control uses the four measured shared-weight Target Prefill OMs, the Gate/Up Verify OM, and both original FP16 vocabulary Heads on the five-layer W8A16 Draft. The experiment binds these artifacts by hash and checks the Draft Head operand type. It uses the registered operators through their public graph interfaces. The Down implementation is built from the source in this directory and the public CANN 9.0 Matmul API.

For M16, M64, M128, M256 and M512 the runner captures real layer-0 operands and the native FP16 result. Signed one-hot inputs identify the existing Down weight layout. Each eligible schedule uses the same weight FileConstant and scalar weight scale. Native row splitting preserves one DynamicQuant and pairs every INT8 slab with its original row scales. The GM schedule lets Cube stream K; the resident-panel schedules hold a full-K, 32- or 64-column B panel across multiple M tiles and optionally pretranspose A. Each Cube result retains the full INT32 accumulation before scalar dequantization to FP16 and FP16 row scaling. A separate graph candidate narrows the final FP16-by-FP16 product directly to FP16 before the original DynamicQuant.

Isolated candidates must match the entire native result on real, one-hot and dense stress inputs under two output poisons. Rotating device-0 comparisons measure Execute+Sync. Integrated candidates replace all 32 Down sites in the selected gear. The full-graph checks compare all outputs, modified and read-only inputs, and guards on archived full and tail snapshots. Selection requires faster medians in three interleaved rounds and an aggregate P95 at or below the control. An M512 split into two M256 projections also gets a full-graph comparison if the isolated correctness checks pass.

The original 20 mixed prompts run in control/candidate/control order, with K15, one warmup and three measured generations. Four additional length probes (96, 128, 224 and 256 input tokens) exercise the intermediate gears and have separate results. The report includes exact token/stop and proposal/Verify trace checks, a separate 897-token prefix-state comparison, resident memory and 32-layer device task times from separate msprof runs. Disk artifacts stay under the run directory. Continue a run with `--resume target-down-RUN`.
