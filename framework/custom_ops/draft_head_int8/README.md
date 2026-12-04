# Full-vocabulary INT8 Draft Head on Ascend 310P3

~~~bash
bash framework/custom_ops/draft_head_int8/run.sh --from-run prefill-four-Rvoa5Q
~~~

This experiment changes the proposal Head of the two Draft OMs. It preserves the FP16 input embedding, normalization, ten published KV buffers, full vocabulary, proposal-count mask, greedy Target Verify and the four shared-weight Target Prefill bodies. Use `--resume draft-head-int8-RUN` to reuse completed stages. The default frozen C16 and C64 input/output snapshots are from `draft-call-gap-6BOG6h`; their Draft hashes must match the generation plan.

Symmetric INT8 codes use one FP16 scale per vocabulary row, computed from the deployed FP16 table. The 310P3 WeightQuantBatchMatmulV2 tiler caps N at 65,535. W8A16 partitions the same vocabulary into four contiguous 62,080-column projections and supplies locked NZ Const descriptors with logical [N,K] and physical [K/32,N/16,16,32]. W8A8 first calibrates the measured Target DynamicQuant and native MatMul on a known payload. One-hot outputs reveal the INT8 lanes and K32 strides for each candidate vocabulary panel, including short final panels. Every witnessed column is checked before repacking. An independent route reuses the measured M16 TargetGateUpPanel operator with 14 pairs of B1 banks, sharing one DynamicQuant across them. The final bank crops padding in token-ID order. Both W8A8 paths express the same per-channel scales using a range-safe power-of-two scalar dequant and per-column compensation. The numerical-only FP16 dequantized table is kept separate from compressed-device timing.

A diagnostic pair of OMs also exports the exact FP16 tensor consumed by the original vocabulary matmul. One traced generation per archived prompt collects every real proposal block. The run checks proposal IDs and boundaries against the trace. Fixed-hidden tests cover one-hot probes across K32 and N16 boundaries, sampled-column reference logits, all offered Top-1 IDs, the earliest changed proposal, and how often it interrupts an accepted prefix. Each ids-only head is measured with a colocated FP16 control in rotating order across the real corpus. Three timed passes follow warmup. Copies, output checks and poison are outside Execute+Sync. Separate msprof captures record device task times.

Each validated physical INT8 path is rebuilt in both full Draft gears. The runner checks the 26 original body executables, complete frozen KV outputs, unused proposal slots, and agreement with the standalone quantized Head on the same hidden rows. Independent full-generation runs use precisely the archived 20 mixed prompts, nine resident OMs, K15, one warmup, three measurements and the same runner as the four-gear baseline. The report includes a freshly measured FP16 control, comparisons to the archived run, throughput, request P95, emitted tokens, rounds, accepted/proposed counts, output and trace differences. Device reports, hidden data and weights stay in the server run directory.

## FP16 reranking of eight W8A8 candidates

~~~bash
bash framework/custom_ops/draft_head_int8/rerank.sh --from-run draft-head-int8-7srtOf
~~~

The device takes the best eight 256-token groups by their maximum and then the best eight tokens within those groups. Equal quantized scores prefer the lower vocabulary ID. The full Draft graphs gather the original FP16 rows from their bound input embedding. Two rescore paths use either a small FP16 MatMul or FP32 products and reduction with a final FP16 cast. A tie in the rounded scores selects the lowest absolute ID.

The experiment measures each compiled Head against both existing controls on the archived 646 hidden blocks. It selects by exact offered blocks, exact IDs and then paired median time. Both integrated gears must pass the frozen KV and masked-ID checks. The same 20 mixed prompts run on fresh FP16, corrected and raw W8A8 plans. The report records exact tokens, stops, proposal/Verify traces, request P95, ready HBM and profiler task times. Use `--resume draft-head-top8-RUN` to continue from a previous attempt.

## Full-dataset FP16, Top-8 and Top-16 comparison

~~~bash
bash framework/custom_ops/draft_head_int8/full_dataset.sh --from-run draft-head-top8-LkPrpw
~~~

This run reads GSM8K, HumanEval, MATH-500, MBPP and MT-Bench from `/home/w00949577/dataset`. It verifies the tokenizer against the 20 previously measured prompts and freezes all 2,563 input sequences once. Each Head generates independently up to 512 new tokens with K15, zero warmups and one measured request per question. The FP16 and Top-8 plans come directly from the measured vector run. Top-16 uses 128-token vocabulary groups so all tie-break indices are exactly representable. Its vector rescore uses the same FP16 embedding and rounding rule as Top-8.

The command rotates the three modes between shards on device 0. Each completed batch is checkpointed. `progress.json` records the current shard and number of compared questions. Continue with `--resume draft-head-datasets-RUN`. The final `result.json` gives per-file and pooled sequence/stop and full-trace matches, gains and losses going from eight to sixteen candidates, actual output-token throughput, request P95 and Draft/Verify timings. Full generated IDs and complete round traces are in the server-side case reports. `differences.json` indexes the differing questions and their first divergent positions.
