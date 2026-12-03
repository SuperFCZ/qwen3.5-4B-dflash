# Shared weights for M256 and M512 Target Prefill

Run from the 310P3 checkout on CANN 9.0.0.

~~~bash
bash framework/custom_ops/target_prefill_shared/run.sh --from-run target-prefill512-vpKx1Z
~~~

The control loads the two published Prefill body OMs with independent weights. Each trial uses one stream, the same huge-first serial workspace and separate, prebound normal-page I/O. Four fresh processes cover both policies and both load orders. Only the two Prefill bodies are resident. The memory report includes both memory counters separately, one consistent pool for the comparisons, first-gear warm residency, weight uploads, load, I/O, first use, both gears after alternating execution, unload and final release.

The first candidate recompiles the original AIRs with per-file external weights. Unique payloads get collision-free basenames. The loader allocates each unique byte string once, uploads it before its first use, and registers its device address with each model configuration. ATC may fold some constants or retain private copies. If the external artifacts cover less than 95% of the original common payload bytes, loading/validation fails, or the measured marginal or total memory saving is below 90% of the common bound bytes, the second candidate exposes the FileConstants as immutable Data inputs. Their datasets borrow the same uploaded addresses. These thresholds choose or qualify the implementation. The report preserves measured byte counts, both model identities, inputs, timings and any earlier failure.

The runner checks every complete output and every post-call input against the original snapshot for each call. It restores inputs and poisons outputs before each Execute+Sync. Input restoration, output readback, poison and guard checks are outside the timer. Full and tail cases use previous positions 0 and 512. Measurements alternate the M256 left and right snapshots with the M512 full snapshot for three warmup cycles followed by twenty measured cycles (40 samples per gear and load order). Nearest-rank P95 from past isolated guarded calls is shown separately from the same-process alternating independent-weight control. After unloading the first gear, all survivor snapshots are rechecked, then shared weight bytes are compared with the original payloads before release.

Use `--resume prefill-weights-RUN` to reuse matching completed stages in a fresh run directory.

## Four resident gears in full generation

~~~bash
bash framework/custom_ops/target_prefill_shared/four.sh --from-run prefill-weights-ONMMLh
~~~

The candidate keeps M64, M128, M256 and M512 Prefill bodies in the full receiver alongside the two proposal OMs, the Draft context OM, the separate vocabulary Head and Verify. M64 uses the previously tested N128 Gate/Up packing and the same 32 weight payloads as the wider graphs. Only M64 and M128 are recompiled. Their full and tail outputs and modified reference inputs are checked against the original two-page experiment. Each plan records the external basename, immutable file, byte length and hash. The loader verifies each newly uploaded tensor while copying it, deduplicates by content, and releases the weight arenas after the borrowing models unload.

Both timing runs interleave exactly the same 8 short and 12 long prompts in one process per run. K15, a 128-token output limit, one warmup and three measurements per prompt match the archived protocol. The on-demand control uses the same compiled OMs and bindings and loads the gears needed for this batch. The four-resident run pins every Prefill gear. Dispatch chooses the largest resident gear that has at least one valid token on its last 64-row page. The report includes actual formal call counts, three-way comparisons with the archived separate cohorts, generated tokens, stop reasons and complete proposal/Verify traces.

HBM usage is sampled before loading, after weight uploads, after model loads and I/O, and after the timed requests. Full-stack figures are observed differences from the pre-model free-memory reading. Per-gear load increments include any cross-graph buffers first allocated at that point. The sampled high-water mark uses post-load and post-request observations. A separate 897-token prefix of an existing prompt runs after formal timing. It exercises all four resident gears, compares the anchor, 64 Target states, ten Draft buffers, the final feature page and the Head input with the on-demand control. Raw results remain under the server run directory. Use `--resume prefill-four-RUN` to reuse completed stages.
