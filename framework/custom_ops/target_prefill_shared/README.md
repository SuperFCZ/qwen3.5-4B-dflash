# Shared weights for M256 and M512 Target Prefill

Run from the 310P3 checkout on CANN 9.0.0.

~~~bash
bash framework/custom_ops/target_prefill_shared/run.sh --from-run target-prefill512-vpKx1Z
~~~

The control loads the two published Prefill body OMs with independent weights. Each trial uses one stream, the same huge-first serial workspace and separate, prebound normal-page I/O. Four fresh processes cover both policies and both load orders. Only the two Prefill bodies are resident. The memory report includes both memory counters separately, one consistent pool for the comparisons, first-gear warm residency, weight uploads, load, I/O, first use, both gears after alternating execution, unload and final release.

The first candidate recompiles the original AIRs with per-file external weights. Unique payloads get collision-free basenames. The loader allocates each unique byte string once, uploads it before its first use, and registers its device address with each model configuration. ATC may fold some constants or retain private copies. If the external artifacts cover less than 95% of the original common payload bytes, loading/validation fails, or the measured marginal or total memory saving is below 90% of the common bound bytes, the second candidate exposes the FileConstants as immutable Data inputs. Their datasets borrow the same uploaded addresses. These thresholds choose or qualify the implementation. The report preserves measured byte counts, both model identities, inputs, timings and any earlier failure.

The runner checks every complete output and every post-call input against the original snapshot for each call. It restores inputs and poisons outputs before each Execute+Sync. Input restoration, output readback, poison and guard checks are outside the timer. Full and tail cases use previous positions 0 and 512. Measurements alternate the M256 left and right snapshots with the M512 full snapshot for three warmup cycles followed by twenty measured cycles (40 samples per gear and load order). Nearest-rank P95 from past isolated guarded calls is shown separately from the same-process alternating independent-weight control. After unloading the first gear, all survivor snapshots are rechecked, then shared weight bytes are compared with the original payloads before release.

Use `--resume prefill-weights-RUN` to reuse matching completed stages in a fresh run directory.
