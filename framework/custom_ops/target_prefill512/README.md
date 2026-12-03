# Eight-page Target Prefill on Ascend 310P3

```bash
bash framework/custom_ops/target_prefill512/run.sh --from-run target-prefill256-PBft9F
```

The candidate runs 184 native projections on 512 rows and keeps all eight 64-row cache transitions ordered. The streamed Gate/Up operator packs four contiguous M128 activation slabs, holds one slab and a group of B panels in L1, and visits all 512 rows before releasing those weights. Alternate panel groups traverse the slabs in reverse order so the boundary slab stays resident. The smaller 256-, 128- and 64-row OMs serve residual pages. The report identifies the Gate/Up implementation selected for formal generation.

A full 512-row block, a 449-row tail and the long prompt’s actual tail are compared against two consecutive M256 executions on the same starting state. The full block also gets three warmups and ten unprofiled Execute+Sync samples per OM. Buffer restoration, poisoning and checks are outside that timer. If the full-state checks fail, the kernel is unavailable, or the guarded replay saves less than the budget for a 1% whole-suite throughput improvement, the experiment can compare a second M512 graph using two M256 Gate/Up operators. When both are exact, that screening comparison uses the time relative to each variant’s M256 reference.

The formal control comes from PBft9F. The candidate uses the same 12 long and 8 short prompts, K15, one warmup and three formal generations per prompt. Device feature transfers and Draft updates are included in request Prefill latency. Independent msprof captures compare the same two M256 bodies with one M512 body. The server writes all artifacts under the new run directory. `--resume target-prefill512-RUN` reuses completed stages.
