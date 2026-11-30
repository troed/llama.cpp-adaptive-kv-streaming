# Long-context MTP5+ngram vs DFlash2+ngram (2026-11-30)

Build `dc5655615` plus the DFlash family draft clamp (see the last section).
GPU: RTX 5060 Ti, 16311 MiB. Route: sandbox -> conduct 192.168.0.2:8100 ->
bazinga "llama" -> build/bin/llama-server. Both columns measured on the same
build, back to back, no code change in between.

Method (mirrors the README table): frozen corpus
`benchmarks/data/online-articles-262144-words.txt`, temperature 0, max_tokens
256, `parallel = 1`, ctx 200192. One cold request per point with a unique nonce
(prefix cache misses) gives prefill plus the first decode sample; three warm
repeats of the identical request give a cache-hit decode median. Script:
`benchmarks/longctx-conduct-bench.py`; presets in `benchmarks/presets/`.

## DFlash2 + ngram (arena 3728, q5_1/q5_1, vram rollback) - measured

| context | prompt tokens | prefill tok/s | ms/step | tokens/step | decode tok/s | acceptance |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 40k | 38,312 | 878.0 | 54.59 | 2.23 | 40.62 | 0.309 |
| 80k | 76,949 | 719.4 | 60.35 | 2.35 | 38.76 | 0.342 |
| 120k | 116,536 | 606.4 | 67.64 | 2.10 | 30.90 | 0.278 |
| 160k | 155,947 | 523.5 | 105.31 | 2.13 | 20.18 | 0.283 |

Settings that matter (preset `benchmarks/presets/dflash2-ngram.ini`):
`spec-type = ngram-simple,draft-dflash` against the DFlash2 Q2_K sidecar,
`spec-draft-n-max 4` (verify width 5), `spec-draft-p-min 0.0`,
`recurrent-rollback = vram`, `shared-device-memory-mib 3728`, no mmproj. The
ngram companion is capped to 7 tokens for every DFlash-family head, so a verify
batch stays on the 8-row streamed span path. p_min 0.0 beats 0.8 on this prompt:
more drafts are attempted, acceptance falls to about 0.3, but tokens per step and
decode rate are higher (at 40k, about 2.2 tokens/step and 40 tok/s, against 1.75
and 32 with p_min 0.8).

## MTP5 + ngram (arena 4096, q5_1/q5_1, ram rollback) - measured

| context | prompt tokens | prefill tok/s | ms/step | tokens/step | decode tok/s | acceptance |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 40k | 37,981 | 833.3 | 57.47 | 1.78 | 30.81 | 0.691 |
| 80k | 76,432 | 679.2 | 70.09 | 1.83 | 25.99 | 0.699 |
| 120k | 115,570 | 568.4 | 79.78 | 1.77 | 22.04 | 0.925 |
| 160k | 154,912 | 489.7 | 113.44 | 1.83 | 16.06 | 0.483 |

Preset `benchmarks/presets/mtp5-ngram.ini` unchanged: `spec-type
ngram-simple,draft-mtp`, `spec-draft-n-max 5`, `spec-draft-p-min 0.8`.

## Same build, side by side

| context | prefill DFlash2 / MTP5 | decode DFlash2 / MTP5 | ratio |
| ---: | ---: | ---: | ---: |
| 40k | 878.0 / 833.3 | 40.62 / 30.81 | 1.32x |
| 80k | 719.4 / 679.2 | 38.76 / 25.99 | 1.49x |
| 120k | 606.4 / 568.4 | 30.90 / 22.04 | 1.40x |
| 160k | 523.5 / 489.7 | 20.18 / 16.06 | 1.26x |

- Decode: DFlash2 wins at every depth, 1.26-1.49x on this prompt, carrying
  2.1-2.35 tokens per step against 1.77-1.83. Its acceptance is lower
  (0.28-0.34) only because p_min 0 attempts more drafts; tokens per step is the
  comparable number.
- Prefill: DFlash2 is 5-7% faster at every depth. Both columns run the same
  target file and the same kernel path; that path does not run the drafter, and
  the gap was not isolated further.
- Depth: both step costs jump at 160k (DFlash2 67.6 -> 105.3 ms, MTP5
  79.8 -> 113.4 ms) as the streamed KV starts to spill and reload. DFlash2 is
  still ahead, but its margin narrows where the reload dominates.

Raw runs: `benchmarks/results/2026-11-30-longctx-dflash2-ngram.json` and
`benchmarks/results/2026-11-30-longctx-mtp5-ngram.json`. Five consecutive 40k
probes before the sweep all passed with no server error
(prefill 877-882, decode 40.0-42.8, 2.21-2.35 tokens/step). The DFlash2 suite
is green: 25 tests, 1576 assertions, 0 failures.

## The DFlash2 long-context failure that is now fixed

Before this measurement the DFlash2+ngram preset failed intermittently at 40k+:
`decode: Compute error` and HTTP 500, and with one defensive change in place a
`GGML_ASSERT(n_outputs_max <= cparams.n_outputs_max)` abort.

Cause: `common_speculative_is_dflash()` matched only `DRAFT_DFLASH`, but a
DFlash2 sidecar creates a `DRAFT_DFLASH2` impl. The ngram companion (size_m 48)
was therefore not clamped to `COMMON_SPECULATIVE_DFLASH_NGRAM_MAX` (7): when
the ngram found a long match, up to 48 draft tokens were proposed, and the
verify batch (49 outputs) exceeded the target's `n_outputs_max` (8 = 1 + 7) and
the 8-row verify width. Fix: the family predicate now covers
DFlash2/DSpark/Lilicorr for the draft clamp and for `common_speculative_rebind`
(the four heads share one driver). The earlier failure was misread as a replay
of the KV reload: its position range was contiguous, but it was the ngram draft.

## Not done

- DFlash2 arena fit with compact rollback: the 3728 MiB arena is the preset
  value; the largest arena that still fits the card with DFlash2 was not
  re-measured.
- 200k and beyond for DFlash2. The preset context is 200192 tokens; the sweep
  stops at 160k like the README table.
