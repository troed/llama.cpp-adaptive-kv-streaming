# DFlash2 + ngram + mmproj with compact rollback (2026-11-30)

Build `7e6e39740` (the merged `fuss` tip). GPU: RTX 5060 Ti, 16311 MiB. Route:
sandbox -> conduct 192.168.0.2:8100 -> bazinga "llama" -> build/bin/llama-server.

This is the run behind the README's recommended drafter column. Method mirrors
the README table: frozen corpus `benchmarks/data/online-articles-262144-words.txt`,
temperature 0, max_tokens 256, `parallel = 1`, ctx 200192, one cold request per
point with a unique nonce, then three warm repeats of the same request; the cold
point gives prefill and the warm median gives decode. Script:
`benchmarks/longctx-conduct-bench.py`.

## Configuration

```
spec-type = ngram-simple,draft-dflash
spec-draft-n-max = 4
spec-draft-p-min = 0.0
shared-device-memory-mib = 3584
recurrent-rollback = compact
mmproj = Qwen3.8-mmproj-BF16.gguf
cache-type-k = q5_1, cache-type-v = q5_1
```

Preset: `benchmarks/presets/dflash2-ngram.ini`. Target
`Qwen3.8-27B-ASCII-Condensed-IQ4_XS-3.84bpw.gguf`, sidecar
`Qwen3.8-27B-ASCII-Condensed-DFlash2-Q2_K_S-MIX.gguf`.

## Measured (warm-3 medians)

| context | prompt tokens | prefill tok/s | ms/step | tokens/step | decode tok/s | acceptance |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 40k | 38,286 | 842.0 | 57.03 | 2.06 | 36.06 | 0.270 |
| 80k | 76,905 | 694.0 | 62.07 | 2.39 | 38.39 | 0.354 |
| 120k | 116,470 | 588.6 | 68.36 | 1.97 | 28.69 | 0.244 |
| 160k | 155,878 | 510.9 | 76.08 | 2.13 | 27.93 | 0.286 |

Raw runs: `2026-11-30-longctx-dflash4-ngram-mmproj-compact-warm3.json`.

MTP5+ngram on the same day, same target and KV, arena 4096 and RAM rollback,
no mmproj: 30.81 / 25.99 / 22.04 / 16.06 tok/s at 40/80/120/160k
(`2026-11-30-longctx-mtp5-ngram.json`). DFlash2 is 1.17x to 1.74x ahead.

## Seven proposals are slower

Same config with `spec-draft-n-max = 7` (warm-1 points):

| context | prefill tok/s | ms/step | tokens/step | decode tok/s | acceptance |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 40k | 837.8 | 59.86 | 2.10 | 34.92 | 0.160 |
| 80k | 692.7 | 65.09 | 2.10 | 32.11 | 0.162 |
| 120k | 588.5 | 71.37 | 2.21 | 30.80 | 0.176 |
| 160k | 511.0 | 79.55 | 2.00 | 25.04 | 0.147 |

The ngram companion is clamped to `draft.n_max`, not to 7 regardless, so seven
proposals give the ngram drafter seven tokens of rope. Most are rejected: on one
fixed 36k prompt, n=7 accepted 2.10 tokens per step at 35.19 tok/s against 2.31
and 39.52 for n=4 (p_min 0.0 in both, compact rollback). The draft's own
acceptance dies after about two positions (0.70, 0.27, 0.10, 0.03, 0.01, 0.00).

## Why compact rollback matters at 160k

| mode (n=7 both) | recurrent state | decode KV pool | 160k ms/step | 160k decode |
| --- | ---: | ---: | ---: | ---: |
| vram (full state) | 1255 MiB | 2432 MiB | 127.8 | 15.83 |
| compact | 348 MiB | 3339 MiB | 79.55 | 25.04 |

The arena is 3584 MiB either way. With full-state rollback the stream reloads
from host almost every step at 160k, which is why the earlier DFlash2 preset
dropped from 67.6 to 105.3 ms per step. Compact removes that cliff. With n=4 the
same compact pool reaches 27.93 tok/s (warm-3 median) at 160k. It costs a little
at 40k on the fixed prompt (2.10 against 2.31 tokens per step for n=7, and 38.68
against 34.92 tok/s in the sweep), so the trade only pays above roughly 100k.

## Vision

A still-image request on this configuration returns HTTP 200: vision grant
968 MiB inside the arena, projector reload 626 ms, encode 163 ms, no KV
suspension (`borrowed_after=0`, `suspended_after=0`), decode 39.2 tok/s. The
projector does not consume the ~700 MiB of free device memory; that margin is
the load-time room for the sidecar (506 MiB) and its draft graph reserve.
