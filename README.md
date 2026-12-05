# troed's fork of Raymond's adaptive KV streaming

This is a fork of
[RaymondHuang210129/llama.cpp-adaptive-kv-streaming](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming). Their README follows. Note that for good performance when streaming KV cache your GPU needs to be on PCIe 5.0.

## Installation TL;DR if you have a 16GB CUDA card:

Download this [ASCII condensed version of ByteShape Qwen3.8-27B-IQ4_XS](https://huggingface.co/troed/Qwen3.8-27B-ASCII-Condensed)
and its matching [DFlash2 sidecar](https://huggingface.co/HermiHg/Qwen3.8-27B-DFlash2-Q2_K_S-MIX-GGUF).
Clone and compile this repo:

```
cmake -B build -DGGML_NATIVE=ON -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TESTS=OFF -DGGML_CUDA=ON \
  -DGGML_CUDA_FA_QUANTS=q5_1-q5_1
cmake --build build --config Release -j
```

> **Compile the kernels for the KV type you run.** Native KV-stream attention needs the
> K-V pair kernel plus a same-type kernel for each side, so a mixed pair alone
> (`q8_0-q4_0` without `q8_0-q8_0` and `q4_0-q4_0`) builds but makes long streaming
> requests fail at the prefill to decode transition. The recommended Q5_1 K / Q5_1 V
> needs only `q5_1-q5_1`; add the pair entries for any other cache type you intend to
> run. See [Required FlashAttention kernels](#required-flashattention-kernels).

Put this in your models-preset.ini:

```
[Qwen3.8-27B]
spec-type = ngram-simple,draft-dflash
spec-draft-sampling = probabilistic
spec-draft-n-max = 4
spec-draft-p-min = 0.0
device-draft = CUDA0
n-gpu-layers-draft = all
# Matching DFlash2 sidecar
md = Qwen3.8-27B-ASCII-Condensed-DFlash2-Q2_K_S-MIX.gguf
# If all 16GB are available to the model, else lower this value
kv-stream-arena-mib = 3584
recurrent-rollback = compact
# Any suitable template
chat-template-file = chat_template_qwen3.8.jinja
m = Qwen3.8-27B-ASCII-Condensed-IQ4_XS-3.84bpw.gguf
ctx-size = 200192
n-gpu-layers = 99
batch-size = 256
ubatch-size = 256
cache-type-k = q5_1
cache-type-v = q5_1
fit = off
parallel = 1
temp = 1.0
top-p = 0.95
top-k = 20
min-p = 0.0
presence-penalty = 0.0
repeat-penalty = 1.0
reasoning = on
reasoning-preserve = on
# Original GGUF-converted mmproj
mmproj = Qwen3.8-mmproj-BF16.gguf
load-mode = none
flash-attn = on
```

The 3584 MiB arena leaves room for the DFlash2 sidecar, which loads outside it.
`recurrent-rollback = compact` keeps the recurrent state small enough that the
decode KV pool stays resident at 160k. MTP5 + ngram needs `4096` and
`recurrent-rollback = ram` instead; see
[the comparison](#drafter-configurations-dflash2--ngram-recommended-and-mtp5--ngram).
The older `shared-device-memory-mib` spelling of the arena key is still accepted.

**The Q5_1 preset does not get direct page attention.** V3.2's direct page path is
compiled and qualified only for 256-wide heads with `q8_0-q8_0`, `q8_0-q4_0` or
`q4_0-q4_0` caches on Turing and newer, and it is selected only for three or more
query rows on a fragmented or multi-slot history. The recommended `q5_1` K/V
therefore stays on the native span path. A contiguous single-slot history would
keep that path anyway, so serial decoding is unaffected; what is missed is
multi-slot aggregate decode and cached continuations fragmented by earlier
parallel work, where upstream measures 1.6-2.9x aggregate decode for the
supported formats. Those formats instead cost arena space: `q8_0` K/V needs about
1.4x the KV bytes of `q5_1` and `q4_0` about 0.75x, so a fixed arena holds roughly
30 % fewer or 33 % more resident tokens. This build already compiles all three
page pairs, so comparing them is a preset plus arena fit, not a rebuild. See
[V3.2 direct page decode](#v32-direct-page-decode).

## What's different compared to Raymond's own repo

- DFlash2 + ngram is the recommended drafter: four DFlash2 proposals beside
  `ngram-simple`, compact recurrent rollback and the vision projector loaded. It
  decodes 1.17-1.74x the MTP5+ngram rate at 40k-160k on the same target and KV
  [see the comparison](#drafter-configurations-dflash2--ngram-recommended-and-mtp5--ngram).
  The installation TL;DR uses it.
- Synced to upstream llama.cpp: merged
  [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp)
  [`42f6a58fd`](https://github.com/ggml-org/llama.cpp/commit/42f6a58fd1bfd475d9f09ea3bf7ef671c059eaf2) (2026-11-22).
- Synced to Raymond's adaptive-KV fork, now on V3.2 ("Oceanus", multi-slot, direct
  page attention): merged
  [RaymondHuang210129/llama.cpp-adaptive-kv-streaming](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming)
  [`defeec14a`](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/commit/defeec14a32b22d58c961c4f4e0b41573c104048)
  (2026-12-04), including the V3.1 compact recurrent rollback.
- ngram speculators can run alongside attached MTP on a streamed context, serial
  and multi-slot alike:
  `--spec-type ngram-simple,draft-mtp` (any `ngram-*` type works) lets the ngram
  drafter propose the wide round and the MTP head the narrow one, sharing one
  target pool [^1]. A draft wider than the span tile runs as span-width row tiles,
  so it no longer reserves the whole-layer gather shape, and the vision projector
  loads with the combination too [^3]. With `--parallel 2` both slots draft and
  verify in the same batch: a decode step costs about 1.7x a single-slot step, so
  each request runs at 55-60 % of single-slot speed while the aggregate holds
  about one slot's throughput. Slots buy concurrency and isolation, not
  throughput.
- Attached MTP accepts more than three draft tokens: `--spec-draft-n-max` may be
  raised to 5, which together with a 0.7-0.8 cutoff raises TG tps [^2].
- DFlash2 also accepts an `ngram-*` drafter alongside it
  (`--spec-type ngram-simple,draft-dflash`). The attached ngram depth is capped to
  the 8-row streamed span path (7 tokens), so the pair stays on the span path
  instead of reserving the wider verify graph the DFlash2 serial arena cannot host
  [see the limits](#draft-length-limits). DFlash2-only and MTP+ngram remain
  available.

Previous fork of Raymond's v1 + ejectable MTP/DFlash2 and ngram-* is on [this branch](https://github.com/troed/llama.cpp-adaptive-kv-streaming/tree/feature/kv-stream-phase-arena-spec)
## Drafter configurations: DFlash2 + ngram (recommended), and MTP5 + ngram

DFlash2 + ngram is the recommended drafter. It runs the DFlash2 sidecar at four
proposals beside the ngram-simple drafter (`--spec-type ngram-simple,draft-dflash`,
`--spec-draft-n-max 4`, `--spec-draft-p-min 0.0`) with the vision projector
loaded. DFlash2 drafts from a bounded window rather than a full-history head
[^4]; the ngram drafter proposes from token history and is capped to the same
depth [see the limits](#draft-length-limits). The comparison column keeps the
attached MTP head at five proposals beside ngram-simple (`--spec-type
ngram-simple,draft-mtp`, `--spec-draft-n-max 5`, `--spec-draft-p-min 0.8`) [^3].

Both columns were measured on 2026-11-30 on an RTX 5060 Ti with CUDA graphs
enabled, temperature 0, one serial request, Q5_1 K / Q5_1 V and `ctx-size
200192`. DFlash2 uses `kv-stream-arena-mib 3584`, `recurrent-rollback =
compact` and the F16 `mmproj`; MTP5+ngram uses 4096, `ram` rollback and no
`mmproj`. Each row is the median of three warm runs over the frozen corpus, each
after a cold request with a unique nonce; the cold point gives prefill, and
acceptance is prompt-dependent.

Decode, tokens per second:

| Context | DFlash2 + ngram | MTP5 + ngram |
| --- | --- | --- |
| 40k | 36.06 | 30.81 |
| 80k | 38.39 | 25.99 |
| 120k | 28.69 | 22.04 |
| 160k | 27.93 | 16.06 |

Prefill, tokens per second - the depth does not reach this path:

| Context | DFlash2 + ngram | MTP5 + ngram |
| --- | --- | --- |
| 40k | 842.0 | 833.3 |
| 80k | 694.0 | 679.2 |
| 120k | 588.6 | 568.4 |
| 160k | 510.9 | 489.7 |

DFlash2 is ahead at every depth: 36.06 against 30.81 tok/s at 40k (1.17x), 38.39
against 25.99 at 80k (1.48x), 28.69 against 22.04 at 120k (1.30x) and 27.93
against 16.06 at 160k (1.74x). It carries 1.97-2.39 tokens per step against
1.77-1.83. Its acceptance reads lower (0.24-0.35) because `p-min 0.0` attempts
more drafts; tokens per step is the comparable number. Prefill favours DFlash2 by
1-4% at every depth on the same target file; that path does not run the drafter
and the gap was not isolated.

The extra 160k margin is the compact rollback. With full-state rollback the
recurrent state takes 1255 MiB of the arena and leaves 2432 MiB for the decode KV
pool, so the stream reloads from host on every step; that preset cost 105.3 ms
per step at 160k. Compact keeps the state at 348 MiB and the pool at 3339 MiB,
so the step cost only rises from 68.4 to 76.1 ms and the reload cliff that costs
MTP5+ngram about 40% of its step time does not appear. Raw runs, the
seven-proposal comparison and the image check:
`benchmarks/results/2026-11-30-longctx-dflash4-compact-mmproj.md`.

[^1]: The streamed verify width is derived from the configured speculators, one
plus the widest draft any of them can produce, and clamped to the context and
ubatch, so a wide ngram draft needs an ubatch at least that large (the load is
refused otherwise). A verify batch a span kernel covers runs from the stream
model's own tile workspace, so on the shared-arena path the decode phase keeps
its KV pool.

[^2]: `--spec-draft-p-min` is the draft's minimum sampling probability. The
MTP5+ngram row uses 0.8 and the DFlash2 row 0.0, which the installation TL;DR
also uses. A different value changes how often the draft continues, so it moves
acceptance and realized width, and the tables are not comparable across values.

[^3]: A wide ngram verify used to cost memory rather than drafting:
ngram-simple's default `--spec-ngram-simple-size-m 48` makes the streamed verify
width 49 (one plus the widest draft any configured speculator can produce), wider
than the span kernels cover. The decode phase then reserved the whole-layer gather
shape out of the GPU arena - an attention grant of about 318 MiB against about
4.6 MiB for the span-tile figure - which cost the decode-phase KV pool roughly
1 GiB and streamed more on every forward. A verify wider than the tile now runs
as consecutive span-width row tiles over the same KV span
(`src/llama-kv-stream-resident.cpp`), so the decode grant stays at the tile figure
whenever the stream can tile and the ngram column's KV pool matches MTP5's. The
same admission change lets the vision projector carry an `ngram-*` drafter
alongside `draft-mtp`; the vision arena previously accepted only plain
`draft-mtp`. DFlash2 image input is supported too, with or without its ngram
companion, through the same shared arena (see
[DFlash2 image support](docs/multimodal/dflash2-vision.md)).

[^4]: DFlash2 is a separate five-layer sidecar with a 2,048-token sliding window
that consumes target features and drafts a candidate block; it is not another
attached MTP head (see [DFlash2](DFLASH2_ADAPTIVE_KV_ROADMAP.md)). The measured
column is the recommended preset: `--spec-type ngram-simple,draft-dflash
--spec-draft-n-max 4 --spec-draft-p-min 0.0`, the ASCII-Condensed `Q2_K_S-MIX`
sidecar, `kv-stream-arena-mib 3584`, `recurrent-rollback = compact`,
`ctx-size 200192`, Q5_1 K / V and the F16 `mmproj`. Four proposals beat seven:
the ngram companion is clamped to the draft depth, so seven mostly adds rejected
continuations (2.10 against 2.31 tokens per step at 40k on one fixed prompt,
and lower decode at every depth). The MTP5+ngram column uses the same target and
KV, a 4096 MiB arena, `recurrent-rollback = ram` and `mmproj` disabled.

### Draft length limits

The widest draft any configured speculator can produce sets the streamed verify
width (one plus that number) and the per-batch output allowance, which the load
log prints as `n_outputs_max`. The width is clamped to the context and ubatch,
so a wide draft needs an ubatch at least that large.

| Configuration | Draft tokens | Verify rows |
| --- | ---: | ---: |
| MTP5, attached and streamed | 5 | 6 |
| MTP5 + ngram-simple | 48 | 49 |
| DFlash2 only, `--spec-draft-n-max 4` (recommended preset) | 4 | 5 |
| DFlash2 only, `--spec-draft-n-max 7` (maximum) | 7 | 8 |
| DFlash2 + ngram-simple, `--spec-draft-n-max 7` | 7 | 8 |
| DSpark or Lilicorr + ngram-simple | 7 | 8 |

ngram-simple defaults to `--spec-ngram-simple-size-m 48`, so beside attached MTP
it can propose 48 tokens. The 49 rows are the ngram drafter's, not MTP's: the
attached head alone contributes at most 5. That verify is admitted because a
draft wider than the span tile runs as consecutive span-width row tiles [^3]. A
DFlash2 sidecar cannot host a wider verify graph, so every DFlash family head
(DFlash2, DSpark, Lilicorr) caps its ngram companion at 7 drafts, and never above
the configured `--spec-draft-n-max`: at 7 the pair stays at 8 rows, the span
kernel's query width, and at the recommended 4 it verifies 5 rows. The cap
applies whatever `--spec-ngram-simple-size-m` says, and `ngram-map-k4v` next to
DFlash2 is checked against 1-7 at load.

DFlash2 alone admits `--spec-draft-n-max` 1-7, that is 2-8 rows; the recommended
preset uses 4. Attached MTP with streamed KV is capped at 5 drafts (6 rows); a
larger `--spec-draft-n-max` is refused at load with "attached MTP KV streaming
supports at most 5 draft tokens". The limits live in `common/speculative.cpp`
(`common_speculative_n_max`).

---

# Adaptive KV Cache Streaming V3.2 ("Oceanus")

**Oceanus keeps long histories flowing through limited VRAM.**

Named after the Greek Titan of the world-encircling river.

Oceanus, a fork of llama.cpp, streams KV data through a reusable ring buffer. Full histories live in system RAM, while VRAM holds the portions needed for attention. One shared adaptive memory infrastructure supports target inference, speculative drafting, and multiple independent requests.

![Oceanus banner](media/oceanus-banner.png)

**Contents**

1. [What's new in V3](#whats-new-in-v3), including [V3.2](#v32-direct-page-decode)
2. [Development history](#development-history)
3. [Supported Features](#supported-features)
4. [Quick Starts](#quick-starts)
5. [How it works](#how-it-works)

## What's new in V3

V3 serves multiple independent requests on one GPU through **batched prefill and parallel decode**. For decode, the memory policy manages the selected slots' combined per-layer KV working set using shared resident storage and a prefetch ring. Each request retains independent attention and state, and the scheduler keeps active selections within the context and memory budgets.

### V3.2: direct page decode

V3.2's direct page attention processes the selected slots' queries together and reads KV in place from resident storage and the ring. When the required pages can be held ready, one larger attention compute launch handles the layer's batched queries, followed by the usual result-combination step. This avoids copying fragmented KV into temporary storage and issuing many small partial-attention launches. Each query still attends only to its own request's history.

Selection is automatic for compatible **Q8V8, Q8V4, and Q4V4, 256-element-head attention on Turing and newer**. This also helps cached single-slot continuations with fragmented KV layouts after parallel execution. The path reuses existing arena space and preserves attention arithmetic. Turing uses synchronous loads; Ampere and newer use asynchronous global-to-shared copies (`cp.async`) when supported by the compiled native loader. Other configurations retain the native path.

<details>
<summary>V3.2 matched performance examples and qualification</summary>

The following aggregate decode rates were recorded on an RTX 5070 Ti (16 GB), with Qwen3.8-27B IQ4_XS, DFlash2 with seven proposals, compact rollback, and 512 output tokens per request. Each row compares the previous gather/partial-attention path against direct page attention at the same KV precision, with identical output tokens and draft counts.

| KV format | Selected prompt histories | Previous path (tokens/s) | Direct page attention (tokens/s) | Change |
| --- | --- | ---: | ---: | ---: |
| Q8V4 | 64K + 64K | 30.48 | 74.27 | +144% |
| Q8V4 | 3 x 32K | 62.05 | 136.00 | +119% |
| Q8V4 | 32K + 32K + 64K | 78.53 | 141.51 | +80% |
| Q8V8 | 3 x 32K | 92.16 | 163.61 | +77.5% |
| Q8V8 | 3 x 64K | 39.93 | 77.54 | +94.2% |
| Q8V8 | 32K + 32K + 64K | 80.06 | 131.99 | +64.9% |
| Q4V4 | 3 x 32K | 105.79 | 207.81 | +96.4% |
| Q4V4 | 3 x 64K | 42.67 | 122.93 | +188.1% |
| Q4V4 | 32K + 32K + 64K | 86.55 | 190.87 | +120.5% |

The earlier Q8V4 pairs use a 2314 MiB arena with the vision projector loaded. The Q8V8/Q4V4 extension's initial four-workload sequences use text-only runs and common before/after arenas of 2326/2328 MiB respectively. The additional asymmetric pairs start with fresh servers after the kernel-initialization fixes, with refitted common arenas of 2328/2328 MiB respectively. All fits use zero extra reserve. These are separate workload profiles; compare before and after within each row rather than treating the table as a precision-only comparison. All 15360 output tokens and per-request draft counts match their references. The initial extension's already-enabled Q8V4 control stays within 0.4% across four workloads. [KV-format results and settings](benchmarks/blackwell-grouped-decode/kv-formats-20261201.json).

A separate Q8V4 cached single-slot continuation after parallel prefill improved from 43.39 to 94.08 tokens/s. These are individual matched measurements, not universal speedups or measurements of other GPUs. Native-bit comparisons, CUDA sanitizer checks, architecture compilation, and model-output comparisons are recorded in the [qualification results](docs/development/blackwell-grouped-decode-progress.md).

</details>

Both charts below were measured on one **RTX 5070 Ti (16 GB)** with **Qwen3.8-27B UD-IQ4_XS and Q8V4 KV**. Their horizontal axes show combined context across active slots; their vertical axes show aggregate decode throughput.

### Real workload: production traffic

In this run, the server served an LLM agent coordinating three subagents to research flights, Hyatt hotels, and Broadway shows, while the coordinating agent compared rental cars. The task completed in 48 minutes, with 141,016 decoded tokens across the agents. The request and returned report are reproduced below.

After the research task, additional conversations were run on the same server execution to extend the single-slot measurements to longer contexts, reaching approximately **196K tokens** (1K = 1024). Both production chart variants include the research task and these follow-up conversations; the 48-minute duration and 141,016-token count above describe the original research task.

The server used sampling at `temperature=1`, DFlash2 with seven proposals, compact recurrent rollback in VRAM, a loaded vision projector, and up to four active slots. K4V was disabled.

**The chart below excludes decode activation and rebinding time.** [View the same intervals with activation and rebinding time included](media/oceanus-v3-production-distribution.png).

![Production active-binding decode throughput: aggregate tokens per second versus combined context, with separate colors and smoothed mean curves for one, two, three, and four active slots. Activation and rebinding time are excluded.](media/oceanus-v3-production-bound-intervals.png)

Each point represents a completed decode binding with an unchanged selected slot/task set, colored by parallelism. Its context is the selected slots' combined history at entry; throughput is their total emitted decode tokens divided by the interval after that binding becomes active. Activation and rebinding time are excluded. A new binding starts a new point. Curves show a smoothed average within each color's observed context range.

<details>
<summary>Agent request and returned report (December 4, 2026)</summary>

**Request**

```text
Can you spawn three subagents to investigate: 1. the cheapest available flight from ORD to new york, departure at 2026/12/10
and return at 2026/12/14 2. the cheapest hyatt brand hotel during the stay in new york manhattan. 3. The brodway show options
during my trip that has ticket price less than 250 dollors but with best sight. and as for you, please investigate what's the
best price of rental car from 12/10 10AM to 12/14 6PM, rent/return at LGA and JFK.
```

**Recorded agent response**

```text
All three subagent reports are in and verified against their saved files. Complete picture of the trip:

1. Flights ORD → NYC, 12/10 → 12/14 (cheapest, economy, 1 adult)

Google flags prices "currently high" (typical $340–630).

- $415 — Frontier, 1 stop via Orlando. Technically cheapest but a trap: 5:24 PM out, 20h51m layover in MCO, lands LGA Dec 11 at 8:58 PM — you lose your first night.
- $435 — the real pick: nonstop American ORD↔LGA. Outbound AA 3019 6:00 AM → 9:16 AM; return 11:28 AM → 1:27 PM. $20 more than Frontier, arrives same day, no layover. (Delta/AA combos also at $435, e.g. DL 2767 out 6:00 AM.) $445 United Express if you want evening outbound.

My recommendation: the $435 American nonstop — a $20 premium for not losing a travel day. Re-verify on booking day; Google says quotes are high and drifting.

2. Cheapest Hyatt in Manhattan, 12/10–12/14 (4 nights)

- Hotel Seville NoMad (Unbound Collection by Hyatt) — $371/night, NoMad near Grand Central/Madison Park, 4.1/5, "GREAT PRICE" badge. Est. bookable total ~$1,707 incl. NYC taxes (371 × 4 × 1.15 estimate).
- Comparison: Grayson Hotel (Unbound, Gramercy) $457, Hyatt Centric Wall Street $538, Hyatt Place Chelsea $539, Hyatt Regency Times Square $612. Seville wins on price; if you want Times Square/West Side, that's a $170–240/night premium.

3. Best Broadway under $250, nights 12/10–12/13 (Scorecard critic scores, run 2026-11-30)

1. The Book of Mormon — 89/100 — in-window face $114–139, $15 lottery. Thu/Fri 7pm, Sat/Sun 2+7pm. Best value/quality combo.
2. Chicago — 86/100 — every in-window show $81–123, $39 rush. The most reliably sub-$250 option.
3. Maybe Happy Ending — 85/100 — every show $61–65, $20 lottery (Sun is matinee-only).
4. The Lion King — 86/100 — $179–193, $60 lottery (Sat 2pm matinee $359, over).
5. Oh, Mary! — 88/100 — only Sat 8:30pm ($146) and Sun ($133–144) fit budget; Thu/Fri $309–351 over.

Hamilton (91, top of the board) is out — $345–544 all window, lottery already drawn. Harry Potter & the Cursed Child (84) is the runner-up: $147–208, $40 lottery. My pick: Book of Mormon Thu or Fri 7pm (~$114–139, or $15 via lottery), Chicago the following night.

4. Rental car (me, direct)

LGA 10:00 AM 12/10 → JFK 6:00 PM 12/14: $274.33 total — Mitsubishi Mirage or similar (Economy, auto, 5 seats, unlimited mileage, free cancellation, instant confirmation, free LGA shuttle, ACE Rent a car). Compact Nissan Versa $277.95; Toyota Corolla $283.37; SUVs from $299.65. Big-5 suppliers cost $367–568. One-way fee is already included in these totals.

All files: /opt/data/trip-dec10/flights.json, hyatt.json, broadway.json, car_offers.json, car_rental.md

Caveats: all prices as of today (12/4) and will drift — flights flagged "high" by Google, hotels/shows get pricier as dates approach. The car quote's $274 cluster all looks like one small-car class; the $3–9 step-up to a real compact is worth it if you'll drive it.
```

</details>

<details>
<summary>Production measurement notes</summary>

The log snapshot spans December 3, 2026 at 23:19 through December 4 at 08:41 CST, on revision `78ad74bc5`, with a 256K combined context budget and a 2292 MiB arena. The charts contain 209 completed decode intervals: 135 single-slot, 43 two-slot, 24 three-slot, and seven four-slot, covering **201,370 decoded tokens** from the research task and subsequent conversations. The original 153 research-task intervals are unchanged. Three cancellation estimates and one prefill-only cancellation are excluded; no decode intervals are open. Independent interval reconstruction matches all 212 closed intervals before exclusions, and output accounting reconciles with request totals and provider counters. The four-slot curve has only seven samples.

Context is the combined logical history at period entry, excluding unused arena headroom. These rates exclude decode activation/rebinding and prefill. They include scheduling, sampling, and pipeline gaps while the binding is active; they are not GPU-kernel-only timings. The SWE chart uses a different middle-output window. Curves use a Gaussian weighted mean with a 12K-token bandwidth, restricted to each color's observed context range. Different requests, output lengths, and draft acceptance rates make this a workload distribution rather than a controlled comparison of slot counts. Internal adaptive resident/ring repartitions are not separately logged. [Measurements](media/oceanus-v3-production-bound-intervals.csv) / [capture and methodology](media/oceanus-v3-production-bound-intervals.json).

</details>

### SWE benchmark: one to four slots

![V3.2 SWE benchmark: aggregate decode tokens per second versus combined input context for one to four slots, using Qwen DFlash2 with seven proposals and K4V.](media/oceanus-v3-swe-dflash2-k4v-slots.png)

Different SWE histories run concurrently, using greedy decoding (`temperature=0`) with 512 output tokens per request. The single-slot curve averages separate runs of histories A and B; the parallel curves measure the combined output of two, three, or four requests. Each history grows in 8K steps using cached prefill on a persistent server. The chart above uses DFlash2 with seven proposals plus K4V. Other modes: [target-only](media/oceanus-v3-swe-target-only-slots.png), [MTP with three proposals](media/oceanus-v3-swe-mtp3-slots.png), and [DFlash2 with seven proposals](media/oceanus-v3-swe-dflash2-slots.png).

<details>
<summary>SWE measurement notes</summary>

The V3.2 prefix sweeps use compact recurrent rollback and text-only inference. Each mode contributes 66 points from 98 executions using the fixed SWE histories A/B, A+B, A+B+C, and A+B+C+D. One server per mode/slot-count configuration measures ascending prefixes; generated output is removed through prompt checkpoints before the next extension. Context increases in 8K-token steps per slot within a fixed 256K combined budget, so aggregate context spacing is 8K, 16K, 24K, and 32K respectively. Native assistant-generation boundaries are included in the recorded input length. Endpoint prompts leave room for outputs. K4V uses a 12-token lookup, up to seven proposals, and a minimum of one hit.

Throughput is measured over a common middle output window, after every request reaches 32 output tokens and until the first reaches 480. Runs use greedy sampling, one trial per case, no warmup requests, and each execution path's fitted maximum arena with zero extra reserve. Compatible completed arena fits are reused; missing configurations are fitted once at the 256K context budget. Cached and evaluated prompt-token counts are retained for every request. Different histories and draft acceptance rates make these workload comparisons rather than a test that changes only the slot count. These growing-prefix measurements use a different workload protocol from the earlier fixed-ending suffix sweeps.

[Reproduce this sweep with your own GPU, model, draft mode, KV quantization, or context budget](benchmarks/SWE-CONTEXT-SWEEP.md).

</details>

## Development history

| Version | Released | What changed |
| --- | --- | --- |
| [V1](https://www.reddit.com/r/LocalLLM/comments/1w0impd/breaking_vram_barrier_qwen_38_27b_at_262k_context/) | 2026-08-28 | Introduced adaptive KV streaming: keep full KV histories in system RAM and dynamically divide a bounded VRAM pool between resident KV and a shared prefetch ring. |
| [V2](https://www.reddit.com/r/LocalLLM/comments/1wt03zh/adaptive_kvcache_streaming_v2_full_context_mtp/) | 2026-09-29 | Integrated speculative drafting into the existing streaming infrastructure, sharing KV storage and reusing the same VRAM arena across prefill, drafting, and verification. |
| V3 ("Oceanus") | 2026-11-21 | Enabled parallel slots by packing their independent per-layer KV histories into a consecutive aggregate working set, mapped onto the shared resident KV pool and ring buffer. |
| V3.1 | 2026-11-27 | Reduced recurrent-state VRAM with shared histories and compact FP32 checkpoint/log storage; select RAM, full VRAM, or compact VRAM using `--recurrent-rollback`. Bound CUDA workspaces to the arena, preserved KV layout across checkpoints, and reused admitted prefill frames to reduce transition overhead. |
| V3.2 | 2026-11-29 | Added automatic direct resident/ring page attention for Q8V8, Q8V4, and Q4V4 to reduce KV gathers and fragmented attention launches, including cached single-slot continuations. Uses synchronous loads on Turing and `cp.async` on Ampere and newer, with native fallback, preserved attention arithmetic, and the existing arena allocation. |

## Supported Features

Oceanus runs on one CUDA GPU. Model weights and KV-cache quantization are separate choices; select weights that leave room for the execution arena.

| Feature | Available configurations |
| --- | --- |
| Models | Qwen3.8-27B and Gemma 4 31B, with matching model-specific assistants and projectors where used. |
| KV cache | Q8V8 (`q8_0` / `q8_0`), Q8V4 (`q8_0` / `q4_0`), and Q4V4 (`q4_0` / `q4_0`), subject to compiled kernels and memory fit. |
| Image input | Optional matching `mmproj` for still images and interleaved image/text prompts. Text-only execution explicitly disables the projector. |
| Drafting | Target-only; MTP with 1-3 proposals on both models; DFlash2 with 1-7 proposals on Qwen; Qwen DFlash2 + CPU K4V with independently selected neural/copy lengths of 1-7. |
| Qwen recurrent rollback | Explicitly select `--recurrent-rollback ram`, `vram` (full state), or `compact` (qualified FP32 checkpoint/log storage in VRAM). No default; refit the arena after selecting a mode. |
| Parallel requests | Configurable logical slots, one shared GPU arena, independent histories, and jointly executed selections that fit the context and memory budgets. |
| Direct page attention | Automatic for compatible Q8V8, Q8V4, and Q4V4, 256-element-head CUDA attention on Turing and newer. Reads resident/ring KV directly, including fragmented single-slot continuations. Other layouts keep the native path. |

All three KV formats have full-model reference checks for the measured Qwen DFlash2 configurations. Q4V4's broader model/drafter/image qualification remains narrower; availability is not evidence that every combination has been qualified. GPU execution evidence covers selected one- to four-slot profiles. Larger configured counts and other GPUs need their own qualification; see the [qualification ledger](MULTI_SLOT_PHASE_ARENA_ROADMAP.md).

[CI build profiles and architecture-specific binary releases](.github/CI.md).

Direct page attention uses synchronous loads on Turing and asynchronous global-to-shared loads on Ampere and newer. It shares the existing arena allocation and is selected automatically when the native geometry and resources support it. Hardware measurements currently cover the RTX 5070 Ti; other CUDA generations have separate compile and device-code checks, not measured hardware speedup claims. See the [attention qualification results](docs/development/blackwell-grouped-decode-progress.md).

## Quick Starts

Build the command as you make each choice. Keep `CMD`, the server command, and `FIT`, the arena-finder command, side by side so the fitting workload matches the intended launch. Each step appends arguments to both where needed; the last step adds the measured memory limits and runs `CMD`.

The examples use argument arrays: `CMD+=(...)` in Bash and `$CMD += @(...)` in PowerShell. Arrays preserve paths containing spaces and execute directly. Choose once at each step; start again from initialization if you change an earlier choice. Begin in a clean terminal without inherited `LLAMA_ARG_*`, UVM, or graph/rollback debug overrides, and keep that terminal open through the steps below.

Use a [CUDA server build](docs/build.md#cuda) and matching libraries from this fork, Python 3.10 or newer, and local model files. Run these commands from the repository root. Prepare the Python environment once; the local GGUF package supplies the finder's reader dependencies.

Linux:

```bash
python3 -m venv .venv
./.venv/bin/python -m pip install ./gguf-py
```

Windows:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install .\gguf-py
```

Initialize the two commands for your shell. Replace the server path with your actual executable. Both commands use the same batch sizes, localhost port, and logging level.

Bash:

```bash
CMD=('./build/bin/llama-server'
     --n-gpu-layers 999 --flash-attn on --fit off
     --batch-size 256 --ubatch-size 256
     --host 127.0.0.1 --port 1249 --offline --no-context-shift
     --cache-ram 0 -lv 4)
FIT=('./.venv/bin/python' benchmarks/find-max-arena.py
     --server "${CMD[0]}" --batch-size 256 --ubatch-size 256
     --port 1249 --verbosity 4 --decode-tokens 256
     --probe-mode preflight --validate-selected)
```

PowerShell:

```powershell
$CMD = @('C:\Oceanus\llama-server.exe',
    '--n-gpu-layers', '999', '--flash-attn', 'on', '--fit', 'off',
    '--batch-size', '256', '--ubatch-size', '256',
    '--host', '127.0.0.1', '--port', '1249', '--offline', '--no-context-shift',
    '--cache-ram', '0', '-lv', '4')
$FIT = @('.\.venv\Scripts\python.exe', 'benchmarks/find-max-arena.py',
    '--server', $CMD[0], '--batch-size', '256', '--ubatch-size', '256',
    '--port', '1249', '--verbosity', '4', '--decode-tokens', '256',
    '--probe-mode', 'preflight', '--validate-selected')
```

### 1. Choose the target model

| Target | Files to prepare |
| --- | --- |
| Qwen3.8-27B | Target GGUF; choose one containing the embedded MTP tensors if you want MTP. DFlash2 needs its matching separate sidecar. |
| Gemma 4 31B | Target GGUF; MTP needs its matching external assistant. Leave `--swa-full` off. |

Append your target path. The Qwen path below is an example; substitute your Gemma target when selecting Gemma. Reference file identities are recorded in the [Qwen DFlash2](benchmarks/data/dflash2-qwen27b-artifacts.json) and [Gemma](benchmarks/data/gemma4-31b-artifacts.json) manifests.

Bash:

```bash
OCEANUS_MODEL='/path/to/Qwen3.8-27B-with-MTP.gguf'
CMD+=(--model "$OCEANUS_MODEL")
FIT+=(--model "$OCEANUS_MODEL")
```

PowerShell:

```powershell
$OceanusModel = 'C:\Models\Qwen3.8-27B-with-MTP.gguf'
$CMD += @('--model', $OceanusModel)
$FIT += @('--model', $OceanusModel)
```

### 2. Choose the KV-cache precision

| Choice | K type | V type | Memory tradeoff |
| --- | --- | --- | --- |
| Q8V8 | `q8_0` | `q8_0` | Largest cache footprint of these choices. |
| Q8V4 | `q8_0` | `q4_0` | Smaller values; the main benchmark reference. |
| Q4V4 | `q4_0` | `q4_0` | Smallest footprint; validate quality for your workload. |

Set the two types, then append them. Adaptive drafting inherits this pair; separate draft-cache type overrides are rejected.

Bash:

```bash
OCEANUS_K=q8_0
OCEANUS_V=q4_0
CMD+=(--cache-type-k "$OCEANUS_K" --cache-type-v "$OCEANUS_V")
FIT+=(--cache-type-k "$OCEANUS_K" --cache-type-v "$OCEANUS_V")
```

PowerShell:

```powershell
$OceanusK = 'q8_0'
$OceanusV = 'q4_0'
$CMD += @('--cache-type-k', $OceanusK, '--cache-type-v', $OceanusV)
$FIT += @('--cache-type-k', $OceanusK, '--cache-type-v', $OceanusV)
```

### 3. Choose whether to enable image input

Leave the projector path empty for text only, or set it to the matching projector to enable images. Use Qwen's matching F16 projector. The qualified Gemma image profile uses a Q3_K_S target and matching Q8_0 projector, separate from its Q3_K_M text profile. Audio and video are outside this scope.

Bash:

```bash
OCEANUS_MMPROJ=''  # Or '/path/to/matching-projector.gguf'.
if [[ -n "$OCEANUS_MMPROJ" ]]; then
    CMD+=(--mmproj "$OCEANUS_MMPROJ")
    FIT+=(--mmproj "$OCEANUS_MMPROJ")
else
    CMD+=(--no-mmproj)
fi
```

PowerShell:

```powershell
$OceanusMMProj = ''  # Or 'C:\Models\matching-projector.gguf'.
if ($OceanusMMProj) {
    $CMD += @('--mmproj', $OceanusMMProj)
    $FIT += @('--mmproj', $OceanusMMProj)
} else {
    $CMD += '--no-mmproj'
}
```

The finder will check image shapes and supply fitted image limits in step 7. Multiple images or different workloads can require another fit. Full validation is required for long histories: if a preflight candidate runs out of physical memory during validation, the finder searches the full workload again, then subtracts the CUDA graph reserve from its measured maximum.

To keep a required image budget, add `--fixed-image-budget` to the finder. For example, these settings fit the arena while retaining 4,096 image tokens for every reported aspect ratio:

```bash
FIT+=(--image-max-tokens 4096 --fixed-image-budget)
```

```powershell
$FIT += @('--image-max-tokens', '4096', '--fixed-image-budget')
```


### 4. Choose the drafting mode

| Choice | Target | Supported proposal length | Extra file |
| --- | --- | --- | --- |
| Target only | Both | None | None. |
| MTP | Qwen | 1-3 | Embedded MTP tensors in the target. |
| MTP | Gemma | 1-3 | Matching external assistant. |
| DFlash2 | Qwen only | 1-7 | Matching DFlash2 sidecar. |
| DFlash2 + K4V | Qwen only | Neural and copied lengths independently 1-7 | The same sidecar, retained for fallback. |

Open and apply **one** mode below. Gemma + DFlash2, Gemma + DFlash2/K4V, and simultaneous MTP + DFlash2 are unsupported. A longer draft is not necessarily faster. The fork's recommended streamed preset is DFlash2 beside `ngram-simple` at four proposals with compact rollback, which is not one of the single-mode examples below; see [the comparison](#drafter-configurations-dflash2--ngram-recommended-and-mtp5--ngram).

<details>
<summary>Target only</summary>

Bash:

```bash
CMD+=(--spec-type none)
FIT+=(--spec-mode none --draft-length 0)
```

PowerShell:

```powershell
$CMD += @('--spec-type', 'none')
$FIT += @('--spec-mode', 'none', '--draft-length', '0')
```

</details>

<details>
<summary>MTP: Qwen or Gemma, 1-3 proposals</summary>

Bash:

```bash
OCEANUS_LENGTH=3
CMD+=(--spec-type draft-mtp --spec-draft-n-max "$OCEANUS_LENGTH"
      --spec-draft-n-min 0 --spec-draft-p-min 0)
FIT+=(--spec-mode mtp --draft-length "$OCEANUS_LENGTH")
```

PowerShell:

```powershell
$OceanusLength = 3
$CMD += @('--spec-type', 'draft-mtp', '--spec-draft-n-max', $OceanusLength,
    '--spec-draft-n-min', '0', '--spec-draft-p-min', '0')
$FIT += @('--spec-mode', 'mtp', '--draft-length', $OceanusLength)
```

For Gemma, also append the external assistant using the extra-file step below. Qwen's embedded MTP needs no separate draft file.

</details>

<details>
<summary>DFlash2: Qwen only, 1-7 proposals</summary>

Bash:

```bash
OCEANUS_LENGTH=7
CMD+=(--spec-type draft-dflash --spec-draft-n-max "$OCEANUS_LENGTH"
      --spec-draft-n-min 0 --spec-draft-p-min 0)
FIT+=(--spec-mode dflash --draft-length "$OCEANUS_LENGTH")
```

PowerShell:

```powershell
$OceanusLength = 7
$CMD += @('--spec-type', 'draft-dflash', '--spec-draft-n-max', $OceanusLength,
    '--spec-draft-n-min', '0', '--spec-draft-p-min', '0')
$FIT += @('--spec-mode', 'dflash', '--draft-length', $OceanusLength)
```

Also append the matching Qwen sidecar using the extra-file step below.

</details>

<details>
<summary>DFlash2 + K4V: Qwen only, neural/copied lengths 1-7</summary>

Bash:

```bash
OCEANUS_LENGTH=7
OCEANUS_COPY_LENGTH=7
CMD+=(--spec-type ngram-map-k4v,draft-dflash
      --spec-draft-n-max "$OCEANUS_LENGTH" --spec-draft-n-min 0 --spec-draft-p-min 0
      --spec-ngram-map-k4v-size-n 12 --spec-ngram-map-k4v-size-m "$OCEANUS_COPY_LENGTH"
      --spec-ngram-map-k4v-min-hits 2)
FIT+=(--spec-mode dflash-k4v --draft-length "$OCEANUS_LENGTH"
      --ngram-n 12 --ngram-m "$OCEANUS_COPY_LENGTH" --ngram-min-hits 2)
```

PowerShell:

```powershell
$OceanusLength = 7
$OceanusCopyLength = 7
$CMD += @('--spec-type', 'ngram-map-k4v,draft-dflash',
    '--spec-draft-n-max', $OceanusLength, '--spec-draft-n-min', '0', '--spec-draft-p-min', '0',
    '--spec-ngram-map-k4v-size-n', '12', '--spec-ngram-map-k4v-size-m', $OceanusCopyLength,
    '--spec-ngram-map-k4v-min-hits', '2')
$FIT += @('--spec-mode', 'dflash-k4v', '--draft-length', $OceanusLength,
    '--ngram-n', '12', '--ngram-m', $OceanusCopyLength, '--ngram-min-hits', '2')
```

Also append the matching Qwen sidecar below. N12/M7/H2 is a starting configuration: lookup-key length 12, copied maximum 7, and minimum hits 2. K4V is a CPU token-history lookup, not Q4 KV precision. With images, it looks up only text after the latest image. The target verifies every proposal.

</details>

**Extra file: required for Gemma MTP and both Qwen DFlash2 modes.** Skip this block for target-only and Qwen embedded MTP.

Bash:

```bash
OCEANUS_DRAFT_MODEL='/path/to/matching-assistant-or-DFlash2.gguf'
CMD+=(--model-draft "$OCEANUS_DRAFT_MODEL" --spec-draft-ngl 999)
FIT+=(--model-draft "$OCEANUS_DRAFT_MODEL")
```

PowerShell:

```powershell
$OceanusDraftModel = 'C:\Models\matching-assistant-or-DFlash2.gguf'
$CMD += @('--model-draft', $OceanusDraftModel, '--spec-draft-ngl', '999')
$FIT += @('--model-draft', $OceanusDraftModel)
```

**Choose recurrent rollback storage: `--recurrent-rollback <option>`.** Recurrent speculative rollback requires an explicit choice; there is no default. Select a mode before fitting the arena, and pass the same selection to the server and finder:

| Option | Storage | When to choose it |
| --- | --- | --- |
| `--recurrent-rollback ram` | Full rollback snapshots in system RAM. | VRAM is scarce and you need more space for KV. Host/device transfers add decode cost. |
| `--recurrent-rollback vram` | Full rollback state in VRAM. | VRAM is sufficient and you prioritize rollback speed without host transfers or prefix replay. |
| `--recurrent-rollback compact` | Compact FP32 checkpoints/logs in VRAM. | VRAM is limited, but you want to keep rollback on the GPU. Replay typically has a milder performance cost than RAM transfers. |

Linux/macOS shell (choose `ram`, `vram`, or `compact`):

```bash
read -r -p "Rollback mode (ram/vram/compact): " ROLLBACK_MODE
CMD+=(--recurrent-rollback "$ROLLBACK_MODE")
FIT+=(--recurrent-rollback "$ROLLBACK_MODE")
```

Windows PowerShell:

```powershell
$ROLLBACK_MODE = Read-Host 'Rollback mode (ram/vram/compact)'
$CMD += @('--recurrent-rollback', $ROLLBACK_MODE)
$FIT += @('--recurrent-rollback', $ROLLBACK_MODE)
```

This selects rollback storage; live recurrent state and attention KV keep their normal placement. The recurrent-state footprint grows with draft depth and selected slot count, so refit the arena after choosing a mode. Recorded full-versus-compact recurrent-storage footprints per selected Qwen request are 598.50 versus 318.41 MiB with MTP3, and 1,197.00 versus 331.95 MiB with DFlash7. The fastest choice depends on context, transfers, replay cost, and available KV capacity.

Compact CUDA execution is currently gated to the qualified Linux Release build using NVCC 13.0.88 and `sm120a`; other builds retain native storage. Target-only and Gemma do not use recurrent speculative rollback, so they do not require this selection. Check the observed representation in the finder log. The [rollback qualification ledger](docs/development/compact-recurrent-rollback.md) records the arithmetic contract and hardware limits.

### 5. Choose slots and the context budget

Use one slot for one request, or start with two to four for concurrent clients. The build accepts 1-256 logical slots; actual joint execution depends on batching, model state, context, and arena capacity.

In adaptive multi-slot mode, the context limit caps both one request and the combined histories of a selected group. A 131,072-position budget can hold two roughly 60K histories plus output headroom, but not two 100K histories together. Requests can remain in RAM and execute in smaller groups. Images, generated tokens, and speculative headroom count too.

Bash:

```bash
OCEANUS_SLOTS=2
OCEANUS_CONTEXT=131072
CMD+=(--parallel "$OCEANUS_SLOTS" --ctx-size "$OCEANUS_CONTEXT")
FIT+=(--parallel "$OCEANUS_SLOTS" --context-size "$OCEANUS_CONTEXT")
if (( OCEANUS_SLOTS > 1 )); then
    CMD+=(--kv-unified)
fi
```

PowerShell:

```powershell
$OceanusSlots = 2
$OceanusContext = 131072
$CMD += @('--parallel', $OceanusSlots, '--ctx-size', $OceanusContext)
$FIT += @('--parallel', $OceanusSlots, '--context-size', $OceanusContext)
if ($OceanusSlots -gt 1) {
    $CMD += '--kv-unified'
}
```

The actual server option is **`--kv-unified`**. It is required for multiple adaptive slots; the finder also enables it for its probes automatically.

### 6. Fit the selected configuration

All feature choices are now represented in `CMD` and `FIT`. Free the GPU from competing workloads before fitting. The finder clears inherited overrides for its probes; keep them disabled for the final launch too.

**Windows prerequisite:** in NVIDIA Control Panel, open **Manage 3D settings > Program Settings**, add the exact `llama-server.exe` in `$CMD[0]`, and set **CUDA - Sysmem Fallback Policy** to **Prefer No Sysmem Fallback**. Apply this before probe processes start. Configure the server executable, not Python. This lets oversized device allocations fail during fitting instead of silently spilling into system memory; Oceanus's intentional host KV remains available. The finder cannot verify this setting. [NVIDIA instructions](https://nvidia.custhelp.com/app/answers/detail/a_id/5490).

Choose a new output directory, then run `FIT`:

Bash:

```bash
OCEANUS_OUTPUT='./arena-fit'
FIT+=(--output "$OCEANUS_OUTPUT")
"${FIT[@]}"
```

PowerShell:

```powershell
$OceanusOutput = '.\arena-fit'
$FIT += @('--output', $OceanusOutput)
$OceanusFitArgs = @($FIT | Select-Object -Skip 1)
& ($FIT[0]) @OceanusFitArgs
if ($LASTEXITCODE -ne 0) { throw 'Arena fitting did not complete successfully.' }
```

The search finds the maximum arena, subtracts **16 MiB** for CUDA graph instantiation outside the arena, and validates the selected size. `maximum_arena_mib` records the measured ceiling; `arena_mib` and the emitted command use the reduced size. The SWE sweep also applies this reserve once, after prefix qualification. Use `--arena-reserve-mib 0` only when reproducing earlier measurements with zero reserve; an explicit SWE `--arena-mib` is used as supplied. Oversized trial allocations can fail as part of the search. Continue after a successful result; check `max_observed_text_decode_selection` in `result.json` for the intended joint slot count. Long-context validation can take several minutes.

### 7. Append the fitted limits and run CMD

After successful validation, the finder ends with a selected command. For example, this excerpt shows an arena size of **2048 MiB**:

```text
Selected command (posix):
/path/to/llama-server ... --kv-stream-arena-mib 2048 ...
```

On Windows the heading is `Selected command (powershell):`. **Copy the number immediately after `--kv-stream-arena-mib`.** The same number is saved as `arena_mib` in `result.json`.

Append it to the command you have been building. **Replace 2048 below with the value from your own run**; these example numbers are not recommended arena sizes.

Bash:

```bash
CMD+=(--kv-stream-arena-mib 2048)
```

PowerShell:

```powershell
$CMD += @('--kv-stream-arena-mib', '2048')
```

**If images are enabled**, also copy the exact `--image-min-tokens` and `--image-max-tokens` values from the selected command. For example:

```text
... --mmproj /path/to/projector.gguf --image-min-tokens 64 --image-max-tokens 256
```

Using the values from your own run, append both limits. Skip this addition for text-only execution.

Bash:

```bash
CMD+=(--image-min-tokens 64 --image-max-tokens 256)
```

PowerShell:

```powershell
$CMD += @('--image-min-tokens', '64', '--image-max-tokens', '256')
```

Your command is now complete. Run it:

Bash:

```bash
"${CMD[@]}"
```

PowerShell:

```powershell
$OceanusServerArgs = @($CMD | Select-Object -Skip 1)
& ($CMD[0]) @OceanusServerArgs
```

The server now starts with your assembled arguments and fitted memory limits. Both examples use localhost port 1249; change it in both initial commands before fitting if needed. Rebuild and refit after changing weights, cache precision, image budgets, drafting, slots, context, or batching.

## CUDA compatibility and qualification

Streaming follows stock's attention-family selection for the device, build and tensor shape. It does not force newer GPUs through the Pascal baseline. Optional VMM, CUDA graph capture and PDL are not prerequisites for KV storage and streaming; pinned host memory and a compiled attention path are required.

| GPU family | Build/code-path evidence | Actual hardware evidence |
| --- | --- | --- |
| SM61: GTX 10-series / P40 | Isolated CUDA 12.9 build; vector/tile, target/MTP and recovery checks through forward-JIT on the 5070 Ti | Pending |
| SM70: V100 | Uses the stock-selected legacy family; no dedicated SM70 runtime qualification | Pending |
| SM75: RTX 20-series | CUDA 13 single-target build; vector/MMA and target/MTP/recovery checks through forward-JIT | Pending |
| SM86: RTX 30-series | Same checks, preserving the existing asynchronous tile pipeline | Pending |
| SM89: RTX 40-series | CUDA 13 single-target build; vector/MMA and operator comparisons through forward-JIT | Pending |
| SM120: RTX 50-series | CUDA 13 build, optimized vector/MMA paths | RTX 5070 Ti: tested text/MTP/vision/cache/recovery configurations |

Forward-JIT runs older-target code on a newer GPU. It does not reproduce an older card's resource limits, VRAM capacity or performance. This table is not a pass for every card in a family, Windows/MSVC or every intervening compute capability. See [build and device-check commands](docs/build.md#adaptive-kv-cuda-qualification-and-startup-errors) and the [qualification ledger](DEVICE_MEMORY_CONSUMERS_ROADMAP.md#phase-c6-end-to-end-acceptance-and-handoff).

### Required FlashAttention kernels

Native KV-stream attention needs, besides the K–V pair kernel itself, a **same-type (or
f16-paired) kernel for each side**. Compile them with `-DGGML_CUDA_FA_ALL_QUANTS=ON`, or a
`GGML_CUDA_FA_QUANTS` list that contains the pair *and* each side. For the
recommended Q5_1 K / Q5_1 V the pair and both sides are the same kernel:

```sh
-DGGML_CUDA_FA_QUANTS="q5_1-q5_1"
```

For mixed Q8_0 K / Q4_0 V:

```sh
-DGGML_CUDA_FA_QUANTS="q8_0-q4_0,q8_0-q8_0,q4_0-q4_0"
```

If a required kernel is missing, the backend reports native direct attention as unavailable and
the policy **silently falls back to the F16 conversion path** — this is *not* a startup error. A
fully resident **decode** then needs a full-layer gather (~143 MiB at 90 Ki tokens) that the
decode attention grant does not hold, and the request dies at the prefill→decode transition:

```
compute: target attention failed at layer 0, rows 1
ggml_backend_cuda_graph_compute: managed node ... failed with status -1
srv decode: Compute error.
```

The compiled list is logged at load (`system_info: ... FA_QUANTS = ...`); if it
lacks the pair for your cache types, the backend takes the F16 conversion path
and long streaming decodes will fail. (This is a real trap: a pair-only list such
as `-DGGML_CUDA_FA_QUANTS=q8_0-q4_0` compiles cleanly and starts fine, then dies
only once decode begins.)

`GGML_CUDA_FA_QUANTS` is the current mechanism; `GGML_CUDA_FA_ALL_QUANTS` is deprecated in
current ggml but still maps to `FA_QUANTS=all`. CUDA 13 cannot compile the pre-SM75 targets; use
an isolated CUDA 12.9 or earlier toolkit for those builds. A startup error naming a missing
native attention query width is a kernel/build/geometry admission failure, not evidence that a
larger arena will fix it.

Recent compatibility checks retain stock-equivalent MMA outputs in the tested cases; regional vector reductions have a measured maximum difference of 7.45e-9 with a 1e-8 regression guard. Matched 8K/96K/128K/160K IQ4_XS, MTP=3, fixed-2,240-MiB comparisons retain all 256 output token IDs and show no material throughput regression (prefill -0.14% to -0.03%; decode +0.08% to +0.75%). These single-pair differences are not claimed as speed improvements or universal output equivalence. The opening figure is the earlier V2 MTP sweep, not this compatibility A/B test.

The arena quota bounds its participating buffers, **not all process memory**. Weights, host KV, persistent recurrent storage and CUDA driver/native-executable allocations also need space. Startup admission now distinguishes missing native kernels, arena minima, host allocation/registration and device allocation/binding failures. Precise all-phase minimum sizing and additional-byte diagnostics are the next workstream; passing today's startup checks is not a guarantee against every later OOM.

## Image requests, with optional MTP


Draft lengths 1-5 are qualified (the 5-draft case was verified on an RTX 5060 Ti with a 3840 MiB shared arena; MTP5 costs only ~13 MiB more than MTP3, but the image projector's device grant needs that little extra headroom). MTP consumes the raw image embeddings and shifted target hidden rows as separate inputs; its cache tracks physical rows independently of image M-RoPE positions. Vision suspends both text schedulers and retires the MTP ring lease before borrowing the parent. Pending hidden rows also survive checkpoint and RAM prompt-cache restoration.

## How it works

On a midrange graphics card with 10-16 GB of VRAM, fitting a quantized 25-30B dense model is only the first step. Its weights leave limited room for computation and the KV cache, which stores attention history and grows with the conversation. A model can fit at short context yet exhaust VRAM as an agent accumulates messages, code, and tool results.

Oceanus keeps full-attention histories in system RAM and explicitly stages their data into VRAM, while attention computation stays on the GPU. This makes long context practical without requiring the entire KV cache to be GPU-resident. The model weights, minimum workspace, and other device state still need to fit the card; weight quantization and available system RAM matter. The [original project story](https://medium.com/@raymond860909/running-qwen-27b-on-16g-vram-with-full-context-length-building-adaptive-kv-cache-streaming-for-bf1e819116e9) describes the progression from CUDA Unified Memory experiments to explicit streaming.

### 1. Adaptive KV streaming

Full attention reads a layer's growing KV history whenever that layer runs. These accesses are predictable: while the GPU computes one layer, the copy queue can prepare data for a later layer. Oceanus uses that ordering to overlap transfers with useful computation, rather than relying on page faults to discover which data is missing.

The two supported models use the same streaming infrastructure, with different cache topologies:

| Target | Histories handled by full-attention streaming | Other attention state |
| --- | --- | --- |
| Qwen3.8-27B | 16 full-attention layers | 48 recurrent/linear-attention blocks with their own state |
| Gemma 4 31B | 10 full-attention layers | 50 bounded sliding-window attention (SWA) caches, kept resident |

Only the full-attention histories grow with the complete context. Gemma's SWA caches retain their native local windows; they do not acquire a second full-length host history.

#### Where KV lives

The complete encoded full-attention K/V history is authoritative in **pinned system RAM**. It uses the selected KV precision, such as Q8V4. Host address ranges are reserved for the configured histories, while physical backing and registration grow with demand. Device storage is divided into **resident KV**, which stays available across layer visits, and a **shared ring**, which temporarily holds streamed portions. A page contains 256 token positions; its byte size depends on the K/V formats and model geometry.

For four illustrative layers, let `Ri` be layer `i`'s resident prefix and `Si` its streamed suffix:

```text
System RAM: complete histories
  Layer 1  [ R1 | S1 ]
  Layer 2  [ R2 | S2 ]
  Layer 3  [ R3 | S3 ]
  Layer 4  [ R4 | S4 ]

VRAM: KV portion of the arena
  Resident [ R1 | R2 | R3 | R4 ]
  Ring     [ reusable pages for streamed suffixes ]
```

The ring is shared across layers. It does not reserve one full suffix buffer for every layer. New KV rows are published back to the host history; unchanged historical pages do not need a device-to-host copy on every generated token. The diagram below shows how KV data moves between system RAM and VRAM:

```mermaid
flowchart TB
    kv_W["GPU KV producer"] -->|D2H changed rows| kv_H["Pinned host RAM: complete KV history"]
    kv_H -->|H2D| kv_P["Resident pages"]
    kv_H -->|H2D into free pages| kv_R["Shared ring"]
    kv_P --> kv_A["Attention over ordered spans"]
    kv_R --> kv_A
```

H2D means host-to-device and D2H means device-to-host. Attention reads the resident and streamed spans in logical token order, including ring wrap-around. Physical placement does not change which history a query can attend to.

#### Following the ring through three time points

These snapshots illustrate a ring large enough to hold two suffixes. `A` and `B` name reusable regions for this example; they are not permanent per-layer allocations or a fixed double-buffer requirement. Resident prefixes remain in place throughout. Each snapshot shows work that may overlap, not equal-duration time steps.

**Time 1: layer 1 runs after its data is ready.** The initial uploads have supplied S1 and S2. Layer 1 reads R1 plus S1; S2 is available for the next layer.

```text
GPU compute  [ Layer 1 attention: R1 + S1 ]
Ring A       [ S1: being read             ]
Ring B       [ S2: ready                  ]
```

**Time 2: layer 1's last reader finishes.** Its region can now be overwritten. Layer 2 reads R2 plus S2 while the copy queue uploads S3 into region A.

```text
GPU compute  [ Layer 2 attention: R2 + S2 ]
Ring A       [ S3: uploading from RAM     ]
Ring B       [ S2: being read             ]
```

**Time 3: S3 is ready and layer 2 has released its region.** Layer 3 reads R3 plus S3 while region B receives S4. Layer 4 can then use R4 plus S4.

```text
GPU compute  [ Layer 3 attention: R3 + S3 ]
Ring A       [ S3: being read             ]
Ring B       [ S4: uploading from RAM     ]
```

A **ready fence** prevents attention from reading unfinished uploads. A **last-reader fence** prevents a copy from overwriting data still in use. If a transfer has not caught up, attention waits for the required spans; larger histories cannot always hide all PCIe traffic behind computation.

#### How the split adapts

When the history fits in resident storage, streaming is unnecessary. As it grows, the controller can stream selected layers and trade resident pages for a larger ring when prefetch misses its deadlines. More ring space allows earlier uploads, but leaves less history resident and increases transfer volume. The policy balances those costs within the same bounded allocation.

The animation follows resident KV, ring reuse, and repartition as context grows. Its simplified model uses six layers and one token per drawn block; actual streaming pages contain 256 token positions.

<img src="media/adaptive-kv-streaming-animation.gif" alt="Animated KV allocation: resident histories grow, a shared prefetch ring is created, and freed pages load later layers while attention advances." width="540">

Animation from the [project article](https://medium.com/@raymond860909/running-qwen-27b-on-16g-vram-with-full-context-length-building-adaptive-kv-cache-streaming-for-bf1e819116e9).

Decode does not unconditionally reserve two complete streamed tails. The current tail can overlap with a partial next layer, and feedback can enlarge the ring further when needed. The same sizing policy sees the combined per-layer demand of selected slots, described below. Prefetch follows the next actual consumer, including a drafter handoff, rather than always assuming another target layer comes next.

Prefill has a related pipeline. For eligible wide, quantized attention, a bounded 2,048-token FP16 preparation stage reuses KV conversion across query tiles. Two alternating waves of the existing encoded ring let uploads overlap consumption; conversion and attention stay ordered on the compute queue. This preparation storage belongs to prefill scratch and is reclaimed for decode. Attention still covers the required history with the model's masks and ordered reduction path. The [qualification ledger](MULTI_SLOT_PHASE_ARENA_ROADMAP.md) records the scope of numerical and lifecycle checks.

#### Streaming versus stock Unified Memory

![Historical Qwen3.8-27B Q3 XL comparison: prefill and decode throughput with adaptive KV streaming and a phase arena versus stock llama.cpp with Unified Memory.](media/phase-arena-q3-vs-stock-uvm.png)

This target-only comparison from the project article uses an RTX 5070 Ti (16 GB), Qwen3.8-27B `UD-Q3_K_XL`, Q8_0 K / Q4_0 V, and 256 generated tokens per point. Streaming keeps decode throughput steadier once the cache exceeds available VRAM. The plotted adaptive implementation also includes phase-arena reuse, explained next. Stock measurements end at 192 Ki; the adaptive curve continues through 256 Ki.

The [original V1 streaming-only comparison](media/adaptive-kv-stream-v1-comparison.png) and its [measurements](media/adaptive-kv-stream-v1-comparison.csv) are also available. These historical Q3 results are separate from the IQ4 draft measurements in section 3. In these plots, `1 Ki = 1,024` token positions.

### 2. One arena, different phase layouts

Prefill processes many prompt tokens together and needs more graph tensor workspace than a small decode step. Drafting and image encoding also need workspace, but those peaks do not all execute at once. Oceanus lends regions of **one fixed device allocation**, the phase arena, to the active work. Image-bearing groups progress through **vision, prefill, then decode**; text-only groups skip vision.

**During vision**, the matching `--mmproj` projector and encoder workspace borrow arena space:

```text
Same arena, vision layout (schematic)
[ projector weights | encoder workspace | protected persistent state ]
```

Full-attention histories remain in system RAM, and protected regions such as Gemma's SWA caches remain intact. The encoder produces image embeddings in prompt order. Once encoding finishes, the projector weights and encoder workspace release their grants; the embeddings are retained for text prefill.

**During prefill**, the text layout is restored and prompt tokens, including the image embeddings, are processed with a larger compute workspace:

```text
Same arena, prefill layout (schematic)
[ larger prefill workspace | resident KV | ring | persistent state ]
```

**After the prefill-to-decode handoff**, unneeded workspace becomes available to the KV working set:

```text
Same arena, decode layout (schematic)
[ workspace | larger resident KV grant | ring | persistent state ]
```

The bars are not to scale. The KV grant includes both resident storage and the ring, whose split remains adaptive. Persistent regions, such as Gemma's SWA caches, are protected across handoffs. Complete full-attention histories remain in RAM, so a new device layout can refill them without recomputing the prompt.

| Allocation | Placement and reuse |
| --- | --- |
| Target weights and separate assistant/sidecar weights | Outside the arena; loaded models reduce how large an arena fits |
| Target prefill, target verification, and draft tensor workspace | Successive grants from the shared arena |
| Resident full-attention KV and shared ring | Use the active phase's admitted KV grant |
| Gemma SWA and bounded model-specific state | Protected or explicitly preserved across layout changes |
| Vision projector weights and controlled encoder workspace | Borrow arena regions for image encoding, then release them |
| Complete full-attention histories and K4V token lookup | System RAM |
| Driver/library bookkeeping and other native allocations | Accounted separately; the arena is not the total process footprint |

A handoff waits for affected readers and copies, preserves pending state, retires old device bindings, and installs the new layout before execution resumes. Reusing a device address does not make an old tensor view valid.

Image dimensions and batching affect the projector and encoder grants, so enabling vision requires fitting that configuration even though its temporary allocations are reused by later phases. See the [vision capacity guide](docs/multimodal/vision-capacity.md).

### 3. Drafting on the same streaming infrastructure

Speculative decoding proposes several tokens, then asks the target to verify a block. Accepted proposals reduce the number of expensive target passes per output token. The target remains responsible for verification; speed depends on proposal acceptance, draft cost, and the memory left for target KV.

The three draft paths have different history requirements:

| Drafter | KV source | How it shares memory |
| --- | --- | --- |
| Qwen embedded MTP | Its own full-length auxiliary KV history | Host-backed history, resident pages, and the same shared ring as the target |
| Gemma MTP assistant | Read-only views of the target's local and full-attention KV | No independent assistant KV history or KV catch-up |
| Qwen DFlash2 | A bounded 2,048-position draft window plus execution headroom, using target features | Bounded draft KV and workspace participate in arena ownership |

#### Qwen MTP: retain draft KV across predictions

Qwen's embedded MTP attention block has the same KV geometry and encoding as the target's full-attention layers. The common placement policy accounts for it as a **17th KV layer**, with its own host history. When the existing resident quota permits, the implementation prioritizes keeping this repeatedly read prediction cache resident. Otherwise, its nonresident suffix uses the ring.

The following snapshots show a round where an MTP suffix must be streamed. They describe successive uses of the same storage; they do not add another arena.

**Time 1: prepare the drafter.** After the last target readers release the required storage, MTP borrows workspace, obtains its resident prefix and streamed suffix, and catches up on verified target inputs.

```text
Resident KV  [ target prefixes | MTP prefix                 ]
Shared ring  [ MTP suffix: uploaded and ready               ]
Workspace    [ MTP catch-up on verified target inputs       ]
```

**Time 2: propose several tokens.** Sequential MTP predictions reuse the same valid KV spans. Newly written tail rows update the draft history; the unchanged suffix is not uploaded again for each candidate.

```text
Resident KV  [ target prefixes | MTP prefix                 ]
Shared ring  [ retained MTP suffix, with updated tail rows   ]
Workspace    [ MTP prediction 1, then 2, then 3              ]
```

**Time 3: hand storage back to the target.** After MTP's final reader, the ring can carry target suffixes again and the target verifies the candidate block. Prefetch may begin earlier wherever the ownership and readiness dependencies allow it.

```text
Resident KV  [ target prefixes | MTP prefix                 ]
Shared ring  [ target suffixes, refilled as layers advance   ]
Workspace    [ target verification of anchor and candidates ]
```

The accepted prefix is committed. A rejection also restores the matching recurrent state and truncates or replays the provisional suffix; changing KV length alone would be insufficient. Choose rollback storage explicitly with `--recurrent-rollback ram`, `vram`, or `compact`. With `--recurrent-rollback ram`, host-backed candidates and bounded device staging reduce their VRAM footprint at the cost of transfers. Workspace, draft weights, active state, and transfers still cost memory and time. See [MTP design and qualification](MTP_ADAPTIVE_KV_ROADMAP.md).

#### Gemma MTP: borrow the target's KV

Gemma's matching four-block assistant reads the target's final local and full-attention sources. The target is the KV writer; the assistant does not append a separate history. The assistant reads these target-owned sources:

```mermaid
flowchart LR
    gemma_T["Gemma target"] --> gemma_S["Persistent native SWA in arena"]
    gemma_T --> gemma_H["Authoritative full KV in host RAM"]
    gemma_H --> gemma_R["Resident pages and shared ring"]
    gemma_S --> gemma_D["Read-only MTP assistant"]
    gemma_R --> gemma_D
```

Full-attention source data can arrive in bounded waves when it cannot fit at once. Loaded spans are reused across predictions only while their source, generation, and logical coverage remain valid. The assistant and target verification take turns using workspace; the separate assistant weights remain loaded outside the arena.

#### DFlash2 and optional CPU K4V

DFlash2 consumes target features and maintains a bounded draft window, rather than another full-context cache. Its sidecar weights remain outside the arena. With K4V enabled, a token-history lookup in RAM can provide a continuation before neural prediction is attempted:

```mermaid
flowchart LR
    dflash_H["Committed token history"] --> dflash_K{"Usable K4V continuation?"}
    dflash_K -->|Hit| dflash_B["Candidate tokens"]
    dflash_K -->|Miss or empty| dflash_D["DFlash2 prediction"]
    dflash_F["Retained target features"] --> dflash_D
    dflash_D --> dflash_B
    dflash_B --> dflash_V["Target verification"]
```

Commit and recovery follow target verification. A K4V hit skips neural prediction, but the target still verifies the proposal, required DFlash feature history is maintained for fallback, and the sidecar stays loaded. Rejected candidates are discarded and state is restored to the accepted prefix. K4V adds a host token lookup, not another GPU KV history, and is unrelated to Q4 KV precision. See the [DFlash2 + K4V guide](docs/development/dflash2-k4v.md).

#### Single-slot drafting performance

These recorded single-slot sweeps show how drafting changes prefill and decode throughput on an RTX 5070 Ti (16 GB), using Q8_0 K / Q4_0 V and 256 generated tokens per request. Each configuration uses its own fitted maximum arena. The horizontal axes show configured context capacity, including room for generation.

**Qwen3.8-27B, IQ4_XS weights:** target-only, MTP with three proposals, and DFlash2 with three or seven proposals.

![Qwen3.8-27B IQ4_XS: single-slot prefill and decode throughput for target-only, MTP3, DFlash2 with three proposals, and DFlash2 with seven proposals; stock UVM is shown through 128 Ki.](media/adaptive-kv-four-mode-throughput.png)

At 128 Ki, this sweep measured 26.1 tokens/s target-only, 59.7 with MTP3, and 47.0 with DFlash2 at seven proposals. All four adaptive curves continue through 256 Ki. The gray stock-UVM curve is a separate target-only control ending at 128 Ki. [Adaptive measurements](media/adaptive-kv-four-mode-comparison.csv) / [stock-UVM measurements](media/stock-uvm-iq4-throughput.csv).

**Gemma 4 31B, Q3_K_M weights and matching Q8_0 MTP assistant:** target-only and MTP with one, two, or three proposals.

![Gemma 4 31B: single-slot prefill and decode throughput, with target-only and MTP1/2 through 120 Ki and a separate MTP3 sweep through 256 Ki.](media/gemma4-256ki-throughput.png)

Target-only and MTP1/2 retain their measured 120 Ki endpoints. MTP3 comes from a separate revision with the D512 attention pipeline improvement and extends through 256 Ki, where it measured 7.8 tokens/s. The different revisions mean this is not a controlled measurement of draft length alone. [Measurements](media/gemma4-256ki-throughput.csv) / [measurement profiles](media/gemma4-256ki-throughput.json).

These are workload-specific reference measurements, rather than reruns of the current multi-slot implementation. Draft acceptance, weight encoding, and the KV budget available after loading the drafter all affect speed. See the [performance report](docs/development/adaptive-kv-performance.md) for methods and additional configurations.

### 4. Multi-slot aggregation

V3 extends the memory policy from one request's per-layer KV demand to the **combined demand of selected independent requests**. Model weights and the arena are shared. Each slot retains its own authoritative host histories, token positions, attention masks, speculative state, and output stream.

#### What is aggregated

For each attention layer, the mapping packs the selected slots' page-padded live KV ranges into an aggregate storage view. The resident/ring controller sizes that working set without treating every slot as another copy of the model's layers. Source-aware views retain ownership, so a query from slot A reads A's history and a query from slot B reads B's history.

For example, take three histories of 8K, 16K, and 24K tokens. Suppose this layer receives a 24K resident quota. A proportional page allocation gives resident prefixes of 4K, 8K, and 12K. RAM still contains each complete history:

```text
System RAM, independent histories for one attention layer
  Slot A  [ resident prefix:  4K | streamed suffix:  4K ]
  Slot B  [ resident prefix:  8K | streamed suffix:  8K ]
  Slot C  [ resident prefix: 12K | streamed suffix: 12K ]
```

If the ring can hold the full 24K combined suffix, the corresponding device working set can be represented as:

```text
VRAM, aggregate view for this layer
  Resident [ A: 4K | B: 8K | C: 12K ]  = 24K
  Ring     [ A: 4K | B: 8K | C: 12K ]  = 24K
```

Here `1K = 1,024` token positions. These are schematic token ranges; actual K/V planes, page padding, alignment, and ring wrap determine byte addresses. A smaller ring serves bounded waves. After the final readers release a range, its ring pages can carry another layer's data.

The controller uses the sum of page-padded live extents, rather than reserving a ring for every request. A slot's logical generation headroom is a scheduler allowance; it does not require an equally sized empty gap between live histories in VRAM. Packing does not create a concatenated host history or allow attention across requests.

#### How prefill and decode execute

Compatible prefill chunks from different slots are packed into the same native batch. The GPU processes their token rows through batched operations, with sequence-specific positions and masks. With a 256-token microbatch budget, two eligible slots can contribute 128 tokens each. Their total prompt lengths can differ; completed chunks are preserved as later chunks are scheduled.

During decode, the target processes query rows from the selected slots together. The shared transport prepares their combined per-layer KV working set, while attention views keep each request's readable ranges separate. Proposal lengths can differ by slot, so aggregate throughput depends on both useful batching and the amount of KV that must move. It is not the single-slot rate multiplied by the slot count.

#### Direct page attention in V3.2

During batched decode, an attention layer processes query tokens from the selected slots together. Direct page attention builds a small lookup map from the original history positions to their resident or ring pages. Once the required uploads have completed and those pages are protected from reuse, the attention kernel follows this map and loads/dequantizes KV directly where it lives. One larger attention compute launch covers the operation's selected query rows and history, followed by the native result-combination step. Avoiding gather copies and repeated small launches gives the GPU more work at once.

```text
Direct page attention, inside one layer:
  Make required resident/ring pages ready and hold them
    -> map history positions to those pages
    -> one attention compute launch for the selected slots
    -> combine results, then release ring pages for reuse
```

The native streaming fallback works through smaller ready KV chunks. Fragments that do not match the kernel's contiguous input layout are gathered into temporary storage, and partial attention resumes across successive chunks. Its launch count depends on the KV layout and available chunks.

```text
Native streaming fallback, for the same attention operation:
  Ready KV chunk -> gather fragments if needed -> partial attention
  Next KV chunk  -> gather fragments if needed -> resume attention
  ...            -> combine results
```

The original positions, per-request masks, attention arithmetic and reduction order stay intact. A query from slot A still reads only A's history. Historical KV still streams from RAM when needed; this optimization removes intermediate GPU copies and launch fragmentation.

The path supports Q8V8, Q8V4, and Q4V4 with compatible 256-element-head CUDA attention. Each format's kernels are prepared before arena sizing, and the lookup map reuses existing arena staging space. If the required pages cannot all be held ready or the kernel is incompatible, the reader uses bounded native execution. A cached single-slot continuation can also benefit when earlier parallel work left its attention layout fragmented; a contiguous single-slot history keeps its normal path.

#### Context budgets and reselection

The selected slots' combined histories and reserved generation headroom must fit `--ctx-size`; their execution must also fit the arena and native batch limits. Each request retains its own context limit. Unused context capacity is divided into logical growth allowances for the current selection.

When a slot exhausts its reserved growth allowance, or a selected request finishes or is cancelled, the scheduler re-evaluates the selection. It chooses a fitting subset of the current group with room to progress; growth can reduce how many slots fit. Unfinished slots left out are **parked**, with their histories and state preserved in RAM, and can resume at a later reselection. Parking neither discards history nor finishes a response.

#### Phase scheduling and new arrivals

The scheduler forms a **request group** and serves its work through ordered phases: **image encoding, prefill, then decode**. Arena space is reused at the phase boundaries; image encoding is skipped for text-only groups. A phase finishes its current work before the next begins, rather than switching on a timer.

| Phase | Execution and admission |
| --- | --- |
| Image encoding | Prepare the current group's images before text prefill, using the shared arena. |
| Prefill | Batch tokens from compatible slots within the microbatch budget. A compatible text request in a spare slot can join at a completed microbatch boundary if resources admit it, preserving work already completed. New requests requiring image encoding wait for the next group. |
| Decode | Batch the selected, prepared slots using the aggregate KV layout. New requests wait for the next group; they do not join when a slot becomes free. Already-prepared members parked by selection can resume at a decode reselection boundary. |

For example, if B arrives while A is prefilling, the scheduler can admit B at the next safe boundary and batch subsequent prefill chunks from both. Decode begins after the group's prefill work finishes. If B arrives after decode has started, it waits for the next request group.

Decode reselection changes the active subset within the current group without returning to prefill. Once all group members finish or are cancelled, the scheduler admits the next waiting group. Configuring more slots therefore increases the available concurrency, while context, workspace, and transfer costs determine how many actually execute together.

See [memory infrastructure](DEVICE_MEMORY_INFRASTRUCTURE.md), [consumer roadmap and qualification](DEVICE_MEMORY_CONSUMERS_ROADMAP.md), [MTP roadmap](MTP_ADAPTIVE_KV_ROADMAP.md), [DFlash roadmap](DFLASH2_ADAPTIVE_KV_ROADMAP.md), [mixed DFlash/K4V roadmap](DFLASH2_K4V_ADAPTIVE_KV_ROADMAP.md), and [KV-format qualification](KV_QUANTIZATION_ROADMAP.md) for the detailed contracts and ledgers. The CUDA [copy adapter](ggml/src/ggml-cuda/kv-stream-copy.cu) and [attention adapter](ggml/src/ggml-cuda/fattn.cu) are concrete porting references, not portable kernels.

---

## Upstream llama.cpp README

# llama.cpp

![llama.cpp](https://raw.githubusercontent.com/ggml-org/llama-brand/refs/heads/master/logo/svg/cover/llama-cpp/cover-llama-cpp-dark.svg)

<div align="center">

<b>LLM inference in C/C++</b>

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Release](https://img.shields.io/github/v/release/ggml-org/llama.cpp?color=brightgreen)](https://github.com/ggml-org/llama.cpp/releases?q=tag:v1)
[![Nightly](https://img.shields.io/github/v/release/ggml-org/llama.cpp?label=nightly&filter=b*&color=orange)](https://github.com/ggml-org/llama.cpp/releases?q=b)
[![Server](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/server.yml?label=Server)](https://github.com/ggml-org/llama.cpp/actions/workflows/server.yml)
[![Docker](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/docker.yml?label=Docker)](https://github.com/ggml-org/llama.cpp/actions/workflows/docker.yml)
[![Winget](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/winget.yml?label=Winget)](https://github.com/ggml-org/llama.cpp/actions/workflows/winget.yml)

[v1.0.0](https://huggingface.co/blog/ggml-org/llama-cpp-v1) / [ggml](https://github.com/ggml-org/ggml) / [ops](https://github.com/ggml-org/llama.cpp/blob/master/docs/ops.md) / [maintainer PRs](https://github.com/ggml-org/llama.cpp/pulls?q=is%3Apr%20is%3Aopen%20draft%3AFalse%20(author%3Asanmai%20OR%20author%3Argerganov%20OR%20author%3AKitaitiMakoto%20OR%20author%3Adanbev%20OR%20author%3Aaldehir%20OR%20author%3Amax-krasnyansky%20OR%20author%3ACISC%20OR%20author%3Aggerganov%20OR%20author%3Aam17an%20OR%20author%3Ajhen0409%20OR%20author%3Abartowski1182%20OR%20author%3Anikwen%20OR%20author%3Ahipudding%20OR%20author%3Aravi9%20OR%20author%3AServeurpersoCom%20OR%20author%3Athelittlefireman%20OR%20author%3Apwilkin%20OR%20author%3Areeselevine%20OR%20author%3Angxson%20OR%20author%3Ajeffbolznv%20OR%20author%3Amarty1885%20OR%20author%3A0cc4m%20OR%20author%3ATitaniumtown%20OR%20author%3Aangt%20OR%20author%3AIMbackK%20OR%20author%3Aarthw%20OR%20author%3AJohannesGaessler%20OR%20author%3AORippler%20OR%20author%3Aruixiang63%20OR%20author%3Axctan%20OR%20author%3AmasterFoad%20OR%20author%3Aallozaur%20OR%20author%3AAndreas-Krebbel%20OR%20author%3Ayomaytk%20OR%20author%3Aaendk%20OR%20author%3Awine99%20OR%20author%3Agaugarg-nv%20OR%20author%3Ataronaeo%20OR%20author%3Aforforever73%20OR%20author%3Achaxu01%20OR%20author%3Alhez%20OR%20author%3AAlekseiNikiforovIBM%20OR%20author%3Anetrunnereve%20OR%20author%3Afairydreaming%20OR%20author%3Aynankani)%20sort%3Aupdated-desc) / [dev stats](https://github.com/ggml-org/llama.cpp-dev) / [lib llama API](https://github.com/ggml-org/llama.cpp/issues/9289) / [llama-server REST API](https://github.com/ggml-org/llama.cpp/issues/9291)

</div>

## Description

The main goal of `llama.cpp` is to enable LLM (and MLLM) inference with minimal setup and state-of-the-art performance on a wide range of hardware - locally and in the cloud.

The `llama.cpp` project is built on top of the [ggml](https://github.com/ggml-org/ggml) library.

## Quick start

A few options to get `llama.cpp` installed on your machine:

```bash
# curl
curl -LsSf https://llama.app/install.sh | sh

# powershell
irm https://llama.app/install.ps1 | iex
```

- Visit https://llama.app and follow the instructions
- Run with Docker - see our [Docker documentation](docs/docker.md)
- Download pre-built binaries from the [releases page](https://github.com/ggml-org/llama.cpp/releases)
- Build from source by cloning this repository - check out [our build guide](docs/build.md)

Once installed:

```sh
# Download and run a model directly from Hugging Face
llama cli -hf ggml-org/Qwen3.5-0.8B-GGUF

# Launch OpenAI-compatible API server
llama serve -hf ggml-org/Qwen3.5-0.8B-GGUF
```

<table align="center">
    <tr>
        <td align="center" width=50%>
            <img width="1310" height="888" alt="VLM session with `llama cli`" src="https://github.com/user-attachments/assets/88726b48-1713-48aa-a525-95a02e78afc4" />
            <i>VLM session with <b>llama cli</b></i>
        </td>
        <td align="center">
            <img width="1392" height="958" alt="Llama Chat, the built-in chat app, against `llama serve` running Qwen 3.6" src="https://github.com/user-attachments/assets/b402f972-2e32-4def-8771-8d849f08cf2e" />
            <i>Llama Chat, the built-in chat app, against <b>llama serve</b></i>
        </td>
    </tr>
<table>

## Documentation

#### Tools

- [cli](tools/cli/README.md)
- [completion](tools/completion/README.md)
- [server](tools/server/README.md)
- [Text-to-speech (TTS) models](docs/multimodal/tts.md)
- [GBNF grammars](grammars/README.md)

#### Development

- [How to build](docs/build.md)
- [Running on Docker](docs/docker.md)
- [Build on Android](docs/android.md)
- [Multi-GPU usage](docs/multi-gpu.md)
- [Device memory infrastructure](DEVICE_MEMORY_INFRASTRUCTURE.md)
- [Adaptive KV streaming and MTP integration](MTP_ADAPTIVE_KV_ROADMAP.md)
- [Performance troubleshooting](docs/development/token_generation_performance_tips.md)
- [GGML tips & tricks](https://github.com/ggml-org/llama.cpp/wiki/GGML-Tips-&-Tricks)
- [XCFramework](docs/xcframework.md)
- [Completions](docs/completions.md)
- [Models](docs/models.md)
- [Release process](docs/release.md)

## Contributing

- Contributors can open PRs
- Collaborators will be invited based on contributions
- Maintainers can push to branches in the `llama.cpp` repo and merge PRs into the `master` branch
- Any help with managing issues, PRs and projects is very appreciated!
- Read the [CONTRIBUTING.md](CONTRIBUTING.md) for more information

## Acknowledgements

- [yhirose/cpp-httplib](https://github.com/yhirose/cpp-httplib) - Single-header HTTP server, used by `llama-server` - MIT license
- [nothings/stb](https://github.com/nothings/stb) - Single-header image format decoder, used by multimodal subsystem - Public domain
- [nlohmann/json](https://github.com/nlohmann/json) - Single-header JSON library, used by various tools/examples - MIT License
- [mackron/miniaudio](https://github.com/mackron/miniaudio) - Single-header audio format decoder, used by multimodal subsystem - Public domain
- [sheredom/subprocess.h](https://github.com/sheredom/subprocess.h) - Single-header process launching solution for C and C++ - Public domain
