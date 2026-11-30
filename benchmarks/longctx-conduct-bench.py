#!/usr/bin/env python3
"""Long-context prefill/decode sweep through conduct's model endpoint.

One point = one cold prefill (unique nonce, so the prefix cache misses) followed
by N warm repeats of the identical request (prefix cache hit, so only decode is
measured). The corpus is the frozen article file the README table uses.

Usage:
  python3 benchmarks/longctx-conduct-bench.py --tag mtp5-ngram \
      --contexts 40000,80000,120000,160000 --warm-runs 3

The server must already run the configuration under test; --list prints the
active model's arguments so the log records it.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
import urllib.request
import uuid
from pathlib import Path

DEFAULT_URL = "http://192.168.0.2:8100"
DEFAULT_CORPUS = "benchmarks/data/online-articles-262144-words.txt"
DEFAULT_MODEL = "Qwen3.8-27B"

# The sandbox exports HTTP_PROXY for egress; urllib's no_proxy handling misses
# host:port entries, so talk to the endpoint directly.
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def post(url, payload, timeout):
    body = json.dumps(payload).encode()
    request = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    with OPENER.open(request, timeout=timeout) as response:
        return json.load(response)


def get(url, timeout=30):
    with OPENER.open(url, timeout=timeout) as response:
        return json.load(response)


def chat(url, model, prompt, max_tokens, timeout):
    return post(url + "/v1/chat/completions", {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": False,
    }, timeout)


def measure(url, model, prompt, max_tokens, timeout):
    reply = chat(url, model, prompt, max_tokens, timeout)
    timings = reply.get("timings", {})
    usage = reply.get("usage", {})
    details = usage.get("prompt_tokens_details") or {}
    steps = int(timings.get("predicted_n", 0)) - int(timings.get("draft_n_accepted", 0))
    predicted = int(timings.get("predicted_n", 0))
    return {
        "prompt_n": int(timings.get("prompt_n", 0)),
        "cached_n": int(details.get("cached_tokens", 0)),
        "prompt_ms": float(timings.get("prompt_ms", 0.0)),
        "prompt_tok_s": 1000.0 / float(timings.get("prompt_per_token_ms", 1.0) or 1.0),
        "predicted_n": predicted,
        "steps": steps,
        "ms_per_step": float(timings.get("predicted_ms", 0.0)) / steps if steps else 0.0,
        "tokens_per_step": predicted / steps if steps else 0.0,
        "tok_s": float(timings.get("predicted_per_second", 0.0)),
        "draft_n": int(timings.get("draft_n", 0)),
        "draft_accepted": int(timings.get("draft_n_accepted", 0)),
        "acceptance": (int(timings.get("draft_n_accepted", 0)) / int(timings.get("draft_n", 1)))
                      if timings.get("draft_n") else 0.0,
        "finish": reply.get("choices", [{}])[0].get("finish_reason", ""),
        "text_head": (reply.get("choices", [{}])[0].get("message", {}).get("content", "") or "")[:120],
    }


def corpus_text(path, words):
    text = Path(path).read_text(encoding="utf-8")
    parts = text.split()
    return " ".join(parts[:words])


def calibrate(url, model, corpus, timeout):
    """Words per token on this corpus, from a small probe."""
    # unique nonce: a cached prefix would report a tiny prompt_n and skew the ratio
    probe = f"[calibrate {uuid.uuid4().hex[:12]}]\n\n" + corpus_text(corpus, 4000)
    reply = chat(url, model, probe, 1, timeout)
    prompt_n = int(reply["timings"]["prompt_n"])
    ratio = prompt_n / 4000.0
    print(f"calibration: 4000 words -> {prompt_n} prompt tokens ({ratio:.3f} tokens/word)", flush=True)
    return ratio


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--corpus", default=DEFAULT_CORPUS)
    parser.add_argument("--contexts", default="40000,80000,120000,160000")
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--warm-runs", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=3600.0)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--out", default=None)
    parser.add_argument("--list", action="store_true", help="print the active model arguments and exit")
    parser.add_argument("--smoke", action="store_true", help="one short request, then exit")
    args = parser.parse_args()

    url = args.url.rstrip("/")
    if args.list:
        models = get(url + "/v1/models")
        for entry in models.get("data", []):
            status = entry.get("status") or {}
            print(json.dumps({"id": entry.get("id"), "args": status.get("args")}, indent=2))
        return 0

    if args.smoke:
        result = measure(url, args.model, "Reply with exactly: ok", 16, 120)
        print(json.dumps(result, indent=2))
        return 0

    contexts = [int(value) for value in args.contexts.split(",") if value.strip()]
    ratio = calibrate(url, args.model, args.corpus, 300.0)
    out_path = Path(args.out or f"benchmarks/results/{time.strftime('%Y-%m-%d')}-longctx-{args.tag}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    results = {"tag": args.tag, "url": url, "model": args.model, "max_tokens": args.max_tokens,
               "warm_runs": args.warm_runs, "tokens_per_word": ratio, "points": []}

    for target in contexts:
        words = int(target / ratio)
        nonce = uuid.uuid4().hex[:12]
        prompt = f"[session {nonce}]\n\n" + corpus_text(args.corpus, words)
        print(f"\n=== {args.tag} target {target} ({words} words) ===", flush=True)

        cold = measure(url, args.model, prompt, args.max_tokens, args.timeout)
        print(f"cold  prompt_n={cold['prompt_n']} cached={cold['cached_n']} "
              f"prefill={cold['prompt_tok_s']:.1f} tok/s "
              f"ms/step={cold['ms_per_step']:.2f} tok/step={cold['tokens_per_step']:.2f} "
              f"acc={cold['acceptance']:.3f} ({cold['draft_accepted']}/{cold['draft_n']})", flush=True)

        warm = []
        for run in range(args.warm_runs):
            point = measure(url, args.model, prompt, args.max_tokens, args.timeout)
            warm.append(point)
            print(f"warm{run + 1} prompt_n={point['prompt_n']} cached={point['cached_n']} "
                  f"ms/step={point['ms_per_step']:.2f} tok/step={point['tokens_per_step']:.2f} "
                  f"tok/s={point['tok_s']:.2f} acc={point['acceptance']:.3f} "
                  f"({point['draft_accepted']}/{point['draft_n']}) {point['finish']}", flush=True)

        steps = [p["ms_per_step"] for p in warm if p["steps"]]
        per_step = [p["tokens_per_step"] for p in warm if p["steps"]]
        rates = [p["tok_s"] for p in warm if p["steps"]]
        accepts = [p["acceptance"] for p in warm if p["draft_n"]]
        results["points"].append({
            "target": target,
            "words": words,
            "cold": cold,
            "warm": warm,
            "median": {
                "prompt_n": cold["prompt_n"],
                "prefill_tok_s": cold["prompt_tok_s"],
                "ms_per_step": statistics.median(steps) if steps else 0.0,
                "tokens_per_step": statistics.median(per_step) if per_step else 0.0,
                "tok_s": statistics.median(rates) if rates else 0.0,
                "acceptance": statistics.median(accepts) if accepts else 0.0,
            },
        })
        out_path.write_text(json.dumps(results, indent=2) + "\n")
        print(f"saved {out_path}", flush=True)

    print(f"\n=== {args.tag} summary ===")
    print("| context | prompt tokens | prefill tok/s | ms/step | tokens/step | decode tok/s | acceptance |")
    print("| ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for point in results["points"]:
        median = point["median"]
        print(f"| {point['target'] // 1000}k | {median['prompt_n']} | {median['prefill_tok_s']:.1f} | "
              f"{median['ms_per_step']:.2f} | {median['tokens_per_step']:.2f} | "
              f"{median['tok_s']:.2f} | {median['acceptance']:.3f} |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
