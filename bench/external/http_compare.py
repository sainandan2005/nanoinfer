"""HTTP-level comparison: nanoinfer vs llama.cpp on the same box and prompts.

`bench/external/llama_cpp_baseline.md` compared single-stream decode via each
engine's CLI. This harness compares the *servers* over HTTP:

* concurrency levels 1, 4, 8 (aggregate throughput, per-request latency, TTFT);
* long-context prompts (256 and 1024 tokens) for time-to-first-token;
* paired rounds with alternating target order, so machine drift hits all targets;
* every request is a streaming OpenAI chat completion, so TTFT is client-observed.

It talks to already-running servers (it does not start them):

    python bench/external/http_compare.py \
        --target nanoinfer|http://127.0.0.1:8020/v1|smollm2-135m \
        --target llama-q8|http://127.0.0.1:8021/v1|SmolLM2-135M-Instruct-Q8_0.gguf \
        --out bench/external/llama_cpp_http.json

Only the standard library; results are medians over rounds plus every raw sample.
The comparison is honest only if each engine runs at its own tuned settings (see
the notes in `llama_cpp_baseline.md`), and the absolute numbers drift with the
machine — the paired ratios are the stable part.
"""

from __future__ import annotations

import argparse
import json
import statistics
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PROMPT = "List three benefits of continuous batching in LLM serving."
LONG_CONTEXT_CORPUS = (
    "An inference server must schedule requests, manage a KV cache, batch work "
    "across sequences, and return tokens as soon as they are produced. "
)


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round(q * (len(ordered) - 1)))))
    return ordered[index]


def one_request(target: dict, prompt: str, max_tokens: int, timeout: float) -> dict:
    """One streaming chat completion; measures TTFT from the first content delta."""
    body = {
        "model": target["model"],
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "top_p": 1.0,
        "stream": True,
    }
    request = urllib.request.Request(
        target["url"].rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    started = time.perf_counter()
    first: float | None = None
    tokens = 0
    error: str | None = None
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            for raw in response:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data: "):
                    continue
                data = line[len("data: ") :]
                if data == "[DONE]":
                    break
                try:
                    event = json.loads(data)
                except json.JSONDecodeError:
                    continue
                if isinstance(event, dict) and "error" in event:
                    error = str(event["error"])[:200]
                    break
                choices = event.get("choices") or []
                delta = (choices[0].get("delta") or {}) if choices else {}
                if delta.get("content"):
                    if first is None:
                        first = time.perf_counter()
                    tokens += 1
    except urllib.error.HTTPError as exc:
        error = f"HTTP {exc.code}"
    except Exception as exc:  # noqa: BLE001 - timeouts/resets are data
        error = f"{type(exc).__name__}: {exc}"
    finished = time.perf_counter()
    return {
        "ok": error is None,
        "error": error,
        "latency_s": finished - started,
        "ttft_s": None if first is None else first - started,
        "tokens": tokens,
    }


def run_level(
    target: dict, prompt: str, concurrency: int, requests: int, max_tokens: int, timeout: float
) -> dict:
    results: list[dict] = []
    lock = threading.Lock()

    def worker() -> None:
        result = one_request(target, prompt, max_tokens, timeout)
        with lock:
            results.append(result)

    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        for _ in range(requests):
            pool.submit(worker)
    wall = time.perf_counter() - started

    latencies = [result["latency_s"] for result in results]
    ttfts = [result["ttft_s"] for result in results if result["ttft_s"] is not None]
    tokens = sum(result["tokens"] for result in results)
    errors = [result for result in results if not result["ok"]]
    return {
        "requests": len(results),
        "concurrency": concurrency,
        "wall_s": round(wall, 3),
        "throughput_tok_s": round(tokens / wall, 2) if wall else 0.0,
        "tok_per_request": round(tokens / len(results), 2) if results else 0.0,
        "latency_mean_ms": round(1000 * statistics.fmean(latencies), 1) if latencies else 0.0,
        "latency_p50_ms": round(1000 * _percentile(latencies, 0.5), 1),
        "latency_p95_ms": round(1000 * _percentile(latencies, 0.95), 1),
        "ttft_p50_ms": round(1000 * _percentile(ttfts, 0.5), 1) if ttfts else None,
        "ttft_p95_ms": round(1000 * _percentile(ttfts, 0.95), 1) if ttfts else None,
        "errors": len(errors),
        "error_sample": errors[0]["error"] if errors else None,
    }


def parse_target(raw: str) -> dict:
    parts = raw.split("|")
    if len(parts) != 3:
        raise SystemExit(f"--target must be name|base_url|model, got {raw!r}")
    name, url, model = (part.strip() for part in parts)
    return {"name": name, "url": url, "model": model}


def prompt_token_count(target: dict, prompt: str, timeout: float) -> int | None:
    """Token count of a prompt according to the server (one non-streaming request)."""
    body = {
        "model": target["model"],
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 1,
        "temperature": 0.0,
        "stream": False,
    }
    request = urllib.request.Request(
        target["url"].rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read())
        return int(payload.get("usage", {}).get("prompt_tokens", 0)) or None
    except Exception:  # noqa: BLE001 - token count is metadata, not the measurement
        return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--target", action="append", required=True, help="name|base_url|model (repeatable)"
    )
    parser.add_argument("--concurrency", default="1,4,8", help="comma-separated levels")
    parser.add_argument("--requests", type=int, default=24, help="requests per level")
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--long-context", default="256,1024", help="prompt token sizes (0 disables)")
    parser.add_argument(
        "--only",
        choices=["all", "concurrency", "long-context"],
        default="all",
        help="run one half of the comparison (useful when long prompts need a wider context)",
    )
    parser.add_argument("--out", default="bench/external/llama_cpp_http.json")
    args = parser.parse_args(argv)

    targets = [parse_target(raw) for raw in args.target]
    levels = (
        [int(value) for value in args.concurrency.split(",")]
        if args.only in ("all", "concurrency")
        else []
    )
    long_lengths = (
        [int(value) for value in args.long_context.split(",") if int(value) > 0]
        if args.only in ("all", "long-context")
        else []
    )

    # Warm up every target so the first measured request is not load-time.
    for target in targets:
        one_request(target, PROMPT, 8, args.timeout)

    report: dict[str, object] = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "config": {
            "prompt": PROMPT,
            "max_tokens": args.max_tokens,
            "requests_per_level": args.requests,
            "concurrency_levels": levels,
            "rounds": args.rounds,
            "long_context_prompt_tokens": long_lengths,
            "prompt_cache_note": (
                "concurrency runs send the identical prompt every request, so both "
                "servers serve it from their prompt cache after the first request; "
                "long-context runs prepend a per-round nonce so each prefill is cold"
            ),
            "targets": targets,
        },
        "concurrency": {},
        "long_context": {},
    }

    for level in levels:
        per_target: dict[str, list[dict]] = {target["name"]: [] for target in targets}
        for round_index in range(args.rounds):
            order = targets if round_index % 2 == 0 else list(reversed(targets))
            for target in order:
                result = run_level(
                    target, PROMPT, level, args.requests, args.max_tokens, args.timeout
                )
                result["round"] = round_index
                per_target[target["name"]].append(result)
        summary = {}
        for name, rounds in per_target.items():
            summary[name] = {
                "rounds": rounds,
                "median_throughput_tok_s": round(
                    statistics.median([row["throughput_tok_s"] for row in rounds]), 2
                ),
                "median_latency_p50_ms": round(
                    statistics.median([row["latency_p50_ms"] for row in rounds]), 1
                ),
                "median_latency_p95_ms": round(
                    statistics.median([row["latency_p95_ms"] for row in rounds]), 1
                ),
                "median_ttft_p50_ms": round(
                    statistics.median(
                        [row["ttft_p50_ms"] for row in rounds if row["ttft_p50_ms"] is not None]
                    ),
                    1,
                ),
                "total_errors": sum(row["errors"] for row in rounds),
            }
        report["concurrency"][str(level)] = summary
        print(f"\n== concurrency {level} ({args.requests} requests, median of {args.rounds}) ==")
        for name, row in summary.items():
            print(
                f"  {name:<18s} {row['median_throughput_tok_s']:8.1f} tok/s  "
                f"latency p50/p95 {row['median_latency_p50_ms']:7.0f}/{row['median_latency_p95_ms']:7.0f} ms  "
                f"TTFT p50 {row['median_ttft_p50_ms']:7.1f} ms  errors {row['total_errors']}"
            )

    for length in long_lengths:
        base = (LONG_CONTEXT_CORPUS * (length // 4 + 8))[: length * 6]
        per_target = {}
        for target in targets:
            prompt_tokens = prompt_token_count(target, base, args.timeout)
            rows = []
            for round_index in range(args.rounds):
                # Prepend a per-round nonce. Appending would leave the leading blocks
                # unchanged, so the prefix cache would serve them and TTFT would
                # measure a warm cache instead of prefill.
                prompt = f"[round {round_index}] " + base
                rows.append(one_request(target, prompt, 8, args.timeout))
            ttfts = [row["ttft_s"] for row in rows if row["ttft_s"] is not None]
            per_target[target["name"]] = {
                "prompt_chars": len(base),
                "prompt_tokens": prompt_tokens,
                "rounds": [
                    {
                        "ok": row["ok"],
                        "latency_ms": round(1000 * row["latency_s"], 1),
                        "ttft_ms": None if row["ttft_s"] is None else round(1000 * row["ttft_s"], 1),
                        "tokens": row["tokens"],
                        "error": row["error"],
                    }
                    for row in rows
                ],
                "median_ttft_ms": round(1000 * statistics.median(ttfts), 1) if ttfts else None,
                "errors": sum(1 for row in rows if not row["ok"]),
            }
        report["long_context"][str(length)] = per_target
        print(
            f"\n== long-context prompt (~{length} requested tokens; fresh prefix each round) =="
        )
        for name, row in per_target.items():
            print(
                f"  {name:<18s} prompt {row['prompt_tokens']} tok  "
                f"TTFT {row['median_ttft_ms']} ms  errors {row['errors']}"
            )

    print("\nratios use the paired rounds in the JSON; absolute numbers drift with the machine.")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
