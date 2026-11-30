"""HTTP-level load test: measures the server as clients experience it.

`bench/run_sweep.py` drives the engine in-process, which is the right way to
measure the *runtime*. This script measures the *service*: thread hand-off, JSON
serialisation, SSE framing and TCP all included. Comparing the two is how you find
out whether the HTTP layer or the engine is the bottleneck.

Uses only the standard library (threads + urllib), so it runs anywhere the server
runs.

Usage:
    python examples/http_loadtest.py --requests 16 --concurrency 8 --max-tokens 32
"""

from __future__ import annotations

import argparse
import json
import queue
import statistics
import threading
import time
import urllib.request
from pathlib import Path


def one_request(base_url: str, model: str, prompt: str, max_tokens: int, out: queue.Queue) -> None:
    started = time.perf_counter()
    payload = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0.0,
        }
    ).encode("utf-8")
    request = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=600) as response:
            body = json.loads(response.read())
        elapsed = time.perf_counter() - started
        out.put(("ok", elapsed, body["usage"]["completion_tokens"]))
    except Exception as exc:  # noqa: BLE001 - report every failure kind
        out.put(("error", time.perf_counter() - started, str(exc)))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="HTTP load test for nanoinfer")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", default="smollm2-135m")
    parser.add_argument("--requests", type=int, default=16)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--prompt", default="Explain continuous batching briefly.")
    parser.add_argument(
        "--out",
        default=None,
        help="write a JSON result file (config, throughput, latency percentiles)",
    )
    args = parser.parse_args(argv)

    results: queue.Queue = queue.Queue()
    started = time.perf_counter()
    issued = 0
    in_flight: list[threading.Thread] = []

    while issued < args.requests or in_flight:
        while issued < args.requests and len(in_flight) < args.concurrency:
            thread = threading.Thread(
                target=one_request,
                args=(args.base_url, args.model, args.prompt, args.max_tokens, results),
                daemon=True,
            )
            thread.start()
            in_flight.append(thread)
            issued += 1
        in_flight = [thread for thread in in_flight if thread.is_alive()]
        if in_flight:
            time.sleep(0.005)

    wall = time.perf_counter() - started
    latencies: list[float] = []
    tokens = 0
    errors: list[str] = []
    while not results.empty():
        status, elapsed, detail = results.get()
        if status == "ok":
            latencies.append(elapsed)
            tokens += int(detail)
        else:
            errors.append(str(detail))

    if errors:
        print(f"{len(errors)} request(s) failed, e.g.: {errors[0]}")
    if not latencies:
        return 1

    def pct(values: list[float], q: float) -> float:
        ordered = sorted(values)
        return ordered[min(len(ordered) - 1, round(q * (len(ordered) - 1)))]

    print(f"\n{len(latencies)} requests, concurrency {args.concurrency}, {args.max_tokens} tokens each")
    print(f"wall time            {wall:.2f} s")
    print(f"throughput           {tokens / wall:.1f} output tokens/s")
    print(f"latency mean / p50   {statistics.fmean(latencies) * 1000:.0f} / {pct(latencies, 0.5) * 1000:.0f} ms")
    print(f"latency p95 / max    {pct(latencies, 0.95) * 1000:.0f} / {max(latencies) * 1000:.0f} ms")

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(
            json.dumps(
                {
                    "base_url": args.base_url,
                    "model": args.model,
                    "requests": len(latencies),
                    "concurrency": args.concurrency,
                    "max_tokens": args.max_tokens,
                    "prompt": args.prompt,
                    "errors": len(errors),
                    "wall_seconds": round(wall, 3),
                    "throughput_tok_s": round(tokens / wall, 2),
                    "latency_mean_ms": round(statistics.fmean(latencies) * 1000, 1),
                    "latency_p50_ms": round(pct(latencies, 0.5) * 1000, 1),
                    "latency_p95_ms": round(pct(latencies, 0.95) * 1000, 1),
                    "latency_max_ms": round(max(latencies) * 1000, 1),
                },
                indent=2,
            ),
            encoding="utf-8",
            newline="\n",
        )
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
