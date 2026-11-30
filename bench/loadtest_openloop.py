"""Open-loop load test: offered rate, queue behaviour, load shedding, block leaks.

Closed-loop clients (`--concurrency N`) can hide overload: a slow server simply
gets fewer requests, so latency looks stable while the queue grows. Real traffic
arrives at a rate the server does not control. This harness schedules arrivals as
a Poisson process at a fixed offered rate, keeps a bounded number of client
requests in flight, and records:

* per-request status, latency, TTFT and token count;
* client-side backlog when the in-flight cap is hit (a traffic spike, not a
  server verdict);
* periodic `/stats` samples: waiting queue, running sequences, KV usage,
  rejections and scheduler errors;
* whether KV blocks return to baseline after the drain (block-leak check).

Only the standard library, so it runs anywhere the server runs.

Typical overload experiment (small KV pool so the queue must overflow):

    # authoritative path: bounded admission queue sheds with 429 + Retry-After
    python -m nanoinfer.cli serve --model-dir models/smollm2-135m \
        --num-kv-blocks 8 --max-model-len 256 --max-waiting-requests 4 --port 8012
    python bench/loadtest_openloop.py --base-url http://127.0.0.1:8012/v1 \
        --rate 6 --duration 12 --out bench/results/loadtest_bounded.json

    # pre-fix behaviour: unbounded queue accepts everything and fails later
    python -m nanoinfer.cli serve ... --max-waiting-requests 0 --port 8013
    python bench/loadtest_openloop.py --base-url http://127.0.0.1:8013/v1 \
        --rate 6 --duration 12 --out bench/results/loadtest_unbounded.json
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round(q * (len(ordered) - 1)))))
    return ordered[index]


def _chat_payload(model: str, prompt: str, max_tokens: int, stream: bool) -> dict:
    return {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": stream,
    }


def one_request(base_url: str, payload: dict, timeout: float, *, stream: bool) -> dict:
    """Send one request, timing the first streamed token when possible."""
    base = base_url.rstrip("/")
    endpoint = f"{base}/chat/completions"
    request = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    started = time.perf_counter()
    first_token: float | None = None
    tokens = 0
    status = 0
    error: str | None = None
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            status = response.status
            if stream:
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
                        error = str(event["error"])
                        break
                    choices = event.get("choices") or []
                    if choices and (choices[0].get("delta") or {}).get("content"):
                        if first_token is None:
                            first_token = time.perf_counter()
                        tokens += 1
            else:
                body = json.loads(response.read())
                tokens = int(body.get("usage", {}).get("completion_tokens", 0))
    except urllib.error.HTTPError as exc:
        status = exc.code
        try:
            error = exc.read().decode("utf-8", errors="replace")[:200]
        except Exception:  # noqa: BLE001 - best effort
            error = str(exc)
    except Exception as exc:  # noqa: BLE001 - timeouts, resets, disconnects
        error = f"{type(exc).__name__}: {exc}"
    finished = time.perf_counter()
    return {
        "status": status,
        "ok": error is None and status == 200,
        "latency_s": finished - started,
        "ttft_s": None if first_token is None else first_token - started,
        "tokens": tokens,
        "error": error,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", default="smollm2-135m")
    parser.add_argument("--rate", type=float, default=4.0, help="offered requests per second")
    parser.add_argument("--duration", type=float, default=15.0, help="arrival window (seconds)")
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--max-inflight", type=int, default=256)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--prompt", default="Explain continuous batching in one sentence.")
    parser.add_argument("--no-stream", action="store_true", help="non-streaming mode")
    parser.add_argument(
        "--out", default="bench/results/loadtest.json", help="JSON result path"
    )
    args = parser.parse_args(argv)

    stream = not args.no_stream
    payload = _chat_payload(args.model, args.prompt, args.max_tokens, stream)
    stats_url = args.base_url.rstrip("/").removesuffix("/v1") + "/stats"

    lock = threading.Lock()
    results: list[dict] = []
    backlog_drops = 0
    server_samples: list[dict] = []
    stop_sampling = threading.Event()
    inflight = 0

    def record(result: dict) -> None:
        nonlocal inflight
        with lock:
            results.append(result)
            inflight -= 1

    def worker() -> None:
        try:
            record(one_request(args.base_url, payload, args.timeout, stream=stream))
        except Exception as exc:  # noqa: BLE001 - never leak a worker thread
            record({"status": 0, "ok": False, "latency_s": 0.0, "ttft_s": None,
                    "tokens": 0, "error": f"worker: {exc}"})

    def sampler() -> None:
        while not stop_sampling.is_set():
            try:
                with urllib.request.urlopen(stats_url, timeout=5) as response:
                    body = json.loads(response.read())
                kv = body.get("kv_cache", {})
                server_samples.append(
                    {
                        "t": time.perf_counter(),
                        "waiting": body.get("num_waiting", 0),
                        "running": body.get("num_running", 0),
                        "kv_used": kv.get("used_blocks", 0),
                        "kv_blocks": kv.get("num_blocks", 0),
                        "rejected": body.get("num_rejected", 0),
                        "scheduler_errors": body.get("scheduler_errors", 0),
                    }
                )
            except Exception:  # noqa: BLE001 - server may be saturated
                pass
            stop_sampling.wait(0.15)

    def fetch_stats() -> dict:
        try:
            with urllib.request.urlopen(stats_url, timeout=5) as response:
                return json.loads(response.read())
        except Exception:  # noqa: BLE001
            return {}

    rng = random.Random(20261130)
    before = fetch_stats()
    sampling_thread = threading.Thread(target=sampler, daemon=True)
    sampling_thread.start()
    started = time.perf_counter()
    arrivals = 0
    threads: list[threading.Thread] = []
    while True:
        now = time.perf_counter()
        elapsed = now - started
        if elapsed >= args.duration:
            break
        with lock:
            at_cap = inflight >= args.max_inflight
        if at_cap:
            backlog_drops += 1
        else:
            with lock:
                inflight += 1
            arrivals += 1
            thread = threading.Thread(target=worker, daemon=True)
            thread.start()
            threads.append(thread)
        # Poisson arrivals: exponential inter-arrival time at the offered rate.
        time.sleep(rng.expovariate(max(args.rate, 1e-6)))
    offered = arrivals + backlog_drops
    for thread in list(threads):
        thread.join(timeout=args.timeout + 5)
    wall = time.perf_counter() - started

    # Drain: give the server a moment to finish queue work, then check for leaks.
    drain_deadline = time.perf_counter() + 30
    after: dict = {}
    while time.perf_counter() < drain_deadline:
        after = fetch_stats()
        if after.get("num_waiting", 0) == 0 and after.get("num_running", 0) == 0:
            break
        time.sleep(0.25)
    stop_sampling.set()
    sampling_thread.join(timeout=2)

    with lock:
        finished = list(results)
    statuses: dict[str, int] = {}
    for result in finished:
        key = str(result["status"])
        statuses[key] = statuses.get(key, 0) + 1
    ok = [result for result in finished if result["ok"]]
    latencies = [result["latency_s"] for result in finished]
    ttfts = [result["ttft_s"] for result in finished if result["ttft_s"] is not None]
    tokens = sum(result["tokens"] for result in finished)
    errors = [result["error"] for result in finished if result["error"]]

    summary = {
        "config": {
            "base_url": args.base_url,
            "model": args.model,
            "offered_rate_per_s": args.rate,
            "duration_s": args.duration,
            "max_tokens": args.max_tokens,
            "stream": stream,
            "max_inflight": args.max_inflight,
            "prompt": args.prompt,
        },
        "offered": offered,
        "arrived": arrivals,
        "client_backlog_dropped": backlog_drops,
        "completed": len(finished),
        "ok": len(ok),
        "statuses": statuses,
        "errors_sample": errors[:5],
        "error_count": len(errors),
        "throughput_tok_s": round(tokens / wall, 2) if wall else 0.0,
        "achieved_req_s": round(arrivals / wall, 2) if wall else 0.0,
        "wall_s": round(wall, 2),
        "latency_mean_ms": round(1000 * statistics.fmean(latencies), 1) if latencies else 0.0,
        "latency_p50_ms": round(1000 * _percentile(latencies, 0.5), 1),
        "latency_p95_ms": round(1000 * _percentile(latencies, 0.95), 1),
        "ttft_p50_ms": round(1000 * _percentile(ttfts, 0.5), 1) if ttfts else None,
        "ttft_p95_ms": round(1000 * _percentile(ttfts, 0.95), 1) if ttfts else None,
        "server": {
            "max_waiting": max((row["waiting"] for row in server_samples), default=0),
            "max_running": max((row["running"] for row in server_samples), default=0),
            "max_kv_used": max((row["kv_used"] for row in server_samples), default=0),
            "kv_blocks": max((row["kv_blocks"] for row in server_samples), default=0),
            "rejected_total": after.get("num_rejected", 0),
            "scheduler_errors": after.get("scheduler_errors", 0),
        },
        "block_leak_check": {
            # Blocks held only by the prefix cache are expected to outlive the
            # requests that created them; only *live* (uncached) blocks indicate a
            # leak after the drain.
            "kv_used_before": before.get("kv_cache", {}).get("used_blocks", 0),
            "kv_used_after": after.get("kv_cache", {}).get("used_blocks", 0),
            "kv_cached_after": after.get("kv_cache", {}).get("cached_blocks", 0),
            "kv_live_after": after.get("kv_cache", {}).get("used_blocks", 0)
            - after.get("kv_cache", {}).get("cached_blocks", 0),
            "leaked": (
                after.get("kv_cache", {}).get("used_blocks", 0)
                - after.get("kv_cache", {}).get("cached_blocks", 0)
                > before.get("kv_cache", {}).get("used_blocks", 0)
            ),
        },
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")

    print(
        f"offered {offered} ({args.rate}/s for {args.duration:g}s), arrived {arrivals}, "
        f"client backlog {backlog_drops}"
    )
    print(f"statuses: {statuses}")
    print(
        f"ok {len(ok)}/{len(finished)}  throughput {summary['throughput_tok_s']} tok/s  "
        f"latency p50/p95 {summary['latency_p50_ms']}/{summary['latency_p95_ms']} ms"
    )
    if summary["ttft_p50_ms"] is not None:
        print(f"TTFT p50/p95 {summary['ttft_p50_ms']}/{summary['ttft_p95_ms']} ms")
    print(
        f"server max waiting {summary['server']['max_waiting']}, "
        f"rejected {summary['server']['rejected_total']}, "
        f"kv peak {summary['server']['max_kv_used']}/{summary['server']['kv_blocks']}"
    )
    print(
        f"block leak: {summary['block_leak_check']['kv_used_before']} -> "
        f"{summary['block_leak_check']['kv_used_after']} "
        f"({'LEAK' if summary['block_leak_check']['leaked'] else 'ok'})"
    )
    print(f"wrote {out}")
    return 0 if not summary["block_leak_check"]["leaked"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
