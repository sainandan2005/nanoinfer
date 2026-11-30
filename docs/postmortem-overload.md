# Postmortem: overload was invisible because the admission queue was unbounded

**Status:** fixed in `nanoinfer/serving/engine.py`, `nanoinfer/api/app.py`; load
shedding is now covered by tests and by `bench/loadtest_openloop.py`.
**Severity:** high for anyone deploying this as a service. The engine itself was
correct; the *failure mode* was silent, which is worse than a crash for a serving
system.

## Summary

`Engine.add_request` accepted every request into an unbounded waiting queue. A
server offered more load than its KV pool could serve therefore kept accepting
work, pushed latency up without limit, and only failed requests later — after the
client had already committed a connection and a timeout budget. Clients saw
"slow", not "overloaded", so no backoff or rerouting could kick in.

The fix is a bounded admission queue (`EngineConfig.max_waiting_requests`, default
64) that rejects with **429 + `Retry-After`** at admission, plus a rejection
counter and a CLI flag. It is measured by a new open-loop load harness that offers
traffic at a fixed rate instead of the closed-loop "N clients" pattern (which
hides overload by construction: a slow server simply gets fewer requests).

## How it was found

Not in production — this project has no production traffic. It came out of the
serving review and is now reproducible:

* `bench/loadtest_openloop.py` schedules Poisson arrivals at an offered rate,
  streams responses to measure TTFT, samples `/stats` while load is applied, and
  checks for KV-block leaks after the drain.
* Two identical runs against a deliberately undersized pool (8 KV blocks, 4
  concurrent sequences, 24-token outputs, offered 4 req/s for 8 s) differ only in
  whether admission is bounded.

## Before / after (measured)

| | unbounded queue (`--max-waiting-requests 0`) | bounded queue (default) |
|---|---|---|
| offered → arrived | 24 → 24 | 24 → 24 |
| completed | 24 (all accepted) | 18 completed, **6 × 429** |
| server max waiting queue | 10 | 5 |
| latency p50 / p95 | 4,125 / 6,392 ms | 3,120 / 4,089 ms |
| TTFT p50 / p95 | 2,171 / 4,504 ms | 1,013 / 1,926 ms |
| KV blocks live after drain | 0 (no leak) | 0 (no leak) |
| rejection metric | 0 | 6 |

Raw JSON: [`bench/results/loadtest_unbounded.json`](../bench/results/loadtest_unbounded.json)
and [`bench/results/loadtest_bounded.json`](../bench/results/loadtest_bounded.json).

The unbounded run accepted every request and got *worse* on every latency metric
while returning no overload signal; the bounded run shed 25% of the offered work
explicitly and halved p95 latency and TTFT for the work it kept.

## Root cause

`Engine.add_request` only failed requests that were invalid at parse time (empty
prompt, context too long). Capacity was enforced later, inside the scheduler
(admission control and preemption). Between those two points there was no bound on
the queue, so the engine's own admission logic could never say "no" to a client.

The deeper mistake is conceptual: **accepting a request is a promise to attempt
it**, and an unbounded queue lets a server make that promise without limit. The
scheduler's admission control was doing the right thing for *runnable* work, but
it cannot throttle arrivals because arrivals happen above it, in the API layer.

## What went right

* Queue depth was already a gauge (`nanoinfer_num_waiting`), so the symptom was
  observable — it just was not alertable or actionable by a client.
* KV accounting held: both runs returned to zero *live* blocks after the drain
  (the three blocks still counted are prefix-cache entries, which is the cache
  doing its job; the harness now distinguishes live vs cached).
* Cancellation already released blocks before this change, and that stayed true.

## What went wrong

* No client-visible overload signal: 100% of requests were accepted while the
  server was already saturated.
* Failures that happened after admission surfaced as a stream error frame or a
  4xx/5xx, not as a retryable "slow down" — so a client could not distinguish
  "your request is bad" from "the server is full".
* `/healthz` reported `ok` while the queue grew. It reports engine-loop errors and
  KV usage, not queue saturation.

## Actions

Done in this change:

* bounded waiting queue with 429 + `Retry-After` (`EngineOverloaded`,
  `max_waiting_requests`, `overload_retry_after_s`, CLI flags);
* `nanoinfer_rejected_requests_total{reason}`, `num_rejected` in `/stats`, and
  `max_waiting_requests` exposed in stats;
* engine + API regression tests (queue-full, 429 header, both streaming and
  non-streaming paths);
* the open-loop harness and both committed JSON artifacts.

Follow-ups completed in the ops-polish pass:

* **mid-generation capacity failures now return 503 + `Retry-After`** (the
  streaming path still carries the error frame because its 200-class response was
  already sent — documented in the API section of `architecture.md`);
* **wait-time-based shedding**: `max_queue_wait_s` estimates the wait from recent
  step time and queue depth, and rejects with 429 before the pure depth bound when
  the engine is slow (regression-tested with an injected EWMA);
* **per-client rate limiting** is available opt-in (`--rate-limit-rps`), an
  in-memory IP-keyed token bucket;
* **alert rules** ship in `deploy/prometheus/nanoinfer-alerts.yml` (shedding,
  backlog, KV saturation, preemption rate, scheduler errors, p95 TTFT).

Still open:

* per-client limiting is per-process and has no identity/quota model; a gateway or
  API-key quota belongs in front of this server;
* `Retry-After` is a fixed estimate, and the wait estimate ignores the request's
  own prefill/decode time;
* no autoscaling signal is exposed beyond the metrics (queue age, KV pressure).

## Lessons

1. Closed-loop load tests cannot find overload bugs — they adapt to the server.
   Offer a rate, not a client count.
2. "Accepted" is a promise. If a server cannot estimate whether it can keep the
   promise, it needs a bound and a retryable rejection, not a longer queue.
3. A latency regression with no error signal is the hardest failure to route
   around, because every layer above it looks healthy.
