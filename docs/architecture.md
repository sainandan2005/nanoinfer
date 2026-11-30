# Architecture

nanoinfer is a decoder-only LLM inference server with no ML framework underneath.
It loads a Hugging Face checkpoint, tokenizes, runs a transformer forward pass in
NumPy, manages KV memory as a paged block pool, batches requests continuously, and
serves the OpenAI wire format.

```
                    ┌──────────────────────────────────────────────────────────┐
   HTTP / SSE  ───► │ api/app.py          OpenAI-compatible routes, streaming,  │
                    │                     cancellation, stop-string buffering  │
                    └───────────────┬──────────────────────────────────────────┘
                                    │ add_request(prompt_ids, SamplingParams, sink)
                    ┌───────────────▼──────────────────────────────────────────┐
                    │ serving/engine.py   one thread: schedule → forward →     │
                    │                     sample → emit events → update metrics│
                    └───────┬──────────────────────────┬───────────────────────┘
                            │                          │
              ┌─────────────▼───────────┐   ┌──────────▼──────────────────────┐
              │ serving/scheduler.py    │   │ nn/model.py  LlamaModel.forward │
              │ continuous batching,    │   │ RMSNorm · RoPE · GQA · SwiGLU   │
              │ chunked prefill,        │   │ flat ragged batch, KV write     │
              │ admission, preemption   │   └──────────┬──────────────────────┘
              └─────────────┬───────────┘              │
                            │                          │ paged_attention()
              ┌─────────────▼───────────┐   ┌──────────▼──────────────────────┐
              │ cache/blocks.py         │   │ nn/attention.py                 │
              │ BlockAllocator,         │   │ chunked online-softmax attention│
              │ refcounts, prefix cache │   │ over the block table            │
              └─────────────┬───────────┘   └──────────┬──────────────────────┘
                            │                          │
                    ┌───────▼──────────────────────────▼──────┐
                    │ cache/kv_cache.py  (layer, slot, kvh, d) │
                    └──────────────────────────────────────────┘
```

Supporting modules: `safetensors.py` (format reader), `weights.py` (HF → engine
tensor mapping), `tokenizer/` (byte-level BPE, chat templates, streaming
detokenizer), `serving/sampler.py`, `metrics.py`, `blas.py`, `cli.py`.

## 1. One flat batch, not N sequences

The scheduler hands the model a **ragged batch**: all new tokens from all
sequences laid end to end, plus `cu_seqlens` describing who owns which slice.

```
sequences:  A: [a0 a1 a2 a3]  (prefill, 4 new)      B: [b0]  (decode, 1 new)
input_ids:  [ a0 a1 a2 a3  b0 ]
cu_seqlens: [ 0            4   5 ]
slot_index: row A -> [11,12,13,14,   27,28,29,30]      (paged, non-contiguous)
            row B -> [4, 5, 9, 10,  41]
seq_lens:   [ 4, 5 ]
```

Every projection, MLP and norm then runs **once** over the whole batch. This is
the single most important performance decision in the project: it turns ~200 tiny
per-sequence calls into ~200 batch-sized calls, and it is why a hand-written NumPy
engine reaches tens of tokens/second instead of single digits.

Attention cannot be a single matmul because sequences have different lengths, so
`paged_attention` loops over rows. Each row gathers K/V through its block table,
reshapes queries to `(kv_heads, group_size, q_len, head_dim)` for GQA broadcasting,
and walks keys in chunks with an online softmax. The loop is over `batch_size`
(≤ 32), not over tokens.

## 2. Request lifecycle

```
add_request ──► WAITING ──schedule()──► RUNNING(prefill chunks)──► RUNNING(decode)
                   ▲                        │                          │
                   │                  preemption                eos/length/abort
                   └────────────────────────┘                          │
                                                                        ▼
                                                                   FINISHED
```

* A **prefill** row contributes `min(remaining_prompt, budget, chunk_size)` tokens
  and produces no output token until the prompt is fully computed.
* A **decode** row contributes exactly one token: the one sampled at the end of
  the previous step.
* Sampling happens in the engine immediately after a forward pass, for rows whose
  prompt is complete. The sampled token is appended to the sequence, which turns
  the next step into a decode for that row.

`ForwardBatch.seq_lens` is the *post-step* length, so a token always attends to
its own key (already written) and never to later keys (masked).

## 3. KV memory

Storage is `(num_layers, num_slots, num_kv_heads, head_dim)` where
`slot = block_id * block_size + offset`.

The layer axis is not optional. A layer-less pool silently works inside a single
forward pass — every layer rewrites all the new tokens before attending — and then
corrupts every *subsequent* pass, because the cached history holds the last
layer's K/V. That bug was found by the incremental-decode test in
`tests/test_numerics.py`; the test exists because of it.

Three things the paging buys:

| Without paging | With paging |
|---|---|
| reserve `max_model_len` per request (95% waste on short chats) | allocate one 16-token block at a time |
| no sharing between requests | full blocks shared by content hash |
| freeing a sequence is a bookkeeping nightmare | `refcount--`, O(#blocks) |

Prefix sharing hashes a block together with its *parent block's* hash. Hashing the
block's own tokens alone would let two different prefixes containing a common
suffix share KV, which corrupts attention silently. `register_prefix` also refuses
to hand back a sequence's *entire* prompt: the KV cache stores keys/values, not
hidden states, so a sequence with nothing left to compute has no logits to sample
from and would hang. It backs off one block instead.

A block is published to the prefix cache only when its K/V has actually been
written — `BlockTable.publish_computed_blocks()`, called by the engine after every
forward pass, publishes blocks covered by `num_computed_tokens`. Publishing when
the token *ids* fill a block is wrong because a sampled token exists one step
before its K/V does: the last slot would still be zeros (or hold another
sequence's data), and an adopting request skips recomputing exactly that token.
That bug shipped once and corrupted logits on prefix hits; the regression tests
are listed in §7.

## 4. Scheduling

`Scheduler.schedule()` builds one iteration:

1. **Running sequences first.** Each continues its prefill chunk or decodes one
   token. Before scheduling, capacity is reserved for `num_tokens + 1` so the
   sampled token can always be appended without failing mid-step.
2. **Admit waiting sequences** while token budget and `max_num_seqs` allow. A
   request is admitted only if its prompt (plus the +1 token) fits in the pool;
   otherwise the scheduler waits for memory rather than thrashing.
3. **Total tokens** across the batch never exceeds `max_num_batched_tokens`.

When the pool cannot grow a running sequence, the scheduler preempts the newest
running sequence that is not already part of this batch, then retries. Preemption
releases blocks and returns the sequence to the front of the waiting queue with
its token ids intact — resumption is a *recompute*, not a swap, and the prefix
cache usually gives it a head start. If nothing else can be preempted, the
sequence preempts itself rather than crashing.

Two invariants are load-bearing and tested:
* a running sequence always has uncomputed tokens or a freshly sampled one
  (otherwise the scheduler fails it loudly instead of asking for a nonexistent
  position);
* a request appears in `waiting` at most once (a stale-iterator bug once
  duplicated a preempted request and ran it twice).

Admission has two **bounds**: a depth bound (`max_waiting_requests`, default 64)
and a client-facing wait bound (`max_queue_wait_s`, default 30 s, estimated from
recent step time and queue depth). Beyond either, `EngineOverloaded` is raised and
the API answers **429 + `Retry-After`**. Without this, an overloaded server
accepted every request, grew a queue it could not serve, and only failed work
later — the failure mode is measured and written up in
[postmortem-overload.md](postmortem-overload.md).

## 5. Engine threading

One thread owns the model, KV cache and scheduler. It loops
`schedule → forward → sample → emit`, and sleeps 2 ms only when idle.

* NumPy releases the GIL inside BLAS, so HTTP/SSE handling overlaps the forward
  pass.
* The scheduler never sees an `await`, so a step can never be interleaved halfway
  through mutating KV state.
* Requests emit events through a caller-supplied `sink` callable; the API layer
  passes one that hops onto the asyncio loop, while benchmarks pass a plain
  `queue.put`. The engine has no knowledge of HTTP or tokenizers.
* Exceptions from a step are counted, logged, exposed through `/stats`
  (`scheduler_errors`, `scheduler_last_error`), `/healthz` (status flips to
  `degraded`) and `nanoinfer_scheduler_errors_total`, and the loop backs off 10 ms
  instead of retrying a broken state at 100% CPU. A swallowed exception once let a
  scheduler bug spin silently while requests never progressed.
* **BLAS thread count is chosen per forward pass**, not for the process lifetime:
  decode-sized batches use 2 threads, prefill-sized ones (≥128 new tokens) use up
  to 8, because a measured `(4,576)@(576,1536)` matmul is 8x slower at 12 threads
  while a `(1024,576)` matmul is faster with more (ADR-10). The switch happens on
  phase changes only, so the limit-setting cost is not paid every step.

## 6. API layer

`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/healthz`, `/stats`,
`/metrics`. Streaming uses SSE (`data: {...}\n\n`, terminated by `data: [DONE]`).

Two subtleties:

* **Cancellation.** If the client disconnects, ASGI raises `CancelledError` inside
  the generator; the handler aborts the request so KV blocks are freed at once.
  Without this, an abandoned request burns cache until its token limit.
* **Stop strings.** `stop=["\n\n"]` can span token boundaries, so it cannot be
  enforced by the engine alone. Single-token stops are passed to the sampler as
  `stop_token_ids` (cheap early exit); the API layer additionally buffers the last
  `len(stop)-1` characters so a partial match never leaks into the stream, and the
  detokenizer is flushed on finish so streamed text equals non-streamed text.

Overload is a first-class response, not a generic 500: a full admission queue or
an over-deadline wait returns **429** with `Retry-After` on both streaming and
non-streaming endpoints (the SSE path rejects before the stream starts, so the
client gets a status code rather than an error frame), and a request that is
admitted and then loses KV capacity returns **503** with `Retry-After`.
`nanoinfer_rejected_requests_total{reason}` counts rejections (`queue_full`,
`queue_wait`, `rate_limited`). An opt-in in-memory IP-keyed token bucket
(`--rate-limit-rps`) limits per-client abuse; alert rules for all of this ship in
`deploy/prometheus/nanoinfer-alerts.yml`.

## 7. Failure modes encoded as tests

Every bug found during development is now a regression test, because each one was
invisible to "does it produce text?" checks:

| Bug | Symptom | Test |
|---|---|---|
| KV pool lacked a layer axis | chunked prefill/decode produced garbage; single-pass looked fine | `test_incremental_decode_matches_oneshot` |
| prefix cache returned a whole prompt | request hung forever (0 tokens to compute) | `test_prefix_cache_never_reuses_whole_prompt` |
| prefix block published before its K/V existed | adopting requests read zeros/stale slots; max abs logit error ~2.3 with sigma ~2.5 | `test_appending_a_token_does_not_publish_its_block`, `test_finishing_request_does_not_publish_an_uncomputed_block`, `test_prefix_adoption_is_identical_to_recomputing` |
| admission OOM rebuilt the table from the prompt only | every later step raised "wants N tokens but only M are known"; engine retried forever | `test_admission_oom_replays_a_preempted_requests_generated_tokens` |
| admission reserved no +1 headroom | `OutOfMemory` while appending the first sampled token | `test_decode_at_block_boundary_reserves_headroom` |
| preempting while iterating `running` | same request queued twice and run twice | `test_preemption_under_memory_pressure_terminates` |
| `time.monotonic()` on Windows | every latency measurement quantised to 15.6 ms | manual: TTFT showed 0.0 |
| Qwen2 QKV bias dropped | fluent-looking gibberish | weights tests + `docs/design-decisions.md` ADR-8 |
| BLAS thread oversubscription | up to 8x slower per decode-sized matmul (12 threads vs 2); prefill-sized matmuls prefer the opposite | `nanoinfer/blas.py`, `bench/results/microbench_blas.csv` |
| RoPE rotation sign flipped | passes every self-consistency test; only a reference formula catches it | `test_rope_matches_literal_reference`, `test_rope_attention_score_depends_only_on_relative_position` |
| `ignore_eos` ignored | a real model would stop early; the tiny test config has no EOS ids | `test_ignore_eos_is_honoured` |
| scheduler exceptions swallowed | a wedged request looked healthy on `/healthz` | `test_scheduler_errors_are_counted_not_hidden` |
| unbounded admission queue | overloaded server accepted everything; latency grew with no client signal | `test_queue_full_returns_429_with_retry_after`, `test_queue_full_sheds_load_with_retry_hint`, `docs/postmortem-overload.md` |
| one BLAS thread policy for both phases | long-prompt TTFT left ~14% on the table; 12 threads also hurt 256-token prefill | `bench/diagnostics/blas_policy.py`, `bench/results/blas_policy.csv` |
| int8 wired into the engine as a "quantized mode" (avoided) | would have been slower on CPU and dishonest about the win | ADR-16, `bench/diagnostics/quantization.py` |

## 8. What changes on a GPU

The scheduler, block allocator, prefix cache, samplers and API are
device-independent: they manipulate integers and small structs. Only
`nn/model.py` and `nn/attention.py` would be replaced.

* `paged_attention`'s gather through the block table becomes the kernel's own
  indexing (FlashAttention-style), removing the copy that costs this CPU engine
  real time on long contexts.
* fp32 NumPy ops become fused fp16/bf16 ops with tensor cores; the LM head no
  longer dominates decode traffic.
* Continuous batching already gives near-linear throughput scaling here only
  until the matmuls become compute-bound; on a GPU the knee moves much further
  out, which is why batch sizes of 256+ are normal there.

That seam is deliberate: a second backend (PyTorch/CUDA) would implement the same
two methods and inherit the entire serving stack.
