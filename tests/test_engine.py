"""Engine integration tests over a tiny random model (no checkpoint needed)."""

from __future__ import annotations

import queue
import re
import threading
import time

import pytest
from helpers import greedy_params, make_engine, tiny_config, tiny_engine_config

from nanoinfer.cache.blocks import OutOfMemory
from nanoinfer.serving.engine import EngineError, EngineOverloaded
from nanoinfer.serving.request import ErrorEvent, FinishEvent, FinishReason, TokenEvent
from nanoinfer.serving.sampler import SamplingParams


def collect(engine, prompt, params, timeout=30.0):
    """Run one request to completion, returning (token ids, finish event)."""
    events = queue.Queue()
    engine.add_request(prompt, params, sink=events.put)
    tokens = []
    deadline = time.perf_counter() + timeout
    while True:
        remaining = deadline - time.perf_counter()
        if remaining <= 0:
            raise AssertionError("request did not finish in time")
        event = events.get(timeout=remaining)
        if isinstance(event, TokenEvent):
            tokens.append(event.token_id)
        elif isinstance(event, FinishEvent):
            return tokens, event
        elif isinstance(event, ErrorEvent):
            raise EngineError(event.message)


def test_generate_returns_exact_token_count(engine):
    tokens, finish = collect(engine, [1, 2, 3, 4], greedy_params(max_tokens=5))
    assert len(tokens) == 5
    assert finish.finish_reason == FinishReason.LENGTH.value


def test_concurrent_requests_all_finish(engine):
    """Four requests of very different prompt lengths, all in flight at once."""
    results = {}
    done = threading.Semaphore(0)

    def sink_for(name):
        def sink(event):
            if isinstance(event, TokenEvent):
                results.setdefault(name, []).append(event.token_id)
            elif isinstance(event, (FinishEvent, ErrorEvent)):
                results.setdefault(name, [])
                results[f"{name}:done"] = event
                done.release()
        return sink

    prompts = {
        "short": [1, 5, 9, 12],
        "long": list(range(20, 100)),
        "medium": list(range(3, 40)),
    }
    for name, prompt in prompts.items():
        engine.add_request(prompt, greedy_params(max_tokens=4), sink=sink_for(name))
    for _ in prompts:
        assert done.acquire(timeout=30), "a request never finished"
    for name in prompts:
        assert len(results[name]) == 4
        assert isinstance(results[f"{name}:done"], FinishEvent)


def test_seeded_requests_are_reproducible(engine_config, model_config):
    prompts = [1, 2, 3, 4, 5]
    outputs = []
    for _ in range(2):
        engine = make_engine(config=model_config, engine_config=engine_config, seed=5, start=True)
        try:
            params = SamplingParams(temperature=0.9, top_p=0.95, max_tokens=6, seed=123, ignore_eos=True)
            tokens, _ = collect(engine, prompts, params)
            outputs.append(tokens)
        finally:
            engine.stop()
    assert outputs[0] == outputs[1]


def test_stop_token_id_ends_generation(engine):
    """Pick a token the model likes, then require it to stop there."""
    first_tokens, _ = collect(engine, [1, 2, 3, 4], greedy_params(max_tokens=1))
    stop_id = first_tokens[0]
    params = SamplingParams(temperature=0.0, max_tokens=10, stop_token_ids=frozenset({stop_id}), ignore_eos=True)
    tokens, finish = collect(engine, [1, 2, 3, 4], params)
    assert tokens[0] == stop_id
    assert len(tokens) == 1
    assert finish.finish_reason == FinishReason.STOP.value


def test_abort_frees_kv_blocks(model_config):
    """With prefix caching off, an abort must return every block to the pool."""
    engine_config = tiny_engine_config(enable_prefix_caching=False)
    engine = make_engine(config=model_config, engine_config=engine_config, seed=1, start=True)
    try:
        events = queue.Queue()
        request = engine.add_request(list(range(60)), greedy_params(max_tokens=64), sink=events.put)
        deadline = time.perf_counter() + 10
        while engine.allocator.num_used_blocks == 0 and time.perf_counter() < deadline:
            time.sleep(0.005)
        assert engine.allocator.num_used_blocks > 0
        assert engine.abort(request.request_id) is True
        assert engine.allocator.num_used_blocks == 0
        assert engine.abort(request.request_id) is False
    finally:
        engine.stop()


def test_context_overflow_produces_error_event(engine):
    events = queue.Queue()
    engine.add_request(list(range(200)), SamplingParams(max_tokens=100), sink=events.put)
    event = events.get(timeout=10)
    assert isinstance(event, ErrorEvent)
    assert "max_model_len" in event.message


def test_empty_prompt_is_rejected(engine):
    events = queue.Queue()
    engine.add_request([], SamplingParams(max_tokens=4), sink=events.put)
    event = events.get(timeout=5)
    assert isinstance(event, ErrorEvent)


def test_metrics_are_exposed(engine):
    collect(engine, [1, 2, 3], greedy_params(max_tokens=3))
    rendered = engine.metrics.render().decode()
    assert "nanoinfer_requests_total" in rendered
    assert "nanoinfer_generation_tokens_total" in rendered
    assert "nanoinfer_ttft_seconds" in rendered


def test_stats_report_kv_and_scheduler_state(engine):
    collect(engine, [1, 2, 3], greedy_params(max_tokens=2))
    stats = engine.stats()
    for key in ("model", "num_params", "num_steps", "kv_cache_bytes", "num_running", "kv_cache"):
        assert key in stats
    assert stats["kv_cache_bytes"] > 0


def test_ttft_is_measured(engine):
    _, finish = collect(engine, [1, 2, 3], greedy_params(max_tokens=2))
    assert finish.time_to_first_token is not None
    assert finish.time_to_first_token >= 0.0
    assert finish.total_time >= finish.time_to_first_token


def test_prefix_cache_reduces_prefill_work(model_config, engine_config):
    engine = make_engine(config=model_config, engine_config=engine_config, seed=3, start=True)
    try:
        prompt = list(range(40))
        collect(engine, prompt, greedy_params(max_tokens=1))
        first_steps = engine.stats()["num_steps"]
        collect(engine, prompt, greedy_params(max_tokens=1))
        # Second run reuses the cached prefix, so its prefill is one short step.
        assert engine.scheduler.num_prefix_cache_hits >= 1
        assert engine.scheduler.prefix_cache_tokens_saved >= 16
        assert first_steps >= 1
    finally:
        engine.stop()


def test_engine_restart_after_stop(model_config, engine_config):
    engine = make_engine(config=model_config, engine_config=engine_config, seed=1)
    engine.start()
    tokens, _ = collect(engine, [1, 2, 3], greedy_params(max_tokens=2))
    assert len(tokens) == 2
    engine.stop()
    assert not engine.is_running
    engine.start()
    tokens, _ = collect(engine, [1, 2, 3], greedy_params(max_tokens=2))
    assert len(tokens) == 2
    engine.stop()


def test_shared_prompt_between_requests(model_config, engine_config):
    """Two identical prompts in flight at once should not corrupt each other."""
    engine = make_engine(
        config=model_config, engine_config=tiny_engine_config(num_kv_blocks=64), seed=2, start=True
    )
    try:
        prompt = list(range(24))
        results = {}
        done = threading.Semaphore(0)

        def sink_for(name):
            def sink(event):
                if isinstance(event, TokenEvent):
                    results.setdefault(name, []).append(event.token_id)
                elif isinstance(event, (FinishEvent, ErrorEvent)):
                    done.release()
            return sink

        for name in ("a", "b"):
            engine.add_request(prompt, greedy_params(max_tokens=3), sink=sink_for(name))
        assert done.acquire(timeout=30)
        assert done.acquire(timeout=30)
        # Greedy decoding of the same prompt must produce the same tokens.
        assert results["a"] == results["b"]
    finally:
        engine.stop()


# -- prefix-cache publication ordering (blocker regression) -------------------


def test_finishing_request_does_not_publish_an_uncomputed_block(model_config, engine_config):
    """Blocker regression: never share a block whose last K/V row is still missing.

    A request samples a token the moment it is generated, but that token's K/V is
    only written by the *next* forward pass. If the request finishes before that
    step (max_tokens=1, a stop token, or a client disconnect), the block holding
    the uncomputed token must not enter the prefix cache.
    """
    engine = make_engine(config=model_config, engine_config=engine_config, seed=4, start=True)
    try:
        prompt = list(range(15))  # 3 full blocks of 4, plus 3 tokens
        tokens, finish = collect(engine, prompt, greedy_params(max_tokens=1))
        assert len(tokens) == 1
        assert finish.finish_reason == FinishReason.LENGTH.value
        # Only the three blocks the prefill actually computed are shareable; the
        # fourth was filled by the sampled token and never computed.
        assert engine.allocator.num_cached_blocks == 3
    finally:
        engine.stop()


def test_prefix_adoption_is_identical_to_recomputing(model_config, engine_config):
    """Adopting a cached prefix must produce exactly the tokens of a cold engine."""
    prompt = list(range(15))
    cached = make_engine(config=model_config, engine_config=engine_config, seed=6, start=True)
    cold = make_engine(
        config=model_config,
        engine_config=tiny_engine_config(enable_prefix_caching=False),
        seed=6,
        start=True,
    )
    try:
        # A finishes right on a block boundary: the token that fills the fourth
        # block is sampled but never computed (see the test above).
        first, _ = collect(cached, prompt, greedy_params(max_tokens=1))
        shared = prompt + first  # 16 tokens = 4 full blocks
        follow = shared + [5, 6, 7, 8, 9]  # 21 tokens: adoption must not back off

        cached_tokens, _ = collect(cached, follow, greedy_params(max_tokens=4))
        cold_tokens, _ = collect(cold, follow, greedy_params(max_tokens=4))
        assert cached_tokens == cold_tokens
        assert cached.scheduler.prefix_cache_tokens_saved > 0
    finally:
        cached.stop()
        cold.stop()


def test_ignore_eos_is_honoured(model_config, engine_config):
    """Mutation coverage: the default tiny config has no EOS ids, so a dropped
    ``ignore_eos`` check would pass the rest of the suite unnoticed."""
    probe = make_engine(config=model_config, engine_config=engine_config, seed=9, start=True)
    try:
        first, _ = collect(probe, [1, 2, 3, 4], greedy_params(max_tokens=1))
    finally:
        probe.stop()
    eos_id = first[0]

    engine = make_engine(
        config=tiny_config(eos_token_ids=(eos_id,)), engine_config=engine_config, seed=9, start=True
    )
    try:
        tokens, finish = collect(
            engine, [1, 2, 3, 4], SamplingParams(temperature=0.0, max_tokens=8)
        )
        assert tokens == [eos_id]
        assert finish.finish_reason == FinishReason.STOP.value

        tokens, finish = collect(
            engine,
            [1, 2, 3, 4],
            SamplingParams(temperature=0.0, max_tokens=8, ignore_eos=True),
        )
        assert len(tokens) == 8
        assert finish.finish_reason == FinishReason.LENGTH.value
    finally:
        engine.stop()


def test_blas_thread_policy_picks_by_forward_size():
    """Decode-sized passes use the decode count; prefill-sized ones use prefill."""
    engine = make_engine(start=False)
    engine.configure_blas_threads(decode=2, prefill=7, prefill_min_tokens=128)
    assert engine.threads_for_tokens(1) == 2
    assert engine.threads_for_tokens(127) == 2
    assert engine.threads_for_tokens(128) == 7
    assert engine.threads_for_tokens(4096) == 7
    stats = engine.stats()
    for key in ("blas_threads_decode", "blas_threads_prefill", "blas_thread_switches"):
        assert key in stats


def test_engine_switches_threads_between_prefill_and_decode(model_config):
    """A long prompt must actually trigger the prefill policy and switch back."""
    engine_config = tiny_engine_config(
        num_kv_blocks=128,
        max_model_len=256,
        max_num_batched_tokens=256,
        prefill_chunk_size=256,
    )
    engine = make_engine(config=model_config, engine_config=engine_config, seed=4, start=True)
    try:
        engine.configure_blas_threads(decode=1, prefill=2, prefill_min_tokens=128)
        tokens, _ = collect(engine, list(range(200)), greedy_params(max_tokens=2))
        assert len(tokens) == 2
        stats = engine.stats()
        # Prefill pass (200 rows) then decode pass (1 row): at least two switches.
        assert stats["blas_thread_switches"] >= 2
        assert stats["blas_threads_active"] == 1
    finally:
        engine.stop()


def test_queue_full_sheds_load_with_retry_hint():
    """Overload is a rejection, not an unbounded queue and a later surprise."""
    engine = make_engine(start=False)
    engine.config.max_waiting_requests = 2
    engine.config.overload_retry_after_s = 3.0
    engine.add_request([1, 2, 3], greedy_params(max_tokens=1))
    engine.add_request([4, 5, 6], greedy_params(max_tokens=1))
    with pytest.raises(EngineOverloaded) as info:
        engine.add_request([7, 8, 9], greedy_params(max_tokens=1))
    assert info.value.retry_after == 3.0
    assert "max_waiting_requests=2" in str(info.value)
    assert engine.stats()["num_rejected"] == 1

    # 0 disables the bound, which is the pre-fix behaviour (useful in tests, not
    # recommended for a server).
    engine.config.max_waiting_requests = 0
    engine.add_request([7, 8, 9], greedy_params(max_tokens=1))
    assert engine.stats()["num_rejected"] == 1


def test_scheduler_errors_are_counted_not_hidden():
    """A step-loop exception must be visible (stats + metric), not swallowed silently."""
    engine = make_engine(start=False)
    engine.scheduler.schedule = lambda: (_ for _ in ()).throw(RuntimeError("boom"))  # type: ignore[method-assign]
    engine.start()
    try:
        deadline = time.perf_counter() + 5
        while engine.stats()["scheduler_errors"] == 0 and time.perf_counter() < deadline:
            time.sleep(0.01)
        assert engine.stats()["scheduler_errors"] >= 1
        assert "boom" in (engine.stats()["scheduler_last_error"] or "")
        rendered = engine.metrics.render()
        match = re.search(rb"nanoinfer_scheduler_errors_total ([\d.]+)", rendered)
        assert match is not None and float(match.group(1)) >= 1
    finally:
        engine.stop()


def test_wait_time_shedding_rejects_before_the_depth_bound():
    """A bounded queue is not enough: the client-facing statement is wait time."""
    engine = make_engine(start=False)
    engine.config.max_waiting_requests = 0  # depth bound disabled
    engine.config.max_queue_wait_s = 1.0
    engine.config.max_num_seqs = 8
    engine._step_ewma = 0.1  # pretend each step takes 100 ms

    rejected: EngineOverloaded | None = None
    try:
        for _ in range(200):
            engine.add_request([1, 2, 3], greedy_params(max_tokens=1))
    except EngineOverloaded as exc:
        rejected = exc
    assert rejected is not None
    assert "max_queue_wait_s" in str(rejected)
    stats = engine.stats()
    assert stats["num_rejected"] == 1
    assert stats["estimated_queue_wait_s"] >= 1.0
    # The first estimate above the deadline fires well before 200 requests.
    assert len(engine.scheduler.waiting) < 200


def test_kv_growth_failure_is_typed_for_retry(monkeypatch):
    """Post-admission capacity failure is a retryable server condition, not a 4xx."""
    engine = make_engine(start=True)
    try:
        def boom(self, token_id):
            raise OutOfMemory("KV pool exhausted")

        monkeypatch.setattr("nanoinfer.serving.request.Request.record_token", boom)
        with pytest.raises(EngineError) as info:
            engine.generate_text_result([1, 2, 3], greedy_params(max_tokens=2))
    finally:
        engine.stop()
    assert info.value.error_type == "server_overloaded"
    assert "could not grow KV cache" in str(info.value)
