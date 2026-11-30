"""Scheduler tests: the decisions, not the maths.

The scheduler is where a serving bug becomes a hung server rather than a wrong
answer, so these tests drive it directly (no model, no threads) and assert on
batch composition.
"""

from __future__ import annotations

import numpy as np
import pytest
from helpers import tiny_engine_config

from nanoinfer.cache.blocks import BlockAllocator, OutOfMemory
from nanoinfer.serving.request import FinishReason, Request, RequestStatus
from nanoinfer.serving.sampler import SamplingParams
from nanoinfer.serving.scheduler import Scheduler


def make_scheduler(allocator=None, **overrides):
    config = tiny_engine_config(**overrides)
    allocator = allocator or BlockAllocator(
        num_blocks=config.num_kv_blocks,
        block_size=config.block_size,
        enable_prefix_caching=config.enable_prefix_caching,
    )
    return Scheduler(config, allocator), allocator


def make_request(tokens, max_tokens=4, request_id=None):
    return Request.create(
        list(tokens), SamplingParams(temperature=0.0, max_tokens=max_tokens, ignore_eos=True),
        request_id=request_id,
    )


def apply_step(scheduler: Scheduler):
    """Mimic what the engine does after a forward pass, without running one."""
    batch = scheduler.schedule()
    if batch is None:
        return None
    for row, request in enumerate(batch.requests):
        request.block_table.num_computed_tokens += batch.num_new_tokens[row]
        # The engine publishes after every forward pass; mirror that here, or the
        # scheduler-only tests would never make anything shareable.
        request.block_table.publish_computed_blocks()
        if request.num_computed_tokens < request.num_tokens or request.is_finished:
            continue
        # Prefill finished: sample a (fake) token, which also appends it to the
        # sequence so the next step is a one-token decode — exactly like the engine.
        request.record_token(1)
        if request.num_output_tokens >= request.sampling_params.max_tokens:
            scheduler.running.remove(request)
            request.finish(FinishReason.LENGTH)
            scheduler.num_finished += 1
    return batch


def drain(scheduler: Scheduler, max_steps: int = 200):
    batches = []
    for _ in range(max_steps):
        batch = apply_step(scheduler)
        if batch is None:
            break
        batches.append(batch)
    return batches


def test_idle_scheduler_returns_none():
    scheduler, _ = make_scheduler()
    assert scheduler.schedule() is None


def test_single_request_is_admitted_and_chunked():
    scheduler, _ = make_scheduler(max_num_batched_tokens=16, prefill_chunk_size=8)
    scheduler.add(make_request(range(20)))
    batch = scheduler.schedule()
    assert batch is not None
    # Prompt is 20 tokens; the first step may only take the chunk size.
    assert batch.num_new_tokens == [8]
    assert batch.requests[0].status is RequestStatus.RUNNING


def test_budget_is_never_exceeded():
    scheduler, _ = make_scheduler(max_num_batched_tokens=10, prefill_chunk_size=10, max_num_seqs=8)
    for index in range(6):
        scheduler.add(make_request(range(20), request_id=f"r{index}"))
    for _ in range(10):
        batch = scheduler.schedule()
        if batch is None:
            break
        assert sum(batch.num_new_tokens) <= 10
        for row, request in enumerate(batch.requests):
            request.block_table.num_computed_tokens += batch.num_new_tokens[row]
            request.block_table.publish_computed_blocks()


def test_concurrency_capped_by_max_num_seqs():
    scheduler, _ = make_scheduler(max_num_seqs=2, max_num_batched_tokens=64)
    for index in range(5):
        scheduler.add(make_request([1, 2, 3, 4], request_id=f"r{index}"))
    batch = scheduler.schedule()
    assert batch is not None
    assert len(batch.requests) == 2


def test_requests_complete_and_blocks_are_returned():
    scheduler, allocator = make_scheduler(max_num_batched_tokens=32, enable_prefix_caching=False)
    for index in range(3):
        scheduler.add(make_request(list(range(6)), max_tokens=3, request_id=f"r{index}"))
    drain(scheduler)
    assert allocator.num_used_blocks == 0
    assert scheduler.num_finished == 3


def test_decode_steps_mix_with_prefill_chunks():
    """A long prompt must not block short sequences from decoding (no head-of-line blocking)."""
    scheduler, _ = make_scheduler(
        max_num_batched_tokens=16, prefill_chunk_size=8, max_num_seqs=4, enable_chunked_prefill=True
    )
    short = make_request([1, 2, 3, 4], max_tokens=5, request_id="short")
    long = make_request(list(range(40)), max_tokens=3, request_id="long")
    scheduler.add(short)
    scheduler.add(long)

    saw_mixed_batch = False
    for _ in range(40):
        batch = apply_step(scheduler)
        if batch is None:
            break
        kinds = set(batch.num_new_tokens)
        if 1 in kinds and any(n > 1 for n in kinds):
            saw_mixed_batch = True
    assert saw_mixed_batch, "expected at least one batch mixing a decode row with a prefill chunk"
    assert short.is_finished and long.is_finished


def test_prompt_plus_max_tokens_beyond_context_is_rejected():
    scheduler, _ = make_scheduler(max_model_len=32)
    request = make_request(list(range(30)), max_tokens=10)
    failures = []
    request.sink = failures.append
    scheduler.add(request)
    scheduler.schedule()
    assert request.is_finished
    assert request.error is not None and "max_model_len" in request.error
    assert failures and failures[0].error_type == "invalid_request_error"


def test_prefix_cache_skips_prefill_tokens():
    scheduler, _ = make_scheduler(max_num_batched_tokens=64, prefill_chunk_size=64)
    prompt = list(range(24))  # 6 full blocks of 4 tokens
    scheduler.add(make_request(prompt, max_tokens=1, request_id="first"))
    drain(scheduler)

    scheduler.add(make_request(prompt, max_tokens=1, request_id="second"))
    batch = scheduler.schedule()
    assert batch is not None
    matched_tokens = batch.requests[0].num_computed_tokens
    assert matched_tokens > 0
    assert batch.num_new_tokens[0] < len(prompt)
    assert scheduler.num_prefix_cache_hits == 1


def test_oversized_prompt_fails_instead_of_hanging():
    """Pool too small for the prompt and nothing running: fail with advice, don't spin."""
    scheduler, _ = make_scheduler(num_kv_blocks=2, block_size=4, max_model_len=1024)
    request = make_request(list(range(64)), max_tokens=1)
    scheduler.add(request)
    assert scheduler.schedule() is None
    assert request.is_finished
    assert request.error is not None and "num-kv-blocks" in request.error


def test_preemption_under_memory_pressure_terminates():
    """Small pool + several long requests must resolve (finish or fail), never hang."""
    scheduler, allocator = make_scheduler(
        num_kv_blocks=6, block_size=4, max_num_seqs=3, max_num_batched_tokens=16,
        prefill_chunk_size=8, enable_prefix_caching=False,
    )
    requests = [
        make_request(list(range(12)), max_tokens=3, request_id=f"r{i}") for i in range(3)
    ]
    for request in requests:
        scheduler.add(request)

    for _ in range(200):
        if not scheduler.has_work():
            break
        apply_step(scheduler)
    assert not scheduler.has_work()
    assert all(r.is_finished for r in requests)
    assert allocator.num_used_blocks == 0


def test_abort_removes_and_frees():
    scheduler, allocator = make_scheduler()
    request = make_request(range(10))
    scheduler.add(request)
    scheduler.schedule()
    assert allocator.num_used_blocks > 0
    removed = scheduler.abort(request.request_id)
    assert removed is request
    assert allocator.num_used_blocks == 0
    assert not scheduler.has_work()


def test_abort_unknown_request_returns_none():
    scheduler, _ = make_scheduler()
    assert scheduler.abort("does-not-exist") is None


def test_out_of_order_arrival_fifo():
    scheduler, _ = make_scheduler(max_num_seqs=1, max_num_batched_tokens=8, prefill_chunk_size=8)
    first = make_request([1, 2, 3, 4], max_tokens=2, request_id="first")
    second = make_request([5, 6, 7, 8], max_tokens=2, request_id="second")
    scheduler.add(first)
    scheduler.add(second)
    batch = scheduler.schedule()
    assert batch is not None and batch.requests[0] is first
    drain(scheduler)
    assert scheduler.num_admitted == 2


def test_stats_shape():
    scheduler, _ = make_scheduler()
    scheduler.add(make_request([1, 2, 3, 4], max_tokens=2))
    scheduler.schedule()
    stats = scheduler.stats()
    for key in ("num_waiting", "num_running", "num_admitted", "num_preemptions", "kv_cache"):
        assert key in stats
    assert isinstance(stats["kv_cache"], dict)
    assert np.isfinite(stats["kv_cache"]["usage"])


def test_admission_oom_replays_a_preempted_requests_generated_tokens():
    """Blocker regression: the rebuilt table must contain prompt *and* generated tokens.

    When admission ran out of KV memory it dropped the request's block table. The
    next attempt rebuilt the table from ``prompt_token_ids`` only, so the sequence
    knew fewer tokens than ``num_tokens`` claimed; ``_build_batch`` then raised
    "wants N tokens but only M are known" on every step and the engine retried the
    same broken state forever (a wedge, not an error).
    """
    scheduler, allocator = make_scheduler(
        num_kv_blocks=3,
        block_size=4,
        max_model_len=1024,
        enable_prefix_caching=False,
    )
    # `hog` occupies the whole pool so the resume request cannot be admitted yet.
    hog = make_request(list(range(8)), max_tokens=8, request_id="hog")
    scheduler.add(hog)
    assert scheduler.schedule() is not None
    hog.block_table.num_computed_tokens = 8
    hog.record_token(7)  # one decoded token: 9 tokens over 3 blocks

    resume = make_request(list(range(8)), max_tokens=4, request_id="resume")
    resume.output_token_ids = [101, 102]  # generated before it was preempted
    scheduler.add(resume)

    # Admission OOM discards the table (it can be rebuilt) but the tokens survive.
    scheduler.schedule()
    assert resume.block_table is None
    assert resume.all_token_ids() == list(range(8)) + [101, 102]

    # Once memory is free the request must be admitted with its full token stream.
    scheduler.abort("hog")
    batch = scheduler.schedule()
    assert batch is not None
    assert batch.requests[0] is resume
    assert batch.num_new_tokens == [10]
    assert batch.batch.input_ids.tolist() == list(range(8)) + [101, 102]


def test_decode_at_block_boundary_reserves_headroom():
    """Mutation coverage for the scheduler's ``+1`` token reservation.

    The reservation exists because a sampled token is appended *after* the
    forward pass: if that token fills a new block and no block was reserved, the
    append raises OutOfMemory mid-step, where the engine can only fail the
    request. With the reservation the scheduler learns about the shortfall before
    the forward pass and preempts or fails the request cleanly. Deleting the
    ``+1`` must fail this test.
    """
    scheduler, allocator = make_scheduler(
        num_kv_blocks=3,  # exactly 12 tokens
        block_size=4,
        max_num_seqs=1,
        max_num_batched_tokens=8,
        prefill_chunk_size=8,
        enable_prefix_caching=False,
    )
    request = make_request(list(range(8)), max_tokens=10, request_id="boundary")
    scheduler.add(request)
    try:
        for _ in range(20):
            if not scheduler.has_work():
                break
            apply_step(scheduler)
    except OutOfMemory as exc:  # pragma: no cover - only on the mutation
        pytest.fail(f"block-boundary decode raised inside the step: {exc}")

    assert request.is_finished
    assert request.error is not None and "num-kv-blocks" in request.error
    assert allocator.num_used_blocks == 0
