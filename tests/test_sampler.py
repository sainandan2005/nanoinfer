"""Sampler tests.

Sampling bugs are nasty: they do not crash, they just produce text that is quietly
wrong (too repetitive, too random, non-reproducible). Each test pins one rule.
"""

from __future__ import annotations

import numpy as np
import pytest

from nanoinfer.serving.sampler import Sampler, SamplingParams


@pytest.fixture()
def sampler():
    return Sampler(vocab_size=8, seed=0)


def logits_for(token_id: int, vocab: int = 8, bonus: float = 10.0) -> np.ndarray:
    logits = np.zeros(vocab, dtype=np.float32)
    logits[token_id] = bonus
    return logits


def test_greedy_picks_argmax(sampler):
    params = SamplingParams(temperature=0.0)
    assert sampler.sample(logits_for(3), params) == 3


def test_greedy_ignores_rng(sampler):
    params = SamplingParams(temperature=0.0)
    rng = np.random.default_rng(999)
    assert sampler.sample(logits_for(5), params, rng=rng) == 5


def test_temperature_zero_is_greedy_property(sampler):
    assert SamplingParams(temperature=0.0).is_greedy
    assert not SamplingParams(temperature=0.1).is_greedy


def test_top_k_restricts_support(sampler):
    params = SamplingParams(temperature=1.0, top_k=1, seed=1)
    rng = np.random.default_rng(0)
    logits = np.zeros(8, dtype=np.float32)
    logits[2] = 5.0
    logits[6] = 4.0
    seen = {sampler.sample(logits, params, rng=rng) for _ in range(50)}
    assert seen == {2}


def test_top_k_two_can_pick_either(sampler):
    params = SamplingParams(temperature=1.0, top_k=2, seed=1)
    rng = np.random.default_rng(0)
    logits = np.zeros(8, dtype=np.float32)
    logits[2] = 5.0
    logits[6] = 4.9
    seen = {sampler.sample(logits, params, rng=rng) for _ in range(200)}
    assert seen <= {2, 6}
    assert seen == {2, 6}


def test_top_p_keeps_at_least_one_token(sampler):
    """The most likely token can exceed p on its own; the nucleus must still be non-empty."""
    params = SamplingParams(temperature=1.0, top_p=0.01)
    rng = np.random.default_rng(0)
    logits = np.zeros(8, dtype=np.float32)
    logits[4] = 20.0
    seen = {sampler.sample(logits, params, rng=rng) for _ in range(50)}
    assert seen == {4}


def test_top_p_truncates_long_tail(sampler):
    params = SamplingParams(temperature=1.0, top_p=0.5)
    rng = np.random.default_rng(0)
    logits = np.array([3.0, 2.9, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    seen = {sampler.sample(logits, params, rng=rng) for _ in range(200)}
    assert seen <= {0, 1}


def test_min_p_filters_by_relative_probability(sampler):
    params = SamplingParams(temperature=1.0, min_p=0.5)
    rng = np.random.default_rng(0)
    logits = np.array([10.0, 9.9, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    seen = {sampler.sample(logits, params, rng=rng) for _ in range(200)}
    assert seen <= {0, 1}


def test_repetition_penalty_demotes_positive_logits(sampler):
    logits = np.zeros(8, dtype=np.float32)
    logits[3] = 4.0
    penalised = sampler.apply_repetition_penalty(logits.copy(), [3], 2.0)
    assert penalised[3] == pytest.approx(2.0)
    assert logits[3] == pytest.approx(4.0)  # input untouched


def test_repetition_penalty_promotes_negative_logits(sampler):
    logits = np.zeros(8, dtype=np.float32)
    logits[3] = -4.0
    penalised = sampler.apply_repetition_penalty(logits.copy(), [3], 2.0)
    assert penalised[3] == pytest.approx(-8.0)


def test_repetition_penalty_changes_greedy_choice(sampler):
    logits = np.array([5.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    params = SamplingParams(temperature=0.0, repetition_penalty=4.0)
    assert sampler.sample(logits.copy(), params, history=[]) == 0
    assert sampler.sample(logits.copy(), params, history=[0]) == 1


def test_seed_makes_sampling_reproducible(sampler):
    params = SamplingParams(temperature=1.5, top_p=0.9, seed=42)
    logits = np.arange(8, dtype=np.float32) / 3.0
    first = [sampler.sample(logits, params, rng=sampler.make_rng(params)) for _ in range(10)]
    second = [sampler.sample(logits, params, rng=sampler.make_rng(params)) for _ in range(10)]
    assert first == second


def test_unseeded_requests_get_distinct_streams(sampler):
    params = SamplingParams(temperature=1.0)
    rng_a = sampler.make_rng(params)
    rng_b = sampler.make_rng(params)
    draws_a = [sampler.sample(np.zeros(8, dtype=np.float32), params, rng=rng_a) for _ in range(5)]
    draws_b = [sampler.sample(np.zeros(8, dtype=np.float32), params, rng=rng_b) for _ in range(5)]
    assert draws_a != draws_b


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"temperature": -1.0}, "temperature"),
        ({"top_p": 0.0}, "top_p"),
        ({"top_p": 1.5}, "top_p"),
        ({"top_k": 0}, "top_k"),
        ({"max_tokens": 0}, "max_tokens"),
        ({"repetition_penalty": 0.0}, "repetition_penalty"),
        ({"min_p": 1.0}, "min_p"),
    ],
)
def test_invalid_params_rejected(kwargs, message):
    with pytest.raises(ValueError, match=message):
        SamplingParams(**kwargs)


def test_all_masked_falls_back_to_uniform(sampler):
    """A fully -inf vector must not produce NaN probabilities or an IndexError."""
    params = SamplingParams(temperature=1.0, top_k=2)
    logits = np.full(8, -np.inf, dtype=np.float32)
    token = sampler.sample(logits, params, rng=np.random.default_rng(0))
    assert 0 <= token < 8


# -- fast truncation path vs exact path --------------------------------------
class _GridRng:
    """Deterministic stand-in for a Generator: returns a fixed sequence of values."""

    def __init__(self, values: list[float]) -> None:
        self._values = values
        self._index = 0

    def random(self) -> float:  # noqa: D401 - duck-typed Generator API
        value = self._values[self._index % len(self._values)]
        self._index += 1
        return value


GRID = [(index + 0.5) / 2000 for index in range(2000)]


def _mass_by_token(sampler, logits, params, exact: bool) -> dict[int, float]:
    """Empirical mass per token, via inverse-CDF over a fixed u grid.

    Deterministic and flake-free: `u` samples the unit interval uniformly, so the
    fraction of grid points mapping to a token equals that token's probability up to
    grid resolution (1/2000). This compares *distributions*, which is what the fast
    path promises to preserve -- the two paths cumulate in different orders
    (vocabulary order vs descending probability), so token-for-token equality would
    be the wrong assertion.

    The exact path is entered through ``_sample_full``, which expects scores that
    have already been temperature-scaled (exactly what ``sample`` does before
    dispatching), so the reference must apply the same preprocessing.
    """
    counts: dict[int, int] = {}
    rng = _GridRng(GRID)
    for _ in GRID:
        if exact:
            scores = logits.astype(np.float32, copy=True) / np.float32(params.temperature)
            token = sampler._sample_full(scores, params, rng)
        else:
            token = sampler.sample(logits.copy(), params, rng=rng)
        counts[token] = counts.get(token, 0) + 1
    return {token: count / len(GRID) for token, count in counts.items()}


@pytest.mark.parametrize(
    "params",
    [
        SamplingParams(temperature=0.9, top_k=50),
        SamplingParams(temperature=0.9, top_p=0.9),
        SamplingParams(temperature=0.7, min_p=0.4),
        SamplingParams(temperature=1.0, top_k=40, top_p=0.85),
    ],
)
def test_fast_path_matches_exact_distribution(sampler, params):
    rng = np.random.default_rng(3)
    # Peaked logits: the nucleus comfortably fits inside the 512-token candidate set.
    logits = (rng.standard_normal(4096) * 4.0).astype(np.float32)
    fast = _mass_by_token(sampler, logits, params, exact=False)
    exact = _mass_by_token(sampler, logits, params, exact=True)

    assert set(fast) == set(exact), "fast path changed which tokens are reachable"
    for token, mass in exact.items():
        assert fast[token] == pytest.approx(mass, abs=2.0 / len(GRID))


def test_fast_path_falls_back_when_nucleus_exceeds_candidates(sampler, monkeypatch):
    """A near-uniform 4096-token distribution needs a nucleus wider than 512 tokens."""
    calls: list[int] = []
    original = sampler._sample_full

    def spy(scores, params, rng):
        calls.append(1)
        return original(scores, params, rng)

    monkeypatch.setattr(sampler, "_sample_full", spy)
    logits = np.zeros(4096, dtype=np.float32)
    logits[0] = 0.05  # barely peaked: the top-p nucleus spans thousands of tokens
    params = SamplingParams(temperature=1.0, top_p=0.95)
    sampler.sample(logits, params, rng=np.random.default_rng(0))
    assert calls, "expected the exact path when the nucleus exceeds the candidate set"


def test_min_p_is_exact_without_falling_back(sampler, monkeypatch):
    """min_p is applied to globally normalised probabilities, so it never needs the slow path."""
    calls: list[int] = []
    original = sampler._sample_full

    def spy(scores, params, rng):
        calls.append(1)
        return original(scores, params, rng)

    monkeypatch.setattr(sampler, "_sample_full", spy)
    rng = np.random.default_rng(5)
    logits = (rng.standard_normal(4096) * 2.0).astype(np.float32)
    sampler.sample(logits, SamplingParams(temperature=1.0, min_p=0.1), rng=np.random.default_rng(0))
    assert not calls, "min_p over global probabilities is already exact"


def test_fast_path_does_not_fall_back_when_provably_exact(sampler, monkeypatch):
    """A peaked distribution with top_p inside the candidates must use the fast path."""
    calls: list[int] = []
    original = sampler._sample_full

    def spy(scores, params, rng):
        calls.append(1)
        return original(scores, params, rng)

    monkeypatch.setattr(sampler, "_sample_full", spy)
    rng = np.random.default_rng(3)
    logits = (rng.standard_normal(4096) * 4.0).astype(np.float32)
    sampler.sample(logits, SamplingParams(temperature=0.9, top_p=0.9), rng=np.random.default_rng(0))
    assert not calls, "peaked top_p must be handled by the candidate path"


def test_fast_path_support_is_exactly_top_k(sampler):
    rng = np.random.default_rng(11)
    logits = rng.standard_normal(8192).astype(np.float32)
    params = SamplingParams(temperature=1.0, top_k=20)
    expected = set(np.argsort(-logits)[:20].tolist())
    mass = _mass_by_token(sampler, logits, params, exact=False)
    assert set(mass) == expected
