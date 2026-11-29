"""Token sampling.

The sampler is where an inference server's *output* quality is decided, and it is
surprisingly easy to get subtly wrong. The rules implemented here follow the
OpenAI-compatible conventions used by vLLM and HF so that results are comparable:

* **temperature** scales logits *before* any truncation (``logits / T``), with
  ``T == 0`` short-circuiting to greedy. Dividing *after* top-k would make the
  truncation acceptance depend on temperature, which is not what users expect.
* **top_k** keeps the ``k`` highest logits; **top_p** (nucleus) keeps the
  smallest set whose cumulative probability reaches ``p`` — always at least one
  token, since the top token can exceed ``p`` on its own.
* **min_p** keeps tokens at least ``min_p * max_prob`` likely (a relative floor
  that adapts to how peaked the distribution is, unlike top_p which is absolute).
* **repetition_penalty** divides positive logits and multiplies negative ones for
  tokens already in the context (Keskar et al., 2019). The asymmetric treatment
  matters: multiplying all logits would *promote* negative ones.

Every request owns its own ``numpy`` Generator. Seeding per request (rather than
sharing one global RNG) means a request with ``seed=42`` produces the same tokens
regardless of what else the server is doing, which is what makes the determinism
test in ``tests/test_engine.py`` meaningful.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

_NEG_INF = np.float32(-np.inf)


@dataclass(frozen=True)
class SamplingParams:
    """Decoding knobs, mirroring the OpenAI API plus the common extras."""

    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = -1
    min_p: float = 0.0
    repetition_penalty: float = 1.0
    max_tokens: int = 256
    stop: tuple[str, ...] = ()
    stop_token_ids: frozenset[int] = field(default_factory=frozenset)
    seed: int | None = None
    ignore_eos: bool = False

    def __post_init__(self) -> None:
        if self.temperature < 0.0:
            raise ValueError("temperature must be >= 0")
        if not 0.0 < self.top_p <= 1.0:
            raise ValueError("top_p must be in (0, 1]")
        if self.top_k != -1 and self.top_k <= 0:
            raise ValueError("top_k must be -1 (disabled) or positive")
        if not 0.0 <= self.min_p < 1.0:
            raise ValueError("min_p must be in [0, 1)")
        if self.repetition_penalty <= 0.0:
            raise ValueError("repetition_penalty must be > 0")
        if self.max_tokens < 1:
            raise ValueError("max_tokens must be >= 1")

    @property
    def is_greedy(self) -> bool:
        return self.temperature < 1e-5


class Sampler:
    """Stateless sampler: all state (history, RNG) comes from the caller."""

    def __init__(self, vocab_size: int, seed: int | None = None) -> None:
        self.vocab_size = vocab_size
        self.seed = seed
        self._request_counter = 0

    def make_rng(self, params: SamplingParams) -> np.random.Generator:
        """Derive a reproducible per-request generator."""
        if params.seed is not None:
            return np.random.default_rng(params.seed)
        base = 0 if self.seed is None else int(self.seed)
        self._request_counter += 1
        # A 64-bit seed derived from (engine seed, request ordinal). Two requests
        # with the same params but different arrival order get different streams,
        # which is the intuitive behaviour.
        return np.random.default_rng((base * 1_000_003 + self._request_counter) % (2**63))

    def apply_repetition_penalty(
        self, logits: np.ndarray, history: list[int], penalty: float
    ) -> np.ndarray:
        if penalty == 1.0 or not history:
            return logits
        history_arr = np.asarray(history, dtype=np.int64)
        # np.unique sorts and deduplicates, which is much faster than a set() for
        # large histories and keeps the indexing vectorised.
        unique_tokens = np.unique(history_arr)
        out = logits.copy()
        values = out[unique_tokens]
        positive = values > 0
        out[unique_tokens] = np.where(positive, values / penalty, values * penalty)
        return out

    def sample(
        self,
        logits: np.ndarray,
        params: SamplingParams,
        history: list[int] | None = None,
        rng: np.random.Generator | None = None,
    ) -> int:
        """Draw one token id from ``logits`` (a ``(vocab,)`` vector)."""
        if logits.ndim != 1:
            raise ValueError(f"expected 1-D logits, got shape {logits.shape}")
        scores = logits.astype(np.float32, copy=True)

        if history and params.repetition_penalty != 1.0:
            scores = self.apply_repetition_penalty(scores, history, params.repetition_penalty)

        if params.is_greedy:
            return int(np.argmax(scores))

        scores = scores / np.float32(params.temperature)

        if params.top_k != -1 and params.top_k < scores.shape[0]:
            kth = np.partition(scores, -params.top_k)[-params.top_k]
            scores = np.where(scores < kth, _NEG_INF, scores)

        if params.top_p < 1.0 or params.min_p > 0.0:
            probs = _softmax_inplace(scores)
            if params.min_p > 0.0:
                cutoff = params.min_p * probs.max()
                probs = np.where(probs < cutoff, 0.0, probs)
            if params.top_p < 1.0:
                probs = _nucleus(probs, params.top_p)
            # Renormalise; guard against a degenerate all-zero vector.
            total = probs.sum()
            if not np.isfinite(total) or total <= 0:
                return int(np.argmax(logits))
            probs = probs / total
            if rng is None:
                rng = np.random.default_rng()
            return int(rng.choice(probs.shape[0], p=probs))

        probs = _softmax_inplace(scores)
        if rng is None:
            rng = np.random.default_rng()
        return int(rng.choice(probs.shape[0], p=probs))


def _softmax_inplace(scores: np.ndarray) -> np.ndarray:
    """Softmax that tolerates rows containing -inf (fully masked candidates)."""
    peak = np.max(scores)
    if not np.isfinite(peak):
        # Every candidate was masked out; fall back to a uniform distribution
        # rather than emitting NaN probabilities.
        return np.full_like(scores, 1.0 / scores.shape[0])
    e = np.exp(scores - peak)
    total = e.sum()
    if not np.isfinite(total) or total <= 0:
        return np.full_like(scores, 1.0 / scores.shape[0])
    return e / total


def _nucleus(probs: np.ndarray, top_p: float) -> np.ndarray:
    """Zero out everything outside the top-p nucleus, keeping at least one token."""
    order = np.argsort(probs)[::-1]
    sorted_probs = probs[order]
    cumulative = np.cumsum(sorted_probs)
    # Remove entries *after* the first index where the cumulative mass reaches
    # top_p. Comparing against ``cumulative - sorted_probs`` keeps the token that
    # crosses the threshold, which is the standard definition.
    keep = (cumulative - sorted_probs) < top_p
    keep[0] = True
    filtered = np.zeros_like(probs)
    filtered[order[keep]] = sorted_probs[keep]
    return filtered
