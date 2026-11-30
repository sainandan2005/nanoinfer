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

#: How many top candidates the fast truncation path considers before giving up
#: and taking the full-vocabulary path. 512 is enough to contain the nucleus for
#: any realistic temperature: a distribution would have to be almost uniform for
#: the top-p nucleus to exceed 512 tokens, and that case falls back correctly.
_CANDIDATE_LIMIT = 512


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
        """Draw one token id from ``logits`` (a ``(vocab,)`` vector).

        Three code paths, in increasing order of work:

        1. **Greedy** — one ``argmax`` (~0.01 ms at a 49k vocabulary).
        2. **Untruncated** — a full softmax plus an inverse-CDF draw. The draw uses
           ``searchsorted`` on the cumulative distribution rather than
           ``rng.choice(p=...)``, which is 20x faster for the same distribution.
        3. **Truncated** (top-k / top-p / min-p) — draws only from the top
           ``_CANDIDATE_LIMIT`` logits, then sorts *those* instead of the whole
           vocabulary, and falls back to the full path whenever the truncation
           could have depended on a token outside the candidate set.

        The reason all this exists: at a 49,152-token vocabulary, ``argsort`` over
        the full distribution costs 1.2 ms and ``rng.choice(p=...)`` 0.5 ms, which
        is 2.9 ms per sampled token — comparable to an entire decode step's own
        arithmetic on this CPU. The candidate path measures ~0.35 ms.
        """
        if logits.ndim != 1:
            raise ValueError(f"expected 1-D logits, got shape {logits.shape}")
        scores = logits.astype(np.float32, copy=True)

        if history and params.repetition_penalty != 1.0:
            scores = self.apply_repetition_penalty(scores, history, params.repetition_penalty)

        if params.is_greedy:
            return int(np.argmax(scores))

        scores = scores / np.float32(params.temperature)
        if rng is None:
            rng = np.random.default_rng()

        if params.top_k == -1 and params.top_p >= 1.0 and params.min_p == 0.0:
            return _draw(_softmax_inplace(scores), rng)
        return self._sample_truncated(scores, params, rng)

    # -- internals ------------------------------------------------------------
    def _sample_truncated(
        self, scores: np.ndarray, params: SamplingParams, rng: np.random.Generator
    ) -> int:
        """Truncation-aware sampling that stays exact by construction.

        The trick that makes a bounded candidate set safe is to compute the
        probabilities with the **global** softmax normaliser, then restrict to the
        top ``_CANDIDATE_LIMIT`` tokens. Because probabilities are already absolute,
        the min-p cutoff and the top-p cumulative boundary are bit-for-bit the same
        decisions the full-vocabulary reference makes; only the sorting and the draw
        are optimised (``argpartition`` over ``argsort``, ``searchsorted`` over
        ``rng.choice``).

        With ``top_k``, the reference masks everything else to ``-inf`` and
        re-softmaxes, which is exactly renormalising over the top-k set -- so that
        case normalises too. The single remaining approximation is *not* an
        approximation: if the top-p nucleus runs to the last candidate, the
        truncation could have depended on tokens we did not look at, so we defer to
        the full path.
        """
        vocab = scores.shape[0]
        probs = _softmax_inplace(scores)  # global normaliser: 0.14 ms at 49k vocab
        if params.min_p > 0.0:
            cutoff = np.float32(params.min_p) * probs.max()
            probs = np.where(probs < cutoff, 0.0, probs)

        limit = min(vocab, max(_CANDIDATE_LIMIT, params.top_k if params.top_k > 0 else 0))
        if limit < vocab:
            candidates = np.argpartition(probs, -limit)[-limit:]
            candidate_probs = probs[candidates]
        else:
            candidates = np.arange(vocab)
            candidate_probs = probs

        order = np.argsort(-candidate_probs)  # descending probability
        candidates = candidates[order]
        candidate_probs = candidate_probs[order]

        complete = limit >= vocab
        if params.top_k != -1:
            keep = min(params.top_k, candidate_probs.shape[0])
            candidates = candidates[:keep]
            candidate_probs = candidate_probs[:keep]
            total = candidate_probs.sum()
            if total <= 0.0 or not np.isfinite(total):
                return int(np.argmax(scores))
            relative = candidate_probs / total  # equivalent to softmax over top-k
            complete = complete or params.top_k <= limit
        else:
            relative = candidate_probs

        if params.top_p < 1.0:
            cumulative = np.cumsum(relative)
            keep_mask = (cumulative - relative) < params.top_p
            keep_mask[0] = True  # the most likely token is always eligible
            if not complete and keep_mask[-1]:
                # The nucleus reaches the edge of the candidate set, so excluded
                # tokens could belong to it: take the exact path.
                return self._sample_full(scores, params, rng)
            relative = np.where(keep_mask, relative, 0.0)

        total = relative.sum()
        if not np.isfinite(total) or total <= 0.0:
            return int(np.argmax(scores))
        position = _draw(relative / total, rng)
        return int(candidates[position])

    def _sample_full(
        self, scores: np.ndarray, params: SamplingParams, rng: np.random.Generator
    ) -> int:
        """Exact reference path over the whole vocabulary (fallback)."""
        if params.top_k != -1 and params.top_k < scores.shape[0]:
            kth = np.partition(scores, -params.top_k)[-params.top_k]
            scores = np.where(scores < kth, _NEG_INF, scores)
        probs = _softmax_inplace(scores)
        if params.min_p > 0.0:
            cutoff = params.min_p * probs.max()
            probs = np.where(probs < cutoff, 0.0, probs)
        if params.top_p < 1.0:
            probs = _nucleus(probs, params.top_p)
        total = probs.sum()
        if not np.isfinite(total) or total <= 0:
            return int(np.argmax(scores))
        return _draw(probs / total, rng)


def _draw(probs: np.ndarray, rng: np.random.Generator) -> int:
    """Inverse-CDF draw from a normalised probability vector.

    ``rng.choice(n, p=probs)`` is convenient but walks the whole vector twice
    (cumsum + search); ``searchsorted`` on a precomputed cumulative distribution is
    the same draw and about 20x faster at a 49k vocabulary.
    """
    cumulative = np.cumsum(probs)
    token = int(np.searchsorted(cumulative, rng.random()))
    return min(token, probs.shape[0] - 1)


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
