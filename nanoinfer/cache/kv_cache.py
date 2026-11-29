"""The KV cache tensor pool.

Layout is the whole point of this module. Instead of one contiguous
``(max_len, heads, head_dim)`` array per sequence — which would require us to
know every sequence's final length at admission time, and which fragments the
pool beyond repair — the cache is a flat **slot** array:

    slot = block_id * block_size + offset_within_block

so a sequence is described by a *block table* (a list of block ids) rather than
by a range of memory. That is what makes three things possible:

1. **Allocation on demand.** A sequence grows one block at a time, so a request
   that stops after 20 tokens wastes at most ``block_size - 20`` slots instead of
   a pre-reserved ``max_model_len``.
2. **Prefix sharing.** Two requests with the same prompt prefix can point their
   block tables at the *same* physical blocks (copy-on-write at block
   granularity, tracked by reference count in :mod:`nanoinfer.cache.blocks`).
3. **Preemption without copying.** Dropping a sequence's blocks is O(#blocks) and
   involves no data movement; recomputing is the caller's choice.

The cost is one indirection: attention must gather K/V through the block table
before it can do a matmul (see :func:`nanoinfer.nn.attention.paged_attention`).
On a GPU that gather is free — the attention kernel walks the block table
directly. On CPU with NumPy it is a real copy, which is the honest trade-off
documented in ``docs/design-decisions.md``.
"""

from __future__ import annotations

import numpy as np

from ..config import EngineConfig


class KVCache:
    """Flat pool of KV slots shared by every sequence in the engine.

    The pool is indexed ``[layer, slot]``. The layer axis is not incidental: each
    transformer layer has its *own* keys and values, so a single layer-less pool
    would have layer 1 overwrite the K/V that layer 0 just cached for the same
    token. That mistake is invisible inside one forward pass (every layer rewrites
    all of the new tokens before attending) and only appears once a later call
    reads back cached history — exactly the bug that chunked prefill and decode
    hit. Keeping the layer axis makes each layer's history private.

    Attributes:
        k: ``(num_layers, num_slots, num_kv_heads, head_dim)`` key buffer.
        v: same shape, values.
    """

    def __init__(
        self,
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_dim: int,
        num_layers: int = 1,
        dtype: np.dtype | str = np.float32,
    ) -> None:
        if num_blocks <= 0 or block_size <= 0:
            raise ValueError("num_blocks and block_size must be positive")
        if num_layers <= 0:
            raise ValueError("num_layers must be positive")
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.num_layers = num_layers
        self.dtype = np.dtype(dtype)
        self.num_slots = num_blocks * block_size

        shape = (num_layers, self.num_slots, num_kv_heads, head_dim)
        self.k = np.zeros(shape, dtype=self.dtype)
        self.v = np.zeros(shape, dtype=self.dtype)

    @classmethod
    def from_config(
        cls, config: EngineConfig, num_kv_heads: int, head_dim: int, num_layers: int
    ) -> KVCache:
        return cls(
            num_blocks=config.num_kv_blocks,
            block_size=config.block_size,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            num_layers=num_layers,
        )

    # -- introspection --------------------------------------------------------
    @property
    def nbytes(self) -> int:
        return int(self.k.nbytes + self.v.nbytes)

    @property
    def nbytes_per_block(self) -> int:
        """Bytes consumed by one block across every layer, for both K and V."""
        return int(2 * self.num_layers * self.block_size * self.num_kv_heads * self.head_dim * self.dtype.itemsize)

    @property
    def capacity_tokens(self) -> int:
        """Total number of KV slots, i.e. the sum of all sequences' lengths."""
        return self.num_slots

    def usage(self, allocated_blocks: int) -> float:
        return allocated_blocks / self.num_blocks if self.num_blocks else 0.0

    # -- addressing -----------------------------------------------------------
    def slot_ids(self, block_ids: np.ndarray) -> np.ndarray:
        """Expand block ids into the flat slot ids they cover.

        ``[b0, b1]`` with ``block_size=4`` becomes ``[4*b0, 4*b0+1, 4*b0+2,
        4*b0+3, 4*b1, ...]``.
        """
        block_ids = np.asarray(block_ids, dtype=np.int64)
        offsets = np.arange(self.block_size, dtype=np.int64)
        return (block_ids[:, None] * self.block_size + offsets[None, :]).reshape(-1)

    def write(
        self, layer: int, new_token_slots: np.ndarray, k_new: np.ndarray, v_new: np.ndarray
    ) -> None:
        """Scatter freshly computed K/V for all new tokens of the batch into one layer.

        This is the only write path into the cache, and it is a single fancy-index
        assignment for the whole batch — no Python loop over sequences.
        """
        self.k[layer, new_token_slots] = k_new
        self.v[layer, new_token_slots] = v_new

    def gather(self, layer: int, slots: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Materialise ``(len, num_kv_heads, head_dim)`` K/V for one layer/sequence."""
        return self.k[layer, slots], self.v[layer, slots]

    def reset(self) -> None:
        """Zero the pool. Called on engine start; never needed at runtime."""
        self.k.fill(0.0)
        self.v.fill(0.0)
