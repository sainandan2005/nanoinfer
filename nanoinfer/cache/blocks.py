"""Block allocation, reference counting and prefix sharing for the KV cache.

Three problems are solved here, in increasing order of subtlety.

**1. Allocation.** A sequence needs blocks as it grows. A free list plus a
refcount array is enough: :meth:`BlockAllocator.allocate` hands out physical
blocks, :meth:`BlockTable.release` gives them back. Blocks are refcounted rather
than owned because of problem 3.

**2. Fragmentation.** Because the KV pool is paged, a sequence's memory is a list
of physical blocks rather than a contiguous range. The only waste is the tail of
the last block (≤ ``block_size - 1`` tokens, i.e. ±15 tokens here). Compare with
the pre-allocation strategy used by naive servers: reserve ``max_model_len`` per
request and waste 95% of the pool on a 40-token conversation.

**3. Redundant work on shared prefixes.** Chat workloads are dominated by a
shared system prompt: 40 requests can carry an identical 800-token preamble. If
each one recomputes it, you have paid for 32k prefill tokens you already had in
memory. So full blocks are content-addressed: a block's hash chains the parent
block's hash with its own tokens, which means a hash match implies the *entire
prefix* matches. On admission a sequence looks up its hashes, adopts matching
blocks (refcount++), and starts its prefill from the first unmatched token.

The chain is what makes this safe: hashing only the block's own tokens would let
two different prefixes collide on a common suffix, and attention would then read
a key from the wrong position.

Eviction is needed for the cache to be a *cache*: when the pool is full, a cached
block whose only reference is the cache itself (refcount == 1) is dropped and
reused. Reference counts above 1 mean a live sequence depends on it and it is
never stolen — the allocator raises :class:`OutOfMemory` instead, and the
scheduler preempts.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Iterable, Sequence

import numpy as np


class OutOfMemory(RuntimeError):
    """Raised when the KV pool cannot satisfy an allocation."""


class BlockAllocator:
    """Owns the physical block pool: free list, refcounts, and the prefix cache."""

    _HASH_MULTIPLIER = 1099511628211  # FNV-1a 64-bit prime
    _MASK = (1 << 64) - 1

    def __init__(self, num_blocks: int, block_size: int, enable_prefix_caching: bool = True) -> None:
        if num_blocks <= 0:
            raise ValueError("num_blocks must be positive")
        if block_size <= 0:
            raise ValueError("block_size must be positive")
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.enable_prefix_caching = enable_prefix_caching

        self.ref_count = np.zeros(num_blocks, dtype=np.int32)
        # Free blocks are handed out in ascending order; reuse is LIFO-ish which
        # keeps recently-freed (cache-warm) blocks hot.
        self._free: list[int] = list(range(num_blocks))
        # hash -> block id. Ordered so we can evict the oldest cached entry.
        self._cache: OrderedDict[int, int] = OrderedDict()
        # Diagnostics, surfaced through /metrics.
        self.peak_allocated = 0
        self.prefix_cache_hits = 0
        self.prefix_cache_misses = 0
        self.evictions = 0
        self.alloc_failures = 0

    # -- properties -----------------------------------------------------------
    @property
    def num_used_blocks(self) -> int:
        return int(np.count_nonzero(self.ref_count))

    @property
    def num_free_blocks(self) -> int:
        return len(self._free)

    @property
    def usage(self) -> float:
        return self.num_used_blocks / self.num_blocks

    @property
    def num_cached_blocks(self) -> int:
        return len(self._cache)

    # -- allocation -----------------------------------------------------------
    def allocate(self, num_blocks: int = 1) -> list[int]:
        """Allocate ``num_blocks`` physical blocks, evicting cache-only entries if needed."""
        if num_blocks <= 0:
            return []
        if num_blocks > self.num_blocks:
            self.alloc_failures += 1
            raise OutOfMemory(
                f"requested {num_blocks} blocks but the pool only has {self.num_blocks}"
            )
        while len(self._free) < num_blocks:
            if not self._evict_one():
                self.alloc_failures += 1
                raise OutOfMemory(
                    f"KV cache exhausted: {len(self._free)} free block(s), "
                    f"{self.num_used_blocks}/{self.num_blocks} in use, "
                    f"{num_blocks} requested"
                )
        blocks = [self._free.pop() for _ in range(num_blocks)]
        for block in blocks:
            self.ref_count[block] = 1
        self.peak_allocated = max(self.peak_allocated, self.num_used_blocks)
        return blocks

    def _evict_one(self) -> bool:
        """Drop the oldest cache entry that no sequence is using."""
        if not self.enable_prefix_caching:
            return False
        for block_hash, block in self._cache.items():
            # refcount 1 == only the cache holds it; no part of the model is
            # reading this block at inference time after it is evicted, because
            # every sequence holding it would have bumped the count.
            if self.ref_count[block] == 1:
                del self._cache[block_hash]
                self.ref_count[block] = 0
                self._free.append(block)
                self.evictions += 1
                return True
        return False

    def incref(self, blocks: Iterable[int]) -> None:
        for block in blocks:
            if self.ref_count[block] <= 0:
                raise RuntimeError(f"incref on unallocated block {block}")
            self.ref_count[block] += 1

    def free(self, blocks: Iterable[int]) -> None:
        """Release one reference per block; a block returns to the pool at zero."""
        for block in blocks:
            if self.ref_count[block] <= 0:
                raise RuntimeError(f"double free of block {block}")
            self.ref_count[block] -= 1
            if self.ref_count[block] == 0:
                self._free.append(block)

    # -- prefix cache ---------------------------------------------------------
    @classmethod
    def chain_hash(cls, parent_hash: int, tokens: Sequence[int]) -> int:
        """Hash one block's tokens into its parent's hash (FNV-1a over token ids).

        Deterministic across processes, unlike Python's ``hash()`` on strings,
        and cheap enough to run per block.
        """
        h = parent_hash & cls._MASK
        for token in tokens:
            h ^= int(token) & cls._MASK
            h = (h * cls._HASH_MULTIPLIER) & cls._MASK
        return h

    def clear_cache(self) -> int:
        """Drop every cache-only block, keeping blocks a live sequence references.

        Used by the benchmark harness to compare cache-on and cache-off arms from
        identical memory states, and by tests that need a cold cache without
        rebuilding the engine. Returns the number of blocks released.
        """
        dropped = 0
        for block_hash, block in list(self._cache.items()):
            if self.ref_count[block] == 1:
                del self._cache[block_hash]
                self.ref_count[block] = 0
                self._free.append(block)
                dropped += 1
        self._free.sort()
        return dropped

    def lookup(self, block_hash: int) -> int | None:
        """Return a cached block for ``block_hash`` (and take a reference), or None."""
        if not self.enable_prefix_caching:
            return None
        block = self._cache.get(block_hash)
        if block is None:
            self.prefix_cache_misses += 1
            return None
        self.ref_count[block] += 1
        self._cache.move_to_end(block_hash)  # LRU on hit
        self.prefix_cache_hits += 1
        return block

    def publish(self, block_hash: int, block: int, *, evict_if_full: bool = True) -> None:
        """Register a full block as shareable, taking the cache's own reference.

        Called once per block, when the block becomes full. If the same hash is
        already cached (rare: two sequences finished the same prefix at the same
        time) the new block is not registered and simply stays private; the
        caller keeps its reference and frees it normally later.
        """
        if not self.enable_prefix_caching:
            return
        if block_hash in self._cache:
            return
        if evict_if_full and len(self._cache) >= self.num_blocks and not self._evict_one():
            # Nothing is evictable, so registering would make the cache larger
            # than the pool it indexes. Stay private instead: the caller keeps
            # its reference and frees the block as usual.
            return
        self._cache[block_hash] = block
        self.ref_count[block] += 1

    def stats(self) -> dict[str, float | int]:
        return {
            "num_blocks": self.num_blocks,
            "block_size": self.block_size,
            "used_blocks": self.num_used_blocks,
            "free_blocks": self.num_free_blocks,
            "cached_blocks": self.num_cached_blocks,
            "usage": round(self.usage, 4),
            "prefix_cache_hits": self.prefix_cache_hits,
            "prefix_cache_misses": self.prefix_cache_misses,
            "evictions": self.evictions,
            "alloc_failures": self.alloc_failures,
            "peak_allocated": self.peak_allocated,
        }


class BlockTable:
    """A single sequence's logical token stream mapped onto physical blocks.

    The table owns the sequence's *token ids* (needed for hashing and for
    recompute-after-preemption) and the list of physical blocks that hold their
    K/V. ``num_computed_tokens`` tracks how much of the stream has actually been
    through the model; after prefix sharing or preemption it can lag the token
    count, and the scheduler resumes from there.
    """

    def __init__(
        self,
        allocator: BlockAllocator,
        token_ids: Sequence[int] = (),
        *,
        enable_prefix_caching: bool = True,
    ) -> None:
        self.allocator = allocator
        self.block_size = allocator.block_size
        self.enable_prefix_caching = enable_prefix_caching
        self.token_ids: list[int] = list(token_ids)
        self.block_ids: list[int] = []
        self.num_computed_tokens = 0
        # Hash chain for full blocks, built incrementally. Keeping the chain
        # materialised means publishing a newly-completed block is O(1) rather
        # than re-hashing the whole prefix on every scheduler step.
        self._block_hashes: list[int] = []

    # -- geometry -------------------------------------------------------------
    @property
    def num_tokens(self) -> int:
        return len(self.token_ids)

    @property
    def num_full_blocks(self) -> int:
        return self.num_tokens // self.block_size

    @property
    def num_blocks(self) -> int:
        return len(self.block_ids)

    @property
    def blocks_needed(self) -> int:
        return math.ceil(self.num_tokens / self.block_size)

    def __len__(self) -> int:
        return len(self.block_ids)

    # -- allocation -----------------------------------------------------------
    def ensure_capacity(self, num_tokens: int) -> None:
        """Allocate blocks so that ``num_tokens`` tokens have backing storage."""
        needed = math.ceil(num_tokens / self.block_size)
        deficit = needed - len(self.block_ids)
        if deficit > 0:
            self.block_ids.extend(self.allocator.allocate(deficit))

    def append_tokens(self, token_ids: Sequence[int]) -> None:
        self.token_ids.extend(token_ids)
        self.ensure_capacity(len(self.token_ids))
        # NOTE: publishing deliberately does NOT happen here. A token is appended to
        # the sequence the moment it is sampled, but its K/V is only written on the
        # *next* forward pass. Publishing at append time therefore hands other
        # requests a block whose last slot still contains zeros (or stale data from
        # a previous sequence), and an adopting request skips recomputing exactly
        # those tokens. The engine calls `publish_computed_blocks()` after each
        # forward pass instead, so only blocks whose K/V actually exists are shared.

    def slot_ids(self) -> np.ndarray:
        """Flat KV slot ids for every token currently in the table."""
        if not self.block_ids:
            return np.empty(0, dtype=np.int32)
        slots = self.allocator.block_size * np.asarray(self.block_ids, dtype=np.int64)
        slots = (slots[:, None] + np.arange(self.block_size, dtype=np.int64)).reshape(-1)
        return slots[: self.num_tokens].astype(np.int32)

    def slots_between(self, start: int, end: int) -> np.ndarray:
        """Slots for tokens ``[start, end)`` — the write targets for a prefill chunk."""
        return self.slot_ids()[start:end]

    # -- prefix sharing -------------------------------------------------------
    def register_prefix(self) -> int:
        """Adopt cached blocks matching this sequence's prefix.

        Returns the number of leading tokens that are already computed and
        resident in the pool, i.e. where this sequence's prefill must start.
        Must be called before any block is allocated: it only ever looks at
        *full* blocks, so it can never adopt a partially-filled block that the
        other sequence is still writing into.
        """
        if not (self.enable_prefix_caching and self.allocator.enable_prefix_caching):
            return 0
        parent_hash = 0
        matched_blocks = 0
        adopted_hashes: list[int] = []
        for block_idx in range(self.num_full_blocks):
            tokens = self.token_ids[block_idx * self.block_size : (block_idx + 1) * self.block_size]
            block_hash = self.allocator.chain_hash(parent_hash, tokens)
            block = self.allocator.lookup(block_hash)
            if block is None:
                break
            self.block_ids.append(block)
            adopted_hashes.append(block_hash)
            matched_blocks += 1
            parent_hash = block_hash
        if matched_blocks:
            # Never hand a sequence a *complete* prefix. The KV cache stores keys
            # and values, not hidden states, so a fully-cached prompt leaves the
            # scheduler with nothing to compute — and therefore no logits to
            # sample the first token from. Back off one block so the final tokens
            # are recomputed. (This is the same "recompute the last token" rule
            # every prefix-caching server needs; it is easy to miss because it
            # only triggers when a prompt is an exact multiple of block_size.)
            if matched_blocks * self.block_size >= self.num_tokens:
                dropped = self.block_ids.pop()
                self.allocator.free([dropped])
                adopted_hashes.pop()
                matched_blocks -= 1
            self.num_computed_tokens = matched_blocks * self.block_size
            # Adopted blocks are already full and already registered, so their
            # hashes are recorded but never published again.
            self._block_hashes.extend(adopted_hashes)
            # Deliberately do NOT allocate the remaining blocks here: the caller
            # owns capacity reservation (it needs to reserve headroom for the next
            # sampled token and may want to fail cleanly rather than raise mid-adopt).
        return matched_blocks * self.block_size

    def publish_computed_blocks(self) -> None:
        """Publish only blocks whose K/V has actually been computed.

        A block becomes shareable once every one of its tokens has been through the
        model, i.e. once ``num_computed_tokens`` covers it. Publishing any earlier
        (for example, as soon as the token *ids* fill the block) shares cache lines
        that do not exist yet -- see the note in :meth:`append_tokens`.

        Incremental by construction: only blocks beyond the known hash chain are
        hashed (one chain-hash per 16 tokens), so this is O(1) per token computed
        rather than O(context length) per scheduler step.
        """
        if not (self.enable_prefix_caching and self.allocator.enable_prefix_caching):
            return
        complete = min(self.num_computed_tokens // self.block_size, len(self.block_ids))
        if len(self._block_hashes) >= complete:
            return
        parent_hash = self._block_hashes[-1] if self._block_hashes else 0
        for block_idx in range(len(self._block_hashes), complete):
            tokens = self.token_ids[block_idx * self.block_size : (block_idx + 1) * self.block_size]
            block_hash = self.allocator.chain_hash(parent_hash, tokens)
            self.allocator.publish(block_hash, self.block_ids[block_idx])
            self._block_hashes.append(block_hash)
            parent_hash = block_hash

    # -- lifecycle ------------------------------------------------------------
    def release(self) -> None:
        """Drop every block reference. Safe to call more than once."""
        if self.block_ids:
            self.allocator.free(self.block_ids)
            self.block_ids = []
        self.num_computed_tokens = 0
        self._block_hashes = []

    def reset_for_recompute(self) -> None:
        """Return memory but keep the token stream; the scheduler replays it.

        Preemption recomputes rather than swaps: recompute costs one prefill of
        the prompt (cheap relative to keeping a stalled sequence resident), needs
        no swap space, and keeps peak memory flat. The tokens survive so the
        request can be resumed in arrival order.
        """
        self.release()

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"BlockTable(tokens={self.num_tokens}, blocks={len(self.block_ids)}, "
            f"computed={self.num_computed_tokens})"
        )
