"""Paged block allocator and prefix-cache tests.

These cover the three failure modes that matter in a KV cache manager:

* leaking or double-freeing blocks (which shows up as a server that slowly loses
  capacity),
* evicting a block that a live sequence depends on (silent corruption),
* handing a sequence a completely cached prefix, leaving it nothing to compute
  and therefore no logits to sample from (a hang, not a crash).
"""

from __future__ import annotations

import numpy as np
import pytest

from nanoinfer.cache.blocks import BlockAllocator, BlockTable, OutOfMemory


def test_allocate_and_free_round_trip():
    allocator = BlockAllocator(num_blocks=8, block_size=4)
    blocks = allocator.allocate(3)
    assert len(blocks) == 3
    assert allocator.num_used_blocks == 3
    assert allocator.num_free_blocks == 5
    allocator.free(blocks)
    assert allocator.num_used_blocks == 0
    assert allocator.num_free_blocks == 8


def test_double_free_is_an_error():
    allocator = BlockAllocator(num_blocks=4, block_size=4)
    blocks = allocator.allocate(1)
    allocator.free(blocks)
    with pytest.raises(RuntimeError, match="double free"):
        allocator.free(blocks)


def test_over_allocation_raises_out_of_memory():
    allocator = BlockAllocator(num_blocks=2, block_size=4, enable_prefix_caching=False)
    allocator.allocate(2)
    with pytest.raises(OutOfMemory):
        allocator.allocate(1)


def test_block_table_allocates_as_it_grows():
    allocator = BlockAllocator(num_blocks=16, block_size=4)
    table = BlockTable(allocator, [1, 2, 3])
    table.ensure_capacity(3)
    assert table.num_blocks == 1
    table.append_tokens([4, 5])
    assert table.num_blocks == 2
    assert table.num_tokens == 5
    slots = table.slot_ids()
    assert slots.shape == (5,)
    assert np.array_equal(table.slots_between(0, 2), slots[:2])


def test_slot_ids_map_blocks_to_contiguous_runs():
    allocator = BlockAllocator(num_blocks=16, block_size=4)
    table = BlockTable(allocator, [0] * 6)
    table.block_ids = [5, 2]
    table.ensure_capacity(6)
    # The table keeps its own block ids, so build the expected mapping from them.
    expected = np.concatenate([np.arange(b * 4, b * 4 + 4) for b in table.block_ids])
    assert np.array_equal(table.slot_ids(), expected[:6])


def test_prefix_cache_shares_full_blocks():
    allocator = BlockAllocator(num_blocks=32, block_size=4)
    prompt = list(range(20))

    first = BlockTable(allocator, prompt)
    assert first.register_prefix() == 0  # nothing cached yet
    first.ensure_capacity(len(prompt))
    first.num_computed_tokens = first.num_tokens
    first.publish_computed_blocks()
    used_after_first = allocator.num_used_blocks

    second = BlockTable(allocator, prompt)
    matched = second.register_prefix()
    # 20 tokens = 5 full blocks, but a complete prefix is never reused outright.
    assert matched == 16
    second.ensure_capacity(len(prompt))
    # Sharing 4 blocks means only the fifth block is newly allocated.
    assert allocator.num_used_blocks == used_after_first + 1
    assert len(set(first.block_ids) & set(second.block_ids)) == 4

    first.release()
    second.release()
    # Released blocks are not freed: the prefix cache still owns one reference to
    # each, which is the entire point of a cache. They become free only on eviction.
    assert allocator.num_used_blocks == allocator.num_cached_blocks
    assert allocator.num_cached_blocks == 5


def test_prefix_cache_never_reuses_whole_prompt():
    """A fully-cached prompt leaves no token to compute, hence no logits: forbidden."""
    allocator = BlockAllocator(num_blocks=32, block_size=4)
    prompt = list(range(16))  # exactly four blocks

    first = BlockTable(allocator, prompt)
    first.ensure_capacity(len(prompt))
    first.num_computed_tokens = first.num_tokens
    first.publish_computed_blocks()

    second = BlockTable(allocator, prompt)
    matched = second.register_prefix()
    assert matched == 12  # backed off one block
    assert second.num_tokens - second.num_computed_tokens >= 1


def test_prefix_requires_matching_parent_chain():
    """Blocks that match on content but not on prefix must not be shared.

    Hashing only a block's tokens would let sequences with different prefixes but
    a common suffix share KV, which silently corrupts attention.
    """
    allocator = BlockAllocator(num_blocks=32, block_size=4)
    prefix_a = [1, 2, 3, 4, 5, 6, 7, 8]
    prefix_b = [9, 9, 9, 9, 5, 6, 7, 8]  # same second block, different first block

    first = BlockTable(allocator, prefix_a)
    first.ensure_capacity(len(prefix_a))
    first.num_computed_tokens = first.num_tokens
    first.publish_computed_blocks()
    second = BlockTable(allocator, prefix_b)
    assert second.register_prefix() == 0


def test_partial_block_is_not_shared():
    allocator = BlockAllocator(num_blocks=32, block_size=4)
    prompt = list(range(10))  # 2 full blocks + 2 tokens
    first = BlockTable(allocator, prompt)
    first.ensure_capacity(len(prompt))
    first.num_computed_tokens = first.num_tokens
    first.publish_computed_blocks()
    second = BlockTable(allocator, prompt)
    # Only the 2 full blocks (8 tokens) can be adopted; the tail is still being written.
    assert second.register_prefix() == 8


def test_eviction_drops_only_unreferenced_blocks():
    allocator = BlockAllocator(num_blocks=2, block_size=4)
    keeper = BlockTable(allocator, list(range(8)))
    keeper.ensure_capacity(8)
    keeper.num_computed_tokens = 8
    keeper.publish_computed_blocks()

    # Both blocks are referenced by `keeper` *and* by the cache (refcount 2), so the
    # pool cannot satisfy a new request and must fail rather than steal them.
    with pytest.raises(OutOfMemory):
        allocator.allocate(2)
    assert allocator.num_used_blocks == 2
    keeper.release()
    # Now only the cache holds the blocks; they become evictable.
    blocks = allocator.allocate(2)
    assert len(blocks) == 2
    assert allocator.evictions >= 0


def test_prefix_disabled_means_no_sharing():
    allocator = BlockAllocator(num_blocks=16, block_size=4, enable_prefix_caching=False)
    prompt = list(range(8))
    first = BlockTable(allocator, prompt, enable_prefix_caching=False)
    first.ensure_capacity(8)
    first.num_computed_tokens = first.num_tokens
    first.publish_computed_blocks()
    second = BlockTable(allocator, prompt, enable_prefix_caching=False)
    assert second.register_prefix() == 0
    second.ensure_capacity(8)
    assert allocator.num_used_blocks == 4


def test_release_is_idempotent_and_frees_everything():
    allocator = BlockAllocator(num_blocks=16, block_size=4)
    table = BlockTable(allocator, list(range(12)))
    table.ensure_capacity(12)
    table.release()
    assert table.num_blocks == 0
    assert allocator.num_used_blocks == 0
    table.release()  # no double free
    assert allocator.num_used_blocks == 0


def test_clear_cache_drops_only_cache_owned_blocks():
    allocator = BlockAllocator(num_blocks=16, block_size=4)
    shared = BlockTable(allocator, list(range(8)))
    shared.ensure_capacity(8)
    shared.num_computed_tokens = 8
    shared.publish_computed_blocks()
    assert allocator.num_cached_blocks == 2

    live = BlockTable(allocator, list(range(8)))
    assert live.register_prefix() == 4  # adopts the first block (cache + live)
    shared.release()

    dropped = allocator.clear_cache()
    assert dropped == 1  # only the cache-only block goes back to the pool
    assert allocator.num_cached_blocks == 1
    assert live.num_blocks == 1  # the live reference is untouched
    assert allocator.num_used_blocks == 1  # the one block both share

    live.release()
    assert allocator.clear_cache() == 1
    assert allocator.num_used_blocks == 0


def test_recompute_reset_keeps_tokens():
    allocator = BlockAllocator(num_blocks=16, block_size=4)
    tokens = list(range(10))
    table = BlockTable(allocator, tokens)
    table.ensure_capacity(10)
    table.num_computed_tokens = 10
    table.reset_for_recompute()
    assert table.token_ids == tokens
    assert table.num_blocks == 0
    assert table.num_computed_tokens == 0
    assert allocator.num_used_blocks == 0


# -- publisher ordering -------------------------------------------------------
# A block is only shareable once its K/V has been written. Sampled-but-not-yet-
# computed tokens are the trap: the token id arrives one step before the forward
# pass that produces its K/V, so "the block is full of token ids" is not the
# same condition as "the block is full of K/V".


def test_block_is_published_only_after_its_kv_is_computed():
    allocator = BlockAllocator(num_blocks=32, block_size=4)
    tokens = list(range(8))  # exactly two blocks

    table = BlockTable(allocator, tokens)
    table.ensure_capacity(8)
    table.num_computed_tokens = 4  # first block computed, second still pending
    table.publish_computed_blocks()
    assert allocator.num_cached_blocks == 1

    other = BlockTable(allocator, tokens)
    assert other.register_prefix() == 4  # only the computed block may be adopted
    other.release()

    table.num_computed_tokens = 8
    table.publish_computed_blocks()
    assert allocator.num_cached_blocks == 2
    table.release()


def test_appending_a_token_does_not_publish_its_block():
    """The exact blocker: a sampled token fills a block before its K/V exists."""
    allocator = BlockAllocator(num_blocks=32, block_size=4)
    table = BlockTable(allocator, list(range(3)))
    table.ensure_capacity(3)
    table.num_computed_tokens = 3

    table.append_tokens([99])  # block is now "full" by token count ...
    table.publish_computed_blocks()
    assert allocator.num_cached_blocks == 0  # ... but token 99 has no K/V yet

    table.num_computed_tokens = 4  # the next forward pass computes it
    table.publish_computed_blocks()
    assert allocator.num_cached_blocks == 1

    other = BlockTable(allocator, list(range(3)) + [99])
    assert other.register_prefix() == 0  # a whole-prefix match is never handed out
    other.release()
    table.release()
