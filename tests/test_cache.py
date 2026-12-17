import pytest

from kvserve.cache import BlockManager, ContiguousAllocator, OutOfKVCache


def test_allocate_rounds_up_to_whole_blocks():
    bm = BlockManager(num_blocks=4, block_size=16)
    bm.allocate(seq_id=1, n_tokens=17)
    assert len(bm.block_table(1)) == 2
    assert bm.num_free_blocks == 2


def test_slots_map_positions_through_block_table():
    bm = BlockManager(num_blocks=4, block_size=16)
    bm.allocate(1, 1)
    bm.allocate(2, 20)
    b0, b1 = bm.block_table(2)
    assert bm.slots(2, 20) == [b0 * 16 + i for i in range(16)] + [b1 * 16 + i for i in range(4)]


def test_append_slot_takes_new_block_only_at_boundary():
    bm = BlockManager(num_blocks=4, block_size=16)
    bm.allocate(1, 16)
    assert bm.num_free_blocks == 3
    assert not bm.needs_new_block(1, pos=15)
    assert bm.needs_new_block(1, pos=16)
    slot = bm.append_slot(1, pos=16)
    assert bm.num_free_blocks == 2
    assert slot == bm.block_table(1)[1] * 16
    bm.append_slot(1, pos=17)
    assert bm.num_free_blocks == 2


def test_exhaustion_raises_and_leaves_state_unchanged():
    bm = BlockManager(num_blocks=2, block_size=16)
    bm.allocate(1, 32)
    assert not bm.can_allocate(1)
    with pytest.raises(OutOfKVCache):
        bm.allocate(2, 1)
    with pytest.raises(OutOfKVCache):
        bm.append_slot(1, pos=32)
    assert bm.block_table(1) and bm.num_free_blocks == 0


def test_watermark_reserves_free_blocks():
    bm = BlockManager(num_blocks=4, block_size=16)
    assert bm.can_allocate(48, watermark=1)
    assert not bm.can_allocate(49, watermark=1)


def test_free_returns_blocks_and_double_free_raises():
    bm = BlockManager(num_blocks=4, block_size=16)
    bm.allocate(1, 40)
    bm.free(1)
    assert bm.num_free_blocks == 4
    with pytest.raises(KeyError):
        bm.free(1)


def test_shared_block_freed_only_when_last_owner_frees():
    bm = BlockManager(num_blocks=4, block_size=16)
    bm.allocate(1, 16)
    bm.fork(src_seq_id=1, dst_seq_id=2)
    assert bm.block_table(2) == bm.block_table(1)
    bm.free(1)
    assert bm.num_free_blocks == 3
    bm.free(2)
    assert bm.num_free_blocks == 4


def test_contiguous_reserves_max_len_per_sequence():
    ca = ContiguousAllocator(num_seqs=2, max_len=8)
    ca.allocate(10, n_tokens=3)
    ca.allocate(11, n_tokens=1)
    assert not ca.can_allocate(1)
    with pytest.raises(OutOfKVCache):
        ca.allocate(12, 1)
    assert ca.slots(11, 3) == [ca.slots(11, 1)[0] + i for i in range(3)]
    assert set(ca.slots(10, 8)).isdisjoint(ca.slots(11, 8))
    assert ca.append_slot(10, pos=7) == ca.slots(10, 8)[7]
    with pytest.raises(OutOfKVCache):
        ca.append_slot(10, pos=8)
    ca.free(10)
    assert ca.can_allocate(1)
    assert not ca.can_allocate(9)
