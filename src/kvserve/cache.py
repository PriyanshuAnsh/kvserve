"""KV-cache slot allocators.

Both allocators hand out *slots* in the shared `KVPool` (see attention.py) and
share one interface, so the engine is agnostic to which one it runs with:

- `BlockManager` (paged): memory comes in fixed-size blocks taken from a free
  list as a sequence grows. Waste is at most one partly filled block per
  sequence.
- `ContiguousAllocator` (baselines): every sequence reserves `max_len` slots
  up front, the way a padded KV-cache tensor does, whether it uses them or not.
"""

from collections import deque


class OutOfKVCache(RuntimeError):
    pass


class BlockManager:
    def __init__(self, num_blocks: int, block_size: int = 16):
        self.num_blocks = num_blocks
        self.block_size = block_size
        self._free: deque[int] = deque(range(num_blocks))
        self._ref = [0] * num_blocks
        self._tables: dict[int, list[int]] = {}

    @property
    def num_free_blocks(self) -> int:
        return len(self._free)

    @property
    def capacity_tokens(self) -> int:
        return self.num_blocks * self.block_size

    def blocks_needed(self, n_tokens: int) -> int:
        return -(-n_tokens // self.block_size)

    def can_allocate(self, n_tokens: int, watermark: int = 0) -> bool:
        return self.num_free_blocks - self.blocks_needed(n_tokens) >= watermark

    def allocate(self, seq_id: int, n_tokens: int) -> list[int]:
        """Reserve blocks for positions 0..n_tokens-1 and return their slots."""
        if seq_id in self._tables:
            raise ValueError(f"sequence {seq_id} already has blocks")
        if not self.can_allocate(n_tokens):
            need, free = self.blocks_needed(n_tokens), self.num_free_blocks
            raise OutOfKVCache(f"need {need} blocks, {free} free")
        self._tables[seq_id] = [self._take() for _ in range(self.blocks_needed(n_tokens))]
        return self.slots(seq_id, n_tokens)

    def needs_new_block(self, seq_id: int, pos: int) -> bool:
        return pos >= len(self._tables[seq_id]) * self.block_size

    def append_slot(self, seq_id: int, pos: int) -> int:
        """Slot for the token at `pos`, taking a new block when `pos` starts one."""
        if self.needs_new_block(seq_id, pos):
            if not self._free:
                raise OutOfKVCache("no free blocks")
            self._tables[seq_id].append(self._take())
        return self._slot(self._tables[seq_id], pos)

    def slots(self, seq_id: int, n_tokens: int) -> list[int]:
        table = self._tables[seq_id]
        return [self._slot(table, p) for p in range(n_tokens)]

    def block_table(self, seq_id: int) -> list[int]:
        return list(self._tables[seq_id])

    def fork(self, src_seq_id: int, dst_seq_id: int) -> None:
        """Share all of `src`'s blocks with `dst` (ref-counted; basis for prefix caching)."""
        table = self._tables[src_seq_id]
        for b in table:
            self._ref[b] += 1
        self._tables[dst_seq_id] = list(table)

    def free(self, seq_id: int) -> None:
        for b in self._tables.pop(seq_id):
            self._ref[b] -= 1
            if self._ref[b] == 0:
                self._free.append(b)

    def _take(self) -> int:
        b = self._free.popleft()
        self._ref[b] = 1
        return b

    def _slot(self, table: list[int], pos: int) -> int:
        return table[pos // self.block_size] * self.block_size + pos % self.block_size


class ContiguousAllocator:
    def __init__(self, num_seqs: int, max_len: int):
        self.num_seqs = num_seqs
        self.max_len = max_len
        self._free: deque[int] = deque(range(num_seqs))
        self._region: dict[int, int] = {}

    @property
    def capacity_tokens(self) -> int:
        return self.num_seqs * self.max_len

    @property
    def num_free_seqs(self) -> int:
        return len(self._free)

    def can_allocate(self, n_tokens: int, watermark: int = 0) -> bool:
        return n_tokens <= self.max_len and len(self._free) > watermark

    def allocate(self, seq_id: int, n_tokens: int) -> list[int]:
        if seq_id in self._region:
            raise ValueError(f"sequence {seq_id} already has a region")
        if not self.can_allocate(n_tokens):
            raise OutOfKVCache("no free region or sequence longer than max_len")
        self._region[seq_id] = self._free.popleft()
        return self.slots(seq_id, n_tokens)

    def needs_new_block(self, seq_id: int, pos: int) -> bool:
        return False

    def append_slot(self, seq_id: int, pos: int) -> int:
        if pos >= self.max_len:
            raise OutOfKVCache(f"position {pos} exceeds max_len {self.max_len}")
        return self._region[seq_id] * self.max_len + pos

    def slots(self, seq_id: int, n_tokens: int) -> list[int]:
        base = self._region[seq_id] * self.max_len
        return list(range(base, base + n_tokens))

    def free(self, seq_id: int) -> None:
        self._free.append(self._region.pop(seq_id))
