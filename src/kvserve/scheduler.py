"""Schedulers decide, each engine step, which sequences run and own their KV.

- `ContinuousScheduler`: iteration-level scheduling over a paged cache. Every
  step it extends running sequences by one token, then admits waiting ones
  while blocks and the token budget allow. Finished sequences leave at once.
  When blocks run out it preempts the newest sequence and later recomputes it.
- `StaticScheduler`: classic batch serving over contiguous reservations. A
  batch is formed, runs until its longest member ends, and only then is the
  next batch formed. Finished members still occupy a slot and compute (they
  are the padding rows of a padded batch). `batch_size=1` is naive serving.
"""

from collections import deque
from dataclasses import dataclass, field

from kvserve.cache import BlockManager, ContiguousAllocator
from kvserve.sequence import SeqStatus, Sequence


@dataclass
class Batch:
    prefills: list[Sequence] = field(default_factory=list)
    decodes: list[Sequence] = field(default_factory=list)

    @property
    def is_empty(self) -> bool:
        return not self.prefills and not self.decodes

    @property
    def seqs(self) -> list[Sequence]:
        return self.prefills + self.decodes


class ContinuousScheduler:
    def __init__(self, allocator: BlockManager, max_num_seqs: int, max_batched_tokens: int):
        self.allocator = allocator
        self.max_num_seqs = max_num_seqs
        self.max_batched_tokens = max_batched_tokens
        self.watermark = max(1, allocator.num_blocks // 100)
        self.waiting: deque[Sequence] = deque()
        self.running: list[Sequence] = []  # admission order, oldest first
        self.num_preemptions = 0

    def add(self, seq: Sequence) -> None:
        self.waiting.append(seq)

    def has_work(self) -> bool:
        return bool(self.waiting or self.running)

    def schedule(self) -> Batch:
        batch = Batch()
        preempted = False

        i = 0
        while i < len(self.running):
            seq = self.running[i]
            pos = seq.num_tokens - 1  # last sampled token, not yet in the cache
            if (
                self.allocator.needs_new_block(seq.seq_id, pos)
                and not self.allocator.num_free_blocks
            ):
                self._preempt(self.running.pop())  # newest first; may be `seq` itself
                preempted = True
                continue
            self.allocator.append_slot(seq.seq_id, pos)
            batch.decodes.append(seq)
            i += 1

        budget = self.max_batched_tokens - len(batch.decodes)
        while self.waiting and not preempted and len(self.running) < self.max_num_seqs:
            seq = self.waiting[0]
            n = seq.num_tokens
            if n > budget and not batch.is_empty:
                break
            watermark = self.watermark if self.running else 0
            if not self.allocator.can_allocate(n, watermark):
                break
            self.allocator.allocate(seq.seq_id, n)
            self.waiting.popleft()
            seq.status = SeqStatus.RUNNING
            self.running.append(seq)
            batch.prefills.append(seq)
            budget -= n
        return batch

    def on_finished(self, seq: Sequence) -> None:
        self.running.remove(seq)
        self.allocator.free(seq.seq_id)

    def abort(self, seq: Sequence) -> None:
        if seq in self.waiting:
            self.waiting.remove(seq)
        elif seq in self.running:
            self.on_finished(seq)

    def _preempt(self, seq: Sequence) -> None:
        self.allocator.free(seq.seq_id)
        seq.status = SeqStatus.WAITING
        self.waiting.appendleft(seq)  # outputs kept; prompt+outputs re-prefilled later
        self.num_preemptions += 1


class StaticScheduler:
    def __init__(self, allocator: ContiguousAllocator, batch_size: int):
        self.allocator = allocator
        self.batch_size = min(batch_size, allocator.num_seqs)
        self.waiting: deque[Sequence] = deque()
        self.batch: list[Sequence] = []
        self.num_preemptions = 0

    @property
    def running(self) -> list[Sequence]:
        return [s for s in self.batch if not s.is_finished]

    def add(self, seq: Sequence) -> None:
        self.waiting.append(seq)

    def has_work(self) -> bool:
        return bool(self.waiting) or any(not s.is_finished for s in self.batch)

    def schedule(self) -> Batch:
        if self.batch and all(s.is_finished for s in self.batch):
            for s in self.batch:
                self.allocator.free(s.seq_id)
            self.batch = []
        if self.batch:
            return Batch(decodes=list(self.batch))
        while self.waiting and len(self.batch) < self.batch_size:
            seq = self.waiting.popleft()
            self.allocator.allocate(seq.seq_id, seq.num_tokens)
            seq.status = SeqStatus.RUNNING
            self.batch.append(seq)
        return Batch(prefills=list(self.batch))

    def on_finished(self, seq: Sequence) -> None:
        pass  # keeps its slot and keeps computing until the whole batch is done

    def abort(self, seq: Sequence) -> None:
        if seq in self.waiting:
            self.waiting.remove(seq)
