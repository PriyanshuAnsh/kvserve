"""Runs the synchronous engine loop on its own thread and fans tokens out to
asyncio consumers (HTTP handlers), so forward passes never block the event loop."""

import asyncio
import itertools
import logging
import queue
import threading
from collections.abc import AsyncIterator
from dataclasses import dataclass

from kvserve.engine import LLMEngine
from kvserve.sequence import SamplingParams

log = logging.getLogger("kvserve")


@dataclass
class TokenEvent:
    token_id: int
    finish_reason: str | None


class EngineError(RuntimeError):
    """Sent to clients when the engine fails; details stay in the server log."""

    def __init__(self, message: str = "internal engine error"):
        super().__init__(message)


class AsyncLLMEngine:
    def __init__(self, engine: LLMEngine):
        self.engine = engine
        self.stats = engine.stats()
        self._inbox: queue.Queue = queue.Queue()
        self._keys = itertools.count()
        self._streams: dict[int, tuple[asyncio.AbstractEventLoop, asyncio.Queue]] = {}
        self._key_to_seq: dict[int, int] = {}
        self._seq_to_key: dict[int, int] = {}
        self._thread: threading.Thread | None = None
        self._running = False

    def start(self) -> None:
        self._running = True
        self._thread = threading.Thread(target=self._loop, name="kvserve-engine", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        self._inbox.put(None)
        if self._thread:
            self._thread.join(timeout=10)

    def validate(self, prompt_ids: list[int]) -> None:
        """Raise ValueError for a request the engine would reject (safe from any thread)."""
        self.engine.validate_request(prompt_ids)

    async def generate(
        self, prompt_ids: list[int], params: SamplingParams
    ) -> AsyncIterator[TokenEvent]:
        self.validate(prompt_ids)
        key = next(self._keys)
        q: asyncio.Queue = asyncio.Queue()
        self._streams[key] = (asyncio.get_running_loop(), q)
        self._inbox.put(("add", key, prompt_ids, params))
        finished = False
        try:
            while True:
                event = await q.get()
                if isinstance(event, Exception):
                    finished = True
                    raise event
                yield event
                if event.finish_reason is not None:
                    finished = True
                    return
        finally:
            if not finished:
                self._inbox.put(("abort", key))

    # --- engine thread -------------------------------------------------------

    def _loop(self) -> None:
        while self._running:
            try:
                if not self._drain(block=not self.engine.has_work()):
                    break
            except Exception:  # never let a bad command kill the engine thread
                log.exception("engine command failed")
                self._fail_all(EngineError())
                continue
            if not self.engine.has_work():
                continue
            try:
                outputs = self.engine.step()
            except Exception:  # keep serving: fail in-flight requests, not the server
                log.exception("engine step failed")
                self._fail_all(EngineError())
                continue
            for out in outputs:
                key = self._seq_to_key.get(out.seq.seq_id)
                if key is None:
                    continue
                self._send(key, TokenEvent(out.token_id, out.seq.finish_reason))
                if out.finished:
                    self._forget(key)
            self.stats = self.engine.stats()

    def _drain(self, block: bool) -> bool:
        """Apply queued add/abort commands. Returns False on shutdown."""
        try:
            cmd = self._inbox.get(timeout=0.5) if block else self._inbox.get_nowait()
        except queue.Empty:
            return True
        while True:
            if cmd is None:
                return False
            self._apply(cmd)
            try:
                cmd = self._inbox.get_nowait()
            except queue.Empty:
                return True

    def _apply(self, cmd: tuple) -> None:
        if cmd[0] == "add":
            _, key, prompt_ids, params = cmd
            try:
                seq = self.engine.add_request(prompt_ids, params)
            except Exception as e:
                if not isinstance(e, ValueError):
                    log.exception("add_request failed")
                    e = EngineError()
                self._send(key, e)
                self._streams.pop(key, None)
                return
            self._key_to_seq[key] = seq.seq_id
            self._seq_to_key[seq.seq_id] = key
        elif cmd[0] == "abort":
            key = cmd[1]
            if (seq_id := self._key_to_seq.get(key)) is not None:
                self.engine.abort(seq_id)
            self._forget(key)
        self.stats = self.engine.stats()

    def _send(self, key: int, item) -> None:
        if stream := self._streams.get(key):
            loop, q = stream
            loop.call_soon_threadsafe(q.put_nowait, item)

    def _forget(self, key: int) -> None:
        self._streams.pop(key, None)
        if (seq_id := self._key_to_seq.pop(key, None)) is not None:
            self._seq_to_key.pop(seq_id, None)

    def _fail_all(self, err: Exception) -> None:
        for key in list(self._streams):
            if (seq_id := self._key_to_seq.get(key)) is not None:
                self.engine.abort(seq_id)
            self._send(key, err)
            self._forget(key)
