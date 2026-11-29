"""Request and event types shared by the engine, scheduler and API layers.

Keeping these in one small module means the scheduler can manipulate requests
without importing FastAPI, and the API layer can consume events without knowing
anything about blocks or batches.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum

from ..cache.blocks import BlockTable
from .sampler import SamplingParams


class RequestStatus(str, Enum):
    WAITING = "waiting"
    RUNNING = "running"
    FINISHED = "finished"
    ABORTED = "aborted"


class FinishReason(str, Enum):
    STOP = "stop"
    LENGTH = "length"
    ABORT = "abort"
    ERROR = "error"


@dataclass(frozen=True)
class TokenEvent:
    """One sampled token. ``index`` is 0-based within the completion."""

    token_id: int
    index: int


@dataclass(frozen=True)
class FinishEvent:
    """Terminal event. Always emitted exactly once, whatever the reason."""

    finish_reason: str
    output_token_ids: tuple[int, ...]
    num_prompt_tokens: int
    time_to_first_token: float | None
    total_time: float


@dataclass(frozen=True)
class ErrorEvent:
    message: str
    error_type: str = "server_error"


OutputEvent = TokenEvent | FinishEvent | ErrorEvent


@dataclass(eq=False)
class Request:
    """A single generation request and its mutable runtime state.

    ``eq=False`` gives identity hashing, which is what we want: two requests for
    the same prompt are still distinct objects and must be tracked separately.

    The engine owns ``block_table``, ``status`` and timing; the API layer only
    reads them. ``sink`` is the consumer callback — a plain callable so the engine
    never imports asyncio, and the CLI can consume tokens synchronously.
    """

    request_id: str
    prompt_token_ids: list[int]
    sampling_params: SamplingParams
    model: str = ""
    arrival_time: float = field(default_factory=time.perf_counter)
    status: RequestStatus = RequestStatus.WAITING
    output_token_ids: list[int] = field(default_factory=list)
    block_table: BlockTable | None = None
    finish_reason: FinishReason | None = None
    first_token_time: float | None = None
    last_token_time: float | None = None
    sink: Callable[[OutputEvent], None] | None = None
    error: str | None = None
    # Metrics bookkeeping (kept on the request so the scheduler stays dumb).
    num_preemptions: int = 0

    @classmethod
    def create(
        cls,
        prompt_token_ids: list[int],
        sampling_params: SamplingParams,
        *,
        model: str = "",
        request_id: str | None = None,
        sink: Callable[[OutputEvent], None] | None = None,
    ) -> Request:
        return cls(
            request_id=request_id or f"cmpl-{uuid.uuid4().hex[:24]}",
            prompt_token_ids=list(prompt_token_ids),
            sampling_params=sampling_params,
            model=model,
            sink=sink,
        )

    # -- geometry -------------------------------------------------------------
    @property
    def num_prompt_tokens(self) -> int:
        return len(self.prompt_token_ids)

    @property
    def num_output_tokens(self) -> int:
        return len(self.output_token_ids)

    @property
    def num_tokens(self) -> int:
        """Total tokens in the sequence, prompt plus generated."""
        return len(self.prompt_token_ids) + len(self.output_token_ids)

    @property
    def num_computed_tokens(self) -> int:
        return 0 if self.block_table is None else self.block_table.num_computed_tokens

    @property
    def num_blocks_allocated(self) -> int:
        """Physical blocks currently backing this sequence (0 when preempted)."""
        return 0 if self.block_table is None else len(self.block_table.block_ids)

    @property
    def is_finished(self) -> bool:
        return self.status in (RequestStatus.FINISHED, RequestStatus.ABORTED)

    # -- findings -------------------------------------------------------------
    def all_token_ids(self) -> list[int]:
        return self.prompt_token_ids + self.output_token_ids

    def emit(self, event: OutputEvent) -> None:
        if self.sink is not None:
            self.sink(event)

    def record_token(self, token_id: int) -> None:
        """Append a sampled token to both the request and its KV block table."""
        now = time.perf_counter()
        if self.first_token_time is None:
            self.first_token_time = now
        self.last_token_time = now
        self.output_token_ids.append(token_id)
        if self.block_table is not None:
            self.block_table.append_tokens([token_id])
        self.emit(TokenEvent(token_id=token_id, index=len(self.output_token_ids) - 1))

    def finish(self, reason: FinishReason) -> None:
        if self.is_finished:
            return
        self.finish_reason = reason
        self.status = RequestStatus.FINISHED if reason is not FinishReason.ABORT else RequestStatus.ABORTED
        if self.block_table is not None:
            self.block_table.release()
        now = time.perf_counter()
        self.emit(
            FinishEvent(
                finish_reason=reason.value,
                output_token_ids=tuple(self.output_token_ids),
                num_prompt_tokens=self.num_prompt_tokens,
                time_to_first_token=(
                    None if self.first_token_time is None else self.first_token_time - self.arrival_time
                ),
                total_time=now - self.arrival_time,
            )
        )

    def fail(self, message: str, error_type: str = "server_error") -> None:
        self.error = message
        self.status = RequestStatus.FINISHED
        if self.block_table is not None:
            self.block_table.release()
        self.emit(ErrorEvent(message=message, error_type=error_type))
