"""BLAS thread-count control.

This module exists because of a measured, reproducible pathology. On a 12-vCPU
Windows box, OpenBLAS defaults to 12 threads, and every *small* GEMM then costs
~4 ms of thread-synchronisation overhead — regardless of how little work it does:

    (4,576) @ (576,1536)      1 thread: 0.47 ms      12 threads: 3.81 ms
    (32,576) @ (576,1536)     1 thread: 0.90 ms      12 threads: 4.95 ms
    (1024,576) @ (576,1536)   1 thread: 18.7 ms      12 threads: 11.0 ms

A transformer layer issues seven such matmuls and the model has 30 layers, so a
decode step makes ~210 small BLAS calls: roughly 190 ms at 1 thread versus 800 ms
at 12. End to end that was 34.2 tok/s at 2 threads against 15.9 tok/s at 12, with
TTFT dropping from 1246 ms to 146 ms.

The lesson generalises: BLAS parallelism pays off only when the work per call is
large enough to amortise a barrier. For inference, the engine is already the unit
of parallelism (continuous batching packs many sequences into one step); making
each matmul internally parallel fights that, and on CPU adds more than it removes.

So threads are capped by default, scaled to the machine, and overridable.

Pros/cons of this approach:
  + 2-7x latency improvement on oversubscribed/VM hardware with no code changes
    to the model.
  - The optimal count is machine-dependent; a 32-core bare-metal server with big
    prefills would want more. Hence the override knob rather than a hard constant.
"""

from __future__ import annotations

import os
from contextlib import AbstractContextManager

try:  # optional dependency: the engine still works, just with default threading
    from threadpoolctl import threadpool_info, threadpool_limits
except ImportError:  # pragma: no cover - fallback path
    threadpool_limits = None  # type: ignore[assignment]
    threadpool_info = None  # type: ignore[assignment]


def default_blas_threads(cpu_count: int | None = None) -> int:
    """Pick a conservative default thread count.

    Measured end-to-end on a 12-vCPU machine serving SmolLM2-135M (48 tokens,
    greedy): 2 threads = 37.2 tok/s / 152 ms TTFT, 3 threads = 28.2 / 175 ms,
    6 threads = 30.7 / 178 ms, 12 threads = 15.9 / 1246 ms. Two threads won, and
    the gap to 12 threads is 2.3x throughput and 8x TTFT.

    The model's matrices are small (hidden 576-896), so a matmul cannot amortise
    more than a couple of barriers. Machines with a different BLAS or much larger
    matrices may prefer more; hence the override rather than a hard cap.
    """
    cpus = cpu_count or os.cpu_count() or 1
    return max(1, min(2, cpus))


class BlasThreadLimiter(AbstractContextManager):
    """Context manager that pins BLAS/OpenMP thread counts, if threadpoolctl exists."""

    def __init__(self, threads: int | None = None) -> None:
        self.requested = threads if threads is not None else default_blas_threads()
        self._handle: object | None = None
        self._entered = False

    def __enter__(self) -> BlasThreadLimiter:
        if threadpool_limits is not None and self.requested > 0:
            self._handle = threadpool_limits(limits=self.requested)
            self._handle.__enter__()  # type: ignore[attr-defined]
            self._entered = True
        return self

    def __exit__(self, *exc_info: object) -> None:
        if self._entered and self._handle is not None:
            self._handle.__exit__(*exc_info)  # type: ignore[attr-defined]
            self._entered = False
            self._handle = None

    @staticmethod
    def current() -> list[dict[str, object]]:
        """Report the active thread pools (used by ``/stats`` and the CLI)."""
        if threadpool_info is None:
            return []
        return list(threadpool_info())
