"""BLAS thread-count control, per inference phase.

This module exists because of a measured, reproducible pathology. On a 12-vCPU
Windows box, OpenBLAS defaults to 12 threads, and every *small* GEMM then pays for
thread synchronisation it cannot amortise:

    (4,576) @ (576,1536)       2 threads: 0.29 ms     12 threads: 2.37 ms
    (32,576) @ (576,1536)      2 threads: 0.42 ms     12 threads: 1.88 ms
    (1024,576) @ (576,1536)    2 threads: 9.77 ms     12 threads: 7.43 ms
    (2048,576) @ (576,1536)    2 threads: 17.8 ms     12 threads: 14.0 ms

A decode step issues ~210 small matmuls, so 12 threads per call made decode ~2x
slower end to end. A prefill issues *fewer, much larger* matmuls, where the 12
threads are finally worth it: the same workload's 1,024-token prefill gets faster,
not slower, with more threads.

So thread count is not one number: it is a function of how much work the forward
pass contains. The engine picks per forward pass from the table above (raw data in
``bench/results/microbench_blas.csv``): decode-sized batches use
:func:`default_blas_threads` (2), prefill-sized batches use
:func:`default_prefill_blas_threads` (up to 8). Both are overridable in
``EngineConfig``, and ``bench/diagnostics/blas_policy.py`` measures the policy
against a fixed thread count.

Pros/cons:
  + removes the decode-sized barrier tax and reclaims prefill parallelism;
  + the decision is derived from a committed table, not a hunch;
  - switching thread-pool limits has a small cost (paid on phase changes only);
  - the optimum is machine-dependent, so both counts stay configurable.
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
    """Threads for decode-sized forward passes (a handful of rows).

    Measured on a 12-vCPU machine: a (4,576)@(576,1536) matmul costs 0.29 ms with
    2 threads and 2.37 ms with 12, and a decode step issues ~210 of them. Two
    threads is the measured optimum for that shape on this class of machine.

    The model's matrices are small (hidden 576-896), so a matmul cannot amortise
    more than a couple of barriers. Machines with a different BLAS or much larger
    matrices may prefer more; hence the override rather than a hard cap.
    """
    cpus = cpu_count or os.cpu_count() or 1
    return max(1, min(2, cpus))


def default_prefill_blas_threads(cpu_count: int | None = None) -> int:
    """Threads for prefill-sized forward passes (hundreds to thousands of rows).

    Measured on the same 12-vCPU box (``bench/results/microbench_blas.csv``):
    (128,576) is 1.6x faster at 12 threads than at 2, (1024,576) 1.3x faster, and
    (2048,576) 1.3x faster — the opposite of the decode result. Eight threads is
    the conservative middle: it captures most of the win while leaving headroom on
    machines where the engine thread and BLAS threads otherwise contend.
    """
    cpus = cpu_count or os.cpu_count() or 1
    return max(1, min(8, cpus))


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
