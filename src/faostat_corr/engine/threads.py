"""How many threads the BLAS library behind numpy's matrix products uses.

OpenBLAS starts one thread per logical CPU by default. On a laptop with
mixed performance and efficiency cores (measured on an Intel Core Ultra 5
125U, 14 logical CPUs) that ran the top-K kernel about 4x slower than 6-8
threads, because the fast cores wait for the slow ones on every block.
Half the logical CPUs - the physical core count on a machine with
hyper-threading - came within about 10% of the best setting there, and is
the usual sweet spot for BLAS on servers too, so it's the default here.

Set FAOSTAT_CORR_THREADS (or pass --threads) to choose a number; 0 leaves
the library's own default alone. An explicit OPENBLAS_NUM_THREADS,
OMP_NUM_THREADS or MKL_NUM_THREADS is respected and not overridden.
"""

from __future__ import annotations

import logging
import os

from threadpoolctl import threadpool_limits

logger = logging.getLogger(__name__)

THREADS_ENV_VAR = "FAOSTAT_CORR_THREADS"
_BLAS_ENV_VARS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")


def default_thread_count() -> int | None:
    """The BLAS thread count to apply, or None to leave the library alone."""
    explicit = os.environ.get(THREADS_ENV_VAR, "").strip()
    if explicit:
        count = int(explicit)
        return count if count > 0 else None
    if any(os.environ.get(name, "").strip() for name in _BLAS_ENV_VARS):
        return None
    return max(1, (os.cpu_count() or 2) // 2)


def limit_blas_threads(count: int | None = None) -> int | None:
    """Cap BLAS threads for the rest of the process; returns the count
    applied, or None if left unchanged. `count` None means
    default_thread_count(); 0 means leave the library's own default."""
    if count is None:
        count = default_thread_count()
    if not count:
        return None
    threadpool_limits(limits=count, user_api="blas")
    logger.debug("Limited BLAS to %d threads.", count)
    return count
