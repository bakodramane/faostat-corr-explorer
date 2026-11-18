"""Time and peak memory of the one-target explorer calls, one fresh process each.

    python scripts/benchmark_one_target.py            # the review's 6,000 x 1,200 case, 5 runs each
    python scripts/benchmark_one_target.py --widths 600 1200 2400 4800

Each measurement runs in its own subprocess with two OpenBLAS threads. The
matrix is the one in docs/correlation-review-prompt.md: float32 standard normal
from numpy's default_rng(42), the 25% of cells whose next float32 uniform draw
is below 0.25 set to NaN, 100 areas x 60 years in area-major order, target
column 0, default thresholds. `official` is a second matrix of 0/1 flags (a
uniform draw below 0.7), NaN wherever the value is.

To compare two revisions, point PYTHONPATH at each one's src/ directory:

    PYTHONPATH=/path/to/baseline/src python scripts/benchmark_one_target.py

Reported per call: median elapsed seconds, median peak RSS of the whole
process (what the review quotes), and median growth in RSS during the call
alone (peak minus the resident size just before it, measured after resetting
the kernel's high-water mark, Linux only).
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys

MODES = ("ranked", "ranked_official", "gap", "official")


def _status_kib(field: str) -> int:
    with open("/proc/self/status") as handle:
        for line in handle:
            if line.startswith(field + ":"):
                return int(line.split()[1])
    return 0


def _reset_high_water_mark() -> bool:
    try:
        with open("/proc/self/clear_refs", "w") as handle:
            handle.write("5")
        return True
    except OSError:
        return False


def run_one(mode: str, rows: int, cols: int) -> dict:
    import gc
    import time

    import numpy as np

    import faostat_corr
    from faostat_corr.engine.correlate import official_share_one_vs_all, one_vs_all_ranked
    from faostat_corr.engine.coverage import gap_coverage

    rng = np.random.default_rng(42)
    matrix = rng.standard_normal((rows, cols), dtype=np.float32)
    matrix[rng.random((rows, cols), dtype=np.float32) < 0.25] = np.nan
    official = None
    if mode in ("ranked_official", "official"):
        official = (rng.random((rows, cols), dtype=np.float32) < 0.7).astype(np.float32)
        official[np.isnan(matrix)] = np.nan
    n_years = 60
    keys = [(f"A{i // n_years}", 1961 + i % n_years) for i in range(rows)]
    variables = list(range(cols))
    gc.collect()
    have_reset = _reset_high_water_mark()
    before = _status_kib("VmRSS")
    before_hwm = _status_kib("VmHWM")

    start = time.perf_counter()
    if mode == "ranked":
        result = one_vs_all_ranked(matrix, variables, {}, 0, keys)
        checksum = float(result["r"].sum())
        size = len(result)
    elif mode == "ranked_official":
        result = one_vs_all_ranked(matrix, variables, {}, 0, keys, official_matrix=official)
        checksum = float(result["r"].sum() + np.nansum(result["official_share"]))
        size = len(result)
    elif mode == "gap":
        result = gap_coverage(matrix, 0, keys)
        checksum = float(np.nansum(result["gap_fill_share"]))
        size = len(result)
    else:
        result = official_share_one_vs_all(matrix, official, 0, min_overlap=30)
        checksum = float(np.nansum(result))
        size = len(result)
    elapsed = time.perf_counter() - start

    peak = _status_kib("VmHWM")
    return {
        "mode": mode,
        "rows": rows,
        "cols": cols,
        "elapsed_s": elapsed,
        "peak_rss_mib": peak / 1024,
        "rss_before_mib": before / 1024,
        "growth_mib": (peak - before) / 1024 if have_reset else None,
        "hwm_before_call_mib": before_hwm / 1024,
        "result_size": size,
        "checksum": checksum,
        "package": os.path.dirname(faostat_corr.__file__),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--worker", choices=MODES, help=argparse.SUPPRESS)
    parser.add_argument("--rows", type=int, default=6000)
    parser.add_argument("--widths", type=int, nargs="+", default=[1200])
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    args = parser.parse_args()

    if args.worker:
        print(json.dumps(run_one(args.worker, args.rows, args.widths[0])))
        return

    env = {**os.environ, "OPENBLAS_NUM_THREADS": "2", "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"}
    print(f"{'call':<16}{'width':>7}{'time s':>9}{'peak MiB':>10}{'growth MiB':>12}  result")
    for width in args.widths:
        for mode in args.modes:
            runs = []
            for _ in range(args.runs):
                out = subprocess.run(
                    [sys.executable, __file__, "--worker", mode, "--rows", str(args.rows), "--widths", str(width)],
                    check=True, capture_output=True, text=True, env=env,
                ).stdout
                runs.append(json.loads(out))
            growth = [r["growth_mib"] for r in runs if r["growth_mib"] is not None]
            print(
                f"{mode:<16}{width:>7}{statistics.median(r['elapsed_s'] for r in runs):>9.3f}"
                f"{statistics.median(r['peak_rss_mib'] for r in runs):>10.0f}"
                f"{statistics.median(growth) if growth else float('nan'):>12.0f}"
                f"  size={runs[0]['result_size']} checksum={runs[0]['checksum']:.6f}"
            )
    print(f"package: {runs[0]['package']}")


if __name__ == "__main__":
    main()
