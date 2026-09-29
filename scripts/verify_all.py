"""
Consolidated end-to-end verification for faostat-corr-explorer.

Runs the four per-milestone verification scripts in the order they depend
on each other's artifacts, so the whole application can be checked in one
command instead of milestone by milestone:

    .venv\\Scripts\\python.exe scripts\\verify_all.py

    verify_milestone2.py  - builds the QCL cache, inspects it directly.
    verify_milestone3.py  - builds the correlation store from that cache.
    verify_milestone4.py  - bulk fallback, incremental refresh (live checks
                            against the real FAOSTAT API and bulk host -
                            needs network access and, for the bulk-fallback
                            check, .env credentials for the API leg).
    verify_milestone5.py  - heatmap, export, config-hash audit (local cache
                            only - no network access).

There is no verify_milestone1.py: the Milestone 1 slice (auth, one domain to
cache, a minimal explorer page) was verified inline during that milestone,
before this script-per-milestone pattern started.

Each script re-runs the unit test suite as its own first step (cheap - a
couple of seconds), so running all four here does re-run it four times;
that redundancy is the price of keeping each script independently runnable
on its own, which is intentional (e.g. re-running just verify_milestone5.py
after a Milestone-5-only change). This script stops at the first failure
with that script's own error output, rather than continuing past a broken
prerequisite.
"""

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent

SCRIPTS = [
    "verify_milestone2.py",
    "verify_milestone3.py",
    "verify_milestone4.py",
    "verify_milestone5.py",
]


def main() -> None:
    for script in SCRIPTS:
        print(f"\n{'=' * 70}\nRunning {script}\n{'=' * 70}")
        result = subprocess.run([sys.executable, script], cwd=REPO_ROOT)
        if result.returncode != 0:
            print(
                f"\nFAILED: {script} exited with code {result.returncode}. "
                "Fix this before the scripts after it, which build on its "
                "artifacts, can be expected to pass."
            )
            sys.exit(1)
        print(f"\nOK: {script}")

    print(
        f"\n{'=' * 70}\n"
        "All milestone verification scripts passed. Each script also printed "
        "a manual checklist for the parts that need a human eye on the "
        "running Streamlit app - see README.md's \"Verification\" checklist "
        "for the consolidated version of those.\n"
        f"{'=' * 70}"
    )


if __name__ == "__main__":
    main()
