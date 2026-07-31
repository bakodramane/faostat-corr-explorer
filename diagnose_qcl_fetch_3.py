"""
Third diagnostic for the QCL full-domain fetch failure.

Element-level chunking (one element, every item/area/year) timed out with
a 504 after ninety seconds. Element combined with item succeeded quickly.
This script tests item-level chunking as the likely correct grain: one
item, every element/area/year. It also reads the real QCL item count, so
the per-item timing gives a rough estimate of total build time before
that approach is written into fetcher.py.

Run from the repository root with the virtual environment active:

    python diagnose_qcl_fetch_3.py
"""

import os
import sys
import time

import faostat
from dotenv import load_dotenv

load_dotenv()

username = os.environ.get("FAOSTAT_USERNAME")
password = os.environ.get("FAOSTAT_PASSWORD")

if not username or not password:
    print("FAOSTAT_USERNAME or FAOSTAT_PASSWORD missing from .env")
    sys.exit(1)

faostat.set_requests_args(username=username, password=password)
print("Authenticated.\n")

# 1. Read the real item list, so the feasibility estimate is grounded in
#    the actual count rather than assumed.
print("=== QCL item count ===")
items = faostat.get_par("QCL", "item")
print(f"Total items: {len(items)}")

# 2. Item-level chunk: item 15 (wheat), no element filter, whole domain
#    otherwise. This is the unit a full build would loop over if this
#    grain proves viable.
print("\n=== Test D: whole domain filtered to item 15 (wheat) only ===")
start = time.time()
try:
    df = faostat.get_data_df("QCL", pars={"item": "15"})
    elapsed = time.time() - start
    print(f"OK: {len(df):,} rows returned in {elapsed:.1f}s")
    est_total_seconds = elapsed * len(items)
    print(
        f"\nRough full-build estimate at this rate: "
        f"{est_total_seconds / 60:.1f} minutes across all {len(items)} items, "
        f"if every item behaves similarly. Larger or more widely reported "
        f"items will take longer than wheat, so treat this as a floor "
        f"rather than a firm estimate."
    )
except Exception as exc:  # noqa: BLE001
    elapsed = time.time() - start
    print(f"FAILED after {elapsed:.1f}s: {exc}")
    print(
        "\nItem-level chunking is also too coarse. The next grain to try "
        "is element combined with item together, looping over both, which "
        "will mean substantially more API calls but should stay well "
        "within the timeout on each one."
    )

print(
    "\nIf Test D succeeds, item-level chunking is a workable near-term "
    "fix for fetcher.py, with the estimate above indicating whether the "
    "total build time is practical. If it fails, element-and-item pairing "
    "is the fallback grain, and the bulk-download fallback from "
    "Milestone 4 remains the right answer for true resilience regardless, "
    "since chunking only helps when the API itself is up and responsive."
)
