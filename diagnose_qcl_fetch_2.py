"""
Follow-up diagnostic for the QCL full-domain fetch failure.

Purpose: confirm the correct FAOSTAT element code for Production, rerun a
filtered pull against that real code, and test whether chunking the
request by a single dimension (one element code, no item filter, whole
domain otherwise) avoids the 500 seen with a fully unfiltered request.

Run from the repository root with the virtual environment active:

    python diagnose_qcl_fetch_2.py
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

# 1. Find the real element code(s) for Production, rather than guessing.
print("=== Elements matching 'production' ===")
elements = faostat.get_par("QCL", "element")
production_elements = {
    label: code for label, code in elements.items() if "production" in label.lower()
}
for label, code in production_elements.items():
    print(f"{code}: {label}")

if not production_elements:
    print("No element label contains 'production'; inspect the full list below.")
    print(elements)
    sys.exit(1)

# Use the first match for the remaining tests.
production_label, production_code = next(iter(production_elements.items()))
print(f"\nUsing element {production_code} ({production_label}) for the tests below.")

# 2. Rerun a small filtered pull against the real code, to properly
#    confirm the filtered path, since the earlier Test A used a guessed
#    code and returned zero rows.
print("\n=== Test A2: filtered pull, real element code, item 15 (wheat) ===")
try:
    df = faostat.get_data_df("QCL", pars={"element": production_code, "item": "15"})
    print(f"OK: {len(df):,} rows returned")
    if len(df) == 0:
        print("Still zero rows; the item code may also need confirming via get_par('QCL', 'item').")
except Exception as exc:  # noqa: BLE001
    print(f"FAILED: {exc}")

# 3. Chunk by a single dimension: one element code, no item filter, whole
#    domain otherwise. This is the unit a chunked full-domain build would
#    loop over, so its success or failure decides whether that approach
#    is viable.
print(f"\n=== Test C: whole domain filtered to element {production_code} only ===")
start = time.time()
try:
    df = faostat.get_data_df("QCL", pars={"element": production_code})
    elapsed = time.time() - start
    print(f"OK: {len(df):,} rows returned in {elapsed:.1f}s")
except Exception as exc:  # noqa: BLE001
    elapsed = time.time() - start
    print(f"FAILED after {elapsed:.1f}s: {exc}")

print(
    "\nIf Test C succeeds, chunking the full build by element code is a "
    "viable near-term fix, and the time taken gives a rough per-element "
    "cost for estimating a full loop across every QCL element. If Test C "
    "also fails, the bulk-download fallback from Milestone 4 is the "
    "appropriate path rather than a client-side chunking workaround."
)
