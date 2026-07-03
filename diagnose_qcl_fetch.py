"""
Diagnostic script for the full-domain QCL fetch failure.

Purpose: isolate whether the 500 error is caused by requesting the entire
QCL domain unfiltered and unpaginated in one call, rather than by a
credentials, query, or code problem. Run from the repository root with the
virtual environment active:

    python diagnose_qcl_fetch.py

This does not modify any application code. It only calls the faostat
package directly and reports what happens, so the results are grounded in
your actual installed package rather than assumed behaviour.
"""

import inspect
import os
import sys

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

# 1. Inspect the real function signature and docstring, rather than
#    assuming how pagination is exposed.
print("=== faostat.get_data_df signature ===")
print(inspect.signature(faostat.get_data_df))
print("\n=== faostat.get_data_df docstring ===")
print(inspect.getdoc(faostat.get_data_df))

# 2. Small filtered pull, matching the pattern that worked during the
#    Milestone 2 session. This confirms the API, auth, and query path are
#    still healthy.
print("\n=== Test A: small filtered pull ===")
pars = {"element": "5510", "item": "15"}
try:
    df = faostat.get_data_df("QCL", pars=pars)
    print(f"OK: {len(df):,} rows returned")
except Exception as exc:  # noqa: BLE001
    print(f"FAILED: {exc}")

# 3. Unfiltered pull with a finite limit, to test whether bounding the
#    response size avoids the 500. If this succeeds where limit=-1 failed,
#    the cause is response size or timeout, not the query itself.
print("\n=== Test B: unfiltered pull, limit=5000 ===")
try:
    df = faostat.get_data_df("QCL", limit=5000)
    print(f"OK: {len(df):,} rows returned")
except Exception as exc:  # noqa: BLE001
    print(f"FAILED: {exc}")

print(
    "\nIf Test A succeeds and Test B fails the same way as the full build, "
    "the cause is the unbounded request size. If Test B also succeeds, "
    "pagination is a viable near-term fix ahead of Milestone 4's bulk "
    "fallback. If Test A fails too, something else has changed and is "
    "worth a fresh look before assuming a scale issue."
)
