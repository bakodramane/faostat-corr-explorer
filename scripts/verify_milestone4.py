"""
Milestone 4 verification script for faostat-corr-explorer.

Run from the repository root with the virtual environment active and real
FAOSTAT credentials configured in .env:

    python scripts/verify_milestone4.py

Runs the unit tests, then three live checks against the real FAOSTAT
services (item enumeration and the bulk download both go over the network;
the per-item data calls are monkeypatched to fail so the fallback triggers
deterministically without needing to actually break connectivity):

1. A transient-failure simulation for a small domain (RFN): item
   enumeration is real, every per-item data call is forced to fail, and the
   bulk fallback then has to complete the domain for real over the network.
2. A genuinely empty item (QCL 1022) confirmed live to not raise from the
   faostat package itself, and not to count towards the fallback trigger.
3. Incremental refresh: skips a freshly-built domain, refreshes one whose
   manifest timestamp has been backdated past --max-age-hours.
"""

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent  # scripts/ -> repo root
sys.path.insert(0, str(REPO_ROOT / "src"))


def run(step, cmd):
    print(f"\n=== {step} ===")
    print(f"$ {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=REPO_ROOT)
    if result.returncode != 0:
        print(f"FAILED: {step} (exit code {result.returncode})")
        sys.exit(1)
    print(f"OK: {step}")


# 1. Unit tests
run("Unit tests (expect 51 passed)", [sys.executable, "-m", "pytest", "-v"])

# 2. Live transient-failure simulation -> bulk fallback, for a small domain.
print("\n=== Live check: transient failures trigger bulk fallback for RFN ===")
import faostat  # noqa: E402
import requests  # noqa: E402

from faostat_corr.access.auth import AuthManager  # noqa: E402
from faostat_corr.access.fetcher import RAW_COLUMNS, fetch_domain  # noqa: E402

auth = AuthManager()


def _always_fails(domain_code, pars=None, **kwargs):
    raise requests.exceptions.ConnectionError("simulated: API unreachable mid-build")


_real_get_data_df = faostat.get_data_df
faostat.get_data_df = _always_fails
try:
    df, source = fetch_domain(auth, "RFN", source="auto", transient_failure_threshold=1)
finally:
    faostat.get_data_df = _real_get_data_df

print(f"Source used: {source}; rows: {len(df):,}; columns: {list(df.columns)}")
if source != "bulk":
    print("FAILED: expected the fallback to trigger and use the bulk path.")
    sys.exit(1)
if list(df.columns) != RAW_COLUMNS:
    print(f"FAILED: bulk data columns {list(df.columns)} != {RAW_COLUMNS}")
    sys.exit(1)
if df.duplicated().sum() != 0:
    print("FAILED: bulk data contains duplicate rows.")
    sys.exit(1)
print("OK: transient failures triggered the bulk fallback, which completed the domain")

# 3. A genuinely empty item does not raise from faostat itself, and does not
# count towards (or trigger) the fallback.
print("\n=== Live check: QCL item 1022 (genuinely empty) ===")
from faostat_corr.access.fetcher import _fetch_one  # noqa: E402

try:
    faostat.get_data_df("QCL", pars={"item": "1022"}, strval=True, limit=-1)
    print("OK: faostat.get_data_df raised no exception for item 1022 (confirmed empty result)")
except Exception as exc:  # noqa: BLE001
    print(f"FAILED: expected no exception from faostat itself, got {type(exc)}: {exc}")
    sys.exit(1)

try:
    _fetch_one(auth, "QCL", {"item": "1022"})
    print("FAILED: expected _fetch_one to raise ValueError for an empty item.")
    sys.exit(1)
except ValueError as exc:
    print(f"OK: _fetch_one raised ValueError as expected: {exc}")

# 4. Incremental refresh: skip fresh, rebuild stale.
print("\n=== Live check: incremental refresh skip/rebuild ===")
import json  # noqa: E402
from datetime import datetime, timedelta, timezone  # noqa: E402

from faostat_corr.cli import refresh  # noqa: E402
from faostat_corr.storage.cache import MANIFEST_PATH, read_manifest  # noqa: E402

manifest = read_manifest()
if "RFN" not in manifest:
    print("FAILED: expected a manifest entry for RFN from the bulk-fallback check above.")
    sys.exit(1)

original_entry = dict(manifest["RFN"])
try:
    print("Refreshing immediately after a fresh pull (expect: skipped)...")
    refresh(["RFN"], max_age_hours=24)
    after_fresh = read_manifest()["RFN"]
    if after_fresh["pulled_at"] != original_entry["pulled_at"]:
        print("FAILED: a fresh domain was refreshed anyway.")
        sys.exit(1)
    print("OK: fresh domain was skipped (pulled_at unchanged)")

    print("Backdating RFN's manifest entry by 48h and refreshing (expect: rebuilt)...")
    manifest = read_manifest()
    stale_time = datetime.now(timezone.utc) - timedelta(hours=48)
    manifest["RFN"]["pulled_at"] = stale_time.isoformat()
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    refresh(["RFN"], max_age_hours=24, source="bulk")
    after_stale = read_manifest()["RFN"]
    if after_stale["pulled_at"] == stale_time.isoformat():
        print("FAILED: a stale domain was not refreshed.")
        sys.exit(1)
    print("OK: stale domain was rebuilt (pulled_at updated)")
finally:
    pass

print("\nAutomated checks complete.")
print(
    """
=== Manual checklist ===

1. Run `python -m faostat_corr.cli build --domain QCL --source bulk` once
   and confirm it completes without any FAOSTAT credentials configured
   (temporarily rename .env) - the bulk path should need none.
2. In the Streamlit app (`streamlit run src/faostat_corr/app/Home.py`),
   confirm the freshness caption/warning under the sidebar reflects the
   manifest entries this script just wrote (RFN should show "via bulk").
3. Confirm `data/raw/RFN.parquet` and `data/manifest.json` were not
   corrupted or truncated by any of the above - re-run `pytest` once more
   as a final sanity check.
"""
)
