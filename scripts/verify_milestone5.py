"""
Milestone 5 verification script for faostat-corr-explorer.

Run from the repository root with the virtual environment active, after
`data/raw/QCL.parquet` (Milestone 2's build) already exists:

    .venv\\Scripts\\python.exe scripts\\verify_milestone5.py

This is the final phased-delivery milestone (architecture.md §11 "Polish"):
the within-domain heatmap, CSV/Excel export, and a config-hash caching audit.
All three are exercised here directly against the local QCL cache - no
network access - then a manual checklist is printed for the Streamlit pages
(Heatmap, Leaderboard exports, Home exports).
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
run("Unit tests (expect 97 passed)", [sys.executable, "-m", "pytest", "-v"])

# 2. Cached QCL raw data must already exist (Milestone 2's build).
raw_qcl = REPO_ROOT / "data" / "raw" / "QCL.parquet"
if not raw_qcl.exists():
    print(
        f"MISSING: {raw_qcl} not found. Run "
        "`.venv\\Scripts\\python.exe -m faostat_corr.cli build --domain QCL` "
        "first (see verify_milestone2.py)."
    )
    sys.exit(1)
print(f"\nOK: found cached QCL raw data at {raw_qcl}")

# 3. Within-domain heatmap: cap the live QCL variable set and confirm the
# capped result never exceeds the configured cap, keeps the best-covered
# variables, and every rendered cell has a valid r/n.
print("\n=== Live check: heatmap variable cap + masked_pearson on capped QCL subset ===")

from faostat_corr.app.plotting import (  # noqa: E402
    DEFAULT_HEATMAP_VARIABLE_CAP,
    cap_variables_for_heatmap,
    heatmap_dataframe,
)
from faostat_corr.app.rebuild import rebuild_transformed_matrix  # noqa: E402
from faostat_corr.engine.correlate import masked_pearson  # noqa: E402
from faostat_corr.storage.cache import load_raw_multi  # noqa: E402
from faostat_corr.storage.registry import build_variable_registry  # noqa: E402
from faostat_corr.transform.standardize import standardize_columns  # noqa: E402

registry = build_variable_registry(load_raw_multi(["QCL"]))
coverage = dict(zip(registry["variable_id"], registry["n_observations"]))
labels = dict(zip(registry["variable_id"], registry["label"]))

transformed, variables, _ = rebuild_transformed_matrix(
    ["QCL"],
    exclude_aggregates=True,
    min_variable_coverage=0.0,
    transform="growth",
    method="pearson",
)
standardized, variables = standardize_columns(transformed, variables)
print(f"QCL (growth, aggregates excluded): {len(variables):,} candidate variables")

capped = cap_variables_for_heatmap(variables, coverage, cap=DEFAULT_HEATMAP_VARIABLE_CAP)
if len(capped) > DEFAULT_HEATMAP_VARIABLE_CAP:
    print(f"FAILED: capped set has {len(capped)} variables, cap is {DEFAULT_HEATMAP_VARIABLE_CAP}.")
    sys.exit(1)
worst_capped_coverage = min(coverage[v] for v in capped)
uncapped_candidates = [v for v in variables if v not in set(capped)]
if uncapped_candidates and any(
    coverage[v] > worst_capped_coverage for v in uncapped_candidates
):
    print("FAILED: a higher-coverage variable was excluded in favour of a lower-coverage one.")
    sys.exit(1)
print(f"OK: capped to {len(capped)} of {len(variables)} variables, all at or above "
      f"the worst kept coverage ({worst_capped_coverage:,} observations)")

indices = [variables.index(v) for v in capped]
r, n = masked_pearson(standardized[:, indices], min_overlap=30)
cell_df = heatmap_dataframe(r, n, capped, labels)
if cell_df.empty:
    print("FAILED: heatmap_dataframe produced no cells for the capped QCL subset.")
    sys.exit(1)
finite = cell_df.dropna(subset=["r"])
if not finite.empty:
    out_of_range = ((finite["r"] < -1.0) | (finite["r"] > 1.0)).sum()
    non_positive_n = (finite["n"] <= 0).sum()
    if out_of_range or non_positive_n:
        print(
            f"FAILED: {out_of_range} cell(s) with r outside [-1, 1], "
            f"{non_positive_n} cell(s) with n <= 0."
        )
        sys.exit(1)
print(
    f"OK: {len(cell_df):,} heatmap cells ({len(capped)}x{len(capped)} minus the "
    f"diagonal), every finite r in [-1, 1] with n > 0"
)

# 4. Export: CSV and Excel round-trip with provenance columns intact.
print("\n=== Live check: CSV/Excel export round-trip ===")
import io  # noqa: E402

import pandas as pd  # noqa: E402

from faostat_corr.app.export import (  # noqa: E402
    timestamped_filename,
    to_csv_bytes,
    to_excel_bytes,
)

sample = pd.DataFrame(
    {
        "label_a": ["Production - Wheat (t)"],
        "label_b": ["Area harvested - Wheat (ha)"],
        "r": [0.87],
        "n": [1200],
        "transform": ["growth"],
        "method": ["pearson"],
        "exclude_aggregates": [True],
        "min_variable_coverage": [0.0],
    }
)
provenance_columns = ["transform", "method", "exclude_aggregates", "min_variable_coverage", "n"]

csv_round_trip = pd.read_csv(io.BytesIO(to_csv_bytes(sample)))
excel_round_trip = pd.read_excel(io.BytesIO(to_excel_bytes(sample)), engine="openpyxl")
for name, frame in [("CSV", csv_round_trip), ("Excel", excel_round_trip)]:
    missing = [c for c in provenance_columns if c not in frame.columns]
    if missing:
        print(f"FAILED: {name} export is missing provenance column(s): {missing}")
        sys.exit(1)
filename = timestamped_filename("leaderboard", "csv")
if not filename.startswith("leaderboard_") or not filename.endswith(".csv"):
    print(f"FAILED: unexpected export filename shape: {filename}")
    sys.exit(1)
print(f"OK: CSV and Excel both round-trip with every provenance column intact "
      f"(example filename: {filename})")

# 5. Config-hash audit: exclude_aggregates/min_variable_coverage were already
# in the hash since Milestone 3 - confirm two configs differing only in one
# of those never collide.
print("\n=== Live check: config-hash distinguishes aggregate/coverage settings ===")
from faostat_corr.storage.correlation_store import compute_config_hash  # noqa: E402

base = dict(
    domains=["QCL"], transform="growth", method="pearson", min_overlap=30,
    min_variable_coverage=0.0, exclude_aggregates=True, top_k=50,
)
hash_baseline = compute_config_hash(**base)
hash_aggregates = compute_config_hash(**{**base, "exclude_aggregates": False})
hash_coverage = compute_config_hash(**{**base, "min_variable_coverage": 0.5})
if len({hash_baseline, hash_aggregates, hash_coverage}) != 3:
    print("FAILED: two configs differing only in exclude_aggregates or "
          "min_variable_coverage produced the same config_hash.")
    sys.exit(1)
print("OK: exclude_aggregates-only and min_variable_coverage-only changes each "
      "produce a distinct config_hash")

print("\nAutomated checks complete.")

# 6. Manual checklist
print(
    """
=== Manual checklist: Streamlit app ===

Run:
    .venv\\Scripts\\streamlit.exe run src/faostat_corr/app/Home.py

On the Home page:
1. Pick a target variable, confirm the ranked correlates render, then use
   "Download CSV" / "Download Excel" below the list; open both files and
   confirm they contain label/r/n plus target/transform/method/
   exclude_aggregates/min_variable_coverage columns.

On the Leaderboard page:
2. Filter to a subset of rows, then use "Download CSV" / "Download Excel";
   confirm the exported rows match what's on screen and each row keeps its
   own transform/method/exclude_aggregates/min_variable_coverage/n.
3. Confirm row selection and the scatter still work exactly as in Milestone
   3/4 (this milestone doesn't touch that path).

On the new Heatmap page:
4. Pick QCL, leave the defaults, and confirm a legible grid renders with a
   caption stating domain/transform/method/aggregate/coverage/element/cap
   settings, and that it never renders more than 40 variables per side even
   though QCL has far more candidates.
5. Narrow to a single element (e.g. "Production") and confirm the caption
   and the rendered grid both shrink to that element's items.
6. Hover a cell and confirm both r and n are shown in the tooltip; also
   confirm the companion table below the chart lists r and n for every
   unordered pair.
7. Lower "Max variables shown" below the candidate count and confirm both
   the caption and the companion table's row count shrink accordingly
   (fewer variables -> fewer pairs), and that it's never possible to raise
   it above 40.
"""
)
