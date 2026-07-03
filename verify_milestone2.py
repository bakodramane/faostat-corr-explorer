"""
Milestone 2 verification script for faostat-corr-explorer.

Run from the repository root with the virtual environment active:

    python verify_milestone2.py

The script runs the automated checks first (unit tests, a full QCL build,
and direct inspection of the resulting cache files), then prints a manual
checklist for the parts that need a human eye on the Streamlit app.
"""

import subprocess
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent
DATA_DIR = REPO_ROOT / "data"


def run(step, cmd):
    print(f"\n=== {step} ===")
    print(f"$ {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=REPO_ROOT)
    if result.returncode != 0:
        print(f"FAILED: {step} (exit code {result.returncode})")
        sys.exit(1)
    print(f"OK: {step}")


def summarise_parquet(path, label):
    df = pd.read_parquet(path)
    print(f"\n{label}: {len(df):,} rows, {len(df.columns)} columns")
    print(f"Columns: {list(df.columns)}")
    return df


# 1. Unit tests
run("Unit tests (expect 16 passed)", [sys.executable, "-m", "pytest", "-v"])

# 2. Full domain build
run(
    "Full QCL build",
    [sys.executable, "-m", "faostat_corr.cli", "build", "--domain", "QCL"],
)

# 3. Locate and inspect the raw cache
raw_dir = DATA_DIR / "raw"
raw_files = sorted(raw_dir.glob("QCL*.parquet")) if raw_dir.exists() else []
if not raw_files:
    print(f"MISSING: no QCL parquet files found under {raw_dir}")
    sys.exit(1)
raw_df = summarise_parquet(raw_files[-1], "Raw QCL cache")

for col, label in [
    ("Element Code", "Distinct elements"),
    ("Item Code", "Distinct items"),
    ("Area", "Distinct areas"),
]:
    if col in raw_df.columns:
        print(f"{label}: {raw_df[col].nunique()}")
if "Year" in raw_df.columns:
    print(f"Year range: {raw_df['Year'].min()} to {raw_df['Year'].max()}")

# 4. Locate and inspect the area registry
registry_dir = DATA_DIR / "registry"
area_files = (
    sorted(registry_dir.glob("QCL_area*.parquet")) if registry_dir.exists() else []
)
if not area_files:
    print(f"MISSING: no QCL area registry found under {registry_dir}")
    sys.exit(1)
area_df = summarise_parquet(area_files[-1], "Area registry")

if "aggregate_type" in area_df.columns:
    counts = area_df["aggregate_type"].value_counts()
    print(f"\nAggregate-type breakdown:\n{counts}")
    countries = (area_df["aggregate_type"] == "0").sum()
    aggregates = len(area_df) - countries
    print(f"Countries: {countries}, aggregates: {aggregates}")
else:
    print(
        "NOTE: 'aggregate_type' column not found under that name; "
        "adjust the column name in this script to match the actual registry schema."
    )

print("\nAutomated checks complete.")
print(
    "If any file or column name above did not match, adjust the relevant "
    "line near the top of this script and rerun; the script reports what "
    "it finds either way, so a mismatch shows up as a clear MISSING or NOTE line."
)

# 5. Manual checklist
print(
    """
=== Manual checklist: Streamlit app ===

Run:
    streamlit run src/faostat_corr/app/Home.py

Then confirm each of the following:

1. Pick a target variable and note the ranked correlates under 'levels'.
2. Switch the transform to 'growth', then to 'within', then to 'rank'.
   The ranked list should change meaningfully at each step.
3. For every transform, confirm r stays within [-1, 1] and n never
   exceeds the observation count shown on the page.
4. Switch method from Pearson to Spearman and confirm the ranking updates.
5. Toggle 'include aggregate areas' on and off. Confirm the observation
   count and variable count both change, and that World and regional
   totals appear only when the toggle is on.
6. Raise min_overlap and confirm thin pairs, meaning low n, drop out
   of the list.
7. Raise min_variable_coverage and confirm sparsely populated variables
   disappear from the picker.

Record the r and n values for two or three transforms on the same target
variable. A reference point from earlier validation, for wheat production
versus area harvested, was levels r=0.93, growth r=0.95, within r=0.53,
and Spearman r=0.98; your own figures may differ slightly depending on
the exact codes and cache pulled.
"""
)
