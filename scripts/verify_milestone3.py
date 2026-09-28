"""
Milestone 3 verification script for faostat-corr-explorer.

Run from the repository root with the virtual environment active, after
`data/raw/QCL.parquet` already exists (see verify_milestone2.py):

    python scripts/verify_milestone3.py

Assumes the QCL raw cache and area registry are already built (Milestone 2).
This script runs `faostat-corr correlate` against the local cache only - no
network access - then inspects the resulting DuckDB store, cross-checks it
against the in-process one-vs-all path, and prints a manual checklist for
the Leaderboard page and a genuine multi-domain build.
"""

import subprocess
import sys
from pathlib import Path

import duckdb
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent  # scripts/ -> repo root
DATA_DIR = REPO_ROOT / "data"
STORE_PATH = DATA_DIR / "correlations.duckdb"


def run(step, cmd):
    print(f"\n=== {step} ===")
    print(f"$ {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=REPO_ROOT)
    if result.returncode != 0:
        print(f"FAILED: {step} (exit code {result.returncode})")
        sys.exit(1)
    print(f"OK: {step}")


# 1. Unit tests
run("Unit tests (expect 103 passed)", [sys.executable, "-m", "pytest", "-v"])

# 2. Cached QCL raw data must already exist (Milestone 2's build).
raw_qcl = DATA_DIR / "raw" / "QCL.parquet"
if not raw_qcl.exists():
    print(
        f"MISSING: {raw_qcl} not found. Run "
        "`python -m faostat_corr.cli build --domain QCL` first "
        "(see verify_milestone2.py)."
    )
    sys.exit(1)
print(f"\nOK: found cached QCL raw data at {raw_qcl}")

# 3. Build the correlation store from the cache only (no network access).
run(
    "Build QCL correlation store",
    [
        sys.executable,
        "-m",
        "faostat_corr.cli",
        "correlate",
        "--domain",
        "QCL",
        "--transform",
        "growth",
        "--method",
        "pearson",
        "--force",
    ],
)

# 4. Inspect the DuckDB store.
if not STORE_PATH.exists():
    print(f"MISSING: {STORE_PATH} was not created.")
    sys.exit(1)

conn = duckdb.connect(str(STORE_PATH))
store = conn.execute("SELECT * FROM correlations").fetchdf()
conn.close()  # DuckDB is single-writer; release this before any further CLI subprocess call
print(f"\nCorrelation store: {len(store):,} rows, columns {list(store.columns)}")

non_finite = (~np.isfinite(store["r"])).sum()
out_of_range = ((store["r"] < -1.0) | (store["r"] > 1.0)).sum()
print(f"Non-finite r: {non_finite:,}")
print(f"r outside [-1, 1]: {out_of_range:,}")
if non_finite or out_of_range:
    print(
        "FAILED: r must be finite and within [-1, 1]. Check the denominator "
        "guard in engine/correlate.py (masked_pearson_cross)."
    )
    sys.exit(1)
print("OK: every stored r is finite and within [-1, 1]")

print(f"n range: {store['n'].min():,} to {store['n'].max():,}")

# 5. Cross-check correlate_one_vs_all against a stored leaderboard row for
# the same variable pair, transform, and method.
sys.path.insert(0, str(REPO_ROOT / "src"))
from faostat_corr.app.rebuild import rebuild_transformed_matrix  # noqa: E402
from faostat_corr.engine.correlate import DEFAULT_MIN_OVERLAP, correlate_one_vs_all  # noqa: E402
from faostat_corr.engine.topk import DEFAULT_TOP_K  # noqa: E402
from faostat_corr.storage.correlation_store import compute_config_hash  # noqa: E402
from faostat_corr.transform.filters import DEFAULT_MIN_VARIABLE_COVERAGE  # noqa: E402
from faostat_corr.transform.standardize import standardize_columns  # noqa: E402

# Scope the cross-check to exactly the configuration this script just built
# (step 3: correlate --domain QCL --transform growth --method pearson, every
# other setting at its CLI default). A store can hold several builds at once -
# e.g. an aggregates-included one from a separate run - and sampling the
# global max-|r| row across all of them was the original bug: it could pick an
# aggregates-included row (whose n counts aggregate cells) and then recompute
# with aggregates hardcoded-excluded, so the two paths correlated the same
# pair over different (area, year) support and disagreed on n while agreeing
# on r.
built_config_hash = compute_config_hash(
    domains=["QCL"],
    transform="growth",
    method="pearson",
    min_overlap=DEFAULT_MIN_OVERLAP,
    min_variable_coverage=DEFAULT_MIN_VARIABLE_COVERAGE,
    exclude_aggregates=True,
    top_k=DEFAULT_TOP_K,
)
this_build = store[store["config_hash"] == built_config_hash]
qcl_only = this_build[
    (this_build["domain_a"] == "QCL") & (this_build["domain_b"] == "QCL")
]
if qcl_only.empty:
    print(f"FAILED: no QCL<->QCL rows found for the built config {built_config_hash}.")
    sys.exit(1)
sample = qcl_only.sort_values("r", key=abs, ascending=False).iloc[0]

# Recompute one-vs-all under the sampled row's OWN recorded provenance -
# transform, method, and exclude_aggregates read from the row itself - not a
# fixed set, so the two paths always correlate the pair over the same
# (area, year) support. rebuild_transformed_matrix is the same
# load -> filter -> transform -> (rank if spearman) helper the app scatter and
# `faostat-corr correlate` share, so this checks the store against the very
# pipeline that populated it.
sample_transform = sample["transform"]
sample_method = sample["method"]
sample_exclude_aggregates = bool(sample["exclude_aggregates"])
sample_min_variable_coverage = float(sample["min_variable_coverage"])

transformed, variables, _ = rebuild_transformed_matrix(
    ["QCL"],
    exclude_aggregates=sample_exclude_aggregates,
    min_variable_coverage=sample_min_variable_coverage,
    transform=sample_transform,
    method=sample_method,
)
standardized, variables = standardize_columns(transformed, variables)

element_a, item_a = sample["var_a"].split(":")
element_b, item_b = sample["var_b"].split(":")
index_a = variables.index(("QCL", element_a, item_a))
index_b = variables.index(("QCL", element_b, item_b))
r_ova, n_ova = correlate_one_vs_all(standardized, index_a, min_overlap=DEFAULT_MIN_OVERLAP)

print(
    f"\nCross-check pair {sample['var_a']} vs {sample['var_b']} "
    f"(config {built_config_hash}: transform={sample_transform}, "
    f"method={sample_method}, exclude_aggregates={sample_exclude_aggregates}): "
    f"stored r={sample['r']:.6f}, n={sample['n']}; "
    f"one-vs-all r={r_ova[index_b]:.6f}, n={int(n_ova[index_b])}"
)
if abs(r_ova[index_b] - sample["r"]) > 1e-4 or int(n_ova[index_b]) != int(sample["n"]):
    print("FAILED: correlate_one_vs_all and the leaderboard disagree on this pair.")
    sys.exit(1)
print("OK: correlate_one_vs_all agrees with the stored leaderboard row")

# 6. Multi-domain: if a second domain's cache already exists, offer to
# rebuild the store across both and report cross-domain coverage.
other_domains = sorted(
    p.stem for p in (DATA_DIR / "raw").glob("*.parquet") if p.stem != "QCL"
)
if other_domains:
    second = other_domains[0]
    print(f"\nFound a second cached domain: {second}. Rebuilding across QCL + {second}...")
    run(
        f"Build QCL + {second} correlation store",
        [
            sys.executable,
            "-m",
            "faostat_corr.cli",
            "correlate",
            "--domain",
            "QCL",
            "--domain",
            second,
            "--transform",
            "growth",
            "--method",
            "pearson",
            "--force",
        ],
    )
    conn = duckdb.connect(str(STORE_PATH))
    multi = conn.execute(
        "SELECT * FROM correlations WHERE domain_a != domain_b OR domain_b != 'QCL'"
    ).fetchdf()
    conn.close()
    cross = multi[multi["domain_a"] != multi["domain_b"]]
    print(f"Cross-domain correlate rows (QCL <-> {second}): {len(cross):,}")
    if cross.empty:
        print(
            f"NOTE: no QCL<->{second} pairs cleared min_overlap/top-K - this can be "
            "legitimate if the two domains share little (area, year) overlap."
        )
    else:
        print("OK: multi-domain build produced cross-domain correlations")
else:
    print(
        "\nNo second cached domain found. To exercise multi-domain scope, run e.g.:\n"
        "    python -m faostat_corr.cli build --domain RFN\n"
        "    python -m faostat_corr.cli correlate --domain QCL --domain RFN --force\n"
        "then re-run this script."
    )

print("\nAutomated checks complete.")

# 7. Manual checklist
print(
    """
=== Manual checklist: Streamlit app ===

Run:
    streamlit run src/faostat_corr/app/Home.py

Note: stop any running Streamlit instance before re-running the `correlate`
CLI command - DuckDB is single-writer, and the app holds its connection
open for as long as it runs.

On the Home page:
1. Confirm the page still loads and ranks correlates as in Milestone 2
   (standardisation should not change which variables appear, except that a
   handful of zero-variance/all-missing ones may now be absent - check the
   terminal log for a "Dropping N zero-variance..." line naming them).

On the Leaderboard page:
2. Confirm it loads the DuckDB store and lists correlate pairs with both
   variable labels, r, n, and both domains.
3. Filter by source domain, target domain, transform, method, and
   min_overlap; confirm the row count and contents update accordingly.
4. Sort by "r" and then "|r|"; confirm the ordering changes as expected
   (a large negative r should rank higher under "|r|" than under "r").
5. Select a row; confirm a scatter of the two transformed series appears
   below, labelled with the pair and the stored r/n.
6. If you built a second domain (step 6 above, or manually), filter by that
   domain as source or target and confirm cross-domain pairs appear with the
   correct domain_a/domain_b.
7. Re-run `python -m faostat_corr.cli correlate --domain QCL` (same
   configuration as before, no --force): confirm the log says the
   configuration is already built and skips recomputation. Re-run with
   --force and confirm it rebuilds.
"""
)
