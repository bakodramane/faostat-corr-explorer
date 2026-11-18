# Make correlation builds recoverable and the dashboard cheaper to refresh

Implement the four changes below on a new branch, `feat/correlation-reliability-performance`, created from the reviewed commit or its latest descendant on `main`. Check the working tree first and preserve any user changes. The review baseline is `543cfffa8363fbbfc4466ab089e8d61545959f3e`. Read the Unreleased changelog before editing. Recent work already chunks the Pearson kernel and loads domains sequentially. The remaining performance issues below are in the callers.

## 1. Commit complete DuckDB builds atomically

**Reproduced failure.** In `src/faostat_corr/cli.py`, `correlate` calls `clear_config` before loading the new scope and writes each top-K block separately. In `storage/correlation_store.py`, `has_config` treats any matching row as a completed build. On the synthetic QCL + TCL dataset, a 66-row build was replaced by 13 rows after a forced rebuild raised immediately after its first block (block size 2). A normal retry then skipped the build because the vintage matched. This silently affects every consumer of the store. The reverse case also matters: a successful build yielding zero rows currently looks absent.

Publish the replacement rows and a per-configuration completion record in one DuckDB transaction. Keep block streaming. Collect the config hash, vintage, build time and row count once per build. Close connections on success, skip and failure, and make rollback cover deletion, inserts and the completion record. Preserve existing hashes, row exports, and unrelated configurations. Keep older stores readable and document how `--force` can repair a legacy build whose completeness cannot be established retrospectively.

**Acceptance.** In `tests/test_cli_correlate.py`, exercise the actual CLI build function with a temporary store. Inject a failure after the first persisted block of (a) an initial build and (b) a forced replacement. Reopen the file and assert that the first case can retry to the full result and the second retains the exact previous rows and provenance. Also cover a changed vintage, a second config in the same store, and a legitimately empty build that skips on an unchanged retry. Cover the legacy schema in `tests/test_correlation_store.py`.

## 2. Invalidate dashboard caches when their source changes

**Reproduced failure.** In one Streamlit AppTest session, Home showed 288 country-years for demo QCL. Saving QCL restricted to years through 2015 and rerunning with the same controls still showed 288. Clearing the Streamlit caches produced the correct 192. Home reads current manifest metadata for its caption and export while its cached scope, registry and standardized matrix use only widget arguments. A user can therefore export old results with a newer vintage.

Read one manifest snapshot per rerun. Derive a compact, hashable revision for the selected domains and pass it through every raw-data-dependent cache boundary, including nested caches. Use the same snapshot for provenance. Account for the configured data directory, missing legacy manifest entries and registry changes when they affect aggregate filtering. Trace Home, Heatmap, and the Leaderboard label, details and pair-series caches. Keep the Leaderboard's stored build vintage and its existing staleness warning distinct from the current raw-cache vintage. Bound the number of retained large matrix revisions so repeated refreshes release old entries.

**Acceptance.** In a single AppTest process seed a domain, render it, change its data through the normal cache writer and rerun with identical controls. Assert the new observation count or coefficient and the matching export vintage without manually clearing caches between renders. A rerun with no changes should reuse the scope. Refreshing a domain outside the selection should also reuse it. Exercise a missing-manifest cache and preserve the existing page freshness tests.

## 3. Bound temporary memory in the one-target explorer

In `engine/correlate.py`, `one_vs_all_ranked` constructs overlap masks separately for area counts, year counts and year ranges. `overlap_year_range` broadcasts the year array through two full-width float64 temporaries in succession. `official_share_one_vs_all` runs a second Pearson calculation to obtain only the raw overlap counts, then converts the full candidate flag matrix to float64. `engine/coverage.py::gap_coverage` also creates full-width presence masks. These paths run when an analyst selects a target.

Process candidate columns in bounded batches. Reuse each batch's transformed overlap mask across diagnostics. Count the raw-level overlap and joint official flags directly from aligned raw cells. Keep raw and transformed denominators distinct, especially under log differences, missing flags, and candidate lags. Preserve column order, undefined values, minimum-overlap behavior, existing lag semantics and the global Benjamini–Hochberg calculation across eligible candidates. Compare against a small independent reference with missing years, constant columns, disjoint support and mixed flags.

**Measurement.** Start with a fresh process, two OpenBLAS threads, and NumPy `default_rng(42)`. Generate a 6,000 × 1,200 float32 standard-normal matrix, then mask the 25% of cells selected by the same generator's next float32 uniform draw below 0.25. Use 100 areas × 60 years in area-major order, target 0, and default thresholds. The reviewed `one_vs_all_ranked` without flags returned 1,199 rows. One Linux run peaked at 343 MiB process RSS, including the 176 MiB high-water mark reached before ranking. Treat these as orientation. Measure both revisions on the same machine in separate processes. Report median elapsed time and peak RSS, and measure the raw coverage and official-share calls used by Home as well. Demonstrate reduced peak memory as width grows and investigate any material slowdown. Keep timing assertions out of CI.

## 4. Resolve leaderboard labels and export details once per domain

In `app/pages/1_Leaderboard.py`, the label comprehensions call the `st.cache_data` wrapper `_label_lookup` twice per displayed pair. A 5,000-row board makes 10,000 cache accesses for labels alone. On a cold render, `_label_lookup` and `_variable_details_lookup` each load the domain parquet and group the same raw rows to build a registry. A cache hit still returns a deserialized object.

Build one revision-aware metadata table for each distinct domain appearing on either side of the board. Retrieve it once per domain per render. Attach the display label and export fields for both sides using the domain and existing element/item key. Preserve board ordering, multiplicity, leading zeroes, missing-unit handling, raw-ID fallback labels, and the current CSV and Excel columns.

**Acceptance.** Use a mixed-domain fixture where the same element/item codes mean different things across domains. Include repeated pairs and a row with missing metadata. Compare the rendered labels, ordered rows and export fields with the original behavior. Instrument a cold render or the metadata assembly entry point to show one registry build per distinct available domain and no per-row cache retrieval.

## Verify and deliver

Use the editable development installation from the repository root. Run `.venv/bin/ruff check .` and `.venv/bin/python -m pytest -q`. The reviewed revision passed 341 tests with one expected overflow warning in the numerical regression suite. For a dashboard smoke check, set `FAOSTAT_CORR_DATA_DIR` to a fresh temporary directory, generate the synthetic cache with `scripts/make_demo_data.py`, run `faostat-corr correlate --domain QCL --domain TCL` twice, and render Home, Leaderboard and Heatmap against that cache. Check that the second build reused a complete result and that each page displayed data.

Commit the implementation on its own branch. Report the interruption and refresh regression results, compatibility with existing stores, benchmark dimensions and before/after measurements, plus the final lint and test results.
