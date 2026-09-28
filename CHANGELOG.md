# Changelog

All notable changes to this project are recorded here. Versions follow [Semantic Versioning](https://semver.org/); dates are in UTC.

## 0.6.0 - Engineering

No functional changes to the application in this release - CI, repository tidy-up, and operational documentation only. Every existing store, cache, and test keeps working exactly as before.

### Added

- **Continuous integration.** `.github/workflows/tests.yml` runs `ruff check .` and `pytest -q` on every push and pull request, across Ubuntu and Windows and Python 3.11/3.12 (8 jobs). `ruff` added to the `dev` extra with a conservative configuration (`select = ["E", "F", "I"]`, `line-length = 120` - matching this codebase's existing practice rather than imposing a stricter width).
- **Operational documentation.** A new README section, "Running a shared team instance": building the cache once with `--source bulk` (no credentials needed), scheduling `refresh`/`correlate` after FAOSTAT releases (Windows Task Scheduler and cron examples), and running Streamlit bound to an internal host address.
- `docs`-extra dependencies (`python-docx`, `python-pptx`, `playwright`) for the Phase 5 documentation-generation scripts under `docs/tools/`.

### Changed

- **Repository tidy-up.** `verify_all.py` and `verify_milestone{2,3,4,5}.py` moved to `scripts/` (each script's own `REPO_ROOT` resolution updated to still find the repository root, `data/`, and `src/` correctly from its new location - verified by re-running `scripts/verify_milestone2.py`). `diagnose_qcl_fetch.py`, `diagnose_qcl_fetch_2.py`, and `diagnose_qcl_fetch_3.py` deleted: one-off diagnostics for a full-domain-fetch 500 error, now understood and fixed (the item-chunked fetch strategy in `access/fetcher.py`) - the bug they were written to isolate no longer exists. `scratch.py` deleted: an ad hoc credentials smoke test, superseded by `cli.py build`'s own error handling and logging.

### Fixed

Running `ruff check .` for the first time surfaced a handful of pre-existing issues, all fixed: unsorted import blocks and unused imports in the `scripts/` live-check scripts and in `tests/test_leaderboard_page.py`, two docstring/log-message lines over the configured 120-character limit reformatted to wrap, and one false positive (`storage/correlation_store.write_topk_block`'s `to_write` DataFrame, read by DuckDB's local-variable replacement scan rather than by any reference ruff can see) suppressed with a `# noqa: F841` and an explanatory comment rather than removed, since removing it would break the query it feeds.

## 0.5.1 - Area-group scoping

No coefficients change for an *existing* build in this release - area-group scoping is a new way to *produce* an `area_codes` list, which every pipeline already accepted from a plain custom-list CSV; a build that never used it is unaffected.

### Added

- **Area-group membership (review item B4, closing the remaining 3.2 gap).** `--area-group-file PATH --area-group NAME_OR_CODE` (CLI, mutually exclusive with `--areas-file`) and a second "Named region/group" option in every app page's Area scope control resolve a named region, income group, or other FAO-defined group to its member area codes from an uploaded FAOSTAT Country-Group CSV ("Country Group Code"/"Country Group"/"Country Code" columns - the schema FAO publishes this membership under, confirmed directly by the maintainer since this environment's network policy blocks fetching or verifying it live). New `transform.filters.area_codes_for_group`/`list_area_groups`. Implemented as *resolving a group to its member codes*, not a separate filter - the resolved list flows into the same `area_codes` parameter every pipeline (`compute_config_hash`, the store, `app/rebuild.py`, `cli.correlate`) already accepted from a custom-code CSV, so nothing downstream needed to change. Supplied by upload rather than bundled or auto-fetched, for the same network-access reason as the CSV path it extends.

### Fixed

One bug was caught and fixed while building this: the error path for an unmatched group name re-read `path_or_buffer` a second time to list the groups actually available, which fails against a file-like buffer (an uploaded file, an `io.StringIO`) whose read cursor doesn't reset itself after the first read - it raised an unrelated "No columns to parse from file" pandas error instead of naming the groups present. Fixed by building that message from the already-parsed frame instead of re-reading the source. Caught by a regression test before ever reaching the app, not a previously shipped defect.

## 0.5.0 - Observation flags

No coefficients change for an *existing* configuration's stored rows in this release - `flag_filter` defaults to `"all"` (every cell kept), which is exactly the pre-0.5.0 behaviour, so a re-run of an unchanged CLI invocation or app configuration reproduces the same result. The one schema addition (`flag_filter`) is `NULL` on rows written before this release, the same treatment every prior provenance column has had.

### Added

- **Observation flags (review item A1).** FAOSTAT tags every reported cell with a one-letter flag recording its provenance (`A` official, `E`/`F`/`I` estimated/forecast/imputed, and others - `B`/`L`/`M`/`O`/`P`/`Q`/`U`/`X`, new `transform/flags.py` for the full table and classification reasoning). A correlation pooled across all of these can partly restate how FAO derives one series from another (e.g. production from an assumed yield) rather than reflect genuine co-movement. `--flag-filter {all,exclude_estimated,official_only}` (CLI, default `all`) and a matching sidebar select (every app page) now narrow a build or a live query to official cells only, or to everything except estimated/forecast/imputed cells - wired through the same row-filter pattern as `filter_by_year_range`/`filter_by_area_codes` (`app/rebuild.py`'s both functions, `Home.py`'s `_load_raw`), `compute_config_hash`, and a new `flag_filter` store column.
- **`official_share` diagnostic.** The explorer's ranked list now shows, for each candidate, the share of its raw-level pairwise-complete overlap with the target that is flagged official on both sides (`engine.correlate.official_share_one_vs_all`, the same masked-matrix-product style as `masked_pearson_cross`; `transform.wide.build_official_matrix` builds the aligned indicator). A high `r` alongside a low `official_share` is the scenario review item A1 exists to surface.
- The API fetch path (`access/fetcher.py`) now requests and retains the Flag column (`show_flags=True`, previously never requested at all - the bulk-download path already carried it but discarded it); a fetched or cached domain predating this change has no Flag column, and `flag_filter="all"` (the default) stays a no-op against it, while any other setting raises a clear error naming the fix (`faostat-corr build`/`refresh` to repopulate it).

### Fixed

Nothing in this release addresses a previously incorrect result; the addition is a new configuration axis, off by default. One assumption is explicitly flagged rather than confirmed: this environment's network policy blocked reaching FAOSTAT directly throughout, so the exact API response's Flag column *label* is inferred (matching the bulk path's confirmed header, `"Flag"`) rather than live-verified against a real API call - `access/fetcher._normalize_flag_column` raises a clear error naming the columns actually present if this assumption turns out wrong, rather than silently mis-tagging data.

## 0.4.0 - Workflow features

No coefficients change in this release for any *existing* build: every addition is a new engine module, explorer capability, or CLI command layered on top of the same correlation engine. A store built under 0.3.0 opens and reads normally; the one schema addition (`year_from`/`year_to`/`area_scope`) is `NULL` on rows written before this release, the same treatment every prior provenance column has had. Area-*group* membership (regions, income groups) from FAOSTAT's own API/bulk data is **not** included in this release - the authoritative source needs verifying against live FAOSTAT, which this environment's network policy blocked throughout; a custom area-code CSV is the interim substitute (see "Region and year scoping" below).

### Added

- **Out-of-sample backtest.** A "Test as a predictor" section in the explorer: select up to five candidates and a holdout scheme (a random 10% of the target's observed cells, or each country's own last three observed years), and see MAE/median absolute percentage error/coverage for two models (a per-country ratio model and a per-country log-linear model, each falling back to a pooled fit below three training points) against baselines (carry the last value forward; linear interpolation; a per-country linear trend) - a simple, transparent benchmark, explicitly distinct from the imputation methods FAO's production systems use. New `engine/backtest.py`.
- **Region and year scoping.** `year_from`/`year_to` and a custom area-code scope (upload a CSV, or `faostat-corr correlate --areas-file`) narrow the (area, year) grid before anything else - applied as a row filter in every pipeline, so the per-variable property holds. Wired through the CLI (`--year-from`/`--year-to`/`--areas-file`), both app pages' sidebars, `compute_config_hash`, and new store columns (`year_from`, `year_to`, `area_scope`). Area-*group* membership (a named region or income group, resolved from FAOSTAT's own data) is not included - see above.
- **Residual-based validation.** For the explorer's selected pair, a robust (Theil-Sen) line fitted per country (at least 8 shared points) or pooled otherwise flags the 25 country-years with the largest standardised residual (by median absolute deviation) - highlighted on the scatter and downloadable as a CSV named for data review. A screening aid, not a claim that a flagged point is wrong. New `engine/residuals.py`.
- **Per-country correlation spread.** For the target and its top 50 candidates: the median and interquartile range of the correlation computed separately within each country with at least 8 shared years, the share of those countries whose own correlation shares the pooled `r`'s sign, and how many countries qualified - shown as columns in the ranked list and a small distribution chart in the detail panel, since a pooled `r` can be dominated by a few large countries or hold up unevenly. New `engine/country_spread.py`.
- **Lagged predictors.** A "Candidate lag" selector (0-3 years) in the explorer: the target at year *t* is correlated against each candidate's own value at year *t* − lag, for a predictor that might lead the target rather than move with it in the same year. Candidate-side only, and explorer-only - never used for the correlation store's own top-K build. `transform.transforms._previous_year_values` generalised to take a lag; new public `lag_matrix`.
- **Store export and R access.** `faostat-corr export-store --out PATH [--config-hash HASH]` writes the correlation store (or one configuration's rows) to parquet, streamed through DuckDB's own `COPY ... TO ... (FORMAT PARQUET)` rather than materialised as a pandas DataFrame first. New `docs/r_example.R` reads that parquet with the `arrow` package and lists the top correlates of one variable.

### Fixed

Nothing in this release addresses a previously incorrect result; each addition above is a new capability. One bug was caught and fixed while building the per-country spread feature: merging an empty per-candidate table (no candidates clear `min_overlap` under a narrow scope) failed with a pandas dtype-mismatch error, since an empty list assigned to a new DataFrame column infers `float64` rather than matching the join key's object (tuple) dtype - not a pre-existing bug, since the code path itself was new in this release.

## 0.3.0 - Imputation support

No coefficients change in this release - every addition below is a new diagnostic, a new export column, or an explorer capability, not a change to how `r` or `n` are computed. A store built under 0.2.0 opens and reads normally; the one schema addition (`mechanical`) is `NULL` on rows written before this release, the same treatment every prior provenance column has had.

### Added

- **Multi-domain explorer.** `Home.py` no longer hardcodes a single domain: a sidebar multiselect scopes the correlate-against-one view to any combination of cached domains at once. Target-picker labels carry the domain code (`[QCL] Production - Wheat (t)`) so the same item name from two domains is never ambiguous, and domain/element/item-search filters narrow the picker before it's shown. The load → filter → transform → winsorise → standardise pipeline moved into `app/rebuild.rebuild_standardized_matrix` and is cached with `st.cache_resource`, so switching the target variable stays fast even across a multi-domain, hundred-megabyte-plus matrix (shown in the page's own caption). The detail panel for a selected correlate gained a scatter and a country-level time-series overlay of the target and predictor in raw levels, each indexed to 100 at their first shared year.
- **Overlap diagnostics and uncertainty.** The explorer's ranked list (and, where a store carries the columns, the correlation store's rows) now report `n_areas` and `n_years` - the distinct countries and years behind a pair's overlap, a more conservative signal than `n` alone since FAOSTAT cells cluster by country - plus `year_min`/`year_max`, a 95% confidence interval for `r` (Fisher z-transform, `n_eff = n_areas`, shown only where `n_eff > 3`), and a Benjamini-Hochberg flag at 5% FDR across the candidates in view. New `engine/significance.py` computes the CI and BH flags without a scipy dependency (`math.erf` for the normal CDF).
- **Gap-coverage score.** For each candidate in the explorer: `target_missing_n` (eligible cells - the target's own countries, from its first reported year to the cache's last - where it's missing), `gap_fill_n`/`gap_fill_share` (of those, how many/what share the candidate is present for), `gap_fill_recent_share` (the same share over the most recent five years), and `imputation_score = |r| x gap_fill_share`, a heuristic ranking aid. Computed on raw, untransformed presence data in new `engine/coverage.py`, since an imputer needs the candidate's actual level, not whatever a transform happens to leave non-NaN. All four columns are sortable and included in exports.
- **Reproducible exports.** Every page's CSV/Excel export now carries each variable's FAOSTAT element/item codes and unit alongside its display label (not just the label, which the pre-0.3.0 export kept alone), every diagnostic column shown on screen, the full active configuration (transform, method, winsorisation, aggregates, coverage, min_overlap, and - where applicable - domain scope and the `hide pairs related by definition` filter), the data vintage per domain, the package version, and a generation timestamp. The Excel export gains a second `About` sheet listing the configuration and a short note on reading each column. `2_Heatmap.py`, which previously had no export at all, now has one. The correlation store's `mechanical` build setting (`exclude`/`tag`) - part of `compute_config_hash` since 0.2.0 but never itself a stored column - is now persisted (`write_topk_block`, `list_configs`) so the Leaderboard's `About` sheet can report a configuration's actual build-time setting rather than only its own runtime filter checkbox.

### Fixed

Nothing in this release addresses a previously incorrect result; each item above is a new capability identified during the same September 2026 code review that produced 0.2.0.

## 0.2.0 - Result quality

**Coefficients change in this release.** Every store built before 0.2.0 must be rebuilt: `faostat-corr correlate --force` for each configuration you use. Two of the changes below (the default transform and the default winsorisation limit) change coefficients even under an otherwise identical configuration, and the rest add new configuration axes that a pre-0.2.0 store never varied. A stale store from before this release opens without error and lists its configurations as before, but every provenance column this release adds (`winsorize`, `relationship`, `data_vintage`, `package_version`, `built_at`) is `NULL` on those older rows, and the Leaderboard's scatter and staleness checks report this plainly rather than guessing.

### Added

- **`logdiff` transform**, now the default in the CLI and every dashboard page. A year-on-year log difference (`ln(x_t) - ln(x_{t-1})`) is symmetric and bounded, where `growth`'s ratio can reach several thousand percent at a small prior-year base and then dominate a column's variance after standardisation. `growth` remains available.
- **Winsorisation.** Every build now clips each transformed column at its own `[limit, 1-limit]` quantiles before correlating (`--winsorize`, default `0.01`; `0` disables it), bounding how much a single extreme cell can drive a coefficient.
- **`within_log` transform**: `within`'s two-way demeaning applied to log-transformed values, usually the better choice than levels-based `within` for scale-heavy production series.
- **Exact two-way demeaning.** `within` and `within_log` now use alternating projections rather than the textbook one-shot formula, which is only exact for a balanced panel. FAOSTAT panels are unbalanced (countries start and stop reporting at different years), and the new residual is mean-zero within every area and every year simultaneously, for both balanced and unbalanced panels alike.
- **Relationships by definition.** Pairs related by construction - yield against its own production and area (or producing/slaughtered animals and carcass weight, for livestock), the same item across two domains that share an item classification, or a domain derived from another (Value of Production or a Production Index against its source quantities) - are classified and, by default, excluded from the top-K build (`--mechanical exclude`, the default) so an informative pair can take the freed slot instead. `--mechanical tag` keeps them, ranked as normal, with the class recorded in a new `relationship` store column. Both the explorer and the Leaderboard offer a "Hide pairs related by definition" toggle.
- **Data vintage tracking.** Every build now records which pull of each domain (from the cache manifest) it was computed from, alongside the package version and a build timestamp. `faostat-corr correlate` compares a stored configuration's vintage against the current cache before trusting a match on its settings alone, and rebuilds automatically when the cache has moved on since - previously, a `refresh` left a matching configuration silently serving the old data until someone remembered `--force`. The Leaderboard shows a configuration's build time and warns when its recorded vintage no longer matches the current cache.
- **Exact Spearman for a selected pair.** The stored Spearman coefficient ranks each variable once over its own whole extent before slicing to a pair's shared overlap, which is fast at scale but only an approximation when that overlap is a small, uneven slice of either variable's range. The Leaderboard's detail panel now also computes the exact value - ranked fresh within just that pair's overlap - for whichever pair is selected, and shows both.
- `CHANGELOG.md` (this file).

### Changed

- The correlation algebra (`engine.correlate.masked_pearson_cross`) now accumulates its six intermediate products in float64 rather than float32. Standardisation prevents overflow, but a pairwise-complete subset that sits far from a column's global mean can still lose the underlying signal to float32 cancellation once `n` reaches the thousands; float64 accumulation removes this without doubling the memory of the stored, still-float32, result.
- Default transform (CLI and every dashboard page): `growth` → `logdiff`.

### Fixed

Nothing in this release addresses a previously incorrect result beyond the items above; each was a design gap identified during a September 2026 code review, not a bug report.

## 0.1.0 - Initial release

Milestones 1-5: authentication and data access (API with bulk-download fallback), the parquet cache and variable/area registries, the masked-matrix-algebra correlation engine (Pearson and Spearman, six transforms, aggregate exclusion, coverage thresholds), the blocked top-K builder and DuckDB correlation store, and the Streamlit dashboard (correlate-against-one explorer, leaderboard, within-domain heatmap, CSV/Excel export).
