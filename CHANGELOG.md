# Changelog

All notable changes to this project are recorded here. Versions follow [Semantic Versioning](https://semver.org/); dates are in UTC.

## Unreleased

### Changed - pairs related by definition

- **Many more pairs related by definition are flagged.** In the published 60-domain store, about 4,500 distinct pairs had |r| ≥ 0.999 and none was flagged, so the Leaderboard's top rows were all r = ±1 even with "Hide pairs related by definition" ticked. `engine.relationships` now recognises unit, currency and price-basis variants of one series; per-capita, per-area, share and intensity forms; food quantities and their calorie, protein and fat equivalents; livestock and crop emission chains; trade unit-value indices; confidence bounds; population components; supply and utilization accounts; nutrient supplies of one food group; aggregates and their components; crops and their by-products; products estimated from the same animal, milk, grain or oilseed; series split by month or sex; and more derived domains (EK, EMN, GLE, GCE, EI, FBS, TI). Two new classes, `nested_item` and `near_identical` (|r| ≥ 0.999 with no label rule), join `identity`, `same_item` and `derived_domain`. On the published store the label rules alone flag 90% of pairs with |r| between 0.99 and 0.999, and 82% between 0.95 and 0.99.
- **The Leaderboard applies the current rules to any store.** Rows are classified again when the page loads, so a store built with older rules needs no rebuild for hiding to work; with hiding on, the page reads further rows until it has the requested number of unrelated pairs. Rebuild with `faostat-corr correlate --force` to let informative pairs fill the top-K slots that related pairs took in an `exclude`-mode build.
- **The Leaderboard reads labels, not whole domains.** Labels and codes now come from six columns of each domain's cache (`storage.cache.load_variable_labels`) instead of the full long-format table, which for TCL alone took several GB of memory.

### Added - CLI

- **`faostat-corr reclassify`** applies the current relationship rules to the pairs already in the correlation store, without recomputing correlations, so the stored `relationship` column, `export-store` output and snapshots carry the current classes. Options: `--config-hash` (one configuration), `--dry-run` (report class counts before and after, write nothing) and `--replace` (also un-flag pairs the current rules no longer flag; by default stored flags are kept). Only changed rows are written. On the published 60-domain store it takes about 25 seconds and moves about 160,000 rows per full configuration from `none` to a related class.

### Added - Leaderboard

- **|r| range filter.** A sidebar slider keeps only pairs whose absolute correlation lies in a range, for example 0.70 to 0.90, applied in SQL before the row limit (`leaderboard(abs_r_min=..., abs_r_max=...)`). The export's `About` sheet records the range.

### Added - deployment

- **Data snapshots for hosted dashboards.** `faostat-corr pack-snapshot --out FILE.zip` zips the cache, area registries, manifest and correlation store and writes a SHA-256 file beside it; `faostat-corr fetch-snapshot` downloads (https) or copies such a zip into the data directory, checks the checksum, and extracts only the expected files with path checks, moving `manifest.json` in last. Each dashboard page now fetches the snapshot named by `FAOSTAT_CORR_DATA_URL` (with optional `FAOSTAT_CORR_DATA_SHA256` and `FAOSTAT_CORR_DATA_TOKEN`, read from the environment, `.env` or Streamlit secrets) on first start when the data directory is empty; locally, with no URL set, nothing changes.
- **Hosting files.** `requirements.txt` for Streamlit Community Cloud, a `Dockerfile` and `.dockerignore` for any Docker host, and `deploy/huggingface/` (Dockerfile and Space card) for a Hugging Face Docker Space.
- **`docs/deployment.md`**, a step-by-step guide to building, packing, publishing, hosting, updating and sharing the dashboard.

### Fixed - configuration

- Removed a stray `aostat-corr-data` line from `.env.example`.

### Documentation

- **User Guide, presentation and figures regenerated for 0.9.0.** Chapter 5 now walks through the shared layout, the Explorer's filters and table views, the Pair Inspector's four tabs, the backtest comparison, the Leaderboard and the Heatmap. The overview, methodology (new §6.14 on consistency across transforms, and the lag now applying to the whole page), checklist, use cases and glossary are updated to match, and the presentation (`docs/FAOSTAT_Correlation_Explorer_Presentation.pptx`, 22 slides) is updated to v0.9.0 with the new theme accent, refreshed screenshots, v0.9.0 feature slides and updated live-demo script. There are seven screenshots, three of them new (`home_robustness.png`, `home_country_consistency.png`, `home_backtest.png`), each cropped to one section. `docs/tools/capture_screenshots.py` was rewritten for the new layout and takes `--chromium` / `PLAYWRIGHT_CHROMIUM` to reuse an installed browser.

### Fixed

- **The demo cache is now reproducible.** `scripts/make_demo_data.py` seeded its per-series generators with Python's `hash()`, which is randomised in every process, so each run wrote different data and the guide's worked-example numbers could not be reproduced. It now seeds from a CRC32 of the series codes. The guide's worked examples are updated to the reproducible values.
- **Chart labels no longer overlap.** The transform robustness and backtest bar charts give every bar its own row, and the per-country histogram puts its pooled-r and median-r labels on separate rows pointing away from each other (and clamps inward near the `[-1, 1]` edges). The backtest chart now shows the best target-only baseline MdAPE in its subtitle and pads the right edge for coverage labels.
- The robustness note no longer prints "-0.00", requires at least two finite transforms before declaring a pair consistent, and normalises `-0.0` in `_pair_r_n`.
- **Guarded stale selections and missing caches across all three pages.** Stale row selections after filtering no longer raise `IndexError` on the Leaderboard or Heatmap pages; changing the Explorer's sidebar domain scope or target variable syncs `Filter candidates` and `Candidates to test` automatically (and the Heatmap's hand-picked variables); inspecting a Leaderboard pair whose raw cache is missing now warns cleanly instead of raising `FileNotFoundError`; and `Reset to defaults` on the Explorer clears the active row selection too.
- **Minor UI/UX polish.** The Leaderboard sidebar's `Sign of r` control uses compact labels (`All` / `Pos (+)` / `Neg (−)`) so it stays on one line; the Heatmap hides its constant `relationship` column when related pairs are hidden; and the country time-series caption matches the active view (`Indexed` vs `Raw levels`).

## 0.9.0 - 2026-11-27

### Added - analytics and workflow (v0.9.0 milestone 3)

- **Transform robustness check** in the Pair Inspector: the pair's r under levels, log, logdiff, growth, diff, within and within_log, plus exact Spearman on levels and logdiff, from a single data load (`app.rebuild.transform_robustness_table`). It comes with a diverging bar chart and a plain-English reading, for example "Likely a trend or scale artefact" when r is high in levels but near zero after logdiff and within_log (`robustness_note`).
- **Filter candidates** on the Explorer, after ranking: candidate domains, a label search, the sign of r, FDR < 5% only, and minimum gap fill and official shares. A badge shows "Showing X of Y correlates"; row selection and exports follow the filtered table, and the export's `About` sheet records the active filters.
- **Leaderboard filters:** a cross-domain-only toggle and a sign filter, both applied in SQL before the row limit (`leaderboard(cross_domain_only=..., sign=...)`), plus a variable search over the loaded rows.
- **Backtest comparison chart:** MdAPE for each candidate's models against the best target-only baseline, with coverage beside each bar, and CSV/Excel export of the backtest table with its target, holdout scheme, seed, lag and scope.
- **Cache status** panel in the Explorer sidebar: each cached domain's last pull, source, whether the cache has observation flags (`domain_has_flags`, which reads the parquet schema only) and an area registry. The Leaderboard's configuration details also show how many configurations the store holds.

### Changed - dashboard UI/UX (v0.9.0 milestone 2)

- **Theme and header.** A calm, high-contrast theme in `.streamlit/config.toml` (no FAO branding). Each page has a one-line subtitle and a "How to interpret" popover (transforms, a confidence checklist and a metric glossary) in place of repeated caveat captions.
- **Explorer layout.** A four-metric scope bar (variables, panel grid, memory, cache freshness) with per-domain freshness details in a popover replaces one banner per domain; stale caches still raise a single warning. The Pair Inspector now sits directly under the ranked table, and "Test as a predictor" follows it, so selecting a row no longer means scrolling past the backtest.
- **Shared sidebar.** `app/components.py` holds the Scope (year range, then a collapsible "Area & flag subsetting" section) and Correlation settings (core controls, then an "Advanced parameters" section) used by the Explorer and Heatmap, in the same order on both, plus a "Reset to defaults" button.
- **Formatted tables.** Every table uses `column_config`: readable titles, help tooltips, r to three decimals, plain-integer years and shares as percentage bars. The Explorer offers three column presets (Imputation focus, Statistical diagnostics, All columns), shows `target_missing_n` as a badge instead of a constant column, and keeps every column in exports. The Leaderboard hides its constant transform and method columns, and the relationship column when related pairs are hidden.
- **Shared Pair Inspector** on all three pages: a KPI strip (r, n, 95% CI, official share, country consistency) and tabs for the scatter with its robust fit, country consistency and time series, and the residual review. The Leaderboard keeps its strict check that the stored r and n are reproduced before anything is plotted. The Heatmap's pairs table now opens the inspector when a row is selected.
- **Charts.** The scatter has variable-name axes, a legend, dashed zero rules, the pooled Theil-Sen line, rich tooltips (country, raw and transformed values, FAOSTAT flags) and Shift + scroll zoom. The per-country histogram has a fixed [-1, 1] axis, whole-number counts and rules at 0, the pooled r and the median r. The country time series offers an indexed view and a raw-levels view on two axes that shades years where the target is missing but the candidate is present. The heatmap has short, collision-free labels, readable axes, grey self and insufficient-overlap cells, optional in-cell r values and an optional clustered order (pure NumPy average linkage).
- **Heatmap controls.** The domain picker moved to the sidebar. An item search and a hand-picked variable list sit next to the element filter, and a "Hide pairs related by definition" toggle filters the pairs table.
- **Leaderboard.** Build times are shown as `2026-09-28 21:44 UTC (3h ago)`.

### Fixed - correctness and robustness (v0.9.0 milestone 1)

- **Per-country spread now follows the candidate lag.** With a lag above 0, `median_r`, `iqr_r`, `same_sign_share` and `n_countries` in the Explorer table were computed on the unlagged matrix but compared with a lagged pooled r. They now use the same lagged alignment.
- **Candidate lag applies end to end.** Gap coverage, official share, the backtest and the detail panel (scatter, exact Spearman, residuals, per-country histogram and time series) now use the lag too. A lag-1 candidate present at year t - 1 counts as covering a target gap at t. New `lag` arguments: `rebuild_pair_series(..., lag=0)` and `run_backtest(..., lag=0)`. New helper: `transform.transforms.lag_candidates`.
- **Clear errors instead of tracebacks.** Choosing an observation flag filter other than `all` on a cache built before flag tracking now shows the `faostat-corr build --domain ...` remediation on the Explorer and Heatmap pages. Both pages also reject `Year from` > `Year to`, and the Explorer separates an empty scope from an over-narrow target search.
- **`Target is missing N cells`** is read from the target's own gap coverage, so it is right even when no candidate clears `min_overlap`.

### Changed - review workflow and performance

- **Leaderboard lists each pair once.** Top-K rows are stored per source variable, so a pair in both variables' top-K appeared twice, as (A, B) and (B, A). `leaderboard(..., deduplicate=True)` (the new default) collapses them in SQL before the row limit. A sidebar checkbox switches this off; filters that fix the direction (source QCL, target TCL) are unaffected.
- **Compact configuration labels** on the Leaderboard (for example `logdiff · pearson · QCL,TCL · 2010–2023 · official_only (6d94a954)`), with the full breakdown in a "Configuration details" expander.
- **Country names in the detail panel.** The scatter tooltip, residual table, data-review CSV and country picker show names, not bare FAOSTAT area codes. `Scope` gains `area_labels`; `app.rebuild.load_area_labels` reads only the area columns of the cached parquet files.
- **FAOSTAT observation flags in the residual review.** `compute_residuals` accepts optional `x_obs_flags`, `y_obs_flags` and `area_labels`, and adds a `severity` column (the existing `flag` column is kept for compatibility). The review table and CSV show both variables' flags.
- **Backtest baselines shown once.** The target-only baselines no longer repeat for every candidate, and a `beats_best_baseline_pp` column shows each model's MdAPE margin over the best baseline (`engine.backtest.combine_backtests`).
- **Faster reruns.** CSV and Excel files are built only when a download button is clicked, not on every rerun. The Explorer caches each pair's detail computations. The Heatmap reads its domain parquet once, through the same cached `build_scope` as the Explorer, and the Leaderboard reads each domain's registry once.
- **Requires `streamlit>=1.52`** (previously `>=1.35`). This is the first release whose `st.download_button` accepts a callable for `data`.

### Added - domain descriptions

- **Domain drop-downs show a short name beside each code**, e.g. `QCL – Crops and livestock products`, on the explorer (scope and target filter), Leaderboard (source and target) and Heatmap pages. Each drop-down's tooltip gives the longer description and thematic group (Production, Trade, Food balances and so on) for the domains it offers. The catalogue lives in `faostat_corr.domains` and covers about 70 current and archived FAOSTAT domains; a code it doesn't list is shown on its own, as before. Selected values are still plain codes, so saved configurations and exports are unchanged.

### Changed - full-catalogue scale

No coefficients change: every build path gives bit-identical matrices to before (pinned by `tests/test_scope.py` against the previous concatenate-then-`pivot_table` pipeline).

- **Multi-domain scopes are loaded one domain at a time.** `transform.scope.build_scope` loads, filters and pivots each cached domain on its own, releases its raw rows, and joins the per-domain matrices on (area, year). Variable coverage is still measured against the whole scope's (area, year) grid, as before. `cli.correlate`, `app.rebuild.rebuild_transformed_matrix`, `rebuild_pair_series` and the explorer page all use it, so peak memory follows the largest single domain rather than the sum of all of them. The explorer page also reads the selected domains from disk once per scope, not three times.
- **`build_wide_matrix` / `build_official_matrix` factorise keys into integer codes** instead of building one Python tuple per row and calling `pivot_table`. Same output, same order, much less memory.
- **The correlation kernel takes the matrix in column chunks.** `masked_pearson_cross` used to make four float64 copies of the *whole* matrix for every block of source variables: about 25 GB at full-catalogue scale (35,000 country-years x 22,000 variables). It now converts about 256 MB of columns at a time (`chunk_bytes`). Each output column depends only on its own input column, and the results were bit-identical in testing.
- **BLAS threads are capped at half the logical CPUs by default** (`engine.threads`, via the new `threadpoolctl` dependency). On a laptop with performance and efficiency cores, numpy's default (one thread per logical CPU) ran the top-K kernel about 4x slower. Use `correlate --threads N` or `FAOSTAT_CORR_THREADS` to choose; 0 keeps the library default; an explicit `OPENBLAS_NUM_THREADS`/`OMP_NUM_THREADS`/`MKL_NUM_THREADS` is respected.
- **Variable labels no longer go missing when a domain has no unit.** Index domains (QI, TI) carry no `Unit` at all, which read back as an all-missing numeric column and made building their registry fail; CP, PP, CS, IC, IG and SDGB leave some units blank, which gave those variables a missing label. A label is now `Element - Item (unit)`, without the parenthesis when there is no unit.
- **The data directory is configurable** with `FAOSTAT_CORR_DATA_DIR` (environment or `.env`; default `./data` as before). `build`, `refresh` and `correlate` warn when it sits inside OneDrive, SharePoint, Dropbox, Google Drive or iCloud.

### Fixed

- **`--source bulk` now handles FAOSTAT bulk files that don't use the Area / Element / Item / Year layout.** Checked against the live bulk index on 2026-11-08, 20 of 69 domains use other columns, and all 20 failed with a bare `KeyError`, including `WCAD`, the default domain. `access.fetcher._normalize_bulk_layout` now maps each layout onto the standard columns:
  - **WCAD**: `Census Year` ("2002/03") becomes `Year` (its first four digits, the year the census started); `Year Code` keeps the census year code. `WCA Round` is dropped: it is the ten-year programme round, which follows from the census year, and keeping it would split every variable by round.
  - **FA**: `Recipient Country` is the area.
  - **TCLI, AE, AF**: `Indicator` takes the Element role.
  - **ET, GFDI, OEA, OER, PE, SUA**: every dimension beyond Element (Months, Source, Sex, Food Group, Currency, Institution, ...) is folded into a composite Item, codes joined by `|` and labels by ` | ` (e.g. ET: Item = Months; PE: Item = Currency | Months).
  - A remapped layout must keep one value per (area, year, variable); otherwise the build refuses to cache rather than letting `build_wide_matrix` average values together. All 11 remapped domains pass this check on the real files.
  - **TM, RFM, FT, EA** (bilateral: reporter/partner or donor/recipient) and **FDIQ, HCES, HS, MDDW, RLIS** (indexed by survey, no area or year) now fail with `UnsupportedBulkLayoutError`, saying the domain isn't a country-year panel and why. `build` logs the message and moves on to the next domain.
  - A blank `Unit` is now `""` rather than NaN on the bulk path, so registry labels aren't NaN (TCLI, PE, CP).
- Domains with the standard columns *plus* another dimension (CP, PP: Months; GCE, GF, GI, GLE, GN, GT, GV: Source; CAHD: Release; SXS: Sex, age group and more) keep their existing mapping, so variable ids don't change and bulk still matches the API path. A warning now says that values differing only by that column are averaged together.

- **`within`/`within_log` no longer depend on other variables in the matrix.** Under pandas 3.x (seen with pandas 3.1.1, numpy 2.5.4), `groupby(...).transform("mean")` on a float32 column returns float64 when the column has no missing values but float32 when it has any; pandas 2.2.3 returned float32 either way. The full-catalogue matrix carries rows that only other variables have (NaN for a given column), so the same column was demeaned at float32 in `rebuild_transformed_matrix` and float64 in `rebuild_pair_series`. Spearman then ranked analytically tied residuals (here, exactly zero) by that different round-off, and the two rebuild paths disagreed (`test_pair_series_matches_full_matrix_path[spearman-False-within]`: 0.9866 vs 0.9815). The alternating-projections loop also stopped only once *every* column converged, so a slow-converging column gave the others extra rounds (a second, pandas-independent cross-column dependency). `_within` now runs in float64 with `np.bincount` group sums and per-column convergence, so each column's residual is bit-identical whatever else the matrix carries; it is also about 1.7x faster on a 12,400 x 700 matrix. Two new tests in `tests/test_transforms.py` pin both properties down.

### Changed

- **`within`/`within_log` round residuals below the convergence tolerance to exactly zero.** A residual at or below 1e-6 x its column's standard deviation is within the accuracy the alternating-projections loop works to, so it is now set to 0.0. Analytically tied residuals (for example an area lying exactly on the panel's trend) therefore become exact ties and share an average rank under Spearman, instead of being ordered by leftover numerical error. This changes stored Spearman values for `within`/`within_log` wherever such ties occur (in the test fixture, the wheat pair with aggregates included moves to r = 0.9988 from 0.9815 / 0.9866). Pearson values are unaffected beyond round-off. On a random 12,400 x 700 panel about 1 cell in 100,000 is rounded. The absolute 1e-6 floor used for convergence is not part of this threshold, so small-scale variables keep their residuals.

## 0.8.0 - World Census of Agriculture as the default domain

No coefficients change for an existing build: only which domain is used when none is given.

### Changed

- **Default domain is now `WCAD`** (World Census of Agriculture - structural data from agricultural censuses), in place of `QCL`. It applies to `build`, `refresh`, and `correlate` when `--domain` is omitted, and to the dashboard's initial selection on the Explorer and Heatmap pages whenever `WCAD` is cached (otherwise both fall back to the first cached domain, as before). The value lives in one place, `storage.cache.DEFAULT_DOMAIN`. The "no data yet" hints on every page, the README's commands, and the user guide and presentation are updated to match. Examples that describe a specific variable (wheat production in QCL) are unchanged, since they illustrate a variable rather than a default.
- `WCAD` is the domain code for FAOSTAT's World Census of Agriculture group as understood at the time of writing; it could not be checked against a live FAOSTAT call from this environment. If FAOSTAT uses a different code, change `DEFAULT_DOMAIN` - nothing else needs editing.

## 0.7.0 - Documentation deliverables

No application code changes in this release - documentation only.

### Added

- **User guide** (`docs/FAOSTAT_Correlation_Explorer_User_Guide.docx`): installation, building data, using the dashboard, methodology (every transform, observation flags and `official_share`, uncertainty, gap coverage, the backtest, per-country spread, lagged predictors, residual-based validation), an interpretation checklist with worked examples, five step-by-step use cases, limitations, troubleshooting, and a glossary. Real Word heading styles, an auto-updating table of contents, numbered figure/table captions, and page numbers.
- **Presentation** (`docs/FAOSTAT_Correlation_Explorer_Presentation.pptx`): 22 slides at 16:9 with full speaker notes on every slide, a neutral placeholder palette (no FAO branding - a note on the title slide asks the presenter to apply the corporate template), and a live-demo script appendix with a screenshot fallback for each step.
- Both documents are generated by scripts under `docs/tools/` (`generate_user_guide.py`, `generate_presentation.py`, `make_transform_chart.py`, `capture_screenshots.py`, plus shared helpers in `docgen_common.py`) from the finished v0.6.0 tool, so they can be regenerated after future changes. A new `docs` extra (`python-docx`, `python-pptx`, `playwright`, `matplotlib`) supports them.
- `scripts/make_demo_data.py`: a synthetic demo cache generator, since this environment's network policy blocks both the FAOSTAT API and the bulk download host (confirmed by a failed `--source bulk` attempt) - every figure and worked example drawn from it is labelled "Illustrative data", and `docs/figures/SOURCES.md` records the exact command, configuration, and config_hash behind every one.

### Fixed

Two issues were caught while building the presentation, before they reached the shipped file: the first version of `add_figure` sized a screenshot by width alone, which let a portrait-oriented screenshot's height overflow a fixed-size 16:9 slide (silently clipped by PowerPoint, with nothing to raise an error); fixed by fitting every figure within a maximum width *and* height, preserving its real aspect ratio. Playwright's own `full_page` screenshot also under-captured every dashboard page, since Streamlit's main content area scrolls internally rather than growing the document body that `full_page` measures; fixed by resizing the browser viewport to the content's actual height before shooting. Neither reached a committed artefact - both were caught during the screenshot-capture and slide-generation steps themselves.

### Known limitation

LibreOffice headless rendering (`soffice --convert-to pdf`, used by the brief's own checklist to visually inspect every slide) is non-functional in this environment - it fails to load even a trivial plain-text file, independent of anything in this project's own output, so the render-and-inspect step could not be completed as specified. Both documents were instead validated structurally (`python-docx`/`python-pptx` open them, correct slide/section counts, every slide has speaker notes, correct 16:9 dimensions) and every embedded screenshot was reviewed directly as a rendered PNG before being embedded, including the crop and sizing fix above.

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
