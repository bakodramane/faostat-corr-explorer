# Implementation Brief: Functionality, Performance, and Dashboard UI/UX Overhaul (v0.9.0 / v1.0.0)

This brief is for an AI coding agent working in `faostat-corr-explorer`. It translates a full code and UI/UX audit of v0.8.0 (including inspection of the Streamlit dashboard code, engine/storage layers, and rendered screenshots in `docs/figures/`) into a structured, phased implementation plan.

Read the entire brief before writing code. Work phase by phase, and finish each phase (implementation, unit and `AppTest` tests, lint, docs, commit) before starting the next.

---

## 0. Context, Baseline, and Ground Rules

### 0.1 Project & Verified Baseline

`faostat-corr-explorer` (currently `v0.8.0`) is a locally run Python tool and Streamlit dashboard that computes pooled country-year correlations between FAOSTAT variables within and across domains to help FAO statisticians identify imputation predictors, validate data submissions, and explore cross-domain structure.

- **Verified baseline before this brief:**
  - Tests: `341 passed` (`pytest -q`), `ruff check .` clean (`E`, `F`, `I`, `line-length = 120`).
  - Runtime stack: Python `>=3.11`, `streamlit>=1.35` (tested on `1.67`), `altair` (`6.3`), `pandas>=2.0`, `numpy>=1.26`, `duckdb>=1.0`, `openpyxl>=3.1`. No SciPy dependency (keep it zero-SciPy).
  - No `.streamlit/config.toml` exists yet.
- **Files to read first:**
  - `README.md`, `docs/architecture.md`, `pyproject.toml`
  - `src/faostat_corr/app/Home.py`, `src/faostat_corr/app/pages/1_Leaderboard.py`, `src/faostat_corr/app/pages/2_Heatmap.py`
  - `src/faostat_corr/app/plotting.py`, `src/faostat_corr/app/rebuild.py`, `src/faostat_corr/app/export.py`
  - `src/faostat_corr/transform/scope.py`, `src/faostat_corr/storage/correlation_store.py`, `src/faostat_corr/engine/residuals.py`, `src/faostat_corr/engine/backtest.py`, `src/faostat_corr/engine/coverage.py`
  - `tests/test_home_page.py`, `tests/test_leaderboard_page.py`, `tests/test_heatmap_page.py`, `tests/test_session_state.py`, `tests/test_plotting.py`

### 0.2 Ground Rules

1. **Verify before editing.** Confirm every finding below against the current code before changing it. If a finding is already fixed or differs from what is described, document that in your phase report and adapt cleanly.
2. **Preserve the layered architecture.** Keep `from __future__ import annotations`, pure testable functions in `transform/`, `engine/`, and `storage/`, and Streamlit code strictly inside `src/faostat_corr/app/`. Put new reusable UI layout/widget logic in `src/faostat_corr/app/components.py` and chart/data-shaping logic in `src/faostat_corr/app/plotting.py` so everything non-trivial is unit-testable without a browser.
3. **Preserve per-variable transform invariance.** `rebuild_pair_series` in `app/rebuild.py` must continue to match `rebuild_transformed_matrix` and stored DuckDB rows identically. `tests/test_scatter_provenance.py` must continue to pass without weakening any assertion.
4. **Backward compatibility for DuckDB stores and caches.** Do not break existing correlation stores or cached parquet files. Any new optional query parameter (e.g. `deduplicate` in `leaderboard()`) must have a clear, well-documented default and keep existing call sites working.
5. **Preserve Streamlit page paths and `AppTest` contracts.** Keep `Home.py`, `pages/1_Leaderboard.py`, and `pages/2_Heatmap.py` as valid entry points, and respect `tests/test_session_state.py`'s isolation guarantee (navigating between pages via the sidebar must not leak unintended widget state across pages; explicit deep-link buttons should use a dedicated query-param / one-shot handoff key that is consumed once).
6. **Offline tests and clean CI.** No test may hit the network. Run `.venv\Scripts\python.exe -m pytest -q` (or `pytest -q`) and `ruff check .` at the end of every phase; both must pass with zero errors.
7. **Prose style.** UK English, Oxford comma, direct and plain sentences. Do not add FAO logos, emblems, or official corporate branding.
8. **Git discipline.** Commit cleanly at the end of each phase with a descriptive message summarising the completed items.

---

## Phase 1: Functional Correctness, Data Integrity, and Performance

Fix verified bugs, statistical inconsistencies, unhandled error states, and avoidable I/O or serialization bottlenecks before redesigning the UI.

### 1.1 Show Country Names Everywhere (`area_labels`)

**Finding.** Throughout the detail views, raw numeric FAOSTAT area codes (`"7"`, `"4"`, `"22"`, `"40"`, `"106"`) are shown instead of country names:
- `app/plotting.py`: `scatter_dataframe` and `residual_highlighted_scatter` put bare area codes in the `"area"` column and tooltip.
- `Home.py:866-870`: the residual review table displays bare numeric codes in the `area` column (visible in `docs/figures/home_detail_scatter.png`).
- `Home.py:915-919`: the country selector for the time-series overlay lists raw numeric strings (`areas_with_both`) with no `format_func`.

**Changes.**
- Extend `Scope` in `transform/scope.py` to carry `area_labels: dict[str, str]` built directly from the loaded `raw[["Area Code", "Area"]].drop_duplicates()` (one domain at a time inside `build_scope`, updating a dict so it works even when `exclude_aggregates=False` or an area registry parquet is missing).
- Add a lightweight cached helper in `app/rebuild.py` (or `storage/cache.py`), e.g. `load_area_labels(domains: Sequence[str]) -> dict[str, str]`, that reads only `["Area Code", "Area"]` columns from cached raw parquet files (`pd.read_parquet(path, columns=["Area Code", "Area"])`) with fallback to area registries.
- Update `scatter_dataframe` in `app/plotting.py` to accept an optional `area_labels: dict[str, str] | None = None` and add an `area_name` column (falling back to the area code when unmapped).
- Update `compute_residuals` / `Home.py` so the residual table and "Download for data review" CSV include both `area_code` (or `area`) and `area_name` (human-readable country name first).
- Update the country time-series `selectbox` in `Home.py` to display `f"{area_labels.get(code, code)} ({code})"` sorted alphabetically by country name.

**Tests.** Unit tests for `Scope.area_labels`, `load_area_labels`, `scatter_dataframe` with and without `area_labels`, and an `AppTest` check confirming country names appear in the Explorer detail controls.

---

### 1.2 Deduplicate Mirrored Pairs on the Leaderboard & Complete Config Labels

**Finding.**
1. Because `build_topk_blocks` writes directed top-K rows per source variable, whenever variable A is in B's top-K and B is in A's top-K, `storage/correlation_store.py:leaderboard()` returns BOTH `(A, B)` and `(B, A)` consecutively (visible in `docs/figures/leaderboard_overview.png`), wasting up to half the table and half the `limit` budget on exact mirror duplicates.
2. `1_Leaderboard.py:193-204` (`_config_label`) omits `year_from`, `year_to`, `area_scope`, `flag_filter`, `mechanical`, and the domain set. Two builds differing only by year window, flag filter, region, or domain display identical labels except for the 8-character hash, and the long string truncates in the sidebar.
3. `1_Leaderboard.py:293` still tells users to `"Relax min_overlap or the domain/transform/method filters"` even though transform/method are no longer filters on that page.

**Changes.**
- Add `deduplicate: bool = True` to `leaderboard()` in `storage/correlation_store.py`:
  - When `deduplicate=True` and the query is not an asymmetric cross-domain filter (i.e. `domain_a == domain_b` or either is `None`), deduplicate unordered pairs `{(domain_a, var_a), (domain_b, var_b)}` in DuckDB SQL (for example using `QUALIFY ROW_NUMBER() OVER (PARTITION BY LEAST(domain_a || '|' || var_a, domain_b || '|' || var_b), GREATEST(domain_a || '|' || var_a, domain_b || '|' || var_b) ORDER BY domain_a, var_a) = 1`) BEFORE applying `ORDER BY ... LIMIT ?` so `limit` returns `limit` distinct pairs.
  - When both `domain_a` and `domain_b` are explicitly set to two *different* domains (e.g. `domain_a="QCL"`, `domain_b="TCL"`), every returned row already has a distinct unordered pair within that filter, so directional order (`domain_a` -> `domain_b`) is preserved.
- Add a sidebar checkbox on `1_Leaderboard.py`: `"Hide mirrored duplicate pairs (A–B / B–A)"`, defaulting to `True`.
- Update `_config_label` to produce a compact, scannable primary label (e.g. `logdiff · pearson · QCL,TCL · 2010–2023 · official_only (6d94a954)`) including non-default scope attributes (`year_from`/`year_to`, `area_scope` count, `flag_filter`, `mechanical`, and domains inferred from `data_vintage` or the store), and render the full configuration breakdown cleanly in a compact summary strip or expander in the main area.
- Fix the empty-state message at `1_Leaderboard.py:293` to name only the filters actually present on the page.

**Tests.** Unit tests in `tests/test_correlation_store.py` verifying `leaderboard(..., deduplicate=True)` collapses `(A, B)` / `(B, A)` before applying `limit`, `deduplicate=False` preserves both, and asymmetric `domain_a != domain_b` queries stay directional. Add a test for `_config_label` formatting with year/flag/area scopes.

---

### 1.3 Make Candidate Lag (`lag > 0`) End-to-End Consistent

**Finding.**
1. **Verified bug in `Home.py:552-554`:** `country_spread_table` is called with the *unlagged* `standardized` matrix while `pooled_r_lookup` comes from the *lagged* `ranked["r"]`. When `lag > 0`, `median_r` and `iqr_r` reflect `lag = 0` while `same_sign_share` compares unlagged per-country correlations against a lagged pooled `r`!
2. **Half-wired workflow:** `gap_coverage`, `official_share`, `run_backtest`, and the entire Detail Panel (`rebuild_pair_series`, scatter, residuals, per-country histogram, time-series overlay) ignore `lag`. For nowcasting (Use Case 2 in the User Guide), a lag-1 predictor only needs data at year `t - 1` to predict a missing target at year `t`, and analysts need to inspect and backtest the lagged relationship directly.

**Changes.**
- Fix `Home.py:552-554` immediately so `country_spread_table` receives `lagged_matrix` instead of `standardized`.
- Add `lag: int = 0` to `rebuild_pair_series` in `app/rebuild.py`: apply `lag_matrix` to column `b` (candidate) only, after transform/winsorise/rank (matching `Home.py`'s exact pipeline), preserving `lag=0` as a zero-overhead no-op.
- Add `lag: int = 0` to `gap_coverage` in `engine/coverage.py` and `official_share_one_vs_all` in `engine/correlate.py` (or pass `lag_matrix(raw.values, raw.observation_keys, lag)` with target column restored unlagged): when `lag > 0`, candidate presence at `(area, year - lag)` counts as covering a target gap at `(area, year)`.
- Add `lag: int = 0` to `run_backtest` in `engine/backtest.py` (shift the predictor series by `lag` years per area before pairing with the target at year `t`).
- Pass `lag` through to the Detail Panel (scatter, exact Spearman, residuals, per-country spread, and time-series overlay — clearly labelling the candidate axis/legend as `(lagged by N yr)` when `lag > 0`) and to the Backtest section.

**Tests.** Unit tests for `lag > 0` in `rebuild_pair_series` (matching lagged `one_vs_all_ranked` `r` and `n`), `gap_coverage`, `run_backtest`, and `country_spread_table` consistency in `tests/test_home_page.py`.

---

### 1.4 Include Real FAOSTAT Observation Flags in Residual-Based Data Review

**Finding.** `engine/residuals.py` names its outlier-severity column `"flag"` (`"extreme (|z| >= 5)"`, `"high (|z| >= 3)"`, `"notable"`), which collides conceptually with FAOSTAT observation flags (`A`, `E`, `I`, etc.), and omits actual FAOSTAT observation flags from the residual table and CSV export — even though reviewing whether a residual outlier is an official submission (`A`) or an FAO estimate (`E`/`I`) is central to data-quality validation.

**Changes.**
- Extend `compute_residuals` in `engine/residuals.py` to accept optional `x_obs_flags: Sequence[str] | None = None`, `y_obs_flags: Sequence[str] | None = None`, and `area_labels: dict[str, str] | None = None` (default `None` for full backward compatibility).
- Add columns `area_name`, `x_obs_flag`, `y_obs_flag` (populated when passed; `""` or omitted gracefully if the cache predates flag tracking), and `severity` (keeping `"flag"` as an alias or updating callers/tests cleanly — prefer adding `severity` and keeping `flag` or cleanly migrating with updated tests; check `tests/test_residuals.py` first and keep backward compatibility if external callers rely on `"flag"`).
- Add a helper in `app/rebuild.py` (or extend `rebuild_pair_series` with a companion `load_pair_raw_flags`) to fetch aligned raw FAOSTAT `Flag` strings for the selected pair's `(area, year)` keys so `Home.py` (and the Leaderboard Detail Panel) display and export `area_name`, raw values, transformed values, standardised residual, severity, and both variables' FAOSTAT observation flags.

**Tests.** Extend `tests/test_residuals.py` to verify `area_name`, `x_obs_flag`, and `y_obs_flag` alignment and missing-flag fallback.

---

### 1.5 Graceful Error Handling, Input Validation, and Backtest Baseline Deduplication

**Findings.**
1. `Home.py:344-368` and `2_Heatmap.py:213-255` catch only `FileNotFoundError`. Selecting `flag_filter != "all"` against a pre-v0.5.0 cache without a `Flag` column raises an uncaught `KeyError` traceback in the browser.
2. Setting `year_from > year_to` is not validated and leads to confusing empty-state messages (`"Widen the domain/element/item search above"` in `Home.py`, `"No cached raw data"` in `2_Heatmap.py`).
3. `Home.py:589` prints `Target is missing 0 eligible cells` when `ranked` is empty (even when the target actually has missing cells), because it reads `ranked['target_missing_n'].iloc[0]` instead of `gap_df['target_missing_n'].iloc[0]`.
4. `Home.py:741-764` runs `run_backtest` in a loop over up to 5 candidates and concatenates the full output, repeating identical baseline rows (`carry_forward`, `linear_interpolation` / `country_trend`) up to 5 times!

**Changes.**
- Catch `KeyError` (from `filter_by_flag` on legacy caches) and `ValueError` around scope loading on both `Home.py` and `2_Heatmap.py`, showing a clear `st.error(...)` with the exact remediation command (`faostat-corr build --domain ...`).
- Validate `year_from <= year_to` right after the sidebar inputs; if invalid, show a clear `st.warning("Year from must be less than or equal to Year to.")` and `st.stop()`.
- Distinguish empty loaded scope (`len(standardized_variables) == 0` -> advise relaxing year/area/flag/coverage scope in the sidebar) from narrow target-picker filters (`len(candidates) == 0` -> advise widening domain/element/item search).
- Read `target_missing_n` from `gap_df` (using `raw_target_index`) rather than `ranked.iloc[0]`.
- Deduplicate baseline rows in the Backtest results table: present target-only baselines once (labelled `"Baseline (target only)"`), followed by each candidate's `ratio` and `log_linear` rows, and add a helper column showing whether each model beats the best baseline on MdAPE (and by how many percentage points).

**Tests.** Add `AppTest` tests for `year_from > year_to`, legacy cache + `official_only` `KeyError` handling, empty `ranked` `target_missing_n` accuracy, and multi-candidate backtest baseline deduplication.

---

### 1.6 Eliminate Redundant Disk I/O, Deep Copies, and Per-Rerun Export Serialization

**Findings.**
1. **Per-rerun `openpyxl` freeze:** `Home.py:694-705`, `1_Leaderboard.py:413-424`, and `2_Heatmap.py:373-384` call `to_excel_bytes(export_df, about=about)` and `to_csv_bytes(export_df)` eagerly on EVERY Streamlit rerun (even when clicking a row, switching a country, or toggling a detail tab). On multi-domain scopes with thousands of rows, `openpyxl` blocks the UI for seconds on every click.
2. **Uncached pair rebuilds on `Home.py`:** `Home.py:788`, `821`, `835` call `rebuild_pair_series` directly 2–3 times on every rerun without caching, re-reading parquet files from disk and recomputing Theil-Sen residuals and per-country correlations every time the user picks a different country in the time-series dropdown!
3. **Deep-copied matrix & double load on `2_Heatmap.py`:** `2_Heatmap.py:77` uses `@st.cache_data` (which deep-copies the full domain matrix on every hit) instead of `@st.cache_resource`, and loads the domain parquet twice (once in `_registry`, once in `_standardized_matrix`).
4. **Duplicate parquet reads on `1_Leaderboard.py`:** `_label_lookup` (`1_Leaderboard.py:80`) and `_variable_details_lookup` (`1_Leaderboard.py:95`) both read `load_raw_multi([domain_code])` and rebuild the variable registry independently.

**Changes.**
- Cache export generation (or use a two-step/popover export trigger, or Streamlit's callable `data=` in `st.download_button` if supported by `streamlit>=1.35`, otherwise `@st.cache_data` keyed on lightweight state + an "Export" `st.popover` / `"Prepare Excel export"` pattern so `openpyxl` NEVER runs unless the user opens Export or requests it). Keep `tests/test_leaderboard_page.py` and `tests/test_heatmap_page.py` export-capture tests passing (update cleanly if needed, ensuring export provenance remains fully tested!).
- Add `@st.cache_data` wrappers (shared in `app/components.py` or `app/rebuild.py`) for `_pair_series`, `_pair_residuals`, and `_pair_country_spread` on `Home.py` (matching `1_Leaderboard.py`'s cached `_pair_series`).
- Refactor `2_Heatmap.py` to use `build_scope(..., with_registry=True)` cached with `@st.cache_resource` (matching `Home.py`), reading the domain parquet once instead of twice.
- Consolidate `_label_lookup` and `_variable_details_lookup` on `1_Leaderboard.py` into a single `@st.cache_data` `_domain_variable_registry(domain_code)` that loads the raw parquet once per domain.

**Tests.** Confirm all existing `AppTest` tests pass and add a unit test verifying `1_Leaderboard.py` / `2_Heatmap.py` helpers avoid duplicate loads (e.g. via monkeypatch call counter).

---

## Phase 2: Dashboard UI/UX Overhaul & Visual Polish

Transform the dashboard from a prototype layout with raw snake_case tables, walls of grey captions, and truncated charts into a cohesive, executive-ready analytical workbench for FAO statisticians.

### 2.1 Theme, Visual Hierarchy, and Clean Status Chrome

**Findings.**
- No `.streamlit/config.toml` exists; the app renders in default Streamlit red/grey.
- `Home.py:382-403` renders one full `st.warning` / `st.caption` banner per cached domain. At full-catalogue scale (20–49 domains), this creates a towering stack of warning boxes pushing the app off-screen.
- `1_Leaderboard.py:318` displays raw ISO timestamps with microseconds (`Built 2026-09-28T21:44:09.099966+00:00.`).
- Repetitive 3–4 line disclaimer captions appear above and below every table on every page.

**Changes.**
- Create `.streamlit/config.toml` with a calm, high-contrast institutional data theme (no FAO logos/emblems):
  - `primaryColor = "#0B5CAD"` (deep analytical blue)
  - `backgroundColor = "#FFFFFF"`
  - `secondaryBackgroundColor = "#F4F6F9"`
  - `textColor = "#1C2430"`
  - `font = "sans serif"`
- Add a clean helper `format_utc_timestamp(iso_str: str) -> str` in `app/components.py` rendering e.g. `2026-09-28 21:44 UTC (3h ago)`.
- Replace the per-domain vertical warning stack on `Home.py` with a single compact **Scope & Freshness bar**:
  - A 4-column **KPI strip** (`st.metric`) showing:
    1. `Variables in scope` (with domain count delta/caption)
    2. `Panel grid` (`n` country-years, aggregates status)
    3. `Memory footprint` (MB)
    4. `Cache freshness` (e.g. `All fresh` or `N stale domain(s)`), paired with an expandable `"View domain freshness & details"` `st.popover` / `st.expander` containing a clean table of every selected domain's last pull time, source (`api`/`bulk`), row count, and status.
- Condense the verbose exploratory disclaimer into a concise 1-line subtitle + a `"How to interpret"` `st.popover` (see also §3.5) instead of repeating 4-line captions on every page.
- Standardize deprecated Streamlit kwargs: replace `use_container_width=True` on `st.altair_chart` with `width="stretch"` (or keep compatibility cleanly with zero deprecation warnings in Streamlit 1.67 while remaining compatible with `>=1.35` — verify via a quick runtime check).

---

### 2.2 Shared UI Components & Ergonomic Sidebar (`src/faostat_corr/app/components.py`)

**Findings.**
- `Home.py` and `2_Heatmap.py` duplicate ~65 lines of identical year-range, area-scope radio/CSV upload/group-select, and flag-filter sidebar code, yet place them in opposite orders (`Home.py` puts Scope on top; `2_Heatmap.py` puts Configuration on top and Domain in the main canvas).
- `Home.py`'s sidebar has 12+ flat controls, forcing constant vertical scrolling on standard laptops.
- There is no "Reset to defaults" button.
- Download buttons sit in `st.columns(2)` with awkward empty space spanning half the screen.

**Changes.**
- Create `src/faostat_corr/app/components.py` housing shared, well-typed Streamlit components:
  - `render_scope_sidebar(...)` (domains / single domain, year from/to, collapsible `"Area & flag subsetting"` expander showing a concise badge when custom areas or non-default flags are active).
  - `render_correlation_sidebar(...)` (core controls visible immediately: `Transform`, `Method`, `Minimum overlap`, `Hide pairs related by definition`; secondary controls inside a collapsible `"Advanced parameters"` expander: `Winsorize limit`, `Minimum variable coverage`, `Candidate lag`, `Exclude aggregate areas`, with a small status caption when any advanced control differs from default).
  - `"Reset to defaults"` button at the bottom of the sidebar.
  - `render_export_toolbar(label, csv_fn, xlsx_fn, prefix, ...)` — compact right-aligned toolbar row (`[title | Download CSV | Download Excel]` or an `"Export"` `st.popover`) eliminating the wide empty gap between buttons.
  - `render_pair_inspector(...)` — shared Detail Panel reused across Explorer, Leaderboard, and Heatmap (§2.4).
- Standardize sidebar ordering on `Home.py` and `2_Heatmap.py` (`Scope` first, `Correlation settings` second, `Advanced` expander third). Move `2_Heatmap.py`'s domain selector to the sidebar (or keep a clear top control bar alongside element/item pickers — whichever is cleanest and keeps `tests/test_heatmap_page.py` clean and intuitive).

---

### 2.3 Formatted, Scannable Data Tables (`st.column_config`) & Column Presets

**Findings.**
- Look at `docs/figures/home_explorer_ranked.png`: the Explorer table dumps 21 unformatted `snake_case` columns (`r`, `n`, `n_areas`, `ci_lower`, `official_share`, `target_missing_n`, `gap_fill_share`, ...), with uneven floats (`-0.119` vs `0.0952`), raw proportions (`0.816` instead of `81.6%`), a redundant constant `target_missing_n` column on every row, and horizontal clipping before `gap_fill_share` or `imputation_score` are even visible!
- Look at `docs/figures/leaderboard_overview.png`: `transform` and `method` repeat identical constant values on every row, and `relationship` repeats `none` when `hide_mechanical=True`.

**Changes.**
- Configure `column_config` on every `st.dataframe` across all three pages using `st.column_config.TextColumn`, `NumberColumn`, `ProgressColumn`, and `CheckboxColumn`, with human-readable titles and `help=` tooltips on every column:
  - `r`, `median_r`, `ci_lower`, `ci_upper`: `NumberColumn(format="%.3f")`
  - `n`, `n_areas`, `n_years`, `gap_fill_n`, `n_countries`: `NumberColumn(format="%d")` (or comma-grouped)
  - `year_min`, `year_max`, `year`: `NumberColumn(format="%d")` (never `2,015`!)
  - `official_share`, `gap_fill_share`, `gap_fill_recent_share`, `same_sign_share`, backtest `coverage`: `ProgressColumn(min_value=0.0, max_value=1.0, format="%.0%%")` (or `NumberColumn` formatted as percentage; verify `AppTest` dataframe `.value` keeps underlying numeric values intact!)
  - `imputation_score`: `ProgressColumn(min_value=0.0, max_value=1.0, format="%.3f")`
  - `bh_significant`: `CheckboxColumn("FDR < 5%")`
  - Residual table `x_raw` / `y_raw`: `NumberColumn(format=",.2f")`; `standardized_residual`: `NumberColumn(format="%.2f")`
  - Backtest `mdape`: `NumberColumn("MdAPE (%)", format="%.1f%%")`; `mae`: `NumberColumn("MAE", format=",.2f")`
- On `Home.py`, add a segmented/radio **Table view preset** above the ranked table:
  - **Imputation focus (default):** `Variable`, `r`, `n`, `Countries`, `Gap fill %`, `Recent 5y %`, `Imputation score`, `Official %`, `Country median r`, `Same-sign %`
  - **Statistical diagnostics:** `Variable`, `r`, `n`, `Countries`, `Years`, `Year range`, `95% CI low`, `95% CI high`, `FDR < 5%`, `Official %`, `Country median r`, `IQR`, `Same-sign %`, `Relationship`
  - **All columns:** full 20-column view (excluding constant `target_missing_n`, which is elevated to a clear KPI badge above the table, while still retained in CSV/Excel exports for reproducibility!).
- On `1_Leaderboard.py`, drop redundant constant `transform` and `method` columns from the on-screen display table (they are shown in the active configuration banner and retained in exports!), and hide `relationship` when `hide_mechanical=True` (unless the store predates tracking).

---

### 2.4 Reordered Explorer Flow & Tabbed Shared Pair Workbench

**Findings.**
- On `Home.py`, `"Test as a predictor"` (Backtest) sits *between* the ranked correlates table and the clicked row's Detail Panel, forcing users to scroll past an empty backtest section every time they click a row to inspect a scatter plot.
- The Detail Panel stacks scatter, 25-row residual table, download button, histogram, country selector, and line chart into one huge vertical column.
- Meanwhile, `1_Leaderboard.py` only shows a bare `st.scatter_chart` when a row is clicked, and `2_Heatmap.py` offers no click-to-inspect detail view at all.

**Changes.**
- Reorder `Home.py` so the **Pair Inspector** appears *immediately* below the ranked correlates table when a row is selected (and shows a crisp, inviting callout card when no row is selected yet).
- At the top of the Pair Inspector, display a 5-metric **Pair KPI Strip**:
  1. `Correlation (r)` (plus exact Spearman note when `method == "spearman"`)
  2. `Overlap (n)` (sub-caption: `X countries · Y years · YYYY–YYYY`)
  3. `95% CI` (or `—` when `n_areas <= 3`)
  4. `Official share` (percentage of overlap official on both sides)
  5. `Country consistency` (`median r` and `% same sign`, or `Gap fill %` on Explorer)
- Structure the Pair Inspector cleanly with `st.tabs`:
  1. **Scatter & Fit** — enhanced Altair scatter with variable-name axes, robust fit line, and flagged-point legend.
  2. **Transform Robustness** — automated cross-transform stability chart/table (§3.1).
  3. **Country Consistency & Time Series** — side-by-side (or stacked cleanly) per-country correlation histogram + country time-series overlay with mode toggle (§2.5).
  4. **Residual Review** — top-25 outlier table with country names, raw values, and FAOSTAT flags + `"Download for data review"` button.
  5. **Backtest Predictor** (on Explorer, or placed as a dedicated top-level tab alongside the Pair Inspector so users can compare up to 5 candidates at once without needing a single row selected).
- Reuse `render_pair_inspector` on `1_Leaderboard.py` (preserving the strict `r`/`n` provenance match check before plotting!) and on `2_Heatmap.py` (when clicking a row in the heatmap's pairs table).

---

### 2.5 Publication-Grade Interactive Charts (`src/faostat_corr/app/plotting.py`)

**Findings (verified from `docs/figures/home_detail_scatter.png`, `heatmap_overview.png`, and `plotting.py`).**
1. **Scatter (`residual_highlighted_scatter` and `1_Leaderboard.py`):**
   - Axes are literally `"x"` and `"y"`, no zero reference lines, no robust Theil-Sen trend line, no legend, no `.interactive()` zoom/pan, and tooltips show bare numeric area codes.
2. **Per-country correlation histogram (`country_correlation_histogram`):**
   - Y-axis renders fractional country ticks (`0.0, 0.2, 0.4, ..., 2.0`), x-axis lacks `0` and `pooled r` reference markers.
3. **Country time series (`Home.py:924`):**
   - Uses bare `st.line_chart` with generic `"target"`/`"predictor"` legend, comma-formatted years (`2,015`), and drops gap years where the target is missing (hiding the exact cells an imputer needs to see!).
4. **Heatmap (`heatmap_chart`):**
   - Long labels (`"Area harvested - Rice, paddy (ha)"`) truncate identically to `"Area harvested - ..."` and Altair drops half the y-axis labels due to overlap (`heatmap_overview.png` shows only 5 labels for 9 rows!).
   - Diagonal / below-`min_overlap` cells are plain white, indistinguishable from `r = 0`.
   - Variables appear in arbitrary/coverage order rather than clustered by correlation similarity.

**Changes.**
- **`residual_highlighted_scatter`** (used on Explorer, Leaderboard, and Heatmap):
  - Accept `x_label: str`, `y_label: str`, optional `fit_slope: float | None`, `fit_intercept: float | None`, and `transform: str`.
  - Label axes cleanly with variable name + transform (truncated cleanly to ~55 chars with full name in tooltip/title).
  - Add subtle dashed reference rules at `x = 0` and `y = 0` (when the data spans zero).
  - Overlay the pooled Theil-Sen robust line (toggleable or subtle dashed line) so users immediately see *why* red points are flagged as residual outliers.
  - Add a proper colour legend (`Normal observation` vs `Top residual outlier`), `.interactive()` zoom/pan, and rich tooltips: `Country` (`area_name`), `Area code`, `Year`, `Target (raw)`, `Candidate (raw)`, `Target (transformed)`, `Candidate (transformed)`, and FAOSTAT flags when present.
- **`country_correlation_histogram`**:
  - Accept optional `pooled_r: float | None = None` and `median_r: float | None = None`.
  - Fix y-axis to integer ticks (`axis=alt.Axis(tickMinStep=1, format="d")`).
  - Anchor x-axis cleanly within `[-1, 1]` (`alt.Scale(domain=[-1, 1])` with `alt.Bin(extent=[-1, 1], step=0.1)`).
  - Overlay a subtle vertical rule at `r = 0` and a bold annotated vertical rule at `pooled_r` (and optional dashed rule at `median_r`) so divergence between pooled and typical country behaviour jumps off the page.
- **`country_time_series_chart`** (new Altair builder in `app/plotting.py`, replacing `st.line_chart` while keeping `indexed_time_series` intact for unit tests):
  - Offer a mode toggle:
    1. **Indexed (first shared year = 100)** — clear horizontal `100` reference rule, actual variable names in legend, non-comma integer years (`format="d"`), graceful warning when base year value is `0` (offering to switch to dual-axis raw levels or rebase to first non-zero shared year).
    2. **Raw levels (dual y-axes, showing gap years)** — includes ALL years for that country where *either* variable is present (not dropping target-missing years!), shading or marking years where the target is missing and the predictor is available so statisticians can visually inspect real gap coverage!
- **`heatmap_chart` & `order_variables_for_heatmap`**:
  - Add a smart label shortener (`short_heatmap_labels(variables, registry, strip_element: bool)`) so when a single element is selected (e.g. `Production`), axis labels show `"Wheat (t)"` instead of `"Production - Wheat (t)"`, and when multiple elements are shown, format as `"Wheat · Area harvested"` (item first!) so prefixes never collide!
  - Set `axis=alt.Axis(labelLimit=260, labelOverlap=False, labelAngle=-45)` on x and `axis=alt.Axis(labelLimit=260, labelOverlap=False)` on y, and increase row height to `max(360, 28 * n_variables)`.
  - Distinguish diagonal / below-`min_overlap` cells cleanly (e.g. light neutral grey background `#EEF1F5` with `"Self"` or `"Overlap < min"` tooltip) so they never look like `r = 0`.
  - Add optional **in-cell `r` value annotations** (`mark_text` with contrast-aware text colour) enabled automatically when `n_variables <= 18` (with a checkbox toggle).
  - Add pure NumPy/Python **seriation / correlation clustering** (`order_variables_for_heatmap(r_matrix, variables)` — e.g. simple greedy nearest-neighbour or average-linkage hierarchical clustering without SciPy!) with a sidebar/control toggle `"Cluster similar variables"` (default `True`) so correlated blocks appear clearly along the diagonal.

**Tests.** Update and extend `tests/test_plotting.py` to test axis titles, integer y-ticks, `[-1, 1]` histogram domain, `pooled_r` rule layer, dual-axis / gap-year time-series frame builder, `short_heatmap_labels`, `order_variables_for_heatmap`, and pinned `[-1, 1]` `redblue` heatmap colour scale.

---

## Phase 3: High-Impact Analytical & Workflow Enhancements

### 3.1 Automated "Consistency Across Transforms" Robustness Check

**Finding.** `README.md` highlights checking a pair across `levels`, `growth`/`logdiff`, `within`/`within_log`, and `rank`/Spearman as *"the strongest check"* of whether a correlation is genuine or a trend/scale artefact. Today, doing this requires manually switching the sidebar transform 5+ times, rebuilding the full multi-domain matrix each time.

**Changes.**
- Add a pure helper `transform_robustness_table(variable_a, variable_b, *, exclude_aggregates, winsorize, year_from, year_to, area_codes, flag_filter, lag=0) -> pd.DataFrame` in `app/rebuild.py`:
  - Loads the pair's filtered raw data **once** (not 6 times!), builds the 2-column wide matrix once, and evaluates Pearson `r` (and `n`) across `("levels", "log", "logdiff", "growth", "diff", "within", "within_log")` plus exact Spearman on `"levels"` and `"logdiff"`.
- Render this inside the Pair Inspector's **Transform Robustness** tab as a clean horizontal Altair diverging bar chart (`[-1, 1]`, highlighting the currently active transform) alongside a formatted summary table and an automatic plain-English interpretation note (e.g. flagging when `levels` is high `|r| >= 0.7` but `logdiff` and `within_log` drop below `0.2`, indicating a likely scale/trend artefact).

**Tests.** Unit tests in `tests/test_rebuild.py` (or `tests/test_plotting.py`) verifying single-load multi-transform agreement with `rebuild_pair_series` and expected artefact behaviour on a synthetic trending panel.

---

### 3.2 Post-Ranking Filters & Search on Explorer and Leaderboard

**Finding.**
- On `Home.py`, exploring 10–49 domains returns thousands of correlates with no way to filter the candidate list (e.g. "show predictors of a QCL variable coming *only from Trade/Prices domains*", "positive correlates only", "gap fill >= 50%", "FDR significant only", or keyword search on candidate name).
- On `1_Leaderboard.py`, there is no variable/item text search, no sign filter, and no cross-domain-only toggle (`domain_a != domain_b`).

**Changes.**
- On `Home.py`, add a compact, collapsible or single-row **Filter candidates** bar right above the ranked table:
  - Candidate domain multiselect (defaults to all loaded domains — enables instant "cross-domain predictors only" workflows!).
  - Candidate search (`text_input`, substring match on label).
  - Sign filter (`All` / `Positive (+)` / `Negative (−)`).
  - Quick toggles/thresholds: `BH significant only` checkbox, optional `Min gap fill %` slider (shown when `target_missing_n > 0`), optional `Min official %` slider.
  - Show `"Showing X of Y correlates"` count badge and ensure row selection maps cleanly to the filtered DataFrame (`filtered_ranked.iloc[selected_rows[0]]`) and exports reflect the filtered view (with active candidate filters recorded in the Excel `About` sheet!).
- On `1_Leaderboard.py`, add:
  - `"Cross-domain pairs only"` checkbox (`domain_a != domain_b`, pushed into SQL in `leaderboard()` via `cross_domain_only: bool = False`).
  - Correlation sign filter (`All` / `Positive (+)` / `Negative (−)` — also supported in SQL in `leaderboard()` via `sign: str = "all"`).
  - Variable/item search box (`text_input`, matching `label_a` or `label_b` case-insensitively).

**Tests.** Unit tests for `leaderboard(..., cross_domain_only=True, sign="positive"/"negative")` in `tests/test_correlation_store.py`, plus `AppTest` checks on `Home.py` and `1_Leaderboard.py`.

---

### 3.3 Heatmap Custom Variable Picker, Mechanical Toggle, and Click-to-Inspect

**Finding.** `2_Heatmap.py` always selects the top-N variables by raw observation count within a domain/element, with no item search or manual selection, no toggle to hide mechanical pairs from the pairs table, and no way to click a pair to inspect its scatter/time series.

**Changes.**
- Add an optional **Item search / custom variable picker** on `2_Heatmap.py` (`text_input` filter + optional `multiselect` to hand-pick up to `DEFAULT_HEATMAP_VARIABLE_CAP` specific variables instead of relying solely on top-N by coverage).
- Add `"Hide pairs related by definition"` checkbox to the heatmap's companion pairs table (using `build_relationship_lookup` / `classify_pair`, default `False` or `True` — clearly labelled).
- Enable `on_select="rerun", selection_mode="single-row"` on the heatmap's companion pairs `st.dataframe` and wire it to the shared `render_pair_inspector` component!

**Tests.** Extend `tests/test_heatmap_page.py` to cover item search, variable clustering toggle, and mechanical-pair filtering on the pairs table.

---

### 3.4 Cross-Page Deep Linking & Shareable URL State

**Finding.** The three pages are isolated silos. An analyst who spots an interesting pair on the Leaderboard or Heatmap cannot jump directly into the Explorer to evaluate gap coverage, per-country spread, and backtest performance for that target, nor share a URL pointing to a specific target and configuration on a team deployment.

**Changes.**
- Add an **"Open target in Explorer"** button inside the Leaderboard and Heatmap Pair Inspectors that sets `st.query_params` (e.g. `domains`, `target` encoded cleanly as `DOMAIN:ELEM:ITEM`, `transform`, `method`) and calls `st.switch_page("Home.py")`.
- On `Home.py`, read incoming `st.query_params` once on initial load to pre-populate `domains`, `transform`, `method`, and `target` (gracefully ignoring unknown or uncached values with a subtle info toast/caption), and offer a compact `"Copy shareable link"` / `"Update URL"` control (or clean URL sync that does NOT violate `tests/test_session_state.py`'s sidebar page-switch isolation — verify carefully!).

**Tests.** Unit tests for URL parameter encoding/decoding helpers and an `AppTest` test confirming deep-link params pre-select the requested domain/target/transform while `tests/test_session_state.py` continues to pass unchanged.

---

### 3.5 In-App Methodology Quick Guide & Cache/Store Overview

**Finding.** Every page tells users `See "Understanding the correlations" in the README` as unclickable text, which is unhelpful on a shared team web server. There is also no single place to inspect what domains are cached locally, which have observation flags or area registries, and which configurations are pre-built in DuckDB.

**Changes.**
- Add a reusable **"Methodology & Metrics Guide"** (`render_methodology_popover()` / `st.expander` in `app/components.py`) accessible from the header of every page, containing:
  - Concise table of all 8 transforms (what each removes and when to use it),
  - 4-point confidence checklist (`n` & `n_areas`, consistency across transforms, Pearson vs Spearman, scatter & country consistency),
  - Glossary of key metrics (`official_share`, `gap_fill_share`, `imputation_score`, `FDR < 5%`, `Theil-Sen residual`, `MdAPE`).
- Add a compact **"Cache & Store Status"** `st.expander` (or popover in the sidebar footer) showing cached domains, last pull date/source, row counts, whether each parquet includes the `Flag` column (checked via `pyarrow.parquet.read_schema(path).names` without reading data!), and how many configurations exist in `correlations.duckdb`.

**Tests.** Unit test for the lightweight parquet-schema flag-column check helper (`domain_has_flags(domain_code) -> bool`).

---

### 3.6 Visual Backtest Comparison & Export

**Finding.** The Backtest section renders a raw unformatted table with repeated baselines and no visual comparison or export.

**Changes.**
- Alongside the deduplicated, formatted Backtest results table (§1.5, §2.3), render a clean Altair grouped horizontal bar chart comparing **MdAPE (%)** (lower is better) and **Coverage (%)** across the selected candidates' `ratio` and `log_linear` models vs a vertical dashed reference line for the **best target-only baseline**.
- Add CSV and Excel download buttons (with full `About` metadata: target, holdout scheme, seed, lag, scope) for the backtest benchmark results.

**Tests.** Unit test for the backtest comparison chart builder in `tests/test_plotting.py` and `AppTest` coverage in `tests/test_home_page.py`.

---

## Phase 4: Verification, Documentation, and Release Wrap-Up

1. **Test suite & linting:**
   - Run `pytest -v` and confirm all pre-existing 341 tests plus all new unit and `AppTest` integration tests pass with zero failures and zero Streamlit deprecation warnings.
   - Run `ruff check .` and confirm zero issues.
2. **Documentation & screenshots:**
   - Bump version in `pyproject.toml` (e.g. `0.9.0`), add a clear entry in `CHANGELOG.md`, and update `README.md` and `docs/architecture.md` to reflect the new UI/UX architecture (`app/components.py`, `.streamlit/config.toml`), deduplicated leaderboard, end-to-end lag support, transform robustness panel, country-name display, and deep linking.
   - If Playwright is available in the environment, regenerate the illustrative dashboard screenshots in `docs/figures/` via `docs/tools/capture_screenshots.py` (using `scripts/make_demo_data.py`) and visually inspect them to verify there are no truncated labels, overlapping axes, or broken layouts.
3. **Commit** the release wrap-up cleanly.

---

## Final Report Format

When all phases are complete, report back with:

1. A phase-by-phase table of every item (`1.1` through `4.3`) marked `done`, `partly done`, or `skipped`, with a one-line summary of what changed (or why anything was deferred).
2. Test counts before (`341`) and after, plus `ruff check .` status.
3. Any assumption from this brief that differed from what you verified in the code, and how you resolved it.
4. Any manual follow-up for the maintainer (e.g. regenerating `docs/FAOSTAT_Correlation_Explorer_User_Guide.docx` / `.pptx` with `docs/tools/` if desired).
