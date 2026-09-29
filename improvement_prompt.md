# Implementation brief: FAOSTAT Correlation Explorer v0.2 to v0.4

This brief is for an AI coding agent working in this repository. It turns the September 2026 review into a sequence of concrete changes, followed by two documentation deliverables: a Word user guide and a PowerPoint presentation for FAO staff.

Read the whole brief before you start. Work phase by phase, and finish each phase (code, tests, docs, commit) before starting the next.

---

## 0. Context and ground rules

### 0.1 What the project is

A locally run Python tool that computes pooled country-year correlations between FAOSTAT variables, within and across domains, and serves a Streamlit dashboard. Its main users are FAO statisticians looking for predictor variables for imputation, and analysts exploring the structure of FAOSTAT.

- A variable is `(domain_code, element_code, item_code)`. Observations are indexed by `(area_code, year)`.
- Pipeline: fetch (API or bulk) → parquet cache → filters (aggregates, coverage) → wide matrix → transform → (rank for Spearman) → global standardisation → masked pairwise-complete Pearson → DuckDB top-K store, or live one-vs-all in the explorer.
- Read these first: `README.md`, `docs/architecture.md`, `src/faostat_corr/engine/correlate.py`, `src/faostat_corr/transform/transforms.py`, `src/faostat_corr/app/rebuild.py`, `src/faostat_corr/storage/correlation_store.py`, `src/faostat_corr/cli.py`, and `src/faostat_corr/app/Home.py`.

### 0.2 Ground rules

1. **Verify before you change.** Each item below states a finding from a code review. Confirm it in the code first. If a finding turns out to be wrong or already addressed, record that in your phase summary and move on.
2. **Keep the existing design.** Match the surrounding code: docstring density, naming, type hints, `from __future__ import annotations`, pure functions in `transform/` and `engine/`, Streamlit only in `app/`. Keep new logic in testable functions outside page scripts.
3. **Keep every transform and filter per-variable.** `rebuild_pair_series` in `app/rebuild.py` relies on each transform depending only on one variable's own series, so a two-variable rebuild reproduces a stored row exactly. Every new transform, filter, and option must preserve that property, and `tests/test_scatter_provenance.py` must keep passing, extended to the new options.
4. **Anything that changes a coefficient goes into the config hash** (`compute_config_hash` in `storage/correlation_store.py`) and into the stored provenance columns. Add new store columns with the existing `ALTER TABLE ... ADD COLUMN IF NOT EXISTS` pattern so old stores still open.
5. **Tests stay offline.** No test may call the network. Use small synthetic frames, as the existing tests do. Run `pytest` at the end of every phase; all tests must pass before you commit.
6. **Do not invent numbers.** Any figure quoted in the README, user guide, or presentation must come from a run you actually performed, and you must record where it came from (see §5.1). Where you cannot obtain real data, label the output as illustrative.
7. **Credentials.** Never print, log, or commit credentials or tokens. `.env` stays gitignored.
8. **Ask only when blocked.** If an assumption in this brief fails in a way that changes the design (for example, the API path returns no flag column at all), stop that item, explain what you found, and propose an alternative.
9. **Writing style for all prose** (README, docstrings, user guide, slides): UK English, Oxford comma, plain and direct sentences. Avoid "This isn't X, it's Y" constructions and comparative negation; state what a thing is or does.
10. **Git.** Work on the branch you are told to use. Commit at the end of each phase with a clear message listing the items completed. Do not push to `main`.

### 0.3 Baseline

Before any change: install with `pip install -e ".[dev]"`, run `pytest -q`, and note the number of passing tests. Report it in your first summary.

---

## Phase 1: Result quality (release 0.2.0)

These items change the numbers, so they ship together, and every existing store must be rebuilt afterwards.

### 1.1 Keep and use observation flags (A1)

**Finding.** `RAW_COLUMNS` in `access/fetcher.py` omits `Flag`, so flags are discarded on both the API and bulk paths, although the bulk file carries a `Flag` column (see the `_fetch_domain_bulk` docstring). Correlations therefore mix official, estimated, and imputed values. Where FAO has estimated one series from another (for example production from area harvested and a yield assumption), part of the correlation reflects that estimation rule.

**Changes.**
- Add `Flag` to `RAW_COLUMNS`. Check what the API path (`_fetch_one` / `_fetch_domain_by_item`) actually returns for the flag (column name, empty-string versus null for official values) and normalise both paths to one representation: a string column, with blanks as `""`.
- Build the flag classification from FAOSTAT's own flag definitions, which ship as a `Flags` lookup file inside each bulk zip. Do not hard-code a list from memory. Create `src/faostat_corr/transform/flags.py` with:
  - a mapping from flag code to one of three classes: `official`, `estimated_or_imputed`, `other`. At minimum `A` (and a blank flag, used in older data) map to `official`, and `E` and `I` map to `estimated_or_imputed`. Decide the remaining codes from the lookup file's descriptions and document each choice in a comment.
  - `FLAG_FILTERS = ("all", "exclude_estimated", "official_only")`, with `"all"` as the default for backward compatibility.
  - `filter_by_flag(raw, flag_filter) -> pd.DataFrame`, which drops rows (cells) outside the chosen classes. This is per-cell, so it keeps the per-variable property.
- Apply the flag filter in the same place in all three pipelines (`cli.correlate`, `app/rebuild.py` both functions, and `Home.py`), after aggregate exclusion and before the coverage filter. Filtering before the transform means `growth`, `diff`, and `logdiff` only use year pairs where both years pass the filter; state this in the docstring.
- Old caches without a `Flag` column: `"all"` keeps working; any other setting raises a clear error telling the user to rebuild the cache with `faostat-corr build`.
- CLI: `--flag-filter {all,exclude_estimated,official_only}` on `correlate`. App: a sidebar select on every page.
- Add `flag_filter` to the config hash and as a store column.
- **Diagnostic.** For the explorer's one-vs-all results, report `official_share`: the share of each pair's overlap cells where both values are official. Compute it with an official-mask matrix `O` (1 where the raw cell is official) using the same masked product as `n`: `(O_a)ᵀ · O_b / n`. Add it to the top-K store as well if the cost per block stays reasonable (one extra matrix product per block); otherwise leave it explorer-only and say so.

**Tests.** Flag normalisation on both fetch paths (with mocked responses and a synthetic bulk zip, following `tests/test_fetcher.py`); `filter_by_flag` for each setting; a pair whose correlation is driven entirely by estimated cells drops below `min_overlap` under `official_only`; the provenance test passes with each flag setting.

### 1.2 Log-difference transform and winsorisation (A2)

**Finding.** `growth` computes `(x_t − x_{t−1}) / x_{t−1}`, which produces extreme values at small bases. After global standardisation one such cell can dominate a column's variance and drive coefficients.

**Changes.**
- Add a `logdiff` transform: `ln(x_t) − ln(x_{t−1})`, NaN when either value is ≤ 0 or missing. Reuse `_previous_year_values`.
- Add optional winsorisation, `winsorize_columns(matrix, limit)`, which clips each column at its own `limit` and `1 − limit` quantiles, computed over that column's non-missing values. `limit = 0` disables it. Apply it after the transform and before the rank step, in all three pipelines.
- Defaults: change the default transform in the CLI and on every app page from `growth` to `logdiff`, and set the default winsorisation limit to `0.01`. Keep `growth` available.
- CLI `--winsorize FLOAT`; app sidebar number input; config hash and store column `winsorize`.
- Update the transform table in `README.md` and `docs/architecture.md` §3.1.

**Tests.** `logdiff` matches a hand computation, including non-positive values and gaps in years; winsorisation clips only the tails and preserves NaNs; one extreme outlier changes Pearson `r` substantially without winsorisation and only slightly with it; provenance test covers `logdiff` with winsorisation on.

### 1.3 Within transform on logs, exact for unbalanced panels (A3)

**Finding.** `_within` demeans levels once by area and once by year. On levels, residual variance scales with country size, so a few large producers dominate. The single-pass formula is exact only for balanced panels, and FAOSTAT panels are unbalanced.

**Changes.**
- Replace the single pass with alternating projections per column: subtract area means, then year means, repeat until the largest absolute change is below `1e-6` times the column's standard deviation, or 50 iterations. Keep NaNs where the input is missing. Vectorise across columns with pandas `groupby(...).transform("mean")`, as the current code does.
- Add a `within_log` transform: natural log (non-positive values become NaN), then the same two-way demeaning.
- Keep `within` as the name for the levels version so existing stores remain interpretable, and note in the docs that `within_log` is usually the better choice.

**Tests.** On a balanced synthetic panel the new result equals the old one-pass formula; on an unbalanced panel the result has area means and year means both within tolerance of zero; `within_log` equals `within` applied to `log(x)`.

### 1.4 Tag definitional and duplicate relationships (A4)

**Finding.** Many of the strongest pairs are linked by construction: yield is production divided by area; the same item appears in several domains; value of production is quantity times price; production indices are built from QCL quantities. These fill the leaderboard's top-K slots with uninformative pairs.

**Changes.**
- Create `src/faostat_corr/engine/relationships.py` with a rules table and `classify_pair(var_a, var_b, registry) -> str` returning one of `identity`, `same_item`, `derived_domain`, or `none`.
  - `identity`: same domain and same item, with both elements in a known identity group, for example {area harvested, production, yield} for crops and {producing or slaughtered animals, production, yield or carcass weight} for livestock. Take the element codes from the cached data (`Element Code` and `Element` columns), and list them in the rules table with their labels.
  - `same_item`: same item code in two different domains that share an item classification. Check which domains share item codes before writing the rule; do not assume that QCL and FBS codes match.
  - `derived_domain`: pairs between a derived domain and its source for the same item (for example QV or QI with QCL). Keep the list of derived-source domain pairs in the rules table.
- Top-K build: add `--mechanical {exclude,tag}` to `correlate`, default `exclude`. With `exclude`, set `r` to NaN for classified pairs before top-K ranking inside `build_topk_blocks` (pass a boolean mask for the block), so the freed slots go to informative pairs. With `tag`, keep them and store the class. Store column `relationship`; config hash includes the setting.
- App: a "Hide pairs related by definition" checkbox, on by default, in the explorer and leaderboard, plus the relationship class shown as a column.

**Tests.** Each rule on synthetic registries; `exclude` removes classified pairs from top-K and backfills with the next-best pairs; `tag` keeps them and stores the class.

### 1.5 Record data vintage in the store (C)

**Finding.** `compute_config_hash` does not include the data vintage, so after `refresh` the store serves results computed from older data until someone passes `--force`.

**Changes.**
- New store columns: `data_vintage` (JSON string mapping each domain to its manifest `pulled_at`), `package_version`, and `built_at`.
- In `cli.correlate`, when `has_config` is true but the stored `data_vintage` differs from the current manifest, log that the stored build is stale, clear it, and rebuild. `--force` still forces a rebuild.
- App: on the leaderboard, show the chosen configuration's vintage and warn when it is older than the current cache.
- Read `package_version` from `importlib.metadata.version("faostat-corr-explorer")`.

**Tests.** A changed manifest triggers a rebuild; an unchanged one skips; old stores without the new columns still open and list configurations.

### 1.6 Numerical precision in the correlation algebra (C)

**Finding.** `masked_pearson_cross` forms `n·Sxy − Sx·Sy` and the variance terms in float32, with `n` up to about 13,000. When a pair's shared subset has a mean far from the column's global mean (common after outliers), cancellation loses precision.

**Changes.** Compute the six products and the numerator and denominator in float64; return `r` as float32 and `n` as before. Memory rises only for the block being processed (`block_size × n_vars`). Update the docstrings in `correlate.py`, `standardize.py`, and `topk.py` that argue float32 is sufficient.

**Tests.** A constructed pair whose overlap subset sits far from the global mean matches `np.corrcoef` on the subset to 1e-6, where float32 accumulation would miss.

### 1.7 Spearman on partial overlaps (C)

**Finding.** Ranks are computed over each whole column and then correlated over the shared subset, which approximates Spearman when overlaps are partial.

**Changes.** Keep the fast approximation for the top-K build and the explorer ranking, and document it in the README and in `rank_transform`'s docstring. In the explorer's detail panel for the selected pair, compute exact Spearman on the overlap with `scipy.stats.spearmanr` or a small pandas implementation (avoid adding SciPy unless it is already present; if you add it, confirm it ships Windows wheels), and show both values.

### 1.8 Phase 1 wrap-up

Bump the version to `0.2.0` in `pyproject.toml`, `src/faostat_corr/__init__.py` if it carries one, and the README. Create `CHANGELOG.md` with a 0.2.0 entry that states clearly that coefficients change and stores must be rebuilt. Update `README.md` and `docs/architecture.md`. Commit.

---

## Phase 2: Imputation support (release 0.3.0)

### 2.1 Multi-domain explorer (B2)

**Finding.** `Home.py` hardcodes `DOMAIN = "QCL"`, so the correlate-against-one view covers a single domain. The leaderboard and heatmap already list cached domains, and `load_raw_multi` exists. The explorer also lacks the scatter and country time-series overlay specified in `docs/architecture.md` §8, and it recomputes the transform and standardisation on every widget change.

**Changes.**
- Sidebar multiselect of cached domains (`list_cached_domains`), defaulting to QCL when present.
- Labels include the domain code, for example `[QCL] Production – Wheat (t)`. Add filters above the target picker for domain, element, and a free-text item search, so the picker lists a manageable subset.
- Move the load → filter → transform → winsorise → rank → standardise sequence into a function in `app/rebuild.py` (reuse `rebuild_transformed_matrix`, extended) and cache it with `st.cache_resource` keyed on the full configuration, so switching targets is fast. Watch memory: a multi-domain matrix can reach hundreds of megabytes, so show the matrix size in the caption.
- Detail panel for a selected correlate: the scatter (reuse `app/plotting.py`), and a country selector with a time-series overlay of the target and predictor in raw levels, each indexed to its first shared year or on twin axes.

### 2.2 Overlap diagnostics and uncertainty (A5)

**Changes.** For the explorer's one-vs-all results add:
- `n_areas` and `n_years`: distinct countries and years in each pair's overlap, plus `year_min` and `year_max`. Compute with an area indicator matrix `G` (areas × observations, 1 where the observation belongs to the area): form the overlap mask `P = m_target ⊙ M` (observations × variables), sum it by area as `G · P` (areas × variables), and count the non-zero entries in each column to get `n_areas`. Do the same with a year indicator matrix for `n_years`.
- A 95% confidence interval for `r` using the Fisher z-transform with `n_eff = n_areas` (conservative, since cells are clustered by country), shown only when `n_eff > 3`.
- A Benjamini–Hochberg flag at 5% across the candidates in the ranked list, using p-values from the same `n_eff`. Label it clearly as a screening aid.
- On the leaderboard, show `n` as now, and add the same CI when the store carries `n_areas` (store it from the top-K build if the per-block cost is acceptable; otherwise leave it explorer-only).

**Tests.** `n_areas` and `n_years` on a synthetic panel; the CI matches a hand computation; BH flags on a known p-value vector.

### 2.3 Gap-coverage score (B1)

**Finding.** The README says a predictor must be well populated where the target is missing, but nothing measures it.

**Changes.** For each candidate in the explorer, compute on raw presence (before transforms, since an imputer needs the predictor's level):
- `target_missing_n`: cells in the analysis grid where the target is missing, restricted to countries where the target has at least one observation and to years from the target's first year to the grid's last year.
- `gap_fill_n`: of those, cells where the candidate is present; `gap_fill_share = gap_fill_n / target_missing_n`.
- `gap_fill_recent_share`: the same share over the most recent five years of the grid.
- `imputation_score = |r| × gap_fill_share`, documented as a heuristic ranking aid.

Show these columns, allow sorting by any of them, and include them in exports.

**Tests.** Hand-checkable synthetic grid with known gaps.

### 2.4 Reproducible exports (B6)

**Finding.** The explorer export keeps `label`, `r`, and `n`, and drops `variable_id`.

**Changes.** On every page, exports carry domain, element, and item codes and labels, the unit, all diagnostic columns, the full configuration (transform, method, winsorisation, flag filter, mechanical setting, aggregates, coverage, min_overlap, scope), the data vintage per domain, the package version, and a generation timestamp. The Excel export gets a second sheet, `About`, listing the configuration and a short note on reading the columns. Extend `app/export.py` and `tests/test_export.py`.

### 2.5 Phase 2 wrap-up

Version `0.3.0`, CHANGELOG entry, README and architecture updates, commit.

---

## Phase 3: Workflow features (release 0.4.0)

### 3.1 Out-of-sample backtest (B3)

Create `src/faostat_corr/engine/backtest.py` and an explorer section "Test as a predictor" for the target and up to five selected candidates.

- Holdout schemes: random 10% of the target's observed cells (fixed seed), and the last three observed years for each country.
- Models, fitted on training cells only:
  - ratio model: `target_it = k_i × predictor_it`, with `k_i` the median training ratio for country `i`, falling back to the global median ratio when a country has fewer than three training points;
  - log-linear model: per-country regression of `ln target` on `ln predictor`, with the same fallback to a pooled fit.
- Baselines: carry the last observed value forward; linear interpolation between neighbouring observed years (random holdout only); per-country linear trend (last-years holdout).
- Metrics per model and baseline: MAE, median absolute percentage error, and coverage (the share of holdout cells the method could predict).
- State in the UI that this is a simple benchmark and differs from the imputation methods used in FAO's production systems.

**Tests.** A predictor that is an exact multiple of the target per country gives near-zero error; a random predictor does worse than carry-forward on a smooth target; results are deterministic under the seed.

### 3.2 Region, country-group, and year scoping (B4)

- Find the authoritative source for FAOSTAT area-group membership: first check whether the API's definitions endpoints or the bulk zips' area files carry group membership; use that when available. Also support a custom list of area codes from an uploaded CSV.
- Add `year_from` and `year_to`.
- Apply scope as a row filter in all pipelines (per-cell, so the per-variable property holds; note that `logdiff`, `growth`, and `diff` lose the first year of the window).
- CLI flags `--area-group`, `--areas-file`, `--year-from`, `--year-to`; app sidebar controls; config hash and store columns.

### 3.3 Residual-based validation (B5)

For the selected pair, fit a robust line on the transformed values (per country where a country has at least eight shared points, pooled otherwise), compute residuals standardised by the median absolute deviation, and list the 25 country-years with the largest absolute standardised residuals, with raw values and flags. Highlight them on the scatter and offer them as an export named for data review.

### 3.4 Per-country correlation spread (A6)

For the target and the top 50 candidates, compute the correlation within each country that has at least eight shared years, and report the median, interquartile range, share of countries with the same sign as the pooled `r`, and number of countries used. Show it as columns in the explorer and as a small distribution chart in the detail panel.

### 3.5 Lagged predictors (A7)

Add a lag selector (0 to 3 years) in the explorer. Lag the candidate side only: the candidate's value at `(area, year − lag)` is aligned with the target at `(area, year)`. Generalise `_previous_year_values` to take a lag. Keep lags out of the top-K build.

### 3.6 Store export and R access (B7)

Add `faostat-corr export-store --out PATH [--config-hash HASH]`, writing parquet. Add `docs/r_example.R`, a short script reading that parquet with the `arrow` package and listing the top correlates of one variable.

### 3.7 Phase 3 wrap-up

Version `0.4.0`, CHANGELOG, README and architecture updates, commit.

---

## Phase 4: Engineering

1. **Continuous integration.** Add `.github/workflows/tests.yml`: Ubuntu and Windows, Python 3.11 and 3.12, `pip install -e ".[dev]"`, `ruff check`, and `pytest`. Add `ruff` to the `dev` extra with a conservative configuration in `pyproject.toml` (for example rule sets `E`, `F`, `I`, line length matching the existing code). Fix what it reports; do not reformat the whole codebase for style alone.
2. **Repository tidy-up.** Move `diagnose_qcl_fetch.py`, `diagnose_qcl_fetch_2.py`, `diagnose_qcl_fetch_3.py`, `scratch.py`, and `verify_milestone*.py` into `scripts/`, or delete the ones that no longer serve a purpose (say which in your summary). Keep `verify_all.py` working and update every reference in the README.
3. **Operational documentation.** Add a README section on running a shared team instance: building the cache once with `--source bulk`, scheduling `refresh` and `correlate` after FAOSTAT releases (Windows Task Scheduler and cron examples), and running Streamlit on an internal host.
4. Commit.

---

## Phase 5: Documentation deliverables

Produce both files after the code is complete, so they describe the finished tool. Keep the scripts that generate them in `docs/tools/` so they can be regenerated after future changes, and add `python-docx` and `python-pptx` as a `docs` optional dependency. If document skills for Word and PowerPoint files are available in your environment, load and follow them.

### 5.1 Screenshots and figures

- Try to obtain real data with `faostat-corr build --domain QCL --source bulk` (no credentials needed), then build a store with the new defaults.
- Launch the dashboard headless (`streamlit run src/faostat_corr/app/Home.py --server.headless true`) and capture screenshots of each page with Playwright. Save them in `docs/figures/`.
- If network access or the bulk download is unavailable, create `scripts/make_demo_data.py` to generate a small synthetic cache, capture screenshots from that, and mark every such image and figure caption "Illustrative data".
- Record the source of every number you quote (command, configuration hash, data vintage) in `docs/figures/SOURCES.md`.

### 5.2 User guide (`docs/FAOSTAT_Correlation_Explorer_User_Guide.docx`)

Audience: FAO statisticians and analysts, comfortable with statistics, new to this tool. Target length 20 to 30 pages. Use real Word heading styles (so a table of contents works), a table of contents, numbered sections, captions on figures and tables, and page numbers.

1. **About this guide**: purpose, audience, version, data vintage.
2. **What the tool does**: the three pages, the imputation and validation questions it helps answer, and what it does not do (it screens candidates; final imputation methods are chosen and validated separately).
3. **Installation and set-up**: Windows first, then macOS and Linux; credentials; the bulk option that needs none.
4. **Building data**: `build`, `refresh`, `correlate`, and `export-store`, with every option in a table and the recommended configurations.
5. **Using the dashboard**: a walk-through of each page with screenshots, every control explained, and how to export.
6. **Methodology**:
   - the pooled country-year panel and pairwise-complete correlation;
   - each transform, with its formula, what it removes, and when to use it;
   - winsorisation;
   - observation flags and the flag filter, and why imputed cells create circular correlations;
   - aggregate exclusion and coverage thresholds;
   - standardisation and the masked matrix algebra, at a level a statistician can check;
   - Pearson and Spearman, including the partial-overlap approximation;
   - relationships by definition and how they are handled;
   - uncertainty: effective sample size, confidence intervals, and false discovery rate;
   - gap coverage and the imputation score;
   - the backtest design, models, baselines, and metrics;
   - per-country spread, lagged predictors, and residual-based validation.
7. **Interpreting results**: a checklist for judging a candidate predictor, and worked examples with real outputs (or clearly labelled illustrative ones).
8. **Use cases**: step-by-step workflows for
   - choosing a predictor for a gap in a crop production series;
   - nowcasting the latest year with a lagged predictor;
   - checking a new data submission for outliers before dissemination;
   - exploring cross-domain structure (for example trade against production);
   - documenting a predictor choice in a methodological note using the export.
9. **Limitations and good practice.**
10. **Troubleshooting**: common errors and fixes, including the single-writer DuckDB note and Windows path issues.
11. **Glossary**, and **references** (FAOSTAT flag definitions and domain documentation, cited by title and URL).

### 5.3 Presentation (`docs/FAOSTAT_Correlation_Explorer_Presentation.pptx`)

Audience: FAO staff working on FAOSTAT data-point imputation and data analysis. Length: 18 to 22 slides at 16:9, for a talk of about 30 minutes including a live demo. Every slide gets speaker notes the presenter can speak from.

Design: a clean, neutral palette with one accent colour, large readable type (body text at least 18 pt), one idea per slide, and diagrams in place of text where the point is a process. Do not use the FAO logo, emblem, or official templates; leave a note on the title slide that the presenter can apply the approved corporate template. Put the presenter's name as a placeholder.

Suggested structure:

1. Title slide (title, subtitle, presenter placeholder, date).
2. The problem: gaps in FAOSTAT series and the need for defensible predictors.
3. What the Explorer does, in one diagram.
4. Data model: variables, country-year panel, pooled correlation.
5. Why the transform matters: the wheat example as a chart across transforms, using real figures from §5.1.
6. Transforms at a glance: a table of what each removes and when to use it.
7. Observation flags: why imputed cells make correlations circular, and the flag filter.
8. Relationships by definition: yield, cross-domain duplicates, and derived domains.
9. Reading a coefficient: `n`, countries and years, confidence interval, per-country spread.
10. From correlation to imputation: gap coverage and the imputation score.
11. Backtesting a candidate against simple baselines.
12. Data validation: residual-based outlier review.
13. Use case 1: predictor for a missing production series.
14. Use case 2: nowcasting the latest year.
15. Use case 3: reviewing a data submission.
16. Demo, page 1: explorer (screenshot, with callouts).
17. Demo, page 2: detail panel and backtest (screenshot).
18. Demo, page 3: leaderboard and export (screenshot).
19. Limitations and good practice.
20. Getting started: installation, shared instance, where the user guide lives.
21. Questions.

Also add a **live demo script** as an appendix slide or in the speaker notes of slides 16 to 18: a numbered five-minute click path with the exact target variable, settings, and what to point out at each step, plus a fallback line for each step if the live app is unavailable (switch to the screenshot).

### 5.4 Checks before you finish

- Open both files with `python-docx` and `python-pptx` and confirm they load; count slides and confirm each has speaker notes.
- Render the presentation to images (LibreOffice headless, if available) and inspect every slide for overflowing text, overlapping shapes, and unreadable contrast. Fix and re-render once.
- Confirm every number in the guide and deck appears in `docs/figures/SOURCES.md`.
- Link both documents from the README.
- Commit.

---

## Final report

When all phases are done, reply with:

1. A table of every item (1.1 to 5.3): done, partly done, or skipped, with one line on each and the reason for anything not fully done.
2. Test counts before and after.
3. Any review finding that proved wrong, and what you found.
4. Anything the maintainer must do by hand (for example, rebuild stores, apply the corporate slide template, check flag classifications with the FAOSTAT team).
