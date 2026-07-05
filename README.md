# faostat-corr-explorer

A tool that ingests FAOSTAT data and computes correlations between variables,
to help identify candidate predictor variables for imputation and modelling.

See [`docs/architecture.md`](docs/architecture.md) for the full design and
[`docs/build-prompt.md`](docs/build-prompt.md) for the milestone plan.

**Status: Milestone 5 ("Polish") - all five milestones complete.** The full
phased-delivery plan from architecture.md §11 is done: auth + fetch to a
parquet cache, the wide `(area, year) x variable` matrix, all six transforms,
masked-matrix-algebra Pearson/Spearman, blocked top-K, a DuckDB correlation
store, multi-domain scope, the Leaderboard, config-hash caching, bulk-download
fallback, incremental refresh, offline mode, the within-domain heatmap, and
CSV/Excel exports.

## Milestone 5 ("Polish")

- **Within-domain heatmap** (`app/pages/2_Heatmap.py`): a correlation
  heatmap for one chosen domain. A single FAOSTAT domain can hold thousands
  of variables - far more than a heatmap can show legibly or afford to hold
  in memory as a full matrix - so the page narrows the variable set *before*
  computing or rendering anything: pick a domain, transform, and method (the
  same controls as elsewhere in the app), optionally narrow to a single
  element (e.g. "Production" or "Area harvested", which narrows to the items
  within it), then a hard cap (`DEFAULT_HEATMAP_VARIABLE_CAP = 40` in
  `app/plotting.py`) bounds what's actually rendered, keeping the
  best-covered variables when there are more candidates than that. 40 was
  chosen because legibility - not memory - is the binding constraint: a
  40x40 grid is already close to the limit of what's readable with labelled
  axes, while its 1,600 cells are trivial to compute or hold in memory even
  for this domain's largest matrices. The heatmap applies the identical
  aggregate-exclusion and coverage filtering the rest of the app uses (via
  `app/rebuild.py`'s `rebuild_transformed_matrix`, the same helper the
  Leaderboard scatter reuses) and computes live from the cache via
  `engine.correlate.masked_pearson` on the capped submatrix, rather than
  depending on a prior `faostat-corr correlate` build - the correlation
  store only ever persists each variable's top-K correlates (architecture.md
  §4.1), which is not guaranteed to include every pair in an arbitrary
  capped subset. The active domain/transform/method/aggregate/coverage/
  element/cap settings are stated in a caption above the chart, and every
  cell's `n` is visible on hover and in a companion sortable table below the
  chart (one row per unordered pair) - a strong `r` on a thin `n` is exactly
  as misleading here as on the Leaderboard.
- **CSV and Excel export** (`app/export.py`): a "Download CSV" / "Download
  Excel" button pair on both the Leaderboard and the correlate-against-one
  (Home) ranked list, exporting exactly the rows currently in view under the
  active filters. Filenames are UTC-timestamped
  (`leaderboard_20260705T153000Z.csv`) so successive exports never collide.
  Every export carries the provenance columns needed to make it
  self-describing on its own - `transform`, `method`,
  `exclude_aggregates`, `min_variable_coverage`, and `n` alongside `r` -
  rather than being a bare list of coefficients: the Leaderboard's rows
  already carry these per-row (a single leaderboard view can span several
  build configurations at once if unfiltered), and the correlate-against-one
  list, which is computed live rather than read from per-row storage, has
  the page's active configuration attached to every exported row instead.
  Excel export uses `openpyxl` (added as a pinned dependency) via
  `DataFrame.to_excel` - pure Python, so it needs no C++ build toolchain on
  Windows, matching the rest of the pinned dependency set
  (architecture.md §7).
- **Config-hash caching audit**: `compute_config_hash`
  (`storage/correlation_store.py`, introduced in Milestone 3) already hashed
  `exclude_aggregates` and `min_variable_coverage` alongside
  `domains`/`transform`/`method`/`min_overlap`/`top_k` - this was verified
  against the provenance fields the Milestone 3-4 scatter fix added, rather
  than assumed. What was missing was a regression test proving it: two
  builds differing *only* in `exclude_aggregates`, or *only* in
  `min_variable_coverage`, now have a test
  (`test_compute_config_hash_distinguishes_aggregate_and_coverage_settings`
  in `tests/test_correlation_store.py`) confirming they produce distinct
  `config_hash` values and therefore never collide on the same cached build.
- **The `access/auth.py` base-URL fix belongs to the whole project, not just
  Milestone 4.** It was discovered *during* Milestone 4's live verification,
  but the bug it fixed - `faostat.set_requests_args()` appending to its
  module-level base URL instead of setting it, so any second
  (re-)authentication in the same process silently corrupted every
  subsequent request into a 404 - has been present since `AuthManager` was
  introduced in Milestone 1, and would have silently broken every 401-driven
  re-authentication from that point on, not only during Milestone 4's
  resilience work. It's recorded here, at the project level, for that
  reason.
- **README and verification pass** (this document): brought up to date for
  the complete application; see "Run procedure" below for the venv-executable
  command form, and "Verification" for how the five milestone scripts
  combine with the new `verify_all.py`.

## Milestone 4 ("Resilience")

- **Bulk-download fallback** (`access/fetcher.py`): a whole-domain pull via
  FAOSTAT's public bulk-download zip, used when the item-chunked API path is
  failing. The bulk mechanism was confirmed live rather than guessed (see
  the `BULK_INDEX_URL` comment in `fetcher.py`): FAOSTAT publishes an
  *unauthenticated* JSON index at a static URL, mapping each domain code to
  its zip's exact download URL - filenames are descriptive
  (`Production_Crops_Livestock_E_All_Data_(Normalized).zip` for QCL), not a
  fixed `{domain_code}_...` pattern, so the index has to be consulted rather
  than assumed. The bulk CSV (also confirmed live) normalises cleanly to the
  same schema the API path produces; it does not carry the item-chunked
  path's List-aggregator-code duplication risk, but the duplicate-row check
  runs on it regardless.
- **Narrowed, confirmed failure handling**: rather than a broad catch-all,
  a genuinely empty item (e.g. QCL item 1022) was confirmed live to raise no
  exception at all from the `faostat` package - it's only `_fetch_one`'s own
  `df.empty` check that raises, and that `ValueError` is now the precise
  "skip, don't count towards fallback" signal. Everything else
  (`requests.exceptions.RequestException`, the builtin `TimeoutError` for
  Cloudflare's 524) is transient and counts towards a configurable
  fallback-trigger threshold.
- **Explicit `--source` control** (`auto`/`api`/`bulk`) on `build`/`refresh`,
  alongside the automatic auto-mode fallback.
- **Incremental refresh** (`faostat-corr refresh`): re-pulls only domains
  whose cache manifest entry is older than a configurable threshold.
- **Offline mode**: if both the API and bulk fail for a domain, the build
  logs it clearly and leaves that domain's existing cache untouched rather
  than crashing the whole (possibly multi-domain) build. The Streamlit app
  displays the active domain's manifest freshness (last refreshed, source),
  with a visible warning once it's past a staleness threshold.

## Leaderboard scatter consistency fix

(Closed at the end of Milestone 3/4's live verification, ahead of Milestone
5.) Selecting a leaderboard row rebuilds its scatter under the *exact*
configuration that produced the stored `r`/`n`, not the page's current
widget state.

- The correlations table gained two provenance columns, `exclude_aggregates`
  and `min_variable_coverage`, alongside the existing `transform`/`method`
  (`storage/correlation_store.py`). `open_store()` adds them to an existing
  database via `ALTER TABLE ... ADD COLUMN IF NOT EXISTS`, so upgrading in
  place doesn't lose old rows - but those rows get `NULL` for both new
  columns, deliberately not backfilled with a guess. **Rebuild with
  `faostat-corr correlate --force` for every config you rely on** to get
  real values; the Leaderboard warns and declines to plot a row that still
  has `NULL` provenance rather than guessing.
- The scatter is rebuilt from each row's own stored settings
  (`app/rebuild.py`), then `r`/`n` are recomputed directly from the plotted
  points and compared to the stored values (`app/plotting.recompute_r_n`);
  a mismatch is shown as an error and nothing is plotted, rather than
  silently showing a mismatched chart.
- Audited Home.py and the Leaderboard page for Streamlit session-state key
  collisions (a common source of exactly this kind of cross-page bleed for
  same-labelled widgets like "Transform"/"Method"/`min_overlap`): confirmed,
  via `streamlit.testing.v1.AppTest` page-navigation round trips, that none
  exists in this app - un-keyed widgets on different pages don't share
  state. A regression test (`tests/test_session_state.py`) locks this in.

## Milestones 1-3

- **Standardisation ahead of correlation**: every column is z-scored (its own
  global mean subtracted, divided by its own global standard deviation)
  before either correlation path runs. Pearson `r` is invariant to this
  per-column affine transform, so results are unchanged, but it replaces the
  float64 upcast `correlate_one_vs_all` previously needed to avoid a float32
  overflow on raw FAOSTAT levels (1e8-1e9): standardised values stay close to
  order one in float32, so the fix is `O(n_vars)` and shared by both
  `masked_pearson` and `correlate_one_vs_all`, rather than a blanket float64
  upcast that would double memory across the blocked top-K builder's
  `O(n_vars^2)` result. Zero-variance (or all-missing) columns are dropped
  and logged before standardising rather than left to silently divide into
  NaN/inf. A related latent bug is fixed alongside this: the correlation
  algebra now also masks out pairs whose *shared* observations happen to be
  degenerate (zero variance in just that pairwise overlap, even though
  neither column is globally constant) instead of leaving them to produce
  `inf`/`-inf`, and clips the final result to `[-1, 1]` to absorb any
  remaining floating-point overshoot.
- **Blocked top-K builder** (`engine/topk.py`): processes the variable set in
  column blocks, correlates each block against the full variable set via the
  same masked matrix algebra, keeps only the top-K correlates (by `|r|`) per
  source variable, and yields one block's rows at a time so a caller can
  persist and discard them immediately - memory stays bounded by
  `block_size x n_vars`, not `n_vars^2`.
- **DuckDB correlation store** (`storage/correlation_store.py`): schema
  `var_a, var_b, r, n, method, transform, domain_a, domain_b` (plus
  `config_hash` and the `exclude_aggregates`/`min_variable_coverage`
  provenance columns added by the scatter consistency fix above).
  `correlates_of` and `leaderboard` query it, filtered by
  domain/transform/method/`min_overlap`, sorted by `r` or `|r|`.
- **Multi-domain scope**: `faostat-corr build` accepts `--domain` more than
  once to fetch and cache several domains; the wide-matrix builder already
  aligns multiple domains' columns on the union of their `(area, year)`
  index (`variable_id` already carries `domain_code`, so this needed no
  engine changes - just concatenating the domains' cached raw data upstream).
- **Leaderboard page** (Streamlit): a sortable, filterable table over the
  DuckDB store (source/target domain, transform, method, `min_overlap`);
  selecting a row shows a scatter of the two transformed series.
- **Configuration-hash caching**: `faostat-corr correlate` hashes
  `(scope, transform, method, thresholds)`; re-running the same
  configuration reads the existing DuckDB rows instead of recomputing, and
  `--force` clears and rebuilds them (e.g. after a domain refresh).

## Setup

1. Install [Python 3.11+](https://www.python.org/downloads/).
2. Create the virtual environment:
   ```powershell
   python -m venv .venv
   ```
3. Install the project in editable mode, calling `pip.exe` directly from the
   venv rather than relying on activation:
   ```powershell
   .venv\Scripts\pip.exe install -e ".[dev]"
   ```
   The commands below all use this same `.venv\Scripts\<tool>.exe` form
   throughout - not because activation (`.venv\Scripts\Activate.ps1`) doesn't
   work, but because a fresh machine has repeatedly tripped on the bare
   `python`/`pip`/`pytest`/`streamlit` form when activation was skipped,
   forgotten in a new terminal tab, or blocked by execution policy. Calling
   the venv's own executable directly sidesteps all of that; activating the
   venv first is still fine if you prefer it; drop the `.venv\Scripts\`
   prefix in that case.

## Configuring credentials

1. Get an account on the [FAOSTAT Developer Portal](https://faostatservices.fao.org)
   and either a username/password or a Bearer token.
2. Copy `.env.example` to `.env`:
   ```powershell
   copy .env.example .env
   ```
3. Fill in `.env` with **either** `FAOSTAT_TOKEN`, **or** both
   `FAOSTAT_USERNAME` and `FAOSTAT_PASSWORD`. Do not commit `.env` - it is
   gitignored, and credentials/tokens are never printed or logged.

   Not needed at all for `--source bulk` (see step 1 below) - the bulk index
   and download are unauthenticated.

## Run procedure

1. Build the QCL cache (authenticates, fetches the domain, writes
   `data/raw/QCL.parquet` and `data/manifest.json`; fetches the FAOSTAT area
   code list and writes the flagged area registry to
   `data/registry/QCL_area.parquet`):
   ```powershell
   .venv\Scripts\python.exe -m faostat_corr.cli build --domain QCL
   ```
   This can take a while on first run - QCL is one of the largest FAOSTAT
   domains. Pass `--domain` more than once to cache several domains for a
   cross-domain scope, e.g. `--domain QCL --domain RL`.

   `--source` controls how each domain is fetched:
   - `auto` (default): the proven item-chunked API path, falling back to a
     whole-domain bulk download only if transient failures (timeout,
     connection error, 5xx) exceed `--transient-failure-threshold` (default
     5) within that domain's build.
   - `api`: item-chunked only, never falls back.
   - `bulk`: skips the API entirely; needs no FAOSTAT credentials at all,
     since the bulk index and download are unauthenticated.

   If a domain's fetch fails entirely (both the API and, in `auto` mode,
   the bulk fallback), the build logs it clearly and leaves that domain's
   existing cache untouched, rather than aborting the whole (possibly
   multi-domain) run.
2. To refresh only domains whose cache has gone stale, rather than
   rebuilding everything:
   ```powershell
   .venv\Scripts\python.exe -m faostat_corr.cli refresh --domain QCL --max-age-hours 24
   ```
   Domains pulled within `--max-age-hours` are skipped (logged as fresh);
   everything else is rebuilt via `build`, so `--source` and
   `--transient-failure-threshold` apply here too.
3. Build the correlation store from the cached domain(s) - loads the
   cache, filters, transforms, standardises, runs the blocked top-K builder,
   and writes to `data/correlations.duckdb`:
   ```powershell
   .venv\Scripts\python.exe -m faostat_corr.cli correlate --domain QCL --transform growth --method pearson
   ```
   Pass the same `--domain` flag(s) as the `build` step to include multiple
   domains in one correlation scope. Useful flags: `--min-overlap`,
   `--min-variable-coverage`, `--include-aggregates`, `--top-k` (default 50),
   `--block-size` (default 256 - see `engine/topk.py` for the memory-vs-size
   formula if tuning for a much larger or smaller variable count). Re-running
   the same `--domain`/`--transform`/`--method`/threshold combination is a
   no-op unless you pass `--force` (e.g. after refreshing a domain's cache).
   This step is optional for the heatmap page (step 8 below), which computes
   live from the cache instead of reading this store.
4. Launch the explorer:
   ```powershell
   .venv\Scripts\streamlit.exe run src/faostat_corr/app/Home.py
   ```
5. In the sidebar, pick a **transform** (default `growth`), a **method**
   (Pearson or Spearman), `min_overlap`, `min_variable_coverage`, and whether
   to exclude aggregate areas (default: excluded). Below the sidebar, the
   page shows the active domain's cache freshness (last refreshed, and
   whether via `api` or `bulk`), with a warning if it's gone stale.
6. Pick a **target variable** from the dropdown and review its ranked
   correlates, each with `r` and `n` (shared observation count) under the
   active transform/method, shown at the top of the results. Use the
   **Download CSV** / **Download Excel** buttons below the list to export
   exactly this ranked list, timestamped and carrying the active
   transform/method/aggregate/coverage settings as columns.
7. Open the **Leaderboard** page from the sidebar navigation to browse the
   DuckDB store built in step 3: filter by source/target domain, transform,
   method, and `min_overlap`, sort by `r` or `|r|`. **Download CSV** /
   **Download Excel** export exactly the filtered rows shown, including each
   row's own `transform`/`method`/`exclude_aggregates`/
   `min_variable_coverage`. Select a row to see a scatter of the two
   transformed series, rebuilt under that row's own stored
   transform/method/aggregate/coverage settings (not this page's filters) -
   the caption states exactly which settings produced it, and recomputes
   `r`/`n` from the plotted points as a check against the stored values.
8. Open the **Heatmap** page for a within-domain correlation matrix: pick a
   domain, transform, method, and aggregate/coverage settings (the same
   controls as elsewhere), optionally narrow to one **element** (e.g.
   "Production"), and the page caps what it renders at 40 variables
   (adjustable down, never up) by data coverage. Hover a cell for its exact
   `r` and `n`, or use the sortable table below the chart (one row per
   unordered pair).
9. Run the test suite:
   ```powershell
   .venv\Scripts\pytest.exe
   ```

## Verification

Five per-milestone scripts (`verify_milestone2.py` through
`verify_milestone5.py`) each layer automated checks (unit tests plus direct,
local-cache-only inspection of that milestone's new behaviour) on top of a
printed manual checklist for the parts that need a human eye on the running
Streamlit app; milestone 1's slice was verified inline during that
milestone and has no standalone script. They assume the previous milestone's
artifacts already exist (each script's own docstring says what it expects to
find), so the natural order is 2 -> 3 -> 4 -> 5. `verify_all.py` documents
and drives that combination end to end in one run - see its docstring for
exactly what it does and does not automate (a couple of Milestone 4 checks
simulate a live network failure and so need real connectivity, same as
running `verify_milestone4.py` standalone).

```powershell
.venv\Scripts\python.exe verify_all.py
```

### Checklist

- [ ] `.venv\Scripts\pip.exe install -e ".[dev]"` completes without needing a
      C++ build toolchain (this now includes `openpyxl` for Excel export -
      also pure Python).
- [ ] `.venv\Scripts\pytest.exe` passes: correlation algebra matches
      `numpy.corrcoef`; pairwise `n` counts are correct with injected NaNs;
      `growth`/`diff` handle a year gap without a spurious jump; `within`
      residuals sum to ~0 per country and per year; `rank` averages ties;
      Spearman agrees with `pandas.DataFrame.corr(method="spearman")` on a
      dense matrix; `min_variable_coverage` drops thin variables; aggregate
      exclusion drops flagged area codes; standardisation preserves `r` at
      production-level scale with no NaN/inf; zero-variance columns are
      dropped and logged; blocked top-K matches a full in-memory pairwise
      top-K; DuckDB round-trips; multi-domain wide-matrix alignment produces
      correct cross-domain `r`/`n`; `correlate_one_vs_all` and the blocked
      top-K builder agree on `r` and `n` for the same pair; the manifest
      round-trips; the bulk fallback triggers after the configured number of
      transient failures and not on genuinely empty items; bulk-fetched data
      normalises to the API path's schema and passes the duplicate-row
      check; `--source api` never falls back and `--source bulk` never
      calls the item-chunked path; incremental refresh skips a fresh domain
      and refreshes a stale one; the app shows manifest freshness/source
      correctly when both fetch paths are unreachable; two config-hash
      inputs differing only in `exclude_aggregates` or only in
      `min_variable_coverage` produce different hashes; the heatmap's
      variable cap never exceeds its configured limit and keeps the
      best-covered variables; CSV and Excel export both round-trip with
      every provenance column intact.
- [ ] `.venv\Scripts\python.exe -m faostat_corr.cli build --domain QCL`
      authenticates successfully and writes `data/raw/QCL.parquet`,
      `data/manifest.json`, and `data/registry/QCL_area.parquet`.
- [ ] Re-running `build` after the ~60-minute token lifespan still succeeds
      (silent re-authentication) - this is the fix described under
      "Milestone 4" above, but it protects every 401-driven re-auth from
      Milestone 1 onward, not just this scenario.
- [ ] The Streamlit app loads the cache, lists variables, and lets you pick a
      target.
- [ ] The active transform and method are always visible on the page (never
      silent), and switching either recomputes the ranked correlates.
- [ ] Selecting a target returns a ranked correlate list with sane `r` values
      (between -1 and 1) and `n` no larger than the number of `(area, year)`
      observations.
- [ ] Raising `min_overlap` reduces the number of correlates shown (thin
      pairs get filtered out).
- [ ] Raising `min_variable_coverage` removes near-empty variables from the
      variable picker.
- [ ] Toggling "Exclude aggregate areas" changes the loaded observation
      count, and World/regional codes disappear from the row index when
      excluded.
- [ ] **Sanity check**: for the same target variable, the ranked correlate
      list under `growth` or `within` (aggregates excluded) differs
      substantially from the raw-`levels` result - the whole point of making
      the transform a first-class, visible choice.
- [ ] The Home page's **Download CSV** / **Download Excel** buttons produce
      files with `label`, `r`, `n`, `target`, `transform`, `method`,
      `exclude_aggregates`, `min_variable_coverage` columns, and both open
      correctly.
- [ ] `.venv\Scripts\python.exe -m faostat_corr.cli correlate --domain QCL`
      populates `data/correlations.duckdb`; every stored `r` is in `[-1, 1]`
      and every `n` is no larger than the number of `(area, year)`
      observations for that scope.
- [ ] Re-running the same `correlate` configuration logs "already built;
      skipping recompute" instead of rebuilding; `--force` rebuilds it.
- [ ] The Leaderboard page loads the store, filters/sorts correctly, and
      selecting a row plots a scatter of that pair's transformed series.
- [ ] The Leaderboard's **Download CSV** / **Download Excel** buttons export
      exactly the currently filtered rows, with each row's own `transform`,
      `method`, `exclude_aggregates`, `min_variable_coverage`, and `n`
      intact.
- [ ] Selecting a row built under non-default settings (e.g.
      `--include-aggregates` or a non-zero `--min-variable-coverage`) shows
      a scatter whose point count matches the stored `n` exactly, and a
      caption stating the actual transform/method/aggregate/coverage
      settings used - not this page's own filter widgets.
- [ ] A row from before this fix (missing `exclude_aggregates`/
      `min_variable_coverage`) shows a clear warning instead of a scatter,
      and disappears after rebuilding that configuration with
      `faostat-corr correlate --force`.
- [ ] For the same variable pair and transform/method, `correlate_one_vs_all`
      (Home page) and the leaderboard's stored `r`/`n` agree.
- [ ] After building a second, smaller domain (`--domain <code>` on both
      `build` and `correlate`), the leaderboard shows correlate pairs across
      the two domains with correct `domain_a`/`domain_b`.
- [ ] The Heatmap page renders a legible matrix for a domain narrowed to one
      element (e.g. QCL + "Production"), states the active
      domain/transform/method/aggregate/coverage/element/cap settings in a
      caption, shows `n` alongside `r` on hover and in the companion table,
      and never exceeds the 40-variable cap regardless of how many
      candidate variables the element contains.
- [ ] Simulating a transient failure partway through a build (e.g. pointing
      the API host at somewhere unreachable) triggers the bulk fallback in
      `auto` mode, and the domain build still completes via bulk.
- [ ] A genuinely empty item (e.g. QCL item 1022) is still skipped without
      triggering the fallback.
- [ ] `--source api` never falls back to bulk even after many transient
      failures; `--source bulk` never calls the item-chunked API path.
- [ ] `faostat-corr refresh` skips a domain pulled within `--max-age-hours`
      and rebuilds one older than it.
- [ ] If both the API and bulk are unreachable for a domain, `build` logs it
      clearly and leaves that domain's existing cache untouched rather than
      crashing the run.
- [ ] The Streamlit app shows the active domain's manifest freshness (last
      refreshed timestamp and source), with a visible warning once it's
      past the staleness threshold.
- [ ] No credential or token appears in the terminal output, logs, or `.env`
      being committed to git.
- [ ] The app still runs against the cache with no network/API access
      (offline against the cached parquet and DuckDB files) - this includes
      the Heatmap page, which never calls the API or bulk path either.

## Troubleshooting

- **`AuthError: No FAOSTAT credentials found`** - check `.env` exists and has
  either `FAOSTAT_TOKEN` or both `FAOSTAT_USERNAME`/`FAOSTAT_PASSWORD` set.
- **401 errors that don't recover** - the credentials themselves may be
  invalid/expired; check them on the Developer Portal.
- **`FileNotFoundError` in the Streamlit app** - run the `build` CLI command
  first to populate `data/raw/QCL.parquet` and `data/registry/QCL_area.parquet`.
- **Slow first build** - QCL is a large domain; the fetch has no row cap.
  Pass a subset via `pars` (see `faostat_corr.access.fetcher`) for a faster
  local smoke test.
- **`levels` correlations look implausibly small, zero, or `inf`/`NaN`** -
  raw FAOSTAT production levels reach 1e8-1e9, which overflows float32 in the
  masked-pairwise formula's denominator. Every column is z-scored
  (`transform.standardize.standardize_columns`) before either correlation
  path runs, specifically to keep this fix cheap and shared rather than a
  blanket float64 upcast; if you see this on a custom fork, check that
  standardisation step hasn't been dropped from the pipeline.
- **A variable is missing from the picker or the correlation store** - it
  was either dropped by `min_variable_coverage`, or it had zero variance (or
  was entirely missing) under the selected transform and was dropped by
  `standardize_columns` - check the logs for a "Dropping N zero-variance or
  all-missing column(s)" warning naming it.
- **`faostat-corr correlate` says a configuration is already built but you
  changed the underlying data** - the config-hash cache only tracks
  `(scope, transform, method, thresholds, exclude_aggregates,
  min_variable_coverage)`, not the cache's own freshness; pass `--force`
  after refreshing a domain to rebuild.
- **The Leaderboard page is empty** - it reads `data/correlations.duckdb`,
  which only `faostat-corr correlate` populates; the build step alone
  (fetch + cache) isn't enough. The Heatmap page doesn't have this
  requirement - it only needs `build` to have cached the domain's raw data.
- **Both the API and the bulk download are unreachable** - `build` logs a
  clear error for that domain and leaves its existing cache untouched (it
  does not delete or truncate anything); the app keeps working offline
  against whatever was cached last, and shows its manifest freshness/source
  so it's clear the data may be stale. Retry later, or check connectivity
  to both `faostatservices.fao.org` (API) and `bulks-faostat.fao.org` (bulk).
- **A build seems to "hang" fetching one domain** - `auto` mode only falls
  back to bulk after `--transient-failure-threshold` (default 5) transient
  failures *within that domain*; a domain with many genuinely empty items
  (which don't count towards the threshold) can still take a while item by
  item. Pass `--source bulk` to skip the item-chunked path entirely for a
  faster full-domain pull.
- **A Leaderboard row shows "This row predates build-configuration
  tracking"** - it was written before the `exclude_aggregates`/
  `min_variable_coverage` provenance columns existed, so its scatter can't
  be reproduced exactly; the app deliberately doesn't guess. Rebuild that
  configuration with `faostat-corr correlate --force`.
- **A Leaderboard row shows a "Mismatch between the stored value..."
  error** - the row was rebuilt and its recomputed `r`/`n` don't match what's
  stored, so nothing is plotted rather than showing a chart that
  disagrees with its own numbers. This means the store has a stale or
  inconsistent row for that configuration; rebuild it with
  `faostat-corr correlate --force`.
- **The Heatmap page says "need at least 2 variables"** - the chosen element
  has fewer than 2 variables left after the active `min_variable_coverage`/
  aggregate-exclusion filters; pick a different element, relax
  `min_variable_coverage`, or use "(all elements)".
- **A Heatmap cell looks blank/grey** - that pair's shared observation count
  fell below `min_overlap`, so it's `NaN` (masked out) rather than a
  potentially misleading `r` on too little data; lower `min_overlap` or
  check the companion table's `n` column for that pair.
- **The Excel download button errors** - `openpyxl` is a pinned dependency
  (`pyproject.toml`); confirm `pip install -e ".[dev]"` completed and
  `.venv\Scripts\pip.exe show openpyxl` reports it installed.
