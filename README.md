# faostat-corr-explorer

A tool that ingests FAOSTAT data and computes correlations between variables,
to help identify candidate predictor variables for imputation and modelling.

See [`docs/architecture.md`](docs/architecture.md) for the full design and
[`docs/build-prompt.md`](docs/build-prompt.md) for the milestone plan.

**Status: Milestone 2 ("Engine")** — Milestone 1's slice (auth, fetch QCL to a
parquet cache, wide `(area, year) x variable` matrix, masked-matrix-algebra
Pearson one-vs-all), plus:

- All six per-variable transforms (`levels`, `log`, `growth`, `diff`,
  `within`, `rank`), applied before correlation and always shown in the UI.
- Spearman, implemented as Pearson on rank-transformed columns, reusing the
  same masked correlation code as Pearson.
- `min_variable_coverage`, to drop near-empty variables before they ever
  enter the matrix, alongside the existing `min_overlap`.
- Aggregate-area handling: the area registry flags individual countries vs
  aggregates (regions, income groups, World) using the FAO coding, excluded
  by default with a sidebar toggle to include them.
- A config panel (sidebar): transform, method (Pearson/Spearman),
  `min_overlap`, `min_variable_coverage`, aggregate toggle. The active
  transform and method are always visible on the page.

Not yet implemented (later milestones): the leaderboard, the within-domain
heatmap, DuckDB-backed top-K storage, multi-domain scope, bulk-download
fallback, incremental refresh, and exports.

## Setup

1. Install [Python 3.11+](https://www.python.org/downloads/).
2. Create and activate a virtual environment:
   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   ```
3. Install the project in editable mode:
   ```powershell
   pip install -e ".[dev]"
   ```

## Configuring credentials

1. Get an account on the [FAOSTAT Developer Portal](https://faostatservices.fao.org)
   and either a username/password or a Bearer token.
2. Copy `.env.example` to `.env`:
   ```powershell
   copy .env.example .env
   ```
3. Fill in `.env` with **either** `FAOSTAT_TOKEN`, **or** both
   `FAOSTAT_USERNAME` and `FAOSTAT_PASSWORD`. Do not commit `.env` — it is
   gitignored, and credentials/tokens are never printed or logged.

## Run procedure

1. Build the QCL cache (authenticates, fetches the domain, writes
   `data/raw/QCL.parquet` and `data/manifest.json`; fetches the FAOSTAT area
   code list and writes the flagged area registry to
   `data/registry/QCL_area.parquet`):
   ```powershell
   python -m faostat_corr.cli build --domain QCL
   ```
   This can take a while on first run — QCL is one of the largest FAOSTAT
   domains.
2. Launch the explorer:
   ```powershell
   streamlit run src/faostat_corr/app/Home.py
   ```
3. In the sidebar, pick a **transform** (default `growth`), a **method**
   (Pearson or Spearman), `min_overlap`, `min_variable_coverage`, and whether
   to exclude aggregate areas (default: excluded).
4. Pick a **target variable** from the dropdown and review its ranked
   correlates, each with `r` and `n` (shared observation count) under the
   active transform/method, shown at the top of the results.
5. Run the test suite:
   ```powershell
   pytest
   ```

## Verification checklist

- [ ] `pip install -e ".[dev]"` completes without needing a C++ build toolchain.
- [ ] `pytest` passes: correlation algebra matches `numpy.corrcoef`; pairwise
      `n` counts are correct with injected NaNs; `growth`/`diff` handle a
      year gap without a spurious jump; `within` residuals sum to ~0 per
      country and per year; `rank` averages ties; Spearman agrees with
      `pandas.DataFrame.corr(method="spearman")` on a dense matrix;
      `min_variable_coverage` drops thin variables; aggregate exclusion
      drops flagged area codes.
- [ ] `python -m faostat_corr.cli build --domain QCL` authenticates
      successfully and writes `data/raw/QCL.parquet`, `data/manifest.json`,
      and `data/registry/QCL_area.parquet`.
- [ ] Re-running `build` after the ~60-minute token lifespan still succeeds
      (silent re-authentication).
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
      substantially from the Milestone 1 raw-`levels` result — the whole
      point of making the transform a first-class, visible choice.
- [ ] No credential or token appears in the terminal output, logs, or `.env`
      being committed to git.
- [ ] The app still runs against the cache with no network/API access
      (offline against `data/raw/QCL.parquet`).

## Troubleshooting

- **`AuthError: No FAOSTAT credentials found`** — check `.env` exists and has
  either `FAOSTAT_TOKEN` or both `FAOSTAT_USERNAME`/`FAOSTAT_PASSWORD` set.
- **401 errors that don't recover** — the credentials themselves may be
  invalid/expired; check them on the Developer Portal.
- **`FileNotFoundError` in the Streamlit app** — run the `build` CLI command
  first to populate `data/raw/QCL.parquet` and `data/registry/QCL_area.parquet`.
- **Slow first build** — QCL is a large domain; the fetch has no row cap in
  Milestone 1. Pass a subset via `pars` (see `faostat_corr.access.fetcher`)
  for a faster local smoke test.
- **`levels` correlations look implausibly small or zero** — raw FAOSTAT
  production levels reach 1e8-1e9; `correlate_one_vs_all` accumulates its
  summary statistics in float64 specifically to avoid a float32 overflow in
  the denominator at that scale. If you see this on a custom fork, check
  that fix hasn't been reverted.
