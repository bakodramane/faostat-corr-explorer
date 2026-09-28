# faostat-corr-explorer

A locally run tool that measures how strongly FAOSTAT variables move together, within a single domain and across domains, and presents the results so that a user can find, for any variable, the others most closely related to it. It is built to help FAO staff and analysts identify predictive variables for imputation and modelling, and to explore the structure of the FAOSTAT database.

Version 0.6.0. See [`CHANGELOG.md`](CHANGELOG.md) for what changed since 0.1.0. No coefficients change for an existing build in 0.3.0 through 0.6.0 — an existing store keeps working as-is; 0.2.0 did change coefficients, and a store built before it still needs rebuilding (`faostat-corr correlate --force`) to pick that up.

See [`docs/architecture.md`](docs/architecture.md) for the full design and [`docs/build-prompt.md`](docs/build-prompt.md) for the milestone plan.

---

## Overview

FAOSTAT organises data into domains (Crops and Livestock Products, Production Indices, and many others). Within a domain, a variable is a specific element and item, for example wheat production in the QCL domain, observed for each country in each year. The Explorer retrieves this data through the FAO Developer Portal, computes correlations between variables over their shared country-year observations, and serves an interactive dashboard with three views:

- a **leaderboard** of the strongest relationships across the selected scope,
- a **correlate-against-one** explorer that ranks the variables most correlated with a chosen target, and
- a **within-domain heatmap** for a constrained set of variables.

The application authenticates with the user's own Developer Portal account, caches retrieved data locally, and works offline against that cache.

## Features

- Within-domain and cross-domain correlation over the pooled country-year panel.
- Eight per-variable transforms: levels, log, growth, log-difference (`logdiff`), first difference (`diff`), within (two-way residuals), within on logs (`within_log`), and rank. `within`/`within_log` use exact two-way demeaning (alternating projections), correct for the unbalanced panels FAOSTAT actually has, not just a balanced one.
- Optional winsorisation, clipping each transformed column's tails before correlating, so a single extreme cell cannot dominate a coefficient.
- Pearson and Spearman methods; a selected pair's exact Spearman (re-ranked within just that pair's overlap) is shown alongside the stored, faster-to-compute approximation.
- Aggregate-area exclusion (individual countries kept, regional and World totals excluded by default).
- Coverage controls: a minimum overlap for each pair and a minimum fill rate for each variable.
- Relationships by definition (yield against its own production and area, the same item across domains, a domain derived from another) are classified and excluded from the top-K build by default, so they don't crowd out informative pairs; a build can tag them instead of excluding them.
- Every coefficient reported with `n`, the number of shared country-year observations it rests on.
- The correlate-against-one explorer scopes to any combination of cached domains at once, not a single fixed one; target-picker labels carry the domain code, and domain/element/item-search filters narrow the picker.
- Overlap diagnostics and uncertainty in the explorer's ranked list: `n_areas`/`n_years` (distinct countries/years in a pair's overlap, more conservative than `n` alone), `year_min`/`year_max`, a 95% confidence interval for `r` (Fisher z-transform), and a Benjamini-Hochberg flag at 5% FDR across the candidates shown — all screening aids, not confirmatory results.
- A gap-coverage score for imputation: for each candidate, how much of the target's own missing data (by country and year) it's actually present for, overall and in the most recent five years, combined with `r` into a heuristic `imputation_score`.
- A DuckDB correlation store with fast leaderboard and correlate-against-one queries, tracking the data vintage and mechanical-pair setting each configuration was built from, and warning when a stored build no longer matches the current cache.
- CSV and Excel export on every page with full provenance attached to every row — each variable's FAOSTAT codes and unit, every diagnostic column shown on screen, the full active configuration, the data vintage, the package version, and a generation timestamp; the Excel export adds a second `About` sheet describing the configuration and the columns.
- An out-of-sample backtest ("Test as a predictor"): for up to five selected candidates, MAE/MdAPE/coverage against a random or last-years holdout, for two models (per-country ratio and log-linear, each with a pooled fallback) and simple baselines (carry-forward, interpolation, per-country trend) — a transparent benchmark, not FAO's production imputation methodology.
- Region and year scoping: `--year-from`/`--year-to` and a custom area-code CSV (CLI `--areas-file`, or an upload in the app) narrow the analysis grid in every pipeline. A named region, income group, or other FAO-defined group (`--area-group-file`/`--area-group`, or the app's "Named region/group" option) resolves to its member area codes from an uploaded FAOSTAT Country-Group CSV, then narrows the grid the same way — supplied by upload rather than bundled, since this environment cannot fetch or verify FAO's own copy of that file live.
- Residual-based validation: a robust (Theil-Sen) fit on the selected pair flags the 25 country-years with the largest standardised residual, highlighted on the scatter and downloadable for a data-quality review.
- Per-country correlation spread: for the target and its top 50 candidates, the median/IQR of each country's own correlation and the share sharing the pooled `r`'s sign — a pooled figure can be dominated by a few large countries or hold up unevenly.
- A candidate lag selector (0–3 years) in the explorer, for a predictor that might lead the target rather than move with it in the same year.
- `faostat-corr export-store` writes the correlation store to parquet for analysis outside the app; `docs/r_example.R` reads it from R.
- Resilient data access: item-chunked API retrieval with a bulk-download fallback, a cache manifest, incremental refresh, and offline operation.
- Observation-flag filtering: FAOSTAT's own per-cell provenance flag (official, estimated, forecast, imputed, and others) can narrow a build or the live explorer to `official_only` or `exclude_estimated`, so a correlation that is substantially carried by FAO's own estimation rule (rather than genuine co-movement) can be checked directly. The explorer's ranked list also shows `official_share`, the share of each candidate's raw-level overlap with the target that is flagged official on both sides.

## How it works

A variable is the triple `(domain, element, item)`. Its observations are indexed by `(area, year)`. Two variables are correlated over the intersection of their `(area, year)` support, so every coefficient is a pooled panel correlation across many countries and many years at once. The engine builds a wide matrix (rows are country-year cells, columns are variables), applies the chosen transform and a global per-column standardisation, and computes pairwise-complete correlations through masked matrix algebra. The standardisation keeps intermediate sums small, which avoids the numeric overflow that raw production-scale values would otherwise cause.

---

## Understanding the correlations

### What is correlated

FAOSTAT reports each value for one country in one year. The Explorer treats every country-year cell as a single observation and computes one correlation per pair of variables, pooled across all the cells the two variables share. A coefficient therefore spans many countries and many years at once, rather than one figure per year. For a domain such as Crops and Livestock Products, a single correlation can rest on around two hundred countries across the years 1961 to 2024. Every coefficient is reported with `n`, the number of shared country-year cells it was computed on.

This pooling is deliberate. It lets the tool surface relationships that hold across the database broadly, which is what makes a predictor useful for filling gaps in many different countries and years.

### Why the transform matters

Pooling across years and countries introduces correlation that has nothing to do with a genuine relationship. Most FAOSTAT series trend upward, so any two rising series look correlated because both grow over time. Large countries produce large values for almost everything, so scale alone links unrelated variables across the cross-section. Under raw **levels**, these two effects can push a coefficient close to 1 where little real relationship exists.

The transform strips these effects away. As an illustration, wheat production and wheat area harvested in the QCL domain correlate as follows (figures from a 2026-07 pull of the QCL data, aggregate areas excluded; exact values depend on the pull):

| Transform | r |
|---|---|
| levels | 0.86 |
| growth | 0.96 |
| within | 0.34 |
| rank (Spearman) | 0.98 |

The **levels** figure of 0.86 is inflated: large wheat producers have both large area and large production, and both climb together over the decades. The **within** transform removes country size and shared year effects, and the coefficient settles at 0.34, the co-movement that remains once scale and trend are taken out. The relationship is real, and the raw figure overstates its strength. Choosing the transform, and seeing which one is active, is therefore central to reading any result.

Two further transforms are available (`logdiff`, `within_log`), added in 0.2.0 as more outlier-robust alternatives to `growth` and `within` respectively — see the table below. They are not included in the worked example above, which predates them; `within`'s own figure there also predates 0.2.0's move to exact two-way demeaning (alternating projections, correct for FAOSTAT's unbalanced panels rather than only a balanced one), and is expected to be close to unchanged for a well-populated pair like this one, but has not been re-pulled to confirm.

| Transform | Definition | Removes | Use |
|---|---|---|---|
| `levels` | raw values | nothing | baseline; interpret with caution |
| `log` | natural log of positive values | scale (partially) | tames scale, keeps trend |
| `growth` | year-on-year % change within country | common trend | simple co-movement; can be dominated by a small prior-year base |
| `logdiff` | year-on-year log difference within country | common trend | the default: symmetric and bounded, unlike `growth` |
| `diff` | first difference within country | trend, without `growth`'s low-base instability | co-movement in absolute terms |
| `within` | two-way residuals (country and year effects removed) | country size and global year effects | isolates co-movement net of scale and trend |
| `within_log` | `within`, applied to log-transformed values | as `within`, on a log scale | usually preferable to `within` for scale-heavy series |
| `rank` | rank-transform (feeds Spearman) | — | robust to non-linearity and outliers |

Any transform's output can optionally be winsorised (clipped at each column's own tails, default limit `0.01`) before correlating, which bounds how far a single extreme cell — most often produced by `growth` at a small prior-year base — can pull a coefficient. Set the limit to `0` to disable it.

### Reading a coefficient with confidence

Four signals, all shown in the app, let you judge whether a correlation is trustworthy:

1. **Overlap, `n`.** A coefficient resting on a few dozen shared cells is fragile, whatever its value. One resting on several thousand cells, drawn from many countries and years, reflects a broad and stable pattern.
2. **Consistency across transforms.** This is the strongest check. Rerun the pair under levels, growth, within, and rank. A relationship that stays strong across all of them is robust. One that is strong under levels and fades under within or growth was largely a trend or scale artefact.
3. **Pearson against Spearman.** Close agreement points to a steady, roughly linear relationship. A large gap points to outliers or a non-linear pattern that a single Pearson figure would misrepresent.
4. **The scatter.** Selecting a pair plots its country-year points. A tight, coherent cloud supports the coefficient. A plot that separates into several clouds, one per country with differing slopes, warns that the pooled figure is averaging over different behaviours, and the pair should be examined country by country.

A stored Spearman coefficient is itself an approximation, chosen for speed: each variable is ranked once, over its own whole extent, before the pairwise-complete arithmetic slices the result down to a specific pair's shared overlap, rather than re-ranking from scratch for every pair. This matches an exact Spearman closely whenever a pair's overlap is close to each variable's full extent, which is the usual case, and can drift when the overlap is a small, unevenly distributed slice of either variable's range. The Leaderboard's detail panel recomputes the exact value for whichever pair is selected and shows it alongside the stored one, so this can be checked directly rather than assumed.

### One limitation to keep in mind

A pooled correlation assumes the relationship is reasonably consistent across countries and over time. Where it differs sharply between countries, the single coefficient can mask that variation, and can even show a pattern that reverses within individual countries. The within transform reduces this risk by removing country-level differences, and the scatter exposes it visually, so the two together let you catch it. For imputation in particular, the figure that matters is whether the relationship holds in the country-years where the target is missing, so it is worth confirming that the chosen predictor is both well correlated and well populated in that region of the data.

---

## Installation

Requires Python 3.11 or later and a FAO Developer Portal account.

Create and populate a virtual environment. On Windows, call the environment's executables by full path, which avoids the activation-script and `PATH` issues that a bare command can hit:

```powershell
py -m venv .venv
.venv\Scripts\pip.exe install -e ".[dev]"
```

On macOS or Linux:

```bash
python -m venv .venv
.venv/bin/pip install -e ".[dev]"
```

Copy the example environment file and add your credentials:

```powershell
Copy-Item .env.example .env
```

Set `FAOSTAT_USERNAME` and `FAOSTAT_PASSWORD` (or `FAOSTAT_TOKEN`). If the password contains a `$`, wrap the value in single quotes so it is read literally. The `.env` file is gitignored and is never committed.

## Usage

Run all commands through the virtual environment's interpreter. On Windows, `.venv\Scripts\python.exe`; on macOS or Linux, `.venv/bin/python`. Installing the package also puts a `faostat-corr` console script on the environment's `PATH`.

**Build a domain cache** (retrieve and store a domain's data):

```powershell
.venv\Scripts\python.exe -m faostat_corr.cli build --domain QCL
```

Pass `--domain` more than once for a multi-domain build; it defaults to `QCL` when omitted. The `--source` option accepts `auto` (item-chunked API with a bulk fallback after repeated transient failures, the default), `api` (item-chunked only, no fallback), and `bulk` (bulk download only, which needs no credentials).

**Build the correlation store** for one or more cached domains:

```powershell
.venv\Scripts\python.exe -m faostat_corr.cli correlate --domain QCL
```

`correlate` defaults to the `logdiff` transform, the `pearson` method, and a winsorisation limit of `0.01` (`--winsorize 0` disables it), and excludes aggregate areas unless `--include-aggregates` is passed. `--mechanical exclude` (the default) drops a pair related by definition from top-K entirely, so an informative pair can take its slot instead; `--mechanical tag` keeps such a pair, ranked as normal, with its class recorded in the store. `--year-from`/`--year-to` and `--areas-file PATH` (a CSV of area codes) narrow the (area, year) grid before anything else; `--area-group-file PATH --area-group NAME_OR_CODE` is the alternative to `--areas-file` for scoping to a named region, income group, or other FAO-defined group — it resolves the group to its member area codes from a FAOSTAT Country-Group CSV ("Country Group Code"/"Country Group"/"Country Code" columns) and is mutually exclusive with `--areas-file`. `--flag-filter {all,exclude_estimated,official_only}` (default `all`) narrows it further by FAOSTAT's own observation flag, to check whether a correlation survives once estimated/forecast/imputed cells (or everything but official ones) are excluded. Results are keyed by a hash of the scope, transform, method, winsorisation limit, mechanical-pair setting, year/area/flag scope, and thresholds (min overlap, min variable coverage, aggregate exclusion, top-K), so re-running the same configuration reads from the store. Each build also records which pull of the cache it used; running `correlate` again after a `refresh` rebuilds automatically once the cache has moved on, without needing `--force`, which remains available to force a rebuild regardless.

**Refresh** re-pulls only domains whose cache is older than `--max-age-hours` (default 24), skipping those still fresh:

```powershell
.venv\Scripts\python.exe -m faostat_corr.cli refresh --domain QCL
```

**Export the correlation store** to parquet, for analysis outside the app (see `docs/r_example.R` for reading it from R):

```powershell
.venv\Scripts\python.exe -m faostat_corr.cli export-store --out correlations.parquet
```

`--config-hash HASH` narrows the export to one build configuration; without it, the export can hold several at once (the same store can carry, say, both an aggregates-included and an aggregates-excluded build).

**Launch the dashboard:**

```powershell
.venv\Scripts\streamlit.exe run src/faostat_corr/app/Home.py
```

## The dashboard

The **explorer** page (`Home.py`) ranks the variables most correlated with a chosen target across any combination of cached domains selected in the sidebar, with controls for transform, method, winsorisation, minimum overlap, minimum variable coverage, aggregate inclusion, year/area/observation-flag scope, a candidate lag (0-3 years), and hiding pairs related by definition; domain/element/item-search filters narrow the target picker, and each candidate's relationship class, overlap diagnostics (`n_areas`/`n_years`/CI/BH flag), `official_share` (the share of a candidate's raw-level overlap with the target flagged official on both sides), gap-coverage score (`gap_fill_share`, `imputation_score`), and per-country correlation spread (`median_r`/`iqr_r`/`same_sign_share`, top 50 candidates) are shown alongside `r` and `n`. Selecting a candidate shows a scatter (with the 25 largest robust-fit residuals highlighted and downloadable for data review) and a country-level time-series overlay of the target and predictor in raw levels, plus a "Test as a predictor" out-of-sample backtest section for up to five selected candidates. The **leaderboard** page shows the strongest pairs across the store, filterable by domain and overlap for a chosen build configuration (transform, method, and thresholds are fixed by that configuration, not offered as separate filters that could contradict it), with the same "hide pairs related by definition" toggle, a scatter for any selected pair rebuilt from that row's own stored settings, an exact-Spearman comparison for a Spearman-method pair, and a warning when the selected configuration's data vintage no longer matches the current cache. The **heatmap** page shows a correlation grid for a constrained variable set within one domain. Each page states its active settings, shows `n` alongside `r`, offers CSV and Excel export (the Excel export includes a self-describing `About` sheet), and links to the "Understanding the correlations" section above for how to read a coefficient.

---

## Repository structure

```
faostat-corr-explorer/
├── README.md
├── CHANGELOG.md
├── LICENSE
├── .env.example
├── .gitignore
├── pyproject.toml
├── .github/workflows/
│   └── tests.yml    # CI: ruff + pytest on Ubuntu/Windows, Python 3.11/3.12
├── docs/
│   ├── architecture.md
│   ├── build-prompt.md
│   ├── r_example.R
│   ├── figures/     # screenshots and chart images for the user guide/deck
│   ├── tools/        # scripts that generate the user guide and presentation
│   ├── FAOSTAT_Correlation_Explorer_User_Guide.docx
│   └── FAOSTAT_Correlation_Explorer_Presentation.pptx
├── src/faostat_corr/
│   ├── access/      # auth, catalogue, item-chunked and bulk fetch
│   ├── storage/     # cache, registry, DuckDB correlation store
│   ├── transform/   # transforms, filters, standardisation, wide matrix
│   ├── engine/      # masked correlation, blocked top-K, relationships, significance, coverage,
│   │                # backtest, residuals, country_spread
│   ├── app/         # Streamlit dashboard, rebuild, plotting, export
│   │   ├── Home.py              # correlate-against-one explorer (landing page)
│   │   └── pages/
│   │       ├── 1_Leaderboard.py
│   │       └── 2_Heatmap.py
│   └── cli.py       # build, correlate, refresh
├── tests/
├── scripts/         # verify_all.py and per-milestone verification scripts,
│                    # make_demo_data.py (synthetic cache for docs/figures)
└── data/            # local cache (gitignored)
```

## Data access and resilience

The primary route is the FAO Developer Portal REST API, authenticated with a Bearer token that the application retrieves and refreshes automatically. Full-domain requests are fetched item by item, because an unfiltered domain request is rejected by the server; List-aggregator item codes are excluded so no data is duplicated. When the API is slow or unavailable, the tool falls back to FAOSTAT's public bulk downloads, whose per-domain zip URLs it reads from FAOSTAT's own bulk index at `https://fenixservices.fao.org/faostat/static/bulkdownloads/datasets_E.json` — an unauthenticated JSON catalogue that keeps working even when the API or the auth service is down. If both routes fail, the build reports this and leaves the existing cache untouched, and the dashboard shows when each domain was last refreshed and from which source.

FAOSTAT data is provided under FAO's statistical database Terms of Use, which govern download and reuse.

## Operational notes

- The DuckDB correlation store is single-writer. Stop the dashboard before running `correlate`, so the store is not held open by two processes at once.
- A first full QCL build fetches several million rows and takes several minutes; subsequent runs use the cache.
- On Windows, prefer `.venv\Scripts\<tool>.exe` over the bare command for every project tool, which removes an entire class of "not recognised" errors when more than one Python is installed.

### Running a shared team instance

For a team sharing one cache and dashboard rather than each running their own, three pieces run on a server or a shared machine: an initial build, a scheduled refresh/correlate, and the dashboard itself.

**1. Build the cache once, without credentials.** `--source bulk` reads FAOSTAT's public bulk downloads directly and needs no Developer Portal account, which is the simplest way to seed a shared instance:

```powershell
.venv\Scripts\python.exe -m faostat_corr.cli build --domain QCL --source bulk
.venv\Scripts\python.exe -m faostat_corr.cli correlate --domain QCL
```

Add every domain the team needs (repeat `--domain`), and repeat `correlate` for each configuration (transform, scope) the team wants pre-built and instantly available from the store.

**2. Schedule `refresh` and `correlate` after FAOSTAT releases.** FAOSTAT updates domains on its own release schedule (visible per-domain on the FAOSTAT website), not continuously, so a daily or weekly check is enough. `refresh` only re-pulls a domain whose cache has passed `--max-age-hours`, so scheduling it more often than that is harmless (most runs do nothing); `correlate` runs after it, so a build only rebuilds when the underlying cache actually moved on (`faostat-corr` compares data vintage automatically, per "Configuration" above).

*Windows (Task Scheduler)* — create a Basic Task, trigger daily, action "Start a program":

```
Program/script:  C:\path\to\faostat-corr-explorer\.venv\Scripts\python.exe
Arguments:        -m faostat_corr.cli refresh --domain QCL --domain RL
Start in:         C:\path\to\faostat-corr-explorer
```

Add a second scheduled task (or chain a `.bat` file) for `correlate`, since Task Scheduler runs one action per task:

```bat
@echo off
cd /d C:\path\to\faostat-corr-explorer
.venv\Scripts\python.exe -m faostat_corr.cli refresh --domain QCL --domain RL
.venv\Scripts\python.exe -m faostat_corr.cli correlate --domain QCL --domain RL
```

*macOS/Linux (cron)* — `crontab -e`, once daily at 03:00:

```cron
0 3 * * * cd /path/to/faostat-corr-explorer && .venv/bin/python -m faostat_corr.cli refresh --domain QCL --domain RL && .venv/bin/python -m faostat_corr.cli correlate --domain QCL --domain RL >> /path/to/faostat-corr-explorer/refresh.log 2>&1
```

Stop the dashboard, or point the scheduled job at a maintenance window, since the store is single-writer (above) — a `correlate` run overlapping a user's own `correlate` (there isn't normally one, since the dashboard only reads) is not a concern, but overlapping two scheduled runs is; a lock file or a scheduler's own "don't start if still running" option avoids that.

**3. Run Streamlit on an internal host**, bound to the network interface the team can reach rather than localhost only:

```powershell
.venv\Scripts\streamlit.exe run src\faostat_corr\app\Home.py --server.address 0.0.0.0 --server.port 8501
```

This exposes the dashboard on the host's network address at the given port (`http://<host>:8501`); restrict access with the host's own firewall or a reverse proxy (nginx, IIS) rather than relying on Streamlit's own authentication, which the app does not implement. The dashboard only reads the DuckDB store and the parquet cache, so restarting it never disturbs an in-progress scheduled build.

## Development

Run the test suite through the virtual environment:

```powershell
.venv\Scripts\python.exe -m pytest -v
```

Lint with `ruff` (installed via the `dev` extra: `pip install -e ".[dev]"`), the same check CI runs on every push:

```powershell
.venv\Scripts\ruff.exe check .
```

The project ships a comprehensive automated suite (97 tests at the v0.1.0 hardening commit; 139 at v0.2.0; 182 at v0.3.0; 243 at v0.4.0; 287 at v0.5.1) plus `scripts/verify_all.py` for an end-to-end pass against live data, and a GitHub Actions workflow (`.github/workflows/tests.yml`) running the offline suite and lint on Ubuntu and Windows, Python 3.11 and 3.12, on every push.

## Implementation notes

Two corrections made during verification are worth recording, since both affected behaviour established in earlier work:

- **Base-URL handling in authentication** was corrected so that a second authentication in the same process no longer corrupts the request URL. This had silently broken the documented 401-recovery path since the first milestone, and surfaced only once the refresh command triggered a second authentication.
- **A degenerate-denominator guard** was added to the correlation algebra, for the case where a specific pair's shared overlap is constant even though neither variable is globally constant, which had produced non-finite coefficients on a small number of real pairs.

## Licence

Released under the MIT Licence; see [`LICENSE`](LICENSE). FAOSTAT data usage remains subject to FAO's Terms of Use.
