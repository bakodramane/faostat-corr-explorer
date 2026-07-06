# faostat-corr-explorer

A locally run tool that measures how strongly FAOSTAT variables move together, within a single domain and across domains, and presents the results so that a user can find, for any variable, the others most closely related to it. It is built to help FAO staff and analysts identify predictive variables for imputation and modelling, and to explore the structure of the FAOSTAT database.

Version 0.1.0.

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
- Six per-variable transforms: levels, log, growth, first difference (`diff`), within (two-way residuals), and rank.
- Pearson and Spearman methods.
- Aggregate-area exclusion (individual countries kept, regional and World totals excluded by default).
- Coverage controls: a minimum overlap for each pair and a minimum fill rate for each variable.
- Every coefficient reported with `n`, the number of shared country-year observations it rests on.
- A DuckDB correlation store with fast leaderboard and correlate-against-one queries.
- CSV and Excel export with full provenance attached to every row.
- Resilient data access: item-chunked API retrieval with a bulk-download fallback, a cache manifest, incremental refresh, and offline operation.

## How it works

A variable is the triple `(domain, element, item)`. Its observations are indexed by `(area, year)`. Two variables are correlated over the intersection of their `(area, year)` support, so every coefficient is a pooled panel correlation across many countries and many years at once. The engine builds a wide matrix (rows are country-year cells, columns are variables), applies the chosen transform and a global per-column standardisation, and computes pairwise-complete correlations through masked matrix algebra. The standardisation keeps intermediate sums small, which avoids the numeric overflow that raw production-scale values would otherwise cause.

---

## Understanding the correlations

### What is correlated

FAOSTAT reports each value for one country in one year. The Explorer treats every country-year cell as a single observation and computes one correlation per pair of variables, pooled across all the cells the two variables share. A coefficient therefore spans many countries and many years at once, rather than one figure per year. For a domain such as Crops and Livestock Products, a single correlation can rest on around two hundred countries across the years 1961 to 2024. Every coefficient is reported with `n`, the number of shared country-year cells it was computed on.

This pooling is deliberate. It lets the tool surface relationships that hold across the database broadly, which is what makes a predictor useful for filling gaps in many different countries and years.

### Why the transform matters

Pooling across years and countries introduces correlation that has nothing to do with a genuine relationship. Most FAOSTAT series trend upward, so any two rising series look correlated because both grow over time. Large countries produce large values for almost everything, so scale alone links unrelated variables across the cross-section. Under raw **levels**, these two effects can push a coefficient close to 1 where little real relationship exists.

The transform strips these effects away. As an illustration, wheat production and wheat area harvested in the QCL domain correlate as follows (figures from the QCL data, aggregate areas excluded; exact values depend on the pull):

| Transform | r |
|---|---|
| levels | 0.86 |
| growth | 0.96 |
| within | 0.34 |
| rank (Spearman) | 0.98 |

The **levels** figure of 0.86 is inflated: large wheat producers have both large area and large production, and both climb together over the decades. The **within** transform removes country size and shared year effects, and the coefficient settles at 0.34, the co-movement that remains once scale and trend are taken out. The relationship is real, and the raw figure overstates its strength. Choosing the transform, and seeing which one is active, is therefore central to reading any result.

### Reading a coefficient with confidence

Four signals, all shown in the app, let you judge whether a correlation is trustworthy:

1. **Overlap, `n`.** A coefficient resting on a few dozen shared cells is fragile, whatever its value. One resting on several thousand cells, drawn from many countries and years, reflects a broad and stable pattern.
2. **Consistency across transforms.** This is the strongest check. Rerun the pair under levels, growth, within, and rank. A relationship that stays strong across all of them is robust. One that is strong under levels and fades under within or growth was largely a trend or scale artefact.
3. **Pearson against Spearman.** Close agreement points to a steady, roughly linear relationship. A large gap points to outliers or a non-linear pattern that a single Pearson figure would misrepresent.
4. **The scatter.** Selecting a pair plots its country-year points. A tight, coherent cloud supports the coefficient. A plot that separates into several clouds, one per country with differing slopes, warns that the pooled figure is averaging over different behaviours, and the pair should be examined country by country.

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

`correlate` defaults to the `growth` transform and the `pearson` method, and excludes aggregate areas unless `--include-aggregates` is passed. Results are keyed by a hash of the scope, transform, method, and thresholds (min overlap, min variable coverage, aggregate exclusion, top-K), so re-running the same configuration reads from the store. Pass `--force` to rebuild after a data refresh.

**Refresh** re-pulls only domains whose cache is older than `--max-age-hours` (default 24), skipping those still fresh:

```powershell
.venv\Scripts\python.exe -m faostat_corr.cli refresh --domain QCL
```

**Launch the dashboard:**

```powershell
.venv\Scripts\streamlit.exe run src/faostat_corr/app/Home.py
```

## The dashboard

The **explorer** page (`Home.py`) ranks the variables most correlated with a chosen target, with controls for transform, method, minimum overlap, minimum variable coverage, and aggregate inclusion. The **leaderboard** page shows the strongest pairs across the store, filterable by domain, transform, method, and overlap, with a scatter for any selected pair rebuilt from that row's own stored settings. The **heatmap** page shows a correlation grid for a constrained variable set within one domain. Each page states its active settings, shows `n` alongside `r`, offers CSV and Excel export, and links to the "Understanding the correlations" section above for how to read a coefficient.

---

## Repository structure

```
faostat-corr-explorer/
├── README.md
├── LICENSE
├── .env.example
├── .gitignore
├── pyproject.toml
├── docs/
│   ├── architecture.md
│   └── build-prompt.md
├── src/faostat_corr/
│   ├── access/      # auth, catalogue, item-chunked and bulk fetch
│   ├── storage/     # cache, registry, DuckDB correlation store
│   ├── transform/   # transforms, filters, standardisation, wide matrix
│   ├── engine/      # masked correlation, blocked top-K
│   ├── app/         # Streamlit dashboard, rebuild, plotting, export
│   │   ├── Home.py              # correlate-against-one explorer (landing page)
│   │   └── pages/
│   │       ├── 1_Leaderboard.py
│   │       └── 2_Heatmap.py
│   └── cli.py       # build, correlate, refresh
├── tests/
├── data/            # local cache (gitignored)
└── verify_all.py    # end-to-end verification
```

## Data access and resilience

The primary route is the FAO Developer Portal REST API, authenticated with a Bearer token that the application retrieves and refreshes automatically. Full-domain requests are fetched item by item, because an unfiltered domain request is rejected by the server; List-aggregator item codes are excluded so no data is duplicated. When the API is slow or unavailable, the tool falls back to FAOSTAT's public bulk downloads, whose per-domain zip URLs it reads from FAOSTAT's own bulk index at `https://fenixservices.fao.org/faostat/static/bulkdownloads/datasets_E.json` — an unauthenticated JSON catalogue that keeps working even when the API or the auth service is down. If both routes fail, the build reports this and leaves the existing cache untouched, and the dashboard shows when each domain was last refreshed and from which source.

FAOSTAT data is provided under FAO's statistical database Terms of Use, which govern download and reuse.

## Operational notes

- The DuckDB correlation store is single-writer. Stop the dashboard before running `correlate`, so the store is not held open by two processes at once.
- A first full QCL build fetches several million rows and takes several minutes; subsequent runs use the cache.
- On Windows, prefer `.venv\Scripts\<tool>.exe` over the bare command for every project tool, which removes an entire class of "not recognised" errors when more than one Python is installed.

## Development

Run the test suite through the virtual environment:

```powershell
.venv\Scripts\python.exe -m pytest -v
```

The project ships a comprehensive automated suite (97 tests at the v0.1.0 hardening commit) plus `verify_all.py` for an end-to-end pass against live data.

## Implementation notes

Two corrections made during verification are worth recording, since both affected behaviour established in earlier work:

- **Base-URL handling in authentication** was corrected so that a second authentication in the same process no longer corrupts the request URL. This had silently broken the documented 401-recovery path since the first milestone, and surfaced only once the refresh command triggered a second authentication.
- **A degenerate-denominator guard** was added to the correlation algebra, for the case where a specific pair's shared overlap is constant even though neither variable is globally constant, which had produced non-finite coefficients on a small number of real pairs.

## Licence

Released under the MIT Licence; see [`LICENSE`](LICENSE). FAOSTAT data usage remains subject to FAO's Terms of Use.
