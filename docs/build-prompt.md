# Coding-Agent Prompt — FAOSTAT Cross-Domain Correlation Explorer

> Paste the block below into Claude Code or Codex. It is written to be built as a working slice first, then extended, so run it milestone by milestone rather than expecting the whole app in one pass.

---

## Context

Build a Python application that ingests FAOSTAT data across one or many domains, computes correlations between variables within and across domains, and presents the results in a Streamlit dashboard. The goal is to help a data analyst identify the most predictive variables for imputation and modelling.

A **variable** is the triple `(domain_code, element_code, item_code)` — e.g. `(QCL, 2510, 15)` is Production of Wheat in the Crops and Livestock Products domain. Each variable's observations are indexed by `(area_code, year)`. Two variables are correlated over the intersection of their `(area, year)` support.

Access is through the FAO API using the analyst's own Developer Portal credentials. Use the `faostat` PyPI package (v2.0.1), which implements the current Bearer-token authentication.

## Objective

Deliver a modular, Windows-friendly application with:
1. A **leaderboard** of the highest-correlation variable pairs across the selected scope.
2. A **correlate-against-one** explorer: pick a variable, get a ranked list of its strongest correlates.

## Stack and constraints

- Python 3.11+. Dependencies must ship Windows wheels; avoid anything needing a local C++ toolchain. Use `faostat`, `pandas`, `numpy`, `duckdb`, `pyarrow`, `streamlit`, `python-dotenv`.
- Credentials from environment variables `FAOSTAT_USERNAME` and `FAOSTAT_PASSWORD` (or `FAOSTAT_TOKEN`), loaded from a `.env` that is gitignored. Never hardcode, print, or log credentials or tokens. Provide a `.env.example`.
- Cache all downloaded data locally as parquet; the dashboard must work offline against the cache.
- Timestamped output filenames, a comprehensive `README.md`, and a verification checklist are required deliverables.

## Repository structure

```
faostat-corr-explorer/
├── README.md
├── .env.example
├── pyproject.toml
├── src/faostat_corr/
│   ├── access/     # auth, catalogue, fetcher (API + bulk fallback)
│   ├── storage/    # parquet cache, variable/area registry, DuckDB correlation store
│   ├── transform/  # long→wide matrix, filters, transforms
│   ├── engine/     # masked correlation, one-vs-all, blocked top-K
│   ├── app/        # Streamlit dashboard
│   └── cli.py      # build + refresh entry points
├── tests/
└── data/           # gitignored cache
```

## Data model

- `variable_id = (domain_code, element_code, item_code)`; observation key `(area_code, year)`.
- Build a **variable registry** and an **area registry** from `faostat.list_datasets`, `faostat.list_pars`, and `faostat.get_par`. The area registry must flag aggregate areas (regions, income groups, World) versus individual countries, using the M49 / FAO coding.
- Every stored correlation carries: `var_a`, `var_b`, `r`, `n` (overlap count), `method`, `transform`, `domain_a`, `domain_b`.

## Correlation engine (implement exactly this)

Build a wide matrix `M` (rows = observation keys, columns = variables, `float32`, NaN for missing) after applying the selected transform. Compute **pairwise-complete** correlation via masked matrix products — do not loop over pairs:

```
X    = transformed matrix with NaN replaced by 0
Mask = 1.0 where present, 0.0 where NaN

n   = Mask.T @ Mask                      # pairwise overlap counts
Sx  = Mask.T @ X                         # pairwise Σx (and Σy by symmetry)
Sxx = Mask.T @ (X * X)                   # pairwise Σx² (and Σy²)
Sxy = X.T @ X                            # pairwise Σxy

num = n * Sxy - Sx * Sx.T
den = sqrt((n * Sxx - Sx**2) * (n * Sxx.T - (Sx.T)**2))
r   = num / den
r[n < min_overlap] = NaN
```

- **One-vs-all** is the single-vector version of the above and must return quickly on large scopes; this powers the explorer.
- **Spearman** is Pearson applied to rank-transformed columns (average ranks for ties, NaNs preserved).
- **Blocked top-K**: for large scopes, process columns in blocks and persist only the top-K correlates per source variable, so memory and storage stay bounded. Write results to DuckDB.
- Cache correlation results keyed by a hash of `(scope, transform, method, thresholds)`.

## Transforms (user-selectable, never silent)

Per variable, before correlation: `levels`, `log`, `growth` (year-on-year % change within country), `diff` (first difference within country), `within` (residuals after demeaning by country and by year), `rank`. Default to `growth`. Expose the transform in the UI and recompute on change.

## Filters and thresholds

- Exclude aggregate areas by default, with a toggle to include them.
- `min_overlap` (default 30) drops thin pairs; `min_variable_coverage` drops near-empty variables.
- Always display `n` next to every `r`.

## Access and resilience

- **Auth manager**: obtain the Bearer token via `faostat.set_requests_args(username=..., password=...)`, hold it for its ~60-minute lifespan, and re-authenticate transparently on a 401.
- **Fetcher**: API primary for catalogue and targeted pulls; **bulk-download fallback** for full-domain ingestion and when the API is slow or rate-limited. If both fail, operate on the cache.
- Record pull timestamp and source in a cache manifest to support incremental refresh (re-pull only stale domains).

## Dashboard (Streamlit)

1. **Leaderboard** — filterable, sortable table of top pairs (filters: source domain, target domain, transform, method, `min_overlap`); each row shows both labels, `r`, `n`, both domains; clicking a row shows a scatter of the two transformed series.
2. **Correlate-against-one** — searchable variable picker → ranked correlates with `r` and `n` → scatter plus a country-year time-series overlay for the selected correlate.
3. **Within-domain heatmap** for a single chosen domain.
4. **Config panel** — transform, method, thresholds, aggregate toggle.
5. **Export** — CSV and Excel of any visible table, timestamped filenames.

## Guardrails to surface in the UI

Note briefly that results are exploratory: many high correlations across thousands of pairs occur by chance, correlation is not causation, and a strong correlate is a candidate predictor rather than a guaranteed one — coverage (`n`) and stability matter for imputation.

## Build order (do these as separate milestones, pausing after each)

1. **Slice**: auth + fetch one domain (e.g. QCL) to parquet cache + build wide matrix + Pearson one-vs-all + a minimal explorer page. Verify end to end before extending.
2. **Engine**: masked pairwise-complete matrix correlation, Spearman, all transforms, thresholds, aggregate handling.
3. **Scale**: blocked top-K, DuckDB store, multi-domain scope, leaderboard.
4. **Resilience**: bulk fallback, incremental refresh, offline mode.
5. **Polish**: heatmap, exports, config-hash caching, README, verification checklist.

## Definition of done

- `README.md` with setup, `.env` configuration, a numbered run procedure, a troubleshooting section, and a verification checklist.
- CLI commands to build and to refresh.
- Tests covering the correlation algebra against a known reference (e.g. agreement with `numpy.corrcoef` on a small dense matrix, and correct pairwise-complete `n` counts with injected NaNs).
- The dashboard runs offline against the cache.
- No credential or token is ever printed or logged.
```

---

**When running this**: start by asking the agent to implement Milestone 1 only, confirm the end-to-end slice works against your own credentials, then proceed. If you would rather build on your existing R Shiny stack, request an R-targeted version of this prompt.
