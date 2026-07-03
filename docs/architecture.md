# FAOSTAT Cross-Domain Correlation Explorer — Architecture

## 1. Purpose

A tool that ingests FAOSTAT data across one or many domains, computes correlations between variables both **within** a domain and **across** domains, and exposes the results through a dashboard. Two primary user journeys:

1. **Leaderboard** — browse the variable pairs with the highest correlations across the selected scope, filterable by domain, transform, method, and minimum coverage.
2. **Correlate-against-one** — select a target variable and receive a ranked list of the variables most correlated with it, to identify candidate predictors for imputation or modelling.

The application authenticates against the FAO API through the user's own Developer Portal credentials.

---

## 2. Core data model

### 2.1 What is a "variable"

A variable is the triple:

```
variable_id = (domain_code, element_code, item_code)
```

For example `(QCL, 2510, 15)` is "Crops and livestock products → Production → Wheat". Each variable is a panel series whose observations are indexed by:

```
observation_key = (area_code, year)
```

The value is the measured number for that variable in that country-year.

### 2.2 Alignment

Two variables are correlated over the **intersection** of their `(area, year)` support (pairwise-complete). Every correlation is reported with:

- `r` — the coefficient
- `n` — the number of shared observations it was computed on
- `method` — Pearson or Spearman
- `transform` — the series transform applied (see §3)

`n` is not decoration. For imputation, a variable correlated at r = 0.9 on 12 overlapping points is useless, whereas r = 0.7 on 4,000 points is valuable. The dashboard surfaces both.

### 2.3 Variable registry

A registry maps each `variable_id` to human-readable labels, unit, source domain, and coverage statistics (`n` countries, year range, fill rate). This drives search, display, and filtering.

---

## 3. Methodological design (the decisions that determine result quality)

### 3.1 The transform problem

Most FAOSTAT series trend upward and scale with country size. Correlating raw **levels** across the pooled panel inflates coefficients toward +1 through shared trend and shared scale, producing a leaderboard of spurious relationships. The transform is therefore a **first-class, user-selectable parameter**. Supported transforms, applied per variable before correlation:

| Transform | Definition | Use |
|---|---|---|
| `levels` | raw values | baseline; interpret with caution |
| `log` | natural log of positive values | tames scale, keeps trend |
| `growth` | year-on-year % change within country | removes common trend; good default for "predictive co-movement" |
| `diff` | first difference within country | removes trend without ratio instability at low bases |
| `within` | two-way residuals: demean by country and by year | isolates co-movement net of country size and global year effects |
| `rank` | rank-transform (feeds Spearman) | robust to non-linearity and outliers |

**Recommended default:** `growth` or `within`, with Spearman available as a robustness check. The app must make the transform visible and switchable, never silent.

### 3.2 Correlation methods

- **Pearson** on the chosen transform.
- **Spearman** implemented as Pearson on rank-transformed columns (average ranks for ties). Robust to monotonic non-linearity and to the heavy tails common in agricultural data.

### 3.3 Aggregate-area handling

FAOSTAT area lists mix individual countries with aggregates (regions, income groups, "World"). Including aggregates alongside member countries corrupts cross-sectional correlation (the aggregate co-moves mechanically with its members). Default behaviour: **exclude aggregate areas**, with an explicit toggle to include them for users who want region-level analysis. The area registry flags aggregate vs country using the M49 / FAO coding.

### 3.4 Coverage thresholds

- `min_overlap` — minimum shared `(area, year)` observations for a pair to be reported (default 30).
- `min_variable_coverage` — minimum fill rate for a variable to enter the matrix at all, to drop near-empty series.

### 3.5 Caveats surfaced in the UI

- With thousands of pairs, many high correlations arise by chance (multiple testing). Results are exploratory feature-selection aids, not confirmatory findings.
- Correlation is not causation and a high correlate is not guaranteed to be a good imputation predictor out of sample; coverage and stability matter.
- Value domains carry nominal-vs-real and currency effects; the transform choice partly mitigates this.

---

## 4. Scale management

### 4.1 The combinatorial reality

A single large domain (QCL) holds thousands of variables; the full catalogue across ~75 domains reaches tens of thousands. Full all-pairs is O(n²) and infeasible naively at catalogue scale. The design handles this three ways:

1. **Scoped builds** — the user selects a set of domains (and optionally element/item filters) for a build. Correlation is computed within that scope.
2. **Vectorised computation** — the correlation matrix is a single sequence of matrix products, not a pairwise loop.
3. **Blocking + top-K** — for large scopes, columns are processed in blocks and only the top-K correlates per source variable are persisted, bounding memory and storage.

### 4.2 Correlation as masked matrix algebra

Build the wide matrix `M` (rows = observation keys, columns = variables, `float32`, NaN for missing). Apply the transform. Pairwise-complete Pearson is then computed from five matrix products over a presence mask, rather than looping:

```
X    = transformed matrix, NaN → 0
Mask = 1 where present, 0 where NaN

n   = Maskᵀ · Mask                     # pairwise overlap counts
Sx  = Maskᵀ · X                        # pairwise Σx and (by symmetry) Σy
Sxx = Maskᵀ · (X·X)                    # pairwise Σx² and Σy²
Sxy = Xᵀ · X                           # pairwise Σxy

r   = (n·Sxy − Sx·Sxᵀ) /
      sqrt( (n·Sxx − Sx²) · (n·Sxxᵀ − Sxᵀ²) )

r[n < min_overlap] = NaN
```

This is fully vectorised and fast. **Correlate-against-one** is the single-vector version and returns instantly even on very large scopes. Spearman uses the same machinery on rank-transformed columns.

### 4.3 Memory envelope

- Common observation index ≈ 200 countries × ~65 years ≈ 13,000 rows.
- A 20,000-column `float32` matrix ≈ 1 GB — loads on a workstation; one-vs-all is a matrix–vector product.
- A full 20,000² result ≈ 1.6 GB — borderline but feasible; 50,000² needs blocking. Hence top-K persistence for the leaderboard and on-demand one-vs-all for the explorer.

---

## 5. Layered architecture

```mermaid
flowchart TB
    subgraph ACCESS[Access layer]
        AUTH[Auth manager<br/>token retrieval + refresh + 401 recovery]
        CAT[Catalogue reader<br/>domains, parameters, codes]
        FETCH[Data fetcher<br/>API primary + bulk-download fallback]
    end

    subgraph STORE[Storage layer]
        RAW[(Raw cache<br/>parquet, partitioned by domain)]
        REG[(Variable + area registry)]
        CORR[(Correlation store<br/>DuckDB / parquet)]
    end

    subgraph TRANSFORM[Transform layer]
        WIDE[Long to wide<br/>observation matrix]
        FILT[Filters<br/>aggregate areas, coverage]
        TRANS[Transforms<br/>levels/log/growth/diff/within/rank]
    end

    subgraph ENGINE[Correlation engine]
        MASK[Masked pairwise-complete<br/>Pearson / Spearman]
        ONE[One-vs-all fast path]
        TOPK[Blocked top-K builder]
    end

    subgraph APP[Application layer]
        LEAD[Leaderboard view]
        EXPL[Correlate-against-one explorer]
        HEAT[Within-domain heatmap]
        EXP[Export CSV / Excel]
    end

    ORCH[Orchestration / CLI<br/>build + incremental refresh]

    AUTH --> FETCH
    CAT --> FETCH
    FETCH --> RAW
    CAT --> REG
    RAW --> WIDE --> FILT --> TRANS
    TRANS --> MASK
    TRANS --> ONE
    MASK --> TOPK --> CORR
    REG --> ENGINE
    CORR --> LEAD
    CORR --> HEAT
    ONE --> EXPL
    REG --> APP
    LEAD --> EXP
    EXPL --> EXP
    ORCH --> FETCH
    ORCH --> ENGINE
```

---

## 6. Component detail

### 6.1 Access layer
- **Auth manager** — retrieves a Bearer token from the user's credentials, holds it for its 60-minute lifespan, and re-authenticates transparently on a 401. Credentials come from environment variables, never hardcoded and never logged. The Python `faostat` package (v2.0.1) implements the new authentication, so it is the recommended client; `set_requests_args(username=..., password=...)` handles token retrieval, and `token=...` supports the manual path.
- **Catalogue reader** — `list_datasets`, `list_pars`, `get_par` to enumerate domains, parameters, and code lists that build the registry.
- **Data fetcher** — per-domain pulls. **API primary** for targeted and metadata pulls; **bulk-download fallback** for full-domain ingestion, which is faster and more resilient when the API is slow or rate-limited. This mirrors the resilience pattern already used in the R toolkit.

### 6.2 Storage layer
- **Raw cache** — parquet partitioned by domain, with a manifest recording pull timestamps and source (API vs bulk) for incremental refresh and offline operation.
- **Registry** — variables and areas with labels, units, coverage stats, and aggregate flags.
- **Correlation store** — DuckDB is the recommended engine: it queries large correlation tables fast, answers "top correlates of X" with a simple SQL filter, and needs no server. Parquet is a lighter alternative.

### 6.3 Transform layer
Reshapes long data to the wide observation matrix, applies aggregate-area and coverage filters, then applies the selected transform and standardisation.

### 6.4 Correlation engine
Implements §4.2 for Pearson and Spearman, the one-vs-all fast path for the explorer, and the blocked top-K builder for the leaderboard. Results are keyed by a hash of `(scope, transform, method, thresholds)` so a given configuration is computed once and cached.

### 6.5 Application layer
See §8.

### 6.6 Orchestration
A CLI that runs a full build (ingest → matrix → correlate → persist) and incremental refreshes that re-pull only stale domains. Suits scheduled or manual runs.

---

## 7. Technology stack

**Recommended (concrete):** Python, with `faostat` for access, pandas + NumPy for the engine, DuckDB for the correlation store, and **Streamlit** for the dashboard. NumPy and DuckDB carry the numerics cleanly and all dependencies ship Windows wheels, which avoids the compiled-dependency friction encountered previously.

**Alternative:** R Shiny, given the existing production Shiny app and its direct REST + OAuth integration. The layer design is language-neutral; the correlation algebra ports directly to R matrix operations, and `data.table` plus `fst` cover the engine and cache. A separate R-targeted prompt can be produced on request.

**Secrets:** environment variables (`FAOSTAT_USERNAME`, `FAOSTAT_PASSWORD`, or `FAOSTAT_TOKEN`) loaded from a `.env` excluded from version control. Tokens are never printed or logged.

---

## 8. Dashboard specification

- **Leaderboard** — sortable, filterable table of top variable pairs. Filters: source domain, target domain, transform, method, `min_overlap`. Each row shows both labels, `r`, `n`, and both domains. Clicking a pair opens a scatter of the two transformed series and a country-year overlay.
- **Correlate-against-one** — a searchable variable picker, then a ranked list of correlates with `r` and `n`, a scatter for the selected correlate, and a time-series overlay. This is the core imputation-support view.
- **Within-domain heatmap** — a correlation heatmap for a single chosen domain.
- **Configuration panel** — transform, method, thresholds, aggregate-area toggle; changing these recomputes from cache where available.
- **Export** — CSV and Excel of any visible table, with timestamped filenames.

---

## 9. Resilience and caching

- **API → bulk fallback** — if the API is unavailable or rate-limited, fall back to bulk domain downloads.
- **Offline mode** — if both are unavailable, operate on the cached parquet so the dashboard stays usable.
- **Incremental refresh** — re-pull only domains whose manifest timestamp is older than a threshold.
- **Correlation cache** — configuration-hashed results avoid recomputation.

---

## 10. Repository structure

```
faostat-corr-explorer/
├── README.md
├── .env.example
├── pyproject.toml
├── src/faostat_corr/
│   ├── access/         # auth, catalogue, fetcher (API + bulk)
│   ├── storage/        # cache, registry, correlation store
│   ├── transform/      # wide matrix, filters, transforms
│   ├── engine/         # masked correlation, one-vs-all, top-K
│   ├── app/            # Streamlit dashboard
│   └── cli.py          # build + refresh entry points
├── tests/
└── data/               # gitignored cache
```

---

## 11. Phased delivery

1. **Slice** — auth + fetch one domain to cache + wide matrix + Pearson one-vs-all + a minimal explorer page. Prove the path end to end.
2. **Engine** — masked pairwise-complete matrix correlation, Spearman, transforms, thresholds, aggregate handling.
3. **Scale** — blocked top-K, DuckDB store, cross-domain scope, leaderboard.
4. **Resilience** — bulk fallback, incremental refresh, offline mode.
5. **Polish** — heatmap, exports, config-hash caching, README and verification checklist.

This ordering delivers a working, testable slice first and extends it iteratively.
