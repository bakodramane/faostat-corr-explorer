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
| `growth` | year-on-year % change within country | removes common trend; can be dominated by a small prior-year base |
| `logdiff` | year-on-year log difference within country | removes common trend; symmetric and bounded, unlike `growth` - the default (v0.2.0, review item A2) |
| `diff` | first difference within country | removes trend without `growth`'s low-base ratio instability |
| `within` | two-way residuals: demean by country and by year (exact two-way demeaning via alternating projections, v0.2.0 - see below) | isolates co-movement net of country size and global year effects |
| `within_log` | `within`, applied to log-transformed values (v0.2.0) | as `within`, but avoids large producers dominating residual variance |
| `rank` | rank-transform (feeds Spearman) | robust to non-linearity and outliers |

**Recommended default:** `logdiff` or `within_log`, with Spearman available as a robustness check. The app must make the transform visible and switchable, never silent.

**Winsorisation** (v0.2.0, review item A2): any transform's output can optionally be clipped at each column's own `[limit, 1-limit]` quantiles (computed from that column's own non-missing values) before correlating, default limit `0.01`. This bounds how much a single extreme cell - most often produced by `growth` at a small prior-year base, but possible after any transform - can dominate that column's variance once standardised, and therefore how much it alone can drive a pairwise coefficient. `limit = 0` disables it. Applied after the transform and before ranking (for Spearman), so it composes with every transform and with both methods.

**Exact two-way demeaning** (v0.2.0, review item A3): `within` and `within_log` compute their residual by alternating projections - subtract the current area-group mean, then the current year-group mean, repeat until the largest remaining change is below a small tolerance or 50 rounds - rather than the textbook closed form `x_it - mean_i - mean_t + grand_mean`. That closed form is exact only for a *balanced* panel (every area-year cell present); FAOSTAT panels are unbalanced (countries start and stop reporting in different years), and on an unbalanced panel the closed form leaves the residual with nonzero area and year means. Alternating projections converges to the residual that is mean-zero within every area and every year simultaneously - the correct two-way within-transformed residual for both balanced and unbalanced panels - and reduces to the closed form's own answer when the panel happens to be balanced.

**Column independence**: each column's within residual depends only on that column's own non-missing cells, bit for bit. The demeaning runs in float64 with explicit `np.bincount` group sums (missing cells contribute an exact 0.0) and per-column convergence, rather than pandas' groupby mean with one shared stopping rule. This keeps `rebuild_pair_series` (two variables) and `rebuild_transformed_matrix` (whole catalogue) identical under Spearman, whose ranking breaks analytically tied residuals on round-off: under pandas 3.x a float32 groupby mean returns float64 for a NaN-free column but float32 for one with any NaN, so rows contributed by *other* variables used to change a column's precision, and a slow-converging column used to give every other column extra rounds. Residuals at or below a column's relative convergence tolerance (1e-6 x that column's own standard deviation) are then rounded to exactly zero, since they are within the accuracy the loop works to: analytically tied cells (such as an area lying exactly on the panel's trend) become exact ties and share an average rank under Spearman instead of being ordered by leftover error. The absolute 1e-6 floor used for convergence is deliberately left out of this threshold, so a variable on a very small scale keeps its residuals.

### 3.2 Correlation methods

- **Pearson** on the chosen transform.
- **Spearman** implemented as Pearson on rank-transformed columns (average ranks for ties). Robust to monotonic non-linearity and to the heavy tails common in agricultural data. Each column is ranked once, over its own whole extent, before the masked pairwise-complete machinery slices the result to a specific pair's shared overlap - an approximation, traded for the speed of reusing Pearson's own single-pass machinery rather than re-ranking per pair, that matches an exact Spearman closely when a pair's overlap is close to each variable's full extent and can drift when the overlap is a small, uneven subset of either one's range (v0.2.0, review item C). The dashboard's detail panel for a selected pair also computes the exact value (ranked fresh within just that pair's overlap) for comparison.

### 3.3 Aggregate-area handling

FAOSTAT area lists mix individual countries with aggregates (regions, income groups, "World"). Including aggregates alongside member countries corrupts cross-sectional correlation (the aggregate co-moves mechanically with its members). Default behaviour: **exclude aggregate areas**, with an explicit toggle to include them for users who want region-level analysis. The area registry flags aggregate vs country using the M49 / FAO coding.

### 3.4 Coverage thresholds

- `min_overlap` — minimum shared `(area, year)` observations for a pair to be reported (default 30).
- `min_variable_coverage` — minimum fill rate for a variable to enter the matrix at all, to drop near-empty series.

### 3.5 Caveats surfaced in the UI

- With thousands of pairs, many high correlations arise by chance (multiple testing). Results are exploratory feature-selection aids, not confirmatory findings.
- Correlation is not causation and a high correlate is not guaranteed to be a good imputation predictor out of sample; coverage and stability matter.
- Value domains carry nominal-vs-real and currency effects; the transform choice partly mitigates this.

### 3.6 Relationships by definition (v0.2.0, review item A4)

Some of the strongest pairs in a leaderboard are related by construction rather than by any genuine co-movement, and crowd out informative pairs from a bounded top-K. In the 60-domain store built on 2026-11-30, about 4,500 distinct pairs had |r| ≥ 0.999 and the original three rules flagged none of them. The rules were widened (Unreleased) after reviewing those pairs, and every rule is still checked against the element and item *label* text in the cached data rather than numeric codes:

- **identity** - same domain, same item, two elements that are definitionally linked. Element families: production, area or animal numbers and yield; food quantity and its calorie, protein and fat equivalents; the emission inventory chain (stocks, area, energy use or fertilizer use → nitrogen → emissions, intensities and shares); value, quantity and unit-value trade indices; an estimate and its confidence bounds; population totals and their components; and domestic supply or residuals against each supply and utilization component. Two elements are also linked when their labels match after removing units, currencies and price bases (`Gross Production Value (constant 2014-2016 thousand I$)` and `(… US$)`, `Producer Price (LCU/tonne)` and `Producer Price Index`), or when one is the other with a per-capita, per-area, share or ratio qualifier (`Area` and `Area per capita`). Two nutrient supplies of one food group (`Iron supply | Vegetables` and `Zinc supply | Vegetables`) are identities too.
- **same_item** - the same item in two domains: the same code and label, or labels that match word for word under different codes (`Beverages, Alcoholic` and `Alcoholic Beverages`). A coincidental code collision with a different label is never flagged.
- **nested_item** - one item contains, splits or is derived from the other, in one domain or across two: an aggregate and its component (`Swine` and `Swine, market`, `Camels` and `Camels and Llamas`), a crop and its by-product (`Wheat` and `Bran of wheat`), qualified forms of one head item (`Swine, breeding` and `Swine, market`), products FAOSTAT estimates from the same animal, milk, grain or oilseed with fixed factors (`Meat of camels` and `Edible offals of camels`, `Flour of triticale` and `Bran of triticale`), or one series split by month or sex (`Afghani | March` and `Afghani | April`). Across domains, a match resting only on a word found in many item labels (`Food`) does not count.
- **derived_domain** - one domain compiled from another for the same item (matching code, or related labels): QV and QI from QCL, EK, EMN and GLE from QCL livestock stocks, GCE from QCL, EI from QCL and the emission domains, FBS from SCL, TI from TCL.
- **near_identical** - no label rule applies but |r| ≥ 0.999 (`NEAR_IDENTICAL_ABS_R`). Independent measurements do not agree to three decimals across hundreds of country-years; such a pair is almost always a unit conversion, a duplicate series or a fixed-share split the label rules cannot see. Assigned only where r is known.

`engine.relationships.classify_pair` returns one of these classes or `none`, from a lookup built once per build (`build_relationship_lookup`) over whichever domains are in scope. The lookup caches its label parsing and pair decisions, so classifying the half-million distinct pairs of the full store takes about two seconds. `engine.topk.build_topk_blocks` applies this before top-K selection: `mechanical="exclude"` (the default) sets a classified pair's `r` to `NaN` before ranking, so the freed slot goes to the next-best genuinely unrelated pair; `mechanical="tag"` keeps it, ranked as normal, with its class recorded in the store's `relationship` column.

A store keeps the class its build's classifier gave each pair, so a store built with older rules lists many related pairs as `none`. The Leaderboard therefore classifies every row again with the current rules when it loads (`storage.correlation_store.classified_leaderboard`), keeping any class the store already recorded. With "hide pairs related by definition" ticked, it skips |r| ≥ 0.999 in SQL and reads further pages until it has the requested number of unrelated rows. `faostat-corr reclassify` writes the current classes into the store itself (`storage.correlation_store.reclassify_config`), per configuration, from the labels of the domains that configuration covers, so exports and direct queries carry them too; like the Leaderboard it keeps stored flags unless `--replace` is given. Rebuilding the store with `correlate --force` is still worthwhile: in an `exclude`-mode build, the pairs the older rules missed took top-K slots that informative pairs can now fill. The explorer and heatmap classify their pairs live, so they always use the current rules.

### 3.7 Data vintage and build provenance (v0.2.0, review item C)

Every build records, alongside its `config_hash`, which pull of each in-scope domain (`pulled_at` from the cache manifest) it was computed from, the installed package version, a build timestamp, and (v0.3.0, review item B6) the `mechanical` setting it ran with. `config_hash` alone answers "has this exact configuration been built", but not "was it built from the data that is in the cache *now*" - after an incremental `refresh` moves a domain's manifest entry on, a configuration that still matches on scope/transform/method/thresholds would otherwise keep serving the old build indefinitely, since nothing about the hash changed. `cli.correlate` compares a stored configuration's recorded vintage against the current manifest before trusting a hash match, and rebuilds automatically when the cache has moved on, without requiring `--force`. The leaderboard shows a configuration's build time and warns when its recorded vintage no longer matches the current cache, for the same reason surfaced in the CLI. `mechanical` (`exclude`/`tag`) has been part of `config_hash` since v0.2.0 but was not itself a stored column until v0.3.0 - without it, a build's own mechanical-pair setting could not be recovered from a `config_hash` alone (short of re-hashing every combination), which the export's `About` sheet needs to state plainly (§8).

### 3.8 Overlap diagnostics and uncertainty (v0.3.0, review item A5)

`r` and `n` alone can hide that a coefficient rests on a handful of countries reporting many years each, rather than a broad cross-section - a materially weaker basis for a pooled correlation even at a respectable `n`. For each candidate in the explorer's ranked list, `engine.correlate.one_vs_all_ranked` additionally computes:

- `n_areas`/`n_years` - the distinct countries/years within the pair's shared overlap. Computed via an indicator-matrix product rather than a loop: form the overlap mask (target present AND candidate present, observations × candidates), left-multiply by an areas × observations (or years × observations) 0/1 indicator matrix to get area-by-candidate (or year-by-candidate) presence counts, then count each column's non-zero entries.
- `year_min`/`year_max` - the overlap's calendar extent.
- A 95% confidence interval for `r`, via the Fisher z-transform with `n_eff = n_areas` (`engine.significance.fisher_z_interval`) - deliberately the more conservative of `n_areas`/`n`, since FAOSTAT cells cluster by country rather than behaving as independent draws. Left blank where `n_eff <= 3` (the z-transform's standard error is undefined at `n_eff <= 3`, and any interval below that is too wide to be informative regardless).
- A Benjamini-Hochberg flag at 5% false discovery rate (`engine.significance.benjamini_hochberg_flags`) across the p-values of every candidate shown in the same ranked list - a screening aid for the multiple-testing problem inherent in ranking many simultaneous candidates, not a confirmatory per-pair test.

Both the CI and the BH procedure are implemented against Python's standard library (`math.erf` for the normal CDF) rather than scipy, matching the rest of the engine's zero-scipy-dependency stance (§3.2's Spearman note; §7).

### 3.9 Gap-coverage score (v0.3.0, review item B1)

A strong correlate is only useful for imputation if it is actually populated where the target is missing. `engine.coverage.gap_coverage` measures this directly, on the *raw, untransformed* presence pattern (an imputer needs the candidate's actual level, not whatever a transform happens to leave non-NaN at a given cell):

- `target_missing_n` - cells where the target is missing, restricted to the target's own eligible scope: countries where it has at least one observation, and years from its own first reported year to the cache's last year. A country the target never reports for, or a year before it starts, is not a "gap" - it was never in scope for the target to begin with.
- `gap_fill_n`/`gap_fill_share` - of those eligible missing cells, how many/what share the candidate is present for.
- `gap_fill_recent_share` - the same share restricted to the most recent five years of the grid, since a predictor's *current* coverage often matters more for imputation than its coverage decades ago.
- `imputation_score = |r| × gap_fill_share` - a heuristic ranking aid combining strength of relationship with practical usability as a predictor, not a validated score.

Shown as four sortable columns in the explorer, alongside `r`/`n` and the diagnostics from §3.8, and included in every export (§8).

### 3.10 Region, year, and area-group scoping (v0.4.0, extended v0.5.1, review item B4)

`transform.filters.filter_by_year_range`/`filter_by_area_codes` narrow the (area, year) grid before anything else - a row filter applied at the same point as aggregate-area exclusion and coverage filtering (§3.3/§3.4), so the per-variable property (§2.2) holds and a year-on-year transform (`logdiff`/`growth`/`diff`) still loses the scoped window's own first year (it needs a prior year to difference against, and this filter has, by construction, removed any earlier one). A custom area scope comes from a CSV of area codes (`transform.filters.read_area_codes_csv`, shared between the CLI's `--areas-file` and the app's file-uploader widget, since `pandas.read_csv` accepts a path or a file-like buffer identically). `year_from`/`year_to`/`area_scope` are part of `compute_config_hash` and new store columns, `NULL` for a pre-v0.4.0 row exactly like every other provenance column (§3.7).

**Area-group membership** (a named region, income group, or other FAO-defined group) is implemented as *resolving a group to its member area codes*, not as a separate filter: `transform.filters.area_codes_for_group` reads a FAOSTAT Country-Group CSV ("Country Group Code", "Country Group", "Country Code" - the schema FAO publishes region/group membership under, confirmed directly by the maintainer since this environment's network policy blocks fetching or verifying it live) and returns the member area codes for one named or coded group, which then flows through `filter_by_area_codes` exactly like a hand-supplied custom list. `transform.filters.list_area_groups` lists the distinct groups a file carries (for the app's selectbox); both raise a clear error naming what's wrong (a missing required column, or an unmatched group name against the groups actually present) rather than silently returning nothing - a country genuinely belongs to several groups at once (its region, an income group, and a catch-all like "World"), so an empty result from a genuine group name would otherwise be indistinguishable from a mistyped one. Both are supplied by upload rather than bundled or auto-fetched in this release, since this environment cannot verify FAO's file against a live source; the CLI's `--area-group-file`/`--area-group` and the app's second sidebar radio option ("Named region/group") are otherwise on equal footing with the plain custom-list path, sharing every downstream pipeline (`compute_config_hash`, the store, `app/rebuild.py`) with no changes needed there, since `area_codes` was already the common substrate.

### 3.11 Out-of-sample backtest (v0.4.0, review item B3)

`engine.backtest.run_backtest` is a simple, transparent benchmark for whether a candidate could actually stand in for a missing target value - distinct from, and much simpler than, the imputation methods FAO's production systems use. Operates on raw, untransformed levels throughout (a ratio or log-linear prediction is only meaningful in the variables' own units), with two holdout schemes (a fixed-seed random 10% of the target's observed cells; each country's own last three observed years), two models fitted on training cells only (a per-country ratio model, and a per-country log-linear model on `ln(target)` vs `ln(predictor)`, each falling back to one pooled fit below three training points for that country), and the baselines applicable to the scheme (carry-forward always; linear interpolation for the random scheme; a per-country linear trend for the last-years scheme, since interpolation has no later training point to interpolate towards there). Reports MAE, median absolute percentage error, and coverage (the share of holdout cells the method produced any prediction for) per method.

### 3.12 Residual-based validation (v0.4.0, review item B5)

`engine.residuals.compute_residuals` fits a robust (Theil-Sen) line on the selected pair's transformed values - per country where it has at least 8 shared points, one pooled line otherwise, the same fallback shape as §3.11's models - and lists the 25 country-years with the largest residual standardised by one *global* median absolute deviation (so the ranking is comparable across countries). Theil-Sen (the median of all pairwise slopes, sampled once full pairwise enumeration would be too costly) is robust to outliers by construction, unlike OLS's mean-based sensitivity to exactly the points this feature exists to find. Standardisation falls back to the standard deviation when the MAD itself is 0 but real spread exists (a near-perfect fit with a handful of true outliers has exactly this shape). A data-quality screening aid, not a claim that a flagged point is wrong - highlighted on the detail panel's scatter (`app.plotting.residual_highlighted_scatter`) and downloadable as a CSV named for data review.

### 3.13 Per-country correlation spread (v0.4.0, review item A6)

A pooled `r` can be dominated by a handful of large countries, or hold up unevenly across the panel - `engine.country_spread` measures this directly: `per_country_correlations` computes Pearson `r` separately within each country with at least 8 shared points, and `summarize_country_spread` reports the median, interquartile range, the share of qualifying countries whose own `r` shares the pooled `r`'s sign, and how many countries contributed. Computed only for the target's top 50 candidates (`country_spread_table`) - this per-country breakdown costs far more than the ranking itself, for a screening aid most candidates beyond the top 50 will never be looked at closely.

### 3.14 Lagged predictors (v0.4.0, review item A7)

`transform.transforms.lag_matrix` shifts every column so row (area, year) holds the original value at (area, year − lag), built on `_previous_year_values` generalised from its year-on-year transforms' own fixed lag of 1. The explorer applies this to every column *except* the target's own (restored to unlagged after shifting), then runs the unmodified §4.2 one-vs-all machinery - so the target's real values are correlated against each candidate's lagged ones without any change to the ranking engine itself. Explorer-only (a "Candidate lag" selector, 0-3 years); never used for the correlation store's own top-K build. Since v0.9.0 the lag applies to the whole page through `transform.transforms.lag_candidates` (which keeps raw levels in float64): raw-presence gap coverage (a candidate present at t − lag covers a target gap at t), official share, the per-country spread columns, the backtest (`run_backtest(lag=)`), and the pair inspector (`rebuild_pair_series(lag=)`, lagging the candidate after transform, winsorisation and ranking, exactly as the ranked list does).

### 3.15 Store export (v0.4.0, review item B7)

`storage.correlation_store.export_store_to_parquet` writes the store - optionally narrowed to one `config_hash` - to a parquet file via DuckDB's own `COPY ... TO ... (FORMAT PARQUET)`, so the export streams through DuckDB without ever materialising the whole table as a pandas DataFrame in this process. `faostat-corr export-store --out PATH [--config-hash HASH]` is the CLI entry point; `docs/r_example.R` reads the result with R's `arrow` package.

### 3.16 Observation flags (v0.5.0, review item A1)

FAOSTAT tags every reported cell with a one-letter Flag recording its provenance. `transform.flags.classify_flag` buckets each of the twelve documented codes into `official` (`A`, and blank - which predates flagging), `estimated_or_imputed` (`E`/`F`/`I` - a value FAO or a receiving agency derived rather than directly observed), or `other` (everything else: missing-value markers, a time-series break, a provisional or low-reliability figure, or an external-organisation figure) - the module docstring records the reasoning for each code, including the one genuinely debatable call (`P`, provisional). An unrecognised code classifies as `other` and logs once, rather than raising, since FAOSTAT's own flag list is not guaranteed stable.

`transform.flags.filter_by_flag` is a row filter at the same point as year/area scoping (§3.10) - after aggregate-area exclusion, before the coverage filter - so the per-variable property (§2.2) holds and a correlation partly reflecting FAO's own derivation rule (e.g. production from an assumed yield) can be checked directly by excluding the cells that rule produced. `"all"` (the default) is a no-op even against a cache with no Flag column at all, so a store or explorer session predating this feature is unaffected; `"exclude_estimated"`/`"official_only"` require a Flag column and raise a clear error otherwise, naming the fix (`faostat-corr build`/`refresh`). `flag_filter` is part of `compute_config_hash` and a new store column, `NULL` for a pre-v0.5.0 row like every other provenance column (§3.7).

The `official_share` diagnostic (`engine.correlate.official_share_one_vs_all`) extends the §4.2 masked-matrix-algebra style to a second matrix: given `official_matrix`, a 1.0/0.0/NaN indicator built by `transform.wide.build_official_matrix` cell-for-cell aligned with the value matrix (1.0 where a cell's Flag classifies as official, NaN wherever the value matrix itself is NaN), the share of a candidate's pairwise-complete overlap with the target that is official on both sides is `(O_target)ᵀ · O_candidate / n` - the same `n` `correlate_one_vs_all` itself returns. Built on raw levels (a Flag describes one raw observation, not a transformed value), so for a differenced transform (`logdiff` etc.) this is a proxy for the cells actually feeding a transformed correlation, not an exact per-cell match - documented at both call sites. The explorer joins it into the ranked list by `variable_id`, the same pattern gap-coverage (§3.9) already uses for a raw-level diagnostic alongside a transformed-matrix ranking.

The API fetch path (`access.fetcher._fetch_one`) previously never requested Flag data at all (the `faostat` package's `show_flags` defaults to `False`); it is now requested and normalised (`_normalize_flag_column`) into every returned frame, matching the bulk-download path, which already carried a Flag column but previously discarded it (`RAW_COLUMNS` didn't include it). This environment's network policy blocked reaching FAOSTAT directly throughout development, so the exact API response's Flag column label is inferred (matching the bulk path's confirmed `"Flag"` header) rather than live-verified; `_normalize_flag_column` raises a clear error naming the columns actually present if this turns out wrong, rather than silently mis-tagging data.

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

**Precision (v0.2.0, review item C):** standardisation keeps the *global* per-column sums above from overflowing float32, but does not on its own prevent *cancellation* in the `n·Sxy − Sx·Sy` form: a specific pair's pairwise-complete subset can still sit far from the columns' global means (an outlier-heavy transform, or simply an uneven subset), and with `n` in the thousands, subtracting two similar-magnitude float32 sums there can lose the underlying signal entirely. The five products above (`n`, `Sx`, `Sy`/`Sx` by symmetry, `Sxx`, `Syy`/`Sxx` by symmetry, `Sxy`) are accumulated in float64 for exactly this case, at the cost of the transient block-vs-full arrays this step itself holds - never the input matrix, and never the stored result, both of which stay float32.

### 4.3 Memory envelope

- Common observation index ≈ 200 countries × ~65 years ≈ 13,000 rows.
- A 20,000-column `float32` matrix ≈ 1 GB — loads on a workstation; one-vs-all is a matrix–vector product.
- A full 20,000² result ≈ 1.6 GB — borderline but feasible; 50,000² needs blocking. Hence top-K persistence for the leaderboard and on-demand one-vs-all for the explorer.
- The float64 accumulation above roughly doubles the transient peak of one block's own intermediate products during that step specifically (`block_size * n_vars * 8 bytes`, not `* 4`), not the stored top-K result or the input matrix, both of which are unaffected.
- The float64 copies of the right-hand matrix are made one column chunk at a time (`chunk_bytes`, default 256 MB per copy), never for the whole matrix at once.
- Measured at full-catalogue scale (49 domains, 35,084 country-years x 22,409 variables, 3.1 GB float32): the per-domain load (§6.3) peaks at about 6 GB, the transform/standardise step at 15 GB (several full-size copies held at once), and the blocked top-K at 16 GB, in 52 minutes on a 12-core laptop with 7 BLAS threads. See the README's "Running on the full FAOSTAT database".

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
Reshapes long data to the wide observation matrix, applies aggregate-area and coverage filters, then applies the selected transform, optional winsorisation (§3.1), and standardisation.

A multi-domain scope is assembled one domain at a time (`transform.scope.build_scope`): each domain's cached rows are loaded, row-filtered (aggregates, area and year scope, flags) and pivoted, then released, and the per-domain matrices are joined on (area, year). Variable coverage is applied afterwards against the (area, year) grid of the whole filtered scope, as `filter_by_variable_coverage` defines it. The result is identical to filtering and pivoting the concatenation of all domains, but peak memory follows the largest single domain. The pivot itself factorises (area, year) and (domain, element, item) into integer codes and scatters values into a preallocated float32 matrix, rather than building a Python tuple per row for `pivot_table`.

### 6.4 Correlation engine
Implements §4.2 for Pearson and Spearman, the one-vs-all fast path for the explorer, and the blocked top-K builder for the leaderboard, which also classifies and (by default) excludes pairs related by definition (§3.6). Results are keyed by a hash of `(scope, transform, method, winsorisation limit, mechanical-pair setting, year/area scope, thresholds)` so a given configuration is computed once and cached; each build additionally records the data vintage and mechanical setting it was computed from (§3.7), checked separately from the hash before a cache hit is trusted. The one-vs-all path also computes overlap diagnostics, uncertainty (§3.8), gap-coverage (§3.9), and (v0.4.0) per-country correlation spread (§3.13) for the explorer's ranked list, and can run against a lagged candidate matrix (§3.14). `engine.backtest` (§3.11) and `engine.residuals` (§3.12) are separate, pair-scoped modules for the detail panel rather than part of this ranking path.

### 6.5 Application layer
See §8. The pages (`Home.py`, `pages/1_Leaderboard.py`, `pages/2_Heatmap.py`) stay thin: shared widgets and layout live in `app/components.py` (sidebar controls, column formatting, freshness table, the pair inspector and lazy export buttons), chart builders and their data shaping in `app/plotting.py`, and pair rebuilds in `app/rebuild.py`. Everything non-trivial in those modules is a plain function tested without a browser; the pages are exercised with Streamlit's `AppTest`. The theme lives in `.streamlit/config.toml`.

### 6.6 Orchestration
A CLI that runs a full build (ingest → matrix → correlate → persist) and incremental refreshes that re-pull only stale domains. Suits scheduled or manual runs.

---

## 7. Technology stack

**Recommended (concrete):** Python, with `faostat` for access, pandas + NumPy for the engine, DuckDB for the correlation store, and **Streamlit** for the dashboard. NumPy and DuckDB carry the numerics cleanly and all dependencies ship Windows wheels, which avoids the compiled-dependency friction encountered previously.

**Alternative:** R Shiny, given the existing production Shiny app and its direct REST + OAuth integration. The layer design is language-neutral; the correlation algebra ports directly to R matrix operations, and `data.table` plus `fst` cover the engine and cache. A separate R-targeted prompt can be produced on request.

**Secrets:** environment variables (`FAOSTAT_USERNAME`, `FAOSTAT_PASSWORD`, or `FAOSTAT_TOKEN`) loaded from a `.env` excluded from version control. Tokens are never printed or logged.

---

## 8. Dashboard specification

- **Leaderboard** — sortable, filterable table of top variable pairs, scoped to one stored build configuration at a time (transform/method/thresholds are fixed by that choice, not offered as separate filters that could contradict it). Filters: source domain, target domain, `min_overlap`, hide pairs related by definition (§3.6). Each row shows both labels, `r`, `n`, both domains, and the pair's relationship class. Clicking a pair opens a scatter of the two transformed series (and, for a Spearman-method row, the exact Spearman alongside the stored approximation, §3.2). The page also shows the active configuration's build time and warns when its recorded data vintage no longer matches the current cache (§3.7).
- **Correlate-against-one** — cross-domain (v0.3.0, review item B2): a sidebar multiselect of cached domains (defaulting to QCL when present) sets the scope, with domain/element/item-search filters above a searchable variable picker whose options and ranked-list labels carry the domain code, e.g. `[QCL] Production - Wheat (t)`. The ranked list shows `r`, `n`, and relationship class, a "hide pairs related by definition" toggle, overlap diagnostics and uncertainty (v0.3.0, review item A5: `n_areas`/`n_years`/`year_min`/`year_max`, a 95% CI for `r` from the Fisher z-transform, and a Benjamini-Hochberg flag at 5% FDR — §3.8), a gap-coverage score for imputation (v0.3.0, review item B1: `target_missing_n`/`gap_fill_n`/`gap_fill_share`/`gap_fill_recent_share`/`imputation_score` — §3.9), year/custom-area scoping (v0.4.0 — §3.10), a candidate lag selector (v0.4.0 — §3.14), and a per-country correlation spread for the top 50 candidates (v0.4.0 — §3.13). Selecting a correlate opens a scatter of the two transformed series (with the exact-Spearman comparison for a Spearman-method result, residual outliers highlighted per §3.12, and a per-country correlation histogram), a country selector with a time-series overlay of the target and predictor in raw levels, each indexed to 100 at that country's first shared year, and a "Test as a predictor" out-of-sample backtest for up to five selected candidates (v0.4.0 — §3.11). This is the core imputation-support view.
- **Post-ranking filters** (v0.9.0) — the explorer narrows its ranked list after ranking (`app.components.filter_candidates`: candidate domain, label search, sign, BH flag, minimum gap fill and official share), so filters never trigger a recomputation; selection and export follow the filtered table. The leaderboard's cross-domain-only and sign filters run in SQL before `LIMIT` (`leaderboard(cross_domain_only=, sign=)`); its variable search runs on the loaded rows, since labels come from the cached registries rather than the store.
- **Within-domain heatmap** — a correlation heatmap for a single chosen domain, with the same year/custom-area scoping as the explorer (§3.10). Since v0.9.0: element, item-search and hand-picked variable selection, compact collision-free labels, an optional average-linkage clustered order, grey cells for the diagonal and for pairs below `min_overlap`, and a pairs table that opens the shared pair inspector.
- **Pair inspector** (v0.9.0) — shared by all three pages (`app.components.render_pair_inspector`): a KPI strip (r, n, 95% CI, official share, country consistency) and tabs for the scatter with the pooled Theil-Sen line and highlighted residual outliers, a transform robustness check (`app.rebuild.transform_robustness_table`: one load of the pair's raw rows, then r and n under every transform plus exact Spearman, matching `rebuild_pair_series` per transform; `robustness_note` flags likely trend or scale artefacts and sign flips), the per-country correlation histogram with the country time series (indexed, or raw levels showing the target's gap years), and the residual review table with country names and FAOSTAT flags. On the Leaderboard it first checks that the stored r and n are reproduced exactly.
- **Configuration panel** — transform, method, winsorisation limit, thresholds, aggregate-area toggle, year/area scope; changing these recomputes from cache where available.
- **Export** — CSV and Excel on every page (v0.3.0, review item B6), self-describing: each variable's FAOSTAT codes and unit alongside its display label, every diagnostic column shown on screen, the full active configuration (transform, method, winsorisation, aggregates, coverage, min_overlap, year/area scope, and — where applicable — domain scope and the mechanical-pair filter), the data vintage per domain, the package version, and a generation timestamp, with timestamped filenames. The Excel export adds a second `About` sheet listing the configuration and a short note on reading each column. A separate `faostat-corr export-store` CLI command (v0.4.0 — §3.15) exports the whole correlation store to parquet, for analysis outside the app.

---

## 9. Resilience and caching

- **API → bulk fallback** — if the API is unavailable or rate-limited, fall back to bulk domain downloads.
- **Offline mode** — if both are unavailable, operate on the cached parquet so the dashboard stays usable.
- **Incremental refresh** — re-pull only domains whose manifest timestamp is older than a threshold.
- **Correlation cache** — configuration-hashed results avoid recomputation, checked against the cache's current data vintage (§3.7) before a hash match is trusted, so a `refresh` cannot leave a stored configuration silently stale.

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
│   ├── engine/         # masked correlation, one-vs-all, top-K, relationships,
│   │                   # significance (CI/BH), coverage, backtest, residuals,
│   │                   # country_spread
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
