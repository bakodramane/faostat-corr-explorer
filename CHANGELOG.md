# Changelog

All notable changes to this project are recorded here. Versions follow [Semantic Versioning](https://semver.org/); dates are in UTC.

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
