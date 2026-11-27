# Sources for docs/figures and the numbers quoted in the user guide and presentation

**All data behind every figure and number in this document is illustrative, not real FAOSTAT data.** The screenshots and worked examples are built from a synthetic cache, and every figure and caption drawing on it says so. (When these docs were first produced, the build environment's network policy blocked both the FAOSTAT API and the bulk download host, so no real cache could be used; the synthetic cache keeps the figures reproducible anywhere.)

Figures regenerated for **faostat-corr-explorer v0.9.0** on 2026-11-27.

## How the demo cache was built

```
python scripts/make_demo_data.py
```

Writes `raw/QCL.parquet` (2,592 rows) and `raw/TCL.parquet` (288 rows) under the data directory (`FAOSTAT_CORR_DATA_DIR`, or `./data` by default): a synthetic panel of 12 real FAOSTAT countries (used for their real codes and names only - the values are fabricated) plus a "World" aggregate, 2000-2023, for three crops (Wheat, Maize, Rice paddy) with Production, Area harvested and Yield in QCL, and Export quantity for Wheat in TCL.

The cache is **deterministic**: the panel uses `numpy.random.default_rng(20260928)`, and each per-series generator is seeded from a CRC32 of its item and area codes. (Before v0.9.0 these per-series seeds used Python's built-in `hash()`, which is randomised in every process, so each run produced different data and the numbers quoted in older guides could not be reproduced.) Two runs in separate processes now write identical files.

Deliberate features built into the synthetic data (see `scripts/make_demo_data.py` for the exact construction):

- Production = Area harvested x Yield per (country, item, year), with independent noise on area and yield, so production and area harvested are correlated but not identical - realistic enough for the transform-comparison chart and the "relationships by definition" example.
- Every series shares an upward trend and scales with country size, so many pairs correlate near r = 0.99 in levels and much less in year-on-year changes - the transform-robustness example.
- A deliberate 2.6x outlier spike in Ethiopia's wheat production in 2018, for the residual-review discussion.
- The most recent two years (2022-2023) of every cell flagged `"E"` (estimated), plus a small random sprinkle of `"F"`/`"X"` elsewhere, for the observation-flag and official-share features.
- TCL's export quantity is wheat area harvested lagged one year, scaled and noised, for the cross-domain and lagged-predictor examples.

## Correlation store configurations built

```
faostat-corr correlate --domain QCL --domain TCL --min-overlap 15
faostat-corr correlate --domain QCL --domain TCL --min-overlap 15 --mechanical tag --force
faostat-corr correlate --domain QCL --domain TCL --min-overlap 10 --mechanical tag --flag-filter official_only
```

| config_hash | transform | method | mechanical | min_overlap | flag_filter | rows | Used for |
|---|---|---|---|---|---|---|---|
| `4384119cec8a2fd1` | logdiff | pearson | exclude | 15 | all | 66 | Default build (relationships by definition excluded). |
| `9d4f995116964f72` | logdiff | pearson | tag | 15 | all | 90 | The guide's Chapter 7.2 worked example: wheat production vs. its own area harvested, classified `identity`, r = 0.561, n = 229. |
| `6d94a95427524b44` | logdiff | pearson | tag | 10 | official_only | 90 | The guide's Chapter 7.3 worked example: the same pair under `official_only`, r = 0.558, n = 191. The Leaderboard screenshot shows this configuration, selected by default as the first in the dropdown. |

Every build used the default `--transform logdiff --method pearson --winsorize 0.01` unless stated.

## Figures

All dashboard screenshots are Playwright captures of the headless app (`docs/tools/capture_screenshots.py`) at a 1500 px wide viewport and 1.5x pixel density, cropped to one section each. Default settings throughout (logdiff, pearson, aggregates excluded, minimum overlap 30, related pairs hidden) unless stated.

| File | Shows | Notes |
|---|---|---|
| `home_explorer_ranked.png` | Explorer: scope summary, target picker and ranked correlates (Imputation focus view) | Target `[QCL] Production - Wheat (t)` across QCL; 6 correlates, target missing 24 eligible cells. |
| `home_detail_scatter.png` | Pair Inspector, Scatter & fit tab | Wheat production vs. `[QCL] Area harvested - Rice, paddy (ha)` (sixth ranked row): r = 0.025, n = 229, 12 countries, 2001-2023. Red points are genuine outputs of `engine.residuals.compute_residuals`. |
| `home_robustness.png` | Pair Inspector, Transform robustness tab | Same pair: r = 0.991 in levels, 0.025 under logdiff, 0.000 under within_log - flagged as a likely trend or scale artefact. |
| `home_country_consistency.png` | Pair Inspector, Country consistency & time series tab | Per-country r histogram with pooled (0.02) and median (0.06) markers; Afghanistan's indexed time series. |
| `home_backtest.png` | "Test as a predictor" with the first five ranked candidates | Random 10% holdout, seed 0; the dashed line is the best target-only baseline. |
| `leaderboard_overview.png` | Leaderboard with the first row open in the Pair Inspector | Configuration `6d94a95427524b44` (see above). |
| `heatmap_overview.png` | Heatmap of QCL's nine variables, clustered, r shown in cells | Reads the live cache directly (not a stored configuration). |
| `transform_comparison.png` | `docs/tools/make_transform_chart.py`, calling `transform.transforms.apply_transform` on the same cache | Wheat production vs. area harvested, United States of America, raw levels vs. logdiff. Used by the presentation. |

## Regenerating

Use a scratch data directory so a real cache is not overwritten:

1. Set `FAOSTAT_CORR_DATA_DIR` to an empty folder (outside OneDrive or other synced folders).
2. `python scripts/make_demo_data.py`
3. `faostat-corr correlate` (the three commands above)
4. `python docs/tools/make_transform_chart.py`
5. From the repository root, in the background: `streamlit run src/faostat_corr/app/Home.py --server.headless true --server.port 8600`
6. `python docs/tools/capture_screenshots.py --base-url http://localhost:8600` (needs the `docs` extra: `pip install -e .[docs]`, then `python -m playwright install chromium`, or pass an existing Chromium with `--chromium` / `PLAYWRIGHT_CHROMIUM`)
7. Stop the dashboard, then `python docs/tools/generate_user_guide.py`
8. `python docs/tools/generate_presentation.py`
