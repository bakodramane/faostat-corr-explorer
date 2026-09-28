# Sources for docs/figures and the numbers quoted in the user guide and presentation

**All data behind every figure and number in this document is illustrative, not real FAOSTAT data.** This environment's network policy blocks both the FAOSTAT API (`faostatservices.fao.org`) and the bulk download host (`fenixservices.fao.org`) - confirmed by running `faostat-corr build --domain QCL --source bulk`, which failed with a proxy `403 Forbidden` on both hosts. Per the brief (review item 5.1), a synthetic cache was generated instead, and every figure and figure caption drawing on it says so.

## How the demo cache was built

```
python scripts/make_demo_data.py
```

Writes `data/raw/QCL.parquet` (2,592 rows) and `data/raw/TCL.parquet` (288 rows): a synthetic panel of 12 real FAOSTAT countries (used for their real codes/names only - the values are fabricated) plus a "World" aggregate, 2000-2023, for three crops (Wheat, Maize, Rice paddy) with Production, Area harvested, and Yield in QCL, and Export quantity for Wheat in TCL. Deterministic under `numpy.random.default_rng(20260928)` plus a handful of per-series `default_rng` calls seeded from `hash((item_code, area_code))`, so re-running the script reproduces the same cache. Manifest recorded at build time:

| Domain | Rows | Pulled at (UTC) | Source |
|---|---|---|---|
| QCL | 2,592 | 2026-09-28T21:43:09.836167+00:00 | demo |
| TCL | 288 | 2026-09-28T21:43:09.839580+00:00 | demo |

Deliberate features built into the synthetic data (see `scripts/make_demo_data.py` for the exact construction):

- Production = Area harvested x Yield per (country, item, year), with independent noise on area and yield, so production and area harvested are correlated but not identical - real enough for the transform-comparison chart and the "relationships by definition" example.
- A deliberate 2.6x outlier spike in Ethiopia's wheat production in 2018, for the residual-review discussion.
- The most recent two years (2022-2023) of every cell flagged `"E"` (estimated), plus a small random sprinkle of `"F"`/`"X"` elsewhere, for the observation-flag and `official_share` features.
- TCL's export quantity is wheat area harvested lagged one year, scaled and noised, for the cross-domain and lagged-predictor examples.

## Correlation store configurations built

```
faostat-corr correlate --domain QCL --domain TCL --min-overlap 15
faostat-corr correlate --domain QCL --domain TCL --min-overlap 15 --mechanical tag --force
faostat-corr correlate --domain QCL --domain TCL --min-overlap 10 --mechanical tag --flag-filter official_only
```

| config_hash | transform | method | mechanical | min_overlap | flag_filter | rows | Used for |
|---|---|---|---|---|---|---|---|
| `4384119cec8a2fd1` | logdiff | pearson | exclude | 15 | all | 66 | Default build - Explorer and Leaderboard screenshots (relationships by definition excluded, as a real default build would show). |
| `9d4f995116964f72` | logdiff | pearson | tag | 15 | all | 90 | Shows the identity relationship (wheat production vs. its own area harvested, r = 0.663, n = 232) and same_item relationship classifications quoted in the guide's Chapter 7 worked example, and in the Heatmap screenshot (which reads the live cache directly, not a stored config, so it shows every pair including relationships by definition). |
| `6d94a95427524b44` | logdiff | pearson | tag | 10 | official_only | 90 | Demonstrates the flag_filter feature; the Leaderboard screenshot (`leaderboard_overview.png`) happens to show this configuration selected in the dropdown. |

Built with faostat-corr-explorer v0.6.0, from the data vintage above; every build used the default `--transform logdiff --method pearson --winsorize 0.01` unless stated.

## Figures

| File | Source | Notes |
|---|---|---|
| `home_explorer_ranked.png` | Streamlit `Home.py`, headless, Playwright screenshot; live cache (not a stored config) | Target defaulted to `[QCL] Area harvested - Wheat (ha)` (first alphabetically); shows `official_share`, overlap diagnostics, gap-coverage columns. |
| `home_detail_scatter.png` | Same session, after selecting the top ranked row (`[QCL] Area harvested - Rice, paddy (ha)`); cropped to the scatter/residual/per-country-spread section | r = -0.119, n = 276 (this specific pair, live cache, logdiff/pearson). The 25 largest standardised residuals are genuine outputs of `engine.residuals.compute_residuals` on this synthetic data, including the injected Ethiopia spike. |
| `leaderboard_overview.png` | Streamlit `1_Leaderboard.py`, headless, Playwright screenshot | Shows config_hash `6d94a95427524b44` (see table above), 90 rows, `min_overlap=30` (page default, narrower than the config's own build min_overlap=10). |
| `heatmap_overview.png` | Streamlit `2_Heatmap.py`, headless, Playwright screenshot | Reads the live QCL cache directly (not a stored config); shows the real yield-vs-production identity relationships (r up to 0.78) since the Heatmap page has no "hide pairs related by definition" filter. |
| `transform_comparison.png` | `docs/tools/make_transform_chart.py`, reading the same synthetic QCL cache and calling `transform.transforms.apply_transform` directly (the tool's own function, not a hand-drawn illustration) | Wheat production vs. area harvested, United States of America, raw levels vs. logdiff. |

## Regenerating

1. `python scripts/make_demo_data.py`
2. `faostat-corr correlate` (the three commands above)
3. `python docs/tools/make_transform_chart.py`
4. `streamlit run src/faostat_corr/app/Home.py --server.headless true --server.port 8600` (in the background)
5. `python docs/tools/capture_screenshots.py --base-url http://localhost:8600`
6. `python docs/tools/generate_user_guide.py`
7. `python docs/tools/generate_presentation.py`
