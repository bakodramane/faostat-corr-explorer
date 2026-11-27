# Implementation progress: v0.9.0 overhaul

Tracks the work set out in `IMPROVEMENT_PROMPT.md`, as scoped with the maintainer.

- **Branches:** Milestone 1 on `feat/v0.9-overhaul` (PR #7, `68c91ad`); Milestone 2 on `feat/v0.9-ui` (PR #8, `05ac9f2`); Milestone 3 on `feat/v0.9-analytics` (PR #9, `54c54de`); User Guide & figures on `docs/v0.9-figures` (PR #10, `dae9f90`).
- **Agreed scope:** Milestones 1 to 3. §3.4 deep linking is deferred.
- **Decisions:** raise `streamlit` to `>=1.52` so downloads can pass a callable `data=` (lazy export). Keep the residual `flag` column next to the new `severity` column for compatibility.

## Milestone status

| Item | Status | Notes |
|---|---|---|
| 1.1 Country names | done | `Scope.area_labels`, `load_area_labels`, `scatter_dataframe(area_labels=)`, residual `area_name`, country picker `format_func` |
| 1.2 Leaderboard dedup and labels | done | `leaderboard(deduplicate=True)` via SQL `QUALIFY`; compact `config_label` plus a details expander; empty-state text fixed |
| 1.3 Candidate lag | done | Spread bug fixed; lag applied to gap coverage, official share, backtest and detail panel |
| 1.4 FAOSTAT flags in review | done | `rebuild_pair_flags`; `x_obs_flag` / `y_obs_flag` / `severity` |
| 1.5 Errors and validation | done | KeyError/ValueError handling, year-range guard, empty-scope message, `target_missing_n` from `gap_df`, deduplicated backtest baselines |
| 1.6 I/O and serialisation | done | Lazy downloads, cached `_pair_detail`, Heatmap on cached `build_scope`, a single Leaderboard registry load |
| 2.1 Theme and status chrome | done | `.streamlit/config.toml`; KPI scope bar with a freshness popover; one-line subtitles plus a "How to interpret" popover; readable build times |
| 2.2 Shared components and sidebar | done | `render_scope_controls`, `render_correlation_controls` (advanced expander), Reset to defaults, export toolbar; Heatmap domain moved to the sidebar |
| 2.3 Formatted tables | done | `column_config_for` on every table; Explorer presets; Leaderboard hides constant columns |
| 2.4 Explorer flow and Pair Inspector | done | Inspector under the table; KPI strip and three tabs; reused on Leaderboard (with the provenance check) and Heatmap. The Transform Robustness tab is part of §3.1 (Milestone 3) |
| 2.5 Charts | done | Scatter, histogram, time series (indexed and raw with gap shading), heatmap labels, grey cells, annotations and clustering |
| 3.1 Transform robustness | done | `transform_robustness_table` (single load), `robustness_note`, chart and table in a new inspector tab |
| 3.2 Post-ranking filters | done | Explorer `filter_candidates` (domain, search, sign, FDR, gap fill, official) with count badge and filtered export; Leaderboard `cross_domain_only`/`sign` in SQL plus label search |
| 3.3 Heatmap picker and inspector | done | Delivered in Milestone 2 (item search, hand-picked variables, mechanical toggle, clustering, click-to-inspect) |
| 3.5 Methodology guide and cache status | done | "How to interpret" popover (Milestone 2); sidebar Cache status with `domain_has_flags` (schema only); store configuration count on the Leaderboard |
| 3.6 Backtest chart and export | done | `backtest_comparison_chart` (MdAPE vs best baseline, coverage labels); CSV/Excel export with target, scheme, seed, lag and scope |
| 3.4 Deep linking | deferred | Agreed with the maintainer |

## Validation log

- Baseline: 341 passed; `ruff check .` clean.
- After Milestone 1: 377 passed.
- After Milestone 2: 394 passed.
- After Milestone 3: 409 passed.
- Post-merge review & hardening pass: fixed stale selection bounds on Leaderboard/Heatmap, synced dynamic multiselect session state (`home_filter_domains`, `home_backtest_candidates`, `heatmap_picked`), guarded missing-cache/flag exceptions in `render_pair_inspector`, guarded single-transform `robustness_note`, improved backtest baseline label & histogram edge clamping, kept Leaderboard `Sign of r` on one line, and synced `README.md` to v0.9.0 (412 passed).
- Visual check (Milestone 3): filter bar, Transform robustness tab and backtest chart viewed in the built-in browser against the demo cache. Fix from that pass: bar-chart axes now show every label.
- Visual check (Milestone 2): all three pages viewed in the built-in browser at 1366 px against the demo cache. Fixes from that pass: Shift + scroll zoom (plain scrolling over the scatter was hijacking page scroll), smaller metric values so the CI fits, longer legend labels, shorter checkbox labels.
- Smoke test: Home page loaded through the Streamlit agent API against the demo cache (`scripts/make_demo_data.py`) in a scratch data directory, with no warnings in the server log. The detail panel was exercised through AppTest with lag 0 and 2.

## Notes and deviations from the brief

- `list_configs` already returned every scope column, so no store schema change was needed for 1.2. `min_overlap` and `top_k` are not stored, so they don't appear in the label.
- Lag is applied through `lag_candidates` (keeps float64 raw levels) instead of adding a `lag` argument to `gap_coverage` / `official_share_one_vs_all`. The callers pass the lagged matrix, which leaves those engine functions unchanged.
- AppTest cannot click a dataframe row. The Explorer's ranked table now has `key="ranked_correlates"`, so tests set its selection state directly.
