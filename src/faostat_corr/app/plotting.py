from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd

from faostat_corr.transform.wide import VariableId

# A within-domain heatmap of more than a few dozen variables per side stops
# being legible - labels overlap and cells shrink past readability - well
# before cap**2 cells becomes a memory concern (40**2 = 1,600 cells is
# trivial), so legibility, not memory, is the binding constraint behind this
# cap (architecture.md §4.1/§8).
DEFAULT_HEATMAP_VARIABLE_CAP = 40

# The correlation colour scale is pinned to the full [-1, 1] range with a
# diverging scheme centred on zero (domainMid), rather than letting the
# legend auto-fit whatever values the current view happens to contain. A
# strong negative correlate is as predictive for imputation as a strong
# positive one (architecture.md §1/§8), so the legend must never silently
# collapse to the positive half and make negatives read as weak or absent.
HEATMAP_COLOR_DOMAIN = (-1.0, 1.0)
HEATMAP_COLOR_SCHEME = "redblue"


def scatter_dataframe(
    values_a: np.ndarray,
    values_b: np.ndarray,
    observation_keys: list[tuple[str, int]],
    area_labels: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Tidy (area, year, x, y) frame for a scatter of two aligned wide-matrix
    columns, dropping rows where either is missing. Shared by the
    correlate-against-one explorer and the leaderboard's pair view so both
    plot a selected pair the same way.

    With `area_labels` (area code -> name), an `area_name` column follows
    `area`, falling back to the code for an unmapped area."""
    areas = [k[0] for k in observation_keys]
    columns = {"area": areas}
    if area_labels is not None:
        columns["area_name"] = [area_labels.get(a, a) for a in areas]
    columns.update({"year": [k[1] for k in observation_keys], "x": values_a, "y": values_b})
    df = pd.DataFrame(columns)
    return df.dropna(subset=["x", "y"])


def recompute_r_n(scatter: pd.DataFrame) -> tuple[float, int]:
    """Pearson r and n computed directly from a scatter_dataframe's plotted
    points. Used to verify that a stored leaderboard r/n actually matches
    the points about to be shown, rather than trusting the stored value
    blindly - a pure pandas computation, independent of the engine's masked
    matrix algebra, so it can't share a bug with what it's checking.

    Note: `Series.corr` defaults to Pearson without needing SciPy, but its
    `method="spearman"` option imports `scipy.stats.spearmanr` internally
    and raises ModuleNotFoundError without it (confirmed against this
    project's dependencies, which do not include SciPy) - exact_spearman
    below computes Spearman by ranking first and calling plain (Pearson)
    .corr() on the ranks instead, for exactly this reason.
    """
    n = len(scatter)
    if n < 2:
        return float("nan"), n
    r = scatter["x"].corr(scatter["y"])
    return float(r), n


def exact_spearman(scatter: pd.DataFrame) -> float:
    """Exact Spearman correlation on a scatter_dataframe's plotted points -
    each column ranked *only* over this pair's own shared overlap - as a
    check against the fast approximation the top-K build and one-vs-all
    ranking both use at scale (review item C): they rank each variable's
    whole column once (transform.transforms.rank_transform) before slicing
    to whichever pair is being read, so a variable's rank at a given row
    reflects its position among *all* of its own observations, not just
    those it shares with this specific partner. The two agree closely when
    a pair's overlap is close to each variable's full extent, and can
    diverge when the overlap is a small, skewed slice of either one -
    exactly the gap this makes visible for a selected pair.

    Ranked with pandas' own `.rank()` (average ranks for ties, matching
    rank_transform) and correlated with plain (Pearson) `.corr()`, rather
    than `Series.corr(method="spearman")`, which imports SciPy internally -
    see recompute_r_n's docstring.
    """
    if len(scatter) < 2:
        return float("nan")
    ranked_x = scatter["x"].rank(method="average")
    ranked_y = scatter["y"].rank(method="average")
    return float(ranked_x.corr(ranked_y))


def indexed_time_series(
    values_a: np.ndarray,
    values_b: np.ndarray,
    observation_keys: list[tuple[str, int]],
    area: str,
) -> pd.DataFrame:
    """Tidy (year, a_index, b_index) frame for one country, each series
    indexed to 100 at that country's first year where both are present
    (review item B2). A target and a candidate predictor are rarely on
    comparable scales (tonnes against hectares, e.g.), so plotting their raw
    levels on one axis makes the smaller series look flat; indexing both to
    a common base year lets their co-movement be compared directly on one
    chart, without a dual y-axis st.line_chart cannot draw anyway.

    Callers should pass values_a/values_b from rebuild.rebuild_pair_series
    called with transform="levels" specifically - this shows the country
    what actually happened to each variable, not whichever transform the
    page's correlation is currently computed under.
    """
    df = pd.DataFrame(
        {
            "area": [k[0] for k in observation_keys],
            "year": [k[1] for k in observation_keys],
            "a": values_a,
            "b": values_b,
        }
    )
    df = df.loc[df["area"] == area].dropna(subset=["a", "b"]).sort_values("year")
    if df.empty:
        return pd.DataFrame(columns=["year", "a_index", "b_index"])

    base_a = df["a"].iloc[0]
    base_b = df["b"].iloc[0]
    df = df.copy()
    df["a_index"] = df["a"] / base_a * 100.0 if base_a != 0 else np.nan
    df["b_index"] = df["b"] / base_b * 100.0 if base_b != 0 else np.nan
    return df[["year", "a_index", "b_index"]].reset_index(drop=True)


def residual_highlighted_scatter(scatter: pd.DataFrame, flagged: pd.DataFrame) -> alt.Chart:
    """A `scatter_dataframe` scatter with the (area, year) cells named in
    `flagged` (`engine.residuals.compute_residuals`'s own output) drawn in a
    larger, contrasting colour on top - the "highlight them on the scatter"
    half of review item B5. `flagged` may be empty (nothing to highlight,
    e.g. the pair has too few points to fit against); the base layer is
    drawn regardless, matching plain `st.scatter_chart`'s look when there is
    nothing to add."""
    tooltip = [c for c in ("area_name", "area", "year", "x", "y") if c in scatter.columns]
    base = (
        alt.Chart(scatter)
        .mark_circle(size=40, opacity=0.5, color="steelblue")
        .encode(x=alt.X("x:Q"), y=alt.Y("y:Q"), tooltip=tooltip)
    )
    if flagged.empty:
        return base
    flagged_keys = set(zip(flagged["area"], flagged["year"]))
    is_flagged = [
        (area, year) in flagged_keys for area, year in zip(scatter["area"], scatter["year"])
    ]
    highlight_df = scatter.loc[is_flagged]
    if highlight_df.empty:
        return base
    highlight = (
        alt.Chart(highlight_df)
        .mark_circle(size=120, color="crimson")
        .encode(x=alt.X("x:Q"), y=alt.Y("y:Q"), tooltip=tooltip)
    )
    return base + highlight


def country_correlation_histogram(per_country_r: np.ndarray) -> alt.Chart:
    """A small histogram of one pair's per-country correlations (review
    item A6, `engine.country_spread.per_country_correlations`'s own
    output) - the detail-panel counterpart to the median/IQR/same-sign
    columns shown in the ranked table, for a quick visual read of how
    spread out (or not) the relationship is across countries."""
    return (
        alt.Chart(pd.DataFrame({"r": per_country_r}))
        .mark_bar()
        .encode(
            x=alt.X("r:Q", bin=alt.Bin(maxbins=20), title="Per-country r"),
            y=alt.Y("count()", title="Countries"),
        )
    )


def cap_variables_for_heatmap(
    variables: list[VariableId],
    coverage: dict[VariableId, int],
    cap: int = DEFAULT_HEATMAP_VARIABLE_CAP,
) -> list[VariableId]:
    """Bound the variable set a within-domain heatmap renders to at most
    `cap` rows/columns, keeping the best-covered variables (by
    `coverage`, e.g. n_observations from the variable registry) when there
    are more than that. Returns `variables` unchanged (same order) when it
    already fits."""
    if len(variables) <= cap:
        return list(variables)
    ranked = sorted(variables, key=lambda v: coverage.get(v, 0), reverse=True)
    return ranked[:cap]


def heatmap_dataframe(
    r: np.ndarray,
    n: np.ndarray,
    variables: list[VariableId],
    labels: dict[VariableId, str],
) -> pd.DataFrame:
    """Tidy (var_a, var_b, label_a, label_b, r, n) long-form frame for an
    altair heatmap of a within-domain correlation matrix - one row per cell.
    Self-pairs (the diagonal) are dropped: r=1 there is definitionally true
    and would otherwise dominate the colour scale, mirroring
    engine.topk._topk_for_block's exclusion of self-correlation."""
    k = len(variables)
    rows = [
        {
            "var_a": variables[i],
            "var_b": variables[j],
            "label_a": labels.get(variables[i], str(variables[i])),
            "label_b": labels.get(variables[j], str(variables[j])),
            "r": float(r[i, j]),
            "n": int(n[i, j]),
        }
        for i in range(k)
        for j in range(k)
        if i != j
    ]
    return pd.DataFrame(rows, columns=["var_a", "var_b", "label_a", "label_b", "r", "n"])


def heatmap_chart(cell_df: pd.DataFrame) -> alt.Chart:
    """Altair rect heatmap of a within-domain correlation matrix from a
    heatmap_dataframe frame. The colour scale is pinned to the full [-1, 1]
    range (HEATMAP_COLOR_DOMAIN) with a diverging scheme centred on zero, so
    strong negative and strong positive correlations are equally and
    distinctly visible and the legend can't collapse to only the positive
    half - built here as a plain function (rather than inline on the page)
    so the pinned domain is directly assertable in a test."""
    n_variables = (
        len(set(cell_df["var_a"]) | set(cell_df["var_b"])) if not cell_df.empty else 0
    )
    return (
        alt.Chart(cell_df)
        .mark_rect()
        .encode(
            x=alt.X("label_b:N", title=None, sort=None),
            y=alt.Y("label_a:N", title=None, sort=None),
            color=alt.Color(
                "r:Q",
                title="r",
                scale=alt.Scale(
                    scheme=HEATMAP_COLOR_SCHEME,
                    domain=list(HEATMAP_COLOR_DOMAIN),
                    domainMid=0,
                ),
            ),
            tooltip=[
                alt.Tooltip("label_a:N", title="Variable A"),
                alt.Tooltip("label_b:N", title="Variable B"),
                alt.Tooltip("r:Q", title="r", format=".3f"),
                alt.Tooltip("n:Q", title="n"),
            ],
        )
        .properties(height=max(300, 20 * n_variables))
    )
