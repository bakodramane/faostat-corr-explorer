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


NORMAL_POINT = "Normal observation"
OUTLIER_POINT = "Top residual outlier"
POINT_COLOURS = ("#4C78A8", "#D62728")
REFERENCE_COLOUR = "#8A94A6"
MISSING_CELL_COLOUR = "#EEF1F5"
AXIS_LABEL_LIMIT = 55


def truncate_label(label: str, limit: int = AXIS_LABEL_LIMIT) -> str:
    """`label` cut to `limit` characters with a trailing ellipsis, for axis
    titles; the full label stays in tooltips and headings."""
    label = str(label)
    return label if len(label) <= limit else label[: limit - 1].rstrip() + "…"


def axis_title(label: str, transform: str | None = None, lag: int = 0) -> str:
    """Variable name (truncated) plus the transform and any candidate lag,
    e.g. `Production - Wheat (t) [logdiff, lagged 1 yr]`."""
    notes = [transform] if transform else []
    if lag:
        notes.append(f"lagged {lag} yr")
    suffix = f" [{', '.join(notes)}]" if notes else ""
    return truncate_label(label, AXIS_LABEL_LIMIT - len(suffix)) + suffix


def _tooltip_fields(frame: pd.DataFrame, x_label: str, y_label: str) -> list[alt.Tooltip]:
    fields = [
        ("area_name", "N", "Country", None),
        ("area", "N", "Area code", None),
        ("year", "O", "Year", None),
        ("x_raw", "Q", f"{truncate_label(x_label, 40)} (raw)", ",.2f"),
        ("y_raw", "Q", f"{truncate_label(y_label, 40)} (raw)", ",.2f"),
        ("x", "Q", f"{truncate_label(x_label, 40)} (transformed)", ".3f"),
        ("y", "Q", f"{truncate_label(y_label, 40)} (transformed)", ".3f"),
        ("x_obs_flag", "N", "Target FAOSTAT flag", None),
        ("y_obs_flag", "N", "Candidate FAOSTAT flag", None),
    ]
    return [
        alt.Tooltip(f"{name}:{kind}", title=title, **({"format": fmt} if fmt else {}))
        for name, kind, title, fmt in fields
        if name in frame.columns
    ]


def residual_highlighted_scatter(
    scatter: pd.DataFrame,
    flagged: pd.DataFrame,
    *,
    x_label: str = "x",
    y_label: str = "y",
    fit_slope: float | None = None,
    fit_intercept: float | None = None,
) -> alt.LayerChart:
    """A `scatter_dataframe` scatter with the (area, year) cells named in
    `flagged` (`engine.residuals.compute_residuals`'s own output) drawn as a
    second, larger and contrasting class - the "highlight them on the
    scatter" half of review item B5 - with a colour legend, zoom/pan,
    variable-name axis titles and rich tooltips (any of `area_name`, `x_raw`,
    `y_raw`, `x_obs_flag`, `y_obs_flag` present in `scatter` are shown).

    Adds dashed reference rules at x = 0 / y = 0 when the data spans zero,
    and, given `fit_slope`/`fit_intercept`, the pooled Theil-Sen line the
    residuals are measured against. Always returns a layered chart; the
    point layer's `status` field says which points are flagged."""
    frame = scatter.copy()
    flagged_keys = set(zip(flagged["area"], flagged["year"])) if not flagged.empty else set()
    frame["status"] = [
        OUTLIER_POINT if (area, year) in flagged_keys else NORMAL_POINT
        for area, year in zip(frame["area"], frame["year"])
    ]
    x_enc = alt.X("x:Q", title=x_label, scale=alt.Scale(zero=False))
    y_enc = alt.Y("y:Q", title=y_label, scale=alt.Scale(zero=False))
    points = (
        alt.Chart(frame)
        .mark_circle()
        .encode(
            x=x_enc,
            y=y_enc,
            color=alt.Color(
                "status:N",
                title=None,
                scale=alt.Scale(domain=[NORMAL_POINT, OUTLIER_POINT], range=list(POINT_COLOURS)),
                legend=alt.Legend(orient="top"),
            ),
            size=alt.Size(
                "status:N",
                scale=alt.Scale(domain=[NORMAL_POINT, OUTLIER_POINT], range=[36, 110]),
                legend=None,
            ),
            opacity=alt.condition(
                alt.datum.status == OUTLIER_POINT, alt.value(0.95), alt.value(0.45)
            ),
            order=alt.Order("status:N", sort="ascending"),
            tooltip=_tooltip_fields(frame, x_label, y_label),
        )
        # Zoom only with Shift + scroll, so scrolling the page over the chart
        # still scrolls the page; drag pans.
        .add_params(alt.selection_interval(bind="scales", zoom="wheel![event.shiftKey]"))
    )
    layers: list[alt.Chart] = []
    if not frame.empty:
        if frame["x"].min() < 0 < frame["x"].max():
            layers.append(
                alt.Chart(pd.DataFrame({"x": [0.0]}))
                .mark_rule(strokeDash=[4, 4], color=REFERENCE_COLOUR)
                .encode(x="x:Q")
            )
        if frame["y"].min() < 0 < frame["y"].max():
            layers.append(
                alt.Chart(pd.DataFrame({"y": [0.0]}))
                .mark_rule(strokeDash=[4, 4], color=REFERENCE_COLOUR)
                .encode(y="y:Q")
            )
        if fit_slope is not None and fit_intercept is not None and np.isfinite([fit_slope, fit_intercept]).all():
            x_min, x_max = float(frame["x"].min()), float(frame["x"].max())
            line = pd.DataFrame(
                {"x": [x_min, x_max], "y": [fit_intercept + fit_slope * x_min, fit_intercept + fit_slope * x_max]}
            )
            layers.append(
                alt.Chart(line)
                .mark_line(strokeDash=[6, 3], color="#1C2430", strokeWidth=1.5)
                .encode(x="x:Q", y="y:Q", tooltip=[alt.Tooltip("x:Q", format=".3f"), alt.Tooltip("y:Q", format=".3f")])
            )
    return alt.layer(points, *layers).properties(height=420)


def country_correlation_histogram(
    per_country_r: np.ndarray,
    pooled_r: float | None = None,
    median_r: float | None = None,
) -> alt.LayerChart:
    """Histogram of one pair's per-country correlations (review item A6,
    `engine.country_spread.per_country_correlations`'s own output), on a
    fixed [-1, 1] axis in 0.1-wide bins with whole-number country counts.
    A subtle rule marks r = 0; given `pooled_r` (bold) and `median_r`
    (dashed), those are marked too, so a pooled r that differs from typical
    country behaviour stands out."""
    bars = (
        alt.Chart(pd.DataFrame({"r": per_country_r}))
        .mark_bar(color=POINT_COLOURS[0], opacity=0.85)
        .encode(
            x=alt.X(
                "r:Q",
                bin=alt.Bin(extent=[-1, 1], step=0.1),
                title="Per-country r",
                scale=alt.Scale(domain=[-1, 1]),
            ),
            y=alt.Y("count()", title="Countries", axis=alt.Axis(tickMinStep=1, format="d")),
            tooltip=[alt.Tooltip("count()", title="Countries")],
        )
    )
    rules = [{"value": 0.0, "label": "r = 0", "kind": "zero"}]
    if pooled_r is not None and np.isfinite(pooled_r):
        rules.append({"value": float(pooled_r), "label": f"Pooled r = {pooled_r:.2f}", "kind": "pooled"})
    if median_r is not None and np.isfinite(median_r):
        rules.append({"value": float(median_r), "label": f"Median country r = {median_r:.2f}", "kind": "median"})
    rule_df = pd.DataFrame(rules)
    # Pooled and median labels sit on separate rows so they never overprint
    # when the two values are close, and clamp inward near the [-1, 1] edges.
    rule_df["label_y"] = rule_df["kind"].map({"zero": 0, "pooled": 14, "median": 30})
    rule_layer = (
        alt.Chart(rule_df)
        .mark_rule()
        .encode(
            x="value:Q",
            color=alt.Color(
                "kind:N",
                scale=alt.Scale(domain=["zero", "pooled", "median"], range=[REFERENCE_COLOUR, "#1C2430", "#D62728"]),
                legend=None,
            ),
            strokeWidth=alt.StrokeWidth(
                "kind:N", scale=alt.Scale(domain=["zero", "pooled", "median"], range=[1, 2.5, 2]), legend=None
            ),
            strokeDash=alt.StrokeDash(
                "kind:N",
                scale=alt.Scale(domain=["zero", "pooled", "median"], range=[[2, 2], [1, 0], [5, 3]]),
                legend=None,
            ),
            tooltip=[alt.Tooltip("label:N", title="Marker")],
        )
    )
    # Each label points away from the other marker, and stays inside [-1, 1]
    # when a marker sits close to either edge.
    pooled_value = rule_df.loc[rule_df["kind"] == "pooled", "value"]
    median_value = rule_df.loc[rule_df["kind"] == "median", "value"]
    pooled_left = (
        not pooled_value.empty and not median_value.empty and pooled_value.iloc[0] < median_value.iloc[0]
    )

    def _marker_placement(kind: str, default_left: bool) -> tuple[str, int]:
        vals = rule_df.loc[rule_df["kind"] == kind, "value"]
        if not vals.empty:
            v = float(vals.iloc[0])
            if v > 0.65:
                return "right", -4
            if v < -0.65:
                return "left", 4
        return ("right", -4) if default_left else ("left", 4)

    pooled_align, pooled_dx = _marker_placement("pooled", pooled_left)
    median_align, median_dx = _marker_placement("median", not pooled_left)
    labels = alt.layer(
        *[
            alt.Chart(rule_df[rule_df["kind"] == kind])
            .mark_text(align=align, dx=dx, fontSize=11, color="#1C2430")
            .encode(x="value:Q", y=alt.Y("label_y:Q", scale=None, axis=None), text="label:N")
            for kind, align, dx in (
                ("pooled", pooled_align, pooled_dx),
                ("median", median_align, median_dx),
            )
        ]
    )
    return alt.layer(bars, rule_layer, labels).properties(height=260)


def country_time_series_frame(
    values_a: np.ndarray,
    values_b: np.ndarray,
    observation_keys: list[tuple[str, int]],
    area: str,
) -> pd.DataFrame:
    """One country's raw levels, one row per year where *either* variable
    is present (not only where both are), sorted by year: columns `year`,
    `target`, `candidate`, and `target_gap` - True where the target is
    missing but the candidate is present, the cells an imputer would fill.

    Pass the levels series from `rebuild_pair_series(transform="levels")`,
    with any candidate lag already applied."""
    df = pd.DataFrame(
        {
            "area": [k[0] for k in observation_keys],
            "year": [int(k[1]) for k in observation_keys],
            "target": np.asarray(values_a, dtype=float),
            "candidate": np.asarray(values_b, dtype=float),
        }
    )
    df = df.loc[df["area"] == area].dropna(subset=["target", "candidate"], how="all").sort_values("year")
    df["target_gap"] = df["target"].isna() & df["candidate"].notna()
    return df[["year", "target", "candidate", "target_gap"]].reset_index(drop=True)


def indexed_series(frame: pd.DataFrame) -> tuple[pd.DataFrame, int | None]:
    """`country_time_series_frame` rebased to 100 at the first year where
    both series are present *and non-zero* (a zero base can't be indexed).
    Returns the indexed frame (`year`, `target`, `candidate`, years with both
    present only) and the base year, or an empty frame and None when no
    such year exists."""
    both = frame.dropna(subset=["target", "candidate"])
    usable = both[(both["target"] != 0) & (both["candidate"] != 0)]
    if usable.empty:
        return pd.DataFrame(columns=["year", "target", "candidate"]), None
    base = usable.iloc[0]
    out = both[both["year"] >= base["year"]].copy()
    out["target"] = out["target"] / base["target"] * 100.0
    out["candidate"] = out["candidate"] / base["candidate"] * 100.0
    return out[["year", "target", "candidate"]].reset_index(drop=True), int(base["year"])


def country_time_series_chart(
    frame: pd.DataFrame,
    *,
    mode: str = "indexed",
    target_label: str = "Target",
    candidate_label: str = "Candidate",
) -> alt.LayerChart:
    """Time series for one country from `country_time_series_frame`.

    - `mode="indexed"`: both series rebased to 100 (`indexed_series`) on one
      axis, with a reference rule at 100.
    - `mode="raw"`: raw levels on two independent y-axes (target left,
      candidate right), over every year either variable reports, with the
      target's gap years - candidate present, target missing - shaded.

    Years are shown as plain integers (no thousands separator)."""
    target_name, candidate_name = truncate_label(target_label, 60), truncate_label(candidate_label, 60)
    year_axis = alt.X("year:Q", title="Year", axis=alt.Axis(format="d", tickMinStep=1), scale=alt.Scale(zero=False))
    colours = alt.Scale(domain=[target_name, candidate_name], range=list(POINT_COLOURS))
    if mode == "indexed":
        indexed, base_year = indexed_series(frame)
        long = indexed.melt("year", var_name="series", value_name="index")
        long["series"] = long["series"].map({"target": target_name, "candidate": candidate_name})
        lines = (
            alt.Chart(long)
            .mark_line(point=True)
            .encode(
                x=year_axis,
                y=alt.Y("index:Q", title=f"Index ({base_year} = 100)" if base_year else "Index"),
                color=alt.Color(
                    "series:N", title=None, scale=colours, legend=alt.Legend(orient="top", labelLimit=360)
                ),
                tooltip=[
                    alt.Tooltip("year:Q", format="d", title="Year"),
                    alt.Tooltip("series:N", title="Series"),
                    alt.Tooltip("index:Q", format=".1f", title="Index"),
                ],
            )
        )
        rule = (
            alt.Chart(pd.DataFrame({"y": [100.0]}))
            .mark_rule(strokeDash=[4, 4], color=REFERENCE_COLOUR)
            .encode(y="y:Q")
        )
        return alt.layer(rule, lines).properties(height=320)

    gaps = frame.loc[frame["target_gap"], ["year"]]
    gaps = gaps.assign(start=gaps["year"] - 0.5, end=gaps["year"] + 0.5)
    shading = (
        alt.Chart(gaps)
        .mark_rect(color="#F2C94C", opacity=0.25)
        .encode(
            x=alt.X("start:Q", axis=alt.Axis(format="d")),
            x2="end:Q",
            tooltip=[alt.Tooltip("year:Q", format="d", title="Target missing, candidate present")],
        )
    )

    def _line(column: str, name: str, orient: str) -> alt.Chart:
        return (
            alt.Chart(frame.assign(series=name))
            .mark_line(point=True)
            .encode(
                x=year_axis,
                y=alt.Y(
                    f"{column}:Q",
                    title=name,
                    axis=alt.Axis(orient=orient, titleColor=POINT_COLOURS[0 if column == "target" else 1]),
                ),
                color=alt.Color(
                    "series:N", title=None, scale=colours, legend=alt.Legend(orient="top", labelLimit=360)
                ),
                tooltip=[
                    alt.Tooltip("year:Q", format="d", title="Year"),
                    alt.Tooltip(f"{column}:Q", format=",.2f", title=name),
                ],
            )
        )

    lines = alt.layer(_line("target", target_name, "left"), _line("candidate", candidate_name, "right")).resolve_scale(
        y="independent"
    )
    return alt.layer(shading, lines).resolve_scale(y="independent").properties(height=320)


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


def short_heatmap_labels(
    variables: list[VariableId],
    details: dict[VariableId, tuple[str, str, str]],
    *,
    strip_element: bool,
) -> dict[VariableId, str]:
    """Compact, collision-free axis labels from each variable's
    (element, item, unit). With a single element selected
    (`strip_element=True`) the element is dropped - `Wheat (t)` rather than
    `Production - Wheat (t)` - otherwise the item comes first,
    `Wheat · Area harvested (ha)`, so labels don't all share a long common
    prefix. A label that would still collide gets its element/item codes
    appended. Variables without details fall back to their id."""
    labels: dict[VariableId, str] = {}
    for variable in variables:
        element, item, unit = details.get(variable, ("", "", ""))
        if not item:
            labels[variable] = ":".join(map(str, variable))
            continue
        unit_part = f" ({unit})" if unit else ""
        labels[variable] = f"{item}{unit_part}" if strip_element else f"{item} · {element}{unit_part}"
    counts: dict[str, int] = {}
    for label in labels.values():
        counts[label] = counts.get(label, 0) + 1
    for variable, label in labels.items():
        if counts[label] > 1:
            labels[variable] = f"{label} [{variable[1]}:{variable[2]}]"
    return labels


def order_variables_for_heatmap(r_matrix: np.ndarray, variables: list[VariableId]) -> list[VariableId]:
    """Seriation for a correlation heatmap: average-linkage agglomerative
    clustering on the distance 1 - |r| (NaN treated as unrelated, distance
    1), returning the variables in dendrogram leaf order so strongly
    correlated groups sit next to each other along the diagonal. Pure NumPy
    (no SciPy); O(k^3), fine for the heatmap's k <= 40 cap. Ties merge the
    lowest-index pair first, so the order is deterministic."""
    k = len(variables)
    if k <= 2:
        return list(variables)
    distance = 1.0 - np.abs(np.nan_to_num(np.asarray(r_matrix, dtype=float), nan=0.0))
    np.fill_diagonal(distance, 0.0)
    clusters: dict[int, list[int]] = {i: [i] for i in range(k)}
    sizes = {i: 1 for i in range(k)}
    dist = {(i, j): float(distance[i, j]) for i in range(k) for j in range(i + 1, k)}
    next_id = k
    while len(clusters) > 1:
        (a, b), _ = min(dist.items(), key=lambda item: (item[1], item[0]))
        merged = clusters.pop(a) + clusters.pop(b)
        size_a, size_b = sizes.pop(a), sizes.pop(b)
        new_dist = {}
        for other in clusters:
            d_a = dist[(min(a, other), max(a, other))]
            d_b = dist[(min(b, other), max(b, other))]
            new_dist[(other, next_id)] = (d_a * size_a + d_b * size_b) / (size_a + size_b)
        dist = {key: value for key, value in dist.items() if a not in key and b not in key}
        dist.update(new_dist)
        clusters[next_id] = merged
        sizes[next_id] = size_a + size_b
        next_id += 1
    (order,) = clusters.values()
    return [variables[i] for i in order]


def heatmap_dataframe(
    r: np.ndarray,
    n: np.ndarray,
    variables: list[VariableId],
    labels: dict[VariableId, str],
    *,
    include_diagonal: bool = False,
) -> pd.DataFrame:
    """Tidy (var_a, var_b, label_a, label_b, r, n, status) long-form frame
    for an altair heatmap of a within-domain correlation matrix - one row
    per cell. By default self-pairs (the diagonal) are dropped: r=1 there is
    definitionally true and would otherwise dominate the colour scale,
    mirroring engine.topk._topk_for_block's exclusion of self-correlation.
    With `include_diagonal=True` they are kept with r set to NaN, so the
    chart can draw them as neutral "Self" cells.

    `status` is "Self" on the diagonal, "Overlap < min" where r is NaN
    (fewer shared observations than min_overlap), and "ok" otherwise."""
    k = len(variables)
    rows = []
    for i in range(k):
        for j in range(k):
            if i == j and not include_diagonal:
                continue
            value = float(r[i, j]) if i != j else float("nan")
            status = "Self" if i == j else ("Overlap < min" if np.isnan(value) else "ok")
            rows.append(
                {
                    "var_a": variables[i],
                    "var_b": variables[j],
                    "label_a": labels.get(variables[i], str(variables[i])),
                    "label_b": labels.get(variables[j], str(variables[j])),
                    "r": value,
                    "n": int(n[i, j]),
                    "status": status,
                }
            )
    return pd.DataFrame(rows, columns=["var_a", "var_b", "label_a", "label_b", "r", "n", "status"])


def heatmap_chart(
    cell_df: pd.DataFrame,
    *,
    order: list[str] | None = None,
    annotate: bool = False,
) -> alt.LayerChart:
    """Altair rect heatmap of a within-domain correlation matrix from a
    heatmap_dataframe frame. The colour scale is pinned to the full [-1, 1]
    range (HEATMAP_COLOR_DOMAIN) with a diverging scheme centred on zero, so
    strong negative and strong positive correlations are equally and
    distinctly visible and the legend can't collapse to only the positive
    half - built here as a plain function (rather than inline on the page)
    so the pinned domain is directly assertable in a test.

    Cells without an r (the diagonal, or fewer shared observations than
    min_overlap) are drawn in a neutral grey with their reason in the
    tooltip, so they never read as r = 0. `order` (axis labels, e.g. from
    `order_variables_for_heatmap`) fixes both axes' order; `annotate` writes
    each cell's r in it, in a colour that contrasts with the cell."""
    labels = list(dict.fromkeys([*cell_df["label_a"], *cell_df["label_b"]])) if not cell_df.empty else []
    sort = order if order is not None else labels
    n_variables = len(labels)
    x = alt.X(
        "label_b:N", title=None, sort=sort,
        axis=alt.Axis(labelLimit=260, labelOverlap=False, labelAngle=-45),
    )
    y = alt.Y("label_a:N", title=None, sort=sort, axis=alt.Axis(labelLimit=260, labelOverlap=False))
    tooltip = [
        alt.Tooltip("label_a:N", title="Variable A"),
        alt.Tooltip("label_b:N", title="Variable B"),
        alt.Tooltip("r:Q", title="r", format=".3f"),
        alt.Tooltip("n:Q", title="n"),
        alt.Tooltip("status:N", title="Status"),
    ]
    base = alt.Chart(cell_df)
    missing = (
        base.transform_filter(alt.datum.status != "ok")
        .mark_rect(color=MISSING_CELL_COLOUR)
        .encode(x=x, y=y, tooltip=tooltip)
    )
    cells = (
        base.transform_filter(alt.datum.status == "ok")
        .mark_rect()
        .encode(
            x=x,
            y=y,
            color=alt.Color(
                "r:Q",
                title="r",
                scale=alt.Scale(
                    scheme=HEATMAP_COLOR_SCHEME,
                    domain=list(HEATMAP_COLOR_DOMAIN),
                    domainMid=0,
                ),
            ),
            tooltip=tooltip,
        )
    )
    layers = [missing, cells]
    if annotate:
        layers.append(
            base.transform_filter(alt.datum.status == "ok")
            .mark_text(fontSize=10)
            .encode(
                x=x,
                y=y,
                text=alt.Text("r:Q", format=".2f"),
                color=alt.condition("abs(datum.r) >= 0.6", alt.value("white"), alt.value("#1C2430")),
            )
        )
    size = max(360, 28 * n_variables)
    return alt.layer(*layers).properties(height=size)


def transform_robustness_chart(table: pd.DataFrame, active_transform: str, active_method: str) -> alt.LayerChart:
    """Horizontal diverging bars of one pair's r under each transform (a
    `transform_robustness_table`), on a fixed [-1, 1] axis with a rule at 0;
    the transform/method currently active on the page is drawn darker."""
    frame = table.copy()
    frame["setting"] = [
        f"{t} · {'Spearman' if m == 'spearman' else 'Pearson'}" for t, m in zip(frame["transform"], frame["method"])
    ]
    frame["active"] = [
        "Active setting" if (t == active_transform and m == active_method) else "Other"
        for t, m in zip(frame["transform"], frame["method"])
    ]
    bars = (
        alt.Chart(frame)
        .mark_bar()
        .encode(
            y=alt.Y(
                "setting:N", title=None, sort=list(frame["setting"]),
                axis=alt.Axis(labelLimit=220, labelOverlap=False),
            ),
            x=alt.X("r:Q", title="r", scale=alt.Scale(domain=[-1, 1])),
            color=alt.Color(
                "active:N",
                title=None,
                scale=alt.Scale(domain=["Active setting", "Other"], range=["#0B5CAD", "#9DB7D5"]),
                legend=alt.Legend(orient="top"),
            ),
            tooltip=[
                alt.Tooltip("transform:N", title="Transform"),
                alt.Tooltip("method:N", title="Method"),
                alt.Tooltip("r:Q", format=".3f"),
                alt.Tooltip("n:Q", title="n"),
            ],
        )
    )
    zero = alt.Chart(pd.DataFrame({"x": [0.0]})).mark_rule(color=REFERENCE_COLOUR).encode(x="x:Q")
    # A fixed step per bar, so every label gets its own row however Vega
    # sizes the surrounding plot.
    return alt.layer(bars, zero).properties(height=alt.Step(24))


def backtest_comparison_chart(table: pd.DataFrame) -> alt.LayerChart:
    """Horizontal bars of MdAPE (%) for each candidate's fitted models from
    a `combine_backtests` table, lower being better, with a dashed rule at
    the best target-only baseline's MdAPE. Coverage is in the tooltip and
    written beside each bar."""
    from faostat_corr.engine.backtest import BASELINE_LABEL

    models = table[table["candidate"] != BASELINE_LABEL].copy()
    models["model"] = [f"{truncate_label(c, 50)} · {m}" for c, m in zip(models["candidate"], models["method"])]
    models["coverage_label"] = [
        "" if pd.isna(c) else f"coverage {c:.0%}" for c in models["coverage"]
    ]
    bars = (
        alt.Chart(models)
        .mark_bar(color=POINT_COLOURS[0])
        .encode(
            y=alt.Y(
                "model:N", title=None, sort=list(models["model"]),
                axis=alt.Axis(labelLimit=320, labelOverlap=False),
            ),
            x=alt.X("mdape:Q", title="MdAPE (%) - lower is better"),
            tooltip=[
                alt.Tooltip("candidate:N", title="Candidate"),
                alt.Tooltip("method:N", title="Model"),
                alt.Tooltip("mdape:Q", format=".1f", title="MdAPE (%)"),
                alt.Tooltip("coverage:Q", format=".0%", title="Coverage"),
            ],
        )
    )
    labels = bars.mark_text(align="left", dx=4, fontSize=11, color="#1C2430").encode(text="coverage_label:N")
    layers = [bars, labels]
    baselines = table[table["candidate"] == BASELINE_LABEL]
    best = baselines["mdape"].min(skipna=True) if not baselines.empty else np.nan
    title = None
    if pd.notna(best):
        rule_df = pd.DataFrame({"mdape": [float(best)], "label": [f"Best baseline {best:.1f}%"]})
        layers.append(
            alt.Chart(rule_df)
            .mark_rule(color="#D62728", strokeDash=[6, 3], strokeWidth=2)
            .encode(x="mdape:Q", tooltip=[alt.Tooltip("label:N", title="Reference")])
        )
        title = alt.TitleParams(
            text=f"Red dashed line: best target-only baseline ({best:.1f}% MdAPE)",
            color="#D62728",
            fontSize=12,
            fontWeight="normal",
            anchor="start",
        )
    chart = alt.layer(*layers).properties(height=alt.Step(30), padding={"right": 75})
    return chart.properties(title=title) if title is not None else chart
