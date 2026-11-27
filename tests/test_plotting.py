from __future__ import annotations

import numpy as np
import pandas as pd

from faostat_corr.app.plotting import (
    cap_variables_for_heatmap,
    country_correlation_histogram,
    country_time_series_chart,
    country_time_series_frame,
    exact_spearman,
    heatmap_chart,
    heatmap_dataframe,
    indexed_series,
    indexed_time_series,
    order_variables_for_heatmap,
    recompute_r_n,
    residual_highlighted_scatter,
    scatter_dataframe,
    short_heatmap_labels,
)
from faostat_corr.transform.transforms import rank_transform


def test_recompute_r_n_matches_perfect_linear_relationship():
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0], "y": [2.0, 4.0, 6.0, 8.0]})

    r, n = recompute_r_n(df)

    assert n == 4
    assert abs(r - 1.0) < 1e-9


def test_recompute_r_n_handles_fewer_than_two_points():
    df = pd.DataFrame({"x": [1.0], "y": [2.0]})

    r, n = recompute_r_n(df)

    assert n == 1
    assert np.isnan(r)


def test_recompute_r_n_agrees_with_scatter_dataframe_dropping_missing_rows():
    observation_keys = [("A", 2000), ("A", 2001), ("A", 2002), ("A", 2003)]
    values_a = np.array([1.0, 2.0, np.nan, 4.0], dtype=np.float32)
    values_b = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float32)

    scatter = scatter_dataframe(values_a, values_b, observation_keys)
    r, n = recompute_r_n(scatter)

    assert n == 3  # the row with a missing x value is dropped
    assert abs(r - 1.0) < 1e-9


# --- exact_spearman (review item C) -----------------------------------


def test_exact_spearman_matches_perfect_monotonic_relationship():
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0], "y": [10.0, 100.0, 1000.0, 10000.0]})

    r = exact_spearman(df)

    assert abs(r - 1.0) < 1e-9


def test_exact_spearman_averages_tied_ranks():
    # x has a tie (two 2.0s); Spearman ties are broken by average rank
    # (matching transform.transforms.rank_transform's own tie handling),
    # not an arbitrary ordering.
    df = pd.DataFrame({"x": [1.0, 2.0, 2.0, 3.0], "y": [1.0, 2.0, 3.0, 4.0]})

    r = exact_spearman(df)

    expected = pd.Series([1.0, 2.5, 2.5, 4.0]).corr(pd.Series([1.0, 2.0, 3.0, 4.0]))
    assert abs(r - expected) < 1e-9


def test_exact_spearman_handles_fewer_than_two_points():
    df = pd.DataFrame({"x": [1.0], "y": [2.0]})

    assert np.isnan(exact_spearman(df))


def test_exact_spearman_diverges_from_whole_column_rank_approximation_on_a_skewed_overlap():
    """The fast approximation the top-K build and one-vs-all ranking both use
    (rank_transform.rank_transform, ranking a whole column before slicing to
    a pair's overlap) and exact_spearman (ranking only within the overlap)
    agree when the overlap is close to each variable's full extent, but can
    diverge when it's a small, irregular subset - the whole point of
    offering both. This locks in a concrete, reproducible case where they
    do, rather than only asserting they *can* differ in the abstract."""
    rng = np.random.default_rng(2)
    n_a = 30
    a = rng.normal(size=n_a).astype(np.float32)
    b = np.full(n_a, np.nan, dtype=np.float32)

    # B is present only at an irregular, non-contiguous subset of A's index
    # positions - not simply A's highest or lowest block, which (per a
    # ranking's own order-preservation) would leave the two approaches
    # agreeing regardless.
    shared_idx = [1, 3, 4, 8, 9, 14, 15, 16, 22, 27]
    b_vals = rng.normal(size=len(shared_idx)).astype(np.float32)
    for position, idx in enumerate(shared_idx):
        b[idx] = b_vals[position]

    observation_keys = [("X", 2000 + i) for i in range(n_a)]
    matrix = np.stack([a, b], axis=1)

    ranked = rank_transform(matrix)
    approx_scatter = scatter_dataframe(ranked[:, 0], ranked[:, 1], observation_keys)
    approx_r, approx_n = recompute_r_n(approx_scatter)

    raw_scatter = scatter_dataframe(a, b, observation_keys)
    exact_r = exact_spearman(raw_scatter)

    assert approx_n == len(shared_idx)
    # Both are genuine, finite correlations - this isn't a vacuous NaN
    # comparison - and they measurably disagree.
    assert not np.isnan(approx_r) and not np.isnan(exact_r)
    assert abs(approx_r - exact_r) > 0.01


# --- indexed_time_series (review item B2) ----------------------------------


def test_indexed_time_series_bases_both_series_to_100_at_first_shared_year():
    observation_keys = [("A", 2000), ("A", 2001), ("A", 2002), ("B", 2000), ("B", 2001)]
    values_a = np.array([50.0, 100.0, 150.0, 999.0, 999.0], dtype=np.float32)
    values_b = np.array([10.0, 20.0, 5.0, 1.0, 2.0], dtype=np.float32)

    df = indexed_time_series(values_a, values_b, observation_keys, area="A")

    assert list(df["year"]) == [2000, 2001, 2002]
    # Both series read 100 at their own first (2000) value, then track the
    # ratio to that base - not to each other's scale.
    np.testing.assert_allclose(df["a_index"], [100.0, 200.0, 300.0])
    np.testing.assert_allclose(df["b_index"], [100.0, 200.0, 50.0])


def test_indexed_time_series_only_includes_the_selected_area():
    observation_keys = [("A", 2000), ("B", 2000), ("B", 2001)]
    values_a = np.array([10.0, 20.0, 40.0], dtype=np.float32)
    values_b = np.array([5.0, 2.0, 4.0], dtype=np.float32)

    df = indexed_time_series(values_a, values_b, observation_keys, area="B")

    assert list(df["year"]) == [2000, 2001]
    np.testing.assert_allclose(df["a_index"], [100.0, 200.0])


def test_indexed_time_series_drops_years_where_either_series_is_missing():
    observation_keys = [("A", 2000), ("A", 2001), ("A", 2002)]
    values_a = np.array([10.0, np.nan, 30.0], dtype=np.float32)
    values_b = np.array([1.0, 2.0, 3.0], dtype=np.float32)

    df = indexed_time_series(values_a, values_b, observation_keys, area="A")

    assert list(df["year"]) == [2000, 2002]


def test_indexed_time_series_handles_a_zero_base_without_raising():
    observation_keys = [("A", 2000), ("A", 2001)]
    values_a = np.array([0.0, 5.0], dtype=np.float32)
    values_b = np.array([10.0, 20.0], dtype=np.float32)

    df = indexed_time_series(values_a, values_b, observation_keys, area="A")

    assert np.isnan(df["a_index"]).all()
    np.testing.assert_allclose(df["b_index"], [100.0, 200.0])


def test_indexed_time_series_returns_empty_frame_for_an_unknown_area():
    observation_keys = [("A", 2000)]
    values_a = np.array([10.0], dtype=np.float32)
    values_b = np.array([1.0], dtype=np.float32)

    df = indexed_time_series(values_a, values_b, observation_keys, area="Z")

    assert df.empty
    assert list(df.columns) == ["year", "a_index", "b_index"]


def test_cap_variables_for_heatmap_returns_unchanged_when_within_cap():
    variables = [("QCL", "5510", str(i)) for i in range(5)]
    coverage = {v: i for i, v in enumerate(variables)}

    capped = cap_variables_for_heatmap(variables, coverage, cap=10)

    assert capped == variables


def test_cap_variables_for_heatmap_bounds_and_keeps_best_covered():
    # 100 variables, coverage strictly increasing with index - the cap must
    # never be exceeded, and must keep the highest-coverage variables
    # (the last `cap` of them here) rather than an arbitrary slice.
    variables = [("QCL", "5510", str(i)) for i in range(100)]
    coverage = {v: i for i, v in enumerate(variables)}

    capped = cap_variables_for_heatmap(variables, coverage, cap=40)

    assert len(capped) == 40
    assert set(capped) == set(variables[60:])  # the 40 highest-coverage variables


def test_heatmap_dataframe_excludes_diagonal_and_carries_r_and_n():
    variables = [("QCL", "5510", "15"), ("QCL", "5312", "15")]
    labels = {variables[0]: "Production - Wheat", variables[1]: "Area harvested - Wheat"}
    r = np.array([[1.0, 0.6], [0.6, 1.0]], dtype=np.float32)
    n = np.array([[120, 80], [80, 120]], dtype=np.int64)

    df = heatmap_dataframe(r, n, variables, labels)

    assert len(df) == 2  # off-diagonal cells only, self-pairs dropped
    assert set(df["var_a"]) == set(variables)
    row = df.iloc[0]
    assert abs(row["r"] - 0.6) < 1e-6
    assert row["n"] == 80
    assert row["label_a"] in labels.values()


def test_heatmap_chart_pins_colour_scale_to_full_correlation_range():
    """Locks the heatmap legend to the full [-1, 1] range so a future change
    can't silently reintroduce a truncated legend that hides the negative
    half - a strong negative correlate is as predictive as a strong positive
    one and must be as visible."""
    variables = [("QCL", "5510", "15"), ("QCL", "5312", "15"), ("QCL", "5510", "56")]
    labels = {v: f"label {v[1]}:{v[2]}" for v in variables}
    # Deliberately all-positive r values: even with no negative data present,
    # the scale domain must still span the full range, not shrink to fit.
    r = np.array(
        [[1.0, 0.6, 0.4], [0.6, 1.0, 0.2], [0.4, 0.2, 1.0]], dtype=np.float32
    )
    n = np.full((3, 3), 100, dtype=np.int64)
    cell_df = heatmap_dataframe(r, n, variables, labels)

    spec = heatmap_chart(cell_df).to_dict()
    color_layers = [layer for layer in spec["layer"] if "color" in layer.get("encoding", {})
                    and "scale" in layer["encoding"]["color"]]
    assert len(color_layers) == 1
    color_scale = color_layers[0]["encoding"]["color"]["scale"]

    assert color_scale["domain"] == [-1, 1]
    assert color_scale["domainMid"] == 0
    assert color_scale["scheme"] == "redblue"


def _layer_data(spec: dict, layer: dict) -> list[dict]:
    return spec["datasets"][layer["data"]["name"]] if "data" in layer else spec["datasets"][spec["data"]["name"]]


def test_residual_highlighted_scatter_marks_flagged_points_with_a_legend():
    scatter = pd.DataFrame(
        {"area": ["A", "B", "C"], "year": [2000, 2001, 2002], "x": [1.0, 2.0, 3.0], "y": [2.0, 4.0, 60.0]}
    )
    flagged = pd.DataFrame({"area": ["C"], "year": [2002]})

    spec = residual_highlighted_scatter(scatter, flagged, x_label="Target", y_label="Candidate").to_dict()
    points = spec["layer"][0]
    data = _layer_data(spec, points)
    statuses = {row["area"]: row["status"] for row in data}
    assert statuses == {"A": "Normal observation", "B": "Normal observation", "C": "Top residual outlier"}
    assert points["encoding"]["color"]["scale"]["domain"] == ["Normal observation", "Top residual outlier"]
    assert points["encoding"]["x"]["title"] == "Target"
    assert points["encoding"]["y"]["title"] == "Candidate"
    # .interactive() zoom/pan: Altair hoists the scale-binding param to the
    # top of a layered spec.
    assert any(param.get("bind") == "scales" for param in spec.get("params", []))


def test_residual_highlighted_scatter_nothing_flagged_and_reference_layers():
    scatter = pd.DataFrame(
        {"area": ["A", "B"], "year": [2000, 2001], "x": [-1.0, 2.0], "y": [1.0, 3.0], "area_name": ["Aa", "Bb"]}
    )
    flagged = pd.DataFrame(columns=["area", "year"])
    spec = residual_highlighted_scatter(scatter, flagged, fit_slope=1.0, fit_intercept=0.5).to_dict()
    assert {row["status"] for row in _layer_data(spec, spec["layer"][0])} == {"Normal observation"}
    # points + x = 0 rule (x spans zero; y doesn't) + fit line
    assert len(spec["layer"]) == 3
    tooltip_titles = [t["title"] for t in spec["layer"][0]["encoding"]["tooltip"]]
    assert tooltip_titles[0] == "Country"


def test_country_correlation_histogram_fixed_axis_integer_counts_and_rules():
    per_country_r = np.array([0.1, 0.5, 0.9, -0.3])
    spec = country_correlation_histogram(per_country_r, pooled_r=0.4, median_r=0.3).to_dict()
    bars = spec["layer"][0]
    assert bars["encoding"]["x"]["field"] == "r"
    assert bars["encoding"]["x"]["bin"] == {"extent": [-1, 1], "step": 0.1}
    assert bars["encoding"]["x"]["scale"]["domain"] == [-1, 1]
    assert bars["encoding"]["y"]["aggregate"] == "count"
    assert bars["encoding"]["y"]["axis"]["tickMinStep"] == 1
    assert bars["encoding"]["y"]["axis"]["format"] == "d"
    rules = _layer_data(spec, spec["layer"][1])
    assert {row["kind"] for row in rules} == {"zero", "pooled", "median"}
    assert next(row["value"] for row in rules if row["kind"] == "pooled") == 0.4


def test_country_correlation_histogram_without_pooled_r_has_only_zero_rule():
    spec = country_correlation_histogram(np.array([0.2, 0.3])).to_dict()
    assert [row["kind"] for row in _layer_data(spec, spec["layer"][1])] == ["zero"]


def test_country_time_series_frame_keeps_gap_years():
    keys = [("A", 2000), ("A", 2001), ("A", 2002), ("A", 2003), ("B", 2000)]
    target = np.array([10.0, np.nan, 12.0, np.nan, 5.0])
    candidate = np.array([1.0, 1.5, np.nan, np.nan, 2.0])
    frame = country_time_series_frame(target, candidate, keys, "A")
    assert list(frame["year"]) == [2000, 2001, 2002]  # 2003: both missing
    assert list(frame["target_gap"]) == [False, True, False]


def test_indexed_series_rebases_past_a_zero_base():
    frame = pd.DataFrame(
        {"year": [2000, 2001, 2002], "target": [0.0, 10.0, 20.0], "candidate": [5.0, 4.0, 8.0],
         "target_gap": [False] * 3}
    )
    indexed, base_year = indexed_series(frame)
    assert base_year == 2001
    assert list(indexed["target"]) == [100.0, 200.0]
    assert list(indexed["candidate"]) == [100.0, 200.0]
    empty, none_year = indexed_series(frame.assign(target=0.0))
    assert empty.empty and none_year is None


def test_country_time_series_chart_modes():
    frame = pd.DataFrame(
        {"year": [2000, 2001, 2002], "target": [1.0, np.nan, 3.0], "candidate": [2.0, 3.0, 4.0],
         "target_gap": [False, True, False]}
    )
    indexed = country_time_series_chart(frame, mode="indexed", target_label="T", candidate_label="C").to_dict()
    assert indexed["layer"][1]["encoding"]["x"]["axis"]["format"] == "d"
    raw = country_time_series_chart(frame, mode="raw", target_label="T", candidate_label="C").to_dict()
    gap_rows = _layer_data(raw, raw["layer"][0])
    assert [row["year"] for row in gap_rows] == [2001]


def test_short_heatmap_labels_strip_element_and_resolve_collisions():
    wheat_p, wheat_a, rice_p = ("QCL", "5510", "15"), ("QCL", "5312", "15"), ("QCL", "5510", "27")
    details = {
        wheat_p: ("Production", "Wheat", "t"),
        wheat_a: ("Area harvested", "Wheat", "ha"),
        rice_p: ("Production", "Rice, paddy", "t"),
    }
    single = short_heatmap_labels([wheat_p, rice_p], details, strip_element=True)
    assert single == {wheat_p: "Wheat (t)", rice_p: "Rice, paddy (t)"}
    multi = short_heatmap_labels([wheat_p, wheat_a], details, strip_element=False)
    assert multi == {wheat_p: "Wheat · Production (t)", wheat_a: "Wheat · Area harvested (ha)"}
    other = ("QCL", "5511", "15")
    clash = short_heatmap_labels([wheat_p, other], {**details, other: ("P2", "Wheat", "t")}, strip_element=True)
    assert len(set(clash.values())) == 2
    assert clash[wheat_p] == "Wheat (t) [5510:15]"


def test_order_variables_for_heatmap_groups_correlated_blocks():
    variables = ["a1", "b1", "a2", "b2"]
    # a1~a2 and b1~b2 strongly correlated; cross-block weak.
    r = np.array(
        [[1.0, 0.1, 0.9, 0.05], [0.1, 1.0, 0.0, -0.95], [0.9, 0.0, 1.0, 0.1], [0.05, -0.95, 0.1, 1.0]]
    )
    order = order_variables_for_heatmap(r, variables)
    assert sorted(order) == sorted(variables)
    positions = {v: i for i, v in enumerate(order)}
    assert abs(positions["a1"] - positions["a2"]) == 1
    assert abs(positions["b1"] - positions["b2"]) == 1
    assert order_variables_for_heatmap(np.eye(2), ["x", "y"]) == ["x", "y"]


def test_heatmap_dataframe_diagonal_and_insufficient_overlap_status():
    variables = [("QCL", "5510", "15"), ("QCL", "5312", "15")]
    r = np.array([[1.0, np.nan], [np.nan, 1.0]])
    n = np.array([[10, 2], [2, 10]])
    df = heatmap_dataframe(r, n, variables, {}, include_diagonal=True)
    assert set(df["status"]) == {"Self", "Overlap < min"}
    spec = heatmap_chart(df, annotate=True).to_dict()
    assert len(spec["layer"]) == 3
    assert spec["layer"][0]["mark"]["color"] == "#EEF1F5"
    assert spec["layer"][1]["encoding"]["x"]["axis"]["labelLimit"] == 260
