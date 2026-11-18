"""The one-target explorer paths work in column batches and must give the same
answers as a plain per-column reference, however the columns are batched."""

from __future__ import annotations

import tracemalloc

import numpy as np
import pandas as pd
import pytest

from faostat_corr.engine.correlate import (
    count_distinct_groups_in_overlap,
    official_share_one_vs_all,
    one_vs_all_ranked,
    overlap_year_range,
)
from faostat_corr.engine.coverage import gap_coverage
from faostat_corr.engine.significance import benjamini_hochberg_flags, fisher_z_p_value
from faostat_corr.transform.standardize import standardize_columns
from faostat_corr.transform.transforms import apply_transform, lag_matrix, winsorize_columns

N_AREAS, N_YEARS = 7, 12
KEYS = [(f"A{a}", 2000 + y) for a in range(N_AREAS) for y in range(N_YEARS)]
TINY_BATCH = 1  # one column per batch
MIXED_BATCH = 8 * 40 * 5  # about five columns per batch for 40 rows


def _fixture(seed: int = 3, n_cols: int = 14):
    """Raw levels with the awkward cases the explorer meets: missing years,
    a constant column, a column with support disjoint from the target's, a
    column absent altogether, and flags that are 1/0 where present with a few
    missing flags. Column 0 is the target."""
    rng = np.random.default_rng(seed)
    n_rows = len(KEYS)
    raw = rng.lognormal(mean=3.0, sigma=0.5, size=(n_rows, n_cols)).astype(np.float32)
    raw[rng.random(raw.shape) < 0.25] = np.nan
    target_present = np.zeros(n_rows, dtype=bool)
    target_present[: n_rows // 2] = True  # target covers the first half of the rows only
    raw[:, 0] = np.where(target_present, rng.lognormal(3.0, 0.4, n_rows), np.nan).astype(np.float32)
    raw[[3, 4, 11], 0] = np.nan  # gaps inside the target's own run
    raw[:, 1] = 5.0  # constant
    raw[:, 2] = np.where(~target_present, 7.0 + rng.random(n_rows), np.nan)  # disjoint support
    raw[:, 3] = np.nan  # absent
    official = (rng.random(raw.shape) < 0.6).astype(np.float32)
    official[np.isnan(raw)] = np.nan
    official[rng.random(raw.shape) < 0.05] = np.nan  # some flags unavailable on present cells
    return raw, official


def _reference_pearson(x: np.ndarray, y: np.ndarray, min_overlap: int):
    both = ~np.isnan(x) & ~np.isnan(y)
    n = int(both.sum())
    if n < min_overlap or n == 0:
        return np.nan, n
    xs, ys = x[both].astype(np.float64), y[both].astype(np.float64)
    if xs.std() == 0 or ys.std() == 0:
        return np.nan, n
    return float(np.corrcoef(xs, ys)[0, 1]), n


def _reference_ranked(matrix, keys, target, min_overlap, official=None):
    """Plain per-column loops, no shared masks."""
    areas = np.array([k[0] for k in keys])
    years = np.array([k[1] for k in keys])
    rows = []
    for j in range(matrix.shape[1]):
        r, n = _reference_pearson(matrix[:, target], matrix[:, j], min_overlap)
        both = ~np.isnan(matrix[:, target]) & ~np.isnan(matrix[:, j])
        entry = {
            "j": j,
            "r": r,
            "n": n,
            "n_areas": len(set(areas[both])),
            "n_years": len(set(years[both])),
            "year_min": float(years[both].min()) if both.any() else np.nan,
            "year_max": float(years[both].max()) if both.any() else np.nan,
        }
        if official is not None:
            t = np.nan_to_num(official[:, target], nan=0.0).astype(np.float64)
            c = np.nan_to_num(official[:, j], nan=0.0).astype(np.float64)
            entry["official_share"] = float((t * c).sum() / n) if n >= max(min_overlap, 1) else np.nan
        rows.append(entry)
    return pd.DataFrame(rows)


def _assert_matches_reference(result: pd.DataFrame, matrix, target, min_overlap, official=None):
    reference = _reference_ranked(matrix, KEYS, target, min_overlap, official)
    reference = reference[reference["j"] != target].dropna(subset=["r"])
    assert sorted(result["variable_id"]) == sorted(reference["j"]), "same eligible candidates"
    by_id = result.set_index("variable_id")
    for _, ref in reference.iterrows():
        row = by_id.loc[int(ref["j"])]
        assert row["r"] == pytest.approx(ref["r"], abs=1e-5)
        assert row["n"] == ref["n"]
        assert row["n_areas"] == ref["n_areas"]
        assert row["n_years"] == ref["n_years"]
        assert row["year_min"] == ref["year_min"]
        assert row["year_max"] == ref["year_max"]
        if official is not None:
            assert row["official_share"] == pytest.approx(ref["official_share"], abs=1e-6, nan_ok=True)
    # Benjamini-Hochberg across exactly the eligible candidates, once
    r = reference["r"].to_numpy()
    n_eff = reference["n_areas"].to_numpy(dtype=np.float64)
    expected_flags = dict(zip(reference["j"], benjamini_hochberg_flags(fisher_z_p_value(r, n_eff))))
    for variable_id, flag in expected_flags.items():
        assert bool(by_id.loc[variable_id, "bh_significant"]) == bool(flag)


@pytest.mark.parametrize("batch_bytes", [TINY_BATCH, MIXED_BATCH, 2**30])
@pytest.mark.parametrize("min_overlap", [1, 10, 30])
def test_ranked_matches_an_independent_reference_for_any_batching(batch_bytes, min_overlap):
    raw, official = _fixture()
    result = one_vs_all_ranked(
        raw, list(range(raw.shape[1])), {}, 0, KEYS, min_overlap=min_overlap,
        official_matrix=official, batch_bytes=batch_bytes,
    )
    _assert_matches_reference(result, raw, 0, min_overlap, official)
    # undefined values: constant, disjoint and absent columns never appear
    assert not {1, 2, 3} & set(result["variable_id"])
    # ranking order is |r| descending
    assert list(result["r"].abs()) == sorted(result["r"].abs(), reverse=True)


def test_results_do_not_depend_on_batching():
    raw, official = _fixture(seed=5, n_cols=40)
    args = (raw, list(range(40)), {}, 0, KEYS)
    whole = one_vs_all_ranked(*args, min_overlap=5, official_matrix=official, batch_bytes=2**30)
    for batch_bytes in (TINY_BATCH, 8 * 40 * 3, 8 * 40 * 17):
        batched = one_vs_all_ranked(*args, min_overlap=5, official_matrix=official, batch_bytes=batch_bytes)
        pd.testing.assert_frame_equal(batched, whole)  # exact, incl. column order and BH flags


def test_column_order_target_row_and_undefined_values():
    raw, _ = _fixture()
    for target in (0, 5, raw.shape[1] - 1):
        shuffled_target = raw.copy()
        result = one_vs_all_ranked(
            shuffled_target, list(range(raw.shape[1])), {}, target, KEYS, min_overlap=5, batch_bytes=TINY_BATCH
        )
        assert target not in set(result["variable_id"])
        assert result["r"].notna().all()


def test_official_flags_are_counted_against_raw_overlap_not_transformed_overlap():
    """Under logdiff and a candidate lag the transformed overlap is smaller than
    the raw one (first years drop out, the lag shifts rows). official_share is
    defined on raw levels, so its denominator must remain the raw overlap,
    while the ranked table's n follows the transformed matrix."""
    raw, official = _fixture(seed=11)
    transformed = apply_transform(raw, KEYS, "logdiff")
    transformed = winsorize_columns(transformed, 0.0)
    standardized, kept = standardize_columns(transformed, list(range(raw.shape[1])))
    lagged = lag_matrix(standardized, KEYS, 2)
    target_pos = kept.index(0)
    lagged[:, target_pos] = standardized[:, target_pos]

    positions = list(range(len(kept)))
    ranked = one_vs_all_ranked(lagged, positions, {}, target_pos, KEYS, min_overlap=4, batch_bytes=TINY_BATCH)
    _assert_matches_reference(ranked, lagged, target_pos, 4)  # transformed + lagged denominators

    raw_kept = raw[:, kept]
    official_kept = official[:, kept]
    share = official_share_one_vs_all(raw_kept, official_kept, target_pos, min_overlap=4, batch_bytes=TINY_BATCH)
    reference = _reference_ranked(raw_kept, KEYS, target_pos, 4, official_kept)
    np.testing.assert_allclose(share, reference["official_share"].to_numpy(), atol=1e-6, equal_nan=True)

    raw_n = reference["n"].to_numpy()
    ranked_n = ranked.set_index("variable_id")["n"]
    assert any(ranked_n.loc[v] < raw_n[v] for v in ranked_n.index), "transformed overlap is smaller"


def test_official_share_uses_the_matrix_it_is_given_for_its_denominator():
    raw, official = _fixture(seed=2)
    ranked = one_vs_all_ranked(raw, list(range(raw.shape[1])), {}, 0, KEYS, min_overlap=3, official_matrix=official)
    share = official_share_one_vs_all(raw, official, 0, min_overlap=3)
    by_id = ranked.set_index("variable_id")["official_share"]
    np.testing.assert_allclose(by_id.to_numpy(), share[by_id.index.to_numpy()], atol=1e-7)


def test_missing_flags_count_in_the_denominator_but_not_the_numerator():
    raw = np.array([[1, 1], [2, 2], [3, 3], [4, 4]], dtype=np.float32)
    keys = [("A", 2000 + i) for i in range(4)]
    official = np.array([[1, 1], [1, np.nan], [1, 0], [np.nan, 1]], dtype=np.float32)
    share = official_share_one_vs_all(raw, official, 0, min_overlap=1)
    # candidate 1: official on both sides at row 0 only -> 1 of 4 overlapping cells
    assert share[1] == pytest.approx(0.25)
    assert keys  # alignment of the fixture


def test_diagnostics_match_reference_for_any_batching():
    raw, _ = _fixture(seed=9, n_cols=25)
    areas = [k[0] for k in KEYS]
    years = [k[1] for k in KEYS]
    reference = _reference_ranked(raw, KEYS, 0, 0)
    for batch_bytes in (TINY_BATCH, 8 * 40 * 4, 2**30):
        np.testing.assert_array_equal(
            count_distinct_groups_in_overlap(raw, 0, areas, batch_bytes=batch_bytes), reference["n_areas"]
        )
        np.testing.assert_array_equal(
            count_distinct_groups_in_overlap(raw, 0, years, batch_bytes=batch_bytes), reference["n_years"]
        )
        year_min, year_max = overlap_year_range(raw, 0, years, batch_bytes=batch_bytes)
        np.testing.assert_array_equal(year_min, reference["year_min"])
        np.testing.assert_array_equal(year_max, reference["year_max"])


def test_groups_need_not_be_contiguous_or_sorted():
    raw, _ = _fixture(seed=4, n_cols=10)
    order = np.random.default_rng(0).permutation(len(KEYS))
    shuffled = raw[order]
    shuffled_keys = [KEYS[i] for i in order]
    areas = [k[0] for k in shuffled_keys]
    years = [k[1] for k in shuffled_keys]
    expected = _reference_ranked(raw, KEYS, 0, 0)
    np.testing.assert_array_equal(count_distinct_groups_in_overlap(shuffled, 0, areas), expected["n_areas"])
    year_min, year_max = overlap_year_range(shuffled, 0, years)
    np.testing.assert_array_equal(year_min, expected["year_min"])
    np.testing.assert_array_equal(year_max, expected["year_max"])
    pd.testing.assert_frame_equal(
        one_vs_all_ranked(shuffled, list(range(10)), {}, 0, shuffled_keys, min_overlap=3),
        one_vs_all_ranked(raw, list(range(10)), {}, 0, KEYS, min_overlap=3),
        check_exact=False, atol=1e-5,
    )


def _reference_gap(raw, target, keys, recent_years=5):
    areas = np.array([k[0] for k in keys])
    years = np.array([k[1] for k in keys])
    present = ~np.isnan(raw[:, target])
    n_cols = raw.shape[1]
    if not present.any():
        return None
    eligible = np.isin(areas, areas[present]) & (years >= years[present].min()) & (years <= years.max())
    gap = eligible & ~present
    recent = gap & (years >= years.max() - (recent_years - 1))
    out = {"gap_fill_n": [], "gap_fill_share": [], "gap_fill_recent_share": []}
    for j in range(n_cols):
        have = ~np.isnan(raw[:, j])
        out["gap_fill_n"].append(int((gap & have).sum()))
        out["gap_fill_share"].append((gap & have).sum() / gap.sum() if gap.sum() else np.nan)
        out["gap_fill_recent_share"].append((recent & have).sum() / recent.sum() if recent.sum() else np.nan)
    return int(gap.sum()), out


@pytest.mark.parametrize("batch_bytes", [TINY_BATCH, 8 * 84 * 3, 2**30])
def test_gap_coverage_matches_reference_for_any_batching(batch_bytes):
    raw, _ = _fixture(seed=6, n_cols=20)
    result = gap_coverage(raw, 0, KEYS, batch_bytes=batch_bytes)
    missing_n, expected = _reference_gap(raw, 0, KEYS)
    assert (result["target_missing_n"] == missing_n).all()
    np.testing.assert_array_equal(result["gap_fill_n"], expected["gap_fill_n"])
    np.testing.assert_allclose(result["gap_fill_share"], expected["gap_fill_share"], equal_nan=True)
    np.testing.assert_allclose(result["gap_fill_recent_share"], expected["gap_fill_recent_share"], equal_nan=True)


def test_gap_coverage_with_an_absent_target_is_unchanged():
    raw, _ = _fixture()
    result = gap_coverage(raw, 3, KEYS)  # column 3 is all-NaN
    assert (result["target_missing_n"] == 0).all() and result["gap_fill_share"].isna().all()


def _peak_bytes(call) -> int:
    tracemalloc.start()
    try:
        call()
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def test_temporary_memory_does_not_grow_with_the_number_of_candidates():
    """Not a timing or RSS assertion: allocated bytes inside the call, as seen by
    tracemalloc, for 4x the candidates, stay close to flat (before batching the
    overlap masks and float64 copies made it grow about 4x)."""
    rows = 4000
    keys = [(f"A{i // 50}", 1950 + i % 50) for i in range(rows)]
    rng = np.random.default_rng(1)

    def run(width):
        matrix = rng.standard_normal((rows, width), dtype=np.float32)
        matrix[rng.random(matrix.shape, dtype=np.float32) < 0.25] = np.nan
        official = (rng.random(matrix.shape, dtype=np.float32) < 0.7).astype(np.float32)
        official[np.isnan(matrix)] = np.nan
        variables = list(range(width))
        return _peak_bytes(lambda: (
            one_vs_all_ranked(matrix, variables, {}, 0, keys, official_matrix=official),
            gap_coverage(matrix, 0, keys),
            official_share_one_vs_all(matrix, official, 0),
        ))

    narrow, wide = run(300), run(1200)
    assert wide < 1.5 * narrow, (narrow, wide)
