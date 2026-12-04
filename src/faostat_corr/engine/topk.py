from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pandas as pd

from faostat_corr.engine.correlate import DEFAULT_MIN_OVERLAP, masked_pearson_cross
from faostat_corr.engine.relationships import classify_pair
from faostat_corr.transform.wide import VariableId

# At block_size=256 against ~20,000 variables (a large single domain, per
# architecture.md §4.1/§4.3), masked_pearson_cross's six intermediate
# products (n, Sx, Sy, Sxx, Syy, Sxy - review item C accumulates these in
# float64 rather than float32) are each block_size * n_vars * 8 bytes =~ 40
# MB, so the half dozen held at once during one block's computation stay
# under half a GB; the returned r and n are cast back to float32 before this
# function's own per-source-variable rows are built, so nothing downstream
# of masked_pearson_cross carries the float64 cost. Per-block peak memory is
# roughly `block_size * n_vars * 8 bytes * 6`, so scale block_size down for
# a wider multi-domain scope, or up if a narrower scope leaves memory to
# spare.
DEFAULT_BLOCK_SIZE = 256
DEFAULT_TOP_K = 50

MECHANICAL_MODES = ("exclude", "tag")
DEFAULT_MECHANICAL_MODE = "exclude"


def build_topk_blocks(
    matrix: np.ndarray,
    variables: list[VariableId],
    top_k: int = DEFAULT_TOP_K,
    block_size: int = DEFAULT_BLOCK_SIZE,
    min_overlap: int = DEFAULT_MIN_OVERLAP,
    mechanical: str = DEFAULT_MECHANICAL_MODE,
    relationship_lookup: dict[VariableId, dict] | None = None,
) -> Iterator[pd.DataFrame]:
    """Top-K correlates of every variable in `matrix`, processed in column
    blocks so peak memory is bounded by block_size * n_vars rather than the
    full n_vars^2 pairwise result (architecture.md §4.1). Each yielded
    DataFrame (columns var_a, var_b, r, n, relationship) covers one block's
    source variables; the caller should persist it immediately rather than
    accumulate across blocks, so the full result is never held in memory at
    once. Top-K is selected by |r| so strong negative correlates are kept
    alongside strong positive ones; callers wanting a specific sign can
    filter after the fact.

    `matrix` must already be transformed and standardised (see
    transform.standardize.standardize_columns) - this is the single-vector
    (correlate_one_vs_all) and full-matrix (masked_pearson) fast paths'
    shared assumption, extended here to a block-vs-full slice via
    masked_pearson_cross, so all three paths agree on the same input.

    `relationship_lookup` (engine.relationships.build_relationship_lookup),
    when given, classifies each candidate pair as related by construction -
    review item A4 - before top-K selection. With `mechanical="exclude"`
    (the default), a classified pair's r is set to NaN before ranking, so it
    never occupies a top-K slot and a genuinely informative pair can take
    its place instead; every row this yields is then "none" by construction.
    With `mechanical="tag"`, classified pairs are kept and ranked as normal,
    with their class recorded in the `relationship` column for the caller to
    filter or display. Passing no lookup (the default) classifies nothing -
    every row is "none" - which keeps this function's behaviour unchanged
    for a caller that predates this feature.
    """
    n_vars = matrix.shape[1]
    for start in range(0, n_vars, block_size):
        end = min(start + block_size, n_vars)
        block = matrix[:, start:end]
        r_block, n_block = masked_pearson_cross(block, matrix, min_overlap=min_overlap)
        yield _topk_for_block(
            r_block,
            n_block,
            variables,
            start,
            top_k,
            mechanical=mechanical,
            relationship_lookup=relationship_lookup,
        )


def _topk_for_block(
    r_block: np.ndarray,
    n_block: np.ndarray,
    variables: list[VariableId],
    block_start: int,
    top_k: int,
    *,
    mechanical: str = DEFAULT_MECHANICAL_MODE,
    relationship_lookup: dict[VariableId, dict] | None = None,
) -> pd.DataFrame:
    rows = []
    for local_i in range(r_block.shape[0]):
        source_index = block_start + local_i
        source_variable = variables[source_index]
        r_row = r_block[local_i].copy()
        r_row[source_index] = np.nan  # exclude self-correlation

        valid = np.flatnonzero(~np.isnan(r_row))
        if valid.size == 0:
            continue

        # Classification only ever runs over candidates that already passed
        # min_overlap (the `valid` set above) - a pair that failed overlap
        # is excluded from top-K regardless of its relationship, so there is
        # nothing to gain from classifying it too.
        relationships: dict[int, str] = {}
        if relationship_lookup is not None:
            relationships = {
                j: classify_pair(source_variable, variables[j], relationship_lookup, r=r_row[j])
                for j in valid
            }
            if mechanical == "exclude":
                mechanical_js = [j for j, rel in relationships.items() if rel != "none"]
                if mechanical_js:
                    r_row[mechanical_js] = np.nan
                    valid = np.flatnonzero(~np.isnan(r_row))
                    if valid.size == 0:
                        continue

        ranked = valid[np.argsort(-np.abs(r_row[valid]))][:top_k]

        rows.append(
            pd.DataFrame(
                {
                    "var_a": [source_variable] * len(ranked),
                    "var_b": [variables[j] for j in ranked],
                    "r": r_row[ranked],
                    "n": n_block[local_i, ranked].astype(np.int64),
                    "relationship": [relationships.get(j, "none") for j in ranked],
                }
            )
        )
    if not rows:
        return pd.DataFrame(columns=["var_a", "var_b", "r", "n", "relationship"])
    return pd.concat(rows, ignore_index=True)
