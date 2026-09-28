"""
Generates docs/figures/transform_comparison.png (review item 5.1/5.3):
wheat production and area harvested for one synthetic country, in raw
levels versus logdiff, showing directly why a transform is needed before
correlating (raw levels mostly track a shared upward trend; logdiff strips
that trend and leaves the two series' actual year-to-year co-movement).

Reads the same synthetic cache scripts/make_demo_data.py writes - run that
first. Uses real output from this tool's own transform function
(transform.transforms.apply_transform), not a hand-drawn illustration, so
the chart is an honest picture of what the tool actually computes.

Run from the repository root:

    python docs/tools/make_transform_chart.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from faostat_corr.storage.cache import load_raw_multi  # noqa: E402
from faostat_corr.transform.transforms import apply_transform  # noqa: E402
from faostat_corr.transform.wide import build_wide_matrix  # noqa: E402

OUT_PATH = REPO_ROOT / "docs" / "figures" / "transform_comparison.png"
COUNTRY = "231"  # United States of America, in scripts/make_demo_data.py
COUNTRY_LABEL = "United States of America"
ITEM_CODE = "15"  # Wheat
PRODUCTION_VAR = ("QCL", "5510", ITEM_CODE)
AREA_VAR = ("QCL", "5312", ITEM_CODE)


def main() -> None:
    raw = load_raw_multi(["QCL"])
    wide = build_wide_matrix(raw)
    production_index = wide.variables.index(PRODUCTION_VAR)
    area_index = wide.variables.index(AREA_VAR)

    country_mask = [key[0] == COUNTRY for key in wide.observation_keys]
    years = [key[1] for key, keep in zip(wide.observation_keys, country_mask) if keep]

    levels = wide.values[country_mask][:, [production_index, area_index]]
    logdiff = apply_transform(wide.values, wide.observation_keys, "logdiff")[country_mask][
        :, [production_index, area_index]
    ]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    ax = axes[0]
    ax.plot(years, levels[:, 0] / levels[0, 0] * 100, marker="o", label="Production (indexed to 100)")
    ax.plot(years, levels[:, 1] / levels[0, 1] * 100, marker="s", label="Area harvested (indexed to 100)")
    ax.set_title("Raw levels (indexed to first year)")
    ax.set_xlabel("Year")
    ax.set_ylabel("Index (first year = 100)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1]
    ax.plot(years, logdiff[:, 0], marker="o", label="Production (logdiff)")
    ax.plot(years, logdiff[:, 1], marker="s", label="Area harvested (logdiff)")
    ax.axhline(0, color="grey", linewidth=0.8)
    ax.set_title("logdiff (year-on-year log difference)")
    ax.set_xlabel("Year")
    ax.set_ylabel("ln(x_t) - ln(x_{t-1})")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    fig.suptitle(
        f"Wheat production vs. area harvested, {COUNTRY_LABEL} - illustrative data",
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=150)
    print(f"Wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
