"""
Captures docs/figures/*.png from a running headless Streamlit instance
(review item 5.1), using Playwright against the synthetic demo cache
(scripts/make_demo_data.py) and correlation store built from it - see
docs/figures/SOURCES.md for the full regeneration recipe.

Prerequisite: launch the dashboard headless first, from the repository root
so .streamlit/config.toml (the theme) is picked up, e.g.:

    streamlit run src/faostat_corr/app/Home.py --server.headless true --server.port 8600

Then, in a separate shell, with the same virtual environment:

    python docs/tools/capture_screenshots.py --base-url http://localhost:8600

Playwright needs a Chromium build. `python -m playwright install chromium`
installs the one it expects; to reuse a Chromium that is already on disk
instead (an older Playwright-managed build works), pass its executable with
--chromium or set PLAYWRIGHT_CHROMIUM.

Each figure is a crop of one section of the page, not the whole page, so it
reads at the size the user guide prints it.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from playwright.sync_api import Page, sync_playwright

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
FIGURES_DIR = REPO_ROOT / "docs" / "figures"
VIEWPORT = {"width": 1500, "height": 1000}
TARGET = "[QCL] Production - Wheat (t)"
# Row of the ranked table opened in the Pair Inspector: [QCL] Area harvested -
# Rice, paddy (ha), sixth by |r| under the default settings on the (now
# deterministic) demo cache - a pair that is r = 0.99 in levels but near zero
# under logdiff, the guide's transform-robustness example.
INSPECT_ROW = 5
MAIN = "[data-testid='stMain']"


def settle(page: Page, ms: int = 1200) -> None:
    """Wait for Streamlit to finish rerunning (its status widget disappears)
    and for charts to draw."""
    page.wait_for_timeout(300)
    page.wait_for_function(
        "() => !document.querySelector('[data-testid=\"stStatusWidget\"]')", timeout=60000
    )
    page.wait_for_timeout(ms)


def expand_to_content(page: Page) -> None:
    """Streamlit's main area scrolls internally rather than growing the
    document, so a screenshot only ever sees one viewport. Growing the
    viewport to the content's own height first makes every section's
    bounding box absolute and visible."""
    height = page.eval_on_selector(MAIN, "el => el.scrollHeight")
    page.set_viewport_size({"width": VIEWPORT["width"], "height": min(int(height) + 40, 12000)})
    page.wait_for_timeout(500)


def top_of(page: Page, locator) -> float:
    return locator.first.bounding_box()["y"]


def bottom_of(page: Page, locator) -> float:
    box = locator.first.bounding_box()
    return box["y"] + box["height"]


def shoot(
    page: Page, name: str, top: float, bottom: float, *, include_sidebar: bool = False, pad: int = 12
) -> None:
    """Screenshot the band between `top` and `bottom` (page pixels), across
    the main area only unless `include_sidebar`."""
    main = page.locator(MAIN).bounding_box()
    x = 0 if include_sidebar else main["x"]
    width = main["x"] + main["width"] - x
    clip = {"x": x, "y": max(0, top - pad), "width": width, "height": bottom - top + 2 * pad}
    page.screenshot(path=str(FIGURES_DIR / name), clip=clip)
    print(f"  {name}: {int(clip['width'])} x {int(clip['height'])}")


def reset_viewport(page: Page) -> None:
    page.set_viewport_size(VIEWPORT)
    page.wait_for_timeout(300)


def click_grid_row(page: Page, grid, row: int = 0) -> None:
    """Streamlit's dataframe is a canvas-backed grid with no per-cell DOM
    elements, so a row is selected the way a user does it: a click on the
    row-selection column, in the middle of the given row (35 px rows below a
    35 px header)."""
    grid.scroll_into_view_if_needed()
    box = grid.locator("canvas").first.bounding_box()
    page.mouse.click(box["x"] + 14, box["y"] + 35 + 35 * row + 17)


def choose(page: Page, label: str, text: str) -> None:
    """Pick `text` in the selectbox whose label is `label`."""
    box = page.locator("[data-testid='stSelectbox']").filter(has_text=label).first
    box.locator("input").click()
    page.keyboard.type(text)
    page.keyboard.press("Enter")


def capture_home(page: Page, base_url: str) -> None:
    page.goto(base_url, wait_until="networkidle")
    page.get_by_text("Find a target variable").wait_for(timeout=60000)
    settle(page)
    choose(page, "Target variable", TARGET)
    page.get_by_text(f"Correlates of {TARGET}").wait_for(timeout=60000)
    settle(page)

    expand_to_content(page)
    shoot(
        page, "home_explorer_ranked.png",
        top_of(page, page.locator(MAIN + " h1")),
        bottom_of(page, page.locator(MAIN + " [data-testid='stDataFrame']")) + 50,
        include_sidebar=True,
    )
    reset_viewport(page)

    click_grid_row(page, page.locator(MAIN + " [data-testid='stDataFrame']").first, INSPECT_ROW)
    page.get_by_text("Correlation (r)").wait_for(timeout=60000)
    settle(page, 2500)
    expand_to_content(page)
    inspector_top = top_of(page, page.get_by_role("heading", name="Pair inspector"))
    tab_panel = page.locator("[role='tabpanel']").filter(visible=True)
    shoot(page, "home_detail_scatter.png", inspector_top, bottom_of(page, tab_panel))
    reset_viewport(page)

    page.get_by_role("tab", name="Transform robustness").click()
    settle(page, 2000)
    expand_to_content(page)
    shoot(
        page, "home_robustness.png", inspector_top,
        bottom_of(page, page.locator("[role='tabpanel']").filter(visible=True)),
    )
    reset_viewport(page)

    page.get_by_role("tab", name="Country consistency & time series").click()
    settle(page, 2000)
    expand_to_content(page)
    panel = page.locator("[role='tabpanel']").filter(visible=True)
    shoot(page, "home_country_consistency.png", top_of(page, panel) + 8, bottom_of(page, panel), pad=0)
    reset_viewport(page)

    picker = page.locator("[data-testid='stMultiSelect']").filter(has_text="Candidates to test").first
    picker.scroll_into_view_if_needed()
    picker.locator("input").click()
    for _ in range(3):
        page.keyboard.press("Enter")
        page.wait_for_timeout(400)
    page.keyboard.press("Escape")
    settle(page, 2500)
    expand_to_content(page)
    shoot(
        page, "home_backtest.png",
        top_of(page, page.get_by_role("heading", name="Test as a predictor")),
        page.locator(MAIN).bounding_box()["height"] - 20,
    )
    reset_viewport(page)


def capture_leaderboard(page: Page, base_url: str) -> None:
    page.goto(f"{base_url}/Leaderboard", wait_until="networkidle")
    page.get_by_role("heading", name="Leaderboard").wait_for(timeout=60000)
    settle(page, 2000)
    click_grid_row(page, page.locator(MAIN + " [data-testid='stDataFrame']").first)
    page.get_by_text("Correlation (r)").wait_for(timeout=60000)
    settle(page, 2500)
    expand_to_content(page)
    shoot(
        page, "leaderboard_overview.png",
        top_of(page, page.locator(MAIN + " h1")),
        bottom_of(page, page.locator("[role='tabpanel']").filter(visible=True)),
        include_sidebar=True,
    )
    reset_viewport(page)


def capture_heatmap(page: Page, base_url: str) -> None:
    page.goto(f"{base_url}/Heatmap", wait_until="networkidle")
    page.get_by_role("heading", name="Within-domain heatmap").wait_for(timeout=60000)
    settle(page, 2500)
    expand_to_content(page)
    shoot(
        page, "heatmap_overview.png",
        top_of(page, page.locator(MAIN + " h1")),
        bottom_of(page, page.locator(MAIN + " [data-testid='stVegaLiteChart']")),
        include_sidebar=True,
    )
    reset_viewport(page)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://localhost:8600")
    parser.add_argument(
        "--chromium",
        default=os.environ.get("PLAYWRIGHT_CHROMIUM"),
        help="Path to a Chromium executable to use instead of Playwright's own download.",
    )
    args = parser.parse_args()

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        launch_kwargs = {"executable_path": args.chromium} if args.chromium else {}
        browser = p.chromium.launch(**launch_kwargs)
        page = browser.new_page(viewport=VIEWPORT, device_scale_factor=1.5)
        try:
            capture_home(page, args.base_url)
            capture_leaderboard(page, args.base_url)
            capture_heatmap(page, args.base_url)
        finally:
            browser.close()
    print(f"Wrote screenshots to {FIGURES_DIR}")


if __name__ == "__main__":
    main()
