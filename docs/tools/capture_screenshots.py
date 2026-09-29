"""
Captures docs/figures/*.png from a running headless Streamlit instance
(review item 5.1), using Playwright against the synthetic demo cache
(scripts/make_demo_data.py) and correlation store built from it.

Prerequisite: launch the dashboard headless first, e.g.:

    streamlit run src/faostat_corr/app/Home.py --server.headless true --server.port 8600

Then, in a separate shell, with the same virtual environment:

    python docs/tools/capture_screenshots.py --base-url http://localhost:8600
"""

from __future__ import annotations

import argparse
from pathlib import Path

from playwright.sync_api import sync_playwright

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
FIGURES_DIR = REPO_ROOT / "docs" / "figures"

# The pip-installed playwright package's expected Chromium revision may not
# match the one this environment pre-installed under PLAYWRIGHT_BROWSERS_PATH
# (avoids a version-mismatch download attempt, which this sandboxed network
# would block anyway).
PINNED_CHROMIUM = Path("/opt/pw-browsers/chromium-1194/chrome-linux/chrome")


def screenshot_full(page, out_path: Path) -> None:
    """A full-page screenshot that actually captures Streamlit's whole
    layout: Streamlit's main content area (`[data-testid="stMain"]`) scrolls
    *internally* rather than growing the document body, so Playwright's own
    `full_page=True` (which measures `documentElement`'s scroll height, not
    an inner container's) silently truncates to one viewport's worth of
    content. Resizing the viewport itself to the content's actual height
    before shooting avoids that entirely."""
    height = page.eval_on_selector('[data-testid="stMain"]', "el => el.scrollHeight")
    page.set_viewport_size({"width": 1600, "height": min(int(height) + 40, 8000)})
    page.wait_for_timeout(300)
    page.screenshot(path=str(out_path))
    page.set_viewport_size({"width": 1600, "height": 1000})


def capture_home(page, base_url: str) -> None:
    page.goto(base_url, wait_until="networkidle")
    page.wait_for_selector("text=Correlates of:", timeout=20000)
    page.wait_for_timeout(1000)
    screenshot_full(page, FIGURES_DIR / "home_explorer_ranked.png")

    # Select the first row of the ranked dataframe to open the detail panel.
    # Streamlit's dataframe grid (data-testid "stDataFrame") is a
    # canvas-backed glide-data-grid widget with no per-cell DOM elements to
    # target by selector - the grid body is the first canvas inside it, and
    # a plain mouse click at pixel coordinates (header height + half a row
    # down, near the left edge for the row-selector column) is the only way
    # to select a row, the same as a real user clicking the grid.
    grid_canvas = page.locator("[data-testid='stDataFrame'] canvas").first
    if grid_canvas.count() > 0:
        box = grid_canvas.bounding_box()
        if box:
            header_height = 36
            row_height = 34
            page.mouse.click(box["x"] + 15, box["y"] + header_height + row_height / 2)
            page.wait_for_timeout(1500)
    page.wait_for_selector("text=transform =", timeout=20000)
    page.wait_for_timeout(1000)
    screenshot_full(page, FIGURES_DIR / "home_detail_scatter.png")


def capture_leaderboard(page, base_url: str) -> None:
    page.goto(f"{base_url}/Leaderboard", wait_until="networkidle")
    page.wait_for_selector("text=Leaderboard", timeout=20000)
    page.wait_for_timeout(2000)
    screenshot_full(page, FIGURES_DIR / "leaderboard_overview.png")


def capture_heatmap(page, base_url: str) -> None:
    page.goto(f"{base_url}/Heatmap", wait_until="networkidle")
    page.wait_for_selector("text=Within-domain heatmap", timeout=20000)
    page.wait_for_timeout(2500)
    screenshot_full(page, FIGURES_DIR / "heatmap_overview.png")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://localhost:8600")
    args = parser.parse_args()

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    with sync_playwright() as p:
        launch_kwargs = {"executable_path": str(PINNED_CHROMIUM)} if PINNED_CHROMIUM.exists() else {}
        browser = p.chromium.launch(**launch_kwargs)
        page = browser.new_page(viewport={"width": 1600, "height": 1000})
        try:
            capture_home(page, args.base_url)
            capture_leaderboard(page, args.base_url)
            capture_heatmap(page, args.base_url)
        finally:
            browser.close()

    print(f"Wrote screenshots to {FIGURES_DIR}")


if __name__ == "__main__":
    main()
