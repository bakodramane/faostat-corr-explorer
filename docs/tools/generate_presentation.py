"""
Generates docs/FAOSTAT_Correlation_Explorer_Presentation.pptx (review item
5.3): an 18-22 slide, 16:9 deck for a ~30 minute talk (including a live
demo) to FAO staff working on data-point imputation and analysis.

No FAO logo, emblem, or official template is used - the title slide leaves
a note for the presenter to apply the approved corporate template
themselves. The presenter's own name is a placeholder.

Run from the repository root, after docs/figures/ has been populated:

    python docs/tools/generate_presentation.py
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
FIGURES_DIR = REPO_ROOT / "docs" / "figures"
sys.path.insert(0, str(REPO_ROOT / "src"))

from pptx import Presentation  # noqa: E402
from pptx.dml.color import RGBColor  # noqa: E402
from pptx.enum.text import PP_ALIGN  # noqa: E402
from pptx.util import Emu, Inches, Pt  # noqa: E402

OUT_PATH = REPO_ROOT / "docs" / "FAOSTAT_Correlation_Explorer_Presentation.pptx"
TOOL_VERSION = "0.9.0"

# Neutral, one-accent palette (no corporate template) - a dark slate for
# text, a single blue accent for emphasis and diagrams (matching the
# dashboard theme in .streamlit/config.toml), light grey for secondary
# panels. Chosen for legibility (body text >= 18pt everywhere) rather than
# brand identity, per the brief's own instruction not to use FAO's own
# visual identity here.
INK = RGBColor(0x1C, 0x24, 0x30)
ACCENT = RGBColor(0x0B, 0x5C, 0xAD)
ACCENT_LIGHT = RGBColor(0xDC, 0xEA, 0xFD)
GREY = RGBColor(0x5B, 0x63, 0x70)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.5)


def new_presentation() -> Presentation:
    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H
    return prs


def blank_slide(prs: Presentation):
    return prs.slides.add_slide(prs.slide_layouts[6])  # blank layout


def add_textbox(slide, left, top, width, height, text, *, size=18, bold=False, color=INK, align=PP_ALIGN.LEFT):
    box = slide.shapes.add_textbox(left, top, width, height)
    tf = box.text_frame
    tf.word_wrap = True
    lines = text.split("\n")
    for i, line in enumerate(lines):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.text = line
        para.alignment = align
        for run in para.runs:
            run.font.size = Pt(size)
            run.font.bold = bold
            run.font.color.rgb = color
    return box


def add_title(slide, text, subtitle=None):
    add_textbox(slide, Inches(0.6), Inches(0.35), Inches(12.1), Inches(1.0), text, size=32, bold=True, color=INK)
    if subtitle:
        add_textbox(slide, Inches(0.6), Inches(1.05), Inches(12.1), Inches(0.6), subtitle, size=18, color=GREY)
    line = slide.shapes.add_shape(1, Inches(0.6), Inches(1.55), Inches(12.1), Pt(2.5))
    line.fill.solid()
    line.fill.fore_color.rgb = ACCENT
    line.line.fill.background()
    return line


def add_bullets(slide, items, *, left=Inches(0.8), top=Inches(1.9), width=Inches(11.7), height=Inches(4.8), size=20):
    box = slide.shapes.add_textbox(left, top, width, height)
    tf = box.text_frame
    tf.word_wrap = True
    for i, item in enumerate(items):
        level = 0
        text = item
        if isinstance(item, tuple):
            level, text = item
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.text = text
        para.level = level
        para.font.size = Pt(size - level * 2)
        para.font.color.rgb = INK
        para.space_after = Pt(10)
    return box


def add_notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text


def add_figure(slide, filename, *, left=Inches(1.0), top=Inches(1.9), max_width=Inches(11.3), max_height=Inches(5.0), center_in=None):
    """Adds a screenshot sized to fit *within* (max_width, max_height),
    preserving its real aspect ratio - a dashboard screenshot's aspect ratio
    varies a lot (a tall ranked table vs. a wide heatmap), and sizing by
    width alone (this script's first version) let a portrait screenshot
    blow straight through the bottom of a fixed 7.5in-tall slide, silently
    clipped by PowerPoint with no error to catch it. `center_in`, if given
    (left, width), horizontally centres the fitted image within that band,
    for a slide whose image sits in text-free space narrower than the full
    slide width."""
    from PIL import Image

    path = FIGURES_DIR / filename
    if not path.exists():
        raise FileNotFoundError(
            f"Figure {filename!r} not found at {path}. Generate docs/figures/ first."
        )
    with Image.open(path) as im:
        px_w, px_h = im.size
    aspect = px_h / px_w
    width = max_width
    height = Emu(int(width * aspect))
    if height > max_height:
        height = max_height
        width = Emu(int(height / aspect))
    if center_in is not None:
        band_left, band_width = center_in
        left = Emu(int(band_left + (band_width - width) / 2))
    slide.shapes.add_picture(str(path), left, top, width=width, height=height)


def add_box(slide, left, top, width, height, text, *, fill=ACCENT_LIGHT, text_color=INK, size=16, bold=False):
    shape = slide.shapes.add_shape(1, left, top, width, height)  # rectangle
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    shape.line.color.rgb = ACCENT
    shape.line.width = Pt(1)
    tf = shape.text_frame
    tf.word_wrap = True
    tf.text = text
    para = tf.paragraphs[0]
    para.alignment = PP_ALIGN.CENTER
    for run in para.runs:
        run.font.size = Pt(size)
        run.font.bold = bold
        run.font.color.rgb = text_color
    return shape


def add_arrow(slide, left, top, width, height):
    arrow = slide.shapes.add_shape(13, left, top, width, height)  # right arrow
    arrow.fill.solid()
    arrow.fill.fore_color.rgb = GREY
    arrow.line.fill.background()
    return arrow


def add_footer(slide, text):
    add_textbox(slide, Inches(0.6), Inches(7.05), Inches(10.0), Inches(0.35), text, size=11, color=GREY)


# --------------------------------------------------------------------------

def slide_title(prs):
    slide = blank_slide(prs)
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = INK
    add_textbox(slide, Inches(1.0), Inches(2.4), Inches(11.3), Inches(1.3), "FAOSTAT Correlation Explorer", size=44, bold=True, color=WHITE)
    add_textbox(slide, Inches(1.0), Inches(3.6), Inches(11.3), Inches(0.8), "Finding defensible predictor variables across FAOSTAT", size=22, color=ACCENT_LIGHT)
    add_textbox(slide, Inches(1.0), Inches(4.6), Inches(11.3), Inches(0.5), "Presenter: [Name], [Team]", size=18, color=WHITE)
    add_textbox(slide, Inches(1.0), Inches(5.05), Inches(11.3), Inches(0.5), f"[Date]  -  Explorer v{TOOL_VERSION}", size=16, color=ACCENT_LIGHT)
    add_textbox(
        slide, Inches(1.0), Inches(6.6), Inches(11.3), Inches(0.6),
        "Note to presenter: apply your team's approved corporate slide template before presenting this deck.",
        size=12, color=GREY,
    )
    add_notes(
        slide,
        "Welcome. Introduce yourself and the session's goal: by the end of this talk, "
        "the audience should know what the Correlation Explorer does, when to reach "
        "for it, and how to interpret what it shows. Mention this deck uses a neutral "
        "placeholder template - swap in the corporate one before presenting live. "
        "Housekeeping: ~30 minutes including a short live demo around slide 16.",
    )
    return slide


def slide_problem(prs):
    slide = blank_slide(prs)
    add_title(slide, "The problem", "Gaps in FAOSTAT series need defensible predictors")
    add_bullets(
        slide,
        [
            "FAOSTAT series have gaps: countries start and stop reporting, submissions lag, some cells are never collected.",
            "Filling a gap needs a predictor variable - something else, reported where the target is missing, that moves with it.",
            "Choosing that predictor by memory or ad hoc spreadsheet checks does not scale across thousands of variables, and is hard to defend or reproduce.",
            "The Explorer screens candidates systematically, across a single domain or across domains, and records exactly how each candidate was evaluated.",
        ],
        size=22,
    )
    add_footer(slide, "FAOSTAT Correlation Explorer")
    add_notes(
        slide,
        "Set up the motivation before any tool detail. Ask the room: how do you "
        "currently choose a predictor for a gap? Most answers involve manual, "
        "unrecorded judgement - that's the gap this tool closes.",
    )
    return slide


def slide_what_it_does(prs):
    slide = blank_slide(prs)
    add_title(slide, "What the Explorer does", "One diagram")
    y = Inches(2.2)
    box_w, box_h = Inches(2.6), Inches(1.0)
    gap = Inches(0.35)
    labels = ["FAOSTAT\ndomains", "Fetch & cache\n(API or bulk)", "Filter, transform,\nstandardise", "Correlate\n(pairwise-complete)", "Dashboard\n(3 pages)"]
    x = Inches(0.5)
    for i, label in enumerate(labels):
        add_box(slide, x, y, box_w, box_h, label, size=15, bold=True)
        if i < len(labels) - 1:
            add_arrow(slide, x + box_w + Inches(0.03), y + Inches(0.35), gap, Inches(0.3))
        x = x + box_w + gap + Inches(0.03)
    add_bullets(
        slide,
        [
            "Retrieves data once, caches it locally, then works fully offline against the cache.",
            "Computes correlations over the shared country-year cells of every pair of variables.",
            "Serves three dashboard views: correlate-against-one, a global leaderboard, and a within-domain heatmap.",
        ],
        top=Inches(3.7), size=20,
    )
    add_footer(slide, "FAOSTAT Correlation Explorer")
    add_notes(
        slide,
        "Walk left to right along the diagram once. Emphasise 'works offline against "
        "the cache' - this matters for anyone on a restricted network.",
    )
    return slide


def slide_data_model(prs):
    slide = blank_slide(prs)
    add_title(slide, "Data model", "Variables, the country-year panel, pooled correlation")
    add_bullets(
        slide,
        [
            "A variable is (domain, element, item) - for example Production of Wheat in QCL.",
            "Each variable is observed at (area, year) cells - a country-year panel.",
            "Two variables are correlated over the cells where both are present: pairwise-complete, not requiring every variable in scope to have data.",
            "This pools every country and year together into one coefficient per pair - simple, fast at scale, and the reason coverage (n) always needs checking alongside r.",
        ],
        size=22,
    )
    add_footer(slide, "FAOSTAT Correlation Explorer")
    add_notes(slide, "This is the one slide of pure data-model foundation - keep it brisk, the audience mostly needs the vocabulary (variable, cell, pairwise-complete) for later slides.")
    return slide


def slide_transform_chart(prs):
    slide = blank_slide(prs)
    add_title(slide, "Why the transform matters", "Wheat production vs. area harvested (illustrative data)")
    add_figure(
        slide, "transform_comparison.png", left=Inches(1.0), top=Inches(1.7),
        max_width=Inches(11.3), max_height=Inches(5.0),
        center_in=(Inches(1.0), Inches(11.3)),
    )
    add_textbox(
        slide, Inches(0.8), Inches(6.85), Inches(11.7), Inches(0.5),
        "Illustrative data. Raw levels mostly track a shared upward trend; logdiff strips the trend and shows the two series' actual year-to-year co-movement.",
        size=13, color=GREY,
    )
    add_notes(
        slide,
        "Point at the left panel first: the two lines look almost identical because both "
        "are dominated by the same upward trend - that similarity is mostly an artefact "
        "of scale and growth, not evidence of a real relationship. Then point at the "
        "right panel: logdiff removes that shared trend, and what's left is a genuine, "
        "noisier picture of how the two actually move together year to year. This is "
        "why logdiff is the tool's default transform, not levels.",
    )
    return slide


def slide_transforms_table(prs):
    slide = blank_slide(prs)
    add_title(slide, "Transforms at a glance", "What each removes, and when to use it")
    rows = [
        ("levels", "Nothing", "Raw comparison only"),
        ("log", "Multiplicative scale", "Right-skewed positive series"),
        ("growth", "Level / trend", "Year-on-year change (unbounded risk)"),
        ("logdiff (default)", "Level, symmetric & bounded", "Year-on-year change, safer than growth"),
        ("diff", "Level (trend)", "Change in original units"),
        ("within / within_log", "Country level & common year shocks", "Country-specific deviation"),
        ("rank", "Nonlinear monotone shape", "Spearman's method"),
    ]
    top = Inches(1.9)
    add_table(slide, ["Transform", "Removes", "When to use"], rows, top=top, col_widths=[Inches(3.0), Inches(4.3), Inches(4.6)])
    add_footer(slide, "FAOSTAT Correlation Explorer")
    add_notes(slide, "Don't read every row aloud - point at logdiff as the default and why (previous slide), then note 'within' as the tool for isolating a country's own deviation from a common trend, useful for detecting genuinely unusual national behaviour.")
    return slide


def add_table(slide, headers, rows, *, top, col_widths, left=Inches(0.7), row_height=Inches(0.55)):
    n_rows = len(rows) + 1
    n_cols = len(headers)
    width = sum(col_widths, Emu(0))
    height = row_height * n_rows
    table_shape = slide.shapes.add_table(n_rows, n_cols, left, top, width, height)
    table = table_shape.table
    for i, w in enumerate(col_widths):
        table.columns[i].width = w
    for j, h in enumerate(headers):
        cell = table.cell(0, j)
        cell.text = h
        for para in cell.text_frame.paragraphs:
            para.font.size = Pt(16)
            para.font.bold = True
            para.font.color.rgb = WHITE
        cell.fill.solid()
        cell.fill.fore_color.rgb = ACCENT
    for i, row in enumerate(rows, start=1):
        for j, value in enumerate(row):
            cell = table.cell(i, j)
            cell.text = str(value)
            for para in cell.text_frame.paragraphs:
                para.font.size = Pt(15)
                para.font.color.rgb = INK
            cell.fill.solid()
            cell.fill.fore_color.rgb = WHITE if i % 2 else ACCENT_LIGHT
    return table_shape


def slide_flags(prs):
    slide = blank_slide(prs)
    add_title(slide, "Observation flags", "Why imputed cells make correlations circular")
    add_bullets(
        slide,
        [
            "Every FAOSTAT cell carries a flag: official (A), estimated/forecast/imputed (E/F/I), or other.",
            "If production is partly estimated from area harvested and an assumed yield, correlating the two partly just restates that estimation rule.",
            "flag_filter (all / exclude_estimated / official_only) checks whether a correlation survives once estimated or imputed cells are excluded.",
            "official_share, shown for every candidate: the share of its overlap with the target flagged official on both sides - a high r with a low official_share is exactly this risk.",
        ],
        size=21,
    )
    add_footer(slide, "FAOSTAT Correlation Explorer")
    add_notes(
        slide,
        "This is one of the two or three most important slides in the deck for a "
        "statistician audience. Give a concrete example: if you're screening a "
        "predictor for imputing production, and the two are correlated partly because "
        "one was estimated from the other, official_share going low under scrutiny is "
        "the tell.",
    )
    return slide


def slide_relationships(prs):
    slide = blank_slide(prs)
    add_title(slide, "Relationships by definition", "Yield, cross-domain duplicates, derived domains")
    add_bullets(
        slide,
        [
            "Some pairs are related by construction, not by any real-world phenomenon:",
            (1, "Yield vs. its own production and area (or carcass weight vs. animals, for livestock)"),
            (1, "The same item shared across two domains with a common item classification"),
            (1, "A domain mechanically derived from another (Value of Production, Production Indices)"),
            "These are classified automatically and excluded from the ranked results by default (--mechanical exclude), so a genuinely informative pair can take the freed slot.",
            "A 'tag' mode keeps them, labelled, with a toggle to hide them in the dashboard.",
        ],
        size=20,
    )
    add_footer(slide, "FAOSTAT Correlation Explorer")
    add_notes(slide, "Reassure the audience this runs automatically - they don't need to spot these by eye, though the toggle lets them double-check.")
    return slide


def slide_reading_a_coefficient(prs):
    slide = blank_slide(prs)
    add_title(slide, "Reading a coefficient", "Coverage, transform robustness, confidence interval, country spread")
    add_bullets(
        slide,
        [
            "n: shared cells. Countries / Years: distinct countries and years - more conservative, since FAOSTAT cells cluster by country.",
            "Transform robustness tab: compares the same pair under every transform (plus exact Spearman) in one click and flags trend or scale artefacts.",
            "95% confidence interval (Fisher z, using n_eff = countries) and a 5% FDR screening flag across the candidates shown.",
            "Per-country spread: median r, IQR, and share of countries sharing the pooled sign - exposing heterogeneity behind a pooled r.",
        ],
        size=20,
    )
    add_footer(slide, "FAOSTAT Correlation Explorer")
    add_notes(slide, "This slide is the statistical core of 'don't just look at r'. Point out the Transform robustness tab added in v0.9.0: one click checks whether a strong levels correlation survives logdiff and within_log. If time is short, this and the flags slide are the two to protect.")
    return slide


def slide_imputation_score(prs):
    slide = blank_slide(prs)
    add_title(slide, "From correlation to imputation", "Gap coverage and the imputation score")
    add_bullets(
        slide,
        [
            "A strong correlate is only useful for imputation if it's actually present where the target is missing.",
            "gap_fill_share: of the target's own missing eligible cells, the share the candidate covers (overall, and over the most recent five years).",
            "imputation_score = |r| x gap_fill_share - a heuristic ranking aid combining strength of relationship with practical coverage, not a validated score.",
        ],
        size=22,
    )
    add_footer(slide, "FAOSTAT Correlation Explorer")
    add_notes(slide, "Emphasise 'heuristic, not validated' - this is a ranking aid to shortlist candidates for the backtest (next slide), not a final answer.")
    return slide


def slide_backtest(prs):
    slide = blank_slide(prs)
    add_title(slide, "Backtesting a candidate against simple baselines")
    add_bullets(
        slide,
        [
            "Holds out either a random 10% of the target's cells, or each country's own most recent 3 years (respecting any active candidate lag).",
            "Two models: per-country ratio and per-country log-linear - each with a pooled fallback for thin countries.",
            "Compared once against target-only baselines (carry-forward, linear interpolation, per-country trend), with an MdAPE bar chart and margin over the best baseline.",
            "Metrics: MAE, median absolute percentage error (MdAPE), and coverage - downloadable as CSV or Excel with full provenance.",
            "A transparent benchmark for imputation usability - explicitly not FAO's production imputation methodology.",
        ],
        size=20,
    )
    add_footer(slide, "FAOSTAT Correlation Explorer")
    add_notes(slide, "If the audience asks 'is this how FAO actually imputes', the answer is no - say so directly, as the last bullet states. Mention that v0.9.0 shows baselines once, plots each model's MdAPE against the best baseline, and exports the benchmark table.")
    return slide


def slide_residuals(prs):
    slide = blank_slide(prs)
    add_title(slide, "Data validation: residual-based outlier review")
    add_bullets(
        slide,
        [
            "A robust (Theil-Sen) fit of the selected pair - resistant to being dragged off by the very outliers it needs to flag.",
            "The 25 country-years with the largest standardised residual are highlighted in red on the scatter (with the pooled robust line) and listed in the Residual review tab.",
            "The table and data-review CSV show country names, raw and transformed values, outlier severity, and both variables' FAOSTAT observation flags.",
            "A screening aid for data-quality review - unit errors, duplicated rows, and genuine one-off events all produce large residuals; only inspection tells them apart.",
        ],
        size=20,
    )
    add_footer(slide, "FAOSTAT Correlation Explorer")
    add_notes(slide, "Good moment to mention this doubles as a submission-review tool, not just a correlation feature - see use case 3 coming up. Highlight that v0.9.0 shows country names and both variables' FAOSTAT flags right in the review table.")
    return slide


def slide_use_case(prs, number, title, steps, note):
    slide = blank_slide(prs)
    add_title(slide, f"Use case {number}: {title}")
    add_bullets(slide, [(0, s) for s in steps], size=21)
    add_footer(slide, "FAOSTAT Correlation Explorer")
    add_notes(slide, note)
    return slide


def slide_demo(prs, number, title, figure, callouts, note):
    slide = blank_slide(prs)
    add_title(slide, f"Demo, page {number}: {title}")
    add_figure(
        slide, figure, left=Inches(0.5), top=Inches(1.7),
        max_width=Inches(9.8), max_height=Inches(5.1),
        center_in=(Inches(0.5), Inches(9.8)),
    )
    add_bullets(
        slide,
        callouts,
        left=Inches(10.6), top=Inches(1.9), width=Inches(2.4), height=Inches(4.8), size=14,
    )
    add_textbox(slide, Inches(0.8), Inches(6.85), Inches(9.4), Inches(0.5), "Illustrative data.", size=12, color=GREY)
    add_notes(slide, note)
    return slide


def slide_limitations(prs):
    slide = blank_slide(prs)
    add_title(slide, "Limitations and good practice")
    add_bullets(
        slide,
        [
            "Correlation is not causation; many high correlations across thousands of pairs arise by chance.",
            "A pooled r can mask real heterogeneity across countries - always check the per-country spread.",
            "The backtest is a transparent benchmark, not FAO's production imputation methodology.",
            "Always record the full configuration (transform, scope, flag filter, data vintage) alongside any figure you report - the Excel export's About sheet does this automatically.",
        ],
        size=21,
    )
    add_footer(slide, "FAOSTAT Correlation Explorer")
    add_notes(slide, "Land this slide plainly - it's the 'use this responsibly' message, worth its own beat rather than rushing past it.")
    return slide


def slide_getting_started(prs):
    slide = blank_slide(prs)
    add_title(slide, "Getting started")
    add_bullets(
        slide,
        [
            "Install: pip install -e . in a Python 3.11+ virtual environment.",
            "No credentials needed to start: faostat-corr build --domain WCAD --source bulk.",
            "A shared team instance is documented in README.md: one shared cache, a scheduled refresh/correlate job, Streamlit on an internal host.",
            "Full detail: docs/FAOSTAT_Correlation_Explorer_User_Guide.docx.",
        ],
        size=22,
    )
    add_footer(slide, "FAOSTAT Correlation Explorer")
    add_notes(slide, "Point explicitly at the user guide as the reference document - this deck is the overview, the guide is what they'll actually use day to day.")
    return slide


def slide_questions(prs):
    slide = blank_slide(prs)
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = INK
    add_textbox(slide, Inches(1.0), Inches(3.0), Inches(11.3), Inches(1.2), "Questions", size=44, bold=True, color=WHITE)
    add_textbox(slide, Inches(1.0), Inches(4.1), Inches(11.3), Inches(0.6), "docs/FAOSTAT_Correlation_Explorer_User_Guide.docx", size=18, color=ACCENT_LIGHT)
    add_notes(slide, "Open the floor. Have the dashboard still running in a browser tab in case a question is best answered by showing it live.")
    return slide


def slide_demo_script_appendix(prs):
    slide = blank_slide(prs)
    add_title(slide, "Appendix: live demo script", "Five minutes, numbered steps, with a screenshot fallback for each")
    add_bullets(
        slide,
        [
            "1. Open the Explorer. Select domain QCL, target = Production - Wheat (t); note the scope KPI strip and Imputation focus table view. [Fallback: slide 16 screenshot.]",
            "2. Open 'Filter candidates' to show post-ranking filters (domain, search, sign, FDR, gap fill, official share). [Fallback: slide 16.]",
            "3. Click a candidate row to open the Pair Inspector directly beneath the table: inspect Scatter & fit, Transform robustness, Country consistency & time series (Raw levels gap shading), and Residual review. [Fallback: slide 17 screenshot.]",
            "4. Scroll to \"Test as a predictor\"; select top candidates and compare their MdAPE bars against the red dashed best-baseline line. [Fallback: describe metrics from slide 11.]",
            "5. Switch to the Leaderboard page (deduplicated pairs, compact config label, sign & cross-domain filters), select a row to verify its rebuilt Pair Inspector, and show the Excel About sheet. [Fallback: slide 18 screenshot.]",
        ],
        size=17,
    )
    add_footer(slide, "FAOSTAT Correlation Explorer")
    add_notes(
        slide,
        "This is the presenter's own script for slides 16-18's live demo, kept here "
        "as a fallback reference slide (or read from these speaker notes without "
        "displaying the slide, if the room prefers). If the live app is unavailable "
        "at any step, use that step's paired screenshot slide instead and narrate "
        "what would happen.",
    )
    return slide


def build() -> None:
    prs = new_presentation()

    slide_title(prs)
    slide_problem(prs)
    slide_what_it_does(prs)
    slide_data_model(prs)
    slide_transform_chart(prs)
    slide_transforms_table(prs)
    slide_flags(prs)
    slide_relationships(prs)
    slide_reading_a_coefficient(prs)
    slide_imputation_score(prs)
    slide_backtest(prs)
    slide_residuals(prs)
    slide_use_case(
        prs, 1, "Predictor for a missing production series",
        [
            "Open the Explorer with the incomplete series as the target.",
            "Shortlist candidates with high |r|, adequate n_areas, and high gap_fill_share.",
            "Backtest the shortlist; compare MAE/MdAPE against carry-forward and interpolation.",
            "Check official_share and the relationship-by-definition flag before finalising.",
        ],
        "Walk through this as the canonical workflow - most of what follows (use "
        "cases 2 and 3) is a variation on this same loop.",
    )
    slide_use_case(
        prs, 2, "Nowcasting the latest year",
        [
            "Set a candidate lag (1-3 years) under Advanced parameters in the Explorer sidebar.",
            "Lag applies end to end: ranking, gap coverage (t - lag covers a gap at t), official share, country spread, Pair Inspector, and backtest.",
            "Check the backtest under the last_years holdout scheme, which mirrors nowcasting directly.",
        ],
        "Useful for anyone needing this year's figure before the target series itself is reported.",
    )
    slide_use_case(
        prs, 3, "Reviewing a data submission",
        [
            "Select the new submission as the target against a closely related, already-validated variable.",
            "Open the Pair Inspector's Scatter & fit and Residual review tabs for that pair.",
            "Export the flagged country-years (with country names, raw levels, and FAOSTAT flags) and check each against the submission.",
        ],
        "Frame this as a data-quality use case distinct from imputation - the same feature, a different purpose.",
    )
    slide_demo(
        prs, 1, "explorer",
        "home_explorer_ranked.png",
        [
            "Scope KPI bar & freshness popover",
            "Filter candidates & Table view presets",
            "Gap fill %, Imputation score & Official %",
        ],
        "Use this screenshot if the live demo (steps 1-2) isn't available.",
    )
    slide_demo(
        prs, 2, "pair inspector",
        "home_detail_scatter.png",
        [
            "KPI strip: r, n, 95% CI, official share, country spread",
            "Scatter with pooled Theil-Sen line & red outliers",
            "Tabs: Transform robustness, Country consistency, Residual review",
        ],
        "Fallback for live-demo step 3. Remind the room that Transform robustness, Country consistency & time series (with raw-level gap shading), and Residual review sit right beside Scatter & fit.",
    )
    slide_demo(
        prs, 3, "leaderboard & inspector",
        "leaderboard_overview.png",
        [
            "One build config, mirrored pairs deduplicated",
            "Cross-domain, sign & variable search filters",
            "Shared Pair Inspector, verified against stored r & n",
        ],
        "Fallback for live-demo step 5.",
    )
    slide_limitations(prs)
    slide_getting_started(prs)
    slide_questions(prs)
    slide_demo_script_appendix(prs)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PATH))
    print(f"Wrote {OUT_PATH} ({len(prs.slides)} slides)")


if __name__ == "__main__":
    build()
