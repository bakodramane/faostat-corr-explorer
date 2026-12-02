"""Shared, mostly pure helpers for the Streamlit pages.

Functions here that do not call Streamlit are unit-tested directly
(tests/test_components.py); the pages only wire them to widgets.
"""

from __future__ import annotations

import io
import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from faostat_corr.transform.filters import DEFAULT_MIN_VARIABLE_COVERAGE
from faostat_corr.transform.flags import DEFAULT_FLAG_FILTER
from faostat_corr.transform.transforms import DEFAULT_WINSORIZE_LIMIT


def _missing(value: Any) -> bool:
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def config_domains(data_vintage: Any) -> list[str]:
    """Domain codes a stored configuration was built from, read from the
    keys of its `data_vintage` JSON. Empty when the configuration predates
    data-vintage tracking or the JSON can't be parsed."""
    if _missing(data_vintage):
        return []
    try:
        return sorted(json.loads(data_vintage))
    except (TypeError, ValueError):
        return []


def config_label(row: pd.Series | dict) -> str:
    """Compact, scannable label for one stored configuration, e.g.
    `logdiff · pearson · QCL,TCL · 2010–2023 · official_only (6d94a954)`.

    Always shows transform, method and the config hash; shows domains when
    data_vintage records them; and shows any scope or build setting only
    when it differs from the default (aggregates included, year window,
    area scope, flag filter, mechanical tagging, coverage and winsorize), so
    two builds that differ in one setting are told apart by that setting."""
    get = row.get
    parts = [str(get("transform")), str(get("method"))]

    domains = config_domains(get("data_vintage"))
    if domains:
        parts.append(",".join(domains))

    year_from, year_to = get("year_from"), get("year_to")
    if not (_missing(year_from) and _missing(year_to)):
        start = "any" if _missing(year_from) else str(int(year_from))
        end = "any" if _missing(year_to) else str(int(year_to))
        parts.append(f"{start}–{end}")

    area_scope = get("area_scope")
    if not _missing(area_scope) and str(area_scope):
        parts.append(f"{len(str(area_scope).split(','))} areas")

    flag_filter = get("flag_filter")
    if not _missing(flag_filter) and flag_filter != DEFAULT_FLAG_FILTER:
        parts.append(str(flag_filter))

    exclude_aggregates = get("exclude_aggregates")
    if not _missing(exclude_aggregates) and not bool(exclude_aggregates):
        parts.append("aggregates incl.")

    mechanical = get("mechanical")
    if not _missing(mechanical) and mechanical != "exclude":
        parts.append(f"mechanical={mechanical}")

    coverage = get("min_variable_coverage")
    if not _missing(coverage) and float(coverage) != DEFAULT_MIN_VARIABLE_COVERAGE:
        parts.append(f"cov≥{float(coverage):g}")

    winsorize = get("winsorize")
    if _missing(winsorize):
        parts.append("winsorize=?")
    elif float(winsorize) != DEFAULT_WINSORIZE_LIMIT:
        parts.append(f"winsorize={float(winsorize):g}")

    return f"{' · '.join(parts)} ({str(get('config_hash'))[:8]})"


def config_summary(row: pd.Series | dict) -> dict[str, str]:
    """Full, human-readable breakdown of one stored configuration, for a
    details expander next to the compact `config_label`."""
    get = row.get

    def show(value: Any, missing: str = "unknown (predates tracking)") -> str:
        return missing if _missing(value) else str(value)

    domains = config_domains(get("data_vintage"))
    return {
        "Config hash": show(get("config_hash")),
        "Domains": ", ".join(domains) if domains else "unknown (predates data-vintage tracking)",
        "Transform": show(get("transform")),
        "Method": show(get("method")),
        "Aggregate areas": (
            "unknown" if _missing(get("exclude_aggregates"))
            else ("excluded" if bool(get("exclude_aggregates")) else "included")
        ),
        "Minimum variable coverage": show(get("min_variable_coverage")),
        "Winsorize limit": show(get("winsorize")),
        "Year from": show(get("year_from"), "any"),
        "Year to": show(get("year_to"), "any"),
        "Area scope": (
            "all areas" if _missing(get("area_scope"))
            else f"{len(str(get('area_scope')).split(','))} custom area(s)"
        ),
        "Observation flag filter": show(get("flag_filter"), DEFAULT_FLAG_FILTER),
        "Mechanical pairs": show(get("mechanical")),
        "Built at": format_utc_timestamp(get("built_at")) if not _missing(get("built_at")) else "unknown",
        "Built with package version": show(get("package_version")),
        "Rows": f"{int(get('rows')):,}" if not _missing(get("rows")) else "unknown",
    }


def format_utc_timestamp(iso_str: Any, *, now: datetime | None = None) -> str:
    """`2026-09-28T21:44:09.099966+00:00` -> `2026-09-28 21:44 UTC (3h ago)`.

    A naive timestamp is read as UTC. Anything unparseable is returned as
    it came, so a malformed value is still visible rather than hidden."""
    if _missing(iso_str):
        return "unknown"
    text = str(iso_str)
    try:
        moment = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return text
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    moment = moment.astimezone(timezone.utc)
    now = now or datetime.now(timezone.utc)
    return f"{moment:%Y-%m-%d %H:%M} UTC ({_age(now - moment)})"


def _age(delta) -> str:
    seconds = delta.total_seconds()
    if seconds < 0:
        return "in the future"
    if seconds < 3570:
        return f"{round(seconds / 60)}m ago"
    if seconds < 47.5 * 3600:
        return f"{round(seconds / 3600)}h ago"
    return f"{round(seconds / 86400)}d ago"


XLSX_MIME = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"


def render_export_buttons(
    export_df: pd.DataFrame,
    *,
    about: pd.DataFrame | None,
    prefix: str,
    container=None,
) -> None:
    """CSV and Excel download buttons side by side. Both pass a callable as
    `data`, so the bytes - and openpyxl in particular - are only produced
    when the user clicks, never on an ordinary rerun (requires
    streamlit>=1.52). The export module is looked up at click time, so tests
    can monkeypatch its functions."""
    import streamlit as st

    from faostat_corr.app import export

    row = (container or st).container(horizontal=True)
    row.download_button(
        "Download CSV",
        data=lambda: export.to_csv_bytes(export_df),
        file_name=export.timestamped_filename(prefix, "csv"),
        mime="text/csv",
        icon=":material/download:",
    )
    row.download_button(
        "Download Excel",
        data=lambda: export.to_excel_bytes(export_df, about=about),
        file_name=export.timestamped_filename(prefix, "xlsx"),
        mime=XLSX_MIME,
        icon=":material/table_view:",
    )


# --- Freshness ----------------------------------------------------------------

STALE_WARNING_HOURS = 24.0


def domain_freshness_table(domains: list[str], *, now: datetime | None = None) -> pd.DataFrame:
    """One row per domain from the cache manifest: last pull time (UTC),
    age in hours, source (api/bulk), row count and a status of "fresh",
    "stale" (older than STALE_WARNING_HOURS) or "unknown" (no manifest
    entry, e.g. a cache that predates refresh tracking)."""
    from faostat_corr.storage.cache import domain_manifest_entry

    now = now or datetime.now(timezone.utc)
    rows = []
    for domain in domains:
        entry = domain_manifest_entry(domain)
        if entry is None:
            rows.append({"Domain": domain, "Last pulled (UTC)": "unknown", "Age (h)": None,
                         "Source": "unknown", "Rows": None, "Status": "unknown"})
            continue
        pulled_at = datetime.fromisoformat(str(entry["pulled_at"]).replace("Z", "+00:00"))
        if pulled_at.tzinfo is None:
            pulled_at = pulled_at.replace(tzinfo=timezone.utc)
        age = (now - pulled_at).total_seconds() / 3600
        rows.append(
            {
                "Domain": domain,
                "Last pulled (UTC)": f"{pulled_at.astimezone(timezone.utc):%Y-%m-%d %H:%M}",
                "Age (h)": round(age, 1),
                "Source": entry.get("source", "unknown"),
                "Rows": entry.get("rows"),
                "Status": "stale" if age > STALE_WARNING_HOURS else "fresh",
            }
        )
    return pd.DataFrame(rows, columns=["Domain", "Last pulled (UTC)", "Age (h)", "Source", "Rows", "Status"])


def freshness_summary(table: pd.DataFrame) -> str:
    """`All fresh`, or e.g. `2 stale · 1 unknown`, for the KPI strip."""
    stale = int((table["Status"] == "stale").sum())
    unknown = int((table["Status"] == "unknown").sum())
    if not stale and not unknown:
        return "All fresh"
    parts = []
    if stale:
        parts.append(f"{stale} stale")
    if unknown:
        parts.append(f"{unknown} unknown")
    return " · ".join(parts)


# --- Table formatting -----------------------------------------------------------

# Human-readable title and tooltip for every table column the pages show.
# (kind, title, help); kind picks the st.column_config type and format.
_COLUMN_SPECS: dict[str, tuple[str, str, str]] = {
    "label": ("text", "Variable", "Candidate variable: [domain] element - item (unit)."),
    "label_a": ("text", "Variable A", "First variable of the pair."),
    "label_b": ("text", "Variable B", "Second variable of the pair."),
    "domain_a": ("text", "Domain A", "FAOSTAT domain of variable A."),
    "domain_b": ("text", "Domain B", "FAOSTAT domain of variable B."),
    "r": ("r", "r", "Pearson or Spearman coefficient under the active transform."),
    "n": ("int", "n", "Shared (country, year) observations the coefficient rests on."),
    "n_areas": ("int", "Countries", "Distinct countries in the overlap - a more conservative signal than n."),
    "n_years": ("int", "Years", "Distinct years in the overlap."),
    "year_min": ("year", "From", "Earliest year in the overlap."),
    "year_max": ("year", "To", "Latest year in the overlap."),
    "ci_lower": ("r", "95% CI low", "Lower 95% bound (Fisher z, n_eff = countries); blank with 3 or fewer."),
    "ci_upper": ("r", "95% CI high", "Upper 95% bound (Fisher z, n_eff = countries); blank with 3 or fewer."),
    "bh_significant": ("check", "FDR < 5%", "Benjamini-Hochberg flag at 5% false discovery rate across this list."),
    "official_share": ("share", "Official %", "Share of the overlap flagged official on both sides."),
    "target_missing_n": ("int", "Target missing", "Eligible cells where the target is missing."),
    "gap_fill_n": ("int", "Gap fill n", "Target-missing cells where this candidate is present."),
    "gap_fill_share": ("share", "Gap fill %", "Share of the target's missing cells this candidate is present for."),
    "gap_fill_recent_share": ("share", "Recent 5y %", "The same share over the cache's most recent 5 years."),
    "imputation_score": ("score", "Imputation score", "|r| x gap fill share - a heuristic ranking aid."),
    "relationship": ("text", "Relationship", "Related by definition: identity, same_item, derived_domain or none."),
    "median_r": ("r", "Country median r", "Median of the pair's per-country correlations."),
    "iqr_r": ("r", "IQR", "Interquartile range of the per-country correlations."),
    "same_sign_share": ("share", "Same-sign %", "Share of countries whose own r has the pooled r's sign."),
    "n_countries": ("int", "Countries (spread)", "Countries with enough shared years for their own r."),
    "transform": ("text", "Transform", "Transform applied before correlating."),
    "area_name": ("text", "Country", "Country or area name."),
    "area": ("text", "Area code", "FAOSTAT area code."),
    "year": ("year", "Year", "Observation year."),
    "x_raw": ("level", "Target (raw)", "Target's raw value in this cell."),
    "y_raw": ("level", "Candidate (raw)", "Candidate's raw value in this cell."),
    "x": ("r", "Target (transformed)", "Target value after the active transform."),
    "y": ("r", "Candidate (transformed)", "Candidate value after the active transform."),
    "standardized_residual": ("z", "Std. residual", "Residual from a robust Theil-Sen fit, in robust z units."),
    "severity": ("text", "Severity", "Heuristic outlier label from the standardised residual."),
    "x_obs_flag": ("text", "Target flag", "FAOSTAT observation flag of the target's raw cell."),
    "y_obs_flag": ("text", "Candidate flag", "FAOSTAT observation flag of the candidate's raw cell."),
    "candidate": ("text", "Candidate", "Predictor tested, or the target-only baselines."),
    "mae": ("level", "MAE", "Mean absolute error, in the target's own units."),
    "mdape": ("pct", "MdAPE (%)", "Median absolute percentage error - lower is better."),
    "coverage": ("share", "Coverage", "Share of holdout cells the method could predict."),
    "beats_best_baseline_pp": (
        "pp", "vs best baseline (pp)", "MdAPE points below the best baseline; positive is better."
    ),
}


def column_config_for(columns, overrides: dict[str, tuple[str, str, str]] | None = None) -> dict:
    """st.column_config entries for the given column names: readable titles,
    help tooltips and number formats (r to 3 decimals, counts and years as
    whole numbers without separators in years, shares as percentages).
    Unknown columns are left to Streamlit's defaults. `overrides` replaces
    individual specs, e.g. "method" means a correlation method on the
    Leaderboard but a model on the backtest table."""
    import streamlit as st

    specs = {**_COLUMN_SPECS, **(overrides or {})}
    config: dict = {}
    for column in columns:
        if column not in specs:
            continue
        kind, title, help_text = specs[column]
        if kind == "text":
            config[column] = st.column_config.TextColumn(title, help=help_text)
        elif kind == "r":
            config[column] = st.column_config.NumberColumn(title, help=help_text, format="%.3f")
        elif kind == "z":
            config[column] = st.column_config.NumberColumn(title, help=help_text, format="%.2f")
        elif kind in ("int", "year"):
            config[column] = st.column_config.NumberColumn(
                title, help=help_text, format="%d" if kind == "year" else "localized"
            )
        elif kind == "share":
            config[column] = st.column_config.ProgressColumn(
                title, help=help_text, min_value=0.0, max_value=1.0, format="percent"
            )
        elif kind == "score":
            config[column] = st.column_config.ProgressColumn(
                title, help=help_text, min_value=0.0, max_value=1.0, format="%.3f"
            )
        elif kind == "check":
            config[column] = st.column_config.CheckboxColumn(title, help=help_text)
        elif kind == "level":
            config[column] = st.column_config.NumberColumn(title, help=help_text, format="localized")
        elif kind == "pct":
            config[column] = st.column_config.NumberColumn(title, help=help_text, format="%.1f%%")
        elif kind == "pp":
            config[column] = st.column_config.NumberColumn(title, help=help_text, format="%+.1f")
    return config


EXPLORER_PRESETS: dict[str, list[str]] = {
    "Imputation focus": [
        "label", "r", "n", "n_areas", "gap_fill_share", "gap_fill_recent_share",
        "imputation_score", "official_share", "median_r", "same_sign_share",
    ],
    "Statistical diagnostics": [
        "label", "r", "n", "n_areas", "n_years", "year_min", "year_max", "ci_lower",
        "ci_upper", "bh_significant", "official_share", "median_r", "iqr_r",
        "same_sign_share", "relationship",
    ],
    "All columns": [
        "label", "r", "n", "n_areas", "n_years", "year_min", "year_max",
        "ci_lower", "ci_upper", "bh_significant", "official_share",
        "gap_fill_n", "gap_fill_share", "gap_fill_recent_share",
        "imputation_score", "relationship",
        "median_r", "iqr_r", "same_sign_share", "n_countries",
    ],
}


# --- Methodology guide ------------------------------------------------------------

TRANSFORM_GUIDE: list[tuple[str, str, str]] = [
    ("levels", "Nothing - raw values", "Rarely on its own: shared trends and country size dominate."),
    ("log", "Scale differences (multiplicative)", "Skewed, strictly positive series."),
    ("growth", "Levels and trends (year-on-year % change)", "Growth-rate co-movement; extreme at small bases."),
    ("diff", "Levels and trends (year-on-year change)", "Additive year-on-year co-movement."),
    ("logdiff", "Levels, trends and scale (log change)", "Default: robust year-on-year co-movement."),
    ("within", "Country and year averages (two-way demeaning)", "Within-country deviations, in levels."),
    ("within_log", "Country and year averages, on logs", "Within-country deviations, multiplicative."),
    ("rank", "Outliers and non-linearity (ranks)", "Monotonic relationships; pairs with Spearman."),
]

CONFIDENCE_CHECKLIST = [
    "**Coverage** - is n large, and does it span many countries (n_areas), not a few long series?",
    "**Consistency across transforms** - does r survive logdiff or within_log, or only levels?",
    "**Pearson vs Spearman** - a big gap means a few extreme points drive r.",
    "**Scatter and country consistency** - do most countries share the pooled sign?",
]

GLOSSARY = {
    "Official %": "Share of the overlap flagged official on both sides. Low next to a high r can mean the "
                  "correlation restates an FAO estimation rule.",
    "Gap fill %": "Share of the target's missing cells where the candidate has a value.",
    "Imputation score": "|r| x gap fill share - a heuristic ranking aid, not a validated score.",
    "FDR < 5%": "Benjamini-Hochberg flag across the list: a screening aid against chance correlations.",
    "Theil-Sen residual": "Distance from a robust line, scaled by the median absolute deviation.",
    "MdAPE": "Median absolute percentage error of an out-of-sample backtest; lower is better.",
}


def render_methodology_popover() -> None:
    """A "How to interpret" popover with the transforms, a confidence
    checklist and a metric glossary - in place of repeating long caveat
    captions on every page."""
    import streamlit as st

    with st.popover("How to interpret", icon=":material/help:"):
        st.markdown(
            "**Exploratory only.** Many high correlations among thousands of pairs arise by chance, "
            "correlation is not causation, and a strong correlate is a candidate predictor, not a "
            "guaranteed one."
        )
        st.markdown("**Transforms - what each removes**")
        st.table(
            pd.DataFrame(TRANSFORM_GUIDE, columns=["Transform", "Removes", "Use for"]).set_index("Transform")
        )
        st.markdown("**Before trusting a coefficient, check:**")
        st.markdown("\n".join(f"{i}. {item}" for i, item in enumerate(CONFIDENCE_CHECKLIST, start=1)))
        st.markdown("**Glossary**")
        st.table(pd.Series(GLOSSARY, name="Meaning").rename_axis("Term"))


def render_page_header(title: str, subtitle: str) -> None:
    """Page title with a one-line subtitle and the methodology popover.

    Every page calls this before reading any data, so it is also where a
    hosted deployment fetches its prebuilt data bundle (storage.bundle)."""
    import streamlit as st

    ensure_deployed_data()
    with st.container(horizontal=True, vertical_alignment="bottom"):
        st.title(title, width="stretch")
        render_methodology_popover()
    st.caption(subtitle)


# --- Sidebar controls ---------------------------------------------------------------

AREA_SCOPE_MODES = ("All areas", "Custom area-code list", "Named region/group")
METHODS = ("pearson", "spearman")


@dataclass(frozen=True)
class ScopeSettings:
    year_from: int | None
    year_to: int | None
    area_codes: tuple[str, ...] | None
    flag_filter: str


@dataclass(frozen=True)
class CorrelationSettings:
    transform: str
    method: str
    min_overlap: int
    hide_mechanical: bool
    winsorize: float
    min_variable_coverage: float
    lag: int
    exclude_aggregates: bool


def scope_badge(area_mode: str | None, flag_filter: str | None) -> str:
    """Label for the area/flag expander, naming any non-default setting so
    it stays visible while the expander is collapsed."""
    active = []
    if area_mode and area_mode != AREA_SCOPE_MODES[0]:
        active.append("custom areas")
    if flag_filter and flag_filter != DEFAULT_FLAG_FILTER:
        active.append(f"flags: {flag_filter}")
    return "Area & flag subsetting" + (f" ({', '.join(active)})" if active else "")


def render_scope_controls(prefix: str) -> ScopeSettings:
    """Year range, then a collapsible area-scope and observation-flag
    section. Call inside `with st.sidebar:`. Stops the page with a warning
    when Year from is after Year to."""
    import streamlit as st

    from faostat_corr.transform.filters import area_codes_for_group, list_area_groups, read_area_codes_csv
    from faostat_corr.transform.flags import FLAG_FILTERS

    year_cols = st.columns(2)
    year_from = year_cols[0].number_input(
        "Year from", min_value=1900, max_value=2100, value=None, step=1, placeholder="any",
        key=f"{prefix}_year_from",
    )
    year_to = year_cols[1].number_input(
        "Year to", min_value=1900, max_value=2100, value=None, step=1, placeholder="any",
        key=f"{prefix}_year_to",
    )
    if year_from is not None and year_to is not None and year_from > year_to:
        st.warning("Year from must be less than or equal to Year to.")
        st.stop()

    label = scope_badge(st.session_state.get(f"{prefix}_area_mode"), st.session_state.get(f"{prefix}_flag_filter"))
    area_codes: tuple[str, ...] | None = None
    with st.expander(label, icon=":material/filter_alt:"):
        area_mode = st.radio("Area scope", AREA_SCOPE_MODES, key=f"{prefix}_area_mode")
        if area_mode == "Custom area-code list":
            areas_file = st.file_uploader(
                "Custom area scope (CSV with an Area Code column)", type=["csv"], key=f"{prefix}_areas_file"
            )
            if areas_file is not None:
                try:
                    area_codes = tuple(sorted(read_area_codes_csv(areas_file)))
                except Exception as exc:  # noqa: BLE001 - any parse failure is the user's file, not a bug
                    st.error(f"Couldn't read area codes from that file: {exc}")
                else:
                    st.caption(f"{len(area_codes)} area code(s) loaded from the uploaded file.")
        elif area_mode == "Named region/group":
            group_file = st.file_uploader("FAOSTAT Country-Group CSV", type=["csv"], key=f"{prefix}_group_file")
            if group_file is not None:
                # Read the upload's bytes once and wrap them in a fresh BytesIO
                # per parse: an uploaded file's read cursor doesn't reset.
                group_bytes = group_file.getvalue()
                try:
                    groups = list_area_groups(io.BytesIO(group_bytes))
                except Exception as exc:  # noqa: BLE001 - any parse failure is the user's file, not a bug
                    st.error(f"Couldn't read groups from that file: {exc}")
                else:
                    label_col = "group_name" if "group_name" in groups.columns else "group_code"
                    chosen = st.selectbox(
                        "Group", groups[label_col], help="From the uploaded Country-Group CSV.",
                        key=f"{prefix}_group",
                    )
                    if chosen is not None:
                        try:
                            area_codes = tuple(sorted(area_codes_for_group(io.BytesIO(group_bytes), chosen)))
                        except Exception as exc:  # noqa: BLE001 - a genuine parse/lookup failure
                            st.error(f"Couldn't resolve group {chosen!r}: {exc}")
                        else:
                            st.caption(f"{len(area_codes)} area code(s) in {chosen!r}.")
        flag_filter = st.selectbox(
            "Observation flag filter",
            FLAG_FILTERS,
            index=FLAG_FILTERS.index(DEFAULT_FLAG_FILTER),
            key=f"{prefix}_flag_filter",
            help="Restrict which cells count towards a correlation, by FAOSTAT's own observation "
            "flag: 'all' keeps every cell; 'exclude_estimated' drops estimated, forecast and imputed "
            "cells; 'official_only' keeps only official (or unflagged pre-flag-era) cells. A "
            "correlation partly driven by how FAO estimates one series from another weakens, or "
            "vanishes, once those cells are excluded.",
        )
    return ScopeSettings(
        year_from=None if year_from is None else int(year_from),
        year_to=None if year_to is None else int(year_to),
        area_codes=area_codes,
        flag_filter=flag_filter,
    )


def render_correlation_controls(
    prefix: str,
    *,
    show_lag: bool = True,
    show_hide_mechanical: bool = True,
    hide_mechanical_default: bool = True,
):
    """Core correlation settings, then an "Advanced parameters" expander.
    Call inside `with st.sidebar:`. Returns a CorrelationSettings."""
    import streamlit as st

    from faostat_corr.engine.correlate import DEFAULT_MIN_OVERLAP
    from faostat_corr.transform.transforms import TRANSFORMS

    transform = st.selectbox(
        "Transform", TRANSFORMS, index=TRANSFORMS.index("logdiff"), key=f"{prefix}_transform",
        help="What to remove before correlating - see 'How to interpret'.",
    )
    method = st.selectbox("Method", METHODS, key=f"{prefix}_method")
    min_overlap = st.number_input(
        "Minimum shared observations (min_overlap)", min_value=1, value=DEFAULT_MIN_OVERLAP, step=1,
        key=f"{prefix}_min_overlap",
    )
    hide_mechanical = True
    if show_hide_mechanical:
        hide_mechanical = st.checkbox(
            "Hide pairs related by definition",
            value=hide_mechanical_default,
            key=f"{prefix}_hide_mechanical",
            help="Pairs that are related by construction: a yield against its own production or area, "
            "the same item across domains, or a domain derived from another.",
        )

    defaults = {
        f"{prefix}_winsorize": DEFAULT_WINSORIZE_LIMIT,
        f"{prefix}_min_variable_coverage": DEFAULT_MIN_VARIABLE_COVERAGE,
        f"{prefix}_lag": 0,
        f"{prefix}_exclude_aggregates": True,
    }
    changed = sum(
        1 for key, default in defaults.items() if key in st.session_state and st.session_state[key] != default
    )
    with st.expander(
        "Advanced parameters" + (f" ({changed} changed)" if changed else ""), icon=":material/tune:"
    ):
        winsorize = st.number_input(
            "Winsorize limit (clip each column's tails before correlating)",
            min_value=0.0, max_value=0.49, value=DEFAULT_WINSORIZE_LIMIT, step=0.01, format="%.2f",
            key=f"{prefix}_winsorize",
            help="0 disables winsorisation. A small positive value (e.g. 0.01) bounds how much a single "
            "extreme cell - most often from growth/logdiff at a small prior-year base - can dominate.",
        )
        min_variable_coverage = st.slider(
            "Minimum variable coverage (fill rate)", min_value=0.0, max_value=1.0,
            value=DEFAULT_MIN_VARIABLE_COVERAGE, step=0.05, key=f"{prefix}_min_variable_coverage",
        )
        lag = 0
        if show_lag:
            lag = st.selectbox(
                "Candidate lag (years)", [0, 1, 2, 3], key=f"{prefix}_lag",
                help="Correlate the target at year t against each candidate's value at year t - lag, for "
                "a predictor that leads the target. Applies throughout this page: ranking, gap coverage "
                "(a candidate present at t - lag covers a target gap at t), official share, per-country "
                "spread, the backtest and the pair inspector. Never used for the correlation store's "
                "own top-K build.",
            )
        exclude_aggregates = st.checkbox(
            "Exclude aggregate areas (regions, income groups, World)", value=True,
            key=f"{prefix}_exclude_aggregates",
        )
    return CorrelationSettings(
        transform=transform,
        method=method,
        min_overlap=int(min_overlap),
        hide_mechanical=bool(hide_mechanical),
        winsorize=float(winsorize),
        min_variable_coverage=float(min_variable_coverage),
        lag=int(lag),
        exclude_aggregates=bool(exclude_aggregates),
    )


def reset_page_state(prefix: str) -> None:
    """Drop every session-state key this page's controls own (keys starting
    with `{prefix}_`), so each widget falls back to its default."""
    import streamlit as st

    for key in [k for k in st.session_state.keys() if str(k).startswith(f"{prefix}_")]:
        del st.session_state[key]
    if prefix == "home" and "ranked_correlates" in st.session_state:
        del st.session_state["ranked_correlates"]


def render_reset_button(prefix: str) -> None:
    import streamlit as st

    st.button(
        "Reset to defaults", icon=":material/restart_alt:", on_click=reset_page_state, args=(prefix,),
        key=f"reset_{prefix}", width="stretch",
    )


# --- Pair inspector ---------------------------------------------------------------


@dataclass(frozen=True)
class PairConfig:
    """Everything needed to rebuild one pair exactly."""

    exclude_aggregates: bool
    transform: str
    method: str
    winsorize: float
    year_from: int | None = None
    year_to: int | None = None
    area_codes: tuple[str, ...] | None = None
    flag_filter: str = DEFAULT_FLAG_FILTER
    lag: int = 0


def compute_pair_detail(target, candidate, config: PairConfig, area_labels: dict[str, str]) -> dict:
    """Everything the pair inspector draws for one (target, candidate) pair:
    transformed and raw-level series, robust residuals with FAOSTAT flags,
    the pooled Theil-Sen line, per-country correlations and (for Spearman)
    the exact re-ranked coefficient. The candidate is lagged by `config.lag`
    throughout. Raises ValueError if either variable is absent under the
    configuration's filters."""
    from faostat_corr.app.plotting import exact_spearman, scatter_dataframe
    from faostat_corr.app.rebuild import rebuild_pair_flags, rebuild_pair_series
    from faostat_corr.engine.country_spread import per_country_correlations
    from faostat_corr.engine.residuals import compute_residuals, pooled_theil_sen

    filters = dict(
        exclude_aggregates=config.exclude_aggregates,
        year_from=config.year_from,
        year_to=config.year_to,
        area_codes=list(config.area_codes) if config.area_codes else None,
        flag_filter=config.flag_filter,
    )
    lag = config.lag
    values_a, values_b, keys = rebuild_pair_series(
        target, candidate, transform=config.transform, method=config.method, winsorize=config.winsorize,
        lag=lag, **filters,
    )
    exact_r = None
    if config.method == "spearman":
        # The ranked/stored r ranks each variable's whole column once (an
        # approximation for speed); re-fetching under pearson gives the raw
        # transformed values, which exact_spearman ranks within this overlap.
        raw_a, raw_b, raw_keys = rebuild_pair_series(
            target, candidate, transform=config.transform, method="pearson", winsorize=config.winsorize,
            lag=lag, **filters,
        )
        exact_r = exact_spearman(scatter_dataframe(raw_a, raw_b, raw_keys))
    level_a, level_b, level_keys = rebuild_pair_series(
        target, candidate, transform="levels", method="pearson", winsorize=0.0, lag=lag, **filters
    )
    level_lookup_a = dict(zip(level_keys, level_a))
    level_lookup_b = dict(zip(level_keys, level_b))
    x_raw = np.array([level_lookup_a.get(k, np.nan) for k in keys])
    y_raw = np.array([level_lookup_b.get(k, np.nan) for k in keys])
    flags = rebuild_pair_flags(target, candidate, **filters)
    x_flags = [flags[target].get((area, year), "") for area, year in keys]
    y_flags = [flags[candidate].get((area, year - lag), "") for area, year in keys]
    flagged = compute_residuals(
        values_a, values_b, x_raw, y_raw, keys,
        x_obs_flags=x_flags, y_obs_flags=y_flags, area_labels=area_labels,
    )
    scatter = scatter_dataframe(values_a, values_b, keys, area_labels)
    position = {k: i for i, k in enumerate(keys)}
    rows = [position[(a, y)] for a, y in zip(scatter["area"], scatter["year"])]
    scatter["x_raw"] = x_raw[rows]
    scatter["y_raw"] = y_raw[rows]
    has_flags = bool(flags[target] or flags[candidate])
    if has_flags:
        scatter["x_obs_flag"] = [x_flags[i] for i in rows]
        scatter["y_obs_flag"] = [y_flags[i] for i in rows]
    slope, intercept = pooled_theil_sen(scatter["x"].to_numpy(), scatter["y"].to_numpy())
    return {
        "scatter": scatter,
        "values_a": values_a,
        "values_b": values_b,
        "pair_keys": keys,
        "level_a": level_a,
        "level_b": level_b,
        "level_keys": level_keys,
        "flagged": flagged,
        "fit": (slope, intercept),
        "per_country_r": per_country_correlations(values_a, values_b, keys),
        "exact_r": exact_r,
        "has_flags": has_flags,
    }


def pair_kpis(scatter: pd.DataFrame, per_country_r: np.ndarray, has_flags: bool) -> dict:
    """Headline numbers for the pair inspector's KPI strip, from the plotted
    points: r, n, countries, years, year range, 95% CI (Fisher z with
    n_eff = countries; NaN with 3 or fewer), official share of points
    (both flags official; None without flags), and per-country median r and
    same-sign share."""
    from faostat_corr.app.plotting import recompute_r_n
    from faostat_corr.engine.country_spread import summarize_country_spread
    from faostat_corr.engine.significance import fisher_z_interval
    from faostat_corr.transform.flags import classify_flag

    r, n = recompute_r_n(scatter)
    n_areas = int(scatter["area"].nunique()) if n else 0
    years = scatter["year"] if n else pd.Series(dtype=int)
    lower, upper = fisher_z_interval(np.array([r]), np.array([n_areas]))
    official = None
    if has_flags and n and {"x_obs_flag", "y_obs_flag"}.issubset(scatter.columns):
        both = [
            classify_flag(a) == "official" and classify_flag(b) == "official"
            for a, b in zip(scatter["x_obs_flag"], scatter["y_obs_flag"])
        ]
        official = float(np.mean(both))
    spread = summarize_country_spread(per_country_r, r) if len(per_country_r) else None
    return {
        "r": r,
        "n": n,
        "n_areas": n_areas,
        "n_years": int(years.nunique()) if n else 0,
        "year_min": int(years.min()) if n else None,
        "year_max": int(years.max()) if n else None,
        "ci": (float(lower[0]), float(upper[0])),
        "official_share": official,
        "median_r": spread["median_r"] if spread else None,
        "same_sign_share": spread["same_sign_share"] if spread else None,
        "n_countries": spread["n_countries"] if spread else 0,
    }


def _fmt(value, pattern: str, missing: str = "—") -> str:
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return missing
    return pattern.format(value)


def render_pair_inspector(
    target,
    candidate,
    *,
    target_label: str,
    candidate_label: str,
    config: PairConfig,
    area_labels: dict[str, str],
    key_prefix: str,
    expected_r: float | None = None,
    expected_n: int | None = None,
    extra_caption: str | None = None,
) -> None:
    """The shared pair workbench used by the Explorer, Leaderboard and
    Heatmap: a KPI strip, then tabs for the scatter with its robust fit,
    country consistency and time series, and the residual review table.

    With `expected_r`/`expected_n` (a stored Leaderboard row), the rebuilt
    points are checked first and nothing is plotted on a mismatch."""
    import streamlit as st

    from faostat_corr.app import export
    from faostat_corr.app.plotting import (
        axis_title,
        country_correlation_histogram,
        country_time_series_chart,
        country_time_series_frame,
        residual_highlighted_scatter,
        transform_robustness_chart,
    )
    from faostat_corr.app.rebuild import robustness_note
    from faostat_corr.engine.country_spread import MIN_COUNTRY_YEARS

    try:
        detail = cached_pair_detail(target, candidate, config, area_labels)
    except ValueError:
        st.warning(
            "One of these variables isn't present in the cache under these settings (e.g. it only "
            "appears in aggregate areas, which are excluded), so it can't be inspected here."
        )
        return
    except (FileNotFoundError, KeyError) as exc:
        pair_domains = sorted({target[0], candidate[0]})
        st.warning(
            f"Couldn't load the cached data needed to inspect this pair: {exc}\n\n"
            f"Rebuild the cache with `faostat-corr build --domain {' --domain '.join(pair_domains)}`."
        )
        return
    scatter, flagged = detail["scatter"], detail["flagged"]
    kpis = pair_kpis(scatter, detail["per_country_r"], detail["has_flags"])

    if expected_r is not None and expected_n is not None:
        if not (kpis["n"] > 0 and abs(kpis["r"] - expected_r) < 1e-3 and kpis["n"] == expected_n):
            st.error(
                f"Mismatch between the stored value and what these exact settings reproduce: stored "
                f"r = {expected_r:.4f}, n = {expected_n:,} vs recomputed r = {kpis['r']:.4f}, "
                f"n = {kpis['n']:,}. Not plotting, since the stored value may be from a stale or "
                "differently configured build. Rebuild the store with `faostat-corr correlate --force`."
            )
            return

    lag_note = f" (lagged by {config.lag} yr)" if config.lag else ""
    with st.container(border=True):
        st.markdown(f"**{target_label}** vs **{candidate_label}**{lag_note}")
        metrics = st.columns(5)
        metrics[0].metric(
            "Correlation (r)", _fmt(kpis["r"], "{:.3f}"),
            help="Recomputed from the plotted points."
            + (f" Exact Spearman on this overlap: {detail['exact_r']:.3f}." if detail["exact_r"] is not None else ""),
        )
        metrics[1].metric("Overlap (n)", f"{kpis['n']:,}", help="Shared (country, year) observations.")
        ci_low, ci_high = kpis["ci"]
        metrics[2].metric(
            "95% CI", f"{ci_low:.2f}, {ci_high:.2f}" if np.isfinite(ci_low) else "—",
            help="Fisher z interval with n_eff = countries; blank with 3 or fewer countries.",
        )
        metrics[3].metric(
            "Official share", _fmt(kpis["official_share"], "{:.0%}"),
            help="Plotted points flagged official on both sides (blank when the cache has no flags).",
        )
        metrics[4].metric(
            "Country consistency",
            _fmt(kpis["median_r"], "{:.2f}"),
            help=f"Median per-country r (countries with >= {MIN_COUNTRY_YEARS} shared years).",
        )
        span = f"{kpis['year_min']}–{kpis['year_max']}" if kpis["year_min"] is not None else "no overlap"
        consistency = (
            f" · {kpis['same_sign_share']:.0%} of {kpis['n_countries']} countries share the pooled sign"
            if kpis["same_sign_share"] is not None else ""
        )
        st.caption(
            f"{kpis['n_areas']} countries · {kpis['n_years']} years · {span}{consistency}"
            + (f" · {extra_caption}" if extra_caption else "")
        )

    scatter_tab, robustness_tab, country_tab, review_tab = st.tabs(
        ["Scatter & fit", "Transform robustness", "Country consistency & time series", "Residual review"]
    )
    with scatter_tab:
        st.caption(
            f"transform = **{config.transform}**, method = **{config.method}**"
            + (f", candidate lagged by **{config.lag} year(s)**" if config.lag else "")
            + f" - r = {kpis['r']:.3f}, n = {kpis['n']:,} on these {len(scatter):,} plotted points."
        )
        slope, intercept = detail["fit"]
        st.altair_chart(
            residual_highlighted_scatter(
                scatter, flagged,
                x_label=axis_title(target_label, config.transform),
                y_label=axis_title(candidate_label, config.transform, config.lag),
                fit_slope=slope, fit_intercept=intercept,
            ),
            width="stretch",
            alt=f"Scatter of {target_label} against {candidate_label}",
        )
        st.caption(
            "Dashed line: pooled Theil-Sen robust fit. Red points: the largest standardised residuals "
            "(per-country robust fits), listed under Residual review. Shift + scroll to zoom, drag to pan, "
            "double-click to reset."
        )

    with robustness_tab:
        robustness = cached_robustness(target, candidate, config)
        st.markdown(f"**{robustness_note(robustness)}**")
        chart_col, table_col = st.columns([3, 2])
        chart_col.altair_chart(
            transform_robustness_chart(robustness, config.transform, config.method),
            width="stretch",
            alt="This pair's correlation under each transform",
        )
        table_col.dataframe(
            robustness,
            hide_index=True,
            column_config=column_config_for(
                robustness.columns, {"method": ("text", "Method", "Pearson, or exact Spearman.")}
            ),
            alt="This pair's correlation under each transform",
        )
        st.caption(
            "The same pair, same scope and winsorisation, under every transform (one data load). A "
            "relationship that only exists in levels usually reflects shared trends or country size; one "
            "that survives logdiff and within_log is more likely genuine co-movement."
            + (f" The candidate is lagged by {config.lag} year(s) throughout." if config.lag else "")
        )

    with country_tab:
        per_country_r = detail["per_country_r"]
        if len(per_country_r):
            st.altair_chart(
                country_correlation_histogram(per_country_r, pooled_r=kpis["r"], median_r=kpis["median_r"]),
                width="stretch",
                alt="Distribution of per-country correlations",
            )
        else:
            st.caption(
                f"No country has at least {MIN_COUNTRY_YEARS} shared years with this pair, so a "
                "per-country breakdown can't be shown."
            )
        level_a, level_b, level_keys = detail["level_a"], detail["level_b"], detail["level_keys"]
        areas = sorted(
            {k[0] for k, a, b in zip(level_keys, level_a, level_b) if not (np.isnan(a) and np.isnan(b))},
            key=lambda code: (area_labels.get(code, code).lower(), code),
        )
        if not areas:
            st.info("Neither variable has data for any country here, so no time series can be shown.")
        else:
            with st.container(horizontal=True, vertical_alignment="bottom"):
                area_choice = st.selectbox(
                    "Country (time series in raw levels)",
                    areas,
                    format_func=lambda code: f"{area_labels.get(code, code)} ({code})",
                    key=f"{key_prefix}_country",
                )
                mode = st.segmented_control(
                    "View", ["Indexed", "Raw levels"], default="Indexed", key=f"{key_prefix}_ts_mode",
                )
            frame = country_time_series_frame(level_a, level_b, level_keys, area_choice)
            chart_mode = "raw" if mode == "Raw levels" else "indexed"
            if chart_mode == "indexed" and frame.dropna(subset=["target", "candidate"]).empty:
                st.info("These two variables share no year for this country; showing raw levels instead.")
                chart_mode = "raw"
            st.altair_chart(
                country_time_series_chart(
                    frame, mode=chart_mode, target_label=target_label,
                    candidate_label=candidate_label + lag_note,
                ),
                width="stretch",
                alt=f"Time series for {area_labels.get(area_choice, area_choice)}",
            )
            gap_years = int(frame["target_gap"].sum())
            if chart_mode == "indexed":
                st.caption(
                    "Indexed: both series set to 100 at their first shared non-zero year."
                    + (
                        f" Switch to Raw levels to see {gap_years} shaded year(s) where the target "
                        "is missing but the candidate is present."
                        if gap_years
                        else ""
                    )
                )
            else:
                st.caption(
                    "Raw levels: each series on its own axis, over every year either reports"
                    + (
                        f"; {gap_years} shaded year(s) where the target is missing but the candidate is present."
                        if gap_years
                        else "."
                    )
                )

    with review_tab:
        if flagged.empty:
            st.caption("Too few points for a robust fit, so no residual review is available.")
        else:
            st.caption(
                f"{len(flagged)} country-year(s) with the largest standardised residuals from a robust "
                "(Theil-Sen) fit - a data-quality screening aid, not a claim that these points are wrong. "
                "Raw values give context; the FAOSTAT flags show whether each raw cell is official or an "
                "estimate (blank when the cache predates flag tracking)."
            )
            review_columns = [
                "area_name", "area", "year", "x_raw", "y_raw", "x", "y",
                "standardized_residual", "severity", "x_obs_flag", "y_obs_flag",
            ]
            st.dataframe(
                flagged[review_columns],
                hide_index=True,
                column_config=column_config_for(
                    review_columns,
                    {
                        "x_raw": ("level", truncate_text(target_label, 30) + " (raw)", "Target raw value."),
                        "y_raw": ("level", truncate_text(candidate_label, 30) + " (raw)", "Candidate raw value."),
                    },
                ),
                alt="Largest residual outliers for this pair",
            )
            slug = re.sub(r"[^A-Za-z0-9]+", "_", f"{target_label}_vs_{candidate_label}").strip("_")[:80]
            st.download_button(
                "Download for data review",
                data=lambda: export.to_csv_bytes(flagged),
                file_name=export.timestamped_filename(f"data_review_{slug}", "csv"),
                mime="text/csv",
                icon=":material/download:",
            )


def truncate_text(text: str, limit: int) -> str:
    text = str(text)
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


_CACHED: dict[str, Any] = {}


def _cached(name: str, func):
    """st.cache_data around `func`, created on first call rather than at
    import, so the cache is built under the running Streamlit runtime (and
    `st.cache_data.clear()` reaches it) while this module still imports
    cleanly in plain unit tests."""
    if name not in _CACHED:
        import streamlit as st

        _CACHED[name] = st.cache_data(show_spinner="Rebuilding the selected pair...")(func)
    return _CACHED[name]


def cached_pair_detail(target, candidate, config: PairConfig, area_labels: dict[str, str]) -> dict:
    return _cached("pair_detail", compute_pair_detail)(target, candidate, config, area_labels)


def _robustness_uncached(target, candidate, config: PairConfig) -> pd.DataFrame:
    from faostat_corr.app.rebuild import transform_robustness_table

    return transform_robustness_table(
        target,
        candidate,
        exclude_aggregates=config.exclude_aggregates,
        winsorize=config.winsorize,
        year_from=config.year_from,
        year_to=config.year_to,
        area_codes=list(config.area_codes) if config.area_codes else None,
        flag_filter=config.flag_filter,
        lag=config.lag,
    )


def cached_robustness(target, candidate, config: PairConfig) -> pd.DataFrame:
    return _cached("robustness", _robustness_uncached)(target, candidate, config)


def _load_area_labels_uncached(domains: tuple[str, ...]) -> dict[str, str]:
    from faostat_corr.app.rebuild import load_area_labels

    return load_area_labels(list(domains))


def cached_area_labels(domains: tuple[str, ...]) -> dict[str, str]:
    return _cached("area_labels", _load_area_labels_uncached)(tuple(domains))


# --- Post-ranking candidate filters (v0.9.0 milestone 3) ------------------------

SIGN_OPTIONS = ("All", "Positive (+)", "Negative (−)")


def filter_candidates(
    ranked: pd.DataFrame,
    *,
    domains: list[str] | None = None,
    search: str = "",
    sign: str = "All",
    significant_only: bool = False,
    min_gap_fill: float | None = None,
    min_official: float | None = None,
) -> pd.DataFrame:
    """The Explorer's ranked list narrowed after ranking, in its existing
    order: candidate domain (from `variable_id`), a case-insensitive
    substring of `label`, the sign of r, the Benjamini-Hochberg flag, and
    minimum gap-fill and official shares (a NaN share fails a minimum).
    The index is reset so a table row position maps straight back to a
    row here."""
    keep = pd.Series(True, index=ranked.index)
    if domains is not None:
        keep &= ranked["variable_id"].map(lambda v: v[0] in set(domains))
    needle = search.strip().lower()
    if needle:
        keep &= ranked["label"].str.lower().str.contains(needle, regex=False)
    if sign == SIGN_OPTIONS[1]:
        keep &= ranked["r"] > 0
    elif sign == SIGN_OPTIONS[2]:
        keep &= ranked["r"] < 0
    if significant_only:
        keep &= ranked["bh_significant"].fillna(False).astype(bool)
    if min_gap_fill:
        keep &= ranked["gap_fill_share"].fillna(-1) >= min_gap_fill
    if min_official:
        keep &= ranked["official_share"].fillna(-1) >= min_official
    return ranked.loc[keep].reset_index(drop=True)


def active_filter_summary(**filters) -> dict[str, str]:
    """Non-default candidate filters, for the export's About sheet."""
    out = {}
    if filters.get("domains") is not None:
        out["candidate domains"] = ", ".join(filters["domains"])
    if filters.get("search"):
        out["candidate search"] = filters["search"]
    if filters.get("sign", "All") != "All":
        out["sign"] = filters["sign"]
    if filters.get("significant_only"):
        out["FDR < 5% only"] = "yes"
    if filters.get("min_gap_fill"):
        out["min gap fill"] = f"{filters['min_gap_fill']:.0%}"
    if filters.get("min_official"):
        out["min official share"] = f"{filters['min_official']:.0%}"
    return out


# --- Cache status (v0.9.0 milestone 3) -------------------------------------------


def domain_has_flags(domain_code: str) -> bool:
    """Whether a domain's cached raw parquet has a "Flag" column, read from
    the file's schema only (no data is loaded). False if the file is
    missing."""
    import pyarrow.parquet as pq

    from faostat_corr.storage.cache import raw_path

    path = raw_path(domain_code)
    if not path.exists():
        return False
    return "Flag" in pq.read_schema(path).names


def cache_status_table(domains: list[str], *, now: datetime | None = None) -> pd.DataFrame:
    """domain_freshness_table plus whether each domain's cache carries
    observation flags and an area registry (needed to exclude aggregates)."""
    from faostat_corr.storage.cache import area_registry_path

    table = domain_freshness_table(domains, now=now)
    table["Flags"] = [domain_has_flags(d) for d in domains]
    table["Area registry"] = [area_registry_path(d).exists() for d in domains]
    return table


# --- Hosted deployment ---------------------------------------------------------------


def _deployment_setting(name: str) -> str | None:
    """A setting from the environment, or from Streamlit secrets (how
    Streamlit Community Cloud supplies configuration). A missing secrets
    file is normal for a local install."""
    import os

    import streamlit as st

    value = os.environ.get(name)
    if value:
        return value
    try:
        value = st.secrets.get(name)
    except Exception:  # no secrets.toml, or an unreadable one
        return None
    return str(value) if value else None


def ensure_deployed_data() -> None:
    """Download and unpack the prebuilt data bundle once per server process
    when FAOSTAT_CORR_DATA_URL is configured; a no-op otherwise."""
    import streamlit as st

    from faostat_corr.storage.bundle import DATA_SHA256_ENV_VAR, DATA_URL_ENV_VAR

    url = _deployment_setting(DATA_URL_ENV_VAR)
    if not url:
        return
    try:
        _fetch_bundle_once(url, _deployment_setting(DATA_SHA256_ENV_VAR))
    except Exception as exc:  # surface it on the page rather than a stack trace
        st.error(f"Could not load the data bundle from the configured {DATA_URL_ENV_VAR}: {exc}")
        st.stop()


_BUNDLE_FETCHER = None


def _fetch_bundle_once(url: str, expected_sha256: str | None) -> bool:
    """st.cache_resource around storage.bundle.ensure_bundle, created on
    first use so importing this module never needs a Streamlit runtime."""
    global _BUNDLE_FETCHER
    if _BUNDLE_FETCHER is None:
        import streamlit as st

        from faostat_corr.storage.bundle import ensure_bundle

        _BUNDLE_FETCHER = st.cache_resource(
            show_spinner="Downloading the FAOSTAT data bundle (first start only)..."
        )(lambda url, expected_sha256: ensure_bundle(url, expected_sha256=expected_sha256))
    return _BUNDLE_FETCHER(url, expected_sha256)
