"""Shared, mostly pure helpers for the Streamlit pages.

Functions here that do not call Streamlit are unit-tested directly
(tests/test_components.py); the pages only wire them to widgets.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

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
