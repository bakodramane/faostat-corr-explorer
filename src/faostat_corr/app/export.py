from __future__ import annotations

import io
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version

import pandas as pd

TIMESTAMP_FORMAT = "%Y%m%dT%H%M%SZ"


def timestamped_filename(prefix: str, extension: str) -> str:
    """`{prefix}_{UTC timestamp}.{extension}` so successive exports from the
    same page never collide and the pull time is visible from the filename
    alone, mirroring the UTC timestamps already used for manifest/cache
    freshness (storage/cache.py)."""
    stamp = datetime.now(timezone.utc).strftime(TIMESTAMP_FORMAT)
    return f"{prefix}_{stamp}.{extension}"


def package_version() -> str:
    """The installed faostat-corr-explorer version, for an export's own
    provenance (review item B6). A small, deliberate duplicate of
    cli._package_version rather than a shared import: cli.py sits in the
    orchestration layer and app/ in the application layer
    (architecture.md §5), and the app pages importing from cli would invert
    that dependency for the sake of five lines."""
    try:
        return version("faostat-corr-explorer")
    except PackageNotFoundError:
        return "unknown"


def build_about_sheet(
    config: dict[str, object], column_notes: dict[str, str]
) -> pd.DataFrame:
    """A tidy (Field, Value) frame for the Excel export's "About" sheet
    (review item B6): the full configuration this export was produced
    under, followed by a short note on how to read each column - so an
    exported copy is self-describing on its own, without the README or the
    app open alongside it. `config` values are written as-is (str() by
    pandas/openpyxl for anything not already a plain scalar); a list value
    (e.g. the domains in scope) is joined into one readable string first.
    """
    rows: list[dict[str, object]] = [{"Field": "Configuration", "Value": ""}]
    for key, raw_value in config.items():
        value = ", ".join(str(v) for v in raw_value) if isinstance(raw_value, list) else raw_value
        rows.append({"Field": key, "Value": value})
    rows.append({"Field": "", "Value": ""})
    rows.append({"Field": "Column", "Value": "Meaning"})
    for column, note in column_notes.items():
        rows.append({"Field": column, "Value": note})
    return pd.DataFrame(rows)


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def to_excel_bytes(df: pd.DataFrame, about: pd.DataFrame | None = None) -> bytes:
    """An .xlsx as bytes, via openpyxl - pure Python, so this needs no C++
    build toolchain on Windows (architecture.md §7). With `about` given
    (build_about_sheet's output, review item B6), the data lands on a
    sheet named "Data" and `about` on a second sheet named "About", so the
    exported file explains itself without needing the README or the app
    open alongside it; without it, the data sheet keeps pandas' own default
    name ("Sheet1"), matching this function's pre-existing behaviour for a
    caller that has no About content to attach.
    """
    buffer = io.BytesIO()
    if about is None:
        df.to_excel(buffer, index=False, engine="openpyxl")
    else:
        with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
            df.to_excel(writer, index=False, sheet_name="Data")
            about.to_excel(writer, index=False, sheet_name="About")
    return buffer.getvalue()


def with_provenance(df: pd.DataFrame, package_version_value: str) -> pd.DataFrame:
    """A copy of `df` with `generated_at` (UTC ISO timestamp) and
    `package_version` columns appended - the per-row export provenance every
    page attaches (review item B6). Cheap and eager, unlike the CSV/Excel
    serialisation, which the pages defer until a download is clicked."""
    stamped = df.copy()
    stamped["generated_at"] = datetime.now(timezone.utc).isoformat()
    stamped["package_version"] = package_version_value
    return stamped
