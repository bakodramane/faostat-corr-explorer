from __future__ import annotations

import io
from datetime import datetime, timezone

import pandas as pd

TIMESTAMP_FORMAT = "%Y%m%dT%H%M%SZ"


def timestamped_filename(prefix: str, extension: str) -> str:
    """`{prefix}_{UTC timestamp}.{extension}` so successive exports from the
    same page never collide and the pull time is visible from the filename
    alone, mirroring the UTC timestamps already used for manifest/cache
    freshness (storage/cache.py)."""
    stamp = datetime.now(timezone.utc).strftime(TIMESTAMP_FORMAT)
    return f"{prefix}_{stamp}.{extension}"


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def to_excel_bytes(df: pd.DataFrame) -> bytes:
    """A single-sheet .xlsx as bytes, via openpyxl - pure Python, so this
    needs no C++ build toolchain on Windows (architecture.md §7)."""
    buffer = io.BytesIO()
    df.to_excel(buffer, index=False, engine="openpyxl")
    return buffer.getvalue()
