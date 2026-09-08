"""Pluggable data source loaders.

Supported ``data_source.type`` values: csv, excel, database, api.
Each loader returns a list of plain dicts (one dict per row/record) using the
raw column/field names found in the source — mapping onto the internal Point
model happens later in points.py. Heavy optional dependencies (openpyxl,
sqlalchemy, requests) are imported lazily so the toolkit works out of the box
for the csv case without pulling in extras that may not apply to a given
ARAC environment.
"""

from __future__ import annotations

import csv
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger("arac_automation")


class DataSourceError(Exception):
    """Raised when a configured data source cannot be read."""


def _load_csv(source_cfg: dict[str, Any]) -> list[dict[str, Any]]:
    path = Path(source_cfg["path"])
    if not path.is_file():
        raise DataSourceError(f"CSV source file not found: {path}")
    delimiter = source_cfg.get("delimiter", ",")
    with path.open("r", encoding=source_cfg.get("encoding", "utf-8-sig")) as fh:
        reader = csv.DictReader(fh, delimiter=delimiter)
        return [dict(row) for row in reader]


def _load_excel(source_cfg: dict[str, Any]) -> list[dict[str, Any]]:
    try:
        import openpyxl
    except ImportError as exc:
        raise DataSourceError(
            "openpyxl is required to read Excel sources (pip install openpyxl)"
        ) from exc

    path = Path(source_cfg["path"])
    if not path.is_file():
        raise DataSourceError(f"Excel source file not found: {path}")

    workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
    sheet_name = source_cfg.get("sheet")
    sheet = workbook[sheet_name] if sheet_name else workbook.active

    rows = sheet.iter_rows(values_only=True)
    try:
        header = [str(h).strip() if h is not None else "" for h in next(rows)]
    except StopIteration:
        return []

    records = []
    for row in rows:
        if row is None or all(cell is None for cell in row):
            continue
        records.append(dict(zip(header, row)))
    return records


def _load_database(source_cfg: dict[str, Any]) -> list[dict[str, Any]]:
    try:
        import sqlalchemy
    except ImportError as exc:
        raise DataSourceError(
            "sqlalchemy is required for database sources (pip install sqlalchemy)"
        ) from exc

    dsn = source_cfg.get("dsn")
    query = source_cfg.get("query")
    if not dsn or not query:
        raise DataSourceError(
            "database source requires both 'dsn' and 'query' in the config"
        )

    engine = sqlalchemy.create_engine(dsn)
    with engine.connect() as conn:
        result = conn.execute(sqlalchemy.text(query))
        return [dict(row._mapping) for row in result]


def _load_api(source_cfg: dict[str, Any]) -> list[dict[str, Any]]:
    try:
        import requests
    except ImportError as exc:
        raise DataSourceError(
            "requests is required for API sources (pip install requests)"
        ) from exc

    url = source_cfg.get("url")
    if not url:
        raise DataSourceError("api source requires a 'url' in the config")

    headers = {}
    token = source_cfg.get("auth_token")
    if token:
        headers["Authorization"] = f"Bearer {token}"

    response = requests.get(
        url, headers=headers, params=source_cfg.get("params"),
        timeout=source_cfg.get("timeout_seconds", 30),
    )
    response.raise_for_status()
    payload = response.json()
    # Single-page GET only; pagination is not implemented (see ARAC_AUTOMATION.md).

    records_key = source_cfg.get("records_key")
    if records_key:
        payload = payload.get(records_key, [])
    if not isinstance(payload, list):
        raise DataSourceError(
            "API response is not a list of records; set 'records_key' to the "
            "field that contains the list."
        )
    return payload


_LOADERS = {
    "csv": _load_csv,
    "excel": _load_excel,
    "database": _load_database,
    "api": _load_api,
}


def load_records(config: dict[str, Any]) -> list[dict[str, Any]]:
    """Load raw records from whichever data source is configured."""
    source_cfg = config.get("data_source", {})
    source_type = source_cfg.get("type")
    loader = _LOADERS.get(source_type)
    if loader is None:
        raise DataSourceError(
            f"Unsupported data_source.type '{source_type}'. "
            f"Expected one of: {', '.join(_LOADERS)}"
        )
    logger.info("Loading records from data source: %s", source_type)
    records = loader(source_cfg)
    logger.info("Loaded %d raw record(s) from %s source", len(records), source_type)
    return records
