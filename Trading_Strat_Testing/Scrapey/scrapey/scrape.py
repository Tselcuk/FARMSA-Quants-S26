"""BeautifulSoup + requests scraping pipeline for Scrapey sources."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from typing import Any

import pandas as pd
import requests
from bs4 import BeautifulSoup

from .config import (
    DATA_RAW,
    REQUEST_TIMEOUT,
    SOURCES,
    STATCAN_VECTORS,
    STATCAN_WDS,
    USER_AGENT,
    VALET_BASE,
    VALET_SERIES,
)

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": USER_AGENT, "Accept": "text/html,application/json"})


def _get(url: str) -> requests.Response:
    resp = SESSION.get(url, timeout=REQUEST_TIMEOUT)
    resp.raise_for_status()
    return resp


def scrape_page(source: dict[str, str]) -> dict[str, Any]:
    """Fetch one page and extract title, headings, and HTML tables."""
    record: dict[str, Any] = {
        "id": source["id"],
        "category": source["category"],
        "url": source["url"],
        "scraped_at": datetime.now(timezone.utc).isoformat(),
        "ok": False,
        "status_code": None,
        "title": None,
        "headings": [],
        "n_tables": 0,
        "table_preview": [],
        "error": None,
    }
    try:
        resp = _get(source["url"])
        record["status_code"] = resp.status_code
        soup = BeautifulSoup(resp.text, "lxml")
        title = soup.find("title")
        record["title"] = title.get_text(strip=True) if title else None
        record["headings"] = [
            h.get_text(" ", strip=True)
            for h in soup.find_all(["h1", "h2"])[:12]
            if h.get_text(strip=True)
        ]
        tables = soup.find_all("table")
        record["n_tables"] = len(tables)
        previews: list[list[list[str]]] = []
        for table in tables[:3]:
            rows = []
            for tr in table.find_all("tr")[:8]:
                cells = [
                    c.get_text(" ", strip=True)
                    for c in tr.find_all(["th", "td"])
                ]
                if cells:
                    rows.append(cells)
            if rows:
                previews.append(rows)
        record["table_preview"] = previews
        record["ok"] = True
    except Exception as exc:  # noqa: BLE001 — collect per-source failures
        record["error"] = f"{type(exc).__name__}: {exc}"
    return record


def scrape_all_sources(sleep_s: float = 0.15) -> pd.DataFrame:
    """Scrape the full 40+ source registry; persist a JSONL + CSV summary."""
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    jsonl_path = DATA_RAW / "source_scrape.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as fh:
        for source in SOURCES:
            row = scrape_page(source)
            rows.append(row)
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            time.sleep(sleep_s)

    df = pd.DataFrame(rows)
    df.to_csv(DATA_RAW / "source_scrape_summary.csv", index=False)
    return df


def fetch_valet_series(series_id: str, start_date: str = "2000-01-01") -> pd.DataFrame:
    """Pull a Bank of Canada Valet observation series as a dated DataFrame."""
    url = f"{VALET_BASE}/observations/{series_id}/json"
    resp = _get(url)
    payload = resp.json()
    obs = payload.get("observations", [])
    records = []
    for row in obs:
        date = row.get("d")
        # Valet packs values under the series id key
        cell = row.get(series_id) or next(
            (v for k, v in row.items() if k != "d"), None
        )
        if not date or not cell:
            continue
        val = cell.get("v") if isinstance(cell, dict) else cell
        if val in (None, ""):
            continue
        try:
            records.append({"date": pd.Timestamp(date), "value": float(val)})
        except (TypeError, ValueError):
            continue
    df = pd.DataFrame(records).sort_values("date").drop_duplicates("date")
    if start_date and not df.empty:
        df = df[df["date"] >= pd.Timestamp(start_date)]
    return df.reset_index(drop=True)


def fetch_statcan_vector(vector_id: int, latest_n: int = 500) -> pd.DataFrame:
    """Pull a Statistics Canada WDS vector (e.g. LFS unemployment)."""
    resp = SESSION.post(
        STATCAN_WDS,
        json=[{"vectorId": int(vector_id), "latestN": int(latest_n)}],
        timeout=REQUEST_TIMEOUT,
    )
    resp.raise_for_status()
    payload = resp.json()[0]
    if payload.get("status") != "SUCCESS":
        raise RuntimeError(f"StatsCan WDS error for vector {vector_id}: {payload}")
    points = payload["object"]["vectorDataPoint"]
    records = []
    for pt in points:
        try:
            records.append(
                {
                    "date": pd.Timestamp(pt["refPer"]),
                    "value": float(pt["value"]),
                }
            )
        except (KeyError, TypeError, ValueError):
            continue
    return (
        pd.DataFrame(records)
        .sort_values("date")
        .drop_duplicates("date")
        .reset_index(drop=True)
    )


def fetch_structured_macro() -> dict[str, pd.DataFrame]:
    """Download policy rate + CPI (BoC) and unemployment (StatsCan)."""
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    out: dict[str, pd.DataFrame] = {}
    for name, series_id in VALET_SERIES.items():
        df = fetch_valet_series(series_id)
        path = DATA_RAW / f"{name}.csv"
        df.to_csv(path, index=False)
        out[name] = df
    for name, vector_id in STATCAN_VECTORS.items():
        df = fetch_statcan_vector(vector_id)
        path = DATA_RAW / f"{name}.csv"
        df.to_csv(path, index=False)
        out[name] = df
    return out


def run_scrape(include_pages: bool = True) -> dict[str, Any]:
    """Full scrape entrypoint used by the pipeline."""
    structured = fetch_structured_macro()
    page_summary = scrape_all_sources() if include_pages else None
    return {
        "structured": structured,
        "pages": page_summary,
        "n_sources": len(SOURCES),
        "n_pages_ok": int(page_summary["ok"].sum()) if page_summary is not None else 0,
    }
