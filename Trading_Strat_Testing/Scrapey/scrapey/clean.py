"""Cleaning and alignment of Canadian macro series."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import DATA_PROCESSED, DATA_RAW


def _read_series(name: str) -> pd.DataFrame:
    path = DATA_RAW / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}; run scrape first")
    df = pd.read_csv(path, parse_dates=["date"])
    df = df.dropna(subset=["value"]).sort_values("date")
    return df.reset_index(drop=True)


def _to_month(df: pd.DataFrame, col: str) -> pd.DataFrame:
    x = df.set_index("date")["value"].sort_index()
    # "M" works on older pandas; month-end labels
    return x.resample("M").last().to_frame(col)


def monthly_macro(cpi_index: pd.DataFrame, unemp: pd.DataFrame) -> pd.DataFrame:
    """Resample CPI index → YoY and unemployment to month-end, then merge."""
    cpi_m = _to_month(cpi_index, "cpi_index")
    cpi_m["cpi_yoy"] = cpi_m["cpi_index"].pct_change(12) * 100.0
    out = cpi_m[["cpi_yoy"]].join(_to_month(unemp, "unemployment"), how="outer")
    out = out.ffill().dropna()
    return out.reset_index().rename(columns={"date": "month"})


def policy_monthly(policy: pd.DataFrame) -> pd.DataFrame:
    """Month-end policy rate path."""
    return (
        _to_month(policy, "rate")
        .reset_index()
        .rename(columns={"date": "month"})
        .dropna()
    )


def build_clean_panel(horizon_months: int = 2) -> pd.DataFrame:
    """
    Monthly decision panel: at each month-end, label the *forward* policy move.

    Label uses only information available at month t:
      decision = hike / hold / cut from rate(t) → rate(t + horizon)
    """
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    policy = _read_series("policy_rate")
    cpi = _read_series("cpi_index")
    unemp = _read_series("unemployment")

    rates = policy_monthly(policy)
    macro = monthly_macro(cpi, unemp)
    panel = rates.merge(macro, on="month", how="inner").sort_values("month")

    future = panel["rate"].shift(-horizon_months)
    panel["delta"] = future - panel["rate"]
    panel = panel.dropna(subset=["delta", "cpi_yoy", "unemployment"]).copy()

    def _label(d: float) -> str:
        if d > 1e-9:
            return "hike"
        if d < -1e-9:
            return "cut"
        return "hold"

    panel["decision"] = panel["delta"].map(_label)
    panel["date"] = panel["month"]
    panel.to_csv(DATA_PROCESSED / "decision_panel.csv", index=False)
    macro.to_csv(DATA_PROCESSED / "monthly_macro.csv", index=False)
    return panel.reset_index(drop=True)


def load_panel(path: Path | None = None) -> pd.DataFrame:
    path = path or (DATA_PROCESSED / "decision_panel.csv")
    return pd.read_csv(path, parse_dates=["date", "month"])
