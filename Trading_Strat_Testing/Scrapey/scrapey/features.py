"""Feature engineering for BoC policy-rate decision prediction."""

from __future__ import annotations

import numpy as np
import pandas as pd

FEATURE_COLS = [
    "cpi_yoy",
    "cpi_yoy_chg",
    "cpi_yoy_chg3",
    "cpi_yoy_ma3",
    "cpi_yoy_ma6",
    "unemployment",
    "unemp_chg",
    "unemp_chg3",
    "unemp_ma3",
    "rate_level",
    "rate_chg_1m",
    "rate_chg_3m",
    "real_rate_proxy",
    "inflation_gap",
    "labour_gap",
    "hawk_dove_score",
    "abs_inflation_gap",
    "policy_tightness",
]


def engineer_features(panel: pd.DataFrame) -> pd.DataFrame:
    """Create lagged macro / rate features known at decision time."""
    df = panel.sort_values("date").copy()
    df["rate_level"] = df["rate"]

    # Past rate moves only (no leakage from the forward label delta)
    df["rate_chg_1m"] = df["rate"].diff(1)
    df["rate_chg_3m"] = df["rate"].diff(3)

    df["cpi_yoy_chg"] = df["cpi_yoy"].diff(1)
    df["cpi_yoy_chg3"] = df["cpi_yoy"].diff(3)
    df["unemp_chg"] = df["unemployment"].diff(1)
    df["unemp_chg3"] = df["unemployment"].diff(3)
    df["cpi_yoy_ma3"] = df["cpi_yoy"].rolling(3, min_periods=1).mean()
    df["cpi_yoy_ma6"] = df["cpi_yoy"].rolling(6, min_periods=1).mean()
    df["unemp_ma3"] = df["unemployment"].rolling(3, min_periods=1).mean()

    df["real_rate_proxy"] = df["rate_level"] - df["cpi_yoy"]
    df["inflation_gap"] = df["cpi_yoy"] - 2.0  # BoC 2% target
    df["labour_gap"] = 6.0 - df["unemployment"]
    df["hawk_dove_score"] = df["inflation_gap"] + 0.5 * df["labour_gap"]
    df["abs_inflation_gap"] = df["inflation_gap"].abs()
    df["policy_tightness"] = df["rate_level"] - df["cpi_yoy_ma3"]

    # Binary view used for the primary accuracy metric in metrics.json
    df["decision_binary"] = np.where(df["decision"].eq("hold"), "hold", "change")

    df = df.dropna(subset=FEATURE_COLS + ["decision"]).reset_index(drop=True)
    return df


def xy_split(
    df: pd.DataFrame, target: str = "decision"
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    X = df[FEATURE_COLS].to_numpy(dtype=float)
    y = df[target].to_numpy()
    return X, y, FEATURE_COLS
