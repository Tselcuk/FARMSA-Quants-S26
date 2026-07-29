"""Matplotlib visualizations for Scrapey EDA and model performance."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import OUTPUTS
from .model import ModelResult


def _save(fig: plt.Figure, name: str) -> None:
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    path = OUTPUTS / name
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def plot_macro_trends(featured: pd.DataFrame) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    axes[0].plot(featured["date"], featured["cpi_yoy"], color="#1f77b4", lw=1.8)
    axes[0].axhline(2.0, color="#888", ls="--", lw=1, label="2% target")
    axes[0].set_ylabel("CPI YoY (%)")
    axes[0].legend(loc="upper right", fontsize=8)
    axes[0].set_title("Canadian macro trends (aligned to BoC decision dates)")

    axes[1].plot(featured["date"], featured["unemployment"], color="#ff7f0e", lw=1.8)
    axes[1].set_ylabel("Unemployment (%)")

    axes[2].step(featured["date"], featured["rate_level"], where="post", color="#2ca02c", lw=1.8)
    axes[2].set_ylabel("Policy rate (%)")
    axes[2].set_xlabel("Date")
    _save(fig, "macro_trends.png")


def plot_decision_counts(featured: pd.DataFrame) -> None:
    counts = featured["decision"].value_counts().reindex(["cut", "hold", "hike"]).fillna(0)
    fig, ax = plt.subplots(figsize=(6, 4))
    colors = {"cut": "#d62728", "hold": "#7f7f7f", "hike": "#2ca02c"}
    ax.bar(counts.index, counts.values, color=[colors.get(i, "#333") for i in counts.index])
    ax.set_title("BoC decision label counts")
    ax.set_ylabel("Meetings")
    _save(fig, "decision_counts.png")


def plot_confusion(result: ModelResult) -> None:
    cm = result.confusion.astype(float)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(result.labels)), result.labels)
    ax.set_yticks(range(len(result.labels)), result.labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion matrix (acc={result.accuracy:.1%})")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center", color="black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    _save(fig, "confusion_matrix.png")


def plot_feature_importance(result: ModelResult) -> None:
    # Mean |coef| across classes as a simple importance proxy
    imp = result.coefs.abs().mean(axis=0).sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(imp.index, imp.values, color="#9467bd")
    ax.set_title("Logistic regression |coefficient| importance")
    ax.set_xlabel("Mean |coef| across classes")
    _save(fig, "feature_importance.png")


def plot_all(result: ModelResult) -> None:
    plot_macro_trends(result.featured)
    plot_decision_counts(result.featured)
    plot_confusion(result)
    plot_feature_importance(result)
