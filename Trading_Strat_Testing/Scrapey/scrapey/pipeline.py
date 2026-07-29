"""End-to-end Scrapey pipeline orchestration."""

from __future__ import annotations

import argparse
from typing import Any

from .clean import build_clean_panel
from .config import OUTPUTS, SOURCES
from .model import train_policy_model
from .scrape import run_scrape
from .viz import plot_all


def run_pipeline(skip_pages: bool = False) -> dict[str, Any]:
    print(f"Scrapey · scraping {len(SOURCES)} sources + BoC Valet series…")
    scrape_info = run_scrape(include_pages=not skip_pages)
    if scrape_info["pages"] is not None:
        print(
            f"  pages ok: {scrape_info['n_pages_ok']}/{scrape_info['n_sources']}"
        )
    for name, df in scrape_info["structured"].items():
        print(f"  {name}: {len(df)} observations")

    print("Cleaning / aligning decision panel…")
    panel = build_clean_panel()
    print(f"  panel rows: {len(panel)}")

    print("Training logistic regression…")
    result = train_policy_model(panel)
    print(f"  holdout accuracy (hold vs change): {result.accuracy:.1%}")
    print(result.report)

    print("Writing Matplotlib figures…")
    plot_all(result)
    print(f"  outputs → {OUTPUTS}")

    return {
        "n_sources": scrape_info["n_sources"],
        "n_pages_ok": scrape_info["n_pages_ok"],
        "accuracy": result.accuracy,
        "n_samples": len(result.featured),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Scrapey BoC policy-rate pipeline")
    parser.add_argument(
        "--skip-pages",
        action="store_true",
        help="Skip the 40+ HTML page scrape; only pull Valet time series",
    )
    args = parser.parse_args(argv)
    summary = run_pipeline(skip_pages=args.skip_pages)
    print("\nDone:", summary)


if __name__ == "__main__":
    main()
