# Scrapey

Canadian macroeconomic scrape → feature engineering → Bank of Canada policy-rate classifier.

## What it does

1. **Scrapes 40+** government and financial websites with **Python + BeautifulSoup** (BoC, StatsCan, Finance Canada, provincial finance/stats, CMHC, market references).
2. Pulls structured **inflation, unemployment, and overnight target rate** history from the Bank of Canada Valet API.
3. Cleans and merges series with **Pandas / NumPy**, engineers gap-style features, and trains a **Scikit-Learn logistic regression** to predict BoC decisions (`hike` / `hold` / `cut`).
4. Plots macro trends and model performance with **Matplotlib** into `outputs/`.

## Setup

```bash
cd Scrapey
pip install -r requirements.txt
```

## Run

```bash
# Full pipeline (HTML sources + Valet series + model + plots)
python -m scrapey

# Faster: skip the 40+ page crawl, keep Valet + model
python -m scrapey --skip-pages
```

Artifacts land in:

- `data/raw/` — scrape JSONL/CSV + Valet series
- `data/processed/` — aligned decision panel + features
- `outputs/` — `metrics.json`, coefficients, PNG charts
