"""Paths and the multi-source registry (40+ gov / financial sites)."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
OUTPUTS = ROOT / "outputs"
        # "M" for older pandas; "ME" on newer — prefer month-end alias that works here
        return x.resample("M").last().to_frame(col)

USER_AGENT = (
    "Scrapey/0.1 (+educational research; Python requests + BeautifulSoup)"
)
REQUEST_TIMEOUT = 25

# Structured series used for modeling
VALET_BASE = "https://www.bankofcanada.ca/valet"
VALET_SERIES = {
    "policy_rate": "V39079",  # target overnight rate (%)
    "cpi_index": "V41690973",  # CPI index → converted to YoY in cleaning
}
STATCAN_WDS = "https://www150.statcan.gc.ca/t1/wds/rest/getDataFromVectorsAndLatestNPeriods"
STATCAN_VECTORS = {
    "unemployment": 2062815,  # LFS unemployment rate, Canada SA (%)
}

# 40+ government / financial pages scraped for tables & metadata.
# Structured series above are the modeling backbone; these pages expand
# coverage across federal, provincial, and market sources.
SOURCES: list[dict[str, str]] = [
    # --- Bank of Canada ---
    {"id": "boc_home", "category": "rates", "url": "https://www.bankofcanada.ca/"},
    {"id": "boc_policy_rate", "category": "rates", "url": "https://www.bankofcanada.ca/core-functions/monetary-policy/key-interest-rate/"},
    {"id": "boc_inflation", "category": "inflation", "url": "https://www.bankofcanada.ca/rates/indicators/key-variables/inflation/"},
    {"id": "boc_cpi", "category": "inflation", "url": "https://www.bankofcanada.ca/rates/price-indexes/cpi/"},
    {"id": "boc_stats", "category": "rates", "url": "https://www.bankofcanada.ca/rates/banking-and-financial-statistics/"},
    {"id": "boc_valet", "category": "rates", "url": "https://www.bankofcanada.ca/valet/docs"},
    {"id": "boc_press", "category": "rates", "url": "https://www.bankofcanada.ca/press/"},
    {"id": "boc_mpr", "category": "inflation", "url": "https://www.bankofcanada.ca/publications/mpr/"},
    {"id": "boc_labour", "category": "labour", "url": "https://www.bankofcanada.ca/rates/indicators/capacity-and-inflation-pressures/labour/"},
    {"id": "boc_indicators", "category": "macro", "url": "https://www.bankofcanada.ca/rates/indicators/"},
    # --- Statistics Canada ---
    {"id": "statcan_home", "category": "macro", "url": "https://www.statcan.gc.ca/en/start"},
    {"id": "statcan_cpi", "category": "inflation", "url": "https://www150.statcan.gc.ca/n1/en/type/data?text=consumer+price+index"},
    {"id": "statcan_lfs", "category": "labour", "url": "https://www150.statcan.gc.ca/n1/en/type/data?text=labour+force+survey"},
    {"id": "statcan_gdp", "category": "macro", "url": "https://www150.statcan.gc.ca/n1/en/type/data?text=gross+domestic+product"},
    {"id": "statcan_subjects", "category": "macro", "url": "https://www.statcan.gc.ca/en/subjects-start"},
    {"id": "statcan_prices", "category": "inflation", "url": "https://www.statcan.gc.ca/en/subjects-start/prices_and_price_indexes"},
    {"id": "statcan_labour", "category": "labour", "url": "https://www.statcan.gc.ca/en/subjects-start/labour"},
    {"id": "statcan_economy", "category": "macro", "url": "https://www.statcan.gc.ca/en/subjects-start/economic_accounts"},
    # --- Finance Canada / federal ---
    {"id": "fin_home", "category": "macro", "url": "https://www.canada.ca/en/department-finance.html"},
    {"id": "fin_econ", "category": "macro", "url": "https://www.canada.ca/en/department-finance/economic-data.html"},
    {"id": "esdc_labour", "category": "labour", "url": "https://www.canada.ca/en/employment-social-development.html"},
    {"id": "cmhc", "category": "housing", "url": "https://www.cmhc-schl.gc.ca/"},
    {"id": "cmhc_rates", "category": "housing", "url": "https://www.cmhc-schl.gc.ca/professionals/housing-markets-data-and-research"},
    {"id": "osfi", "category": "rates", "url": "https://www.osfi-bsif.gc.ca/"},
    {"id": "tbs", "category": "macro", "url": "https://www.canada.ca/en/treasury-board-secretariat.html"},
    # --- Provincial stats / finance ---
    {"id": "on_fin", "category": "macro", "url": "https://www.ontario.ca/page/ministry-finance"},
    {"id": "on_stats", "category": "macro", "url": "https://data.ontario.ca/"},
    {"id": "qc_fin", "category": "macro", "url": "https://www.quebec.ca/en/government/ministere/finances"},
    {"id": "qc_stat", "category": "macro", "url": "https://statistique.quebec.ca/en"},
    {"id": "bc_fin", "category": "macro", "url": "https://www2.gov.bc.ca/gov/content/governments/organizational-structure/ministries-organizations/ministries/finance"},
    {"id": "bc_stats", "category": "macro", "url": "https://www2.gov.bc.ca/gov/content/data/statistics"},
    {"id": "ab_fin", "category": "macro", "url": "https://www.alberta.ca/treasury-board-and-finance"},
    {"id": "ab_stats", "category": "labour", "url": "https://www.alberta.ca/labour-statistics"},
    {"id": "mb_fin", "category": "macro", "url": "https://www.gov.mb.ca/finance/"},
    {"id": "sk_fin", "category": "macro", "url": "https://www.saskatchewan.ca/government/government-structure/ministries/finance"},
    {"id": "ns_fin", "category": "macro", "url": "https://novascotia.ca/finance/"},
    {"id": "nb_fin", "category": "macro", "url": "https://www2.gnb.ca/content/gnb/en/departments/finance.html"},
    # --- Market / financial reference ---
    {"id": "tsx", "category": "markets", "url": "https://www.tsx.com/"},
    {"id": "iiroc", "category": "markets", "url": "https://www.iiroc.ca/"},
    {"id": "cds", "category": "markets", "url": "https://www.cds.ca/"},
    {"id": "cfainstitute_ca", "category": "markets", "url": "https://www.cfainstitute.org/"},
    {"id": "imf_canada", "category": "macro", "url": "https://www.imf.org/en/Countries/CAN"},
    {"id": "oecd_canada", "category": "macro", "url": "https://www.oecd.org/canada/"},
    {"id": "worldbank_can", "category": "macro", "url": "https://data.worldbank.org/country/canada"},
    {"id": "fred_canada", "category": "macro", "url": "https://fred.stlouisfed.org/tags/series?t=canada"},
]

assert len(SOURCES) >= 40, f"Need 40+ sources, got {len(SOURCES)}"
