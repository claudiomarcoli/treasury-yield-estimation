
"""
Central configuration for the Treasury Yield Curve ML project.

Defines project paths, data sources, sampling parameters
and reproducibility settings.

AI assistance: OpenAI ChatGPT.
Original sampling parameters recovered from the pilot implementation,
developed with assistance from Claude (Anthropic).
"""

from pathlib import Path


# ============================================================
# 1. PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

CODE_DIR = ROOT / "code"
DATA_DIR = ROOT / "data"

RAW_DIR = DATA_DIR / "raw"
DESIGN_DIR = DATA_DIR / "design"
PROCESSED_DIR = DATA_DIR / "processed"

FEDINVEST_DIR = RAW_DIR / "fedinvest"

RESULTS_DIR = ROOT / "results"
REGRESSION_DIR = RESULTS_DIR / "regression"
REGIMES_DIR = RESULTS_DIR / "regimes"
MISPRICING_DIR = RESULTS_DIR / "mispricing"
ROBUSTNESS_DIR = RESULTS_DIR / "robustness"

FIGURES_DIR = ROOT / "figures"
TABLES_DIR = ROOT / "tables"


# ============================================================
# 2. DATA FILES
# ============================================================

SAMPLE_FILE = DESIGN_DIR / "sample_dates.csv"

AUCTIONS_FILE = RAW_DIR / "treasury_auctions.csv"
TREASURY_YIELDS_FILE = RAW_DIR / "treasury_yields.csv"

BOND_PANEL_FILE = PROCESSED_DIR / "bond_panel.csv"
MARKET_PANEL_FILE = PROCESSED_DIR / "market_panel.csv"
TRADING_PAIRS_FILE = PROCESSED_DIR / "trading_day_pairs.csv"


# ============================================================
# 3. REPRODUCIBILITY
# ============================================================

SEED = 2026

DAYS_PER_REGIME = 15
EXPECTED_INITIAL_DATES = 45
EXPECTED_DATE_PAIRS = 45
EXPECTED_SAMPLE_ROWS = 90
EXPECTED_UNIQUE_DATES = 81

N_FOLDS = 5


# ============================================================
# 4. ORIGINAL SAMPLING DESIGN
# ============================================================

SAMPLING_WINDOWS = {
    "calm": [
        ("2017-01-03", "2019-07-31"),
    ],
    "hiking": [
        ("2022-03-01", "2022-10-31"),
    ],
    "stress": [
        ("2020-03-09", "2020-04-09"),
        ("2023-03-09", "2023-03-31"),
    ],
}


# ============================================================
# 5. FEDINVEST DATA
# ============================================================

FEDINVEST_URL = (
    "https://www.treasurydirect.gov/"
    "GA-FI/FedInvest/selectSecurityPriceDate"
)

FEDINVEST_COLUMNS = [
    "cusip",
    "security_type",
    "rate",
    "maturity_date",
    "call_date",
    "buy",
    "sell",
    "end_of_day",
]


# ============================================================
# 6. TREASURY AUCTION DATA
# ============================================================

AUCTIONS_API_URL = (
    "https://api.fiscaldata.treasury.gov/"
    "services/api/fiscal_service/"
    "v1/accounting/od/auctions_query"
)

AUCTIONS_START_DATE = "1987-01-01"

AUCTIONS_FIELDS = [
    "record_date",
    "cusip",
    "security_type",
    "security_term",
    "issue_date",
    "maturity_date",
    "offering_amt",
    "total_accepted",
]


# ============================================================
# 7. HISTORICAL TREASURY YIELD CURVES
# ============================================================

TREASURY_BASE_URL = "https://home.treasury.gov"

TREASURY_XML_URL = (
    TREASURY_BASE_URL
    + "/resource-center/data-chart-center/"
    + "interest-rates/pages/xml"
    + "?data=daily_treasury_yield_curve"
    + "&field_tdr_date_value={year}"
)

YIELD_CURVE_START_DATE = "1990-01-02"
YIELD_CURVE_END_DATE = "2026-11-10"

CORE_MATURITIES = [
    "3m",
    "6m",
    "1y",
    "2y",
    "3y",
    "5y",
    "7y",
    "10y",
]


# ============================================================
# 8. NETWORK SETTINGS
# ============================================================

REQUEST_TIMEOUT = 60
MAX_RETRIES = 4

USER_AGENT = "ADA-course-project (HEC Lausanne, academic use)"
