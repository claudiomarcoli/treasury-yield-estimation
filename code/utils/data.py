
"""
Data acquisition and raw data validation.

Sources:
    - TreasuryDirect FedInvest historical prices
    - US Treasury Fiscal Data API
    - US Treasury Daily Interest Rate XML Feed

Adapted from pilot scripts developed with Claude (Anthropic).
Refactoring, validation and integration assisted by OpenAI ChatGPT.
"""

import hashlib
import time
import urllib.robotparser
import xml.etree.ElementTree as ET

import pandas as pd
import requests

from config import (
    ROOT,
    RAW_DIR,
    FEDINVEST_DIR,
    FEDINVEST_COLUMNS,
    AUCTIONS_FILE,
    AUCTIONS_API_URL,
    AUCTIONS_START_DATE,
    AUCTIONS_FIELDS,
    TREASURY_YIELDS_FILE,
    TREASURY_BASE_URL,
    TREASURY_XML_URL,
    YIELD_CURVE_START_DATE,
    YIELD_CURVE_END_DATE,
    CORE_MATURITIES,
    REQUEST_TIMEOUT,
    MAX_RETRIES,
    USER_AGENT,
)


# ============================================================
# 1. GENERAL UTILITIES
# ============================================================

HEADERS = {"User-Agent": USER_AGENT}

XML_DIR = RAW_DIR / "treasury_xml"

XML_FIELDS = {
    "BC_1MONTH": "1m",
    "BC_1_5MONTH": "1.5m",
    "BC_2MONTH": "2m",
    "BC_3MONTH": "3m",
    "BC_4MONTH": "4m",
    "BC_6MONTH": "6m",
    "BC_1YEAR": "1y",
    "BC_2YEAR": "2y",
    "BC_3YEAR": "3y",
    "BC_5YEAR": "5y",
    "BC_7YEAR": "7y",
    "BC_10YEAR": "10y",
    "BC_20YEAR": "20y",
    "BC_30YEAR": "30y",
}


def get_response(url, params=None):
    """Send an HTTP GET request with timeout and retries."""

    for attempt in range(MAX_RETRIES):

        try:
            response = requests.get(
                url,
                params=params,
                headers=HEADERS,
                timeout=REQUEST_TIMEOUT,
            )

            response.raise_for_status()

            return response

        except requests.RequestException as error:

            if attempt == MAX_RETRIES - 1:
                raise

            delay = 2 ** (attempt + 1)

            print(
                f"Request failed: {error}\n"
                f"Retrying in {delay} seconds."
            )

            time.sleep(delay)


def save_csv(df, path):
    """Write a CSV atomically to avoid incomplete output files."""

    path.parent.mkdir(parents=True, exist_ok=True)

    temporary = path.with_suffix(".tmp")

    df.to_csv(temporary, index=False)

    temporary.replace(path)


def file_hash(path):
    """Calculate a SHA-256 checksum for a raw data file."""

    sha = hashlib.sha256()

    with path.open("rb") as file:

        for block in iter(
            lambda: file.read(65536),
            b"",
        ):
            sha.update(block)

    return sha.hexdigest()


# ============================================================
# 2. FEDINVEST HISTORICAL PRICES
# ============================================================

def read_fedinvest(path):
    """
    Read a FedInvest file without modifying its contents.

    The original CSV files contain eight columns and no header.
    Financial cleaning is performed in the next project stage.
    """

    df = pd.read_csv(
        path,
        header=None,
        dtype=str,
        keep_default_na=False,
    )

    if df.empty:
        raise ValueError(f"Empty FedInvest file: {path}")

    if df.shape[1] != len(FEDINVEST_COLUMNS):

        raise ValueError(
            f"{path.name}: expected "
            f"{len(FEDINVEST_COLUMNS)} columns, "
            f"found {df.shape[1]}."
        )

    df.columns = FEDINVEST_COLUMNS

    df = df.apply(lambda column: column.str.strip())

    return df


def validate_fedinvest_content(files):
    """
    Inspect the structure and contents of all FedInvest files.

    Returns an inventory with file-level quality indicators.
    Does not drop or modify raw observations.
    """

    records = []

    for observation_date, path in sorted(files.items()):

        df = read_fedinvest(path)

        valid_cusips = df["cusip"].str.fullmatch(
            r"[A-Z0-9]{9}"
        )

        if not valid_cusips.all():
            raise ValueError(
                f"{path.name}: invalid CUSIP values."
            )

        maturity = pd.to_datetime(
            df["maturity_date"],
            format="%m/%d/%Y",
            errors="coerce",
        )

        if maturity.isna().any():
            raise ValueError(
                f"{path.name}: invalid maturity dates."
            )

        prices = pd.to_numeric(
            df["end_of_day"],
            errors="coerce",
        )

        duplicates = int(
            df["cusip"].duplicated().sum()
        )

        records.append({
            "date": observation_date,
            "file": str(path.relative_to(ROOT)),
            "rows": len(df),
            "unique_cusips": df["cusip"].nunique(),
            "duplicate_cusips": duplicates,
            "missing_eod": int(prices.isna().sum()),
            "zero_eod": int((prices == 0).sum()),
            "sha256": file_hash(path),
        })

    inventory = pd.DataFrame(records)

    print("\nFedInvest content validation:")
    print(f"  Files inspected: {len(inventory)}")
    print(f"  Raw observations: {inventory['rows'].sum():,}")
    print(f"  Duplicate CUSIPs: {inventory['duplicate_cusips'].sum()}")
    print(f"  Missing EOD prices: {inventory['missing_eod'].sum()}")
    print(f"  Zero EOD prices: {inventory['zero_eod'].sum()}")

    return inventory


# ============================================================
# 3. TREASURY AUCTION HISTORY
# ============================================================

def validate_auctions(df):
    """Check the schema and essential auction fields."""

    missing_columns = set(AUCTIONS_FIELDS) - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing auction columns: {missing_columns}"
        )

    if df.empty:
        raise ValueError("Auction dataset is empty.")

    if df["cusip"].isna().any():
        raise ValueError("Missing CUSIPs in auction dataset.")

    issue_dates = pd.to_datetime(
        df["issue_date"],
        errors="coerce",
    )

    if issue_dates.isna().any():
        raise ValueError("Invalid auction issue dates.")

    print(f"  Auction records: {len(df):,}")
    print(f"  Distinct CUSIPs: {df['cusip'].nunique():,}")
    print(
        f"  Issue date range: "
        f"{issue_dates.min().date()} to "
        f"{issue_dates.max().date()}"
    )

    return df


def download_auctions(page_size=1000):
    """
    Download Treasury auction history using API pagination.

    Existing local data are reused by default.
    """

    if AUCTIONS_FILE.exists():

        print("Reusing existing Treasury auction snapshot.")

        df = pd.read_csv(
            AUCTIONS_FILE,
            dtype={"cusip": str},
        )

        return validate_auctions(df)

    rows = []
    page = 1

    auction_filter = (
        f"issue_date:gte:{AUCTIONS_START_DATE},"
        f"issue_date:lte:{YIELD_CURVE_END_DATE}"
    )

    while True:

        params = {
            "fields": ",".join(AUCTIONS_FIELDS),
            "filter": auction_filter,
            "sort": "issue_date,cusip,record_date,security_term",
            "page[size]": page_size,
            "page[number]": page,
        }

        response = get_response(
            AUCTIONS_API_URL,
            params=params,
        )

        payload = response.json()

        rows.extend(payload["data"])

        total_pages = int(
            payload["meta"]["total-pages"]
        )

        expected_rows = int(
            payload["meta"]["total-count"]
        )

        print(
            f"  Auction page {page}/{total_pages}",
            end="\r",
        )

        if page >= total_pages:
            break

        page += 1

        time.sleep(0.3)

    print()

    if len(rows) != expected_rows:
        raise ValueError(
            f"Incomplete auction download: "
            f"{len(rows)} of {expected_rows} rows."
        )

    df = pd.DataFrame(rows)

    validate_auctions(df)

    save_csv(df, AUCTIONS_FILE)

    print(
        f"  Saved: {AUCTIONS_FILE.relative_to(ROOT)}"
    )

    return df


# ============================================================
# 4. OFFICIAL TREASURY YIELD CURVES
# ============================================================

def check_robots(url):
    """Verify that the Treasury XML route allows this client."""

    robots_url = TREASURY_BASE_URL + "/robots.txt"

    response = requests.get(
        robots_url,
        headers=HEADERS,
        timeout=REQUEST_TIMEOUT,
    )

    if response.status_code == 404:
        return

    response.raise_for_status()

    parser = urllib.robotparser.RobotFileParser()

    parser.parse(response.text.splitlines())

    if not parser.can_fetch(USER_AGENT, url):

        raise PermissionError(
            "Treasury robots.txt disallows this request. "
            "Use the official manual CSV download route."
        )


def local_name(tag):
    """Remove the XML namespace from an element name."""

    return tag.rsplit("}", 1)[-1]


def parse_treasury_xml(content):
    """Parse the Treasury XML response into tabular data."""

    root = ET.fromstring(content)

    rows = []

    for element in root.iter():

        if local_name(element.tag) != "properties":
            continue

        row = {}

        for child in element:

            field = local_name(child.tag).upper()

            value = child.text

            if field == "NEW_DATE" and value:

                row["date"] = value[:10]

            elif field in XML_FIELDS:

                row[XML_FIELDS[field]] = (
                    float(value)
                    if value is not None
                    and value.strip()
                    else float("nan")
                )

        if "date" in row:
            rows.append(row)

    if not rows:

        raise ValueError(
            "The Treasury XML response contains no data."
        )

    return pd.DataFrame(rows)


def validate_treasury_yields(df):
    """Validate the historical yield curve snapshot."""

    if df.empty:
        raise ValueError("Treasury yield dataset is empty.")

    required = {"date", *CORE_MATURITIES}

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing Treasury yield columns: {missing}"
        )

    df = df.copy()

    df["date"] = pd.to_datetime(
        df["date"],
        errors="raise",
    )

    if df["date"].duplicated().any():
        raise ValueError(
            "Duplicate dates in Treasury yield dataset."
        )

    start = pd.Timestamp(YIELD_CURVE_START_DATE)
    end = pd.Timestamp(YIELD_CURVE_END_DATE)

    df = df.loc[
        df["date"].between(start, end)
    ].copy()

    if df.empty:
        raise ValueError(
            "No yield data within the required period."
        )

    if df["date"].min() != start:
        raise ValueError(
            "Historical Treasury data start too late."
        )

    if df["date"].max() != end:
        raise ValueError(
            "Historical Treasury data do not reach "
            "the configured cutoff."
        )

    for column in CORE_MATURITIES:

        df[column] = pd.to_numeric(
            df[column],
            errors="raise",
        )

        if df[column].notna().sum() == 0:
            raise ValueError(
                f"No observations for maturity {column}."
            )

    expected_years = set(
        range(start.year, end.year + 1)
    )

    actual_years = set(df["date"].dt.year)

    if expected_years != actual_years:
        raise ValueError(
            "One or more historical years are missing."
        )

    df = df.sort_values("date").reset_index(drop=True)

    print(f"  Daily observations: {len(df):,}")
    print(
        f"  Date range: "
        f"{df['date'].min().date()} to "
        f"{df['date'].max().date()}"
    )

    print("\n  Observations by core maturity:")
    print(df[CORE_MATURITIES].notna().sum().to_string())

    return df


def download_treasury_yields():
    """
    Download official daily par yield curves.

    One XML request per year, with local caching.
    The combined dataset is restricted to a fixed cutoff.
    """

    if TREASURY_YIELDS_FILE.exists():

        print("Reusing existing Treasury yield snapshot.")

        df = pd.read_csv(TREASURY_YIELDS_FILE)

        return validate_treasury_yields(df)

    XML_DIR.mkdir(parents=True, exist_ok=True)

    start_year = pd.Timestamp(
        YIELD_CURVE_START_DATE
    ).year

    end_year = pd.Timestamp(
        YIELD_CURVE_END_DATE
    ).year

    years = range(start_year, end_year + 1)

    frames = []

    robots_checked = False

    for year in years:

        path = XML_DIR / f"par_yield_{year}.xml"

        if path.exists():

            df = parse_treasury_xml(
                path.read_bytes()
            )

        else:

            url = TREASURY_XML_URL.format(year=year)

            if not robots_checked:

                check_robots(url)

                robots_checked = True

            response = get_response(url)

            df = parse_treasury_xml(
                response.content
            )

            if not pd.to_datetime(
                df["date"]
            ).dt.year.eq(year).all():

                raise ValueError(
                    f"Unexpected dates in XML for {year}."
                )

            temporary = path.with_suffix(".tmp")

            temporary.write_bytes(response.content)

            temporary.replace(path)

            time.sleep(1)

        print(f"  {year}: {len(df):3d} observations")

        frames.append(df)

    curve = pd.concat(
        frames,
        ignore_index=True,
    )

    curve = curve.reindex(
        columns=["date", *XML_FIELDS.values()]
    )

    curve = validate_treasury_yields(curve)

    curve["date"] = curve["date"].dt.strftime(
        "%Y-%m-%d"
    )

    save_csv(curve, TREASURY_YIELDS_FILE)

    print(
        f"\n  Saved: "
        f"{TREASURY_YIELDS_FILE.relative_to(ROOT)}"
    )

    return curve


# ============================================================
# 5. CROSS-DATASET VALIDATION
# ============================================================

def validate_coverage(sample, files, auctions, yields):
    """
    Check date coverage, auction matching and date pairs.

    Trading-day discrepancies are reported without changing
    the frozen sampling design.
    """

    market_dates = pd.DatetimeIndex(
        pd.to_datetime(yields["date"])
    ).sort_values()

    sample_dates = pd.DatetimeIndex(
        sample["date"].unique()
    )

    missing_market_dates = sample_dates.difference(
        market_dates
    )

    if len(missing_market_dates):

        raise ValueError(
            "Sample dates missing from Treasury yield data: "
            f"{missing_market_dates.tolist()}"
        )

    auction_cusips = set(
        auctions["cusip"].astype(str).str.strip()
    )

    observed_cusips = set()

    for path in files.values():

        df = read_fedinvest(path)

        observed_cusips.update(df["cusip"])

    matched = observed_cusips & auction_cusips

    unmatched = observed_cusips - auction_cusips

    pairs = sample.pivot(
        index="pair_id",
        columns="role",
        values="date",
    )

    discrepancies = []

    for pair_id, row in pairs.iterrows():

        later_dates = market_dates[
            market_dates > row["t"]
        ]

        if len(later_dates) == 0:
            discrepancies.append(pair_id)
            continue

        if later_dates[0] != row["t+1"]:
            discrepancies.append(pair_id)

    print("\nCross-dataset coverage:")
    print(
        f"  Sample dates covered: "
        f"{len(sample_dates)}/{len(sample_dates)}"
    )

    print(
        f"  Raw FedInvest CUSIPs: "
        f"{len(observed_cusips):,}"
    )

    print(
        f"  Raw CUSIPs found in auction history: "
        f"{len(matched):,}"
    )

    print(
        f"  Unmatched raw CUSIPs: "
        f"{len(unmatched):,}"
    )

    print(
        f"  Date pairs matching the next published "
        f"yield date: {len(pairs) - len(discrepancies)}"
        f"/{len(pairs)}"
    )

    if discrepancies:

        print(
            "  WARNING: Review these date pairs: "
            + ", ".join(discrepancies)
        )

    return {
        "sample_dates_covered": len(sample_dates),
        "raw_fedinvest_cusips": len(observed_cusips),
        "matched_cusips": len(matched),
        "unmatched_cusips": len(unmatched),
        "date_pair_discrepancies": discrepancies,
    }
