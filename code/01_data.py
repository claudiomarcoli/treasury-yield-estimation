
"""
Stage 01 — Data acquisition.

Run from the project root:

    python code/01_data.py

This script:
    1. Validates the frozen sampling design.
    2. Inspects the manually downloaded FedInvest files.
    3. Acquires Treasury auction history.
    4. Acquires historical Treasury yield curves.
    5. Checks cross-dataset coverage.
    6. Saves a data acquisition report.

No financial cleaning or model fitting is performed.

AI assistance: OpenAI ChatGPT.
Original acquisition methodology adapted from pilot scripts
developed with assistance from Claude (Anthropic).
"""

import json

from datetime import datetime, timezone

from config import (
    RAW_DIR,
    RESULTS_DIR,
    AUCTIONS_FILE,
    TREASURY_YIELDS_FILE,
)

from sample_dates import (
    load_sample,
    validate_sample,
    compare_with_original,
    validate_fedinvest_files,
)

from utils.data import (
    validate_fedinvest_content,
    download_auctions,
    download_treasury_yields,
    validate_coverage,
    save_csv,
    file_hash,
)


def section(number, title):
    """Print a consistent stage heading."""

    print("\n" + "=" * 65)
    print(f"{number}. {title}")
    print("=" * 65)


def main():

    RAW_DIR.mkdir(parents=True, exist_ok=True)

    report_dir = RESULTS_DIR / "data"

    report_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # 1. Sampling design
    # --------------------------------------------------------

    section("1", "SAMPLING DESIGN")

    sample = load_sample()

    validate_sample(sample)

    reproduced = compare_with_original(sample)

    if not reproduced:
        raise ValueError(
            "The frozen sample differs from the "
            "original sampling procedure."
        )

    # --------------------------------------------------------
    # 2. FedInvest
    # --------------------------------------------------------

    section("2", "FEDINVEST HISTORICAL PRICES")

    files = validate_fedinvest_files(sample)

    inventory = validate_fedinvest_content(files)

    save_csv(
        inventory,
        report_dir / "fedinvest_inventory.csv",
    )

    # --------------------------------------------------------
    # 3. Auction history
    # --------------------------------------------------------

    section("3", "TREASURY AUCTION HISTORY")

    auctions = download_auctions()

    # --------------------------------------------------------
    # 4. Historical yield curves
    # --------------------------------------------------------

    section("4", "OFFICIAL TREASURY YIELD CURVES")

    yields = download_treasury_yields()

    # --------------------------------------------------------
    # 5. Coverage
    # --------------------------------------------------------

    section("5", "CROSS-DATASET VALIDATION")

    coverage = validate_coverage(
        sample,
        files,
        auctions,
        yields,
    )

    # --------------------------------------------------------
    # 6. Acquisition report
    # --------------------------------------------------------

    section("6", "DATA ACQUISITION REPORT")

    report = {
        "validated_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),

        "sampling": {
            "original_sample_reproduced": reproduced,
            "date_roles": len(sample),
            "unique_dates": sample["date"].nunique(),
            "date_pairs": sample["pair_id"].nunique(),
        },

        "fedinvest": {
            "files": len(files),
            "raw_rows": int(inventory["rows"].sum()),
        },

        "auctions": {
            "rows": len(auctions),
            "unique_cusips": auctions["cusip"].nunique(),
            "sha256": file_hash(AUCTIONS_FILE),
        },

        "treasury_yields": {
            "rows": len(yields),
            "sha256": file_hash(TREASURY_YIELDS_FILE),
        },

        "coverage": coverage,
    }

    report_path = (
        report_dir / "acquisition_report.json"
    )

    report_path.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8",
    )

    print(f"FedInvest:       {len(files):,} files")
    print(f"Auction history: {len(auctions):,} records")
    print(f"Treasury yields: {len(yields):,} daily curves")

    print("\nReports saved in results/data/")

    print("\n" + "=" * 65)

    if coverage["date_pair_discrepancies"]:

        print(
            "ACQUISITION COMPLETE — "
            "DATE PAIRS REQUIRE REVIEW"
        )

    else:

        print("STAGE 01 COMPLETE")

    print("=" * 65)


if __name__ == "__main__":
    main()
