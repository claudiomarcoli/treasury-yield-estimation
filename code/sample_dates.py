
"""
Reproduce and validate the original Treasury sampling design.

This script verifies the frozen sample and the manually downloaded
FedInvest files. It does not overwrite any existing data.

Run from the project root:

    python code/sample_dates.py

Sampling methodology adapted from the original pilot implementation
developed with assistance from Claude (Anthropic).
Refactoring and validation developed with assistance from ChatGPT.
"""

import re

import numpy as np
import pandas as pd

from pandas.tseries.holiday import USFederalHolidayCalendar
from pandas.tseries.offsets import CustomBusinessDay

from config import (
    SEED,
    DAYS_PER_REGIME,
    SAMPLING_WINDOWS,
    SAMPLE_FILE,
    FEDINVEST_DIR,
    EXPECTED_INITIAL_DATES,
    EXPECTED_DATE_PAIRS,
    EXPECTED_SAMPLE_ROWS,
    EXPECTED_UNIQUE_DATES,
)


BUSINESS_DAY = CustomBusinessDay(
    calendar=USFederalHolidayCalendar()
)

SAMPLE_COLUMNS = ["date", "regime", "role", "pair_id"]


def reproduce_sample():
    """Reproduce the original random sampling procedure."""

    rng = np.random.default_rng(SEED)
    rows = []

    for regime, windows in SAMPLING_WINDOWS.items():

        candidates = pd.DatetimeIndex([])

        for start, end in windows:
            candidates = candidates.append(
                pd.date_range(start, end, freq=BUSINESS_DAY)
            )

        chosen = np.sort(
            rng.choice(
                candidates,
                size=DAYS_PER_REGIME,
                replace=False,
            )
        )

        for i, day in enumerate(
            pd.DatetimeIndex(chosen),
            start=1,
        ):
            pair_id = f"{regime}_{i:02d}"

            rows.append({
                "date": day,
                "regime": regime,
                "role": "t",
                "pair_id": pair_id,
            })

            rows.append({
                "date": day + BUSINESS_DAY,
                "regime": regime,
                "role": "t+1",
                "pair_id": pair_id,
            })

    return pd.DataFrame(rows)


def load_sample():
    """Load the authoritative, frozen sampling design."""

    if not SAMPLE_FILE.exists():
        raise FileNotFoundError(
            f"Frozen sampling file not found: {SAMPLE_FILE}"
        )

    sample = pd.read_csv(SAMPLE_FILE)

    if list(sample.columns) != SAMPLE_COLUMNS:
        raise ValueError(
            f"Expected columns: {SAMPLE_COLUMNS}"
        )

    sample["date"] = pd.to_datetime(
        sample["date"],
        format="%Y-%m-%d",
        errors="raise",
    )

    return sample


def validate_sample(sample):
    """Validate the structure of the frozen sampling design."""

    if sample.isna().any().any():
        raise ValueError("Missing values in sampling design.")

    if len(sample) != EXPECTED_SAMPLE_ROWS:
        raise ValueError("Unexpected number of sample rows.")

    if sample["date"].nunique() != EXPECTED_UNIQUE_DATES:
        raise ValueError("Unexpected number of unique dates.")

    if sample["pair_id"].nunique() != EXPECTED_DATE_PAIRS:
        raise ValueError("Unexpected number of date pairs.")

    if set(sample["regime"]) != set(SAMPLING_WINDOWS):
        raise ValueError("Unexpected sampling regime labels.")

    if set(sample["role"]) != {"t", "t+1"}:
        raise ValueError("Invalid date roles.")

    if sample.duplicated(["pair_id", "role"]).any():
        raise ValueError("Duplicate pair and role combination.")

    initial = sample.loc[sample["role"] == "t"]

    if len(initial) != EXPECTED_INITIAL_DATES:
        raise ValueError("Unexpected number of initial dates.")

    if initial["date"].duplicated().any():
        raise ValueError("Duplicate initial sampling dates.")

    counts = initial["regime"].value_counts()

    if not (counts == DAYS_PER_REGIME).all():
        raise ValueError("Unbalanced initial sampling design.")

    for pair_id, group in sample.groupby("pair_id"):

        if len(group) != 2:
            raise ValueError(f"Invalid pair: {pair_id}")

        if set(group["role"]) != {"t", "t+1"}:
            raise ValueError(f"Invalid roles: {pair_id}")

        if group["regime"].nunique() != 1:
            raise ValueError(f"Inconsistent regime: {pair_id}")

        date_t = group.loc[
            group["role"] == "t", "date"
        ].iloc[0]

        date_t1 = group.loc[
            group["role"] == "t+1", "date"
        ].iloc[0]

        if date_t1 <= date_t:
            raise ValueError(f"Invalid date order: {pair_id}")

    print("Sampling design: PASSED")

    print(f"  Sample rows:  {len(sample)}")
    print(f"  Unique dates: {sample['date'].nunique()}")
    print(f"  Date pairs:   {sample['pair_id'].nunique()}")

    print("\nInitial dates by regime:")
    print(counts.to_string())


def compare_with_original(sample):
    """Check whether the original procedure reproduces the sample."""

    original = reproduce_sample()

    sort_columns = ["date", "regime", "role", "pair_id"]

    frozen = (
        sample.sort_values(sort_columns)
        .reset_index(drop=True)
    )

    reproduced = (
        original.sort_values(sort_columns)
        .reset_index(drop=True)
    )

    if frozen.equals(reproduced):
        print("\nOriginal random sample: EXACT MATCH")
        return True

    print("\nWARNING: Sampling reproduction differs.")
    print("The frozen sample has not been modified.")

    differences = frozen.merge(
        reproduced,
        on=SAMPLE_COLUMNS,
        how="outer",
        indicator=True,
    )

    print(
        differences.loc[
            differences["_merge"] != "both"
        ].to_string(index=False)
    )

    return False


def validate_fedinvest_files(sample):
    """Compare required dates with available raw CSV filenames."""

    paths = sorted(FEDINVEST_DIR.rglob("*.csv"))

    available = {}

    for path in paths:

        match = re.fullmatch(
            r"fedinvest_(\d{4}-\d{2}-\d{2})\.csv",
            path.name,
        )

        if match is None:
            raise ValueError(
                f"Unexpected filename: {path.name}"
            )

        date = match.group(1)

        if date in available:
            raise ValueError(
                f"Duplicate FedInvest file for {date}"
            )

        if path.stat().st_size == 0:
            raise ValueError(f"Empty file: {path}")

        available[date] = path

    expected = set(
        sample["date"].dt.strftime("%Y-%m-%d")
    )

    missing = expected - set(available)
    extra = set(available) - expected

    print("\nFedInvest file validation:")
    print(f"  Expected: {len(expected)}")
    print(f"  Found:    {len(available)}")
    print(f"  Missing:  {len(missing)}")
    print(f"  Extra:    {len(extra)}")

    if missing:
        print("\nMissing dates:")
        for date in sorted(missing):
            print(f"  {date}")

    if extra:
        print("\nUnexpected dates:")
        for date in sorted(extra):
            print(f"  {date}")

    if missing or extra:
        raise ValueError(
            "FedInvest files do not match the frozen sample."
        )

    print("\nFedInvest file availability: PASSED")

    return available


def main():

    print("=" * 60)
    print("SAMPLING DESIGN VALIDATION")
    print("=" * 60)

    sample = load_sample()

    validate_sample(sample)
    reproduced = compare_with_original(sample)
    validate_fedinvest_files(sample)

    print("\n" + "=" * 60)

    if reproduced:
        print("ALL SAMPLING CHECKS PASSED")
    else:
        print("FILE CHECKS PASSED; REVIEW SAMPLING DIFFERENCES")

    print("=" * 60)


if __name__ == "__main__":
    main()
