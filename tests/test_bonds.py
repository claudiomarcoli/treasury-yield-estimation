
"""
Unit tests for Treasury bond mathematics.

Run from the project root:

    python -m pytest tests/test_bonds.py -v

AI assistance: OpenAI ChatGPT.
"""

from pathlib import Path
import sys

import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0,
    str(ROOT / "code"),
)

from utils.bonds import (
    settlement_date,
    remaining_maturity,
    coupon_date,
    coupon_schedule,
    accrued_interest,
    bill_yield,
    bond_clean_price,
    bond_yield,
    calculate_yield,
)


# ============================================================
# 1. CALENDAR TESTS
# ============================================================

def test_settlement_after_weekend():

    calendar = pd.to_datetime([
        "2022-06-10",
        "2022-06-13",
        "2022-06-14",
    ])

    result = settlement_date(
        "2022-06-10",
        calendar,
    )

    assert result == pd.Timestamp("2022-06-13")


def test_remaining_maturity():

    days, years = remaining_maturity(
        "2023-01-01",
        "2024-01-01",
    )

    assert days == 365
    assert years == pytest.approx(365 / 365.25)


def test_end_of_month_coupon():

    assert coupon_date(
        "2024-08-31", 1
    ) == pd.Timestamp("2024-02-29")

    assert coupon_date(
        "2024-08-31", 2
    ) == pd.Timestamp("2023-08-31")


def test_coupon_schedule():

    previous, future = coupon_schedule(
        "2023-03-15",
        "2024-02-15",
    )

    assert previous == pd.Timestamp("2023-02-15")

    assert future == [
        pd.Timestamp("2023-08-15"),
        pd.Timestamp("2024-02-15"),
    ]


# ============================================================
# 2. BILL TESTS
# ============================================================

def test_bill_at_par():

    result = bill_yield(
        100,
        "2023-01-01",
        "2023-07-01",
    )

    assert result == pytest.approx(0.0)


def test_bill_below_par():

    result = bill_yield(
        98,
        "2023-01-01",
        "2023-07-01",
    )

    assert result > 0


def test_bill_above_par():

    result = bill_yield(
        100.1,
        "2023-01-01",
        "2023-07-01",
    )

    assert result < 0


# ============================================================
# 3. ACCRUED INTEREST TESTS
# ============================================================

def test_zero_accrued_on_coupon_date():

    result = accrued_interest(
        0.04,
        "2023-02-15",
        "2030-02-15",
    )

    assert result == pytest.approx(0.0)


def test_accrued_interest_inside_period():

    result = accrued_interest(
        0.04,
        "2023-05-15",
        "2030-02-15",
    )

    expected = 2 * 89 / 181

    assert result == pytest.approx(expected)


# ============================================================
# 4. BOND PRICE TESTS
# ============================================================

def test_par_bond():

    result = bond_clean_price(
        0.04,
        0.04,
        "2023-02-15",
        "2033-02-15",
    )

    assert result == pytest.approx(100.0)


def test_premium_bond():

    result = bond_clean_price(
        0.03,
        0.05,
        "2023-02-15",
        "2033-02-15",
    )

    assert result > 100


def test_discount_bond():

    result = bond_clean_price(
        0.05,
        0.03,
        "2023-02-15",
        "2033-02-15",
    )

    assert result < 100


def test_one_period_bond():

    result = bond_clean_price(
        0.06,
        0.04,
        "2023-02-15",
        "2023-08-15",
    )

    expected = 102 / 1.03

    assert result == pytest.approx(expected)


# ============================================================
# 5. PRICE-YIELD INVERSION
# ============================================================

@pytest.mark.parametrize(
    "true_yield",
    [-0.005, 0.0, 0.01, 0.035, 0.07],
)
def test_yield_inversion(true_yield):

    coupon = 0.04
    settlement = "2023-03-17"
    maturity = "2033-02-15"

    price = bond_clean_price(
        true_yield,
        coupon,
        settlement,
        maturity,
    )

    estimated = bond_yield(
        price,
        coupon,
        settlement,
        maturity,
    )

    assert estimated == pytest.approx(
        true_yield,
        abs=1e-10,
    )


def test_par_bond_yield():

    result = bond_yield(
        100,
        0.04,
        "2023-02-15",
        "2033-02-15",
    )

    assert result == pytest.approx(0.04)


# ============================================================
# 6. INVALID INPUTS
# ============================================================

def test_invalid_price():

    with pytest.raises(ValueError):

        bill_yield(
            0,
            "2023-01-01",
            "2023-07-01",
        )


def test_invalid_maturity():

    with pytest.raises(ValueError):

        remaining_maturity(
            "2023-01-01",
            "2022-01-01",
        )


def test_unsupported_security():

    with pytest.raises(ValueError):

        calculate_yield(
            "TIPS",
            100,
            0.01,
            "2023-01-01",
            "2033-01-01",
        )
