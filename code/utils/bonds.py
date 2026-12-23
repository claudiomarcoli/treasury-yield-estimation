
"""
Financial calculations for nominal US Treasury securities.

Includes:
    - Settlement date approximation
    - Coupon payment schedules
    - Accrued interest
    - Treasury bill yields
    - Fixed-rate bond clean prices
    - Yield-to-maturity inversion

Conventions:
    Prices per 100 face value.
    Coupon rates and yields in decimal form.
    Semiannual compounding.
    Regular semiannual coupon schedules.

Reference:
    31 CFR Part 356, Appendix B.

AI assistance: OpenAI ChatGPT.
"""

from calendar import monthrange

import numpy as np
import pandas as pd

from scipy.optimize import brentq


FACE_VALUE = 100.0
DAYS_PER_YEAR = 365.25


# ============================================================
# 1. SETTLEMENT AND MATURITY
# ============================================================

def settlement_date(trade_date, market_calendar):
    """
    Approximate T+1 settlement using the next date
    with an official Treasury yield observation.

    This calendar is a proxy for the settlement calendar.
    """

    trade_date = pd.Timestamp(trade_date).normalize()

    calendar = (
        pd.DatetimeIndex(market_calendar)
        .normalize()
        .unique()
        .sort_values()
    )

    position = calendar.searchsorted(
        trade_date,
        side="right",
    )

    if position >= len(calendar):
        raise ValueError(
            f"No settlement date available after {trade_date}."
        )

    return calendar[position]


def remaining_maturity(settlement, maturity):
    """Remaining maturity in calendar days and years."""

    settlement = pd.Timestamp(settlement)
    maturity = pd.Timestamp(maturity)

    days = (maturity - settlement).days

    if days <= 0:
        raise ValueError(
            "Maturity must follow settlement."
        )

    return days, days / DAYS_PER_YEAR


# ============================================================
# 2. COUPON SCHEDULE
# ============================================================

def coupon_date(maturity, periods_back):
    """
    Calculate a semiannual coupon date from maturity.

    Preserves the maturity-day anchor, including the
    end-of-month convention.
    """

    maturity = pd.Timestamp(maturity)

    shifted = maturity - pd.DateOffset(
        months=6 * periods_back
    )

    last_day = monthrange(
        shifted.year,
        shifted.month,
    )[1]

    if maturity.is_month_end:
        day = last_day
    else:
        day = min(maturity.day, last_day)

    return shifted.replace(day=day)


def coupon_schedule(settlement, maturity):
    """
    Return the preceding coupon date and all scheduled
    coupon dates strictly after settlement.
    """

    settlement = pd.Timestamp(settlement)
    maturity = pd.Timestamp(maturity)

    if settlement >= maturity:
        raise ValueError(
            "Settlement must precede maturity."
        )

    future = []
    periods_back = 0

    while True:

        payment = coupon_date(
            maturity,
            periods_back,
        )

        if payment <= settlement:
            previous = payment
            break

        future.append(payment)

        periods_back += 1

    future = sorted(future)

    return previous, future


def coupon_period(settlement, maturity):
    """
    Return accrued and remaining fractions of a regular
    semiannual coupon period.
    """

    settlement = pd.Timestamp(settlement)

    previous, future = coupon_schedule(
        settlement,
        maturity,
    )

    next_payment = future[0]

    period_days = (next_payment - previous).days
    elapsed_days = (settlement - previous).days
    remaining_days = (next_payment - settlement).days

    accrued_fraction = elapsed_days / period_days
    remaining_fraction = remaining_days / period_days

    return accrued_fraction, remaining_fraction, len(future)


# ============================================================
# 3. ACCRUED INTEREST
# ============================================================

def accrued_interest(
    coupon_rate,
    settlement,
    maturity,
    face=FACE_VALUE,
):
    """Accrued interest under a regular coupon schedule."""

    if coupon_rate < 0:
        raise ValueError("Negative coupon rate.")

    accrued_fraction, _, _ = coupon_period(
        settlement,
        maturity,
    )

    coupon_payment = face * coupon_rate / 2

    return coupon_payment * accrued_fraction


# ============================================================
# 4. TREASURY BILL YIELDS
# ============================================================

def bill_yield(
    price,
    settlement,
    maturity,
    face=FACE_VALUE,
):
    """
    Annualized zero-coupon yield with semiannual
    compounding.

    This is a common-compounding analytical convention,
    not the Treasury bank-discount quotation.
    """

    if not np.isfinite(price) or price <= 0:
        raise ValueError("Invalid bill price.")

    _, years = remaining_maturity(
        settlement,
        maturity,
    )

    return 2 * np.expm1(
        np.log(face / price) / (2 * years)
    )


# ============================================================
# 5. FIXED-RATE BOND PRICING
# ============================================================

def bond_clean_price(
    ytm,
    coupon_rate,
    settlement,
    maturity,
    face=FACE_VALUE,
):
    """
    Calculate the clean price of a regular fixed-rate
    bond given its annualized yield to maturity.
    """

    if ytm <= -2:
        raise ValueError("Yield outside admissible range.")

    if coupon_rate < 0:
        raise ValueError("Negative coupon rate.")

    accrued_fraction, remaining_fraction, n = coupon_period(
        settlement,
        maturity,
    )

    coupon_payment = face * coupon_rate / 2

    times = (
        remaining_fraction
        + np.arange(n, dtype=float)
    )

    cashflows = np.full(
        n,
        coupon_payment,
        dtype=float,
    )

    cashflows[-1] += face

    discount_factors = np.power(
        1 + ytm / 2,
        -times,
    )

    dirty_price = np.sum(
        cashflows * discount_factors
    )

    accrued = coupon_payment * accrued_fraction

    return float(dirty_price - accrued)


# ============================================================
# 6. YIELD TO MATURITY
# ============================================================

def bond_yield(
    price,
    coupon_rate,
    settlement,
    maturity,
    face=FACE_VALUE,
):
    """
    Invert the clean-price equation using Brent's method.

    Supports both positive and negative yields.
    """

    if not np.isfinite(price) or price <= 0:
        raise ValueError("Invalid bond price.")

    if not np.isfinite(coupon_rate) or coupon_rate < 0:
        raise ValueError("Invalid coupon rate.")

    # Precompute cash flows to avoid rebuilding the
    # coupon schedule at every root-finding iteration.

    accrued_fraction, remaining_fraction, n = coupon_period(
        settlement,
        maturity,
    )

    coupon_payment = face * coupon_rate / 2

    times = (
        remaining_fraction
        + np.arange(n, dtype=float)
    )

    cashflows = np.full(
        n,
        coupon_payment,
        dtype=float,
    )

    cashflows[-1] += face

    dirty_price = (
        price
        + coupon_payment * accrued_fraction
    )

    def pricing_error(ytm):

        model_price = np.sum(
            cashflows
            * np.power(1 + ytm / 2, -times)
        )

        return model_price - dirty_price

    return brentq(
        pricing_error,
        -0.5,
        2.0,
        xtol=1e-12,
        maxiter=200,
    )


def calculate_yield(
    security_type,
    price,
    coupon_rate,
    settlement,
    maturity,
):
    """Dispatch to the appropriate yield calculation."""

    if security_type == "Bill":

        return bill_yield(
            price,
            settlement,
            maturity,
        )

    if security_type in {"Note", "Bond"}:

        return bond_yield(
            price,
            coupon_rate,
            settlement,
            maturity,
        )

    raise ValueError(
        f"Unsupported security type: {security_type}"
    )
