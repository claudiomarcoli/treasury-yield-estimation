
"""
Tests for regression models and curve estimators.

AI assistance: OpenAI ChatGPT.
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

from sklearn.base import clone

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0,
    str(ROOT / "code"),
)

from utils.curves import (
    factor_loadings,
    ns_design_matrix,
    nss_design_matrix,
    ParametricCurve,
)

from utils.models import (
    MODEL_SPECS,
    make_model,
    get_features,
    predict_model,
)

from utils.validation import (
    rmse,
    tune_outer_partition,
)


def test_factor_limits():

    slope, curvature = factor_loadings(
        [0.0],
        tau=2.0,
    )

    assert slope[0] == pytest.approx(1.0)

    assert curvature[0] == pytest.approx(0.0)


def test_ns_exact_recovery():

    X = np.linspace(
        0.25, 30, 100
    ).reshape(-1, 1)

    beta = np.array([
        300.0, -200.0, 100.0
    ])

    y = ns_design_matrix(
        X[:, 0],
        tau1=2.0,
    ) @ beta

    model = ParametricCurve(
        family="NS",
        tau1=2.0,
    )

    model.fit(X, y)

    assert np.allclose(
        model.coef_,
        beta,
        atol=1e-8,
    )

    assert rmse(
        y,
        model.predict(X),
    ) < 1e-8


def test_nss_exact_recovery():

    X = np.linspace(
        0.25, 30, 100
    ).reshape(-1, 1)

    beta = np.array([
        300.0, -200.0, 100.0, 50.0
    ])

    y = nss_design_matrix(
        X[:, 0],
        tau1=2.0,
        tau2=7.0,
    ) @ beta

    model = ParametricCurve(
        family="NSS",
        tau1=2.0,
        tau2=7.0,
    )

    model.fit(X, y)

    assert np.allclose(
        model.coef_,
        beta,
        atol=1e-8,
    )

    assert rmse(
        y,
        model.predict(X),
    ) < 1e-8


@pytest.mark.parametrize(
    "model_name",
    list(MODEL_SPECS),
)
def test_model_fit_predict(model_name):

    rng = np.random.default_rng(2026)

    maturity = np.linspace(
        0.25, 30, 60
    )

    age = rng.uniform(0, 10, 60)

    coupon = rng.uniform(
        0.0, 0.06, 60
    )

    data = pd.DataFrame({
        "maturity_years": maturity,
        "age_years": age,
        "coupon_rate": coupon,
    })

    y = (
        100
        + 200 * (1 - np.exp(-maturity / 5))
        + rng.normal(0, 1, 60)
    )

    X = data[
        get_features(model_name)
    ].to_numpy()

    model = make_model(model_name)

    model = clone(model)

    model.fit(
        X[:50],
        y[:50],
    )

    predicted, std = predict_model(
        model,
        model_name,
        X[50:],
    )

    assert predicted.shape == (10,)

    assert np.isfinite(predicted).all()

    if model_name.startswith("GP"):

        assert np.isfinite(std).all()

        assert (std > 0).all()

    else:

        assert np.isnan(std).all()


def test_outer_target_is_excluded():

    maturity = np.linspace(
        0.25, 30, 100
    )

    daily = pd.DataFrame({
        "date": pd.Timestamp("2022-06-14"),
        "cusip": [
            f"TEST{i:05d}"
            for i in range(100)
        ],
        "maturity_years": maturity,
        "yield_bps": (
            100
            + 200
            * (1 - np.exp(-maturity / 5))
        ),
        "fold": np.arange(100) % 5,
    })

    candidates = [
        {"tau1": 1.0},
        {"tau1": 2.0},
        {"tau1": 5.0},
    ]

    _, original = tune_outer_partition(
        daily,
        outer_fold=0,
        model_name="NS",
        candidates=candidates,
    )

    modified = daily.copy()

    modified.loc[
        modified["fold"] == 0,
        "yield_bps",
    ] += 10000

    _, changed = tune_outer_partition(
        modified,
        outer_fold=0,
        model_name="NS",
        candidates=candidates,
    )

    assert (
        original["params"]
        == changed["params"]
    )

    assert (
        original["validation_rmse"]
        == pytest.approx(
            changed["validation_rmse"]
        )
    )
