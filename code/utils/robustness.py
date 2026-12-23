"""
Robustness checks for the main result (notebook 10).

AI assistance: Claude (Anthropic).
"""

import json
import warnings

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

from config import N_FOLDS
from utils.curves import ParametricCurve
from utils.models import make_model, predict_model
from utils.prediction import predict_hidden
from utils.validation import get_xy, tune_outer_partition

# A wider range of bends for NSS: from about one month to 30 years.
TAUS_WIDE = [0.1, 0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.5, 10.0, 15.0, 20.0, 30.0]
NSS_WIDE = [
    {"tau1": tau1, "tau2": tau2}
    for tau1 in TAUS_WIDE for tau2 in TAUS_WIDE
    if tau1 != tau2 and max(tau1, tau2) / min(tau1, tau2) >= 1.5
]

# Deeper trees for the 3D gradient boosting, which often chose the deepest trees allowed (3).
GB_WIDE = [
    {"max_depth": depth, "learning_rate": rate, "n_estimators": trees}
    for depth in (3, 4, 5) for rate, trees in ((0.05, 200), (0.10, 100))
]


def fit_nss(X, y):
    """Fit NSS with the two bends that best fit the training bonds."""

    best, best_error = None, np.inf
    for params in NSS_WIDE:
        curve = ParametricCurve("NSS", **params).fit(X, y)
        error = np.mean((y - curve.predict(X)) ** 2)
        if error < best_error:
            best, best_error = curve, error
    return best


def predict(train, test, model_name, params):
    """Train a model on some bonds and predict others. NSS (params None) chooses its own bends."""

    X_train, y_train = get_xy(train, model_name)
    X_test, y_test = get_xy(test, model_name)

    if params is None:
        model = fit_nss(X_train, y_train)
    else:
        model = make_model(model_name, params)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            model.fit(X_train, y_train)

    predicted, std = predict_model(model, model_name, X_test)
    return pd.DataFrame({
        "date": test["date"].to_numpy(),
        "sampling_regime": test["sampling_regime"].to_numpy(),
        "model": model_name,
        "residual_bps": y_test - predicted,
        "predictive_std_bps": std,
    })


def few_bonds(day, settings):
    """
    The reverse of the main test: train on ONE group (about 20% of the bonds)
    and predict the other four. Every bond is predicted four times.
    """

    with threadpool_limits(limits=1):
        return pd.concat([
            predict(day[day["fold"] == group], day[day["fold"] != group], name, params)
            for group in range(N_FOLDS) for name, params in settings.items()
        ])


def hidden_section(day, settings, low, high):
    """Hide every bond with between `low` and `high` years to maturity, and predict them from the others."""

    hidden = day["maturity_years"].between(low, high)
    with threadpool_limits(limits=1):
        result = pd.concat([predict(day[~hidden], day[hidden], name, params) for name, params in settings.items()])
    return result.assign(section=f"{low:g}–{high:g} years")


def wider_search(day, group, model_name, candidates):
    """Choose the settings among a wider range, exactly as in notebook 05, then predict the hidden group."""

    day = day.sort_values("cusip").reset_index(drop=True)
    with threadpool_limits(limits=1):
        _, best = tune_outer_partition(day, group, model_name, candidates)
        return predict_hidden(day, group, model_name, json.loads(best["params"]))


def daily_rmse(results, columns=("model",)):
    """Average over days of the daily RMSE, in bp."""

    columns = list(columns)
    daily = results.groupby([*columns, "date"])["residual_bps"].apply(lambda r: np.sqrt(np.mean(r**2)))
    return daily.groupby(columns).mean()


def coverage_95(results):
    """Share of the actual yields inside the Gaussian process's 95% interval."""

    gp = results.dropna(subset=["predictive_std_bps"])
    inside = gp["residual_bps"].abs() <= norm.ppf(0.975) * gp["predictive_std_bps"]
    return inside.groupby(gp["model"]).mean()
