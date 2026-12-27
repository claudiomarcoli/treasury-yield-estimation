"""
Predict the hidden bonds with the settings chosen in notebook 05.

AI assistance: first version by OpenAI ChatGPT, simplified with Claude (Anthropic).
"""

import json
import warnings

import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

from config import N_FOLDS
from utils.models import make_model, predict_model
from utils.validation import get_xy

KEEP = ["date", "cusip", "fold", "sampling_regime", "is_initial_date", "maturity_bucket"]


def predict_hidden(day, hidden_group, model_name, params):
    """Train one model on the four visible groups of a day and predict the hidden group."""

    visible = day[day["fold"] != hidden_group].sort_values("cusip")
    hidden = day[day["fold"] == hidden_group].sort_values("cusip")
    assert set(visible["cusip"]).isdisjoint(hidden["cusip"])

    X_visible, y_visible = get_xy(visible, model_name)
    X_hidden, y_hidden = get_xy(hidden, model_name)

    model = make_model(model_name, params)
    with warnings.catch_warnings():
        # Gaussian processes warn when a length scale reaches its upper limit.
        # This happens for age and coupon: their effect is then very smooth, close to linear.
        warnings.simplefilter("ignore", ConvergenceWarning)
        model.fit(X_visible, y_visible)
    predicted, std = predict_model(model, model_name, X_hidden)

    return hidden[KEEP].assign(
        model=model_name,
        actual_yield_bps=y_hidden,
        predicted_yield_bps=predicted,
        predictive_std_bps=std,  # Gaussian processes only, empty for the other models
        residual_bps=y_hidden - predicted,
    )


def predict_all(data, choices):
    """Predict every bond with every model, one day and hidden group at a time."""

    settings = choices.set_index(["date", "outer_fold", "model"])["params"]
    results = []

    # One processor thread at a time, as in notebook 05, so the results can be repeated exactly.
    with threadpool_limits(limits=1):
        for date, day in data.groupby("date"):
            for group in range(N_FOLDS):
                for model_name in choices["model"].unique():
                    params = json.loads(settings[(date, group, model_name)])
                    results.append(predict_hidden(day, group, model_name, params))

    return pd.concat(results, ignore_index=True).sort_values(["date", "cusip", "model"]).reset_index(drop=True)
