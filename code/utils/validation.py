
"""
Nested cross-sectional validation utilities.

Hyperparameter selection uses only the outer training
partition. The outer test observations remain excluded.

AI assistance: OpenAI ChatGPT.
"""

import json
import time
import warnings

import numpy as np
import pandas as pd

from sklearn.exceptions import ConvergenceWarning

from utils.models import (
    TARGET,
    get_features,
    make_model,
    candidate_parameters,
)


def rmse(y_true, y_pred):
    """Root mean squared error in target units."""

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    return float(
        np.sqrt(
            np.mean(
                (y_true - y_pred) ** 2
            )
        )
    )


def get_xy(data, model_name):
    """Extract the approved model inputs and target."""

    features = get_features(model_name)

    X = data[features].to_numpy(
        dtype=float
    )

    y = data[TARGET].to_numpy(
        dtype=float
    )

    if not np.isfinite(X).all():
        raise ValueError("Invalid model features.")

    if not np.isfinite(y).all():
        raise ValueError("Invalid model target.")

    return X, y


def fit_with_diagnostics(
    estimator,
    X,
    y,
):
    """Fit a model and record convergence warnings."""

    with warnings.catch_warnings(
        record=True
    ) as captured:

        warnings.simplefilter(
            "always",
            ConvergenceWarning,
        )

        estimator.fit(X, y)

    convergence_warnings = [
        str(w.message)
        for w in captured
        if issubclass(
            w.category,
            ConvergenceWarning,
        )
    ]

    other_warnings = [
        str(w.message)
        for w in captured
        if not issubclass(
            w.category,
            ConvergenceWarning,
        )
    ]

    return {
        "convergence_warnings": len(
            convergence_warnings
        ),
        "warning_messages": (
            convergence_warnings
            + other_warnings
        ),
    }


def tune_outer_partition(
    daily,
    outer_fold,
    model_name,
    candidates=None,
):
    """
    Select hyperparameters for one date, model and
    outer validation fold.

    Returns candidate-level diagnostics and the
    selected hyperparameters.
    """

    start = time.perf_counter()

    outer_train = daily.loc[
        daily["fold"] != outer_fold
    ].copy()

    outer_test_ids = set(
        daily.loc[
            daily["fold"] == outer_fold,
            "cusip",
        ]
    )

    assert set(
        outer_train["cusip"]
    ).isdisjoint(outer_test_ids)

    if candidates is None:

        candidates = candidate_parameters(
            model_name
        )

    inner_folds = sorted(
        outer_train["fold"].unique()
    )

    records = []

    for candidate_id, params in enumerate(
        candidates
    ):

        candidate_start = time.perf_counter()

        squared_error = 0.0
        absolute_error = 0.0
        n_validation = 0

        warning_count = 0
        warning_messages = []

        failure = None

        for inner_fold in inner_folds:

            train = outer_train.loc[
                outer_train["fold"] != inner_fold
            ]

            val = outer_train.loc[
                outer_train["fold"] == inner_fold
            ]

            assert set(
                train["cusip"]
            ).isdisjoint(
                set(val["cusip"])
            )

            X_train, y_train = get_xy(
                train,
                model_name,
            )

            X_val, y_val = get_xy(
                val,
                model_name,
            )

            try:

                estimator = make_model(
                    model_name,
                    params,
                )

                diagnostics = fit_with_diagnostics(
                    estimator,
                    X_train,
                    y_train,
                )

                predicted = estimator.predict(
                    X_val
                )

                if not np.isfinite(
                    predicted
                ).all():

                    raise ValueError(
                        "Non-finite predictions."
                    )

                error = y_val - predicted

                squared_error += np.sum(
                    error ** 2
                )

                absolute_error += np.sum(
                    np.abs(error)
                )

                n_validation += len(y_val)

                warning_count += diagnostics[
                    "convergence_warnings"
                ]

                warning_messages.extend(
                    diagnostics["warning_messages"]
                )

            except (
                ValueError,
                RuntimeError,
                FloatingPointError,
                np.linalg.LinAlgError,
            ) as error:

                failure = str(error)

                break

        if failure is None:

            assert n_validation == len(
                outer_train
            )

            validation_rmse = np.sqrt(
                squared_error
                / n_validation
            )

            validation_mae = (
                absolute_error
                / n_validation
            )

        else:

            validation_rmse = np.nan
            validation_mae = np.nan

        records.append({
            "date": daily["date"].iloc[0],
            "outer_fold": outer_fold,
            "model": model_name,
            "candidate_id": candidate_id,
            "params": json.dumps(
                params,
                sort_keys=True,
            ),
            "validation_rmse": validation_rmse,
            "validation_mae": validation_mae,
            "n_validation": n_validation,
            "convergence_warnings": warning_count,
            "warning_messages": json.dumps(
                sorted(set(warning_messages))
            ),
            "failure": failure,
            "runtime_seconds": (
                time.perf_counter()
                - candidate_start
            ),
        })

    results = pd.DataFrame(records)

    valid = results.loc[
        results["failure"].isna()
        & results["validation_rmse"].notna()
    ]

    if valid.empty:

        raise RuntimeError(
            f"All tuning candidates failed: "
            f"{model_name}, fold {outer_fold}."
        )

    best_index = valid[
        "validation_rmse"
    ].idxmin()

    results["selected"] = (
        results.index == best_index
    )

    best = results.loc[
        best_index
    ].to_dict()

    best["total_tuning_seconds"] = (
        time.perf_counter() - start
    )

    return results, best
