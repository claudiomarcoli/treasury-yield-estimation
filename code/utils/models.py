
"""
Regression model specifications and hyperparameter grids.

All models predict security-level yields in basis points.

Gaussian process scaling is fitted within each training
partition using a scikit-learn pipeline.

AI assistance: OpenAI ChatGPT.
"""

import numpy as np

from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
)

from sklearn.gaussian_process import (
    GaussianProcessRegressor,
)

from sklearn.gaussian_process.kernels import (
    ConstantKernel,
    RBF,
    Matern,
    WhiteKernel,
)

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config import SEED
from utils.curves import ParametricCurve


TARGET = "yield_bps"

FEATURE_SETS = {
    "1D": ["maturity_years"],
    "3D": [
        "maturity_years",
        "age_years",
        "coupon_rate",
    ],
}


MODEL_SPECS = {
    "NS": ("NS", "1D"),
    "NSS": ("NSS", "1D"),
    "GP-1D": ("GP", "1D"),
    "GP-3D": ("GP", "3D"),
    "RF-1D": ("RF", "1D"),
    "RF-3D": ("RF", "3D"),
    "GB-1D": ("GB", "1D"),
    "GB-3D": ("GB", "3D"),
}


def get_features(model_name):
    """Return the explanatory variables for a model."""

    _, feature_set = MODEL_SPECS[model_name]

    return FEATURE_SETS[feature_set].copy()


def make_gp(
    n_features,
    kernel_name="matern32",
):
    """Construct a Gaussian process with scaled inputs."""

    initial_length_scale = np.ones(
        n_features
    )

    length_bounds = (0.01, 100.0)

    if kernel_name == "rbf":

        correlation = RBF(
            length_scale=initial_length_scale,
            length_scale_bounds=length_bounds,
        )

    elif kernel_name == "matern32":

        correlation = Matern(
            length_scale=initial_length_scale,
            length_scale_bounds=length_bounds,
            nu=1.5,
        )

    elif kernel_name == "matern52":

        correlation = Matern(
            length_scale=initial_length_scale,
            length_scale_bounds=length_bounds,
            nu=2.5,
        )

    else:

        raise ValueError(
            f"Unknown GP kernel: {kernel_name}"
        )

    kernel = (
        ConstantKernel(
            constant_value=1.0,
            constant_value_bounds=(1e-3, 1e3),
        )
        * correlation
        + WhiteKernel(
            noise_level=0.01,
            noise_level_bounds=(1e-7, 1.0),
        )
    )

    gp = GaussianProcessRegressor(
        kernel=kernel,
        alpha=1e-8,
        normalize_y=True,
        n_restarts_optimizer=1,
        random_state=SEED,
    )

    return Pipeline([
        ("scaler", StandardScaler()),
        ("gp", gp),
    ])


def make_model(model_name, params=None):
    """Build a fresh, unfitted regression estimator."""

    params = dict(params or {})

    family, _ = MODEL_SPECS[model_name]

    if family in {"NS", "NSS"}:

        return ParametricCurve(
            family=family,
            **params,
        )

    if family == "GP":

        return make_gp(
            n_features=len(
                get_features(model_name)
            ),
            **params,
        )

    if family == "RF":

        defaults = {
            "n_estimators": 100,
            "max_depth": None,
            "min_samples_leaf": 2,
            "max_features": 1.0,
            "random_state": SEED,
            "n_jobs": 1,
        }

        defaults.update(params)

        return RandomForestRegressor(
            **defaults
        )

    if family == "GB":

        defaults = {
            "n_estimators": 100,
            "learning_rate": 0.05,
            "max_depth": 2,
            "min_samples_leaf": 3,
            "loss": "squared_error",
            "random_state": SEED,
        }

        defaults.update(params)

        return GradientBoostingRegressor(
            **defaults
        )

    raise ValueError(
        f"Unknown model family: {family}"
    )


def predict_model(
    estimator,
    model_name,
    X,
):
    """
    Return predictive means and standard deviations.

    Predictive standard deviations are available for
    Gaussian processes only.
    """

    family, _ = MODEL_SPECS[model_name]

    if family == "GP":

        X_scaled = (
            estimator
            .named_steps["scaler"]
            .transform(X)
        )

        mean, std = (
            estimator
            .named_steps["gp"]
            .predict(
                X_scaled,
                return_std=True,
            )
        )

        return mean, std

    mean = estimator.predict(X)

    std = np.full(
        len(mean),
        np.nan,
    )

    return mean, std


def candidate_parameters(model_name):
    """
    Return a modest, predefined hyperparameter search.

    Continuous GP kernel parameters are optimized
    through marginal likelihood within each fit.
    """

    family, _ = MODEL_SPECS[model_name]

    if family == "NS":

        return [
            {"tau1": tau}
            for tau in [
                0.25, 0.5, 1.0, 2.0,
                3.0, 5.0, 7.5, 10.0,
                15.0,
            ]
        ]

    if family == "NSS":

        tau_values = [
            0.25, 0.5, 1.0, 2.0,
            3.0, 5.0, 7.5, 10.0,
            15.0,
        ]

        return [
            {
                "tau1": tau1,
                "tau2": tau2,
            }
            for tau1 in tau_values
            for tau2 in tau_values
            if tau1 != tau2
            and max(tau1, tau2)
            / min(tau1, tau2) >= 1.5
        ]

    if family == "GP":

        return [
            {"kernel_name": name}
            for name in [
                "rbf",
                "matern32",
                "matern52",
            ]
        ]

    if family == "RF":

        return [
            {
                "max_depth": depth,
                "min_samples_leaf": leaf,
            }
            for depth in [5, 10, None]
            for leaf in [1, 3, 5]
        ]

    if family == "GB":

        return [
            {
                "max_depth": depth,
                "learning_rate": rate,
                "n_estimators": trees,
            }
            for depth in [1, 2, 3]
            for rate, trees in [
                (0.05, 100),
                (0.05, 200),
                (0.10, 100),
            ]
        ]

    raise ValueError(
        f"Unknown model family: {family}"
    )
