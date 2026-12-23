
"""
Parametric Treasury yield curve benchmarks.

Nelson-Siegel (1987) and Svensson (1994).

Conditional on the decay parameters, beta coefficients
are estimated by ordinary least squares.

The functional forms are applied to security-level
yields to maturity, expressed in basis points.

AI assistance: OpenAI ChatGPT.
"""

import numpy as np

from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils.validation import (
    check_X_y,
    check_array,
    check_is_fitted,
)


def factor_loadings(maturity, tau):
    """Calculate slope and curvature factor loadings."""

    maturity = np.asarray(
        maturity,
        dtype=float,
    )

    if tau <= 0:
        raise ValueError("Tau must be positive.")

    if np.any(maturity < 0):
        raise ValueError("Negative maturity.")

    x = maturity / tau

    slope = np.divide(
        -np.expm1(-x),
        x,
        out=np.ones_like(x),
        where=x != 0,
    )

    curvature = slope - np.exp(-x)

    return slope, curvature


def ns_design_matrix(maturity, tau1):
    """Nelson-Siegel regression design matrix."""

    maturity = np.asarray(
        maturity,
        dtype=float,
    ).ravel()

    slope, curvature = factor_loadings(
        maturity,
        tau1,
    )

    return np.column_stack([
        np.ones(len(maturity)),
        slope,
        curvature,
    ])


def nss_design_matrix(maturity, tau1, tau2):
    """Nelson-Siegel-Svensson design matrix."""

    maturity = np.asarray(
        maturity,
        dtype=float,
    ).ravel()

    slope, curvature1 = factor_loadings(
        maturity,
        tau1,
    )

    _, curvature2 = factor_loadings(
        maturity,
        tau2,
    )

    return np.column_stack([
        np.ones(len(maturity)),
        slope,
        curvature1,
        curvature2,
    ])


class ParametricCurve(RegressorMixin, BaseEstimator):
    """
    Scikit-learn-compatible NS/NSS regression estimator.

    Decay parameters are expressed in years.
    """

    def __init__(
        self,
        family="NS",
        tau1=2.0,
        tau2=7.0,
    ):

        self.family = family
        self.tau1 = tau1
        self.tau2 = tau2

    def _design(self, X):

        if X.shape[1] != 1:
            raise ValueError(
                "Parametric curves require maturity only."
            )

        maturity = X[:, 0]

        if self.family == "NS":

            return ns_design_matrix(
                maturity,
                self.tau1,
            )

        if self.family == "NSS":

            if np.isclose(self.tau1, self.tau2):
                raise ValueError(
                    "NSS decay parameters must differ."
                )

            return nss_design_matrix(
                maturity,
                self.tau1,
                self.tau2,
            )

        raise ValueError(
            f"Unknown curve family: {self.family}"
        )

    def fit(self, X, y):

        X, y = check_X_y(X, y)

        design = self._design(X)

        coefficients, _, rank, _ = np.linalg.lstsq(
            design,
            y,
            rcond=None,
        )

        if rank < design.shape[1]:
            raise ValueError(
                "Rank-deficient curve design matrix."
            )

        self.coef_ = coefficients
        self.n_features_in_ = X.shape[1]

        self.condition_number_ = np.linalg.cond(
            design
        )

        fitted = design @ coefficients

        self.training_rmse_ = np.sqrt(
            np.mean((y - fitted) ** 2)
        )

        return self

    def predict(self, X):

        check_is_fitted(self, "coef_")

        X = check_array(X)

        return self._design(X) @ self.coef_
