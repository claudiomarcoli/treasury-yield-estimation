
"""
Market regime identification and forecasting.

Market states are learned using historical Treasury
yield curve dynamics.

All rolling features are backward-looking.
Preprocessing and unsupervised models are fitted
exclusively on the historical development period.

AI assistance: OpenAI ChatGPT.
"""

import warnings

import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
)

from sklearn.model_selection import (
    TimeSeriesSplit,
    GridSearchCV,
)

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
)


MATURITIES = [
    "3m", "6m", "1y", "2y",
    "3y", "5y", "7y", "10y",
]

CHANGE_COLUMNS = [
    f"change_{m}_bps"
    for m in MATURITIES
]

PC_COLUMNS = ["PC1", "PC2", "PC3"]

REGIME_FEATURES = [
    *PC_COLUMNS,
    "trend_20d_bps",
    "volatility_20d_bps",
]

FORECAST_FEATURES = [
    *REGIME_FEATURES,
    "level_2y_pct",
    "slope_10y_3m_bps",
    "PC1_lag1",
    "PC2_lag1",
    "PC3_lag1",
]


def build_market_features(market):
    """Construct backward-looking market features."""

    data = (
        market.sort_values("date")
        .reset_index(drop=True)
        .copy()
    )

    assert not data["date"].duplicated().any()

    assert data[MATURITIES].notna().all().all()

    for maturity in MATURITIES:

        data[f"change_{maturity}_bps"] = (
            data[maturity].diff() * 100
        )

    data["trend_20d_bps"] = (
        data["2y"].diff(20) * 100
    )

    data["volatility_20d_bps"] = (
        data["change_2y_bps"]
        .rolling(20, min_periods=20)
        .std()
    )

    data["level_2y_pct"] = data["2y"]

    data["slope_10y_3m_bps"] = (
        data["10y"] - data["3m"]
    ) * 100

    return (
        data.dropna(
            subset=CHANGE_COLUMNS + [
                "trend_20d_bps",
                "volatility_20d_bps",
            ]
        )
        .reset_index(drop=True)
    )


def estimate_pca(data, cutoff):
    """Estimate PCA using pre-cutoff observations."""

    result = data.copy()

    train_mask = result["date"] < cutoff

    scaler = StandardScaler()

    X_train = scaler.fit_transform(
        result.loc[train_mask, CHANGE_COLUMNS]
    )

    pca = PCA(n_components=3)

    pca.fit(X_train)

    scores = pca.transform(
        scaler.transform(result[CHANGE_COLUMNS])
    )

    result[PC_COLUMNS] = scores

    loadings = pd.DataFrame(
        pca.components_.T,
        index=MATURITIES,
        columns=PC_COLUMNS,
    )

    explained = pd.DataFrame({
        "component": PC_COLUMNS,
        "explained_variance_ratio": (
            pca.explained_variance_ratio_
        ),
    })

    explained["cumulative_variance"] = (
        explained["explained_variance_ratio"]
        .cumsum()
    )

    return result, scaler, pca, loadings, explained


def estimate_gmm(
    data,
    cutoff,
    seed,
    feature_columns=REGIME_FEATURES,
    n_components=3,
):
    """Learn market states on historical observations."""

    result = data.copy()

    train_mask = result["date"] < cutoff

    scaler = StandardScaler()

    X_train = scaler.fit_transform(
        result.loc[train_mask, feature_columns]
    )

    X_all = scaler.transform(
        result[feature_columns]
    )

    model = GaussianMixture(
        n_components=n_components,
        covariance_type="full",
        n_init=10,
        reg_covar=1e-6,
        max_iter=500,
        random_state=seed,
    )

    model.fit(X_train)

    if not model.converged_:
        raise RuntimeError("GMM did not converge.")

    result["state"] = model.predict(X_all)

    probabilities = model.predict_proba(X_all)

    for state in range(n_components):

        result[f"state_probability_{state}"] = (
            probabilities[:, state]
        )

    result["state_confidence"] = (
        probabilities.max(axis=1)
    )

    return result, scaler, model


def gmm_information_criteria(
    data,
    cutoff,
    seed,
    feature_columns=REGIME_FEATURES,
):
    """Compare GMM component counts on development data."""

    train = data.loc[
        data["date"] < cutoff,
        feature_columns,
    ]

    X = StandardScaler().fit_transform(train)

    records = []

    for k in range(2, 7):

        model = GaussianMixture(
            n_components=k,
            covariance_type="full",
            n_init=10,
            max_iter=500,
            reg_covar=1e-6,
            random_state=seed,
        ).fit(X)

        records.append({
            "components": k,
            "aic": model.aic(X),
            "bic": model.bic(X),
            "converged": model.converged_,
        })

    return pd.DataFrame(records)


def order_states(data, cutoff):
    """
    The mixture model numbers its states in no particular order. Renumber them from the
    calmest (0) to the most turbulent (2), by their average volatility before the cutoff.
    """

    volatility = (
        data.loc[data["date"] < cutoff]
        .groupby("state")["volatility_20d_bps"]
        .mean()
    )
    new_number = {old: new for new, old in enumerate(volatility.sort_values().index)}

    result = data.copy()
    result["state"] = data["state"].map(new_number)
    for old, new in new_number.items():
        result[f"state_probability_{new}"] = data[f"state_probability_{old}"]

    return result


def profile_states(data, cutoff=None):
    """Describe learned states economically."""

    if cutoff is not None:

        data = data.loc[
            data["date"] < cutoff
        ]

    return (
        data.groupby("state")
        .agg(
            days=("date", "size"),

            mean_2y_yield_pct=(
                "level_2y_pct", "mean"
            ),

            mean_slope_bps=(
                "slope_10y_3m_bps", "mean"
            ),

            mean_trend_bps=(
                "trend_20d_bps", "mean"
            ),

            mean_volatility_bps=(
                "volatility_20d_bps", "mean"
            ),

            mean_daily_change_bps=(
                "change_2y_bps", "mean"
            ),

            mean_state_confidence=(
                "state_confidence", "mean"
            ),
        )
        .reset_index()
    )


def build_forecasting_dataset(data):
    """
    Predict next observation's state using current
    and previously observed market information.
    """

    result = (
        data.sort_values("date")
        .reset_index(drop=True)
        .copy()
    )

    for pc in PC_COLUMNS:

        result[f"{pc}_lag1"] = (
            result[pc].shift(1)
        )

    result["target_state"] = (
        result["state"].shift(-1)
    )

    result["target_date"] = (
        result["date"].shift(-1)
    )

    result = result.dropna(
        subset=FORECAST_FEATURES + [
            "target_state",
            "target_date",
        ]
    ).copy()

    result["target_state"] = (
        result["target_state"].astype(int)
    )

    assert (
        result["target_date"] > result["date"]
    ).all()

    return result.reset_index(drop=True)


def classifier_configurations(seed):
    """Define supervised classifier search spaces."""

    return {
        "Logistic regression": (
            Pipeline([
                ("scaler", StandardScaler()),
                ("model", LogisticRegression(
                    max_iter=3000,
                    random_state=seed,
                )),
            ]),
            {
                "model__C": [0.1, 1.0, 10.0],
            },
        ),

        "Random forest": (
            RandomForestClassifier(
                n_estimators=100,
                random_state=seed,
                n_jobs=1,
            ),
            {
                "max_depth": [3, 6, None],
                "min_samples_leaf": [5, 20],
            },
        ),

        "Gradient boosting": (
            GradientBoostingClassifier(
                random_state=seed,
            ),
            {
                "n_estimators": [50, 100],
                "max_depth": [1, 2],
                "learning_rate": [0.05, 0.1],
            },
        ),
    }


def classification_metrics(y_true, y_pred):
    """Calculate classification performance."""

    return {
        "accuracy": accuracy_score(
            y_true, y_pred
        ),

        "balanced_accuracy": (
            balanced_accuracy_score(
                y_true, y_pred
            )
        ),

        "macro_f1": f1_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0,
        ),
    }


def forecast_regimes(data, cutoff, seed):
    """Tune historical classifiers and forecast later states."""

    train = data.loc[
        data["target_date"] < cutoff
    ].copy()

    test = data.loc[
        data["date"] >= cutoff
    ].copy()

    assert not train.empty
    assert not test.empty

    assert (
        train["target_date"].max()
        < test["date"].min()
    )

    features = FORECAST_FEATURES + [
        "state_probability_0",
        "state_probability_1",
        "state_probability_2",
    ]

    X_train = train[features]

    y_train = train["target_state"]

    X_test = test[features]

    y_test = test["target_state"]

    cv = TimeSeriesSplit(
        n_splits=4,
        gap=1,
    )

    records = []
    prediction_records = []

    def record_predictions(
        name,
        predicted,
        params=None,
        validation_score=np.nan,
    ):

        records.append({
            "model": name,
            **classification_metrics(
                y_test, predicted
            ),
            "validation_balanced_accuracy": (
                validation_score
            ),
            "parameters": params,
        })

        output = test[[
            "date",
            "target_date",
            "state",
            "target_state",
        ]].copy()

        output["model"] = name
        output["predicted_state"] = predicted

        prediction_records.append(output)

    # Naive persistence benchmark.

    record_predictions(
        "Persistence",
        test["state"].to_numpy(),
    )

    # Majority-state benchmark.

    record_predictions(
        "Majority class",
        np.repeat(
            y_train.mode().iloc[0],
            len(test),
        ),
    )

    for name, (estimator, grid) in (
        classifier_configurations(seed).items()
    ):

        search = GridSearchCV(
            estimator=estimator,
            param_grid=grid,
            scoring="balanced_accuracy",
            cv=cv,
            n_jobs=1,
            refit=True,
            error_score="raise",
        )

        with warnings.catch_warnings():
            # scikit-learn 1.10 announces that "C" will be renamed. The results are not affected.
            warnings.simplefilter("ignore", FutureWarning)
            search.fit(X_train, y_train)

        predicted = search.predict(X_test)

        record_predictions(
            name,
            predicted,
            params=search.best_params_,
            validation_score=search.best_score_,
        )

        print(f"Completed: {name}")

    scores = (
        pd.DataFrame(records)
        .sort_values(
            "balanced_accuracy",
            ascending=False,
        )
        .reset_index(drop=True)
    )

    predictions = pd.concat(
        prediction_records,
        ignore_index=True,
    )

    return scores, predictions
