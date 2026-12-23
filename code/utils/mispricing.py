
"""
Next-day Treasury yield residual reversion.

Constructs matched security observations from
held-out yield predictions and evaluates
econometric and machine-learning models.

AI assistance: OpenAI ChatGPT.
"""

import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm

from sklearn.preprocessing import StandardScaler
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
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
)

from utils.bonds import calculate_yield


FEATURES = [
    "residual_t",
    "abs_residual_t",
    "predictive_std_t",
    "abs_standardized_residual",
    "maturity_years",
    "age_years",
    "coupon_rate",
    "trend_20d_bps",
    "volatility_20d_bps",
]


def spread_bps(bonds):
    """
    Cost of a round trip: the yield at FedInvest's sell price minus the yield at
    its buy price, in bp. Buying at the buy price and later selling at the sell
    price loses this spread.
    """

    def to_yield(price_column):
        return [
            10_000 * calculate_yield(b.security_type, price, b.coupon_rate, b.settlement_date, b.maturity_date)
            for b, price in zip(bonds.itertuples(), bonds[price_column])
        ]

    return pd.Series(
        np.subtract(to_yield("price_sell"), to_yield("price_buy")),
        index=bonds.index,
    )


def build_reversion_panel(
    predictions,
    pairs,
    bonds,
    market,
    model="GP-3D",
):
    """Match held-out residuals across trading days."""

    selected = predictions.loc[
        predictions["model"].eq(model)
    ].copy()

    assert not selected.duplicated(
        ["date", "cusip"]
    ).any()

    columns = [
        "date",
        "cusip",
        "fold",
        "residual_bps",
    ]

    if model.startswith("GP"):
        columns.append("predictive_std_bps")

    selected = selected[columns]

    today = selected.rename(columns={
        "date": "date_t",
        "fold": "fold_t",
        "residual_bps": "residual_t",
        "predictive_std_bps": "predictive_std_t",
    })

    tomorrow = selected[[
        "date",
        "cusip",
        "fold",
        "residual_bps",
    ]].rename(columns={
        "date": "date_t1",
        "fold": "fold_t1",
        "residual_bps": "residual_t1",
    })

    panel = pairs[[
        "pair_id",
        "sampling_regime",
        "date_t",
        "date_t1",
    ]].merge(
        today,
        on="date_t",
        how="inner",
        validate="one_to_many",
    )

    panel = panel.merge(
        tomorrow,
        on=["date_t1", "cusip"],
        how="inner",
        validate="many_to_one",
    )

    assert (
        panel["fold_t"] == panel["fold_t1"]
    ).all()

    assert not panel.duplicated([
        "pair_id", "cusip",
    ]).any()

    characteristics = bonds[[
        "date",
        "cusip",
        "security_type",
        "maturity_years",
        "age_years",
        "coupon_rate",
        "on_the_run_proxy",
    ]].rename(columns={"date": "date_t"})

    panel = panel.merge(
        characteristics,
        on=["date_t", "cusip"],
        how="left",
        validate="many_to_one",
    )

    market_columns = [
        "date",
        "state",
        "trend_20d_bps",
        "volatility_20d_bps",
    ]

    panel = panel.merge(
        market[market_columns].rename(
            columns={"date": "date_t"}
        ),
        on="date_t",
        how="left",
        validate="many_to_one",
    )

    panel["abs_residual_t"] = (
        panel["residual_t"].abs()
    )

    panel["abs_residual_t1"] = (
        panel["residual_t1"].abs()
    )

    panel["delta_residual"] = (
        panel["residual_t1"]
        - panel["residual_t"]
    )

    panel["abs_residual_change"] = (
        panel["abs_residual_t1"]
        - panel["abs_residual_t"]
    )

    panel["reverted"] = (
        panel["abs_residual_t1"]
        < panel["abs_residual_t"]
    ).astype(int)

    if model.startswith("GP"):

        assert panel["predictive_std_t"].gt(0).all()

        panel["abs_standardized_residual"] = (
            panel["abs_residual_t"]
            / panel["predictive_std_t"]
        )

    panel["model"] = model

    assert (
        panel["date_t1"] > panel["date_t"]
    ).all()

    required = [
        "residual_t",
        "residual_t1",
        "maturity_years",
        "age_years",
        "coupon_rate",
        "state",
        "trend_20d_bps",
        "volatility_20d_bps",
    ]

    assert panel[required].notna().all().all()

    return panel.sort_values([
        "date_t", "cusip",
    ]).reset_index(drop=True)


def estimate_reversion(panel):
    """
    Estimate residual persistence.

    Standard errors are clustered by initial
    trading date and CUSIP.
    """

    X = sm.add_constant(
        panel[["residual_t"]]
    )

    groups = np.column_stack([
        pd.factorize(panel["date_t"])[0],
        pd.factorize(panel["cusip"])[0],
    ])

    result = sm.OLS(
        panel["residual_t1"],
        X,
    ).fit(
        cov_type="cluster",
        cov_kwds={"groups": groups},
        use_t=True,
    )

    rho = float(result.params["residual_t"])

    ci = result.conf_int().loc["residual_t"]

    # Test H0: rho = 1.

    test = result.t_test("residual_t = 1")

    return {
        "observations": len(panel),
        "date_pairs": panel["pair_id"].nunique(),
        "intercept": float(result.params["const"]),
        "rho": rho,
        "beta_reversion": rho - 1,
        "standard_error": float(
            result.bse["residual_t"]
        ),
        "ci_lower": float(ci.iloc[0]),
        "ci_upper": float(ci.iloc[1]),
        "p_value_rho_equals_one": float(
            np.asarray(test.pvalue).item()
        ),
        "r_squared": float(result.rsquared),
        "reversion_rate": panel["reverted"].mean(),
    }


def date_grouped_cv(data, n_splits=3):
    """
    Expanding-window validation on complete dates.

    Training outcomes must precede the first
    validation predictor date.
    """

    dates = np.sort(
        data["date_t"].unique()
    )

    splitter = TimeSeriesSplit(
        n_splits=n_splits,
    )

    splits = []

    for train_idx, valid_idx in splitter.split(dates):

        train_dates = dates[train_idx]
        valid_dates = dates[valid_idx]

        train_mask = (
            data["date_t"].isin(train_dates)
            & (
                data["date_t1"]
                < valid_dates.min()
            )
        )

        valid_mask = (
            data["date_t"].isin(valid_dates)
        )

        train_rows = np.flatnonzero(train_mask)
        valid_rows = np.flatnonzero(valid_mask)

        assert len(train_rows) > 0
        assert len(valid_rows) > 0

        assert (
            data.iloc[train_rows]["date_t1"].max()
            < data.iloc[valid_rows]["date_t"].min()
        )

        for rows in [train_rows, valid_rows]:

            assert (
                data.iloc[rows]["reverted"]
                .nunique() == 2
            ), "Both classes required in each split."

        splits.append((train_rows, valid_rows))

    return splits


def logistic_model(seed):
    """Logistic regression with training-only scaling."""

    return Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            max_iter=3000,
            random_state=seed,
        )),
    ])


def classifier_specs(seed):

    return {
        "Residual-only logistic": (
            ["abs_residual_t"],
            logistic_model(seed),
            {"model__C": [0.1, 1.0, 10.0]},
        ),

        "Logistic regression": (
            FEATURES,
            logistic_model(seed),
            {"model__C": [0.1, 1.0, 10.0]},
        ),

        "Random forest": (
            FEATURES,
            RandomForestClassifier(
                n_estimators=100,
                random_state=seed,
                n_jobs=1,
            ),
            {
                "max_depth": [3, 6, None],
                "min_samples_leaf": [10, 30],
            },
        ),

        "Gradient boosting": (
            FEATURES,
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


def classification_scores(y, probability, predicted):

    return {
        "observations": len(y),
        "positive_rate": np.mean(y),
        "accuracy": accuracy_score(y, predicted),
        "balanced_accuracy": balanced_accuracy_score(
            y, predicted
        ),
        "f1": f1_score(
            y, predicted, zero_division=0
        ),
        "roc_auc": roc_auc_score(
            y, probability
        ),
        "average_precision": average_precision_score(
            y, probability
        ),
        "brier_score": brier_score_loss(
            y, probability
        ),
    }


def classify_reversion(
    panel,
    seed,
    threshold=1.0,
):
    """Chronological, episode-level evaluation."""

    data = panel.loc[
        panel["abs_residual_t"].ge(threshold)
    ].copy()

    assert data[FEATURES].notna().all().all()

    data = data.sort_values([
        "date_t", "cusip",
    ]).reset_index(drop=True)

    outputs = []
    tuning_records = []

    for year in [2020, 2022, 2023]:

        start = pd.Timestamp(f"{year}-01-01")
        end = pd.Timestamp(f"{year + 1}-01-01")

        train = data.loc[
            data["date_t1"] < start
        ].reset_index(drop=True)

        test = data.loc[
            data["date_t"].ge(start)
            & data["date_t"].lt(end)
        ].reset_index(drop=True)

        assert not train.empty
        assert not test.empty

        assert train["date_t1"].max() < (
            test["date_t"].min()
        )

        assert test["reverted"].nunique() == 2

        cv = date_grouped_cv(train)

        y_train = train["reverted"]

        def record(name, probabilities):

            result = test[[
                "pair_id",
                "date_t",
                "date_t1",
                "cusip",
                "sampling_regime",
                "state",
                "abs_residual_t",
                "reverted",
            ]].copy()

            result["classifier"] = name
            result["test_year"] = year
            result["probability"] = probabilities
            result["predicted"] = (
                probabilities >= 0.5
            ).astype(int)

            outputs.append(result)

        record(
            "Majority class",
            np.repeat(y_train.mean(), len(test)),
        )

        for name, (features, estimator, grid) in (
            classifier_specs(seed).items()
        ):

            search = GridSearchCV(
                estimator,
                param_grid=grid,
                scoring="roc_auc",
                cv=cv,
                refit=True,
                n_jobs=1,
                error_score="raise",
            )

            with warnings.catch_warnings():
                # scikit-learn 1.10 announces that "C" will be renamed. The results are not affected.
                warnings.simplefilter("ignore", FutureWarning)
                search.fit(
                    train[features],
                    y_train,
                )

            probability = search.predict_proba(
                test[features]
            )[:, 1]

            record(name, probability)

            tuning_records.append({
                "test_year": year,
                "classifier": name,
                "train_observations": len(train),
                "train_dates": train["date_t"].nunique(),
                "test_observations": len(test),
                "test_dates": test["date_t"].nunique(),
                "validation_auc": search.best_score_,
                "parameters": search.best_params_,
            })

            print(f"{year} | Completed: {name}")

    return (
        pd.concat(outputs, ignore_index=True),
        pd.DataFrame(tuning_records),
    )


def summarize_classification(
    predictions,
    group_columns,
):

    records = []

    for key, group in predictions.groupby(
        group_columns, observed=True
    ):

        if not isinstance(key, tuple):
            key = (key,)

        scores = classification_scores(
            group["reverted"],
            group["probability"],
            group["predicted"],
        )

        records.append({
            **dict(zip(group_columns, key)),
            **scores,
        })

    return pd.DataFrame(records)
