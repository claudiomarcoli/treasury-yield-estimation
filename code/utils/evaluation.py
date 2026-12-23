"""
Measure how well the models predict the hidden bonds.

All errors are in basis points (1 bp = 0.01%).

AI assistance: first version by OpenAI ChatGPT, simplified with Claude (Anthropic).
"""

import numpy as np
import pandas as pd
from scipy.stats import norm, wilcoxon
from statsmodels.stats.multitest import multipletests


def errors_by(predictions, columns):
    """Typical error (RMSE) and average absolute error (MAE) for each group."""

    residual = predictions["residual_bps"]
    grouped = predictions.assign(squared=residual**2, absolute=residual.abs()).groupby(columns, observed=True)
    result = grouped.agg(bonds=("cusip", "size"), mse=("squared", "mean"), mae=("absolute", "mean"))
    result["rmse"] = np.sqrt(result.pop("mse"))
    return result.reset_index()


def daily_errors(predictions):
    """Errors of each model on each day. Every day counts the same in the averages."""

    return errors_by(predictions, ["date", "sampling_regime", "model"])


def compare_pairs(daily, pairs):
    """
    For each pair (model, other model): on how many days the model has the smaller error,
    and whether the difference is significant (Wilcoxon signed-rank test on the daily errors).
    The p-values are corrected for testing several pairs at once (Holm's method).
    """

    rmse = daily.pivot(index="date", columns="model", values="rmse")
    rows = []
    for model, other in pairs:
        gain = rmse[other] - rmse[model]
        rows.append({
            "model": model,
            "compared with": other,
            "average gain (bp)": gain.mean(),
            "gain (%)": 100 * gain.mean() / rmse[other].mean(),
            "days better": int((gain > 0).sum()),
            "days": len(gain),
            "p-value": wilcoxon(gain).pvalue,
        })
    result = pd.DataFrame(rows)
    result["p-value (Holm)"] = multipletests(result["p-value"], method="holm")[1]
    return result


def interval_coverage(predictions, columns, levels=(0.5, 0.8, 0.9, 0.95)):
    """
    For the Gaussian processes: share of hidden bonds whose actual yield falls inside
    the prediction interval, and average width of the interval.
    """

    gp = predictions.dropna(subset=["predictive_std_bps"])
    rows = []
    for level in levels:
        half_width = norm.ppf((1 + level) / 2) * gp["predictive_std_bps"]
        inside = gp["residual_bps"].abs() <= half_width
        table = (
            gp.assign(inside=inside, width=2 * half_width)
            .groupby(columns, observed=True)
            .agg(coverage=("inside", "mean"), width=("width", "mean"))
            .reset_index()
        )
        rows.append(table.assign(level=level))
    return pd.concat(rows, ignore_index=True)
