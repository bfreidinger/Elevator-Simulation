from scipy import stats
import pandas as pd
import numpy as np
from itertools import combinations

def compute_confidence_intervals(COMPARISON_METRICS, runs, comparisons, confidence=0.95):
    """Return (policy_cis, difference_cis) at the given confidence level."""
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")

    # One row per (scenario, policy, metric, run), so groupby gives the
    # mean/std/count across replications.
    long_runs = runs.melt(
        id_vars=["scenario", "policy"],
        value_vars=COMPARISON_METRICS,
        var_name="metric",
    )

    policy_cis = (
        long_runs
        .groupby(["scenario", "policy", "metric"], sort=False)["value"]
        .agg(mean="mean", std="std", n="count")
        .reset_index()
    )
    policy_cis = add_t_interval(policy_cis, "mean", "std", "n", confidence)
    policy_cis["confidence"] = confidence

    # Paired-t intervals: comparisons already holds the mean, std, and
    # count of the seed-matched differences.
    difference_cis = add_t_interval(
        comparisons,
        "mean_difference_b_minus_a",
        "std_difference",
        "matched_runs",
        confidence,
    )
    difference_cis["excludes_zero"] = (
        (difference_cis["ci_lower"] > 0) | (difference_cis["ci_upper"] < 0)
    )
    difference_cis["confidence"] = confidence

    return policy_cis, difference_cis

def add_t_interval(df, mean_col, std_col, n_col, confidence):
    """Add a t-interval (half_width, ci_lower, ci_upper) around mean_col."""
    n = df[n_col]
    t_crit = stats.t.ppf((1 + confidence) / 2, df=n - 1)
    half_width = t_crit * df[std_col] / np.sqrt(n)
    half_width = half_width.where(n >= 2)  # no interval from a single run

    return df.assign(
        half_width=half_width,
        ci_lower=df[mean_col] - half_width,
        ci_upper=df[mean_col] + half_width,
    )

def build_comparisons(COMPARISON_METRICS ,runs):
    comparison_rows = []

    for scenario, scenario_runs in runs.groupby("scenario", sort=False):
        policies = scenario_runs["policy"].unique()

        for policy_a, policy_b in combinations(policies, 2):
            # Match runs by seed so each pair uses the same demand.
            a = scenario_runs[
                scenario_runs["policy"] == policy_a
            ].set_index("sim_seed")

            b = scenario_runs[
                scenario_runs["policy"] == policy_b
            ].set_index("sim_seed")

            for metric in COMPARISON_METRICS:
                differences = (b[metric] - a[metric]).dropna()

                comparison_rows.append({
                    "scenario": scenario,
                    "policy_a": policy_a,
                    "policy_b": policy_b,
                    "metric": metric,
                    "matched_runs": len(differences),
                    "mean_difference_b_minus_a": differences.mean(),
                    "std_difference": differences.std(),
                })

    return pd.DataFrame(
        comparison_rows,
        columns=[
            "scenario",
            "policy_a",
            "policy_b",
            "metric",
            "matched_runs",
            "mean_difference_b_minus_a",
            "std_difference",
        ],
    )
