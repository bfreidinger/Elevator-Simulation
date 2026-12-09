"""Plots for elevator experiments, built from the DataFrames main.py makes."""

import re
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np
from scipy.stats import t

METRIC_LABELS = {
    "mean_wait": "Mean wait (s)",
    "p95_wait": "95th-percentile wait (s)",
    "mean_ride_time": "Mean ride time (s)",
    "mean_total_time": "Mean total time (s)",
    "floors_moved": "Floors moved",
    "empty_floors_moved": "Empty floors moved",
    "empty_floors_per_100_passengers": "Empty floors per 100 riders",
}


def policy_label(name):
    """'NearestCarController' -> 'Nearest Car', 'LOOKElevatorController' -> 'LOOK'."""
    name = name.removesuffix("Controller").removesuffix("Elevator")
    return re.sub(r"(?<=[a-z])(?=[A-Z])", " ", name)


def scenario_label(scenario):
    """'big_building_rush_hour' -> 'Big building rush hour'."""
    return scenario.replace("_", " ").capitalize()


def select(df, **conditions):
    """Rows of df where every column equals the given value."""
    for column, value in conditions.items():
        df = df[df[column] == value]
    return df


def plot_ci(policy_cis, difference_cis, scenario, metric, policy_a, policy_b=None):
    """Confidence interval for one policy's metric,
    or for policy_b minus policy_a when policy_b is given."""
    if policy_b is None:
        row = select(policy_cis, scenario=scenario, policy=policy_a,
                     metric=metric).iloc[0]
        mean, lower, upper = row["mean"], row["ci_lower"], row["ci_upper"]
        subject = policy_label(policy_a)
        xlabel = METRIC_LABELS[metric]
    else:
        rows = select(difference_cis, scenario=scenario, metric=metric)
        pair = select(rows, policy_a=policy_a, policy_b=policy_b)

        if not pair.empty:
            row = pair.iloc[0]
            mean = row["mean_difference_b_minus_a"]
            lower, upper = row["ci_lower"], row["ci_upper"]
        else:
            # Stored as (policy_b, policy_a): flip the sign of the difference.
            row = select(rows, policy_a=policy_b, policy_b=policy_a).iloc[0]
            mean = -row["mean_difference_b_minus_a"]
            lower, upper = -row["ci_upper"], -row["ci_lower"]

        subject = f"{policy_label(policy_b)} minus {policy_label(policy_a)}"
        xlabel = f"Difference in {METRIC_LABELS[metric].lower()}"

    fig, ax = plt.subplots(figsize=(7, 2), layout="constrained")
    ax.errorbar(mean, 0, xerr=[[mean - lower], [upper - mean]],
                fmt="o", capsize=6, color="C0")
    ax.annotate(f"{mean:.2f}  [{lower:.2f}, {upper:.2f}]", (mean, 0),
                xytext=(0, 10), textcoords="offset points", ha="center")

    if policy_b is not None:
        ax.axvline(0, color="0.6", lw=1)  # zero = no difference

    ax.set(yticks=[], xlabel=xlabel,
           title=f"{scenario_label(scenario)} • {subject} • "
                 f"{row['confidence']:.0%} CI")
    ax.grid(axis="x", alpha=.2)
    return fig


def plot_over_time(runs, passengers, scenario, bin_minutes=15, breakpoints=()):
    """Mean wait and mean total time by passenger arrival time, one line per policy.

    breakpoints: times (s) to mark with dotted lines, e.g. arrival-rate changes.
    """
    bin_width = 60 * bin_minutes

    riders = passengers.merge(runs[["run_id", "scenario", "policy"]], on="run_id")
    riders = select(riders, scenario=scenario).copy()
    riders["bin"] = riders["arrival_time"] // bin_width

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharex=True,
                             layout="constrained")
    fig.suptitle(f"{scenario_label(scenario)} • By passenger arrival time")

    panels = [("wait_time", "Mean wait (s)"), ("total_time", "Mean total time (s)")]

    for ax, (column, label) in zip(axes, panels):
        for policy, group in riders.groupby("policy", sort=False):
            # Average within each run first, so every replication counts equally.
            per_run = group.groupby(["run_id", "bin"])[column].mean()
            per_bin = per_run.groupby("bin").mean()

            bin_middles = (per_bin.index + 0.5) * bin_width / 3600
            ax.plot(bin_middles, per_bin.values, marker=".",
                    label=policy_label(policy))

        for time in breakpoints:
            ax.axvline(time / 3600, color="0.65", ls=":", lw=1)

        ax.set(title=label, xlabel=f"Hours since start ({bin_minutes}-min bins)")
        ax.grid(axis="y", alpha=.2)

    axes[0].legend(frameon=False)
    return fig


def plot_convergence(runs, metrics, confidence=0.95, target=5, scenario=None):
    """Return one panel per scenario, or select a single scenario by name.

    Each point is the largest relative half-width across the selected metrics
    for one policy's first n replications. Target is in percentage points.
    """
    if scenario is not None:
        runs = select(runs, scenario=scenario)
    metrics = [metrics] if isinstance(metrics, str) else list(metrics)
    if runs.empty or not metrics or not 0 < confidence < 1 or target <= 0:
        raise ValueError("Provide runs, metrics, a confidence between 0 and 1 and a positive target.")
    if "sim_seed" in runs and runs.duplicated(["scenario", "policy", "sim_seed"]).any():
        raise ValueError("Each scenario and policy must have one row per seed.")

    scenarios = runs["scenario"].unique()
    policies = list(runs["policy"].unique())
    fig, axes = plt.subplots(len(scenarios), 1, figsize=(9, 3.5 * len(scenarios) + .6),
                             squeeze=False, layout="constrained")
    fig.suptitle(f"Maximum relative half-width of {confidence:.0%} confidence intervals")

    for ax, name in zip(axes.flat, scenarios):
        subset = select(runs, scenario=name)
        for policy, group in subset.groupby("policy", sort=False):
            if "run_id" in group:
                group = group.sort_values("run_id")
            values = group[metrics].astype(float).reset_index(drop=True)
            n = np.arange(1, len(values) + 1)

            # At row n, use the first n simulation days for each metric.
            cumulative = values.expanding(min_periods=2)
            critical = t.ppf((1 + confidence) / 2, n - 1)
            half_width = cumulative.std().mul(critical / np.sqrt(n), axis=0)
            means = cumulative.mean().abs()
            relative = 100 * half_width / means.where(means > 0)

            # A zero mean or a missing observation leaves the maximum undefined.
            complete = cumulative.count().eq(n, axis=0).all(axis=1)
            maximum = relative.max(axis=1, skipna=False).where(complete)
            start = min(5, max(2, len(group) - 1))
            ax.plot(n[n >= start], maximum[n >= start], marker=".",
                    color=f"C{policies.index(policy) % 10}", label=policy_label(policy))

            status = "undefined"
            if np.isfinite(maximum.iloc[-1]):
                worst = relative.iloc[-1].idxmax()
                status = f"{maximum.iloc[-1]:.2f}% ({worst})"
            print(f"{name} / {policy}, n={len(group)}: maximum relative half-width {status}")

        if not any(np.isfinite(line.get_ydata()).any() for line in ax.lines):
            ax.text(.5, .3, "Insufficient data or zero metric mean",
                    transform=ax.transAxes, ha="center")
        ax.axhline(target, color="#994523", linestyle="--", label=f"{target:g}% target")
        ax.set(title=scenario_label(name), ylabel="Maximum relative half-width", ylim=(0, None))
        ax.yaxis.set_major_formatter(PercentFormatter(100))
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(axis="y", alpha=.2)
        ax.legend(loc="upper left", bbox_to_anchor=(1, 1), frameon=False)
    axes[-1, 0].set_xlabel("Number of replications")
    return fig
