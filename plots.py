"""Plots for elevator experiments, built from the DataFrames main.py makes."""

import re

import matplotlib.pyplot as plt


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