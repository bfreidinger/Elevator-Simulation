"""Generate report figures from a completed elevator experiment.

Terminal: python plots.py experiment_results
Notebook: from plots import make_plots; make_plots("experiment_results")
"""

import argparse
from pathlib import Path
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t


def policy_label(name):
    return re.sub(r"(?<=[a-z])(?=[A-Z])", " ", name.removesuffix("Controller")) or name


def save(fig, path):
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def performance_plot(runs, title):
    """Each point is one replication. The black diamond marks the mean."""
    metrics = {
        "mean_wait": "Mean wait (s)",
        "p95_wait": "95th-percentile wait (s)",
        "mean_total_time": "Mean total trip time (s)",
        "empty_floors_per_100_passengers": "Empty floors traveled per 100 riders",
    }
    policies = runs["policy"].unique()
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.5), layout="constrained")
    fig.suptitle(f"{title} • Passenger service and empty travel")
    for ax, (metric, label) in zip(axes.flat, metrics.items()):
        for i, policy in enumerate(policies):
            values = runs.loc[runs.policy == policy, metric].dropna()
            if len(values):
                # Deterministic spacing keeps individual runs visible.
                offsets = np.linspace(-0.10, 0.10, len(values)) if len(values) > 1 else [0]
                ax.scatter(i + np.asarray(offsets), values, color=f"C{i % 10}", alpha=.5, s=18)
                ax.scatter(i, values.mean(), color="black", marker="D", s=35, zorder=3)
        ax.set(title=label, xticks=range(len(policies)),
               xticklabels=[policy_label(p) for p in policies], xlim=(-.5, len(policies)-.5))
        ax.grid(axis="y", alpha=.2)
    return fig


def paired_plot(comparisons, title):
    """Use the SD of within-seed differences supplied by the experiment runner."""
    metrics = {"mean_wait": "Mean wait", "p95_wait": "95th-percentile wait",
               "mean_ride_time": "Mean ride time", "mean_total_time": "Mean total time"}
    pairs = comparisons.groupby(["policy_a", "policy_b"], sort=False)
    fig, axes = plt.subplots(len(pairs), 1, figsize=(8, 1.2 + 3 * len(pairs)),
                             squeeze=False, layout="constrained")
    fig.suptitle(f"{title} • Paired policy differences")
    for ax, ((a, b), rows) in zip(axes.flat, pairs):
        ax.axvline(0, lw=1, color="0.55")
        for y, (metric, label) in enumerate(metrics.items()):
            row = rows.loc[rows.metric == metric]
            if row.empty or not row.iloc[0].matched_runs:
                continue
            row = row.iloc[0]
            n = int(row.matched_runs)
            half = (t.ppf(.975, n - 1) * row.std_difference / np.sqrt(n)
                    if n > 1 else None)
            ax.errorbar(row.mean_difference_b_minus_a, y, xerr=half,
                        fmt="o", color="C0", capsize=4)
            ax.text(1, y, f"n={n}", ha="right", va="bottom",
                    transform=ax.get_yaxis_transform(), fontsize=8)
        ax.set(yticks=range(len(metrics)), yticklabels=list(metrics.values()),
               xlabel=f"{policy_label(b)} minus {policy_label(a)} (s)")
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=.2)
    return fig


def traffic_plot(riders, runs, bin_minutes, title, settings):
    """Average within each run and arrival interval, then across nonempty runs."""
    width = 60 * bin_minutes
    riders = riders.copy()
    riders["bin"] = (riders.arrival_time // width).astype(int)
    averages = riders.groupby(["policy", "run_id", "bin"]).wait_time.mean()
    fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
    for policy, group in runs.groupby("policy", sort=False):
        bins = np.arange(int(np.ceil(group.end_time.max() / width)))
        if policy in averages.index.get_level_values("policy"):
            series = averages.loc[policy].groupby("bin").mean().reindex(bins)
            midpoint = (bins * width + np.minimum((bins + 1) * width, group.end_time.max())) / 2
            ax.plot(midpoint / 3600, series, marker=".", label=policy_label(policy))
    for start, rates in settings.get("arrival_schedule", [])[1:]:
        ax.axvline(start / 3600, color="0.65", ls=":", lw=1)
    ax.set(title=f"{title} • Wait by passenger arrival time",
           xlabel=f"Hours since start ({bin_minutes}-minute intervals)", ylabel="Mean wait (s)")
    if ax.get_legend_handles_labels()[0]:
        ax.legend(frameon=False)
    ax.grid(axis="y", alpha=.2)
    return fig


def make_plots(results_dir="experiment_results", bin_minutes=15):
    """Save per-scenario PNG figures and return their paths."""
    import json

    if not isinstance(bin_minutes, int) or bin_minutes < 1:
        raise ValueError("bin_minutes must be a positive integer.")
    root = Path(results_dir)
    runs = pd.read_csv(root / "runs.csv")
    comparisons = pd.read_csv(root / "policy_comparisons.csv")
    passengers = pd.read_csv(root / "passengers.csv",
                             usecols=["run_id", "arrival_time", "wait_time"])
    settings = json.loads((root / "scenarios.json").read_text())["scenarios"]
    passengers = passengers.merge(runs[["run_id", "scenario", "policy"]],
                                  on="run_id", validate="many_to_one")
    paths = []
    for index, (scenario, group) in enumerate(runs.groupby("scenario", sort=False), 1):
        title = scenario.replace("_", " ").capitalize()
        folder = root / "figures" / (str(index) + "_" + re.sub(r"[^\w-]+", "_", scenario))
        folder.mkdir(parents=True, exist_ok=True)
        paths.append(save(performance_plot(group, title), folder / "service_and_travel.png"))
        rows = comparisons.loc[comparisons.scenario == scenario]
        if not rows.empty:
            paths.append(save(paired_plot(rows, title), folder / "paired_differences.png"))
        riders = passengers.loc[passengers.scenario == scenario]
        paths.append(save(traffic_plot(riders, group, bin_minutes, title, settings[scenario]),
                          folder / "wait_by_arrival_time.png"))
    return paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot completed elevator experiments.")
    parser.add_argument("results_dir", nargs="?", default="experiment_results")
    parser.add_argument("--bin-minutes", type=int, default=15)
    args = parser.parse_args()
    for path in make_plots(args.results_dir, args.bin_minutes):
        print(path)
"""Generate report figures from a completed elevator experiment.

Terminal: python plots.py experiment_results
Notebook: from plots import make_plots; make_plots("experiment_results")
"""

import argparse
from pathlib import Path
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t


def policy_label(name):
    return re.sub(r"(?<=[a-z])(?=[A-Z])", " ", name.removesuffix("Controller")) or name


def save(fig, path):
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def performance_plot(runs, title):
    """Each point is one replication. The black diamond marks the mean."""
    metrics = {
        "mean_wait": "Mean wait (s)",
        "p95_wait": "95th-percentile wait (s)",
        "mean_total_time": "Mean total trip time (s)",
        "empty_floors_per_100_passengers": "Empty floors traveled per 100 riders",
    }
    policies = runs["policy"].unique()
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.5), layout="constrained")
    fig.suptitle(f"{title} • Passenger service and empty travel")
    for ax, (metric, label) in zip(axes.flat, metrics.items()):
        for i, policy in enumerate(policies):
            values = runs.loc[runs.policy == policy, metric].dropna()
            if len(values):
                # Deterministic spacing keeps individual runs visible.
                offsets = np.linspace(-0.10, 0.10, len(values)) if len(values) > 1 else [0]
                ax.scatter(i + np.asarray(offsets), values, color=f"C{i % 10}", alpha=.5, s=18)
                ax.scatter(i, values.mean(), color="black", marker="D", s=35, zorder=3)
        ax.set(title=label, xticks=range(len(policies)),
               xticklabels=[policy_label(p) for p in policies], xlim=(-.5, len(policies)-.5))
        ax.grid(axis="y", alpha=.2)
    return fig


def paired_plot(comparisons, title):
    """Use the SD of within-seed differences supplied by the experiment runner."""
    metrics = {"mean_wait": "Mean wait", "p95_wait": "95th-percentile wait",
               "mean_ride_time": "Mean ride time", "mean_total_time": "Mean total time"}
    pairs = comparisons.groupby(["policy_a", "policy_b"], sort=False)
    fig, axes = plt.subplots(len(pairs), 1, figsize=(8, 1.2 + 3 * len(pairs)),
                             squeeze=False, layout="constrained")
    fig.suptitle(f"{title} • Paired policy differences")
    for ax, ((a, b), rows) in zip(axes.flat, pairs):
        ax.axvline(0, lw=1, color="0.55")
        for y, (metric, label) in enumerate(metrics.items()):
            row = rows.loc[rows.metric == metric]
            if row.empty or not row.iloc[0].matched_runs:
                continue
            row = row.iloc[0]
            n = int(row.matched_runs)
            half = (t.ppf(.975, n - 1) * row.std_difference / np.sqrt(n)
                    if n > 1 else None)
            ax.errorbar(row.mean_difference_b_minus_a, y, xerr=half,
                        fmt="o", color="C0", capsize=4)
            ax.text(1, y, f"n={n}", ha="right", va="bottom",
                    transform=ax.get_yaxis_transform(), fontsize=8)
        ax.set(yticks=range(len(metrics)), yticklabels=list(metrics.values()),
               xlabel=f"{policy_label(b)} minus {policy_label(a)} (s)")
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=.2)
    return fig


def traffic_plot(riders, runs, bin_minutes, title, settings):
    """Average within each run and arrival interval, then across nonempty runs."""
    width = 60 * bin_minutes
    riders = riders.copy()
    riders["bin"] = (riders.arrival_time // width).astype(int)
    averages = riders.groupby(["policy", "run_id", "bin"]).wait_time.mean()
    fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
    for policy, group in runs.groupby("policy", sort=False):
        bins = np.arange(int(np.ceil(group.end_time.max() / width)))
        if policy in averages.index.get_level_values("policy"):
            series = averages.loc[policy].groupby("bin").mean().reindex(bins)
            midpoint = (bins * width + np.minimum((bins + 1) * width, group.end_time.max())) / 2
            ax.plot(midpoint / 3600, series, marker=".", label=policy_label(policy))
    for start, rates in settings.get("arrival_schedule", [])[1:]:
        ax.axvline(start / 3600, color="0.65", ls=":", lw=1)
    ax.set(title=f"{title} • Wait by passenger arrival time",
           xlabel=f"Hours since start ({bin_minutes}-minute intervals)", ylabel="Mean wait (s)")
    if ax.get_legend_handles_labels()[0]:
        ax.legend(frameon=False)
    ax.grid(axis="y", alpha=.2)
    return fig


def make_plots(results_dir="experiment_results", bin_minutes=15):
    """Save per-scenario PNG figures and return their paths."""
    import json

    if not isinstance(bin_minutes, int) or bin_minutes < 1:
        raise ValueError("bin_minutes must be a positive integer.")
    root = Path(results_dir)
    runs = pd.read_csv(root / "runs.csv")
    comparisons = pd.read_csv(root / "policy_comparisons.csv")
    passengers = pd.read_csv(root / "passengers.csv",
                             usecols=["run_id", "arrival_time", "wait_time"])
    settings = json.loads((root / "scenarios.json").read_text())["scenarios"]
    passengers = passengers.merge(runs[["run_id", "scenario", "policy"]],
                                  on="run_id", validate="many_to_one")
    paths = []
    for index, (scenario, group) in enumerate(runs.groupby("scenario", sort=False), 1):
        title = scenario.replace("_", " ").capitalize()
        folder = root / "figures" / (str(index) + "_" + re.sub(r"[^\w-]+", "_", scenario))
        folder.mkdir(parents=True, exist_ok=True)
        paths.append(save(performance_plot(group, title), folder / "service_and_travel.png"))
        rows = comparisons.loc[comparisons.scenario == scenario]
        if not rows.empty:
            paths.append(save(paired_plot(rows, title), folder / "paired_differences.png"))
        riders = passengers.loc[passengers.scenario == scenario]
        paths.append(save(traffic_plot(riders, group, bin_minutes, title, settings[scenario]),
                          folder / "wait_by_arrival_time.png"))
    return paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot completed elevator experiments.")
    parser.add_argument("results_dir", nargs="?", default="experiment_results")
    parser.add_argument("--bin-minutes", type=int, default=15)
    args = parser.parse_args()
    for path in make_plots(args.results_dir, args.bin_minutes):
        print(path)
