"""Run python paired_comparisons.py from the elevator project directory."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t

from controllers.NearestCarController import NearestCarController
from controllers.LOOKElevatorController import LOOKElevatorController
from elevator_simulation import Simulation
from main import record_run

CONFIGURATIONS = {
    "Baseline": dict(num_elevators=8, controller_type=NearestCarController, travel_per_floor=2.5),
    "More Elevators": dict(num_elevators=10, controller_type=NearestCarController, travel_per_floor=2.5),
    "LOOK Policy": dict(num_elevators=8, controller_type=LOOKElevatorController, travel_per_floor=2.5),
    "Faster Elevators": dict(num_elevators=8, controller_type=NearestCarController, travel_per_floor=2.25),
}

BUILDING = {
    "num_floors": 30,
    "arrival_schedule": [
        (0,     [1/30] + [1/300] * 29),
        (1800,  [1/10]  + [1/300] * 29),
        (4500,  [1/30] + [1/300] * 29),
        (12600, [1/20] + [1/250] * 29),
        (16200, [1/30] + [1/300] * 29),
        (28800, [1/40] + [1/250] * 29),
        (34200, [1/50] + [1/300] * 29),
    ],
    "destination_dist": [30] + [1] * 29,
    "end_time": 36000,
    "dwell_time": 10,
    "opening_time": 1,
}


def run_paired_experiments(repetitions=30, base_seed=42):
    run_rows, elevator_rows, passenger_rows = [], [], []
    for rep in range(repetitions):
        seed = base_seed + rep * 30000
        for name, config in CONFIGURATIONS.items():
            print(f"Replication {rep + 1}: {name}", flush=True)
            num_elevators = config["num_elevators"]
            start_floors = [0] * (num_elevators - 4) + [7, 14, 21, 28]
            sim = Simulation(**BUILDING, **config, start_floors=start_floors, sim_seed=seed)
            sim.run()
            run_id = len(run_rows) + 1
            record_run(run_id, name, config["controller_type"].__name__, sim,
                       start_floors, run_rows, elevator_rows, passenger_rows)

    return pd.DataFrame(run_rows), pd.DataFrame(elevator_rows), pd.DataFrame(passenger_rows)


COLORS = {
    "Baseline": "#34465B",
    "More Elevators": "#007E79",
    "LOOK Policy": "#6950A5",
    "Faster Elevators": "#C25713",
}

# The second label describes the units of the baseline-minus-upgrade difference.
METRICS = {
    "mean_wait": ("Mean wait (s)", "Mean wait saved (s)"),
    "mean_total_time": ("Mean total time (s)", "Mean total time saved (s)"),
    "empty_floors_moved": ("Empty floors traveled per day", "Empty floors saved per day"),
    "long_wait": ("Chance of waiting over 60 s (%)", "Reduction in waits over 60 s (percentage points)"),
}


# Absolute margins of error. Time targets are seconds, long waits use percentage points.
TARGETS = {
    "mean_wait": 0.5,
    "mean_total_time": 0.5,
    "empty_floors_moved": 200,  # Fleet-wide floors per day, adjustable
    "long_wait": 0.5,
}
UPGRADES = [name for name in CONFIGURATIONS if name != "Baseline"]
PAIRED_LEVEL = 1 - 0.05 / len(UPGRADES)


def precision_figure(runs):
    """Plot cumulative paired half-widths. Estimate fixed sample sizes from pilot SDs."""
    from matplotlib.ticker import MaxNLocator

    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), layout="constrained")
    fig.suptitle(f"Precision of paired reductions  ·  {PAIRED_LEVEL:.2%} intervals per upgrade",
                 fontsize=16, weight="bold")
    summary = []
    for ax, metric in zip(axes.flat, METRICS):
        table = runs.pivot(index="sim_seed", columns="scenario", values=metric).sort_index()
        if not np.isfinite(table.to_numpy(dtype=float)).all():
            raise ValueError(f"Missing or invalid results for {metric}")
        counts = None
        if metric == "long_wait":
            counts = runs.pivot(index="sim_seed", columns="scenario", values="riders")["Baseline"]
        target = TARGETS[metric]
        if target <= 0:
            raise ValueError("Half-width targets must be positive.")
        unit = {"long_wait": "percentage points", "empty_floors_moved": "floors/day"}.get(metric, "seconds")
        n = len(table)
        # Start at five to keep very wide early intervals from flattening the plot.
        sizes = range(min(5, max(2, n - 1)), n + 1)
        for name, marker in zip(UPGRADES, ["o", "s", "^"]):
            diff = table["Baseline"] - table[name]
            widths = []
            for k in sizes:
                riders = None if counts is None else counts.iloc[:k]
                _, half = estimate(diff.iloc[:k], riders, paired=True)
                widths.append(half)
            ax.plot(sizes, widths, label=name, color=COLORS[name], marker=marker,
                    markersize=4, markevery=max(1, len(widths) // 12), lw=1.9)

            # Hold the pilot variability fixed and update the t critical value
            # for each candidate sample size. Never discard completed days.
            quantile = (1 + PAIRED_LEVEL) / 2
            scale = widths[-1] * np.sqrt(n) / t.ppf(quantile, n - 1)
            low = n
            high = max(n, int(np.ceil(n * (widths[-1] / target) ** 2)))
            while low < high:
                mid = (low + high) // 2
                if t.ppf(quantile, mid - 1) * scale / np.sqrt(mid) <= target:
                    high = mid
                else:
                    low = mid + 1
            summary.append(dict(metric=metric, upgrade=name, unit=unit, completed=n,
                                half_width=widths[-1], target=target,
                                estimated_total=low, additional=low - n))
        ax.axhline(target, color="#34465B", linestyle="--", label=f"Target = {target:g}")
        ax.set_title(METRICS[metric][1].split(" (")[0], loc="left", weight="bold", fontsize=11)
        ax.set(xlabel="Matched replications", ylabel=f"Half-width ({unit})", ylim=(0, None))
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(axis="y", alpha=.25)
        ax.legend(frameon=False, fontsize=8, ncol=2)
    return fig, pd.DataFrame(summary)


def estimate(values, counts=None, paired=False):
    """Return the estimate and its half-width across days."""
    n = len(values)
    if counts is None:
        center = values.mean()
        se = values.std(ddof=1) / np.sqrt(n)
    else:
        # Pool passenger counts. For matched days the denominator is identical
        # across configurations, so the same formula works for count differences.
        ratio = values.sum() / counts.sum()
        center = 100 * ratio
        residuals = values - ratio * counts
        se = 100 * residuals.std(ddof=1) / (np.sqrt(n) * counts.mean())
    level = PAIRED_LEVEL if paired else .95
    return center, t.ppf((1 + level) / 2, n - 1) * se


def comparison_figure(runs, paired=False):
    """Align identical seeds before subtracting the upgrade from baseline."""
    names = list(CONFIGURATIONS)
    if paired:
        names.remove("Baseline")
    fig, axes = plt.subplots(2, 2, figsize=(13, 7.5))
    fig.subplots_adjust(left=.13, right=.97, top=.81, bottom=.08, hspace=.55, wspace=.54)
    title = "Reductions relative to baseline" if paired else "Passenger service and empty travel"
    subtitle = ("Positive values favor the upgrade. Zero marks no change."
                if paired else "Lower values are better. Long waits are weighted by passenger count.")
    fig.text(.035, .945, title, size=19, weight="bold")
    interval = f"{PAIRED_LEVEL:.2%} Bonferroni intervals" if paired else "Individual 95% intervals"
    fig.text(.035, .905, f"{runs.sim_seed.nunique()} matched days  •  {interval}.  {subtitle}",
             color="#506073", size=10)

    for ax, (metric, labels) in zip(axes.flat, METRICS.items()):
        table = runs.pivot(index="sim_seed", columns="scenario", values=metric)
        counts = None
        if metric == "long_wait":
            counts = runs.loc[runs.scenario == "Baseline"].set_index("sim_seed")["riders"]
        if paired:
            ax.axvline(0, color="#8291A2", ls="--", lw=1.2)

        for y, name in enumerate(names):
            values = table["Baseline"] - table[name] if paired else table[name]
            center, half = estimate(values, counts, paired=paired)
            ax.errorbar(center, y, xerr=half, fmt="o", color=COLORS[name],
                        capsize=4, lw=2.2, markersize=7)
            ax.annotate(f"{center:+.2f}" if paired else f"{center:.2f}", (center, y),
                        xytext=(0, 9), textcoords="offset points", ha="center",
                        fontsize=9, weight="bold", color=COLORS[name])
        ax.set_yticks(range(len(names)), names)
        ax.set_ylim(len(names) - .55, -.85)
        ax.set_title(labels[int(paired)], loc="left", pad=10, weight="bold", fontsize=11)
        ax.margins(x=.16)
        ax.grid(axis="x", color="#DEE5EB")
        ax.tick_params(length=0, pad=6)
    return fig


def time_figure(riders):
    """Use 15-minute arrival bins, averaging each day's bin means equally."""
    width = 900
    riders = riders.assign(period=(riders.arrival_time // width).astype(int))
    daily = riders.groupby(["scenario", "run_id", "period"]).wait_time.mean()
    series = daily.groupby(["scenario", "period"]).mean().unstack("scenario")
    series = series.reindex(range(BUILDING["end_time"] // width))
    hours = 8 + (series.index + .5) * width / 3600

    fig, ax = plt.subplots(figsize=(11, 5.3))
    fig.subplots_adjust(left=.08, right=.98, top=.77, bottom=.14)
    fig.text(.08, .91, "Waiting time across the business day", weight="bold", size=18)
    for start, end, label in [(8.5, 9.25, "Morning"), (11.5, 12.5, "Lunch"), (16, 17.5, "Evening")]:
        ax.axvspan(start, end, color="#E9EFF4", zorder=0)
        ax.text((start + end) / 2, .96, label, transform=ax.get_xaxis_transform(),
                ha="center", va="top", color="#506073", fontsize=9)
    for name, style in zip(CONFIGURATIONS, ["-", "--", "-.", ":"]):
        ax.plot(hours, series[name], label=name, color=COLORS[name], ls=style, lw=2.3)
    ax.set_xticks(range(8, 19), [f"{h:02d}:00" for h in range(8, 19)])
    ax.set(xlim=(8, 18), xlabel="Passenger arrival time (15-minute intervals)", ylabel="Mean wait (s)")
    ax.set_ylim(0, max(1, ax.get_ylim()[1] * 1.15))
    ax.grid(axis="y", alpha=.22)
    ax.legend(ncol=4, frameon=False, loc="lower left", bbox_to_anchor=(0, 1))
    return fig


def make_plots(runs, passengers, output_dir="figures/paired"):
    """Generate report figures from the existing experiment DataFrames."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    riders = passengers[["run_id", "arrival_time", "wait_time"]].merge(
        runs[["run_id", "scenario"]], on="run_id", validate="many_to_one"
    )
    if riders.wait_time.isna().any():
        raise ValueError("Some passengers have no boarding time.")
    counts = (riders.wait_time > 60).groupby(riders.run_id).agg(["sum", "size"])
    runs = runs.join(counts.rename(columns={"sum": "long_wait", "size": "riders"}), on="run_id")
    sizes = runs.pivot(index="sim_seed", columns="scenario", values="riders")
    sizes = sizes.reindex(columns=list(CONFIGURATIONS))
    if len(sizes) < 2 or sizes.isna().any().any() or (sizes.nunique(axis=1) != 1).any():
        raise ValueError("Need at least two complete seeds with matching passenger counts.")

    with plt.rc_context({"axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#BAC5CF", "text.color": "#1D3146",
                         "axes.labelcolor": "#34465B", "axes.axisbelow": True}):
        convergence, summary = precision_figure(runs)
        summary.to_csv(output / "replication_targets.csv", index=False)
        print(summary.round(3).to_string(index=False))
        print("Estimated matched replications for all targets:", summary.estimated_total.max())
        figures = {
            "paired_convergence": convergence,
            "passenger_metrics": comparison_figure(runs),
            "paired_reductions": comparison_figure(runs, paired=True),
            "wait_by_time": time_figure(riders),
        }
        for name, fig in figures.items():
            fig.savefig(output / f"{name}.png", dpi=300, bbox_inches="tight")
            fig.savefig(output / f"{name}.pdf", bbox_inches="tight")
    print(f"Saved figures to {output.resolve()}")
    return figures


if __name__ == "__main__":
    runs, elevators, passengers = run_paired_experiments(repetitions=100, base_seed=42)
    make_plots(runs, passengers)
    plt.show()
