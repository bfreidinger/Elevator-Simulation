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
    "Faster Elevators": dict(num_elevators=8, controller_type=NearestCarController, travel_per_floor=2.0),
}

BUILDING = {
    "num_floors": 30,
    "arrival_schedule": [
        (0,     [1/30] + [1/300] * 29),
        (1800,  [1/5]  + [1/300] * 29),
        (4500,  [1/30] + [1/300] * 29),
        (12600, [1/15] + [1/200] * 29),
        (16200, [1/30] + [1/300] * 29),
        (28800, [1/50] + [1/150] * 29),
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
    "p95_wait": ("95th-percentile wait (s)", "95th-percentile wait saved (s)"),
    "mean_total_time": ("Mean total time (s)", "Mean total time saved (s)"),
    "long_wait": ("Passengers waiting over 60 s (%)", "Long-wait reduction (percentage points)"),
}


def estimate(values, counts=None, num_comparisons=1):
    """Return the estimate and its individual 95% half-width across days."""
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
    # Bonferroni correction
    alpha = 0.05
    adjusted_alpha = alpha / num_comparisons
    critical = t.ppf(1 - adjusted_alpha / 2, n - 1)

    return center, critical * se


def comparison_figure(runs, paired=False):
    """Align identical seeds before subtracting the upgrade from baseline."""
    names = list(CONFIGURATIONS)
    if paired:
        names.remove("Baseline")
    fig, axes = plt.subplots(2, 2, figsize=(12, 6.8))
    fig.subplots_adjust(left=.14, right=.97, top=.80, bottom=.09, hspace=.57, wspace=.57)
    title = "Reductions relative to baseline" if paired else "Passenger experience by configuration"
    subtitle = ("Positive values favor the upgrade. The vertical line marks zero change."
                if paired else "Lower values are better. Long waits are weighted by passenger count.")
    fig.text(.035, .93, title, size=19, weight="bold")
    fig.text(.035, .875, f"{runs.sim_seed.nunique()} matched days  •  "f"{'98.33% Bonferroni-adjusted CIs' if paired else '95% CIs'}  •  "f"{subtitle}",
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
            num_comparisons = len(CONFIGURATIONS) - 1 if paired else 1
            center, half = estimate(values, counts, num_comparisons)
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
        figures = {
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
    runs, elevators, passengers = run_paired_experiments(repetitions=30, base_seed=42)
    make_plots(runs, passengers)
    plt.show()
