from collections import Counter


import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
from plots import plot_ci, plot_over_time , plot_convergence

from controllers.NearestCarController import NearestCarController
from controllers.SimpleElevatorController import SimpleElevatorController
from controllers.ZoningController import ZonedElevatorController
from controllers.LOOKElevatorController import LOOKElevatorController
from controllers.ModesController import ModesController

from elevator_simulation import DWELL_TIME, Simulation

from analysis import compute_confidence_intervals, add_t_interval , build_comparisons

POLICIES = [
    NearestCarController,
    SimpleElevatorController,
    # LOOKElevatorController,
]

# Arrival rates are passengers per second. Floor 0 is the ground floor.
SCENARIOS = {
    "baseline": dict(
        num_floors=10,
        num_elevators=2,
        start_floors=[0, 0],
        arrival_schedule=[
            (0, [1/60] + [1/300] * 9),
        ],
        destination_dist=[10] + [1] * 9,
        end_time=36000,
        dwell_time=DWELL_TIME,
        opening_time=1,
    ),

    # "rush_hour": dict(
    #     num_floors=10,
    #     num_elevators=2,
    #     start_floors=[0, 0],
    #     arrival_schedule=[
    #         (0,     [1/60] + [1/300] * 9),   # 8:00: quiet morning
    #         (1800,  [1/10] + [1/300] * 9),   # 8:30: morning rush
    #         (4500,  [1/60] + [1/300] * 9),   # 9:15: quiet again
    #         (12600, [1/20] + [1/200] * 9),   # 11:30: lunch starts
    #         (16200, [1/60] + [1/300] * 9),   # 12:30: lunch ends
    #         (28800, [1/100] + [1/100] * 9),  # 4:00: afternoon rush
    #         (34200, [1/100] + [1/300] * 9),  # 5:30: traffic slows
    #     ],
    #     destination_dist=[10] + [1] * 9,
    #     end_time=36000,
    # ),

    # "big_building_12e": dict(
    #     num_floors=30,
    #     num_elevators=12,
    #     start_floors=[0] * 8 + [7, 14, 21, 28],
    #     arrival_schedule=[
    #         (0,     [1/30] + [1/300] * 29),   # 8:00: quiet morning
    #         (1800,  [1/5] + [1/300] * 29),    # 8:30: morning rush
    #         (4500,  [1/30] + [1/300] * 29),   # 9:15: quiet again
    #         (12600, [1/15] + [1/200] * 29),   # 11:30: lunch starts
    #         (16200, [1/30] + [1/300] * 29),   # 12:30: lunch ends
    #         (28800, [1/50] + [1/150] * 29),  # 4:00: afternoon rush
    #         (34200, [1/50] + [1/300] * 29),  # 5:30: traffic slows
    #     ],
    #     destination_dist=[30] + [1] * 29,
    #     end_time=36000,
    # ),

    # "big_building_14e": dict(
    #         num_floors=30,
    #         num_elevators=14,
    #         start_floors=[0] * 10 + [7, 14, 21, 28],
    #         arrival_schedule=[
    #             (0,     [1/30] + [1/300] * 29),   # 8:00: quiet morning
    #             (1800,  [1/5] + [1/300] * 29),    # 8:30: morning rush
    #             (4500,  [1/30] + [1/300] * 29),   # 9:15: quiet again
    #             (12600, [1/15] + [1/200] * 29),   # 11:30: lunch starts
    #             (16200, [1/30] + [1/300] * 29),   # 12:30: lunch ends
    #             (28800, [1/50] + [1/150] * 29),  # 4:00: afternoon rush
    #             (34200, [1/50] + [1/300] * 29),  # 5:30: traffic slows
    #         ],
    #         destination_dist=[30] + [1] * 29,
    #         end_time=36000,
    #     ),
}

COMPARISON_METRICS = [
    "mean_wait",
    "p95_wait",
    "mean_ride_time",
    "mean_total_time",
    "floors_moved",
    "empty_floors_moved",
    "empty_floors_per_100_passengers",
]


def record_run(
    run_id, scenario, policy, sim, start_floors,
    run_rows, elevator_rows, passenger_rows
):
    # Include time spent finishing trips after new arrivals stop.
    duration = max(sim.end_time, sim.time)
    passengers_served = Counter(p.car_id for p in sim.passengers)

    for car in sim.elevator_list:
        utilization = car.busy_time / duration if duration else 0

        empty_share = (
            car.empty_floors_moved / car.floors_moved
            if car.floors_moved else None
        )

        elevator_rows.append({
            "run_id": run_id,
            "car_id": car.id,
            "start_floor": start_floors[car.id],
            "busy_time": car.busy_time,
            "utilization": utilization,
            "floors_moved": car.floors_moved,
            "empty_floors_moved": car.empty_floors_moved,
            "empty_floor_share": empty_share,
            "passengers_served": passengers_served[car.id],
        })

    waits = []
    ride_times = []
    total_times = []

    for passenger in sim.passengers:
        ride_time = passenger.termination_time - passenger.board_time

        waits.append(passenger.wait_time)
        ride_times.append(ride_time)
        total_times.append(passenger.total_time)

        passenger_rows.append({
            "run_id": run_id,
            "passenger_id": passenger.id,
            "car_id": passenger.car_id,
            "origin": passenger.origin,
            "destination": passenger.destination,
            "arrival_time": passenger.arrival_time,
            "board_time": passenger.board_time,
            "termination_time": passenger.termination_time,
            "wait_time": passenger.wait_time,
            "ride_time": ride_time,
            "total_time": passenger.total_time,
        })

    count = len(sim.passengers)
    floors_moved = sum(car.floors_moved for car in sim.elevator_list)
    empty_floors = sum(car.empty_floors_moved for car in sim.elevator_list)

    run_rows.append({
        "run_id": run_id,
        "scenario": scenario,
        "policy": policy,
        "sim_seed": sim.seed,
        "num_elevators": len(sim.elevator_list),
        "end_time": sim.end_time,
        "final_time": sim.time,
        "duration": duration,
        "passengers_completed": count,
        "mean_wait": np.mean(waits) if count else None,
        "p95_wait": np.percentile(waits, 95) if count else None,
        "mean_ride_time": np.mean(ride_times) if count else None,
        "mean_total_time": np.mean(total_times) if count else None,
        "floors_moved": floors_moved,
        "empty_floors_moved": empty_floors,
        "empty_floors_per_100_passengers": (
            100 * empty_floors / count if count else None
        ),
    })






def run_experiments(
    scenarios, controller_types, repetitions=30, base_seed=42
):
    """Run each policy on the same demand and return four DataFrames."""
    controller_types = list(controller_types)

    # Fill in defaults for scenarios that do not specify these settings.
    scenarios = {
        name: {
            "start_floors": [0] * settings["num_elevators"],
            "dwell_time": DWELL_TIME,
            "opening_time": 1,
            **settings,
        }
        for name, settings in scenarios.items()
    }

    # Leave enough space between seeds for each floor's random streams.
    max_floors = max(
        settings["num_floors"] for settings in scenarios.values()
    )
    seed_step = 1000 * max(2, max_floors)
    seeds = range(
        base_seed,
        base_seed + repetitions * seed_step,
        seed_step,
    )

    run_rows = []
    elevator_rows = []
    passenger_rows = []

    for scenario, settings in scenarios.items():
        for seed in seeds:
            for controller_type in controller_types:
                policy = controller_type.__name__

                sim = Simulation(
                    **settings,
                    controller_type=controller_type,
                    sim_seed=seed,
                )

                start_floors = [
                    car.floor for car in sim.elevator_list
                ]

                sim.run()

                run_id = len(run_rows) + 1
                record_run(
                    run_id, scenario, policy, sim, start_floors,
                    run_rows, elevator_rows, passenger_rows,
                )

    runs = pd.DataFrame(run_rows)
    elevators = pd.DataFrame(elevator_rows)
    passengers = pd.DataFrame(
        passenger_rows,
        columns=[
            "run_id",
            "passenger_id",
            "car_id",
            "origin",
            "destination",
            "arrival_time",
            "board_time",
            "termination_time",
            "wait_time",
            "ride_time",
            "total_time",
        ],
    )

    comparisons = build_comparisons(COMPARISON_METRICS ,runs)

    return runs, elevators, passengers, comparisons

if __name__ == "__main__":
    runs, elevators, passengers, comparisons = run_experiments(
        SCENARIOS,
        POLICIES,
        repetitions=30,
        base_seed=42,
    )
        # Calculate percentage waiting over one minute
    long_waits = (
        (passengers["wait_time"] > 60)
        .groupby(passengers["run_id"])
        .mean() * 100
    )

    runs["pct_wait_over_60s"] = runs["run_id"].map(long_waits)

    # Add metric after simulation
    metrics = COMPARISON_METRICS + ["pct_wait_over_60s"]

    # Rebuild comparisons with additional metric
    comparisons = build_comparisons(metrics, runs)

    # Compute confidence intervals
    policy_cis, difference_cis = compute_confidence_intervals(
        metrics, runs, comparisons, confidence=0.95
    )

    # Plot convergence
    fig = plot_convergence(
        runs, metrics, confidence=0.95, target=5
    )

    plt.show()

    
    # waits = policy_cis[policy_cis.metric == "mean_wait"]
    # plt.errorbar(waits["mean"], waits["scenario"], xerr=waits["half_width"], fmt="o", capsize=6)
    # plt.xlabel("Mean wait (s)")
    # plt.title("Nearest Car • 95% CI for mean wait")
    # plt.show()



    # Verify passenger arrival distributions
    arrivals = passengers.merge(
        runs[["run_id", "scenario", "policy", "sim_seed"]],
        on="run_id"
    )

    for scenario, settings in SCENARIOS.items():

        print(f"\nArrival Distribution: {scenario}")

        data = arrivals[arrivals["scenario"] == scenario]

        # Use one policy since all policies receive identical arrivals
        data = data[data["policy"] == data["policy"].iloc[0]]

        # Calculate observed arrivals by floor
        counts = data["origin"].value_counts().reindex(
            range(settings["num_floors"]), fill_value=0
        )

        repetitions = runs.loc[
            runs["scenario"] == scenario, "sim_seed"
        ].nunique()

        # Calculate theoretical expected arrivals by floor
        expected = np.zeros(settings["num_floors"])
        schedule = settings["arrival_schedule"]

        for i, (start, rates) in enumerate(schedule):
            if i + 1 < len(schedule):
                end = schedule[i + 1][0]
            else:
                end = settings["end_time"]

            expected += np.array(rates) * (end - start)

        # Compare observed and theoretical distributions
        summary = pd.DataFrame({
            "Total Arrivals": counts,
            "Avg per Run": counts / repetitions,
            "Expected per Run": expected,
            "Observed %": 100 * counts / counts.sum(),
            "Expected %": 100 * expected / expected.sum()
        })

        print(summary.round(2).to_string())
        print(f"\nAverage total arrivals: {counts.sum() / repetitions:.2f}")
        print(f"Expected total arrivals: {expected.sum():.2f}")
        # Statistical verification of Poisson arrivals
        observed_mean = counts.sum() / repetitions
        expected_mean = expected.sum()

        se = np.sqrt(expected_mean / repetitions)
        z = (observed_mean - expected_mean) / se
        p_value = 2 * stats.norm.sf(abs(z))

        print(f"\nStandard Error: {se:.3f}")
        print(f"Z-score: {z:.3f}")
        print(f"P-value: {p_value:.6f}")
        print(f"Expected 95% range: "
            f"({expected_mean - 1.96*se:.2f}, "
            f"{expected_mean + 1.96*se:.2f})")
    
