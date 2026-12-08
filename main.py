import argparse
import csv
import json
from collections import Counter
from itertools import combinations
from pathlib import Path
from statistics import mean, stdev
from tempfile import TemporaryDirectory

import numpy as np
from scipy.stats import t

from controllers.NearestCarController import NearestCarController
from controllers.SimpleElevatorController import SimpleElevatorController
from controllers.ZoningController import ZonedElevatorController
from elevator_simulation import CAPACITY, DWELL_TIME, TRAVEL_PER_FLOOR, Simulation

from plots import make_plots


# Add a controller class here to include it in every scenario.
POLICIES = [SimpleElevatorController, NearestCarController,ZonedElevatorController]

# Rates are passengers per second on each floor. Floor 0 is the ground floor.
SCENARIOS = {
    "baseline": dict(num_floors=10, num_elevators=2, start_floors=[0, 0],
                     arrival_schedule=[(0, [1/60] + [1/300] * 9)],
                     destination_dist=[10] + [1] * 9, end_time=36000,
                     dwell_time=DWELL_TIME, opening_time=1),

    "rush_hour": dict(num_floors=10, num_elevators=2, start_floors=[0, 0],
                  arrival_schedule=[          # (start_time, per-floor rates)
                      (0,     [1/60] + [1/300] * 9),   # 8:00 -- quiet morning, slow trickle of people arriving
                      (1800,  [1/10] + [1/300] * 9),   # 8:30 -- arrival rates increase, people getting to work
                      (4500,  [1/60] + [1/300] * 9),   # 9:15 -- arrival rates back to trickle, people are here
                      (12600, [1/20] + [1/200]  * 9),  # 11:30 -- lunch time starts, two way traffic increases
                      (16200, [1/60] + [1/300] * 9),   # 12:30 -- lunch time ends, back to standard quiet traffic
                      (28800, [1/100] + [1/100] * 9),  # 4:00 -- traffic downwards increases, going up decreases
                      (34200, [1/100] + [1/300] * 9),  # 5:30 -- demands cool back down, low traffic as most are gone
                  ],
                  destination_dist=[10] + [1] * 9, end_time=36000),

    "big_building_rush_hour" : dict(num_floors=30, num_elevators=8, start_floors=[0,0,0,0,7,14,21,28],
                    arrival_schedule=[          # (start_time, per-floor rates)
                      (0,     [1/30] + [1/300] * 29),   # 8:00 -- quiet morning, slow trickle of people arriving
                      (1800,  [1/5] + [1/300] * 29),   # 8:30 -- arrival rates increase, people getting to work
                      (4500,  [1/30] + [1/300] * 29),   # 9:15 -- arrival rates back to trickle, people are here
                      (12600, [1/15] + [1/200]  * 29),  # 11:30 -- lunch time starts, two way traffic increases
                      (16200, [1/30] + [1/300] * 29),   # 12:30 -- lunch time ends, back to standard quiet traffic
                      (28800, [1/50] + [1/100] * 29),  # 4:00 -- traffic downwards increases, going up decreases
                      (34200, [1/50] + [1/300] * 29),  # 5:30 -- demands cool back down, low traffic as most are gone
                  ],
                  destination_dist=[10] + [1] * 29, end_time=36000),
}

COMPARISON_METRICS = (
    "mean_wait", "p95_wait", "mean_ride_time", "mean_total_time",
    "floors_moved", "empty_floors_moved", "empty_floors_per_100_passengers",
)


def record_run(run_id, scenario, policy, sim, start_floors, runs, elevators, passengers):
    # Include the time spent finishing trips after new arrivals stop.
    duration = max(sim.end_time, sim.time)
    passengers_served = Counter(passenger.car_id for passenger in sim.passengers)
    for car in sim.elevator_list:
        utilization = car.busy_time / duration if duration else 0
        empty_share = car.empty_floors_moved / car.floors_moved if car.floors_moved else None
        elevators.writerow((run_id, car.id, start_floors[car.id], car.busy_time,
                            utilization, car.floors_moved, car.empty_floors_moved,
                            empty_share, passengers_served[car.id]))

    waits, ride_times, total_times = [], [], []
    for passenger in sim.passengers:
        ride_time = passenger.termination_time - passenger.board_time
        waits.append(passenger.wait_time)
        ride_times.append(ride_time)
        total_times.append(passenger.total_time)
        passengers.writerow((run_id, passenger.id, passenger.car_id, passenger.origin,
                             passenger.destination, passenger.arrival_time, passenger.board_time,
                             passenger.termination_time, passenger.wait_time, ride_time,
                             passenger.total_time))

    empty_floors = sum(car.empty_floors_moved for car in sim.elevator_list)
    count = len(sim.passengers)
    row = dict(run_id=run_id, scenario=scenario, policy=policy, sim_seed=sim.seed,
               num_elevators=len(sim.elevator_list), end_time=sim.end_time,
               final_time=sim.time, duration=duration, passengers_completed=count,
               mean_wait=mean(waits) if count else None,
               p95_wait=np.percentile(waits, 95) if count else None,
               mean_ride_time=mean(ride_times) if count else None,
               mean_total_time=mean(total_times) if count else None,
               floors_moved=sum(car.floors_moved for car in sim.elevator_list),
               empty_floors_moved=empty_floors,
               empty_floors_per_100_passengers=100 * empty_floors / count if count else None)
    runs.writerow(row)
    return row


def write_comparisons(path, results, scenarios, policies, seeds):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("scenario", "policy_a", "policy_b", "metric", "matched_runs",
                         "mean_difference_b_minus_a", "std_difference"))
        for scenario in scenarios:
            for policy_a, policy_b in combinations(policies, 2):
                pairs = [(results[scenario, seed, policy_a], results[scenario, seed, policy_b])
                         for seed in seeds]
                for metric in COMPARISON_METRICS:
                    # Skip undefined metrics, such as mean wait in a run with no riders.
                    differences = [b[metric] - a[metric] for a, b in pairs
                                   if a[metric] is not None and b[metric] is not None]
                    writer.writerow((scenario, policy_a, policy_b, metric, len(differences),
                                     mean(differences) if differences else None,
                                     stdev(differences) if len(differences) > 1 else None))


def run_experiments(scenarios, controller_types, repetitions, base_seed, output_dir):
    """Run every policy on the same demand for each scenario and seed."""
    controller_types = list(controller_types)
    policies = [controller_type.__name__ for controller_type in controller_types]
    if not scenarios or not policies:
        raise ValueError("Provide at least one scenario and one policy.")
    if len(set(policies)) != len(policies):
        raise ValueError("Policy class names must be unique.")
    if repetitions < 1 or base_seed < 0:
        raise ValueError("Provide at least one repetition and a nonnegative seed.")

    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {output_dir}")

    # Each floor uses its own seeds within a run. Leave room between runs so
    # one run's arrival or destination seeds never overlap the next run's.
    seed_step = 1000 * max(2, max(settings["num_floors"] for settings in scenarios.values()))
    seeds = range(base_seed, base_seed + repetitions * seed_step, seed_step)
    scenarios = {name: dict(start_floors=[0] * settings["num_elevators"],
                            dwell_time=DWELL_TIME, opening_time=1) | settings
                 for name, settings in scenarios.items()}

    results = {}
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    # Stage the tables so a failed simulation does not leave partial results.
    with TemporaryDirectory(dir=output_dir.parent) as temp_dir:
        staging = Path(temp_dir)
        with (
            (staging / "runs.csv").open("w", newline="", encoding="utf-8") as run_file,
            (staging / "elevators.csv").open("w", newline="", encoding="utf-8") as car_file,
            (staging / "passengers.csv").open("w", newline="", encoding="utf-8") as rider_file,
        ):
            runs = csv.DictWriter(run_file, ("run_id", "scenario", "policy", "sim_seed",
                                           "num_elevators", "end_time", "final_time", "duration",
                                           "passengers_completed", *COMPARISON_METRICS))
            runs.writeheader()
            elevators = csv.writer(car_file)
            elevators.writerow(("run_id", "car_id", "start_floor", "busy_time", "utilization",
                                "floors_moved", "empty_floors_moved", "empty_floor_share",
                                "passengers_served"))
            passengers = csv.writer(rider_file)
            passengers.writerow(("run_id", "passenger_id", "car_id", "origin", "destination",
                                 "arrival_time", "board_time", "termination_time", "wait_time",
                                 "ride_time", "total_time"))

            for scenario, settings in scenarios.items():
                for seed in seeds:
                    for controller_type in controller_types:
                        policy = controller_type.__name__
                        sim = Simulation(**settings, controller_type=controller_type, sim_seed=seed)
                        start_floors = [car.floor for car in sim.elevator_list]
                        sim.run()
                        run_id = len(results) + 1
                        results[scenario, seed, policy] = record_run(
                            run_id, scenario, policy, sim, start_floors, runs, elevators, passengers)

        write_comparisons(staging / "policy_comparisons.csv", results, scenarios, policies, seeds)
        settings = dict(capacity=CAPACITY, travel_per_floor=TRAVEL_PER_FLOOR,
                        scenarios=scenarios)
        (staging / "scenarios.json").write_text(json.dumps(settings, indent=2) + "\n",
                                                encoding="utf-8")
        output_dir.mkdir()
        for path in staging.iterdir():
            path.rename(output_dir / path.name)

    return len(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare elevator policies across repeated simulations.")
    parser.add_argument("--repetitions", type=int, default=30, help="Runs per policy and scenario")
    parser.add_argument("--seed", type=int, default=42, help="First simulation seed")
    parser.add_argument("--output", type=Path, default=Path("experiment_results"),
                        help="New directory for the result tables")
    args = parser.parse_args()

    try:
        count = run_experiments(SCENARIOS, POLICIES, args.repetitions, args.seed, args.output)
    except (FileExistsError, ValueError) as error:
        parser.error(str(error))
    print(f"Saved {count} runs to {args.output}")
    make_plots(args.output)



