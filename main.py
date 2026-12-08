import numpy as np

from elevator_simulation import Passenger, Elevator, Floor, Simulation
import elevator_simulation

#importing constants
from constants import DIRECTION_NAME, DWELL, IDLE, MOVING

#importing the controllers
from controllers.base import Controller
from controllers.SimpleElevatorController import SimpleElevatorController
from controllers.NearestCarController import NearestCarController


if __name__ == "__main__":
    trace = True  # Set to False for summary statistics only.
    # Edit the example here. Rates are passengers per second on each floor.
    # This example changes both fleet size and dispatch policy. To isolate
    # the effect of the policy, run both controllers with the same fleet size.
    for count, policy in [(2, SimpleElevatorController), (2, NearestCarController)]:
        if trace:
            print(f"\n{policy.__name__} with {count} elevator(s)")
        sim = Simulation(num_floors=10, num_elevators=count,
                         arrival_lambdas=[1/60] + [1/300] * 9,
                         destination_dist=[5, 1, 1, 1, 1, 1, 1, 1, 1, 1],
                         controller_type=policy, sim_seed=42, end_time=36000,
                        # verbose=trace
                          )
        sim.run()
        print(f"\n{count} elevator(s): {len(sim.passengers)} passengers completed")
        if sim.passengers:
            print(f"Mean wait: {np.mean([p.wait_time for p in sim.passengers]):.2f} s")
            print(f"Mean total time: {np.mean([p.total_time for p in sim.passengers]):.2f} s")
        # Utilization counts travel and door time over the full observation
        # period, including time spent finishing trips after arrivals stop.
        duration = max(sim.end_time, sim.time)
        for car in sim.elevator_list:
            utilization = car.busy_time / duration if duration else 0
            print(f"Car {car.id}: {utilization:.1%} busy, {car.floors_moved} floors moved"
                  f" ({car.empty_floors_moved} empty)")