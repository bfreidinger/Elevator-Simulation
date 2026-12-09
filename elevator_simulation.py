import heapq
from abc import ABC, abstractmethod
from collections import deque

import numpy as np
import math

#importing constants
from constants import DIRECTION_NAME, DWELL, IDLE, MOVING

#importing the controllers
from controllers.base import Controller
from controllers.SimpleElevatorController import SimpleElevatorController
from controllers.NearestCarController import NearestCarController


# PARAMETERS
CAPACITY = 15
TRAVEL_PER_FLOOR = 2.5  # seconds
DWELL_TIME = 10 # seconds



# One object represents a single passenger, stores their id, origin + destination (for routing), arrival + departure time for statistics. All times are in seconds
class Passenger:
    def __init__(self, id, arrival_time, origin, destination):
        if origin == destination:
            raise ValueError("A passenger must travel to a different floor.")
        self.id = id
        self.arrival_time = arrival_time
        self.origin = origin
        self.destination = destination
        self.direction = 1 if destination > origin else -1
        # Arrival is known at generation time. Boarding and drop-off times become
        # known only when the relevant door-opening events occur.
        self.board_time = None
        self.termination_time = None
        self.car_id = None

    @property
    def wait_time(self):
        if self.board_time is not None:
            return self.board_time - self.arrival_time

    @property
    def total_time(self):
        # Total time includes both waiting in the hall and riding in the car.
        if self.termination_time is not None:
            return self.termination_time - self.arrival_time


# The car stores its physical state and counters for performance measures. Simulation schedules its
# movement and the controller chooses its next action.
class Elevator:
    def __init__(self, start_floor, id):
        self.id = id
        self.floor = start_floor
        self.capacity = CAPACITY
        self.direction = 0
        self.status = IDLE
        self.passengers = []
        # During travel, floor is the last floor reached and next_floor is the adjacent floor the car will reach at the end of this travel interval.
        self.next_floor = None
        self.busy_since = None
        self.busy_time = 0
        self.floors_moved = 0
        self.empty_floors_moved = 0

    @property
    def at_capacity(self):
        return len(self.passengers) >= self.capacity

    @property
    def car_calls(self):
        # This is the set of floors that the elevator currently is due to visit
        return {p.destination for p in self.passengers}

    # Called once when a one-floor trip finishes, before anyone boards or exits, mostly to update trackers.
    def step(self):
        self.floor = self.next_floor
        self.next_floor = None
        self.floors_moved += 1
        if not self.passengers:
            self.empty_floors_moved += 1

    # This is the function that handles the logic from the elevator's perspective during DOORS_OPEN event
    def board(self, passenger_queue, time):
        boarded = []
        # Board the car FIFO from the queue. If the car fills up, everyoneb left in this directional queue keeps their place for a later pickup.
        while passenger_queue and not self.at_capacity:
            passenger = passenger_queue.popleft()
            passenger.board_time = time
            passenger.car_id = self.id
            self.passengers.append(passenger)
            boarded.append(passenger)

        # Return the list of passengers who boarded
        return boarded

    # This is another helper function during DOORS_OPEN that handles deboarding passengers.
    def deboard(self, time):
        # Collect all riders getting off before removing anyone from the onboard list.
        deboarded = [p for p in self.passengers if p.destination == self.floor]
        for passenger in deboarded:
            self.passengers.remove(passenger)
            passenger.termination_time = time
        return deboarded

    # This is a helper to update the status of an elevator (IDLE vs. not) for performance measures.
    def update_status(self, new_status, time):
        was_idle = self.status == IDLE
        now_idle = new_status == IDLE
        if was_idle and not now_idle:      # becoming busy: start the clock
            self.busy_since = time
        elif not was_idle and now_idle:    # becoming free: stop the clock
            self.busy_time += time - self.busy_since
            self.busy_since = None
        self.status = new_status


# A floor object that contains its number in the building and two FIFO queues:
#  one for passengers going up and one for passengers going down.
class Floor:
    def __init__(self, number):
        self.number = number
        self.queues = {1: deque(), -1: deque()}

    def has_call(self, direction):
        return bool(self.queues[direction])

    def add(self, passenger):
        self.queues[passenger.direction].append(passenger)


# Simulation owns the clock and the event calendar. Each event changes
# the state at one instant and can schedule work that finishes later.
class Simulation:
    def __init__(self, num_floors, num_elevators, arrival_schedule, destination_dist,
                 controller_type, sim_seed, end_time, dwell_time=DWELL_TIME, opening_time=1,travel_per_floor=TRAVEL_PER_FLOOR,
                 verbose=False, start_floors=None):
        if start_floors is None:
            start_floors = [0] * num_elevators
        # Split the schedule into a vector of start times and a (segments x floors) matrix of rates.
        self.schedule_starts = np.array([start for start, _ in arrival_schedule], dtype=float)
        self.schedule_rates = np.array([rates for _, rates in arrival_schedule], dtype=float)
        self.destination_dist = np.asarray(destination_dist, dtype=float)
        self.time = 0
        self.travel_per_floor = travel_per_floor
        self.seed = sim_seed
        self.end_time = end_time
        self.opening_time = opening_time
        self.dwell_time = dwell_time  # time from fully open until fully closed
        self.floors = [Floor(i) for i in range(num_floors)]
        self.elevator_list = [Elevator(floor, i) for i, floor in enumerate(start_floors)]
        self.controller = controller_type(self.floors, self.elevator_list)
        self.verbose = verbose
        if verbose:
            self.controller.trace = self.trace
        self.events = []
        self.event_id = 0
        self.passengers = []
        self.arrivals_by_floor = []  # absolute arrival times, in seconds
        self.destinations_by_floor = []
        # Generate demand before dispatch begins. Reusing the seed and inputs
        # gives both policies identical arrival times and destinations.
        for i in range(num_floors):
            seed = sim_seed + 1000 * i
            floor_schedule = list(zip(self.schedule_starts, self.schedule_rates[:, i]))
            times = self.generate_arrival(floor_schedule, end_time, seed)
            self.arrivals_by_floor.append(times)
            # Use a separate random stream for destinations on this floor.
            destinations = self.generate_destinations(i, seed + 500)
            self.destinations_by_floor.append(destinations)
            for time, destination in zip(times, destinations):
                passenger = Passenger(len(self.passengers), time, i, int(destination))
                self.passengers.append(passenger)
                self.schedule_event(time, self.floor_arrival, self.floors[i], passenger)

    @staticmethod
    def generate_arrival(schedule, end_time, seed):
        """schedule: sorted list of (start_time, rate) for one floor, starting at 0."""
        times = []
        rng = np.random.default_rng(seed)
        starts = [start for start, _ in schedule]
        rates = [rate for _, rate in schedule]
        time, i = 0.0, 0
        while True:
            segment_end = starts[i + 1] if i + 1 < len(starts) else math.inf
            gap = rng.exponential(1 / rates[i]) if rates[i] > 0 else math.inf
            if time + gap < segment_end:      # arrival lands inside this segment
                time += gap
                if time >= end_time:
                    break
                times.append(time)
            elif segment_end >= end_time:     # no more segments before the end
                break
            else:                             # discard the draw, restart at the breakpoint
                time, i = segment_end, i + 1
        return times

    @staticmethod
    def rescale_dist(floor, prob_dist):
        weights = np.array(prob_dist, dtype=float, copy=True)
        # Exclude the origin, then divide by the remaining total so the other
        # destination probabilities sum to one.
        weights[floor] = 0
        if weights.sum() == 0:
            raise ValueError(f"No possible destination from floor {floor}.")
        return weights / weights.sum()

    def generate_destinations(self, floor, seed):
        if not self.arrivals_by_floor[floor]:
            return []
        probabilities = self.rescale_dist(floor, self.destination_dist)
        rng = np.random.default_rng(seed)
        return rng.choice(len(self.floors), size=len(self.arrivals_by_floor[floor]),
                          p=probabilities)

    def trace(self, message):
        print(f"[{self.time:9.3f} s] {message}")

    def schedule_event(self, time, function, *args):
        # Store the callback and its arguments for later. The earliest time wins;
        # event_id breaks exact ties in insertion order at the same clock time.
        heapq.heappush(self.events, (time, self.event_id, function, args))
        self.event_id += 1

    def run(self):
        # Jump to the next event. end_time cuts off new arrivals, so existing
        # riders may finish their trips after that time.
        while self.events:
            self.time, _, function, args = heapq.heappop(self.events)
            self.controller.now = self.time 
            function(*args)
        if any(p.termination_time is None for p in self.passengers):
            raise RuntimeError("Event calendar emptied with passengers still waiting or riding.")

    def floor_arrival(self, floor, passenger):
        floor.add(passenger)
        if self.verbose:
            self.trace(f"CALL passenger {passenger.id}: floor {floor.number} to "
                       f"{passenger.destination}, {DIRECTION_NAME[passenger.direction]}, "
                       f"{len(floor.queues[passenger.direction])} waiting in this direction")
        self.dispatch_idle()

    # Only stationary cars ready for a decision are polled. A moving car gets its next chance when its scheduled floor-arrival event fires.
    def dispatch_idle(self):
        for car in self.elevator_list:
            if car.status == IDLE:
                self.instruct_car(car)

    def instruct_car(self, elevator):
        """Ask the controller what this stationary car should do, then carry it out.

        MOVE starts a one-floor trip. OPEN starts a door cycle and announces which
        direction riders may board. WAIT does nothing: the car stays idle until a
        later event calls dispatch_idle again.
        """
        action, direction = self.controller.next_action(elevator)
        if self.verbose:
            self.trace(f"DECIDE car {elevator.id} at floor {elevator.floor}: "
                       f"{action} {DIRECTION_NAME[direction]}, onboard={len(elevator.passengers)}")
        if action == "WAIT" and direction == 0:
            elevator.direction = 0  # a parked car has no direction
        elif action == "MOVE" and direction in (-1, 1):
            self.move_elevator(elevator, direction)
        elif action == "OPEN" and direction in (-1, 1):
            self.open_doors(elevator, direction)
        else:
            raise ValueError(f"Controller returned an invalid action: {(action, direction)}")

    def open_doors(self, elevator, direction):
        # The car's direction becomes the boarding direction: only riders going
        # this way board, and if anyone is aboard when the doors close, the car
        # continues this way.
        elevator.direction = direction
        elevator.update_status(DWELL, self.time)
        self.schedule_event(self.time + self.opening_time, self.doors_open,
                            self.floors[elevator.floor], elevator, direction)

    def move_elevator(self, elevator, direction):
        next_floor = elevator.floor + direction
        if not 0 <= next_floor < len(self.floors):
            raise ValueError(f"Car {elevator.id} tried to leave the building.")
        elevator.direction = direction
        if self.verbose:
            self.trace(f"MOVE car {elevator.id}: floor {elevator.floor} to {next_floor}, "
                       f"arrival due at {self.time + self.travel_per_floor:.3f} s")
        elevator.next_floor = next_floor
        elevator.update_status(MOVING, self.time)
        self.schedule_event(self.time + self.travel_per_floor, self.elevator_arrival, elevator)

    def elevator_arrival(self, elevator):
        # Finish the trip before asking for a decision at this floor. If the car
        # moves again immediately, zero simulated seconds pass while it is idle.
        elevator.step()
        if self.verbose:
            self.trace(f"ARRIVE car {elevator.id} at floor {elevator.floor}")
        elevator.update_status(IDLE, self.time)
        self.dispatch_idle()

    def doors_open(self, floor, elevator, direction):
        # Doors are fully open now. Let riders off first so the vacated seats
        # are available to the queue for the announced direction.
        if self.verbose:
            self.trace(f"DOORS OPEN car {elevator.id} at floor {floor.number}, "
                       f"boarding {DIRECTION_NAME[direction]}")
        deboarded = elevator.deboard(self.time)
        # Board once at this instant. Someone arriving later during dwell joins
        # the queue for a subsequent boarding event.
        boarded = elevator.board(floor.queues[direction], self.time)
        if self.verbose:
            for rider in deboarded:
                self.trace(f"EXIT passenger {rider.id} from car {elevator.id} at floor "
                           f"{floor.number}, total time={rider.total_time:.3f} s")
            for rider in boarded:
                self.trace(f"BOARD passenger {rider.id} in car {elevator.id} for floor "
                           f"{rider.destination}, wait={rider.wait_time:.3f} s")
            self.trace(f"LOAD car {elevator.id}: {len(elevator.passengers)}/{elevator.capacity}, "
                       f"{len(floor.queues[direction])} still waiting {DIRECTION_NAME[direction]}")
        self.schedule_event(self.time + self.dwell_time, self.doors_close, elevator)
        self.dispatch_idle()

    # With riders aboard, honor the announced direction for one floor. An
    # empty car can immediately reconsider the remaining hall calls.
    def doors_close(self, elevator):
        if self.verbose:
            self.trace(f"DOORS CLOSED car {elevator.id} at floor {elevator.floor}")
        if elevator.passengers:
            self.move_elevator(elevator, elevator.direction)
        else:
            elevator.update_status(IDLE, self.time)
            self.dispatch_idle()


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
