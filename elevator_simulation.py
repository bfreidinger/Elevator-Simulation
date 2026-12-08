import heapq
from abc import ABC, abstractmethod
from collections import deque

import numpy as np


# PARAMETERS
CAPACITY = 15
TRAVEL_PER_FLOOR = 2  # seconds
DWELL_TIME = 10 # seconds
IDLE, MOVING, DWELL = 0, 1, 2 # encodings for representing the states of an elevator
DIRECTION_NAME = {-1: "down", 0: "idle", 1: "up"}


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
        # During travel, floor is the last floor reached and next_floor is the
        # adjacent floor the car will reach at the end of this travel interval.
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


# A floor object that contains its number in the building and two FIFO queues: one for passengers going up and one for passengers going down.
class Floor:
    def __init__(self, number):
        self.number = number
        self.queues = {1: deque(), -1: deque()}

    def has_call(self, direction):
        return bool(self.queues[direction])

    def add(self, passenger):
        self.queues[passenger.direction].append(passenger)


# This is an abstract class that all policies will inherit from. It has fields for the floors and elevators so it can view the state of the system (but NOT the size of queues).
class Controller(ABC):
    def __init__(self, floors, elevators):
        self.floors = floors
        self.elevators = elevators
        self.trace = None # set by simulation when verbose to see events with timestamps

    @abstractmethod
    def next_action(self, elevator):
        """Return ('MOVE', direction), ('OPEN', direction), or ('WAIT', 0)."""


class SimpleElevatorController(Controller):
    """First-available dispatching: each empty car serves one hall call at a time.

    Assigning calls to cars
        A car is available when it is idle, empty and has no assignment.
        Each oldest uncovered call goes to the first available car in fleet
        order (lowest index), and a car gets at most one call each time
        assignments are made. A call is covered, and therefore skipped, if
        another car is already assigned to it or a car has its doors open
        at that floor for that direction.

    Empty car with an assignment
        Travels straight to the assigned floor without stopping and opens
        its doors for the requested direction, so it may go up to floor 9
        to collect riders heading down. It keeps the assignment until it
        arrives, even if newer or closer calls appear, and drops it early
        only if another car has already emptied that queue.

    Empty car without an assignment
        Waits where it is until a new event triggers another decision.

    Car with riders
        Keeps moving in its riders' direction and never reverses until it is
        empty. It stops at every floor a rider is going to, and boards
        anyone waiting there in its direction (even if another car has been
        assigned to that call). Between drop-offs it also stops for waiting
        riders going its way, if it has room and no other car holds that call.
    """
    PICK_RULE = "first available"  # label shown in the trace

    def __init__(self, floors, elevators):
        super().__init__(floors, elevators)
        self.assignments = {}  # Elevator -> (floor number, boarding direction)

    # --------------- Call Assignments ----------------------

    def assign_calls(self):
        """Give each available car at most one uncovered hall call, oldest call first."""
        available = self.available_cars()

        # Loop over uncovered calls in oldest to newest order, assigning cars until there aren't any more to assign
        for _, floor_number, direction in self.uncovered_calls():
            if not available:
                break  # more calls than free cars; the rest don't get a car assigned yet
            car = self.pick_car(available, floor_number)
            available.remove(car)  # at most one call per car per round
            self.assignments[car] = (floor_number, direction)
            if self.trace:
                self.trace(f"ASSIGN car {car.id} at floor {car.floor} to floor "
                           f"{floor_number} {DIRECTION_NAME[direction]} ({self.PICK_RULE})")

    def available_cars(self):
        """Returns the list of idle, empty AND unassigned cars"""
        return [car for car in self.elevators
                if car.status == IDLE and not car.passengers and car not in self.assignments]

    def covered_calls(self):
        """Returns the set of halls calls that have a car assigned/actively there picking up passengers of correct direction"""
        covered = set(self.assignments.values())
        covered.update((car.floor, car.direction) for car in self.elevators
                       if car.status == DWELL)
        return covered

    def uncovered_calls(self):
        """Hall calls no car is handling, as (oldest arrival, floor, direction)."""
        covered = self.covered_calls()
        calls = [(queue[0].arrival_time, floor.number, direction)
                 for floor in self.floors
                 for direction, queue in floor.queues.items()
                 if queue and (floor.number, direction) not in covered]
        return sorted(calls)

    # -------------- Decisions -----------------

    def pick_car(self, available, number):
        # Pick the first available car by fleet index (with one car, the only car)
        return available[0]

    def next_action(self, elevator):
        """Called when `elevator` is stationary and needs its next instruction.
        May update self.assignments. Returns ('MOVE', direction),
        ('OPEN', direction), or ('WAIT', 0)."""
        if elevator.passengers:
            return self.loaded_car_action(elevator)
        return self.empty_car_action(elevator)

    def loaded_car_action(self, elevator):
        # Riders aboard: keep going their way, stopping only to drop off or pick up.
        floor = self.floors[elevator.floor]
        direction = elevator.direction
        if floor.number in elevator.car_calls:
            # Drop-off stop. Riders waiting here in this direction board too,
            # even if another car has been assigned to them.
            return "OPEN", direction
        assigned_elsewhere = (floor.number, direction) in self.assignments.values()
        if floor.has_call(direction) and not elevator.at_capacity and not assigned_elsewhere:
            # Extra pickup between drop-offs.
            return "OPEN", direction
        return "MOVE", direction

    def empty_car_action(self, elevator):
        # Drop the assignment if another car has already emptied that queue.
        assignment = self.assignments.get(elevator)
        if assignment is not None:
            floor_number, direction = assignment
            if not self.floors[floor_number].has_call(direction):
                del self.assignments[elevator]
        # Hand out uncovered calls. A car that still has an assignment keeps it,
        # even if a newer or closer call appears: a car at 5 sent to 9-down
        # keeps heading to 9 if 7-down is requested on the way.
        self.assign_calls()
        if elevator not in self.assignments:
            return "WAIT", 0
        floor_number, direction = self.assignments[elevator]
        if floor_number == elevator.floor:
            # Arrived. Open for the direction the riders asked for, which can
            # differ from the direction the car travelled to get here.
            del self.assignments[elevator]
            return "OPEN", direction
        return "MOVE", 1 if floor_number > elevator.floor else -1


class NearestCarController(SimpleElevatorController):
    """Same as SimpleElevatorController, but each call goes to the nearest
    available car instead of the first one in fleet order.

    Distance is |car floor - call floor|, ignoring direction, and only idle,
    empty, unassigned cars are considered. Ties go to the lower car ID.
    With one car this behaves exactly like SimpleElevatorController.
    """
    PICK_RULE = "nearest available"  # label shown in the trace

    def pick_car(self, available, number):
        # Smallest distance to the call's floor; equal distances go to the lower car ID
        return min(available, key=lambda car: (abs(car.floor - number), car.id))


# Simulation owns the clock and the event calendar. Each event changes
# the state at one instant and can schedule work that finishes later.
class Simulation:
    def __init__(self, num_floors, num_elevators, arrival_lambdas, destination_dist,
                 controller_type, sim_seed, end_time, dwell_time=DWELL_TIME, opening_time=1, verbose=False):
        if num_floors < 2 or num_elevators < 1:
            raise ValueError("Provide at least two floors and one elevator.")
        self.arrival_lambdas = np.asarray(arrival_lambdas, dtype=float)
        self.destination_dist = np.asarray(destination_dist, dtype=float)
        for values in (self.arrival_lambdas, self.destination_dist):
            if (values.shape != (num_floors,) or not np.isfinite(values).all()
                    or (values < 0).any()):
                raise ValueError("Provide one finite, nonnegative value per floor.")
        times = (end_time, opening_time, dwell_time)
        if any(not np.isfinite(t) or t < 0 for t in times):
            raise ValueError("Times must be finite and nonnegative.")
        self.time = 0
        self.seed = sim_seed
        self.end_time = end_time
        self.opening_time = opening_time
        self.dwell_time = dwell_time  # time from fully open until fully closed
        self.floors = [Floor(i) for i in range(num_floors)]
        self.elevator_list = [Elevator(0, i) for i in range(num_elevators)]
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
        for i, rate in enumerate(self.arrival_lambdas):
            seed = sim_seed + 1000 * i
            times = self.generate_arrival(rate, end_time, seed)
            self.arrivals_by_floor.append(times)
            # Use a separate random stream for destinations on this floor.
            destinations = self.generate_destinations(i, seed + 500)
            self.destinations_by_floor.append(destinations)
            for time, destination in zip(times, destinations):
                passenger = Passenger(len(self.passengers), time, i, int(destination))
                self.passengers.append(passenger)
                self.schedule_event(time, self.floor_arrival, self.floors[i], passenger)

    @staticmethod
    def generate_arrival(lam, end_time, seed):
        times = []
        if lam == 0:
            return times
        rng = np.random.default_rng(seed)
        # A Poisson arrival rate of lam passengers per second gives a mean gap
        # of 1 / lam seconds. Accumulate gaps to get calendar times.
        time = rng.exponential(1 / lam)
        while time < end_time:
            times.append(time)
            time += rng.exponential(1 / lam)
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
        if self.arrival_lambdas[floor] == 0:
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
                       f"arrival due at {self.time + TRAVEL_PER_FLOOR:.3f} s")
        elevator.next_floor = next_floor
        elevator.update_status(MOVING, self.time)
        self.schedule_event(self.time + TRAVEL_PER_FLOOR, self.elevator_arrival, elevator)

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