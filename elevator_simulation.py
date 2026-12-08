"""Discrete-event elevator simulation. Run with python elevator_simulation.py."""

import heapq
from abc import ABC, abstractmethod
from collections import deque

import numpy as np


CAPACITY = 15
TRAVEL_PER_FLOOR = 2  # seconds
IDLE, MOVING, DWELL = 0, 1, 2
DIRECTION_NAME = {-1: "down", 0: "idle", 1: "up"}


# One object follows one rider from arrival in the hall through drop-off.
# The clock and all passenger timestamps use seconds.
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


# The car stores its physical state and counters. Simulation schedules its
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
        # Several passengers may request one floor. One stop serves them all.
        return {p.destination for p in self.passengers}

    # Called once when a one-floor trip finishes, before anyone boards or exits.
    # An empty trip to collect a passenger therefore counts as empty travel.
    def step(self):
        self.floor = self.next_floor
        self.next_floor = None
        self.floors_moved += 1
        if not self.passengers:
            self.empty_floors_moved += 1

    def board(self, passenger_queue, time):
        boarded = []
        # Take the longest-waiting person first. If the car fills up, everyone
        # left in this directional queue keeps their place for a later pickup.
        while passenger_queue and not self.at_capacity:
            passenger = passenger_queue.popleft()
            passenger.board_time = time
            self.passengers.append(passenger)
            boarded.append(passenger)
        return boarded

    def depart(self, time):
        # Collect all riders getting off before removing anyone from the onboard list.
        departed = [p for p in self.passengers if p.destination == self.floor]
        for passenger in departed:
            self.passengers.remove(passenger)
            passenger.termination_time = time
        return departed

    def set_status(self, new_status, time):
        # Moving and door operations both count as busy. Start the timer on leaving
        # IDLE and accumulate elapsed time when the car next becomes IDLE.
        if self.status == IDLE and new_status != IDLE:
            self.busy_since = time
        elif self.status != IDLE and new_status == IDLE:
            self.busy_time += time - self.busy_since
            self.busy_since = None
        self.status = new_status


# One up queue and one down queue model the two hall buttons. A button
# remains active while at least one person waits in that direction.
class Floor:
    def __init__(self, number):
        self.number = number
        self.queues = {1: deque(), -1: deque()}

    def has_call(self, direction):
        return bool(self.queues[direction])

    def add(self, passenger):
        self.queues[passenger.direction].append(passenger)


# Both policies receive the same live floor and car objects. The simulation
# asks for an action for one car at a time; a policy can inspect the fleet.
class Controller(ABC):
    def __init__(self, floors, elevators):
        self.floors = floors
        self.elevators = elevators
        self.trace = None

    @abstractmethod
    def choose_action(self, elevator):
        """Return ('MOVE', direction), ('OPEN', direction), or ('WAIT', 0)."""


class SimpleElevatorController(Controller):
    """Give the oldest unassigned hall call to the first available car."""

    def __init__(self, floors, elevators):
        super().__init__(floors, elevators)
        self.targets = {}  # Elevator -> (floor number, boarding direction)

    def assign_calls(self):
        # A car can take a new reservation when it is idle, empty, and unassigned.
        # An empty car between floors is already moving toward a pickup.
        available = [car for car in self.elevators if car.status == IDLE
                     and not car.passengers and car not in self.targets]
        if not available:
            return
        reserved = set(self.targets.values())
        # A car already opening its doors is handling that directional call.
        reserved.update((car.floor, car.direction) for car in self.elevators
                        if car.status == DWELL)
        calls = []
        for floor in self.floors:
            for direction, queue in floor.queues.items():
                if queue and (floor.number, direction) not in reserved:
                    # Use the first rider to date the hall call. Ten people waiting
                    # in one direction still generate one assignment.
                    calls.append((queue[0].arrival_time, floor.number, direction))
        # Oldest call first. Equal arrival times are ordered by floor, then direction.
        for _, number, direction in sorted(calls):
            if not available:
                break
            car = self.pick_car(available, number)
            self.targets[car] = (number, direction)
            if self.trace:
                self.trace(f"ASSIGN car {car.id} at floor {car.floor} to floor {number} "
                           f"{DIRECTION_NAME[direction]} (first available)")
            # Each car gets at most one hall-call reservation in this round.
            available.remove(car)

    def pick_car(self, available, number):
        # List order decides which idle car answers. With one car, only the
        # order of the waiting calls matters.
        return available[0]

    def choose_action(self, elevator):
        floor = self.floors[elevator.floor]
        if elevator.passengers:
            direction = elevator.direction
            call = (floor.number, direction)
            # A car making a drop-off may also serve a reserved hall call.
            if floor.number in elevator.car_calls:
                return "OPEN", direction
            # Between drop-offs a car may collect extra riders going its way,
            # provided it has room and another car has not reserved the call.
            if (not elevator.at_capacity and floor.has_call(direction)
                    and call not in self.targets.values()):
                return "OPEN", direction
            return "MOVE", direction

        # Release a reservation if another car has already cleared its queue.
        target = self.targets.get(elevator)
        if target is not None and not self.floors[target[0]].has_call(target[1]):
            del self.targets[elevator]
        # An existing pickup stays assigned while its queue still has riders.
        # Example: a car at 5 sent to 9-down keeps heading to 9 even if
        # 12-down is requested before it gets there.
        self.assign_calls()
        if elevator not in self.targets:
            return "WAIT", 0
        number, direction = self.targets[elevator]
        # At pickup, OPEN uses the direction the waiting riders requested.
        # A car can travel up to floor 9 and open there for down passengers.
        if number == floor.number:
            del self.targets[elevator]
            return "OPEN", direction
        return "MOVE", 1 if number > floor.number else -1


class TwoElevatorController(Controller):
    """Give the oldest unassigned hall call to the nearest available car."""

    def __init__(self, floors, elevators):
        super().__init__(floors, elevators)
        self.targets = {}  # Elevator -> (floor number, boarding direction)

    def assign_calls(self):
        # A car can take a new reservation when it is idle, empty, and unassigned.
        # An empty car between floors is already moving toward a pickup.
        available = [car for car in self.elevators if car.status == IDLE
                     and not car.passengers and car not in self.targets]
        if not available:
            return
        reserved = set(self.targets.values())
        # A car already opening its doors is handling that directional call.
        reserved.update((car.floor, car.direction) for car in self.elevators
                        if car.status == DWELL)
        calls = []
        for floor in self.floors:
            for direction, queue in floor.queues.items():
                if queue and (floor.number, direction) not in reserved:
                    # Use the first rider to date the hall call. Ten people waiting
                    # in one direction still generate one assignment.
                    calls.append((queue[0].arrival_time, floor.number, direction))
        # Oldest call first. Equal arrival times are ordered by floor, then direction.
        for _, number, direction in sorted(calls):
            if not available:
                break
            car = self.pick_car(available, number)
            self.targets[car] = (number, direction)
            if self.trace:
                self.trace(f"ASSIGN car {car.id} at floor {car.floor} to floor {number} "
                           f"{DIRECTION_NAME[direction]} (nearest available)")
            # Each car gets at most one hall-call reservation in this round.
            available.remove(car)

    def pick_car(self, available, number):
        # If cars are equally far away, the smaller elevator ID wins.
        # Distance is measured from the current floor to the pickup floor.
        # For a call at 5, a free car at 4 beats a free car at 0.
        return min(available, key=lambda car: (abs(car.floor - number), car.id))

    def choose_action(self, elevator):
        floor = self.floors[elevator.floor]
        if elevator.passengers:
            direction = elevator.direction
            call = (floor.number, direction)
            # A car making a drop-off may also serve a reserved hall call.
            if floor.number in elevator.car_calls:
                return "OPEN", direction
            # Between drop-offs a car may collect extra riders going its way,
            # provided it has room and another car has not reserved the call.
            if (not elevator.at_capacity and floor.has_call(direction)
                    and call not in self.targets.values()):
                return "OPEN", direction
            return "MOVE", direction

        # Release a reservation if another car has already cleared its queue.
        target = self.targets.get(elevator)
        if target is not None and not self.floors[target[0]].has_call(target[1]):
            del self.targets[elevator]
        # An existing pickup stays assigned while its queue still has riders.
        # Example: a car at 5 sent to 9-down keeps heading to 9 even if
        # 12-down is requested before it gets there.
        self.assign_calls()
        if elevator not in self.targets:
            return "WAIT", 0
        number, direction = self.targets[elevator]
        # At pickup, OPEN uses the direction the waiting riders requested.
        # A car can travel up to floor 9 and open there for down passengers.
        if number == floor.number:
            del self.targets[elevator]
            return "OPEN", direction
        return "MOVE", 1 if number > floor.number else -1


# Simulation owns the clock and the event calendar. Each event changes
# the state at one instant and can schedule work that finishes later.
class Simulation:
    def __init__(self, num_floors, num_elevators, arrival_lambdas, destination_dist,
                 controller_type, sim_seed, end_time, dwell_time=10, opening_time=1, verbose=False):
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

    # Only stationary cars ready for a decision are polled. A moving car
    # gets its next chance when its scheduled floor-arrival event fires.
    def dispatch_idle(self):
        for car in self.elevator_list:
            if car.status == IDLE:
                self.apply_action(car)

    def apply_action(self, elevator):
        # MOVE uses the travel direction; OPEN announces the boarding direction.
        # WAIT leaves the car idle until a later event triggers dispatch.
        action, direction = self.controller.choose_action(elevator)
        if self.verbose:
            self.trace(f"DECIDE car {elevator.id} at floor {elevator.floor}: "
                       f"{action} {DIRECTION_NAME[direction]}, onboard={len(elevator.passengers)}")
        if action == "WAIT" and direction == 0:
            elevator.direction = 0
            elevator.set_status(IDLE, self.time)
        elif action == "MOVE" and direction in (-1, 1):
            self.move_elevator(elevator, direction)
        elif action == "OPEN" and direction in (-1, 1):
            elevator.direction = direction
            elevator.set_status(DWELL, self.time)
            self.schedule_event(self.time + self.opening_time, self.doors_open,
                                self.floors[elevator.floor], elevator, direction)
        else:
            raise ValueError(f"Invalid action {(action, direction)}")

    def move_elevator(self, elevator, direction):
        next_floor = elevator.floor + direction
        if not 0 <= next_floor < len(self.floors):
            raise ValueError(f"Car {elevator.id} tried to leave the building.")
        elevator.direction = direction
        if self.verbose:
            self.trace(f"MOVE car {elevator.id}: floor {elevator.floor} to {next_floor}, "
                       f"arrival due at {self.time + TRAVEL_PER_FLOOR:.3f} s")
        elevator.next_floor = next_floor
        elevator.set_status(MOVING, self.time)
        self.schedule_event(self.time + TRAVEL_PER_FLOOR, self.elevator_arrival, elevator)

    def elevator_arrival(self, elevator):
        # Finish the trip before asking for a decision at this floor. If the car
        # moves again immediately, zero simulated seconds pass while it is idle.
        elevator.step()
        if self.verbose:
            self.trace(f"ARRIVE car {elevator.id} at floor {elevator.floor}")
        elevator.set_status(IDLE, self.time)
        self.dispatch_idle()

    def doors_open(self, floor, elevator, direction):
        # Doors are fully open now. Let riders off first so the vacated seats
        # are available to the queue for the announced direction.
        if self.verbose:
            self.trace(f"DOORS OPEN car {elevator.id} at floor {floor.number}, "
                       f"boarding {DIRECTION_NAME[direction]}")
        departed = elevator.depart(self.time)
        # Board once at this instant. Someone arriving later during dwell joins
        # the queue for a subsequent boarding event.
        boarded = elevator.board(floor.queues[direction], self.time)
        if self.verbose:
            for rider in departed:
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
            elevator.set_status(IDLE, self.time)
            self.dispatch_idle()


if __name__ == "__main__":
    trace = True  # Set to False for summary statistics only.
    # Edit the example here. Rates are passengers per second on each floor.
    # This example changes both fleet size and dispatch policy. To isolate
    # the effect of the policy, run both controllers with the same fleet size.
    for count, policy in [(1, SimpleElevatorController), (2, TwoElevatorController)]:
        if trace:
            print(f"\n{policy.__name__} with {count} elevator(s)")
        sim = Simulation(num_floors=10, num_elevators=count,
                         arrival_lambdas=[1/60] + [1/300] * 9,
                         destination_dist=[5, 1, 1, 1, 1, 1, 1, 1, 1, 1],
                         controller_type=policy, sim_seed=42, end_time=150, verbose=trace)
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