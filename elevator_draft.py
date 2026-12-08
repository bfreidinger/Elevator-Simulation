import numpy as np
from collections import deque
import heapq

# =============================================================================
# 2. Parameters (module globals; the classes read them directly)
# =============================================================================
NUM_FLOORS = 10
NUM_ELEVATORS = 1
CAPACITY = 10
TRAVEL_PER_FLOOR = 2.0       
DWELL_TIME = 10.0            
ARRIVAL_RATES = [60 / 3600] + [10 / 3600] * (NUM_FLOORS - 1)
# Base destination distribution over floors 0..n-1 (origin is zeroed out and renormalized).
DESTINATION_DIST = [0.5] + [0.5 / (NUM_FLOORS - 1)] * (NUM_FLOORS - 1)
END_TIME = 18 * 3600            # arrivals close at T

# Car status
IDLE, MOVING, DWELL = 0, 1, 2

# Event kinds; the value doubles as the same-time tie priority (A17)
DOORS_CLOSE, FLOOR_REACH, DOORS_OPEN, ARRIVAL = 0, 1, 2, 3


# =============================================================================
# 3. State classes
# =============================================================================
class Passenger:

    def __init__(self, id, arrival_time, origin, destination):
        self.id = id
        self.arrival_time = arrival_time
        self.origin = origin
        self.destination = destination
        if origin < destination:
            self.direction = 1
        elif origin > destination:
            self.direction = -1
        else:
            raise Exception(f'origin and destination are the same for passenger {id}')
        self.board_time = None
        self.termination_time = None
        self.car_id = None

    @property
    def wait_time(self):
        return self.board_time - self.arrival_time

    @property
    def total_time(self):
        return self.termination_time - self.arrival_time


class Floor:

    def __init__(self, number):
        self.number = number
        self.queues = {1: deque(), -1: deque()}
        self.assigned = {1: None, -1: None}     # assignment policies only

    def add(self, p):
        self.queues[p.direction].append(p)

    def has_call(self, d):
        return len(self.queues[d]) > 0

    def earliest_direction(self, accept=None):
        """Direction of the earliest-arriving waiting passenger that `accept` allows, else 0."""
        best_dir, best_time = 0, None
        for d in (1, -1):
            for p in self.queues[d]:            # queues are FIFO by arrival
                if accept is None or accept(p):
                    if best_time is None or p.arrival_time < best_time:
                        best_dir, best_time = d, p.arrival_time
                    break                       # first allowed one is the earliest in this queue
        return best_dir


class Elevator:

    def __init__(self, start_floor, id):
        self.id = id
        self.floor = start_floor
        self.capacity = CAPACITY
        self.direction = 0
        self.status = IDLE
        self.passengers = []
        self.assigned = set()                   # (floor, direction) hall calls -- assignment policies
        self.park_target = None
        self.floors_moved = 0
        self.empty_floors_moved = 0
        self.stops = 0
        self.busy_time = 0.0
        self.busy_since = None

    @property
    def at_capacity(self):
        return len(self.passengers) >= self.capacity

    @property
    def is_empty(self):
        return len(self.passengers) == 0

    @property
    def car_calls(self):
        return {p.destination for p in self.passengers}

    def step(self):
        self.floor += self.direction
        self.floors_moved += 1
        if self.is_empty:
            self.empty_floors_moved += 1

    def depart(self, t):
        departed = [p for p in self.passengers if p.destination == self.floor]
        for p in departed:
            self.passengers.remove(p)
            p.termination_time = t
        return departed

    def board(self, queue, t, accept=None):
        """Board FIFO from `queue` (in place). Skipped passengers keep their order;
        stop at the first allowed passenger who does not fit."""
        boarded, kept = [], deque()
        while queue:
            p = queue.popleft()
            if accept is not None and not accept(p):
                kept.append(p)
                continue
            if self.at_capacity:
                kept.append(p)
                kept.extend(queue)
                queue.clear()
                break
            p.board_time = t
            p.car_id = self.id
            self.passengers.append(p)
            boarded.append(p)
        queue.extend(kept)
        return boarded

    def set_status(self, s, t):
        if self.status == IDLE and s != IDLE:
            self.busy_since = t
        elif self.status != IDLE and s == IDLE:
            self.busy_time += t - self.busy_since
            self.busy_since = None
        self.status = s


# =============================================================================
# 4. Simulation
# =============================================================================
class Simulation:

    def __init__(self, controller_cls, seed):
        self.time = 0.0
        self.heap = []
        self.seq = 0
        self.floors = [Floor(i) for i in range(NUM_FLOORS)]
        self.elevators = [Elevator(0, i) for i in range(NUM_ELEVATORS)]
        self.controller = controller_cls(self)
        self.passengers = self.generate_passengers(seed)
        self.next_arrival = 0
        self.in_system = 0

    # ---- input generation --------------------------------------------------
    def generate_arrival(self, lam, end_time, seed):
        """Interarrival times, all arrivals < end_time."""
        if lam <= 0:
            return []
        rng = np.random.default_rng(seed=seed)
        interarrivals = []
        time = 0
        while True:
            u = 1 - rng.random()                # 1 - u so u is never 0
            interarriv = -(1 / lam) * np.log(u)
            if time + interarriv >= end_time:   # next arrival would be past the cutoff
                break
            time += interarriv
            interarrivals.append(interarriv)
        return interarrivals

    def generate_destinations(self, f, k, seed):
        rng = np.random.default_rng(seed=seed)
        p = self.rescale_dist(f, DESTINATION_DIST)
        return rng.choice(np.arange(NUM_FLOORS), size=k, p=p)

    @staticmethod
    def rescale_dist(f, dist):
        d = np.array(dist, dtype=float)         # copy
        d[f] = 0.0
        return d / d.sum()

    def generate_passengers(self, seed):
        raw = []                                # (arrival_time, origin, destination)
        for f in range(NUM_FLOORS):
            inter = self.generate_arrival(ARRIVAL_RATES[f], END_TIME, seed * 1000 + f)
            times = np.cumsum(inter)
            dests = self.generate_destinations(f, len(inter), seed * 1000 + 500 + f)
            raw.extend(zip(times.tolist(), [f] * len(inter), dests.tolist()))
        raw.sort(key=lambda r: (r[0], r[1]))    # by time; origin breaks (measure-zero) ties
        return [Passenger(i, t, o, d) for i, (t, o, d) in enumerate(raw)]

    # ---- event machinery ---------------------------------------------------
    def schedule(self, t, kind, car_id=None):
        heapq.heappush(self.heap, (t, kind, self.seq, car_id))
        self.seq += 1

    def dispatch(self, car, target):
        """The controller's only command. Precondition: car is IDLE."""
        assert car.status == IDLE, f'dispatch on non-idle car {car.id}'
        if target == car.floor:
            self.schedule(self.time, DOORS_OPEN, car.id)
        else:
            car.direction = int(np.sign(target - car.floor))
            car.set_status(MOVING, self.time)
            self.schedule(self.time + TRAVEL_PER_FLOOR, FLOOR_REACH, car.id)

    def run(self):
        if self.passengers:
            self.schedule(self.passengers[0].arrival_time, ARRIVAL)
        while self.heap:
            t, kind, _, car_id = heapq.heappop(self.heap)
            self.time = t
            if kind == ARRIVAL:
                self.handle_arrival()
            else:
                car = self.elevators[car_id]
                if kind == FLOOR_REACH:
                    self.handle_floor_reach(car)
                elif kind == DOORS_OPEN:
                    self.handle_doors_open(car)
                elif kind == DOORS_CLOSE:
                    self.handle_doors_close(car)
                else:
                    raise ValueError(f'unknown event kind {kind}')
        assert self.in_system == 0, f'{self.in_system} passengers stranded'

    # ---- event handlers ----------------------------------------------------
    def handle_arrival(self):                                       # Algorithm 1
        p = self.passengers[self.next_arrival]
        self.in_system += 1
        floor = self.floors[p.origin]
        floor.add(p)
        self.controller.on_arrival(floor, p)
        self.next_arrival += 1
        if self.next_arrival < len(self.passengers):
            self.schedule(self.passengers[self.next_arrival].arrival_time, ARRIVAL)

    def handle_floor_reach(self, car):                              # Algorithm 2
        t, ctrl = self.time, self.controller
        car.step()
        if ctrl.should_stop(car):
            self.schedule(t, DOORS_OPEN, car.id)
        elif car.park_target == car.floor:
            car.park_target = None
            car.direction = 0
            car.set_status(IDLE, t)
        elif ctrl.requests_beyond(car, car.direction) or car.park_target is not None:
            self.schedule(t + TRAVEL_PER_FLOOR, FLOOR_REACH, car.id)
        else:
            self.schedule(t, DOORS_CLOSE, car.id)                   # stop without opening, to reverse

    def handle_doors_open(self, car):                               # Algorithm 3
        t, ctrl = self.time, self.controller
        car.set_status(DWELL, t)
        car.stops += 1
        floor = self.floors[car.floor]
        left = car.depart(t)
        self.in_system -= len(left)
        d = ctrl.boarding_direction(car)
        car.direction = d
        if d != 0:
            car.board(floor.queues[d], t, ctrl.accept(car, floor))
        ctrl.on_boarded(car, floor, d)
        if car.at_capacity:
            ctrl.on_full(car)
        self.schedule(t + DWELL_TIME, DOORS_CLOSE, car.id)

    def handle_doors_close(self, car):                              # Algorithm 4
        t, ctrl = self.time, self.controller
        floor = self.floors[car.floor]
        d = car.direction
        if car.status == DWELL and d != 0 and ctrl.has_waiting(car, floor.number, d):
            ctrl.on_left_behind(car, floor, d)
        nd = ctrl.next_direction(car)
        if nd != 0:
            car.direction = nd
            car.set_status(MOVING, t)
            self.schedule(t + TRAVEL_PER_FLOOR, FLOOR_REACH, car.id)
        elif ctrl.has_waiting(car, floor.number, 1) or ctrl.has_waiting(car, floor.number, -1):
            car.direction = 0
            self.schedule(t, DOORS_OPEN, car.id)                    # reopen for late arrivals
        else:
            car.direction = 0
            car.set_status(IDLE, t)
            ctrl.on_idle(car)


# =============================================================================
# 5. Controllers
# =============================================================================
class Controller:
    """Shared LOOK logic. Subclasses override serves / accept and the hooks."""

    def __init__(self, sim):
        self.sim = sim

    # ---- overridable policy pieces ----------------------------------------
    def serves(self, car, f, d):
        return True

    def accept(self, car, floor):
        return None                             # None = everyone

    # ---- LOOK logic --------------------------------------------------------
    def has_waiting(self, car, f, d):
        if not self.serves(car, f, d):
            return False
        pred = self.accept(car, self.sim.floors[f])
        q = self.sim.floors[f].queues[d]
        return any(q) if pred is None else any(pred(p) for p in q)

    def requests_beyond(self, car, d):
        if d == 0:
            return False
        calls = car.car_calls
        g = car.floor + d
        while 0 <= g < NUM_FLOORS:
            if g in calls or self.has_waiting(car, g, 1) or self.has_waiting(car, g, -1):
                return True
            g += d
        return False

    def should_stop(self, car):
        f, d = car.floor, car.direction
        return (f in car.car_calls
                or (self.has_waiting(car, f, d) and not car.at_capacity)
                or (not self.requests_beyond(car, d) and self.has_waiting(car, f, -d)))

    def boarding_direction(self, car):
        f, d = car.floor, car.direction
        if d != 0:
            return d if (self.requests_beyond(car, d) or self.has_waiting(car, f, d)) else -d
        floor = self.sim.floors[f]
        acc = self.accept(car, floor)
        # earliest waiting passenger among directions the car serves
        pred = lambda p: self.serves(car, f, p.direction) and (acc is None or acc(p))
        return floor.earliest_direction(pred)

    def next_direction(self, car):
        d = car.direction
        if d == 0:
            d = 1                               # check up, then down
        if self.requests_beyond(car, d):
            return d
        if self.requests_beyond(car, -d):
            return -d
        return 0

    # ---- hooks (no-ops) ----------------------------------------------------
    def on_arrival(self, floor, p):
        pass

    def on_boarded(self, car, floor, d):
        pass

    def on_full(self, car):
        pass

    def on_left_behind(self, car, floor, d):
        pass

    def on_idle(self, car):
        pass


class SimpleElevatorController(Controller):
    """P1 base model (design doc 5.3, 'CollectiveController'). Default serves/accept."""

    def is_covered(self, f, d):
        for car in self.sim.elevators:
            if car.status == DWELL and car.floor == f:
                return True
            if car.status == MOVING and car.direction != 0 and (f - car.floor) * car.direction > 0:
                return True
        return False

    def on_arrival(self, floor, p):
        f = floor.number
        idle = [car for car in self.sim.elevators if car.status == IDLE]
        for car in idle:                        # iterated in id order
            if car.floor == f:
                self.sim.dispatch(car, f)
                return
        is_new = len(floor.queues[p.direction]) == 1
        if idle and is_new and not self.is_covered(f, p.direction):
            car = min(idle, key=lambda c: (abs(c.floor - f), c.id))
            self.sim.dispatch(car, f)

    def on_idle(self, car):
        oldest, oldest_time = None, None
        for floor in self.sim.floors:
            for d in (1, -1):
                q = floor.queues[d]
                if q and not self.is_covered(floor.number, d):
                    if oldest_time is None or q[0].arrival_time < oldest_time:
                        oldest, oldest_time = floor.number, q[0].arrival_time
        if oldest is not None:
            self.sim.dispatch(car, oldest)


CollectiveController = SimpleElevatorController     # name used in the design doc


# =============================================================================
# Smoke test
# =============================================================================
if __name__ == '__main__':
    sim = Simulation(SimpleElevatorController, seed=1)
    sim.run()
    ps = sim.passengers
    car = sim.elevators[0]
    print(f'passengers served : {len(ps)}')
    print(f'mean wait (s)     : {np.mean([p.wait_time for p in ps]):.1f}')
    print(f'mean total (s)    : {np.mean([p.total_time for p in ps]):.1f}')
    print(f'utilization       : {car.busy_time / sim.time:.3f}')
    print(f'stops / floors    : {car.stops} / {car.floors_moved} ({car.empty_floors_moved} empty)')