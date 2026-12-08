import heapq
from abc import ABC, abstractmethod
from collections import deque

from .base import Controller

#importing constants
from constants import DIRECTION_NAME, DWELL, IDLE, MOVING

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

