from .SimpleElevatorController import SimpleElevatorController

from constants import DIRECTION_NAME


class ZonedElevatorController(SimpleElevatorController):
    """Fixed pickup zones with unrestricted drop-offs.

    Empty cars reconsider the oldest uncovered call in their zone.
    Loaded cars use Simple's logic, but optional pickups must be in-zone.

    Lower zones receive any extra floors. If elevators outnumber floors,
    multiple cars share a zone.
    """

    def __init__(self, floors, elevators):
        if not elevators or len(floors) < 2:
            raise ValueError(
                "Zoning requires at least one elevator and two floors."
            )

        # Reuse initialization of floors, elevators, trace and assignments.
        super().__init__(
            floors, sorted(elevators, key=lambda car: car.id)
        )

        num_zones = min(len(floors), len(elevators))
        floors_per_zone, extra_floors = divmod(len(floors), num_zones)

        zones = []
        start = 0

        for index in range(num_zones):
            size = floors_per_zone + (1 if index < extra_floors else 0)
            stop = start + size
            zones.append((start, stop))
            start = stop

        self.zones = {
            car: zones[index % num_zones]
            for index, car in enumerate(self.elevators)
        }

    def in_zone(self, car, number):
        start, stop = self.zones[car]
        return start <= number < stop

    # -------------- Decisions -----------------

    def loaded_car_action(self, elevator):
        # Inside the zone, reuse Simple's normal stop decisions.
        # Outside the zone, allow stops only for passenger destinations.
        if (self.in_zone(elevator, elevator.floor)
                or elevator.floor in elevator.car_calls):
            return super().loaded_car_action(elevator)

        return "MOVE", elevator.direction

    def empty_car_action(self, elevator):
        # Reuse the oldest-first list, then keep only in-zone calls.
        calls = [
            (arrival, number, direction)
            for arrival, number, direction in self.uncovered_calls()
            if self.in_zone(elevator, number)
        ]

        if not calls:
            return "WAIT", 0

        _, number, direction = calls[0]

        if self.trace:
            self.trace(
                f"ZONE car {elevator.id} targets floor {number} "
                f"{DIRECTION_NAME[direction]}, "
                f"oldest uncovered call in its zone"
            )

        if number == elevator.floor:
            return "OPEN", direction

        return "MOVE", 1 if number > elevator.floor else -1