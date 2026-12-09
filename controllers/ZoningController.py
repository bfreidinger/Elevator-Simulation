from .SimpleElevatorController import SimpleElevatorController

from constants import DIRECTION_NAME


class ZonedElevatorController(SimpleElevatorController):
    """Fixed pickup zones with unrestricted drop-offs.

    Half the cars (rounded up) cover lobby pickups on floor 0.
    Remaining cars share the upper floors in balanced, contiguous zones.
    With one car, it covers every floor.

    Empty cars reconsider the oldest uncovered call in their zone.
    Idle cars do not automatically return to their zone.
    """

    def __init__(self, floors, elevators):
        if not elevators or len(floors) < 2:
            raise ValueError(
                "Zoning requires at least one elevator and two floors."
            )

        super().__init__(
            floors, sorted(elevators, key=lambda car: car.id)
        )

        # A single elevator must cover the entire building.
        if len(self.elevators) == 1:
            self.zones = {self.elevators[0]: (0, len(floors))}
            return

        num_lobby_cars = (len(self.elevators) + 1) // 2
        lobby_cars = self.elevators[:num_lobby_cars]
        upper_cars = self.elevators[num_lobby_cars:]

        # Floor 0 is the lobby. The upper boundary is exclusive.
        self.zones = {car: (0, 1) for car in lobby_cars}

        # Divide floors 1 through the top among the remaining cars.
        num_zones = min(len(floors) - 1, len(upper_cars))
        floors_per_zone, extra_floors = divmod(
            len(floors) - 1, num_zones
        )

        zones = []
        start = 1

        for index in range(num_zones):
            size = floors_per_zone + (1 if index < extra_floors else 0)
            stop = start + size
            zones.append((start, stop))
            start = stop

        self.zones.update({
            car: zones[index % num_zones]
            for index, car in enumerate(upper_cars)
        })

    def in_zone(self, car, number):
        start, stop = self.zones[car]
        return start <= number < stop

    # -------------- Decisions -----------------

    def loaded_car_action(self, elevator):
        # Reuse Simple's stop logic inside the zone.
        # Outside it, stop only for a passenger's destination.
        # Same-direction riders may also board at those drop-offs.
        if (self.in_zone(elevator, elevator.floor)
                or elevator.floor in elevator.car_calls):
            return super().loaded_car_action(elevator)

        return "MOVE", elevator.direction

    def empty_car_action(self, elevator):
        # Reuse Simple's oldest-first uncovered calls,
        # keeping only calls inside this car's pickup zone.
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