"""Two elevators with fixed pickup zones and unrestricted drop-offs."""


class ZonedElevatorController:
    """Car 0 covers the lower floors (including the lobby); car 1 covers the rest."""

    def __init__(self, floors, elevators):
        if len(elevators) != 2 or len(floors) < 2:
            raise ValueError("Zoning requires exactly two elevators and at least two floors.")
        self.floors = floors
        self.lower_car, self.upper_car = sorted(elevators, key=lambda car: car.id)
        # With an odd floor count, the lower zone gets the extra floor.
        self.split_floor = (len(floors) + 1) // 2
        self.trace = None

    def in_zone(self, car, number):
        if car is self.lower_car:
            return number < self.split_floor
        return number >= self.split_floor

    def next_action(self, elevator):
        floor = self.floors[elevator.floor]

        if elevator.passengers:
            # Always deliver riders, even across the zone boundary. Opening
            # also boards the same-direction queue under the simulation's rules.
            direction = elevator.direction
            if floor.number in elevator.car_calls:
                return "OPEN", direction

            # Optional stops along the way are limited to the car's own zone.
            if (self.in_zone(elevator, floor.number) and not elevator.at_capacity
                    and floor.has_call(direction)):
                return "OPEN", direction
            return "MOVE", direction

        # For an empty car, pick the oldest directional queue in its zone.
        # Recheck at each floor in case another car cleared it during a drop-off.
        calls = []
        for pickup in self.floors:
            if self.in_zone(elevator, pickup.number):
                for direction, queue in pickup.queues.items():
                    if queue:
                        calls.append((queue[0].arrival_time, pickup.number, direction))
        if not calls:
            return "WAIT", 0

        _, number, direction = min(calls)
        if self.trace:
            self.trace(f"ZONE car {elevator.id} targets floor {number} "
                       f"({'up' if direction == 1 else 'down'}), oldest call in its zone")
        if number == floor.number:
            return "OPEN", direction
        return "MOVE", 1 if number > floor.number else -1
