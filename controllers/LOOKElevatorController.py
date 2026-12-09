from .NearestCarController import NearestCarController


class LOOKElevatorController(NearestCarController):
    """Collective sweeps with nearest-available-car dispatching.

    Loaded cars keep their direction, serving destinations and compatible
    pickups using the inherited logic.

    Empty cars continue while eligible calls remain ahead, then reverse.
    New assignments go to the nearest idle, empty, unassigned car.
    """

    # --------------- Call Assignments ----------------------

    def assign_calls(self):
        # A different car may have collected an assigned call at a drop-off.
        for car, (number, direction) in list(self.assignments.items()):
            if not self.floors[number].has_call(direction):
                del self.assignments[car]

        super().assign_calls()

    def eligible_calls(self, elevator):
        """Uncovered calls plus this car's own reserved pickup."""
        calls = {
            (number, direction)
            for _, number, direction in self.uncovered_calls()
        }

        assignment = self.assignments.get(elevator)
        if assignment is not None:
            calls.add(assignment)

        return calls

    # -------------- Decisions -----------------

    def empty_car_action(self, elevator):
        # Reuse oldest-call ordering and nearest-available-car assignment.
        self.assign_calls()
        calls = self.eligible_calls(elevator)

        if not calls:
            return "WAIT", 0

        number = elevator.floor
        direction = elevator.direction

        if direction == 0:
            # A parked car starts toward its assigned pickup.
            target, boarding_direction = self.assignments[elevator]

            if target > number:
                direction = 1
            elif target < number:
                direction = -1
            else:
                direction = boarding_direction

        # Collect a compatible call here before continuing the sweep.
        if (number, direction) in calls:
            self.assignments.pop(elevator, None)
            return "OPEN", direction

        # Requests ahead may ask for either boarding direction.
        # Opposite-direction requests are collected on the return sweep.
        if any(
            (target - number) * direction > 0
            for target, _ in calls
        ):
            return "MOVE", direction

        # Nothing ahead: reverse, boarding here first if appropriate.
        direction = -direction

        if (number, direction) in calls:
            self.assignments.pop(elevator, None)
            return "OPEN", direction

        return "MOVE", direction