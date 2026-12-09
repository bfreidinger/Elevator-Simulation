from enum import Enum
from math import ceil

from .LOOKElevatorController import LOOKElevatorController


LOBBY = 0
HOUR = 3600  # simulation time is in seconds


class Mode(Enum):
    LOBBY = "lobby"    # all idle cars wait at the lobby
    SPREAD = "spread"  # idle cars wait evenly spread over the building
    MIXED = "mixed"    # some idle cars wait at the lobby, the rest spread above it
    QUIET = "quiet"    # idle cars stay wherever they stopped


def evenly_spaced_floors(count, lowest, highest):
    """Middle floor of each of `count` equal bands of [lowest, highest)."""
    return [
        lowest + int((index + 0.5) * (highest - lowest) / count)
        for index in range(count)
    ]


class ModesController(LOOKElevatorController):
    """LOOK's dispatching, but idle cars wait at a home floor set by the mode."""

    # (start time in seconds since the simulation starts, Mode), in time order,
    # starting at 0. Each mode lasts until the next start time.
    SCHEDULE = [
        (0,     Mode.QUIET),
        (1740,  Mode.MIXED),   # morning rush
        (4500,  Mode.QUIET),
        (28740, Mode.SPREAD),  # evening rush
        (34200, Mode.QUIET),
    ]
    LOBBY_SHARE = 0.9

    def __init__(self, floors, elevators):
        super().__init__(floors, sorted(elevators, key=lambda car: car.id))
        self.schedule = self.SCHEDULE
        self.lobby_share = self.LOBBY_SHARE
        self.set_mode(self.mode_at(self.now))

    # -------------- Modes -----------------

    def mode_at(self, time):
        current_mode = self.schedule[0][1]
        for start, mode in self.schedule:
            if time >= start:
                current_mode = mode
        return current_mode

    def set_mode(self, mode):
        self.mode = mode
        self.home_floor = self.home_floors_for(mode)

        if self.trace:
            self.trace(f"MODE {mode.value}")

    def home_floors_for(self, mode):
        cars = self.elevators
        top = len(self.floors)

        if mode is Mode.QUIET:
            return {}  # no home floors

        if mode is Mode.LOBBY:
            return {car: LOBBY for car in cars}

        if mode is Mode.SPREAD:
            return dict(zip(cars, evenly_spaced_floors(len(cars), LOBBY, top)))

        # MIXED
        num_lobby_cars = ceil(len(cars) * self.lobby_share)
        lobby_cars = cars[:num_lobby_cars]
        upper_cars = cars[num_lobby_cars:]

        homes = {car: LOBBY for car in lobby_cars}
        homes.update(zip(upper_cars,
                         evenly_spaced_floors(len(upper_cars), LOBBY + 1, top)))
        return homes

    # -------------- Decisions -----------------

    def next_action(self, elevator):
        scheduled_mode = self.mode_at(self.now)
        if scheduled_mode is not self.mode:
            self.set_mode(scheduled_mode)

        # Serve calls exactly like LOOK; go home instead of waiting.
        action = super().next_action(elevator)

        if action[0] == "WAIT" and self.mode is not Mode.QUIET:
            return self.go_home(elevator)

        return action

    def go_home(self, elevator):
        home = self.home_floor[elevator]

        if elevator.floor == home:
            return "WAIT", 0

        return "MOVE", 1 if home > elevator.floor else -1