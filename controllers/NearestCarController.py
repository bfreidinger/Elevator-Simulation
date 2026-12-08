import heapq
from abc import ABC, abstractmethod
from collections import deque

from .SimpleElevatorController import SimpleElevatorController

#importing constants
from constants import DIRECTION_NAME, DWELL, IDLE, MOVING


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
