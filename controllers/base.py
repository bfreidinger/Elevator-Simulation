import heapq
from abc import ABC, abstractmethod
from collections import deque



# This is an abstract class that all policies will inherit from. 
# It has fields for the floors and elevators so it can view the state of the system 
# (but NOT the size of queues).
class Controller(ABC):
    def __init__(self, floors, elevators):
        self.floors = floors
        self.elevators = elevators
        self.now = 0.0  # current simulation time, kept up to date by the simulation
        self.trace = None # set by simulation when verbose to see events with timestamps

    @abstractmethod
    def next_action(self, elevator):
        """Return ('MOVE', direction), ('OPEN', direction), or ('WAIT', 0)."""