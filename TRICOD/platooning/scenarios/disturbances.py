import numpy as np

from TRICOD.platooning.config import TrafficConfig
from TRICOD.platooning.dynamics import Actuation
from TRICOD.platooning.state import VehicleKind, World


class HumanInterference:

    def __init__(self, config: TrafficConfig, rng: np.random.Generator):
        self.config = config
        self.rng = rng
        self.braking: dict[int, tuple[float, float]] = {}

    def apply(self, world: World, commands: dict[int, Actuation], dt: float) -> None:
        probability = 1 - np.exp(-self.config.braking_probability_per_second * dt)
        self.braking = {
            identifier: event
            for identifier, event in self.braking.items()
            if identifier in commands and world.time < event[0]
        }
        for vehicle in world.vehicles:
            if vehicle.identifier not in commands:
                continue
            _, rear = world.neighbors(vehicle, vehicle.lane(world.lane_width))
            if vehicle.identifier not in self.braking and rear is not None and rear.kind is VehicleKind.CAV:
                if self.rng.random() < probability:
                    end = world.time + self.rng.uniform(*self.config.braking_duration)
                    deceleration = self.rng.uniform(*self.config.braking_deceleration)
                    self.braking[vehicle.identifier] = (end, deceleration)
            if vehicle.identifier in self.braking:
                _, deceleration = self.braking[vehicle.identifier]
                command = commands[vehicle.identifier]
                commands[vehicle.identifier] = Actuation(min(command.acceleration, -deceleration),
                                                         command.steering)
