from enum import Enum

import numpy as np
from scipy.linalg import solve_discrete_are

from TRICOD.platooning.config import ExperimentConfig
from TRICOD.platooning.dynamics import Actuation, track_target
from TRICOD.platooning.state import VehicleKind, World, bumper_gap


class DecisionMode(Enum):
    FORMATION_MAINTENANCE = "S1"
    FORMATION_RECONFIGURATION = "S2"


class AdaptiveSwitch:

    def __init__(self, safe_distance: float):
        self.safe_distance = safe_distance
        self.mode = DecisionMode.FORMATION_RECONFIGURATION

    def select(self, world: World) -> DecisionMode:
        platoon = world.platoon
        aligned = len({v.lane(world.lane_width) for v in platoon}) == 1
        aligned = aligned and all(v.target_lane == v.lane(world.lane_width) for v in platoon)
        lower = min(v.x - v.length / 2 for v in platoon) - self.safe_distance
        upper = max(v.x + v.length / 2 for v in platoon) + self.safe_distance
        clear = not any(v.kind is not VehicleKind.CAV and lower <= v.x <= upper
                        for v in world.vehicles)
        self.mode = DecisionMode.FORMATION_MAINTENANCE if aligned and clear else DecisionMode.FORMATION_RECONFIGURATION
        return self.mode


class FormationLQR:

    def __init__(self, config: ExperimentConfig):
        self.config = config
        dt = 1 / config.scenario.frequency
        headway = config.control.time_headway
        state = np.array([[1, dt], [0, 1]])
        control = np.array([[-headway * dt - dt**2 / 2], [-dt]])
        state_cost = np.diag(config.control.state_cost)
        input_cost = np.array([[config.control.input_cost]])
        riccati = solve_discrete_are(state, control, state_cost, input_cost)
        self.gain = np.linalg.solve(input_cost + control.T @ riccati @ control,
                                    control.T @ riccati @ state)

    def actuations(self, world: World) -> dict[int, Actuation]:
        ordered = sorted(world.platoon, key=lambda v: v.x, reverse=True)
        commands = {}
        for index, vehicle in enumerate(ordered):
            steering = track_target(vehicle, world, self.config.control,
                                    self.config.vehicle).steering
            if index == 0:
                acceleration = self.config.control.speed_gain * (self.config.control.cruise_speed -
                                                                 vehicle.speed)
            else:
                predecessor = ordered[index - 1]
                target_gap = self.config.control.standstill_gap + self.config.control.time_headway * vehicle.speed
                state = np.array([
                    bumper_gap(predecessor, vehicle) - target_gap, predecessor.speed - vehicle.speed
                ])
                acceleration = float((-self.gain @ state).item())
            commands[vehicle.identifier] = Actuation(float(acceleration), steering)
        return commands
