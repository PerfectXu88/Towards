from enum import IntEnum

import numpy as np

from TRICOD.platooning.config import ControlConfig, VehicleConfig
from TRICOD.platooning.state import Vehicle, World


class Maneuver(IntEnum):
    LEFT = 0
    CRUISE = 1
    RIGHT = 2
    ACCELERATE = 3
    DECELERATE = 4


def encode_joint(actions: tuple[Maneuver, ...]) -> int:
    return sum(int(action) * 5**index for index, action in enumerate(actions))


def decode_joint(code: int, platoon_size: int) -> tuple[Maneuver, ...]:
    if not 0 <= code < 5**platoon_size:
        raise ValueError("Joint action is outside the quinary action space")
    return tuple(Maneuver((code // 5**index) % 5) for index in range(platoon_size))


def legal_actions(vehicle: Vehicle, world: World, limits: VehicleConfig) -> np.ndarray:
    return np.array([
        vehicle.target_lane > 0,
        True,
        vehicle.target_lane < world.lanes - 1,
        vehicle.target_speed < limits.maximum_speed,
        vehicle.target_speed > 0,
    ],
                    dtype=bool)


def set_target(vehicle: Vehicle, action: Maneuver, control: ControlConfig,
               limits: VehicleConfig) -> None:
    if action is Maneuver.LEFT:
        vehicle.target_lane -= 1
    elif action is Maneuver.RIGHT:
        vehicle.target_lane += 1
    elif action is Maneuver.ACCELERATE:
        vehicle.target_speed = min(limits.maximum_speed,
                                   vehicle.target_speed + control.speed_increment)
    elif action is Maneuver.DECELERATE:
        vehicle.target_speed = max(0.0, vehicle.target_speed - control.speed_increment)
