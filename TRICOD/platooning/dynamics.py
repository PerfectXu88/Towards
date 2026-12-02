from dataclasses import dataclass

import numpy as np

from TRICOD.platooning.config import ControlConfig, VehicleConfig
from TRICOD.platooning.state import Vehicle, World


@dataclass(frozen=True)
class Actuation:
    acceleration: float
    steering: float

    def as_dict(self) -> dict[str, float]:
        return {"acceleration": self.acceleration, "steering": self.steering}


def track_target(vehicle: Vehicle, world: World, control: ControlConfig,
                 limits: VehicleConfig) -> Actuation:
    native = world.native_vehicle(vehicle.identifier)
    lane_index = (*native.target_lane_index[:2], vehicle.target_lane)
    steering = native.steering_control(lane_index)
    acceleration = native.speed_control(vehicle.target_speed)
    return Actuation(
        float(np.clip(acceleration, -limits.maximum_deceleration, limits.maximum_acceleration)),
        float(np.clip(steering, -limits.maximum_steering, limits.maximum_steering)),
    )


def circle_clearance(first: Vehicle, second: Vehicle) -> float:
    return float(
        np.linalg.norm(first.position - second.position) - (first.length + second.length) / 2)


def rectangle_clearance(first: Vehicle, second: Vehicle) -> float:

    def basis(vehicle):
        forward = np.array([np.cos(vehicle.heading), np.sin(vehicle.heading)])
        return forward, np.array([-forward[1], forward[0]])

    first_axes, second_axes = basis(first), basis(second)
    displacement = second.position - first.position
    margins = []
    for axis in (*first_axes, *second_axes):
        first_radius = abs(axis @ first_axes[0]) * first.length / 2 + abs(
            axis @ first_axes[1]) * first.width / 2
        second_radius = abs(axis @ second_axes[0]) * second.length / 2 + abs(
            axis @ second_axes[1]) * second.width / 2
        margins.append(abs(float(axis @ displacement)) - first_radius - second_radius)
    return float(max(margins))
