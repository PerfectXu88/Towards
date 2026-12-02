from copy import deepcopy
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from TRICOD.highway_env.road.road import Road


class VehicleKind(Enum):
    CAV = "cav"
    HDV = "hdv"
    OBSTACLE = "obstacle"
    TRUCK = "truck"
    SERVICE = "service"
    DISABLED = "disabled"
    CONE = "cone"
    BARRIER = "barrier"
    DEBRIS = "debris"

    @property
    def is_background(self) -> bool:
        return self in (VehicleKind.HDV, VehicleKind.TRUCK, VehicleKind.SERVICE)

    @property
    def is_static(self) -> bool:
        return self not in (VehicleKind.CAV, VehicleKind.HDV, VehicleKind.TRUCK,
                            VehicleKind.SERVICE)


@dataclass(frozen=True)
class Driver:
    desired_speed: float
    time_headway: float
    minimum_gap: float
    acceleration: float
    comfortable_braking: float
    politeness: float
    lane_change_gain: float
    safe_braking: float


@dataclass
class Vehicle:
    identifier: int
    kind: VehicleKind
    x: float
    y: float
    speed: float
    heading: float
    length: float
    width: float
    target_lane: int
    target_speed: float
    acceleration: float = 0.0
    steering: float = 0.0
    crashed: bool = False
    driver: Driver | None = None

    @property
    def position(self) -> np.ndarray:
        return np.array([self.x, self.y])

    @property
    def velocity(self) -> np.ndarray:
        beta = np.arctan(0.5 * np.tan(self.steering))
        return self.speed * np.array([np.cos(self.heading + beta), np.sin(self.heading + beta)])

    def lane(self, lane_width: float) -> int:
        return int(np.floor(self.y / lane_width + 0.5))


@dataclass
class World:
    vehicles: list[Vehicle]
    lanes: int
    lane_width: float
    time: float = 0.0
    road: "Road | None" = None

    @property
    def platoon(self) -> list[Vehicle]:
        return sorted(
            (v for v in self.vehicles if v.kind is VehicleKind.CAV),
            key=lambda v: v.identifier,
        )

    def vehicle(self, identifier: int) -> Vehicle:
        return next(v for v in self.vehicles if v.identifier == identifier)

    def clone(self) -> "World":
        return deepcopy(self)

    def subset(self, identifiers: set[int]) -> "World":
        world = self.clone()
        world.vehicles = [v for v in world.vehicles if v.identifier in identifiers]
        if world.road is not None:
            world.road.vehicles = [v for v in world.road.vehicles if v.identifier in identifiers]
            world.road.objects = [v for v in world.road.objects if v.identifier in identifiers]
        return world

    def native_vehicle(self, identifier: int):
        if self.road is None:
            raise RuntimeError("The world is not attached to a Highway-Env road")
        return next(v for v in self.road.vehicles + self.road.objects if v.identifier == identifier)

    def neighbors(self, ego: Vehicle, lane: int) -> tuple[Vehicle | None, Vehicle | None]:
        others = [
            v for v in self.vehicles
            if v.identifier != ego.identifier and v.lane(self.lane_width) == lane
        ]
        front = min((v for v in others if v.x >= ego.x), key=lambda v: v.x, default=None)
        rear = max((v for v in others if v.x < ego.x), key=lambda v: v.x, default=None)
        return front, rear

    def on_road(self, vehicle: Vehicle) -> bool:
        lower = -self.lane_width / 2 + vehicle.width / 2
        upper = (self.lanes - 0.5) * self.lane_width - vehicle.width / 2
        return lower <= vehicle.y <= upper


def bumper_gap(front: Vehicle, rear: Vehicle) -> float:
    return front.x - rear.x - (front.length + rear.length) / 2
