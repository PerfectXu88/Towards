from dataclasses import dataclass

import numpy as np

from TRICOD.platooning.config import ObservationConfig
from TRICOD.platooning.state import Vehicle, VehicleKind, World


@dataclass(frozen=True)
class Observation:
    local: tuple[np.ndarray, ...]
    global_features: np.ndarray
    perceived_world: World


def features(vehicles: list[Vehicle], observer: Vehicle) -> np.ndarray:
    return np.asarray([[
        *(v.position - observer.position), *(v.velocity - observer.velocity),
        float(v.kind is VehicleKind.CAV)
    ] for v in vehicles],
                      dtype=np.float32).reshape(-1, 5)


def observe(world: World, config: ObservationConfig) -> Observation:
    detected = {}
    local = []
    for ego in world.platoon:
        visible = [v for v in world.vehicles if abs(v.x - ego.x) <= config.vision_distance]
        visible.sort(key=lambda v: (v.identifier != ego.identifier, abs(v.x - ego.x), v.identifier))
        local.append(features(visible, ego))
        detected.update((v.identifier, v) for v in visible)
    vehicles = sorted(detected.values(), key=lambda v: v.identifier)
    reference = max(world.platoon, key=lambda v: v.x)
    perceived = world.subset(set(detected))
    return Observation(tuple(local), features(vehicles, reference), perceived)
