from dataclasses import dataclass

import numpy as np

from TRICOD.platooning.config import RewardConfig
from TRICOD.platooning.state import World, bumper_gap


@dataclass(frozen=True)
class Reward:
    total: float
    individual: np.ndarray
    system: float
    components: dict[str, np.ndarray | float]


def platooning_reward(world: World, config: RewardConfig) -> Reward:
    platoon = world.platoon
    speeds = np.array([v.velocity[0] for v in platoon])
    collision = -np.array([v.crashed for v in platoon], dtype=float)
    lane = -np.cos(
        np.pi * np.array([v.y - v.lane(world.lane_width) * world.lane_width for v in platoon]) / 4)
    forward = np.clip(
        (speeds - config.minimum_speed) / (config.maximum_speed - config.minimum_speed), 0, 1)
    acceleration = 1 - np.abs(
        np.array([v.acceleration for v in platoon]) / config.maximum_acceleration)
    individual = (config.collision_weight * collision + config.lane_weight * lane +
                  config.speed_weight * forward + config.acceleration_weight * acceleration)
    formation = 1 - len({v.lane(world.lane_width) for v in platoon}) / world.lanes
    ordered = sorted(platoon, key=lambda v: v.x, reverse=True)
    gaps = np.array([bumper_gap(front, rear) for front, rear in zip(ordered, ordered[1:])])
    headway = -float(np.mean(np.abs(gaps - config.target_headway))) if len(gaps) else 0.0
    coordination = -float(np.mean(np.abs(speeds - speeds.mean())))
    system = config.formation_weight * formation + config.headway_weight * headway + config.coordination_weight * coordination
    return Reward(
        float(individual.mean() + system), individual, float(system), {
            "collision": collision,
            "lane": lane,
            "forward": forward,
            "acceleration": acceleration,
            "formation": formation,
            "headway": headway,
            "coordination": coordination,
        })
