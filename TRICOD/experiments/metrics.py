from dataclasses import dataclass

import numpy as np

from TRICOD.platooning.state import VehicleKind, World, bumper_gap


@dataclass(frozen=True)
class SafetyMetrics:
    minimum_ttc: float
    maximum_drac: float


def safety_metrics(world: World) -> SafetyMetrics:
    minimum_ttc = float("inf")
    maximum_drac = 0.0
    for vehicle in world.platoon:
        for other in world.vehicles:
            if other.identifier == vehicle.identifier or other.lane(
                    world.lane_width) != vehicle.lane(world.lane_width):
                continue
            if other.x < vehicle.x:
                continue
            gap = bumper_gap(other, vehicle)
            closing_speed = vehicle.velocity[0] - other.velocity[0]
            if gap <= 0:
                maximum_drac = float("inf")
                if other.kind.is_background:
                    minimum_ttc = 0.0
            elif closing_speed > 0:
                maximum_drac = max(maximum_drac, closing_speed**2 / (2 * gap))
                if other.kind.is_background:
                    minimum_ttc = min(minimum_ttc, (other.x - vehicle.x) / closing_speed)
    return SafetyMetrics(float(minimum_ttc), float(maximum_drac))


class EpisodeMetrics:

    def __init__(self, config=None):
        self.config = config
        self.speed_sum = 0.0
        self.speed_count = 0
        self.gap_sum = 0.0
        self.gap_count = 0
        self.minimum_ttc = float("inf")
        self.maximum_drac = 0.0
        self.total_reward = 0.0
        self.decision_time = 0.0
        self.steps = 0
        self.unverified = 0
        self.previous_mode = None
        self.mode_switches = 0
        self.previous_time = 0.0
        self.previous_acceleration = {}
        self.previous_lane = {}
        self.jerk_integral = 0.0
        self.speed_spread_integral = 0.0
        self.formation_time = 0.0
        self.observed_time = 0.0
        self.lane_changes = 0
        self.recovery_started = None
        self.recovery_durations = []

    def update(self,
               world: World,
               reward: float,
               decision_time: float,
               verified: bool | None,
               mode: str | None = None):
        platoon = sorted(world.platoon, key=lambda v: v.x, reverse=True)
        dt = max(0.0, world.time - self.previous_time)
        self.observed_time += dt
        self.speed_spread_integral += float(np.std([v.speed for v in platoon])) * dt
        lateral_tolerance = self.config.supervisor.lateral_tolerance if self.config else 0.3
        heading_tolerance = self.config.supervisor.heading_tolerance if self.config else 0.06
        formed = len({v.lane(world.lane_width)
                      for v in platoon}) == 1 and all(
                          v.target_lane == v.lane(world.lane_width)
                          and abs(v.y - v.target_lane * world.lane_width) <= lateral_tolerance
                          and abs(v.heading) <= heading_tolerance for v in platoon)
        if formed:
            self.formation_time += dt
            if self.recovery_started is not None:
                self.recovery_durations.append(world.time - self.recovery_started)
                self.recovery_started = None
        elif self.recovery_started is None:
            self.recovery_started = self.previous_time
        for vehicle in platoon:
            identifier = vehicle.identifier
            if identifier in self.previous_acceleration:
                self.jerk_integral += abs(vehicle.acceleration -
                                          self.previous_acceleration[identifier])
            lane = vehicle.lane(world.lane_width)
            if identifier in self.previous_lane:
                self.lane_changes += int(lane != self.previous_lane[identifier])
            self.previous_acceleration[identifier] = vehicle.acceleration
            self.previous_lane[identifier] = lane
        if mode is not None:
            if self.previous_mode is not None:
                self.mode_switches += int(mode != self.previous_mode)
            self.previous_mode = mode
        self.previous_time = world.time
        self.speed_sum += sum(v.velocity[0] for v in platoon)
        self.speed_count += len(platoon)
        self.gap_sum += sum(bumper_gap(front, rear) for front, rear in zip(platoon, platoon[1:]))
        self.gap_count += max(0, len(platoon) - 1)
        safety = safety_metrics(world)
        self.minimum_ttc = min(self.minimum_ttc, safety.minimum_ttc)
        self.maximum_drac = max(self.maximum_drac, safety.maximum_drac)
        self.total_reward += reward
        self.decision_time += decision_time
        self.steps += 1
        self.unverified += int(verified is False)

    def result(self, world: World, completed: bool) -> dict:
        return {
            "mean_speed":
            float(self.speed_sum / max(self.speed_count, 1)),
            "mean_headway":
            float(self.gap_sum / max(self.gap_count, 1)),
            "minimum_ttc":
            self.minimum_ttc,
            "maximum_drac":
            self.maximum_drac,
            "collided":
            any(v.crashed for v in world.platoon),
            "completed":
            completed,
            "total_reward":
            self.total_reward,
            "mean_decision_seconds":
            self.decision_time / max(self.steps, 1),
            "unverified_decisions":
            self.unverified,
            "mode_switches":
            self.mode_switches,
            "formation_time_fraction":
            self.formation_time / max(self.observed_time, 1e-9),
            "mean_speed_dispersion":
            self.speed_spread_integral / max(self.observed_time, 1e-9),
            "mean_absolute_jerk":
            self.jerk_integral / max(self.observed_time * len(world.platoon), 1e-9),
            "lane_changes":
            self.lane_changes,
            "recovery_durations":
            self.recovery_durations.copy(),
            "unfinished_recoveries":
            int(self.recovery_started is not None),
        }


def aggregate_episodes(episodes: list[dict]) -> dict:
    if not episodes:
        raise ValueError("At least one episode is required")
    return {
        "episodes":
        len(episodes),
        "mean_speed":
        float(np.mean([episode["mean_speed"] for episode in episodes])),
        "mean_headway":
        float(np.mean([episode["mean_headway"] for episode in episodes])),
        "mean_reward":
        float(np.mean([episode["total_reward"] for episode in episodes])),
        "collision_rate":
        float(np.mean([episode["collided"] for episode in episodes])),
        "pass_rate":
        float(np.mean([episode["completed"] for episode in episodes])),
        "minimum_ttc":
        min(episode["minimum_ttc"] for episode in episodes),
        "maximum_drac":
        max(episode["maximum_drac"] for episode in episodes),
        "mean_decision_seconds":
        float(np.mean([episode["mean_decision_seconds"] for episode in episodes])),
        "mean_mode_switches":
        float(np.mean([episode["mode_switches"] for episode in episodes])),
        "mean_formation_time_fraction":
        float(np.mean([episode["formation_time_fraction"] for episode in episodes])),
        "mean_speed_dispersion":
        float(np.mean([episode["mean_speed_dispersion"] for episode in episodes])),
        "mean_absolute_jerk":
        float(np.mean([episode["mean_absolute_jerk"] for episode in episodes])),
        "completed_recoveries":
        sum(len(episode["recovery_durations"]) for episode in episodes),
        "unfinished_recoveries":
        sum(episode["unfinished_recoveries"] for episode in episodes),
    }
