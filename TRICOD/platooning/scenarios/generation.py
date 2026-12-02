from dataclasses import replace
from enum import Enum

import numpy as np

from TRICOD.platooning.config import ExperimentConfig
from TRICOD.platooning.state import Vehicle, VehicleKind, World
from TRICOD.platooning.scenarios.traffic import sample_driver


class Scenario(Enum):
    HUMAN_INTERFERENCE = "human_interference"
    TRAFFIC_ACCIDENT = "traffic_accident"
    FLOW_OSCILLATION = "flow_oscillation"
    MIXED_TRAFFIC = "mixed_traffic"
    ROAD_WORKS = "road_works"
    BLOCKED_LANE = "blocked_lane"

    @classmethod
    def paper_scenarios(cls):
        return (cls.HUMAN_INTERFERENCE, cls.TRAFFIC_ACCIDENT, cls.FLOW_OSCILLATION)


def subtract_interval(intervals: list[tuple[float, float]], lower: float,
                      upper: float) -> list[tuple[float, float]]:
    remaining = []
    for start, end in intervals:
        if upper <= start or lower >= end:
            remaining.append((start, end))
        else:
            if start < lower:
                remaining.append((start, lower))
            if upper < end:
                remaining.append((upper, end))
    return remaining


class ScenarioGenerator:

    def __init__(self, config: ExperimentConfig, rng: np.random.Generator):
        self.config = config
        self.rng = rng
        self.next_identifier = 0
        self.next_refresh = 0.0

    def random_position(self,
                        world: World,
                        bounds: tuple[float, float],
                        gap: float,
                        lane: int | None = None,
                        length: float | None = None,
                        width: float | None = None):
        length = self.config.vehicle.length if length is None else length
        width = self.config.vehicle.width if width is None else width
        available = {}
        lanes = range(world.lanes) if lane is None else (lane, )
        for candidate in lanes:
            intervals = [bounds]
            for other in world.vehicles:
                if abs(other.y - candidate * world.lane_width) > (width + other.width) / 2:
                    continue
                separation = (length + other.length) / 2 + gap
                intervals = subtract_interval(intervals, other.x - separation, other.x + separation)
            intervals = [(start, end) for start, end in intervals if end > start]
            if intervals:
                available[candidate] = intervals
        if not available:
            return None
        lane = int(self.rng.choice(list(available)))
        intervals = available[lane]
        lengths = np.array([end - start for start, end in intervals])
        index = int(self.rng.choice(len(intervals), p=lengths / lengths.sum()))
        x = float(self.rng.uniform(*intervals[index]))
        return x, lane

    def add_vehicle(self,
                    world: World,
                    kind: VehicleKind,
                    bounds: tuple[float, float],
                    speed: float,
                    gap: float,
                    lane: int | None = None,
                    length: float | None = None,
                    width: float | None = None) -> Vehicle | None:
        length = self.config.vehicle.length if length is None else length
        width = self.config.vehicle.width if width is None else width
        position = self.random_position(world, bounds, gap, lane, length, width)
        if position is None:
            return None
        x, lane = position
        vehicle = Vehicle(
            identifier=self.next_identifier,
            kind=kind,
            x=x,
            y=lane * world.lane_width,
            speed=speed,
            heading=0.0,
            length=length,
            width=width,
            target_lane=lane,
            target_speed=speed,
        )
        self.next_identifier += 1
        world.vehicles.append(vehicle)
        return vehicle

    def human_speed(self, scenario: Scenario) -> float:
        config = self.config.scenario
        if scenario is Scenario.FLOW_OSCILLATION:
            bounds = config.slow_speed if self.rng.random(
            ) < config.slow_probability else config.fast_speed
        else:
            bounds = config.human_speed
        return float(self.rng.uniform(*bounds))

    def populate_humans(self, world: World, scenario: Scenario, count: int) -> None:
        config = self.config.scenario
        bounds = (
            min(v.x for v in world.platoon) + config.traffic_window[0],
            max(v.x for v in world.platoon) + config.traffic_window[1],
        )
        profiles = (self.config.traffic.aggressive, self.config.traffic.neutral,
                    self.config.traffic.conservative)
        for _ in range(count):
            traffic = self.config.traffic
            draw = self.rng.random()
            kind = VehicleKind.HDV
            speed = self.human_speed(scenario)
            length, width = self.config.vehicle.length, self.config.vehicle.width
            if draw < traffic.truck_probability:
                kind = VehicleKind.TRUCK
                length = float(self.rng.uniform(*traffic.truck_length))
                width = traffic.truck_width
                speed = float(self.rng.uniform(*traffic.truck_speed))
            elif draw < traffic.truck_probability + traffic.service_probability:
                kind = VehicleKind.SERVICE
                speed = float(self.rng.uniform(*traffic.service_speed))
            gap = config.minimum_spawn_gap + config.spawn_time_headway * speed
            vehicle = self.add_vehicle(world, kind, bounds, speed, gap, length=length, width=width)
            if vehicle is None:
                break
            profile = profiles[int(self.rng.integers(len(profiles)))]
            vehicle.driver = sample_driver(profile, self.rng)
            if kind is VehicleKind.TRUCK:
                vehicle.driver = replace(vehicle.driver,
                                         desired_speed=speed,
                                         time_headway=max(1.5, vehicle.driver.time_headway),
                                         acceleration=min(1.2, vehicle.driver.acceleration))
            elif kind is VehicleKind.SERVICE:
                vehicle.driver = replace(vehicle.driver, desired_speed=speed, politeness=0.7)
            vehicle.target_speed = vehicle.driver.desired_speed

    def populate_facilities(self, world: World, scenario: Scenario) -> None:
        config = self.config.scenario
        leader_x = max(v.x for v in world.platoon)
        bounds = tuple(leader_x + offset for offset in config.obstacle_distance)
        if scenario is Scenario.ROAD_WORKS:
            length = float(self.rng.uniform(*config.work_zone_length))
            position = self.random_position(world,
                                            bounds,
                                            config.minimum_spawn_gap,
                                            length=length,
                                            width=config.lane_width)
            if position is None:
                raise ValueError("No feasible placement for the work zone")
            center, lane = position
            start, end = center - length / 2, center + length / 2
            spacing = float(self.rng.uniform(*config.work_zone_spacing))
            count = max(2, int(length / spacing))
            for index, x in enumerate(np.linspace(start, end, count)):
                kind = VehicleKind.CONE if index < 2 else VehicleKind.BARRIER
                size = (0.6, 0.6) if kind is VehicleKind.CONE else (3.0, 2.4)
                facility = self.add_vehicle(world, kind, (float(x - 0.25), float(x + 0.25)), 0.0,
                                            0.5, lane, *size)
                if facility is None:
                    raise ValueError("Work-zone spacing is incompatible with facility dimensions")
        if scenario is Scenario.BLOCKED_LANE:
            lane = int(self.rng.integers(world.lanes))
            count = int(self.rng.integers(config.disabled_count[0], config.disabled_count[1] + 1))
            for _ in range(count):
                if self.add_vehicle(world, VehicleKind.DISABLED, bounds, 0.0,
                                    config.minimum_spawn_gap, lane) is None:
                    raise ValueError("No feasible placement for a disabled vehicle")
            count = int(self.rng.integers(config.debris_count[0], config.debris_count[1] + 1))
            for _ in range(count):
                size = float(self.rng.uniform(0.4, 1.2))
                if self.add_vehicle(world,
                                    VehicleKind.DEBRIS,
                                    bounds,
                                    0.0,
                                    0.5,
                                    length=size,
                                    width=size) is None:
                    raise ValueError("No feasible placement for road debris")

    def create(self, scenario: Scenario) -> World:
        config = self.config.scenario
        self.next_identifier = 0
        world = World([], config.lanes, config.lane_width)
        for _ in range(config.platoon_size):
            vehicle = self.add_vehicle(
                world,
                VehicleKind.CAV,
                config.platoon_origin,
                float(self.rng.uniform(*config.platoon_speed)),
                float(self.rng.uniform(*config.platoon_spacing)),
            )
            if vehicle is None:
                raise ValueError("Platoon sampling region cannot accommodate the requested spacing")
        if scenario is Scenario.TRAFFIC_ACCIDENT:
            leader_x = max(v.x for v in world.platoon)
            bounds = tuple(leader_x + offset for offset in config.obstacle_distance)
            count = int(self.rng.integers(config.obstacle_count[0], config.obstacle_count[1] + 1))
            for _ in range(count):
                vehicle = self.add_vehicle(world, VehicleKind.OBSTACLE, bounds, 0.0,
                                           config.minimum_spawn_gap)
                if vehicle is None:
                    raise ValueError(
                        "Accident region cannot accommodate the requested obstructions")
        self.populate_facilities(world, scenario)
        count = int(self.rng.integers(config.human_count[0], config.human_count[1] + 1))
        self.populate_humans(world, scenario, count)
        self.next_refresh = float(self.rng.uniform(*config.refresh_interval))
        return world

    def refresh(self, world: World, scenario: Scenario) -> None:
        config = self.config.scenario
        if world.time < self.next_refresh:
            return
        lower = min(v.x for v in world.platoon) + config.traffic_window[0]
        upper = max(v.x for v in world.platoon) + config.traffic_window[1]
        world.vehicles = [
            v for v in world.vehicles if not v.kind.is_background or lower <= v.x <= upper
        ]
        count = int(self.rng.integers(config.refresh_count[0], config.refresh_count[1] + 1))
        self.populate_humans(world, scenario, count)
        self.next_refresh = world.time + float(self.rng.uniform(*config.refresh_interval))
