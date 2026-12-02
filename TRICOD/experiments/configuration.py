import json
from dataclasses import asdict, fields, is_dataclass, replace
from pathlib import Path
from typing import get_origin, get_type_hints

from TRICOD.platooning.config import (
    BehaviorDistribution,
    ControlConfig,
    ExperimentConfig,
    LearningConfig,
    NetworkConfig,
    ObservationConfig,
    RewardConfig,
    SafetyConfig,
    ScenarioConfig,
    SimulationConfig,
    TrafficConfig,
    TrustRegionConfig,
    VehicleConfig,
)


def reference_config() -> ExperimentConfig:
    aggressive = BehaviorDistribution(
        desired_speed=(28, 33),
        time_headway=(0.6, 1.0),
        minimum_gap=(2, 4),
        acceleration=(2.5, 3.0),
        comfortable_braking=(3, 5),
        politeness=(0, 0.1),
        lane_change_gain=(0.1, 0.3),
        safe_braking=(3, 5),
    )
    neutral = BehaviorDistribution(
        desired_speed=(25, 30),
        time_headway=(1.0, 1.5),
        minimum_gap=(3, 5),
        acceleration=(2, 3),
        comfortable_braking=(2, 4),
        politeness=(0.1, 0.3),
        lane_change_gain=(0.2, 0.4),
        safe_braking=(2, 4),
    )
    conservative = BehaviorDistribution(
        desired_speed=(20, 27),
        time_headway=(1.5, 2.0),
        minimum_gap=(4, 7),
        acceleration=(1, 2),
        comfortable_braking=(2, 3),
        politeness=(0.3, 0.6),
        lane_change_gain=(0.3, 0.6),
        safe_braking=(2, 3),
    )
    return ExperimentConfig(
        vehicle=VehicleConfig(
            length=5,
            width=2,
            wheelbase=2.5,
            maximum_speed=40,
            maximum_acceleration=3,
            maximum_deceleration=6,
            maximum_steering=0.6,
        ),
        control=ControlConfig(
            cruise_speed=30,
            speed_increment=2,
            speed_gain=1 / 0.6,
            lateral_gain=1 / 0.6,
            heading_gain=1 / 0.2,
            standstill_gap=3,
            time_headway=0.5,
            state_cost=(1, 1),
            input_cost=1,
        ),
        traffic=TrafficConfig(
            aggressive=aggressive,
            neutral=neutral,
            conservative=conservative,
            braking_probability_per_second=0.05,
            braking_duration=(0.5, 2),
            braking_deceleration=(3, 5),
        ),
        scenario=ScenarioConfig(
            lane_width=4,
            platoon_origin=(0, 100),
            platoon_spacing=(8, 15),
            platoon_speed=(25, 30),
            human_count=(15, 30),
            traffic_window=(-150, 500),
            human_speed=(20, 30),
            slow_speed=(5, 12),
            fast_speed=(25, 33),
            slow_probability=0.5,
            minimum_spawn_gap=3,
            spawn_time_headway=0.5,
            obstacle_count=(1, 5),
            obstacle_distance=(80, 250),
            refresh_interval=(2, 5),
            refresh_count=(1, 4),
            episode_duration=60,
            completion_distance=1000,
        ),
        observation=ObservationConfig(vision_distance=150),
        reward=RewardConfig(
            collision_weight=200,
            lane_weight=1,
            speed_weight=50,
            acceleration_weight=1,
            formation_weight=3,
            headway_weight=1,
            coordination_weight=2,
            minimum_speed=20,
            maximum_speed=33,
            maximum_acceleration=6,
            target_headway=10,
        ),
        safety=SafetyConfig(prediction_steps=30,
                            clearance=0,
                            routine_safe_distance=30,
                            priority_noise=1e-3),
        network=NetworkConfig(),
        trust_region=TrustRegionConfig(
            maximum_kl=0.01,
            conjugate_gradient_steps=10,
            conjugate_gradient_tolerance=1e-10,
            damping=0.1,
            backtracking_steps=10,
            backtracking_ratio=0.5,
            value_epochs=10,
        ),
        learning=LearningConfig(),
        simulation=SimulationConfig(),
    )


def dataclass_from_mapping(cls, values: dict):
    hints = get_type_hints(cls)
    names = {field.name for field in fields(cls)}
    unknown = set(values) - names
    if unknown:
        raise ValueError(f"Unknown {cls.__name__} fields: {sorted(unknown)}")
    result = {}
    for name, value in values.items():
        annotation = hints[name]
        if is_dataclass(annotation):
            value = dataclass_from_mapping(annotation, value)
        elif get_origin(annotation) is tuple:
            value = tuple(value)
        result[name] = value
    return cls(**result)


def merge_mapping(base: dict, updates: dict) -> dict:
    merged = dict(base)
    for name, value in updates.items():
        merged[name] = merge_mapping(merged[name], value) if isinstance(value, dict) and isinstance(
            merged.get(name), dict) else value
    return merged


def validate_config(config: ExperimentConfig) -> None:
    if config.scenario.platoon_size < 1 or config.scenario.lanes < 1:
        raise ValueError("Platoon and lane counts must be positive")
    if config.scenario.frequency <= 0 or config.simulation.substeps < 1:
        raise ValueError("Simulation and decision frequencies must be positive")
    if config.observation.vision_distance < config.safety.routine_safe_distance:
        raise ValueError("The routine safety region must be observable")
    if config.reward.maximum_speed <= config.reward.minimum_speed:
        raise ValueError("Reward speed bounds must be ordered")
    if not config.network.hidden_sizes or min(config.network.hidden_sizes) < 1:
        raise ValueError("Network widths must be positive")
    if config.safety.prediction_steps < 1 or config.safety.clearance < 0:
        raise ValueError("Invalid safety prediction horizon or clearance")
    if not 0 <= config.scenario.slow_probability <= 1 or not 0 <= config.learning.discount < 1:
        raise ValueError("Invalid mixture probability or discount factor")
    if config.trust_region.maximum_kl <= 0 or not 0 < config.trust_region.backtracking_ratio < 1:
        raise ValueError("Invalid trust-region parameters")
    network = config.network
    if network.architecture not in ("mlp", "relational"):
        raise ValueError("Unknown network architecture")
    if min(network.model_size, network.attention_heads, network.attention_layers,
           network.expansion) < 1:
        raise ValueError("Attention dimensions must be positive")
    if network.model_size % network.attention_heads:
        raise ValueError("Attention width must be divisible by its head count")
    if min(network.interaction_radius, network.distance_scale, network.speed_scale,
           network.lane_scale) <= 0:
        raise ValueError("Geometry scales must be positive")
    if config.safety.collision_geometry not in ("circle", "rectangle"):
        raise ValueError("Unknown collision geometry")
    traffic = config.traffic
    if min(traffic.truck_probability, traffic.service_probability
           ) < 0 or traffic.truck_probability + traffic.service_probability > 1:
        raise ValueError("Traffic mixture probabilities must sum to at most one")
    if traffic.truck_width >= config.scenario.lane_width:
        raise ValueError("Truck width must fit within a lane")
    supervisor = config.supervisor
    if min(supervisor.recovery_duration, supervisor.minimum_reconfiguration_duration,
           supervisor.clearance_hysteresis, supervisor.critical_ttc, supervisor.critical_headway,
           supervisor.lateral_tolerance, supervisor.heading_tolerance,
           supervisor.speed_spread_tolerance) < 0:
        raise ValueError("Supervisor thresholds must be nonnegative")
    if supervisor.enabled and config.observation.vision_distance < config.safety.routine_safe_distance + supervisor.clearance_hysteresis:
        raise ValueError("The recovery safety region must be observable")
    from TRICOD.platooning.scenarios.generation import Scenario
    if not config.scenario.training_scenarios:
        raise ValueError("At least one training scenario is required")
    for name in config.scenario.training_scenarios:
        Scenario(name)
    for section in (config.scenario, config.traffic, config.traffic.aggressive,
                    config.traffic.neutral, config.traffic.conservative):
        for field in fields(section):
            value = getattr(section, field.name)
            if isinstance(value, tuple) and len(value) == 2 and all(
                    isinstance(item, (int, float)) for item in value) and value[0] > value[1]:
                raise ValueError(f"Invalid sampling interval: {field.name}")


def extended_config() -> ExperimentConfig:
    from TRICOD.platooning.scenarios.generation import Scenario
    config = reference_config()
    return replace(
        config,
        traffic=replace(config.traffic, truck_probability=0.2, service_probability=0.1),
        scenario=replace(config.scenario, training_scenarios=tuple(s.value for s in Scenario)),
        network=replace(config.network, architecture="relational"),
        safety=replace(config.safety, collision_geometry="rectangle"),
        supervisor=replace(config.supervisor, enabled=True),
    )


def load_config(path: str | Path | None = None) -> ExperimentConfig:
    values = asdict(reference_config())
    if path is not None:
        values = merge_mapping(values, json.loads(Path(path).read_text(encoding="utf-8")))
    config = dataclass_from_mapping(ExperimentConfig, values)
    validate_config(config)
    return config


def save_config(config: ExperimentConfig, path: str | Path) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(asdict(config), indent=2), encoding="utf-8")
