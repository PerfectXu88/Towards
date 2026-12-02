from dataclasses import dataclass


@dataclass(frozen=True)
class VehicleConfig:
    length: float
    width: float
    wheelbase: float
    maximum_speed: float
    maximum_acceleration: float
    maximum_deceleration: float
    maximum_steering: float


@dataclass(frozen=True)
class ControlConfig:
    cruise_speed: float
    speed_increment: float
    speed_gain: float
    lateral_gain: float
    heading_gain: float
    standstill_gap: float
    time_headway: float
    state_cost: tuple[float, float]
    input_cost: float


@dataclass(frozen=True)
class BehaviorDistribution:
    desired_speed: tuple[float, float]
    time_headway: tuple[float, float]
    minimum_gap: tuple[float, float]
    acceleration: tuple[float, float]
    comfortable_braking: tuple[float, float]
    politeness: tuple[float, float]
    lane_change_gain: tuple[float, float]
    safe_braking: tuple[float, float]


@dataclass(frozen=True)
class TrafficConfig:
    aggressive: BehaviorDistribution
    neutral: BehaviorDistribution
    conservative: BehaviorDistribution
    braking_probability_per_second: float
    braking_duration: tuple[float, float]
    braking_deceleration: tuple[float, float]
    truck_probability: float = 0.0
    service_probability: float = 0.0
    truck_length: tuple[float, float] = (9.0, 14.0)
    truck_width: float = 2.5
    truck_speed: tuple[float, float] = (18.0, 25.0)
    service_speed: tuple[float, float] = (8.0, 15.0)


@dataclass(frozen=True)
class ScenarioConfig:
    lane_width: float
    platoon_origin: tuple[float, float]
    platoon_spacing: tuple[float, float]
    platoon_speed: tuple[float, float]
    human_count: tuple[int, int]
    traffic_window: tuple[float, float]
    human_speed: tuple[float, float]
    slow_speed: tuple[float, float]
    fast_speed: tuple[float, float]
    slow_probability: float
    minimum_spawn_gap: float
    spawn_time_headway: float
    obstacle_count: tuple[int, int]
    obstacle_distance: tuple[float, float]
    refresh_interval: tuple[float, float]
    refresh_count: tuple[int, int]
    episode_duration: float
    completion_distance: float
    lanes: int = 3
    platoon_size: int = 3
    frequency: int = 15
    work_zone_length: tuple[float, float] = (40.0, 100.0)
    work_zone_spacing: tuple[float, float] = (8.0, 12.0)
    disabled_count: tuple[int, int] = (1, 3)
    debris_count: tuple[int, int] = (2, 6)
    training_scenarios: tuple[str,
                              ...] = ("human_interference", "traffic_accident", "flow_oscillation")


@dataclass(frozen=True)
class ObservationConfig:
    vision_distance: float


@dataclass(frozen=True)
class RewardConfig:
    collision_weight: float
    lane_weight: float
    speed_weight: float
    acceleration_weight: float
    formation_weight: float
    headway_weight: float
    coordination_weight: float
    minimum_speed: float
    maximum_speed: float
    maximum_acceleration: float
    target_headway: float


@dataclass(frozen=True)
class SafetyConfig:
    prediction_steps: int
    clearance: float
    routine_safe_distance: float
    priority_noise: float
    collision_geometry: str = "circle"


@dataclass(frozen=True)
class NetworkConfig:
    hidden_sizes: tuple[int, ...] = (128, )
    architecture: str = "mlp"
    model_size: int = 128
    attention_heads: int = 4
    attention_layers: int = 2
    expansion: int = 3
    interaction_radius: float = 100.0
    distance_scale: float = 100.0
    speed_scale: float = 30.0
    lane_scale: float = 4.0
    risk_prior: bool = True


@dataclass(frozen=True)
class SupervisorConfig:
    enabled: bool = False
    recovery_duration: float = 1.0
    minimum_reconfiguration_duration: float = 0.5
    clearance_hysteresis: float = 10.0
    critical_ttc: float = 3.0
    critical_headway: float = 0.6
    lateral_tolerance: float = 0.3
    heading_tolerance: float = 0.06
    speed_spread_tolerance: float = 3.0
    verify_maintenance: bool = True


@dataclass(frozen=True)
class TrustRegionConfig:
    maximum_kl: float
    conjugate_gradient_steps: int
    conjugate_gradient_tolerance: float
    damping: float
    backtracking_steps: int
    backtracking_ratio: float
    value_epochs: int


@dataclass(frozen=True)
class LearningConfig:
    learning_rate: float = 5e-4
    rollout_steps: int = 256
    total_steps: int = 100_000
    value_weight: float = 1.0
    entropy_weight: float = 0.01
    minibatch_size: int = 128
    discount: float = 0.8


@dataclass(frozen=True)
class SimulationConfig:
    substeps: int = 1
    screen_width: int = 1200
    screen_height: int = 300
    scaling: float = 5.5
    record_history: bool = False
    offscreen_rendering: bool = True


@dataclass(frozen=True)
class ExperimentConfig:
    vehicle: VehicleConfig
    control: ControlConfig
    traffic: TrafficConfig
    scenario: ScenarioConfig
    observation: ObservationConfig
    reward: RewardConfig
    safety: SafetyConfig
    network: NetworkConfig
    trust_region: TrustRegionConfig
    learning: LearningConfig = LearningConfig()
    simulation: SimulationConfig = SimulationConfig()
    supervisor: SupervisorConfig = SupervisorConfig()
