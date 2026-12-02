from dataclasses import dataclass
from typing import Protocol

import numpy as np

from TRICOD.platooning.config import ExperimentConfig
from TRICOD.platooning.decision.control import AdaptiveSwitch, DecisionMode, FormationLQR
from TRICOD.platooning.dynamics import Actuation
from TRICOD.platooning.observation import Observation
from TRICOD.platooning.decision.safety import SafetyDecision, SafetyProjection
from TRICOD.platooning.decision.supervisor import CooperativeSupervisor, CoordinationStatus


class LocalPolicy(Protocol):

    def probabilities(self, observations: tuple[np.ndarray, ...]) -> np.ndarray:
        ...


@dataclass(frozen=True)
class Decision:
    mode: DecisionMode
    safety: SafetyDecision | None
    actuations: dict[int, Actuation] | None
    coordination: CoordinationStatus | None = None


class TriCoD:

    def __init__(self, config: ExperimentConfig, policy: LocalPolicy, seed: int):
        if config.observation.vision_distance < config.safety.routine_safe_distance:
            raise ValueError("The routine safety region must lie within the observation range")
        self.policy = policy
        self.config = config
        self.switch = CooperativeSupervisor(
            config) if config.supervisor.enabled else AdaptiveSwitch(
                config.safety.routine_safe_distance)
        self.maintenance = FormationLQR(config)
        self.safety = SafetyProjection(config, np.random.default_rng(seed))

    def reconfigure(self, observation: Observation, deterministic: bool = False) -> SafetyDecision:
        probabilities = self.policy.probabilities(observation.local)
        return self.safety.project(observation.perceived_world, probabilities, deterministic)

    def decide(self, observation: Observation, deterministic: bool = True) -> Decision:
        world = observation.perceived_world
        mode = self.switch.select(world)
        if mode is DecisionMode.FORMATION_MAINTENANCE:
            if self.config.supervisor.enabled and self.config.supervisor.verify_maintenance:
                prediction = self.safety.twin.predict_control(world, self.maintenance.actuations)
                verified = all(
                    self.safety.twin.assess(prediction, v.identifier).collision_free
                    for v in world.platoon)
                if not verified:
                    self.switch.reject_maintenance(world)
                    mode = self.switch.mode
            if mode is DecisionMode.FORMATION_MAINTENANCE:
                return Decision(mode, None, self.maintenance.actuations(world),
                                getattr(self.switch, "status", None))
        return Decision(mode, self.reconfigure(observation, deterministic), None,
                        getattr(self.switch, "status", None))
