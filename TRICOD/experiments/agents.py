from dataclasses import dataclass
from typing import Protocol

import numpy as np

from TRICOD.platooning.actions import Maneuver, decode_joint
from TRICOD.platooning.decision.framework import TriCoD
from TRICOD.platooning.decision.supervisor import CoordinationStatus
from TRICOD.platooning.dynamics import Actuation
from TRICOD.platooning.observation import Observation
from TRICOD.platooning.wrappers import centralized_features


@dataclass(frozen=True)
class Command:
    actions: tuple[Maneuver, ...] | None = None
    actuations: dict[int, Actuation] | None = None
    mode: str = "data_driven"
    verified: bool | None = None
    coordination: CoordinationStatus | None = None


class EvaluationAgent(Protocol):

    def reset(self, seed: int) -> None:
        ...

    def act(self, observation: Observation) -> Command:
        ...


class TriCoDAgent:

    def __init__(self, config, policy):
        self.config = config
        self.policy = policy

    def reset(self, seed: int) -> None:
        self.framework = TriCoD(self.config, self.policy, seed)

    def act(self, observation: Observation) -> Command:
        decision = self.framework.decide(observation)
        if decision.safety is None:
            return Command(actuations=decision.actuations,
                           mode=decision.mode.value,
                           coordination=decision.coordination)
        return Command(actions=decision.safety.executed,
                       mode=decision.mode.value,
                       verified=decision.safety.verified,
                       coordination=decision.coordination)


class BaselineAgent:

    def __init__(self, model, platoon_size: int, maximum_vehicles: int):
        self.model = model
        self.platoon_size = platoon_size
        self.maximum_vehicles = maximum_vehicles

    def reset(self, seed: int) -> None:
        self.state = None
        self.episode_start = np.array([True])

    def act(self, observation: Observation) -> Command:
        inputs = centralized_features(observation, self.maximum_vehicles)
        action, self.state = self.model.predict(
            inputs,
            state=self.state,
            episode_start=self.episode_start,
            deterministic=True,
        )
        self.episode_start[:] = False
        return Command(actions=decode_joint(int(np.asarray(action).item()), self.platoon_size))
