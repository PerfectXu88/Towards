from dataclasses import dataclass

import numpy as np
import torch

from TRICOD.platooning.config import ExperimentConfig
from TRICOD.platooning.environment import PlatooningEnvironment
from TRICOD.platooning.decision.framework import TriCoD
from TRICOD.platooning.learning.policy import ActorCritic
from TRICOD.platooning.scenarios.generation import Scenario
from TRICOD.platooning.learning.trpo import TRPO, TrainingSample


@dataclass
class TrainingResult:
    seed: int
    model: ActorCritic
    updates: list[dict[str, float]]


def train_policy(config: ExperimentConfig, seed: int, device: str = "cpu") -> TrainingResult:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = ActorCritic(config.network).to(device)
    learner = TRPO(model, config.learning, config.trust_region)
    environment = PlatooningEnvironment(config)
    framework = TriCoD(config, model, int(rng.integers(2**32)))
    scenarios = tuple(Scenario(name) for name in config.scenario.training_scenarios)

    def reset():
        scenario = scenarios[int(rng.integers(len(scenarios)))]
        environment.reset(seed=int(rng.integers(2**32)), options={"scenario": scenario.value})
        return environment.decision_observation()

    observation = reset()
    updates = []
    steps = 0
    while steps < config.learning.total_steps:
        samples = []
        for _ in range(min(config.learning.rollout_steps, config.learning.total_steps - steps)):
            value = model.value(observation.global_features)
            decision = framework.reconfigure(observation)
            _, reward, terminated, truncated, _ = environment.step(decision.executed)
            next_observation = environment.decision_observation()
            next_value = 0.0 if terminated else model.value(next_observation.global_features)
            samples.append(
                TrainingSample(
                    observation.local,
                    observation.global_features,
                    np.array(decision.executed, dtype=np.int64),
                    decision.safety_mask,
                    decision.probabilities,
                    reward,
                    value,
                    next_value,
                    terminated,
                ))
            steps += 1
            observation = reset() if terminated or truncated else next_observation
        updates.append({"steps": float(steps), **learner.update(samples)})
    environment.close()
    return TrainingResult(seed, model, updates)


def train_three_seeds(config: ExperimentConfig, seeds: tuple[int, int,
                                                             int]) -> tuple[TrainingResult, ...]:
    if len(seeds) != 3 or len(set(seeds)) != 3:
        raise ValueError("The paper experiment requires three distinct training seeds")
    return tuple(train_policy(config, seed) for seed in seeds)
