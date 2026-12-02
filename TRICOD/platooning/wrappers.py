from functools import partial

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from TRICOD.platooning.environment import PlatooningEnvironment
from TRICOD.platooning.scenarios.generation import Scenario


def centralized_features(observation, maximum_vehicles: int) -> dict[str, np.ndarray]:
    features = observation.global_features
    if len(features) > maximum_vehicles:
        order = np.argsort(np.abs(features[:, 0]), kind="stable")[:maximum_vehicles]
        features = features[order]
    padded = np.zeros((maximum_vehicles, 5), dtype=np.float32)
    present = np.zeros(maximum_vehicles, dtype=np.float32)
    padded[:len(features)] = features
    present[:len(features)] = 1
    return {"features": padded, "present": present}


class CentralizedObservation(gym.ObservationWrapper):

    def __init__(self, env, maximum_vehicles: int = 128):
        super().__init__(env)
        if maximum_vehicles < env.unwrapped.settings.scenario.platoon_size:
            raise ValueError("Observation capacity must include the platoon")
        self.maximum_vehicles = maximum_vehicles
        self.observation_space = spaces.Dict({
            "features":
            spaces.Box(-np.inf, np.inf, (maximum_vehicles, 5), dtype=np.float32),
            "present":
            spaces.Box(0, 1, (maximum_vehicles, ), dtype=np.float32),
        })

    def observation(self, observation):
        return centralized_features(self.env.unwrapped.decision_observation(),
                                    self.maximum_vehicles)


class ScenarioMixture(gym.Wrapper):

    def __init__(self, env, scenarios: tuple[Scenario, ...] | None = None):
        super().__init__(env)
        self.scenarios = scenarios or tuple(
            Scenario(name) for name in env.unwrapped.settings.scenario.training_scenarios)
        self.scenario_rng = np.random.default_rng()

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.scenario_rng = np.random.default_rng(seed)
        options = dict(options or {})
        if "scenario" not in options:
            scenario = self.scenarios[int(self.scenario_rng.integers(len(self.scenarios)))]
            options["scenario"] = scenario.value
        return self.env.reset(seed=seed, options=options)


class MultiDiscretePlatoonAction(gym.ActionWrapper):

    def __init__(self, env):
        super().__init__(env)
        self.action_space = spaces.MultiDiscrete([5] * env.unwrapped.settings.scenario.platoon_size)

    def action(self, action):
        return tuple(int(value) for value in action)


def make_baseline_environment(settings, maximum_vehicles=128, scenario=None, render_mode=None):
    env = PlatooningEnvironment(settings,
                                scenario=scenario or Scenario.HUMAN_INTERFERENCE,
                                render_mode=render_mode)
    if scenario is None:
        env = ScenarioMixture(env)
    return CentralizedObservation(env, maximum_vehicles)


def make_vector_environment(settings,
                            count: int,
                            seed: int,
                            maximum_vehicles=128,
                            subprocess=False):
    from TRICOD.baselines.common.vec_env import DummyVecEnv, SubprocVecEnv

    if count < 1:
        raise ValueError("Vector environment count must be positive")
    factories = [
        partial(make_baseline_environment, settings, maximum_vehicles) for _ in range(count)
    ]
    wrapped = [partial(_monitored_environment, factory) for factory in factories]
    vector = SubprocVecEnv(wrapped, start_method="spawn") if subprocess else DummyVecEnv(wrapped)
    vector.seed(seed)
    return vector


def _monitored_environment(factory):
    from TRICOD.baselines.common.monitor import Monitor
    return Monitor(factory())
