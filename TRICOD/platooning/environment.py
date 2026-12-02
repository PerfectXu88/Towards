import numpy as np

from TRICOD.highway_env.envs.common.abstract import AbstractEnv
from TRICOD.highway_env.envs.common.observation import observation_factory
from TRICOD.platooning.config import ExperimentConfig
from TRICOD.platooning.dynamics import Actuation
from TRICOD.platooning.observation import observe
from TRICOD.platooning.rewards import platooning_reward
from TRICOD.platooning.scenarios.disturbances import HumanInterference
from TRICOD.platooning.scenarios.generation import Scenario, ScenarioGenerator
from TRICOD.platooning.simulation import create_road, step_world, synchronize_population, synchronize_state
from TRICOD.platooning.spaces import JointPlatoonAction, PlatoonObservation


class PlatooningEnvironment(AbstractEnv):

    def __init__(self,
                 settings: ExperimentConfig | None = None,
                 config: dict | None = None,
                 scenario: Scenario | str = Scenario.HUMAN_INTERFERENCE,
                 render_mode: str | None = None):
        if settings is None:
            from TRICOD.experiments.configuration import reference_config
            settings = reference_config()
        self.settings = settings
        self.scenario = Scenario(scenario)
        self.world = None
        self.last_reward = None
        self.initial_positions = {}
        self.PERCEPTION_DISTANCE = settings.observation.vision_distance
        simulation = settings.simulation
        configuration = {
            "simulation_frequency": settings.scenario.frequency * simulation.substeps,
            "policy_frequency": settings.scenario.frequency,
            "screen_width": simulation.screen_width,
            "screen_height": simulation.screen_height,
            "scaling": simulation.scaling,
            "offscreen_rendering": simulation.offscreen_rendering,
            "show_trajectories": simulation.record_history,
            "observation": {
                "type": "PlatoonObservation"
            },
            "action": {
                "type": "JointPlatoonAction",
                "encoding": "quinary"
            },
        }
        configuration.update(config or {})
        super().__init__(configuration, render_mode)

    def define_spaces(self) -> None:
        self.action_type = JointPlatoonAction(self,
                                              self.config["action"].get("encoding", "quinary"))
        if self.config["observation"]["type"] == "PlatoonObservation":
            self.observation_type = PlatoonObservation(self)
        else:
            self.observation_type = observation_factory(self, self.config["observation"])
        self.action_space = self.action_type.space()
        self.observation_space = self.observation_type.space()

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        if options and "scenario" in options:
            self.scenario = Scenario(options["scenario"])
        return super().reset(seed=seed, options=options)

    def _reset(self) -> None:
        seeds = self.np_random.integers(0, 2**32, size=3)
        self.generator = ScenarioGenerator(self.settings, np.random.default_rng(seeds[0]))
        self.interference = HumanInterference(self.settings.traffic,
                                              np.random.default_rng(seeds[1]))
        self.world = self.generator.create(self.scenario)
        self.road = create_road(self.settings, np.random.default_rng(seeds[2]))
        self.world.road = self.road
        synchronize_population(self.world, self.settings)
        synchronize_state(self.world)
        self.controlled_vehicles = [
            self.world.native_vehicle(v.identifier) for v in self.world.platoon
        ]
        self.initial_positions = {v.identifier: v.x for v in self.world.platoon}
        self.last_reward = platooning_reward(self.world, self.settings.reward)

    def decision_observation(self):
        return observe(self.world, self.settings.observation)

    def step(self, action):
        return self._advance(action=action)

    def step_control(self, actuations: dict[int, Actuation]):
        if set(actuations) != {v.identifier for v in self.world.platoon}:
            raise ValueError("Actuations must cover exactly the platoon members")
        return self._advance(actuations=actuations)

    def _advance(self, action=None, actuations=None):
        if self.done:
            raise RuntimeError("Reset the environment before stepping a finished episode")
        if action is not None:
            self.action_type.act(action)
        interference = self.interference if self.scenario in (Scenario.HUMAN_INTERFERENCE,
                                                              Scenario.MIXED_TRAFFIC) else None
        for index in range(self.settings.simulation.substeps):
            step_world(self.world, self.settings, actuations, interference)
            self.steps += 1
            if index < self.settings.simulation.substeps - 1:
                self._automatic_rendering()
        self.time = self.world.time
        self.last_reward = platooning_reward(self.world, self.settings.reward)
        terminated = self._is_terminated()
        truncated = self._is_truncated() and not terminated
        self.done = terminated or truncated
        if not self.done:
            self.generator.refresh(self.world, self.scenario)
            synchronize_population(self.world, self.settings)
            synchronize_state(self.world)
        observation = self.observation_type.observe()
        info = self._info(observation, action)
        self.enable_auto_render = False
        if self.render_mode == "human":
            self.render()
        return observation, self.last_reward.total, terminated, truncated, info

    def _reward(self, action) -> float:
        return self.last_reward.total

    def _rewards(self, action) -> dict:
        return self.last_reward.components

    def _failed(self) -> bool:
        return any(v.crashed or not self.world.on_road(v) for v in self.world.platoon)

    def _completed(self) -> bool:
        return not self._failed() and all(
            v.x - self.initial_positions[v.identifier] >= self.settings.scenario.completion_distance
            for v in self.world.platoon)

    def _is_terminated(self) -> bool:
        return self._failed() or self._completed()

    def _is_truncated(self) -> bool:
        return self.time >= self.settings.scenario.episode_duration

    def _info(self, observation, action=None) -> dict:
        return {
            "scenario": self.scenario.value,
            "time": self.time,
            "completed": self._completed(),
            "crashed": any(v.crashed for v in self.world.platoon),
            "agents_rewards": self.last_reward.individual.copy(),
            "system_reward": self.last_reward.system,
            "rewards": self.last_reward.components,
            "available_actions": self.action_type.get_available_actions(),
        }
