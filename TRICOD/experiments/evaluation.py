from pathlib import Path
from time import perf_counter

from TRICOD.experiments.agents import EvaluationAgent, TriCoDAgent
from TRICOD.experiments.metrics import EpisodeMetrics, aggregate_episodes
from TRICOD.experiments.recording import EpisodeRecorder
from TRICOD.platooning.environment import PlatooningEnvironment
from TRICOD.platooning.scenarios.generation import Scenario


def evaluate_episode(config,
                     agent: EvaluationAgent,
                     scenario: Scenario,
                     seed: int,
                     output: str | Path | None = None,
                     video: bool = False) -> dict:
    environment = PlatooningEnvironment(config,
                                        scenario=scenario,
                                        render_mode="rgb_array" if video else None)
    recorder = EpisodeRecorder(output, f"{scenario.value}-{seed}", config.scenario.frequency, video)
    metrics = EpisodeMetrics(config)
    try:
        environment.reset(seed=seed)
        agent.reset(seed)
        recorder.append(environment, "initial")
        while True:
            observation = environment.decision_observation()
            start = perf_counter()
            command = agent.act(observation)
            decision_time = perf_counter() - start
            if command.actuations is not None:
                _, reward, terminated, truncated, info = environment.step_control(
                    command.actuations)
            else:
                _, reward, terminated, truncated, info = environment.step(command.actions)
            metrics.update(environment.world, reward, decision_time, command.verified, command.mode)
            recorder.append(environment, command.mode, command.coordination)
            if terminated or truncated:
                break
        return {
            "scenario": scenario.value,
            "seed": seed,
            **metrics.result(environment.world, info["completed"])
        }
    finally:
        recorder.close()
        environment.close()


def evaluate_agent(config,
                   agent: EvaluationAgent,
                   seeds: tuple[int, ...],
                   output=None,
                   video=False,
                   scenarios: tuple[Scenario, ...] | None = None) -> dict:
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Evaluation requires distinct episode seeds")
    results = {}
    scenarios = scenarios or tuple(Scenario(name) for name in config.scenario.training_scenarios)
    for scenario in scenarios:
        episodes = [
            evaluate_episode(config, agent, scenario, seed, output, video) for seed in seeds
        ]
        results[scenario.value] = {"summary": aggregate_episodes(episodes), "episodes": episodes}
    return results


def evaluate(config, policy, seeds: tuple[int, ...], output=None, video=False) -> dict:
    return evaluate_agent(config, TriCoDAgent(config, policy), seeds, output, video)
