import argparse
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from TRICOD.experiments.agents import TriCoDAgent
from TRICOD.experiments.checkpoints import load_checkpoint
from TRICOD.experiments.configuration import extended_config, reference_config, save_config, validate_config
from TRICOD.experiments.evaluation import evaluate_agent
from TRICOD.experiments.recording import write_results
from TRICOD.platooning.config import ExperimentConfig
from TRICOD.platooning.scenarios.generation import Scenario


@dataclass(frozen=True)
class StudyVariant:
    name: str
    mechanism: str
    config: ExperimentConfig


@dataclass(frozen=True)
class Study:
    name: str
    question: str
    primary_metrics: tuple[str, ...]
    scenarios: tuple[Scenario, ...]
    variants: tuple[StudyVariant, ...]


def mechanism_studies() -> tuple[Study, ...]:
    extended = extended_config()
    no_memory = replace(extended,
                        supervisor=replace(extended.supervisor,
                                           recovery_duration=0.0,
                                           minimum_reconfiguration_duration=0.0,
                                           clearance_hysteresis=0.0))
    no_risk_prior = replace(extended, network=replace(extended.network, risk_prior=False))
    pooled = replace(extended, network=replace(extended.network, architecture="mlp"))
    paper_switch = replace(extended, supervisor=replace(extended.supervisor, enabled=False))
    full = StudyVariant("full", "relational_policy_and_cooperative_supervisor", extended)
    return (
        Study("paper_framework", "Safety and cooperation in the three paper scenarios",
              ("collided", "completed", "mean_speed", "mean_headway"), Scenario.paper_scenarios(),
              (StudyVariant("paper", "original_framework", reference_config()), )),
        Study("interaction_representation", "Contribution of relational interaction encoding",
              ("collided", "completed", "formation_time_fraction", "mean_speed_dispersion"),
              (Scenario.MIXED_TRAFFIC, Scenario.BLOCKED_LANE),
              (full, StudyVariant("pooled", "pooled_vehicle_encoder", pooled),
               StudyVariant("no_risk_prior", "learned_relations_without_urgency_prior",
                            no_risk_prior))),
        Study("coordination_transitions", "Contribution of risk guards and persistent recovery",
              ("collided", "completed", "mode_switches", "formation_time_fraction",
               "mean_absolute_jerk"),
              (Scenario.HUMAN_INTERFERENCE, Scenario.FLOW_OSCILLATION, Scenario.ROAD_WORKS),
              (full, StudyVariant("no_memory", "instantaneous_recovery_guards", no_memory),
               StudyVariant("paper_switch", "paper_two_state_switch", paper_switch))),
    )


def robustness_studies() -> tuple[Study, ...]:
    config = extended_config()
    studies = []
    settings = (
        ("traffic_density", ((10, 15), (20, 30), (35, 45))),
        ("heavy_vehicle_share", (0.0, 0.2, 0.4)),
        ("platoon_size", (3, 4, 5)),
    )
    for name, values in settings:
        variants = []
        for index, value in enumerate(values):
            if name == "traffic_density":
                variant = replace(config, scenario=replace(config.scenario, human_count=value))
            elif name == "heavy_vehicle_share":
                variant = replace(config, traffic=replace(config.traffic, truck_probability=value))
            else:
                variant = replace(config,
                                  scenario=replace(config.scenario,
                                                   platoon_size=value,
                                                   platoon_origin=(0.0, 180.0)))
            variants.append(StudyVariant(f"level_{index}", name, variant))
        studies.append(
            Study(name, f"Sensitivity to {name}",
                  ("collided", "completed", "formation_time_fraction", "mean_decision_seconds"),
                  (Scenario.MIXED_TRAFFIC, Scenario.ROAD_WORKS, Scenario.BLOCKED_LANE),
                  tuple(variants)))
    return tuple(studies)


def prepare_studies(output: Path, training_seeds: tuple[int, ...], evaluation_seeds: tuple[int,
                                                                                           ...]):
    if len(training_seeds) != 3 or len(set(training_seeds)) != 3:
        raise ValueError("Use three distinct training seeds")
    if not evaluation_seeds or len(set(evaluation_seeds)) != len(evaluation_seeds):
        raise ValueError("Evaluation seeds must be distinct")
    if set(training_seeds) & set(evaluation_seeds):
        raise ValueError("Training and evaluation seed sets must be disjoint")
    plan = []
    for study in mechanism_studies() + robustness_studies():
        variants = []
        for variant in study.variants:
            validate_config(variant.config)
            path = output / study.name / variant.name / "configuration.json"
            save_config(variant.config, path)
            variants.append({
                "name": variant.name,
                "mechanism": variant.mechanism,
                "configuration": str(path.relative_to(output))
            })
        plan.append({
            "name": study.name,
            "question": study.question,
            "primary_metrics": study.primary_metrics,
            "scenarios": tuple(s.value for s in study.scenarios),
            "variants": variants
        })
    write_results(
        {
            "training_seeds": training_seeds,
            "evaluation_seeds": evaluation_seeds,
            "studies": plan
        }, output / "study_plan.json")
    return plan


def evaluate_variant(study: Study,
                     variant: StudyVariant,
                     checkpoints: tuple[Path, ...],
                     evaluation_seeds: tuple[int, ...],
                     output: Path,
                     device="cpu"):
    results = []
    training_seeds = set()
    for path in checkpoints:
        model, training_config, metadata = load_checkpoint(path, device)
        if training_config.network != variant.config.network:
            raise ValueError("Checkpoint architecture differs from the study variant")
        seed = metadata["seed"]
        if seed in training_seeds or seed in evaluation_seeds:
            raise ValueError("Training seeds must be distinct and held out from evaluation")
        training_seeds.add(seed)
        episodes = evaluate_agent(variant.config,
                                  TriCoDAgent(variant.config, model),
                                  evaluation_seeds,
                                  scenarios=study.scenarios)
        results.append({"training_seed": seed, "results": episodes})
    if not results:
        raise ValueError("At least one trained checkpoint is required")
    write_results(
        {
            "study": study.name,
            "variant": variant.name,
            "primary_metrics": study.primary_metrics,
            "runs": results
        }, output / study.name / variant.name / "results.json")
    return results


def paired_seed_interval(reference: dict[int, float],
                         candidate: dict[int, float],
                         seed: int = 0,
                         resamples: int = 10000) -> dict:
    if not reference or set(reference) != set(candidate):
        raise ValueError("Paired comparisons require the same nonempty seed set")
    if resamples < 1:
        raise ValueError("Bootstrap resample count must be positive")
    differences = np.array([candidate[key] - reference[key] for key in sorted(reference)],
                           dtype=float)
    if not np.isfinite(differences).all():
        raise ValueError("Paired interval inputs must be finite")
    rng = np.random.default_rng(seed)
    samples = rng.choice(differences, (resamples, len(differences)), replace=True).mean(axis=1)
    lower, upper = np.quantile(samples, [0.025, 0.975])
    return {
        "paired_seeds": len(differences),
        "mean_difference": float(differences.mean()),
        "lower_95": float(lower),
        "upper_95": float(upper)
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--training-seeds", type=int, nargs=3, required=True)
    parser.add_argument("--evaluation-seeds", type=int, nargs="+", required=True)
    args = parser.parse_args()
    prepare_studies(args.output, tuple(args.training_seeds), tuple(args.evaluation_seeds))


if __name__ == "__main__":
    main()
