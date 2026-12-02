import argparse
from dataclasses import asdict, replace
from pathlib import Path

from TRICOD.experiments.configuration import load_config, save_config
from TRICOD.experiments.recording import write_results


def train_baseline(name, config, settings, seed, output, device="cpu"):
    from TRICOD.baselines.registry import create_baseline
    from TRICOD.platooning.wrappers import make_vector_environment

    environment = make_vector_environment(config, settings.environments, seed,
                                          settings.maximum_vehicles)
    try:
        model = create_baseline(name, environment, config, settings, seed, device)
        model.learn(total_timesteps=config.learning.total_steps)
        model.save(output / "model.zip")
        if name == "dqn":
            model.save_replay_buffer(output / "replay_buffer.pkl")
        write_results({
            "algorithm": name,
            "seed": seed,
            "settings": asdict(settings)
        }, output / "algorithm.json")
        return model
    finally:
        environment.close()


def run_training(name, config, seeds, output, baseline_settings=None, device="cpu"):
    from TRICOD.baselines.settings import BaselineSettings
    from TRICOD.experiments.checkpoints import save_checkpoint
    from TRICOD.platooning.learning.training import train_policy

    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError("Training seeds must be distinct")
    baseline_settings = baseline_settings or BaselineSettings()
    for seed in seeds:
        directory = Path(output) / name / f"seed-{seed}"
        directory.mkdir(parents=True, exist_ok=True)
        save_config(config, directory / "configuration.json")
        if name == "tricod":
            result = train_policy(config, seed, device=device)
            save_checkpoint(result, config, directory / "model.pt")
            write_results(result.updates, directory / "updates.json")
        else:
            train_baseline(name, config, baseline_settings, seed, directory, device)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--algorithm",
                        choices=("tricod", "dqn", "a2c", "ppo", "recurrent_ppo"),
                        default="tricod")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs=3, required=True)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.steps is not None:
        config = replace(config, learning=replace(config.learning, total_steps=args.steps))
    run_training(args.algorithm, config, args.seeds, args.output, device=args.device)


if __name__ == "__main__":
    main()
