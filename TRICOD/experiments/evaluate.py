import argparse
import json
from pathlib import Path

from TRICOD.experiments.agents import BaselineAgent, TriCoDAgent
from TRICOD.experiments.checkpoints import load_checkpoint
from TRICOD.experiments.configuration import load_config
from TRICOD.experiments.evaluation import evaluate_agent
from TRICOD.experiments.recording import write_results


def load_agent(directory: str | Path, device="cpu"):
    directory = Path(directory)
    if (directory / "model.pt").exists():
        model, config, _ = load_checkpoint(directory / "model.pt", device)
        return config, TriCoDAgent(config, model)
    from TRICOD.baselines.registry import ALGORITHMS

    metadata = json.loads((directory / "algorithm.json").read_text(encoding="utf-8"))
    config = load_config(directory / "configuration.json")
    model = ALGORITHMS[metadata["algorithm"]].load(directory / "model.zip", device=device)
    return config, BaselineAgent(model, config.scenario.platoon_size,
                                 metadata["settings"]["maximum_vehicles"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--trajectories", action="store_true")
    args = parser.parse_args()
    config, agent = load_agent(args.model, args.device)
    recording = args.output / "episodes" if args.video or args.trajectories else None
    results = evaluate_agent(config, agent, tuple(args.seeds), recording, args.video)
    write_results(results, args.output / "metrics.json")


if __name__ == "__main__":
    main()
