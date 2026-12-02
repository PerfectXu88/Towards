import argparse
import csv
from pathlib import Path

from TRICOD.experiments.evaluate import load_agent
from TRICOD.experiments.evaluation import evaluate_agent
from TRICOD.experiments.recording import write_results


def compare_models(models: dict[str, Path], seeds: tuple[int, ...], output: Path, device="cpu"):
    reference = None
    results = {}
    environment_fields = ("vehicle", "scenario", "traffic", "observation", "reward", "simulation")
    for name, directory in models.items():
        config, agent = load_agent(directory, device)
        signature = tuple(getattr(config, field) for field in environment_fields)
        if reference is not None and signature != reference:
            raise ValueError("Benchmark models must use the same environment and reward settings")
        reference = signature
        results[name] = evaluate_agent(config, agent, seeds)
    output.mkdir(parents=True, exist_ok=True)
    write_results({"seeds": seeds, "models": results}, output / "benchmark.json")
    rows = [{
        "algorithm": algorithm,
        "scenario": scenario,
        **values["summary"]
    } for algorithm, scenarios in results.items() for scenario, values in scenarios.items()]
    if rows:
        with (output / "benchmark.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=Path, nargs="+", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    models = {f"{directory.parent.name}/{directory.name}": directory for directory in args.models}
    if len(models) != len(args.models):
        raise ValueError("Each benchmark model must have a distinct name")
    compare_models(models, tuple(args.seeds), args.output, args.device)


if __name__ == "__main__":
    main()
