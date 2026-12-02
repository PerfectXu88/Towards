from dataclasses import asdict
from pathlib import Path

import torch

from TRICOD.experiments.configuration import dataclass_from_mapping, validate_config
from TRICOD.platooning.config import ExperimentConfig
from TRICOD.platooning.learning.policy import ActorCritic


def save_checkpoint(result, config: ExperimentConfig, path: str | Path) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format_version": 1,
            "algorithm": "tricod",
            "seed": result.seed,
            "config": asdict(config),
            "state_dict": result.model.state_dict(),
            "updates": result.updates,
        }, destination)


def load_checkpoint(path: str | Path, device: str = "cpu"):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if checkpoint["format_version"] != 1 or checkpoint["algorithm"] != "tricod":
        raise ValueError("Unsupported TriCoD checkpoint")
    config = dataclass_from_mapping(ExperimentConfig, checkpoint["config"])
    validate_config(config)
    model = ActorCritic(config.network).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, config, checkpoint
