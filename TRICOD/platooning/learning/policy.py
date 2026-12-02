import numpy as np
import torch
from torch import nn

from TRICOD.platooning.config import NetworkConfig
from TRICOD.platooning.learning.relations import RelationalVehicleEncoder


def multilayer_perceptron(input_size: int, sizes: tuple[int, ...]) -> nn.Sequential:
    layers = []
    for size in sizes:
        layers.extend([nn.Linear(input_size, size), nn.Tanh()])
        input_size = size
    return nn.Sequential(*layers)


def pack_observations(observations: list[np.ndarray] | tuple[np.ndarray, ...],
                      device: torch.device):
    if not observations or any(len(observation) == 0 for observation in observations):
        raise ValueError("Each observation must contain its reference vehicle")
    rows = max(len(observation) for observation in observations)
    features = torch.zeros(len(observations), rows, 5, device=device)
    present = torch.zeros(len(observations), rows, dtype=torch.bool, device=device)
    for index, observation in enumerate(observations):
        features[index, :len(observation)] = torch.as_tensor(observation, device=device)
        present[index, :len(observation)] = True
    return features, present


class VehicleEncoder(nn.Module):

    def __init__(self, config: NetworkConfig):
        super().__init__()
        self.layers = multilayer_perceptron(5, config.hidden_sizes)
        self.output_size = config.hidden_sizes[-1]

    def forward(self, features: torch.Tensor, present: torch.Tensor):
        encoded = self.layers(features)
        pooled = (encoded * present.unsqueeze(-1)).sum(dim=-2) / present.sum(
            dim=-1, keepdim=True).clamp_min(1)
        return encoded[:, 0], pooled


def make_encoder(config: NetworkConfig) -> nn.Module:
    if config.architecture == "mlp":
        return VehicleEncoder(config)
    if config.architecture == "relational":
        return RelationalVehicleEncoder(config)
    raise ValueError(f"Unknown encoder architecture: {config.architecture}")


class SharedLocalActor(nn.Module):

    def __init__(self, config: NetworkConfig):
        super().__init__()
        self.encoder = make_encoder(config)
        self.action_head = nn.Linear(2 * self.encoder.output_size, 5)

    def forward(self, features: torch.Tensor, present: torch.Tensor) -> torch.Tensor:
        ego, surroundings = self.encoder(features, present)
        return self.action_head(torch.cat([ego, surroundings], dim=-1)).softmax(dim=-1)


class CentralizedCritic(nn.Module):

    def __init__(self, config: NetworkConfig):
        super().__init__()
        self.encoder = make_encoder(config)
        self.value_head = nn.Linear(self.encoder.output_size, 1)

    def forward(self, features: torch.Tensor, present: torch.Tensor) -> torch.Tensor:
        _, pooled = self.encoder(features, present)
        return self.value_head(pooled).squeeze(-1)


class ActorCritic(nn.Module):

    def __init__(self, config: NetworkConfig):
        super().__init__()
        self.actor = SharedLocalActor(config)
        self.critic = CentralizedCritic(config)

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    @torch.no_grad()
    def probabilities(self, observations: tuple[np.ndarray, ...]) -> np.ndarray:
        features, present = pack_observations(observations, self.device)
        return self.actor(features, present).cpu().numpy().astype(np.float64)

    @torch.no_grad()
    def value(self, global_features: np.ndarray) -> float:
        features, present = pack_observations([global_features], self.device)
        return float(self.critic(features, present).item())


def masked_probabilities(probabilities: torch.Tensor, safety_mask: torch.Tensor) -> torch.Tensor:
    masked = probabilities * safety_mask
    mass = masked.sum(-1, keepdim=True)
    fallback = safety_mask / safety_mask.sum(-1, keepdim=True)
    return torch.where(mass > 0, masked / mass.clamp_min(torch.finfo(probabilities.dtype).tiny),
                       fallback)


def categorical_log(probabilities: torch.Tensor) -> torch.Tensor:
    return probabilities.clamp_min(torch.finfo(probabilities.dtype).tiny).log()
