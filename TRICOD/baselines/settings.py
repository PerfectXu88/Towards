from dataclasses import dataclass


@dataclass(frozen=True)
class BaselineSettings:
    maximum_vehicles: int = 128
    environments: int = 1
    buffer_size: int = 100_000
    learning_starts: int = 1_000
    train_frequency: int = 4
    gradient_steps: int = 1
    target_update_interval: int = 1_000
    exploration_fraction: float = 0.1
    exploration_final_epsilon: float = 0.05
    epochs: int = 10
    clip_range: float = 0.2
    gae_lambda: float = 0.95
    max_gradient_norm: float = 0.5
    lstm_hidden_size: int = 128
    normalize_advantage: bool = False
