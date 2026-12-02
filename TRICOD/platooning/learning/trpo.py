from dataclasses import dataclass

import numpy as np
import torch
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from TRICOD.platooning.config import LearningConfig, TrustRegionConfig
from TRICOD.platooning.learning.policy import ActorCritic, categorical_log, masked_probabilities, pack_observations


@dataclass(frozen=True)
class TrainingSample:
    local_observations: tuple[np.ndarray, ...]
    global_features: np.ndarray
    executed_actions: np.ndarray
    safety_mask: np.ndarray
    old_probabilities: np.ndarray
    reward: float
    value: float
    next_value: float
    terminated: bool


def flat_gradient(loss: torch.Tensor,
                  parameters: tuple,
                  create_graph: bool = False) -> torch.Tensor:
    gradients = torch.autograd.grad(loss, parameters, create_graph=create_graph)
    return torch.cat([gradient.reshape(-1) for gradient in gradients])


def conjugate_gradient(operator, gradient: torch.Tensor, config: TrustRegionConfig) -> torch.Tensor:
    solution = torch.zeros_like(gradient)
    residual = gradient.clone()
    direction = residual.clone()
    residual_norm = residual @ residual
    for _ in range(config.conjugate_gradient_steps):
        if residual_norm <= config.conjugate_gradient_tolerance:
            break
        product = operator(direction)
        curvature = direction @ product
        if curvature <= 0:
            break
        scale = residual_norm / curvature
        solution += scale * direction
        residual -= scale * product
        next_norm = residual @ residual
        direction = residual + next_norm / residual_norm * direction
        residual_norm = next_norm
    return solution


class TRPO:

    def __init__(self, model: ActorCritic, learning: LearningConfig, solver: TrustRegionConfig):
        self.model = model
        self.learning = learning
        self.solver = solver
        self.value_optimizer = torch.optim.Adam(model.critic.parameters(),
                                                lr=learning.learning_rate)

    def update(self, samples: list[TrainingSample]) -> dict[str, float]:
        device = self.model.device
        count = len(samples)
        platoon_size = len(samples[0].local_observations)
        features, present = pack_observations(
            [observation for sample in samples for observation in sample.local_observations],
            device)
        global_features, global_present = pack_observations([s.global_features for s in samples],
                                                            device)
        safety_masks = torch.as_tensor(np.stack([s.safety_mask for s in samples]), device=device)
        actions = torch.as_tensor(np.stack([s.executed_actions for s in samples]), device=device)
        old = torch.as_tensor(np.stack([s.old_probabilities for s in samples]),
                              dtype=torch.float32,
                              device=device)
        targets = torch.tensor([
            s.reward + self.learning.discount * (not s.terminated) * s.next_value for s in samples
        ],
                               dtype=torch.float32,
                               device=device)
        values = torch.tensor([s.value for s in samples], dtype=torch.float32, device=device)
        advantages = targets - values
        old_log = categorical_log(old).gather(-1, actions.unsqueeze(-1)).squeeze(-1).sum(-1)
        parameters = tuple(self.model.actor.parameters())

        def distribution():
            raw = self.model.actor(features, present).reshape(count, platoon_size, 5)
            return masked_probabilities(raw, safety_masks)

        def objective():
            probabilities = distribution()
            logs = categorical_log(probabilities)
            joint_log = logs.gather(-1, actions.unsqueeze(-1)).squeeze(-1).sum(-1)
            ratio = (joint_log - old_log).exp()
            entropy = -(probabilities * logs).sum(-1).sum(-1).mean()
            return (ratio * advantages).mean() + self.learning.entropy_weight * entropy

        def divergence():
            probabilities = distribution()
            return (old *
                    (categorical_log(old) - categorical_log(probabilities))).sum(-1).sum(-1).mean()

        def fisher_product(vector):
            gradient = flat_gradient(divergence(), parameters, create_graph=True)
            return flat_gradient(gradient @ vector,
                                 parameters).detach() + self.solver.damping * vector

        old_parameters = parameters_to_vector(parameters).detach().clone()
        initial_objective = objective().detach()
        gradient = flat_gradient(objective(), parameters).detach()
        direction = conjugate_gradient(fisher_product, gradient, self.solver)
        curvature = direction @ fisher_product(direction)
        accepted = False
        if torch.isfinite(curvature) and curvature > 0:
            step = direction * torch.sqrt(2 * self.solver.maximum_kl / curvature)
            for index in range(self.solver.backtracking_steps):
                fraction = self.solver.backtracking_ratio**index
                with torch.no_grad():
                    vector_to_parameters(old_parameters + fraction * step, parameters)
                    improvement = objective() - initial_objective
                    kl = divergence()
                if torch.isfinite(kl) and kl <= self.solver.maximum_kl and improvement > 0:
                    accepted = True
                    break
        if not accepted:
            with torch.no_grad():
                vector_to_parameters(old_parameters, parameters)
        for _ in range(self.solver.value_epochs):
            indices = torch.randperm(count, device=device)
            for minibatch in indices.split(self.learning.minibatch_size):
                prediction = self.model.critic(global_features[minibatch],
                                               global_present[minibatch])
                value_loss = self.learning.value_weight * (targets[minibatch] -
                                                           prediction).square().mean()
                self.value_optimizer.zero_grad()
                value_loss.backward()
                self.value_optimizer.step()
        with torch.no_grad():
            value_error = (targets -
                           self.model.critic(global_features, global_present)).square().mean()
            return {
                "objective": float(objective().item()),
                "kl": float(divergence().item()),
                "value_error": float(value_error.item()),
                "accepted": float(accepted),
            }
