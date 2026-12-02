import math

import torch
from torch import nn

from TRICOD.platooning.config import NetworkConfig


class InteractionGeometry(nn.Module):

    def __init__(self, config: NetworkConfig):
        super().__init__()
        self.radius = config.interaction_radius
        self.distance_scale = config.distance_scale
        self.speed_scale = config.speed_scale
        self.lane_scale = config.lane_scale

    def forward(self, features: torch.Tensor, present: torch.Tensor):
        displacement = features[:, None, :, :2] - features[:, :, None, :2]
        velocity = features[:, None, :, 2:4] - features[:, :, None, 2:4]
        distance = displacement.square().sum(-1).clamp_min(1e-6).sqrt()
        radial_closing = -(displacement * velocity).sum(-1) / distance
        proximity = torch.exp(-distance / self.distance_scale)
        lane_affinity = torch.exp(-displacement[..., 1].square() / self.lane_scale**2)
        urgency = torch.relu(radial_closing) / (distance + 1.0)
        cooperative = features[:, :, None, 4] * features[:, None, :, 4]
        relations = torch.cat([
            displacement / self.distance_scale,
            velocity / self.speed_scale,
            proximity.unsqueeze(-1),
            lane_affinity.unsqueeze(-1),
            torch.tanh(urgency).unsqueeze(-1),
            cooperative.unsqueeze(-1),
        ],
                              dim=-1)
        adjacent = (distance <= self.radius) & present[:, None, :]
        risk = lane_affinity * torch.tanh(urgency)
        return relations, adjacent, risk


class RelationalAttentionBlock(nn.Module):

    def __init__(self, config: NetworkConfig):
        super().__init__()
        self.heads = config.attention_heads
        self.head_size = config.model_size // self.heads
        self.risk_prior = config.risk_prior
        self.normalization = nn.LayerNorm(config.model_size)
        self.query = nn.Linear(config.model_size, config.model_size)
        self.key = nn.Linear(config.model_size, config.model_size, bias=False)
        self.value = nn.Linear(config.model_size, config.model_size)
        self.edge_bias = nn.Sequential(nn.Linear(8, self.heads), nn.Tanh())
        self.output = nn.Linear(config.model_size, config.model_size)
        self.gate = nn.Linear(2 * config.model_size, config.model_size)
        self.feedforward = nn.Sequential(
            nn.LayerNorm(config.model_size),
            nn.Linear(config.model_size, config.expansion * config.model_size), nn.SiLU(),
            nn.Linear(config.expansion * config.model_size, config.model_size))

    def forward(self, tokens, present, relations, adjacent, risk):
        batch, count, width = tokens.shape
        normalized = self.normalization(tokens)
        query = self.query(normalized).reshape(batch, count, self.heads, self.head_size)
        key = self.key(normalized).reshape(batch, count, self.heads, self.head_size)
        value = self.value(normalized).reshape(batch, count, self.heads, self.head_size)
        logits = torch.einsum("bihd,bjhd->bhij", query, key) / math.sqrt(self.head_size)
        logits = logits + self.edge_bias(relations).permute(0, 3, 1, 2)
        if self.risk_prior:
            logits = logits + risk[:, None]
        logits = logits.masked_fill(~adjacent[:, None], torch.finfo(logits.dtype).min)
        attention = logits.softmax(dim=-1)
        message = torch.einsum("bhij,bjhd->bihd", attention, value).reshape(batch, count, width)
        message = self.output(message)
        gate = torch.sigmoid(self.gate(torch.cat([tokens, message], dim=-1)))
        tokens = tokens + gate * message
        tokens = tokens + self.feedforward(tokens)
        return tokens * present.unsqueeze(-1)


class RelationalVehicleEncoder(nn.Module):

    def __init__(self, config: NetworkConfig):
        super().__init__()
        if config.model_size % config.attention_heads:
            raise ValueError("The model size must be divisible by the attention head count")
        self.output_size = config.model_size
        self.register_buffer(
            "scale",
            torch.tensor([
                config.distance_scale, config.lane_scale, config.speed_scale, config.speed_scale,
                1.0
            ]))
        self.embedding = nn.Sequential(nn.Linear(5, config.model_size),
                                       nn.LayerNorm(config.model_size), nn.SiLU())
        self.geometry = InteractionGeometry(config)
        self.blocks = nn.ModuleList(
            [RelationalAttentionBlock(config) for _ in range(config.attention_layers)])
        self.readout_score = nn.Linear(config.model_size, 1)
        self.readout = nn.Sequential(nn.Linear(2 * config.model_size, config.model_size), nn.Tanh())

    def forward(self, features, present):
        relations, adjacent, risk = self.geometry(features, present)
        tokens = self.embedding(features / self.scale) * present.unsqueeze(-1)
        for block in self.blocks:
            tokens = block(tokens, present, relations, adjacent, risk)
        scores = self.readout_score(tokens).squeeze(-1)
        weights = scores.masked_fill(~present, torch.finfo(scores.dtype).min).softmax(-1)
        context = (tokens * weights.unsqueeze(-1)).sum(1)
        members = present * features[..., 4]
        formation = (tokens * members.unsqueeze(-1)).sum(1) / members.sum(1,
                                                                          keepdim=True).clamp_min(1)
        return tokens[:, 0], self.readout(torch.cat([context, formation], dim=-1))
