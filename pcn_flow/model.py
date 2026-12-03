"""Frozen PCN prior and a shared pointwise, observation-conditioned velocity field."""

import math

import torch
from torch import nn

from pcn_experiment.geometry import bidirectional_indices
from pcn_experiment.model import PCN, load_qinglew_state
from pcn_experiment.runtime import autocast_context, sha256_file
from pcn_experiment.train import QINGLEW_CHECKPOINT_SHA256

from .pairing import coordinate_order
from .protocol import NFE, WIDTH, evaluation_noise, source_points


def load_prior(weights, device):
    digest = sha256_file(weights)
    if digest != QINGLEW_CHECKPOINT_SHA256:
        raise ValueError(f"Unexpected PCN prior SHA-256 {digest}")
    prior = PCN("A")
    load_qinglew_state(prior, torch.load(weights, map_location="cpu", weights_only=True))
    return prior.to(device).requires_grad_(False).eval()


def valid_observations(partial, valid):
    first = valid.to(torch.int64).argmax(dim=1)
    coordinates = partial[torch.arange(len(partial), device=partial.device), first]
    return torch.where(valid.unsqueeze(-1), partial, coordinates.unsqueeze(1))


@torch.no_grad()
def prior_points(frozen, partial, valid, precision):
    with autocast_context(partial.device, precision):
        _, fine = frozen(valid_observations(partial, valid), valid)
    return fine.float()


@torch.no_grad()
def observation_geometry(prior, partial, valid, backend, chunk):
    order = coordinate_order(partial)
    ordered = partial.gather(1, order.unsqueeze(-1).expand(-1, -1, 3))
    observed = valid_observations(ordered, valid.gather(1, order))
    indices, _ = bidirectional_indices(prior, observed, backend, chunk)
    closest = observed.gather(1, indices.unsqueeze(-1).expand(-1, -1, 3))
    offset = closest.float() - prior
    return offset, torch.linalg.vector_norm(offset, dim=-1)


class Velocity(nn.Module):
    def __init__(self):
        super().__init__()
        self.observe = nn.Sequential(nn.Linear(3, 32), nn.SiLU(), nn.Linear(32, 64), nn.SiLU())
        self.local = nn.Linear(7, WIDTH)
        self.global_projection = nn.Linear(64, WIDTH, bias=False)
        self.position = nn.Linear(3, WIDTH, bias=False)
        self.time = nn.Sequential(nn.Linear(9, WIDTH), nn.SiLU(), nn.Linear(WIDTH, WIDTH, bias=False))
        self.field = nn.Sequential(
            nn.SiLU(), nn.Linear(WIDTH, WIDTH), nn.SiLU(),
            nn.Linear(WIDTH, WIDTH), nn.SiLU(), nn.Linear(WIDTH, 3),
        )
        self.register_buffer("frequencies", math.tau * torch.tensor([1, 2, 4, 8], dtype=torch.float32))

    def condition(self, partial, valid, prior, offset, distance):
        features = self.observe(valid_observations(partial, valid))
        pooled = features.masked_fill(~valid.unsqueeze(-1), -torch.inf).amax(dim=1)
        local = self.local(torch.cat((prior, offset, distance.unsqueeze(-1)), dim=-1))
        return local + self.global_projection(pooled).unsqueeze(1)

    def forward(self, position, time, prior, conditioning):
        time = time.unsqueeze(-1)
        angles = time * self.frequencies
        temporal = self.time(torch.cat((time, angles.sin(), angles.cos()), dim=-1))
        return self.field(conditioning + self.position(position - prior) + temporal.unsqueeze(1)).float()


def function_evaluations(variant, nfe):
    return {"prior": 0, "residual": 1}.get(variant, nfe)


@torch.no_grad()
def predict_points(
    frozen, model, partial, valid, *, keys, seed, split, variant, precision,
    backend, chunk, nfe=NFE, noise=None,
):
    """Complete an input without receiving a ground-truth tensor."""
    prior = prior_points(frozen, partial, valid, precision)
    if variant == "prior":
        return prior
    evaluations = function_evaluations(variant, nfe)
    offset, distance = observation_geometry(prior, partial, valid, backend, chunk)
    if noise is None:
        noise = evaluation_noise(keys, seed, split, prior.device)
    position = source_points(prior, distance, noise, variant)
    with autocast_context(prior.device, precision):
        conditioning = model.condition(partial, valid, prior, offset, distance)
        for step in range(evaluations):
            time = prior.new_full((len(prior),), step / evaluations)
            position = position + model(position, time, prior, conditioning) / evaluations
    return position
