"""Bounded, observation-conditioned velocity field on the frozen PCN slots."""

import math

import torch
from torch import nn

from pcn_experiment.geometry import bidirectional_indices
from pcn_experiment.model import COARSE_POINTS, FEATURE_WIDTH, GRID_SIZE
from pcn_experiment.runtime import autocast_context
from pcn_flow.model import prior_points, valid_observations

from .measured_surface import measured_plane


PATCH_SIZE = GRID_SIZE ** 2
LOCAL_SCALE = 0.02
DEFAULT_MAX_SPEED = 0.045
DEFAULT_NFE = 4


@torch.no_grad()
def prior_with_features(frozen, partial, valid, precision):
    """Capture the same second encoder activations used by the frozen forward."""
    features = []

    def capture(_module, _inputs, output):
        features.append(output.amax(dim=2))

    hook = frozen.second_conv.register_forward_hook(capture)
    try:
        prior = prior_points(frozen, partial, valid, precision)
    finally:
        hook.remove()
    return prior, features[0].float()


def gather_points(cloud, index):
    return cloud.gather(1, index.unsqueeze(-1).expand(-1, -1, 3))


def covariance_features(covariance):
    return torch.stack((
        covariance[..., 0, 0], covariance[..., 0, 1], covariance[..., 0, 2],
        covariance[..., 1, 1], covariance[..., 1, 2], covariance[..., 2, 2],
    ), dim=-1)


@torch.no_grad()
def local_geometry(prior, partial, valid, backend, chunk, *, guided=False):
    """Pair each fine point with observed geometry and its original folding patch."""
    observed = valid_observations(partial, valid)
    closest, _ = bidirectional_indices(prior, observed, backend, chunk)
    obs_offset = (gather_points(observed, closest) - prior) / LOCAL_SCALE
    obs_distance = torch.linalg.vector_norm(obs_offset, dim=-1, keepdim=True)

    points = prior.reshape(len(prior), COARSE_POINTS, PATCH_SIZE, 3)
    centers = points.mean(dim=2)
    patch_offset = (points - centers.unsqueeze(2)) / LOCAL_SCALE
    patch_covariance = patch_offset.transpose(-1, -2) @ patch_offset / PATCH_SIZE

    # Nearby valid measured points define a local centroid and an anisotropic
    # normal projection. The regularization also covers sparse or collinear scans.
    distance = torch.cdist(centers, observed)
    distance.masked_fill_(~valid.unsqueeze(1), torch.inf)
    near = distance.topk(min(12, observed.shape[1]), dim=-1, largest=False).indices
    batch = torch.arange(len(prior), device=prior.device)[:, None, None]
    neighbor_valid = valid[batch, near].unsqueeze(-1)
    neighbors = (observed[batch, near] - centers.unsqueeze(2)) / LOCAL_SCALE
    count = neighbor_valid.sum(dim=2).clamp_min(1)
    mean = neighbors.masked_fill(~neighbor_valid, 0).sum(dim=2) / count
    centered = (neighbors - mean.unsqueeze(2)).masked_fill(~neighbor_valid, 0)
    covariance = (centered.transpose(-1, -2) @ centered) / count.unsqueeze(-1)
    trace = covariance.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
    regularizer = 0.04 * trace + 0.0025
    identity = torch.eye(3, dtype=prior.dtype, device=prior.device)
    ridge = regularizer[..., None, None] * identity
    normal_map = torch.linalg.solve_ex(covariance + ridge, ridge).result
    plane_offset = ((mean.unsqueeze(2) - patch_offset) @ normal_map).reshape_as(prior)
    support = torch.exp(-0.5 * (obs_distance / 1.5).square())
    plane_offset = plane_offset.clamp(-4, 4) * support

    patch_features = torch.cat((
        centers * 4, covariance_features(patch_covariance).clamp(-6, 6),
        mean.clamp(-8, 8), covariance_features(covariance).clamp(-6, 6),
    ), dim=-1)
    fine_features = torch.cat((
        prior * 4, patch_offset.reshape_as(prior).clamp(-8, 8),
        obs_offset.clamp(-8, 8), obs_distance.clamp(max=8), plane_offset,
    ), dim=-1)
    anchor = obs_offset.clamp(-4, 4) * support
    guided_direction = None
    if guided:
        guided_features, guided_direction = measured_plane(
            prior, observed, valid, closest, obs_distance.squeeze(-1) * LOCAL_SCALE, LOCAL_SCALE,
        )
        fine_features = torch.cat((fine_features, guided_features), dim=-1)
    return patch_features, fine_features, anchor, plane_offset, normal_map, mean, support, guided_direction


class VelocityField(nn.Module):
    def __init__(self, max_speed=DEFAULT_MAX_SPEED, *, guided=False):
        super().__init__()
        width = 96
        self.max_speed = max_speed
        self.guided = guided
        self.fine = nn.Linear(19 if guided else 13, width)
        self.patch = nn.Sequential(nn.Linear(18, width), nn.SiLU(), nn.Linear(width, width))
        self.global_feature = nn.Sequential(nn.LayerNorm(FEATURE_WIDTH), nn.Linear(FEATURE_WIDTH, width))
        self.slot = nn.Linear(2, width, bias=False)
        self.context = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width),
        )
        self.position = nn.Linear(3, width, bias=False)
        self.time = nn.Sequential(nn.Linear(5, width), nn.SiLU(), nn.Linear(width, width, bias=False))
        self.field = nn.Sequential(
            nn.SiLU(), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 6 if guided else 5),
        )
        nn.init.zeros_(self.field[-1].weight)
        nn.init.zeros_(self.field[-1].bias)
        self.register_buffer("frequencies", math.tau * torch.tensor([1, 2], dtype=torch.float32))

    def condition(self, global_feature, geometry, grid):
        patch, fine, attraction, plane = geometry[:4]
        patch = self.patch(patch).unsqueeze(2) + self.slot(grid * 20)[None, None]
        features = self.fine(fine) + patch.flatten(1, 2) + self.global_feature(global_feature).unsqueeze(1)
        return self.context(features), attraction, plane, geometry[-1]

    def forward(self, position, time, prior, conditioning):
        context, measured, plane, surface = conditioning
        time = time.unsqueeze(-1)
        angles = time * self.frequencies
        temporal = self.time(torch.cat((time, angles.sin(), angles.cos()), dim=-1))
        spatial = self.position((position - prior) / LOCAL_SCALE)
        hidden = context + 0.25 * (spatial + temporal.unsqueeze(1)).tanh()
        output = self.field(hidden).float()
        direction = output[..., :3] + output[..., 3:4] * measured + output[..., 4:5] * plane
        if self.guided:
            direction = direction + output[..., 5:6] * surface
        return self.max_speed * direction * torch.rsqrt(1 + direction.square().sum(dim=-1, keepdim=True))


def evolve(model, prior, conditioning, nfe, gain=1.0):
    """Integrate the learned anchored field with fixed-step explicit Euler."""
    position = prior
    for step in range(nfe):
        time = prior.new_full((len(prior),), step / nfe)
        position = position + (gain / nfe) * model(position, time, prior, conditioning)
    return position


@torch.no_grad()
def predict_points(
    frozen, model, partial, valid, *, precision, backend, chunk, nfe=DEFAULT_NFE, gain=1.0,
):
    """Complete the sampled observation using only the frozen PCN and learned field."""
    if model is None or nfe == 0:
        return prior_points(frozen, partial, valid, precision)
    prior, global_feature = prior_with_features(frozen, partial, valid, precision)
    geometry = local_geometry(prior, partial, valid, backend, chunk, guided=model.guided)
    with autocast_context(prior.device, precision):
        condition = model.condition(global_feature, geometry, frozen.grid)
        return evolve(model, prior, condition, nfe, gain)
