"""A bounded multiscale velocity field with short source-to-surface paths."""

import math
from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import nn

from pcn_experiment.runtime import autocast_context

from .geometry import (
    COARSE_SIZE, FINE_SIZE, LOCAL_SCALE, OBSERVED_CHANNELS, PRIOR_CHANNELS, SOURCE_CHANNELS, TRANSPORT_CHANNELS,
    Geometry, build_geometry, gather, pool_cells, project,
)


@dataclass(frozen=True)
class FieldConfig:
    width: int = 96
    blocks: int = 2
    max_speed: float = 0.04
    extra_sources: int = 0
    transport: bool = False


class Condition(NamedTuple):
    context: torch.Tensor
    geometry: Geometry


class SpatialBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(width, 4, batch_first=True)
        self.update = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, 2 * width), nn.SiLU(), nn.Linear(2 * width, width),
        )

    def forward(self, values):
        normalized = self.norm(values)
        attended, _ = self.attention(normalized, normalized, normalized, need_weights=False)
        hidden = values + attended
        return hidden + self.update(hidden)


class VelocityField(nn.Module):
    """Predict physical velocities from any 16K prior and the current partial input."""

    def __init__(self, config=FieldConfig()):
        super().__init__()
        if config.width < 16 or config.width % 8 or config.blocks < 0 or config.extra_sources < 0:
            raise ValueError("Width must be at least 16 and divisible by 8, with nonnegative blocks and extra sources")
        if not math.isfinite(config.max_speed) or config.max_speed <= 0:
            raise ValueError("Maximum velocity must be finite and positive")
        self.config = config
        width = config.width
        channels = width // 2
        source_channels = SOURCE_CHANNELS + TRANSPORT_CHANNELS * config.transport
        self.local = nn.Sequential(
            nn.Linear(PRIOR_CHANNELS + source_channels * config.extra_sources, channels), nn.SiLU(), nn.Linear(channels, channels),
        )
        self.observed = nn.Sequential(
            nn.Linear(OBSERVED_CHANNELS, channels), nn.SiLU(), nn.Linear(channels, channels),
        )
        self.wide_input = nn.Linear(2 * channels + 5, width)
        self.wide = nn.Sequential(*(SpatialBlock(width) for _ in range(config.blocks)))
        self.wide_output = nn.Linear(width, channels)
        self.near = nn.Sequential(nn.Linear(channels + 1, channels), nn.SiLU(), nn.Linear(channels, channels))
        self.global_observed = nn.Linear(channels * 2, channels)
        self.context = nn.Sequential(
            nn.Linear(3 * channels, width), nn.SiLU(), nn.Linear(width, width), nn.LayerNorm(width),
        )
        self.position = nn.Linear(3, width, bias=False)
        self.time = nn.Sequential(nn.Linear(7, width), nn.SiLU(), nn.Linear(width, width))
        self.field = nn.Sequential(
            nn.SiLU(), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 7 + (2 + config.transport) * config.extra_sources),
        )
        nn.init.zeros_(self.field[-1].weight)
        nn.init.zeros_(self.field[-1].bias)
        axis = (torch.arange(COARSE_SIZE, dtype=torch.float32) + 0.5) / COARSE_SIZE - 0.5
        self.register_buffer("cell_positions", torch.cartesian_prod(axis, axis, axis), persistent=False)
        self.register_buffer("frequencies", math.tau * torch.tensor((1, 2, 4), dtype=torch.float32), persistent=False)

    def condition(self, geometry):
        local = self.local(geometry.fine)
        observed = self.observed(geometry.observed)
        observed_valid = geometry.observed_valid.unsqueeze(-1)
        global_mean = observed.masked_fill(~observed_valid, 0).sum(dim=1) / observed_valid.sum(dim=1)
        global_max = observed.masked_fill(~observed_valid, -torch.inf).amax(dim=1)
        observed_context = self.global_observed(torch.cat((global_mean, global_max), dim=-1))

        q_wide, n_q = pool_cells(local, geometry.wide_cells, COARSE_SIZE ** 3)
        p_wide, n_p = pool_cells(observed, geometry.observed_cells, COARSE_SIZE ** 3, geometry.observed_valid)
        cells = self.cell_positions.unsqueeze(0).expand(len(local), -1, -1)
        wide_input = self.wide_input(torch.cat((q_wide, p_wide, n_q, n_p, cells), dim=-1))
        wide = self.wide_output(self.wide(wide_input) + wide_input)
        coarse = gather(wide, geometry.wide_cells) + observed_context.unsqueeze(1)

        q_near, n_near = pool_cells(local, geometry.near_cells, FINE_SIZE ** 3)
        near = gather(self.near(torch.cat((q_near, n_near), dim=-1)), geometry.near_cells)
        features = torch.cat((local, near, coarse), dim=-1)
        return Condition(self.context(features), geometry)

    def forward(self, position, time, prior, condition):
        time = time.unsqueeze(-1)
        angles = time * self.frequencies
        temporal = self.time(torch.cat((time, angles.sin(), angles.cos()), dim=-1))
        offset = self.position((position - prior) / LOCAL_SCALE)
        raw = self.field(condition.context + 0.35 * (offset + temporal.unsqueeze(1)).tanh()).float()
        geometry = condition.geometry
        pull = ((geometry.closest_observed - position) / LOCAL_SCALE).clamp(-4, 4)
        recency = ((2.5 - torch.linalg.vector_norm(pull, dim=-1, keepdim=True)) / 2).clamp(0, 1)
        measured_plane = project((geometry.observed_center - position) / LOCAL_SCALE, geometry.observed_normal)
        measured_plane = measured_plane.clamp(-4, 4) * geometry.observed_support
        prior_plane = project((geometry.prior_center - position) / LOCAL_SCALE, geometry.prior_normal).clamp(-4, 4)
        direction = (raw[..., :3] + raw[..., 3:4] * pull * recency + raw[..., 4:5] * measured_plane
                     + raw[..., 5:6] * geometry.observed_reverse + raw[..., 6:7] * prior_plane)
        for source_index, candidate_geometry in enumerate(geometry.candidate_planes):
            point, center, normal, confidence = candidate_geometry[:4]
            slot = 7 + (2 + self.config.transport) * source_index
            candidate = ((point - position) / LOCAL_SCALE).clamp(-4, 4)
            local_plane = project((center - position) / LOCAL_SCALE, normal).clamp(-4, 4) * confidence
            direction = direction + raw[..., slot:slot + 1] * candidate + raw[..., slot + 1:slot + 2] * local_plane
            if self.config.transport:
                direction = direction + raw[..., slot + 2:slot + 3] * candidate_geometry[4]
        return self.config.max_speed * direction * torch.rsqrt(1 + direction.square().sum(dim=-1, keepdim=True))


def integrate(model, prior, condition, *, nfe=4, gain=1.0, solver="euler"):
    if nfe < 0 or not math.isfinite(gain) or gain < 0:
        raise ValueError("NFE and gain must be nonnegative and gain must be finite")
    if nfe == 0 or (gain == 0 and condition is None):
        return prior
    if solver not in ("euler", "midpoint") or (solver == "midpoint" and nfe % 2):
        raise ValueError("Choose Euler or midpoint with an even NFE")
    steps = nfe if solver == "euler" else nfe // 2
    position = prior
    for step in range(steps):
        time = prior.new_full((len(prior),), step / steps)
        delta = (gain / steps) * model(position, time, prior, condition)
        if solver == "midpoint":
            midpoint = position + delta * 0.5
            delta = (gain / steps) * model(midpoint, time + 0.5 / steps, prior, condition)
        if gain:
            position = position + delta
    return position


@torch.no_grad()
def refine(model, prior, partial, valid, *, sources=(), backend, chunk=1024, precision="float32",
           nfe=4, gain=1.0, solver="euler"):
    """Use the given prior as the exact ODE initial state; this API accepts no GT."""
    if prior.ndim != 3 or prior.shape[-2:] != (16384, 3) or prior.dtype != torch.float32:
        raise ValueError("Expected the delivered prior as batched float32 [16384, 3]")
    if partial.ndim != 3 or partial.shape[-1] != 3 or valid.shape != partial.shape[:2] or len(partial) != len(prior):
        raise ValueError("Expected batched partial XYZ and its validity mask")
    if len(sources) != model.config.extra_sources or any(source.shape != prior.shape for source in sources):
        raise ValueError("Prior source count or size differs from training")
    if nfe == 0:
        return integrate(model, prior, None, nfe=nfe, gain=gain, solver=solver)
    geometry = build_geometry(prior, partial, valid, sources, backend, chunk, transport=model.config.transport)
    with autocast_context(prior.device, precision):
        condition = model.condition(geometry)
        return integrate(model, prior, condition, nfe=nfe, gain=gain, solver=solver)
