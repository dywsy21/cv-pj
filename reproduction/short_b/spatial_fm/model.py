"""A learned 64-cube hierarchy and fine tri-planes queried at the moving XYZ."""

from dataclasses import dataclass
import math
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from frontier_fm.geometry import LOCAL_SCALE, PRIOR_CHANNELS, SOURCE_CHANNELS, Geometry, frame, project


@dataclass(frozen=True)
class SpatialConfig:
    extra_sources: int
    volume_resolution: int = 64
    plane_resolution: int = 96
    plane_depth: int = 4
    volume_width: int = 24
    plane_width: int = 32
    query_width: int = 160
    feature_dim: int = 12
    max_speed: float = 0.032
    transport: bool = False


class SpatialContext(NamedTuple):
    volumes: tuple
    planes: tuple
    center: torch.Tensor
    extent: torch.Tensor
    local: torch.Tensor
    geometry: Geometry


@torch.no_grad()
def splat(normalized, mask, depth, height, width, mass):
    """Deposit each XYZ into its eight adjacent grid vertices."""
    size = (depth, height, width)
    where = (normalized * .5 + .5).clamp(0, 1)
    coordinates = where * normalized.new_tensor((width - 1, height - 1, depth - 1))
    lower = coordinates.floor().long()
    distance = coordinates - lower
    out = normalized.new_zeros((len(normalized), depth * height * width))
    for oz in (0, 1):
        for oy in (0, 1):
            for ox in (0, 1):
                offset = (ox, oy, oz)
                x, y, z = [
                    (lower[..., j] + offset[j]).clamp_max(limit - 1)
                    for j, limit in enumerate((width, height, depth))
                ]
                index = (z * height + y) * width + x
                importance = torch.ones_like(where[..., 0])
                for axis, high in enumerate(offset):
                    importance = importance * (distance[..., axis] if high else 1 - distance[..., axis])
                out.scatter_add_(1, index, importance * mask * mass)
    return out.reshape(len(normalized), *size)


@torch.no_grad()
def occupancy(clouds, valid, center, extent, shape, axes=(0, 1, 2)):
    distributions = []
    for index, xyz in enumerate(clouds):
        normalized = (2 * (xyz - center) / extent)[..., axes]
        if not index:
            mask = valid.to(dtype=xyz.dtype)
            mass = 16384 / mask.sum(dim=1, keepdim=True).clamp_min(1)
        else:
            mask = torch.ones_like(xyz[..., 0])
            mass = 16384 / xyz.shape[1]
        density = splat(normalized, mask, *shape, mass)
        distributions.append(1 - (-density).exp())
    probabilities = torch.stack(distributions, dim=1)
    def summarize(priors):
        agreement = priors.amin(dim=1, keepdim=True)
        return priors.mean(dim=1, keepdim=True), agreement, priors.amax(dim=1, keepdim=True) - agreement

    # Preserve the trained P/Q/S fields at the beginning of the lattice. The
    # additional priors and agreement channels start with no learned weight.
    core = (probabilities[:, :3], *summarize(probabilities[:, 1:3]))
    if len(clouds) == 3:
        return torch.cat(core, dim=1)
    return torch.cat((*core, probabilities[:, 3:], *summarize(probabilities[:, 1:]),
                      *summarize(probabilities[:, 3:6])), dim=1)


class ResidualConv(nn.Module):
    def __init__(self, channels, operator):
        super().__init__()
        self.block = nn.Sequential(
            nn.GroupNorm(4, channels),
            nn.SiLU(),
            operator(channels, channels, 3, padding=1),
            nn.GroupNorm(4, channels),
            nn.SiLU(),
            operator(channels, channels, 3, padding=1),
        )

    def forward(self, x):
        return x + self.block(x)


class ExpandedProjection(nn.Module):
    """Preserve the inherited operation's original matrix shape under AMP."""

    def __init__(self, core, added, axis, core_width, added_width):
        super().__init__()
        self.core = core
        self.added = added
        self.axis = axis
        self.widths = core_width, added_width
        nn.init.zeros_(self.added.weight)

    def forward(self, x):
        core, added = x.split(self.widths, dim=self.axis)
        return self.core(core.contiguous()) + self.added(added.contiguous())


class Pyramid(nn.Module):
    def __init__(self, incoming, widths, features, operator, core_width):
        super().__init__()
        self.stem = operator(core_width, widths[0], 3, padding=1)
        if incoming > core_width:
            added = operator(incoming - core_width, widths[0], 3, padding=1, bias=False)
            self.stem = ExpandedProjection(self.stem, added, 1, core_width, incoming - core_width)
        self.blocks = nn.ModuleList(ResidualConv(width, operator) for width in widths)
        self.down = nn.ModuleList(operator(a, b, 3, stride=2, padding=1)
                                  for a, b in zip(widths[:-1], widths[1:]))
        self.features = nn.ModuleList(operator(width, features, 1) for width in widths)

    def forward(self, inputs):
        layer = self.stem(inputs)
        projected = []
        for i, (block, output) in enumerate(zip(self.blocks, self.features)):
            if i:
                layer = self.down[i - 1](layer)
            layer = block(layer)
            projected.append(output(layer).float().contiguous())
        return tuple(projected)


def at_scale(coordinates, original_resolution, grid, level):
    # Stride-two convolution centers align to even vertices on the previous lattice.
    ratio = (original_resolution - 1) / ((1 << level) * (grid.shape[-1] - 1))
    return (coordinates + 1) * ratio - 1


def lookup_volume(grid, coordinate):
    sample_grid = coordinate.unsqueeze(1).unsqueeze(1)
    sample = F.grid_sample(grid, sample_grid, mode="bilinear", padding_mode="border", align_corners=True)
    return sample[:, :, 0, 0].transpose(1, 2)


def lookup_plane(grid, coordinate):
    sample_grid = coordinate.unsqueeze(1)
    sample = F.grid_sample(grid, sample_grid, mode="bilinear", padding_mode="border", align_corners=True)
    return sample[:, :, 0].transpose(1, 2)


PLANES = ((0, 1, 2), (0, 2, 1), (1, 2, 0))


class SpatialVelocity(nn.Module):
    def __init__(self, config):
        super().__init__()
        if config.extra_sources not in (1, 5) or config.volume_resolution < 16 or config.plane_resolution < 24:
            raise ValueError("Use the original H/S layout or the six-source spatial layout")
        self.config = config
        incoming = 6 if config.extra_sources == 1 else 16
        f, w = config.feature_dim, config.query_width
        grid = config.volume_width
        plane = config.plane_width
        self.volume = Pyramid(incoming, (grid, 32, 48, 64), f, nn.Conv3d, 6)
        self.plane = Pyramid(incoming * config.plane_depth, (plane, 48), f, nn.Conv2d, 6 * config.plane_depth)
        local_channels = PRIOR_CHANNELS + SOURCE_CHANNELS
        local_input = nn.Linear(local_channels, 64)
        additional_channels = (config.extra_sources - 1) * SOURCE_CHANNELS
        if additional_channels:
            local_input = ExpandedProjection(local_input, nn.Linear(additional_channels, 64, bias=False),
                                             -1, local_channels, additional_channels)
        self.local = nn.Sequential(local_input, nn.SiLU(), nn.Linear(64, 64))
        self.head_in = nn.Linear(10 * f + 64 + 6, w)
        self.time = nn.Sequential(nn.Linear(7, w), nn.SiLU(), nn.Linear(w, w))
        self.readout = nn.Sequential(nn.LayerNorm(w), nn.SiLU(), nn.Linear(w, w), nn.SiLU())
        self.velocity = nn.Linear(w, 9)
        additional_velocity = 2 * (config.extra_sources - 1)
        self.added_velocity = nn.Linear(w, additional_velocity) if additional_velocity else None
        nn.init.zeros_(self.velocity.weight)
        nn.init.zeros_(self.velocity.bias)
        if self.added_velocity is not None:
            nn.init.zeros_(self.added_velocity.weight)
            nn.init.zeros_(self.added_velocity.bias)
        self.register_buffer("frequency", math.tau * torch.tensor((1, 2, 4), dtype=torch.float32), persistent=False)

    def condition(self, geometry, prior, partial, valid, sources):
        if len(sources) != self.config.extra_sources:
            raise ValueError("The number or order of cached sources differs from training")
        center, extent = frame(prior)
        extent = extent * 1.12 + 0.07
        points = (partial, prior, *sources)
        radius = self.config.volume_resolution
        size = self.config.plane_resolution
        raw_volume = occupancy(points, valid, center, extent, (radius, radius, radius))
        volume = self.volume(raw_volume)
        # Three planes with four signed-depth bands retain some occlusion
        # ordering that ordinary orthographic density images would discard.
        planes = tuple(
            self.plane(occupancy(points, valid, center, extent,
                                 (self.config.plane_depth, size, size), axes).flatten(1, 2))
            for axes in PLANES
        )
        return SpatialContext(volume, planes, center, extent, self.local(geometry.fine), geometry)

    def forward(self, position, time, prior, condition):
        normalized = (position - condition.center) / condition.extent * 2
        volumes = [lookup_volume(field, at_scale(normalized, self.config.volume_resolution, field, level))
                   for level, field in enumerate(condition.volumes)]
        planes = [lookup_plane(field, at_scale(normalized[..., axes[:2]], self.config.plane_resolution,
                                               field, level))
                  for axes, scale in zip(PLANES, condition.planes) for level, field in enumerate(scale)]
        motion = (position - prior) / LOCAL_SCALE
        query = self.head_in(torch.cat((*volumes, *planes, condition.local, normalized, motion), dim=-1))
        time = time.unsqueeze(-1)
        angles = time * self.frequency
        temporal = self.time(torch.cat((time, angles.sin(), angles.cos()), dim=-1))
        hidden = self.readout(query + temporal.unsqueeze(1))
        raw = self.velocity(hidden).float()
        if self.added_velocity is not None:
            raw = torch.cat((raw, self.added_velocity(hidden).float()), dim=-1)
        geometry = condition.geometry
        pull = ((geometry.closest_observed - position) / LOCAL_SCALE).clamp(-4, 4)
        proximity = ((2.5 - torch.linalg.vector_norm(pull, dim=-1, keepdim=True)) / 2).clamp(0, 1)
        visible_plane = project((geometry.observed_center - position) / LOCAL_SCALE,
                                geometry.observed_normal).clamp(-4, 4) * geometry.observed_support
        prior_plane = project((geometry.prior_center - position) / LOCAL_SCALE,
                              geometry.prior_normal).clamp(-4, 4)
        direction = (raw[..., :3] + raw[..., 3:4] * pull * proximity
                     + raw[..., 4:5] * visible_plane + raw[..., 5:6] * geometry.observed_reverse
                     + raw[..., 6:7] * prior_plane)
        for index, (point, center, normal, confidence) in enumerate(geometry.candidate_planes):
            offset = 7 + index * 2
            toward_source = ((point - position) / LOCAL_SCALE).clamp(-4, 4)
            source_plane = project((center - position) / LOCAL_SCALE, normal).clamp(-4, 4) * confidence
            direction = direction + raw[..., offset:offset + 1] * toward_source + raw[..., offset + 1:offset + 2] * source_plane
        speed = self.config.max_speed * direction * torch.rsqrt(1 + direction.square().sum(dim=-1, keepdim=True))
        return speed


def inherit_hyper_symm(model, old):
    """Copy the original channels and zero only the new modality weights."""
    expanded = model.state_dict()
    old = {name: tensor for name, tensor in old.items() if not name.startswith("aux_head.")}
    prefixes = ("volume.stem.", "plane.stem.", "local.0.")
    copied = set()
    for name, tensor in old.items():
        destination = name
        for prefix in prefixes:
            if name.startswith(prefix):
                destination = prefix + "core." + name.removeprefix(prefix)
                break
        if destination not in expanded or expanded[destination].shape != tensor.shape:
            raise ValueError(f"Unexpected warm parameter {name}")
        expanded[destination].copy_(tensor)
        copied.add(destination)
    for name in expanded.keys() - copied:
        if ".added." not in name and not name.startswith("added_velocity."):
            raise ValueError(f"Warm start did not initialize {name}")
        if torch.count_nonzero(expanded[name]):
            raise ValueError(f"A newly added parameter is nonzero: {name}")
    model.load_state_dict(expanded, strict=True)
