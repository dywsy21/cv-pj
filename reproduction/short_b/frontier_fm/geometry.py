"""Spatial local and cross-cloud geometry for a frozen prior."""

from typing import NamedTuple

import torch

from pcn_experiment.geometry import bidirectional_indices
from pcn_flow.pairing import coupled_indices


LOCAL_SCALE = 0.025
COARSE_SIZE = 8
FINE_SIZE = 20
PRIOR_CHANNELS = 30
SOURCE_CHANNELS = 13
TRANSPORT_CHANNELS = 8
OBSERVED_CHANNELS = 15


class Geometry(NamedTuple):
    fine: torch.Tensor
    observed: torch.Tensor
    observed_valid: torch.Tensor
    near_cells: torch.Tensor
    wide_cells: torch.Tensor
    observed_cells: torch.Tensor
    closest_observed: torch.Tensor
    observed_center: torch.Tensor
    observed_normal: torch.Tensor
    observed_support: torch.Tensor
    observed_reverse: torch.Tensor
    prior_center: torch.Tensor
    prior_normal: torch.Tensor
    candidate_planes: tuple[tuple[torch.Tensor, ...], ...]
    smoothing_neighbor: torch.Tensor
    smoothing_weight: torch.Tensor
    recall_neighborhood: tuple[torch.Tensor, torch.Tensor] | None


def gather(values, indices):
    batch = torch.arange(len(values), device=values.device)
    batch = batch.reshape((len(values),) + (1,) * (indices.ndim - 1))
    return values[batch, indices]


def grid_index(points, center, width, size):
    coords = (((points - center) / width + 0.5) * size).floor().long().clamp(0, size - 1)
    x, y, z = coords.unbind(dim=-1)
    return (x * size + y) * size + z


def pool_cells(values, index, size, mask=None):
    values = values.float()
    weights = torch.ones_like(values[..., :1]) if mask is None else mask.unsqueeze(-1).float()
    channels = values.shape[-1]
    value_sum = values.new_zeros((len(values), size, channels))
    value_sum.scatter_add_(1, index.unsqueeze(-1).expand(-1, -1, channels), values * weights)
    count = values.new_zeros((len(values), size, 1))
    count.scatter_add_(1, index.unsqueeze(-1), weights)
    return value_sum / count.clamp_min(1), count.log1p()


def _morton_axis(coord):
    coord = (coord | (coord << 16)) & 0x030000FF
    coord = (coord | (coord << 8)) & 0x0300F00F
    coord = (coord | (coord << 4)) & 0x030C30C3
    return (coord | (coord << 2)) & 0x09249249


def _local_prior_neighbors(prior, center, width):
    """Search the local windows of a Morton ordering, then sort by XYZ distance."""
    grid = (((prior - center) / width + 0.5) * 1024).floor().long().clamp(0, 1023)
    x, y, z = (_morton_axis(axis) for axis in grid.unbind(dim=-1))
    order = (x * 4 + y * 2 + z).argsort(dim=1, stable=True)
    count = prior.shape[1]
    ranks = torch.arange(count, device=prior.device).expand_as(order)
    slots = torch.empty_like(order).scatter_(1, order, ranks)
    shifts = torch.arange(-12, 13, device=prior.device)
    candidates = slots.unsqueeze(-1) + shifts
    valid = (candidates >= 0) & (candidates < count) & (shifts != 0)
    index = gather(order, candidates.clamp(0, count - 1))
    distance = (gather(prior, index) - prior.unsqueeze(2)).square().sum(-1)
    nearest = distance.masked_fill(~valid, torch.inf).topk(min(12, count - 1), largest=False)
    return index.gather(2, nearest.indices), nearest.values.isfinite()


def _local_observed_neighbors(partial, valid):
    distance = torch.cdist(partial, partial)
    distance.masked_fill_(~valid.unsqueeze(1), torch.inf)
    nearest = distance.topk(min(16, partial.shape[1]), largest=False)
    return nearest.indices, nearest.values.isfinite() & valid.unsqueeze(-1)


def _symmetric_six(matrix):
    return torch.stack((
        matrix[..., 0, 0], matrix[..., 0, 1], matrix[..., 0, 2],
        matrix[..., 1, 1], matrix[..., 1, 2], matrix[..., 2, 2],
    ), dim=-1)


def _planes(points, indices, mask):
    offsets = (gather(points, indices) - points.unsqueeze(2)) / LOCAL_SCALE
    length = torch.linalg.vector_norm(offsets, dim=-1)
    radius = length.masked_fill(~mask, 0).amax(dim=2, keepdim=True)
    weight = torch.exp(-(length / radius.clamp_min(1e-6)).square()).masked_fill(~mask, 0)
    weight = weight / weight.sum(dim=2, keepdim=True).clamp_min(1e-6)
    mean = (offsets * weight.unsqueeze(-1)).sum(dim=2)
    centered = offsets - mean.unsqueeze(2)
    cov = centered.transpose(-1, -2) @ (centered * weight.unsqueeze(-1))

    # The normalized adjugate emphasizes the small-variance directions. The
    # ridge and coverage gate also handle duplicate and collinear observations.
    a, b, c, d, e, f = _symmetric_six(cov).unbind(-1)
    trace = a + d + f
    ridge = trace * 0.035 + 1e-5
    a, d, f = a + ridge, d + ridge, f + ridge
    x, y, z = d * f - e.square(), a * f - c.square(), a * d - b.square()
    xy, xz, yz = c * e - b * f, b * e - c * d, b * c - a * e
    normalization = (x + y + z).clamp_min(1e-12)
    normal = torch.stack((x, xy, xz, xy, y, yz, xz, yz, z), dim=-1)
    normal = (normal / normalization.unsqueeze(-1)).reshape(*points.shape[:2], 3, 3)
    confidence = ((normal.square().sum(dim=(-2, -1)) - 0.45) / 0.40).clamp(0, 1)
    confidence *= (mask.sum(dim=2) >= 3) * (trace / (trace + 0.02))
    return mean, normal, radius, confidence.unsqueeze(-1)


def frame(points):
    high, low = points.amax(dim=1, keepdim=True), points.amin(dim=1, keepdim=True)
    center = (high + low) * 0.5
    extent = (high - low).amax(dim=-1, keepdim=True).clamp_min(0.02) * 1.02
    return center, extent


def local_surfaces(points, center, extent):
    index, valid = _local_prior_neighbors(points, center, extent)
    mean, normal, radius, confidence = _planes(points, index, valid)
    return points + LOCAL_SCALE * mean, normal, radius, confidence, index, valid


def project(offset, normal):
    return (offset.unsqueeze(-1) * normal).sum(dim=-2)


def _reverse_pressure(prior, samples, owner, weights):
    residual = (samples - gather(prior, owner)) / LOCAL_SCALE
    # Close assignments preserve local information. Distant assignments can
    # cover a hole but cannot outweigh the vote of many nearby observations.
    weights = weights / (1 + residual.square().sum(dim=-1, keepdim=True))
    count = torch.zeros_like(prior[..., :1]).scatter_add_(1, owner.unsqueeze(-1), weights)
    total = torch.zeros_like(prior).scatter_add_(1, owner.unsqueeze(-1).expand_as(samples), residual * weights)
    return total / (count + 1), count.log1p()


@torch.no_grad()
def build_geometry(prior, partial, valid, sources, backend, chunk, *, transport=False, recall_neighbors=0):
    """Condition on the current observation and the spatial structure of its priors."""
    center, extent = frame(prior)
    obs_idx, obs_valid = _local_observed_neighbors(partial, valid)
    p_mean, p_normal, p_radius, p_confidence = _planes(partial, obs_idx, obs_valid)
    # Padding repeats a valid point for the exact search; the validity mask
    # keeps repeats out of local surface fits, reverse votes, and learned pooling.
    first_valid = valid.long().argmax(dim=1, keepdim=True)
    observed = torch.where(valid.unsqueeze(-1), partial, gather(partial, first_valid))
    closest, back = bidirectional_indices(prior, observed, backend, chunk)
    closest = torch.where(gather(valid, closest), closest, first_valid)
    nearest = gather(observed, closest)
    offset = (nearest - prior) / LOCAL_SCALE
    distance = torch.linalg.vector_norm(offset, dim=-1, keepdim=True)
    local_normal = gather(p_normal, closest)
    local_center = nearest + LOCAL_SCALE * gather(p_mean, closest)
    local_radius = gather(p_radius, closest)
    projected = project((local_center - prior) / LOCAL_SCALE, local_normal)
    tangent = (local_center - prior) / LOCAL_SCALE - projected
    support = ((2.0 - distance) / 1.55).clamp(0, 1) * gather(p_confidence, closest)
    support *= ((2.5 - torch.linalg.vector_norm(tangent, dim=-1, keepdim=True)
                 / local_radius.clamp_min(0.15)) / 1.5).clamp(0, 1)
    p_reverse, p_mass = _reverse_pressure(prior, observed, back, valid.unsqueeze(-1).float())
    observed_back = torch.linalg.vector_norm((gather(prior, back) - observed) / LOCAL_SCALE, dim=-1, keepdim=True)

    q_center, q_normal, q_radius, q_confidence, q_neighbors, q_valid = local_surfaces(prior, center, extent)
    smooth_idx, smooth_valid = q_neighbors[..., 0], q_valid[..., 0]
    coverage_neighbors = ((q_neighbors[..., :recall_neighbors], q_valid[..., :recall_neighbors])
                          if recall_neighbors else None)
    q_offset = (q_center - prior) / LOCAL_SCALE
    smooth_delta = (gather(prior, smooth_idx) - prior) / LOCAL_SCALE
    smooth_weight = torch.exp(-2 * smooth_delta.square().sum(-1)) * smooth_valid
    near_cells = grid_index(prior, center, extent, FINE_SIZE)
    wide_cells = grid_index(prior, center, extent, COARSE_SIZE)
    observed_cells = grid_index(observed, center, extent, COARSE_SIZE)

    candidate_planes, source_features = [], []
    for source in sources:
        index, source_owner = bidirectional_indices(prior, source, backend, chunk)
        point = gather(source, index)
        relative = (point - prior) / LOCAL_SCALE
        length = torch.linalg.vector_norm(relative, dim=-1, keepdim=True)
        source_center, source_width = frame(source)
        location, normal, radius, confidence, _, _ = local_surfaces(source, source_center, source_width)
        location, normal = gather(location, index), gather(normal, index)
        confidence, radius = gather(confidence, index), gather(radius, index)
        height = project((location - prior) / LOCAL_SCALE, normal)
        agreement = (q_normal * normal).sum(dim=(-1, -2)).unsqueeze(-1)
        reverse, mass = _reverse_pressure(prior, source, source_owner, torch.ones_like(source[..., :1]))
        source_features.extend((
            relative.clamp(-8, 8), length.clamp(max=8), height.clamp(-4, 4), radius.log1p(),
            agreement, reverse.clamp(-4, 4), mass,
        ))

        directions = (point, location, normal, confidence)
        if transport:
            match = coupled_indices(prior, source)
            shift = (gather(source, match) - prior) / LOCAL_SCALE
            magnitude = torch.linalg.vector_norm(shift, dim=-1, keepdim=True)
            bounded = shift * (6.0 / magnitude.clamp_min(6.0))
            local_cells = FINE_SIZE ** 3
            pooled, _ = pool_cells(torch.cat((bounded, bounded.square()), dim=-1), near_cells, local_cells)
            cell_shift, second_moment = gather(pooled, near_cells).chunk(2, dim=-1)
            spread = (second_moment - cell_shift.square()).clamp_min(0).sqrt()
            density = torch.linalg.vector_norm(cell_shift, dim=-1, keepdim=True)
            source_features.extend((cell_shift, spread, magnitude.log1p(), density))
            proposal = torch.lerp(cell_shift, bounded, 0.35)
            directions += (proposal,)
        candidate_planes.append(directions)

    fine = torch.cat((
        prior * 4, (prior - center) * 4, offset.clamp(-8, 8), distance.clamp(max=8),
        projected.clamp(-4, 4) * support, support, local_radius.log1p(),
        q_offset.clamp(-4, 4), _symmetric_six(q_normal), q_radius.log1p(), q_confidence,
        p_reverse.clamp(-4, 4), p_mass, *source_features,
    ), dim=-1)
    obs = torch.cat((
        observed * 4, (observed - center) * 4, p_mean.clamp(-4, 4), p_radius.log1p(), p_confidence,
        observed_back.clamp(max=8), _symmetric_six(p_normal)[..., :3],
    ), dim=-1)
    return Geometry(fine, obs, valid, near_cells, wide_cells, observed_cells, nearest, local_center,
                    local_normal, support, p_reverse, q_center, q_normal, tuple(candidate_planes),
                    smooth_idx, smooth_weight, coverage_neighbors)
