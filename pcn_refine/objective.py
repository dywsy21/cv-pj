"""Short source-to-target couplings with optional full-set endpoint supervision."""

import torch

from pcn_experiment.geometry import F_RADIUS, bidirectional_distances, bidirectional_indices
from pcn_experiment.runtime import autocast_context, point_tensors

from .model import LOCAL_SCALE, evolve, gather_points, local_geometry, prior_with_features


VARIANTS = ("hybrid", "velocity", "surface", "guided")
DEFAULTS = {
    "hybrid": {"endpoint_weight": 1.0, "surface_weight": 0.0},
    "velocity": {"endpoint_weight": 0.0, "surface_weight": 0.0},
    "surface": {"endpoint_weight": 1.0, "surface_weight": 0.20},
    "guided": {"endpoint_weight": 1.5, "surface_weight": 0.0},
}


@torch.no_grad()
def paired_displacements(prior, gt, backend, chunk, max_speed, coverage_mix):
    """Use nearby GT and a short, downweighted GT-to-source Voronoi centroid."""
    forward, reverse = bidirectional_indices(prior, gt, backend, chunk)
    attraction = gather_points(gt, forward) - prior
    reverse_offset = gt - gather_points(prior, reverse)
    # A weakly occupied slot reverts toward its own nearest target. Far reverse
    # assignments have bounded influence at boundaries and disconnected surfaces.
    weight = (1 + reverse_offset.square().sum(dim=-1, keepdim=True) / 0.025 ** 2).reciprocal()
    mass = prior.new_zeros(prior.shape[:2] + (1,)).scatter_add_(1, reverse.unsqueeze(-1), weight)
    offset_sum = torch.zeros_like(prior).scatter_add_(
        1, reverse.unsqueeze(-1).expand_as(prior), weight * reverse_offset,
    )
    coverage = (offset_sum + attraction) / (mass + 1)
    delta = torch.lerp(attraction, coverage, coverage_mix)
    norm = torch.linalg.vector_norm(delta, dim=-1, keepdim=True)
    return delta * (0.90 * max_speed / norm.clamp_min(0.90 * max_speed))


def observation_error(prediction, prior, geometry):
    """Penalize normal offsets on nearby measured surfaces."""
    normal_map, mean, support = geometry[4:7]
    patch = prior.reshape(len(prior), normal_map.shape[1], -1, 3)
    centers = patch.mean(dim=2, keepdim=True)
    locations = prediction.reshape_as(patch)
    residual = (mean.unsqueeze(2) - (locations - centers) / LOCAL_SCALE) @ normal_map
    distances = torch.linalg.vector_norm(residual.reshape_as(prediction), dim=-1, keepdim=True)
    return (distances * support).mean()


def training_loss(model, frozen, batch, device, spec, generator):
    partial, valid, gt = point_tensors(batch, device)
    precision, backend, chunk = (spec[f] for f in ("precision", "knn_backend", "knn_chunk"))
    prior, global_feature = prior_with_features(frozen, partial, valid, precision)
    geometry = local_geometry(prior, partial, valid, backend, chunk, guided=model.guided)
    target = paired_displacements(prior, gt, backend, chunk, model.max_speed, spec["coverage_mix"])
    time = torch.rand(len(prior), device=device, generator=generator)
    between = prior + time[:, None, None] * target
    with autocast_context(device, precision):
        condition = model.condition(global_feature, geometry, frozen.grid)
        velocity = model(between, time, prior, condition)
        prediction = evolve(model, prior, condition, spec["rollout_steps"]) if spec["endpoint_weight"] else None
    cfm = ((velocity - target) / LOCAL_SCALE).square().mean()
    cd, soft_miss, surface = cfm.new_zeros(()), cfm.new_zeros(()), cfm.new_zeros(())
    if prediction is not None:
        forward, reverse = bidirectional_distances(prediction, gt, backend, chunk)
        cd = 0.5 * (forward.mean() + reverse.mean())
        soft_miss = 0.5 * sum(((direction - F_RADIUS) / 0.0035).sigmoid().mean()
                              for direction in (forward, reverse))
        if spec["surface_weight"]:
            surface = observation_error(prediction, prior, geometry)
    loss = cfm + spec["endpoint_weight"] * (cd / LOCAL_SCALE + spec["fscore_weight"] * soft_miss)
    loss = loss + spec["surface_weight"] * surface
    return loss, {"cfm_mse": cfm.detach(), "endpoint_cd_l1_raw": cd.detach(),
                  "endpoint_soft_miss": soft_miss.detach(), "observed_surface": surface.detach()}
