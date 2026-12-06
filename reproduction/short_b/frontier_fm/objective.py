"""Random-time velocity supervision and differentiable endpoint objectives."""

import torch

from pcn_experiment.geometry import F_RADIUS, bidirectional_distances, bidirectional_indices, matched_distances
from pcn_experiment.runtime import autocast_context
from pcn_flow.pairing import coupled_indices

from .geometry import FINE_SIZE, LOCAL_SCALE, build_geometry, frame, gather, local_surfaces, pool_cells, project
from .model import integrate


@torch.no_grad()
def short_displacement(source, gt, backend, chunk, cap, coverage_mix, plane_mix, transport_mix, local_cells):
    nearest, owner = bidirectional_indices(source, gt, backend, chunk)
    attraction = gather(gt, nearest) - source
    offsets = gt - gather(source, owner)
    weight = (1 + offsets.square().sum(dim=-1, keepdim=True) / LOCAL_SCALE ** 2).reciprocal()
    mass = torch.zeros_like(source[..., :1]).scatter_add_(1, owner.unsqueeze(-1), weight)
    total = torch.zeros_like(source).scatter_add_(1, owner.unsqueeze(-1).expand_as(source), offsets * weight)
    coverage = (total + attraction) / (mass + 1)
    base = attraction
    if plane_mix:
        center, extent = frame(gt)
        surface, normal, _, confidence, _, _ = local_surfaces(gt, center, extent)
        closest_plane = project((gather(surface, nearest) - source), gather(normal, nearest))
        distance = torch.linalg.vector_norm(attraction, dim=-1, keepdim=True)
        support = gather(confidence, nearest) * (1 + distance / 0.02).reciprocal()
        base = torch.lerp(attraction, closest_plane, plane_mix * support)
        coverage = base + (coverage - attraction)
    displacement = torch.lerp(base, coverage, coverage_mix)
    if transport_mix:
        permutation = coupled_indices(source, gt)
        balanced = gather(gt, permutation) - source
        length = torch.linalg.vector_norm(balanced, dim=-1, keepdim=True)
        bounded = balanced * (cap / length.clamp_min(cap))
        pooled, _ = pool_cells(bounded, local_cells, FINE_SIZE ** 3)
        smooth = torch.lerp(gather(pooled, local_cells), bounded, 0.35)
        # Prefer local correspondences when rank matching crosses distant surfaces.
        direct = torch.linalg.vector_norm(attraction, dim=-1, keepdim=True)
        support = (1 + ((length - 1.5 * direct - 0.012).clamp_min(0) / 0.06).square()).reciprocal()
        displacement = torch.lerp(displacement, smooth, transport_mix * support)
    norm = torch.linalg.vector_norm(displacement, dim=-1, keepdim=True)
    return displacement * (cap / norm.clamp_min(cap))


def far_threshold_gap(reverse, gt, partial, valid, backend, chunk):
    """Penalize missed coverage near the threshold on the unobserved training surface."""
    with torch.no_grad():
        first_valid = valid.to(torch.int32).argmax(dim=1, keepdim=True)
        observed_points = torch.where(valid.unsqueeze(-1), partial, gather(partial, first_valid))
        visibility, _ = bidirectional_distances(gt, observed_points, backend, chunk)
        unseen = ((visibility - 0.025) / 0.020).clamp(0, 1)
        distances = reverse.detach()
        near_threshold = ((distances - 0.008) / 0.002).clamp(0, 1)
        within_reach = ((0.024 - distances) / 0.004).clamp(0, 1)
        weight = unseen * near_threshold * within_reach
    margin = 0.002 * torch.nn.functional.softplus((reverse - F_RADIUS) / 0.002)
    return ((weight * margin).sum(dim=1) / (weight.sum(dim=1) + 1)).mean()


def training_loss(model, prior, partial, valid, sources, gt, args, generator, *, alternate=None, f_temperature=0.003):
    coverage_neighbors = 3 if args.recall_neighbor_weight else 0
    geometry = build_geometry(prior, partial, valid, sources, args.backend, args.knn_chunk,
                              transport=model.config.transport, recall_neighbors=coverage_neighbors)
    if args.noise > 0:
        perturbation = torch.randn(prior.shape, device=prior.device, generator=generator).clamp(-3, 3)
        apply = torch.rand((len(prior), 1, 1), device=prior.device, generator=generator) < 0.5
        start = prior + args.noise * perturbation * apply
    else:
        start = prior
    target = short_displacement(start, gt, args.backend, args.knn_chunk,
                                model.config.max_speed * 0.90, args.coverage_mix, args.plane_mix,
                                args.transport_target, geometry.near_cells)
    time = torch.rand(len(prior), device=prior.device, generator=generator)
    fraction = time[:, None, None]
    position = start + fraction * target
    if args.bridge_noise:
        # This bridge keeps both endpoints. Its exact analytic derivative
        # includes the curved noise term supervised at the same random time.
        noise = args.bridge_noise * torch.randn(prior.shape, device=prior.device, generator=generator).clamp(-2, 2)
        position = position + 4 * fraction * (1 - fraction) * noise
        target = target + 4 * (1 - 2 * fraction) * noise
    with autocast_context(prior.device, args.precision):
        condition = model.condition(geometry)
        velocity = model(position, time, prior, condition)
        prediction = (integrate(model, prior, condition, nfe=args.rollout_nfe)
                      if args.endpoint_weight or alternate is not None else None)

    cfm_by_object = ((velocity - target) / LOCAL_SCALE).square().mean(dim=(1, 2))
    time_weight = 1 + args.early_weight * ((1 - time).square() - 1 / 3)
    cfm = (cfm_by_object * time_weight).mean()
    cd, f_miss, smooth, consistency, far_gap = (cfm.new_zeros(()) for _ in range(5))
    if args.endpoint_weight:
        pred_index, gt_index = bidirectional_indices(prediction, gt, args.backend, args.knn_chunk)
        forward = matched_distances(prediction, gt, pred_index)
        reverse = matched_distances(gt, prediction, gt_index)
        cd = torch.lerp(forward.mean(), reverse.mean(), args.recall_weight)
        if args.far_band_weight:
            far_gap = far_threshold_gap(reverse, gt, partial, valid, args.backend, args.knn_chunk)
        if args.tail_weight:
            tail = torch.lerp((forward - F_RADIUS).relu().mean(), (reverse - F_RADIUS).relu().mean(),
                              args.recall_weight)
            cd = cd + args.tail_weight * tail
        hit_p = ((F_RADIUS - forward) / f_temperature).sigmoid().mean(dim=1)
        recall_hit = ((F_RADIUS - reverse) / f_temperature).sigmoid()
        if coverage_neighbors:
            neighbor_index, neighbor_valid = geometry.recall_neighborhood
            nearby = gather(neighbor_index, gt_index)
            mask = gather(neighbor_valid, gt_index)
            candidate_distance = torch.linalg.vector_norm(gt.unsqueeze(2) - gather(prediction, nearby), dim=-1)
            candidates = torch.cat((reverse.unsqueeze(-1), candidate_distance), dim=-1)
            eligible = torch.cat((torch.ones_like(mask[..., :1]), mask), dim=-1)
            # The exact closest point remains in the candidate set. Fixed
            # weights distribute soft recall gradients among nearby points.
            weights = (-candidates.detach() / 0.002).masked_fill(~eligible, -torch.inf).softmax(-1)
            shared = (weights * ((F_RADIUS - candidates) / f_temperature).sigmoid()).sum(dim=-1)
            recall_hit = torch.lerp(recall_hit, shared, args.recall_neighbor_weight)
        hit_r = recall_hit.mean(dim=1)
        f_miss = 1 - (2 * hit_p * hit_r / (hit_p + hit_r).clamp_min(1e-6)).mean()
    if alternate is not None:
        observed_other, valid_other = alternate
        alternate_to_current, _ = bidirectional_distances(observed_other, partial, args.backend, args.knn_chunk)
        alternate_to_gt, _ = bidirectional_distances(observed_other, gt, args.backend, args.knn_chunk)
        alternate_to_prediction, _ = bidirectional_distances(observed_other, prediction, args.backend, args.knn_chunk)
        # Prefer true measured surfaces from parts occluded in the current
        # training view, using only the other scan as endpoint supervision.
        support = ((alternate_to_current - 0.025) / 0.030).clamp(0, 1)
        support *= ((0.015 - alternate_to_gt) / 0.010).clamp(0, 1) * valid_other
        consistency = ((alternate_to_prediction * support).sum(dim=1) / (support.sum(dim=1) + 1)).mean()
    if args.smoothness:
        differential = (velocity - gather(velocity, geometry.smoothing_neighbor)) / LOCAL_SCALE
        smooth = (differential.square().sum(dim=-1) * geometry.smoothing_weight).mean()
    loss = args.velocity_weight * cfm + args.endpoint_weight * (cd / LOCAL_SCALE + args.f_weight * f_miss) + args.smoothness * smooth
    loss = loss + args.cross_view_weight * consistency / LOCAL_SCALE
    if args.far_band_weight:
        loss = loss + args.endpoint_weight * args.far_band_weight * far_gap / LOCAL_SCALE
    return loss, torch.stack((loss, cfm, cd, f_miss, smooth, target.square().mean().sqrt(), consistency, far_gap)).detach()
