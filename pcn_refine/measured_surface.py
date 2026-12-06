"""Local measured-surface geometry for a learned velocity direction."""

import torch


@torch.no_grad()
def measured_plane(points, observed, valid, closest, distance, scale):
    """Fit each observed point's 16-neighbor plane, then query it from PCN points."""
    pair_distance = torch.cdist(observed, observed)
    pair_distance.masked_fill_(~valid.unsqueeze(1), torch.inf)
    nearest = pair_distance.topk(min(16, observed.shape[1]), dim=-1, largest=False).indices
    batch = torch.arange(len(points), device=points.device)
    neighbors = observed[batch[:, None, None], nearest]
    mask = valid[batch[:, None, None], nearest]
    centered = neighbors - observed.unsqueeze(2)
    length = torch.linalg.vector_norm(centered, dim=-1)
    radius = length.masked_fill(~mask, 0).amax(dim=2, keepdim=True)
    weight = torch.exp(-(length / radius.clamp_min(1e-8)).square()).masked_fill(~mask, 0)
    weight = weight / weight.sum(dim=2, keepdim=True).clamp_min(1e-8)
    mean = (centered * weight.unsqueeze(-1)).sum(dim=2)
    centered = centered - mean.unsqueeze(2)
    covariance = centered.transpose(-1, -2) @ (centered * weight.unsqueeze(-1))
    eigenvalues, axes = torch.linalg.eigh(covariance)
    smallest, middle, largest = eigenvalues.clamp_min(0).unbind(dim=-1)
    nonplanarity = smallest / middle.clamp_min(1e-12)
    tangent_balance = middle / largest.clamp_min(1e-12)
    reference_batch = batch[:, None]
    normal = axes[..., 0][reference_batch, closest]
    mean = (observed + mean)[reference_batch, closest]
    local = points - mean
    height = (local * normal).sum(dim=-1)
    tangent = local - height.unsqueeze(-1) * normal
    support = torch.linalg.vector_norm(tangent, dim=-1) / largest[reference_batch, closest].clamp_min(1e-12).sqrt()

    patch_radius = radius.squeeze(-1)[reference_batch, closest]
    flatness = nonplanarity[reference_batch, closest]
    balance = tangent_balance[reference_batch, closest]
    # The Gaussian fit uses observation-centered neighborhoods. Adding the
    # point-to-observation distance gives a conservative support radius at Q.
    support_radius = patch_radius + distance
    confidence = (
        ((0.040 - distance) / 0.026).clamp(0, 1)
        * ((0.080 - support_radius) / 0.042).clamp(0, 1)
        * ((0.48 - flatness) / 0.31).clamp(0, 1)
        * ((balance - 0.06) / 0.16).clamp(0, 1)
        * ((3.3 - support) / 1.8).clamp(0, 1)
        * (mask.sum(dim=-1)[reference_batch, closest] >= 3)
    )
    normal_offset = -height.clamp(-0.015, 0.015).unsqueeze(-1) * normal / scale
    direction = normal_offset * confidence.unsqueeze(-1)
    features = torch.cat((
        direction, confidence.unsqueeze(-1), (patch_radius / scale).clamp(max=6).unsqueeze(-1),
        balance.unsqueeze(-1),
    ), dim=-1)
    return features, direction
