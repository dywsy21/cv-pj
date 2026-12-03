"""Deterministic same-object geometric bijections with linear tensor storage."""

import torch


def coordinate_order(points):
    order = torch.arange(points.shape[1], device=points.device).expand(points.shape[0], -1)
    for axis in (2, 1, 0):
        ranks = points[:, :, axis].gather(1, order).argsort(dim=1, stable=True)
        order = order.gather(1, ranks)
    return order


@torch.no_grad()
def coupled_indices(prior, complete):
    """Return the GT permutation in the original prior slots, for matching B×N×3 clouds."""
    if prior.shape != complete.shape or prior.ndim != 3 or prior.shape[2] != 3:
        raise ValueError("Geometric coupling requires equal B×N×3 shapes")
    batch_size, size, _ = prior.shape
    if size < 1 or size & (size - 1):
        raise ValueError("Geometric coupling requires a positive power-of-two point count")
    prior_order = coordinate_order(prior).unsqueeze(1)
    gt_order = coordinate_order(complete).unsqueeze(1)
    batch = torch.arange(batch_size, device=prior.device)[:, None, None]
    while prior_order.shape[2] > 1:
        source = prior[batch, prior_order]
        target = complete[batch, gt_order]
        high = torch.maximum(source.amax(dim=2), target.amax(dim=2))
        low = torch.minimum(source.amin(dim=2), target.amin(dim=2))
        axes = (high - low).argmax(dim=2)
        dims = axes[:, :, None, None].expand(-1, -1, prior_order.shape[2], 1)
        prior_ranks = source.gather(3, dims).squeeze(3).argsort(dim=2, stable=True)
        gt_ranks = target.gather(3, dims).squeeze(3).argsort(dim=2, stable=True)
        half = prior_order.shape[2] // 2
        prior_order = prior_order.gather(2, prior_ranks).reshape(batch_size, -1, half)
        gt_order = gt_order.gather(2, gt_ranks).reshape(batch_size, -1, half)
    indices = torch.empty((batch_size, size), device=prior.device, dtype=torch.long)
    return indices.scatter_(1, prior_order.squeeze(2), gt_order.squeeze(2))


def gather_targets(complete, indices):
    return complete.gather(1, indices.unsqueeze(-1).expand(-1, -1, 3))
