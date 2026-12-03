"""Exact Euclidean nearest-neighbor search and differentiable CD-L1."""

from functools import lru_cache
from importlib import import_module

import torch


BACKENDS = ("auto", "triton", "chamfer", "pytorch3d", "scipy", "torch")
F_RADIUS = 0.01


@lru_cache(maxsize=None)
def _backend_function(name):
    if name == "triton":
        return import_module(".triton_cd", __package__).forward
    if name == "chamfer":
        return import_module("chamfer").forward
    if name == "pytorch3d":
        return import_module("pytorch3d.ops").knn_points
    if name == "scipy":
        return import_module("scipy.spatial").cKDTree
    raise ValueError(f"Unknown optional backend {name!r}")


def choose_backend(name, device):
    device_type = torch.device(device).type
    if name == "auto":
        candidates = ("triton", "chamfer", "pytorch3d") if device_type == "cuda" else ("scipy",)
        for candidate in candidates:
            try:
                _backend_function(candidate)
            except (AttributeError, ImportError, OSError, RuntimeError):
                continue
            return candidate
        return "torch"
    if name in ("triton", "chamfer", "pytorch3d") and device_type != "cuda":
        raise ValueError(f"{name} backend requires CUDA")
    if name == "scipy" and device_type != "cpu":
        raise ValueError("scipy backend requires CPU")
    if name != "torch":
        _backend_function(name)
    return name


def _torch_bidirectional(first, second, chunk):
    batch, n_first = first.shape[:2]
    n_second = second.shape[1]
    first_best = first.new_full((batch, n_first), torch.inf)
    second_best = first.new_full((batch, n_second), torch.inf)
    first_index = torch.zeros((batch, n_first), device=first.device, dtype=torch.long)
    second_index = torch.zeros((batch, n_second), device=first.device, dtype=torch.long)
    for first_start in range(0, n_first, chunk):
        first_slice = slice(first_start, first_start + chunk)
        for second_start in range(0, n_second, chunk):
            second_slice = slice(second_start, second_start + chunk)
            # Avoid dot-product cancellation for coincident and nearly coincident points.
            distance = torch.cdist(
                first[:, first_slice], second[:, second_slice],
                compute_mode="donot_use_mm_for_euclid_dist",
            )
            first_value, first_candidate = distance.min(dim=2)
            second_value, second_candidate = distance.min(dim=1)
            for value, candidate, offset, best, index, part in (
                (first_value, first_candidate, second_start, first_best, first_index, first_slice),
                (second_value, second_candidate, first_start, second_best, second_index, second_slice),
            ):
                better = value < best[:, part]
                best[:, part] = torch.minimum(value, best[:, part])
                index[:, part] = torch.where(better, candidate + offset, index[:, part])
    return first_index, second_index


@torch.no_grad()
def bidirectional_indices(first, second, backend, chunk=1024):
    """Return first→second and second→first index tensors of shape B×N."""
    first, second = first.detach().float().contiguous(), second.detach().float().contiguous()
    if first.shape[1] == 0 or second.shape[1] == 0:
        raise ValueError("Nearest-neighbor search requires nonempty point clouds")
    if backend == "triton":
        _, _, first_index, second_index = _backend_function("triton")(first, second)
        return first_index.long(), second_index.long()
    if backend == "chamfer":
        with torch.cuda.device(first.device):
            # The original extension launches on the default CUDA stream.
            current = torch.cuda.current_stream(first.device)
            default = torch.cuda.default_stream(first.device)
            if current != default:
                default.wait_stream(current)
            with torch.cuda.stream(default):
                _, _, first_index, second_index = _backend_function("chamfer")(first, second)
                first_index, second_index = first_index.long(), second_index.long()
            if current != default:
                current.wait_stream(default)
                first_index.record_stream(current)
                second_index.record_stream(current)
        return first_index, second_index
    if backend == "pytorch3d":
        knn = _backend_function("pytorch3d")
        first_index = knn(first, second, K=1).idx.squeeze(-1)
        second_index = knn(second, first, K=1).idx.squeeze(-1)
        return first_index, second_index
    if backend == "scipy":
        tree = _backend_function("scipy")
        first_indices, second_indices = [], []
        for a, b in zip(first.numpy(), second.numpy()):
            first_indices.append(torch.from_numpy(tree(b).query(a, k=1)[1]).long())
            second_indices.append(torch.from_numpy(tree(a).query(b, k=1)[1]).long())
        return torch.stack(first_indices), torch.stack(second_indices)
    if backend == "torch":
        return _torch_bidirectional(first, second, chunk)
    raise ValueError(f"Resolve backend before nearest-neighbor search, got {backend!r}")


def matched_distances(query, reference, indices):
    neighbors = reference.float().gather(1, indices.unsqueeze(-1).expand(-1, -1, 3))
    # vector_norm supplies the zero subgradient for exactly matching points.
    return torch.linalg.vector_norm(query.float() - neighbors, dim=-1)


def bidirectional_distances(first, second, backend, chunk=1024):
    first_index, second_index = bidirectional_indices(first, second, backend, chunk)
    return matched_distances(first, second, first_index), matched_distances(second, first, second_index)


def chamfer_l1(first, second, backend, chunk=1024):
    """Per-object average of the two mean Euclidean nearest distances."""
    first_to_second, second_to_first = bidirectional_distances(first, second, backend, chunk)
    return (first_to_second.mean(dim=1) + second_to_first.mean(dim=1)) / 2


def scores_at_threshold(fine_to_gt, gt_to_fine):
    precision = (fine_to_gt < F_RADIUS).float().mean(dim=1)
    recall = (gt_to_fine < F_RADIUS).float().mean(dim=1)
    denominator = precision + recall
    f_score = torch.where(denominator > 0, 2 * precision * recall / denominator, 0)
    return precision, recall, f_score
