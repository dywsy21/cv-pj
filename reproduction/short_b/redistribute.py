"""Redistribute slots on a surface fitted once from the original prior."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree


@dataclass
class Charts:
    origin: np.ndarray
    basis: np.ndarray
    normal: np.ndarray
    radius: np.ndarray
    spacing: np.ndarray
    coefficient: np.ndarray
    active: np.ndarray


def polynomial(unit):
    x, y = np.moveaxis(unit, -1, 0)
    return np.stack((x, y, x * x, x * y, y * y), axis=-1)


def fit_surface(prior):
    origin = np.asarray(prior, dtype=np.float64)
    if origin.shape != (16384, 3) or not np.isfinite(origin).all():
        raise ValueError("Expected 16,384 finite source coordinates")
    distance, neighbors = cKDTree(origin).query(origin, k=25)
    distance, neighbors = distance[:, 1:], neighbors[:, 1:]
    displacement = origin[neighbors] - origin[:, None]
    radius = distance[:, -1].clip(1e-6)
    weighted = np.exp(-2.0 * (distance / radius[:, None]) ** 2)
    weighted /= weighted.sum(axis=1, keepdims=True)
    centered = displacement - (weighted[..., None] * displacement).sum(axis=1, keepdims=True)
    spread, vectors = np.linalg.eigh((centered * weighted[..., None]).transpose(0, 2, 1) @ centered)
    normal, basis = vectors[..., 0], vectors[..., 1:]
    scaled = displacement / radius[:, None, None]
    tangent = scaled @ basis
    height = (scaled @ normal[..., None])[..., 0]
    angle = np.sort(np.arctan2(tangent[..., 1], tangent[..., 0]), axis=1)
    circular_gap = np.diff(angle, axis=1, append=angle[:, :1] + 2 * np.pi).max(axis=1)
    normal_cosine = np.abs((normal[neighbors] * normal[:, None]).sum(axis=-1))
    design = polynomial(tangent)
    fit = (design * weighted[..., None]).transpose(0, 2, 1)
    coefficient = np.linalg.solve(fit @ design + .001 * np.eye(5), fit @ height[..., None])[..., 0]
    residual = np.abs((design @ coefficient[..., None])[..., 0] - height)
    spacing = distance[:, 7] * np.sqrt(np.pi / 8)
    # Prefer a two-dimensional, well-covered chart with one locally agreed
    # surface. Lines, exposed edges, crossing sheets and noisy patches stay fixed.
    active = ((radius < .034) & (spacing > .00022) & (spread[:, 0] < .12 * spread[:, 1])
              & (spread[:, 1] > .21 * spread[:, 2]) & (circular_gap < 2.15)
              & (np.quantile(normal_cosine, .25, axis=1) > .82)
              & (np.quantile(residual, .75, axis=1) < .12)
              & (np.linalg.norm(coefficient[:, :2], axis=1) < .35))
    return Charts(origin, basis, normal, radius, spacing, coefficient, active)


def reproject(chart, displacement):
    features = polynomial(displacement / chart.radius[:, None])
    height = (features * chart.coefficient).sum(axis=1) * chart.radius
    lateral = (chart.basis @ displacement[..., None])[..., 0]
    return chart.origin + lateral + height[:, None] * chart.normal


def limit_rows(vector, bound):
    return vector * np.minimum(1., bound / np.linalg.norm(vector, axis=1).clip(1e-12))[:, None]


def move(chart, current, proposal):
    proposal = limit_rows(proposal, np.minimum(.45 * chart.spacing, .0022))
    updated = limit_rows(current + proposal, np.minimum(.85 * chart.spacing, .0042))
    return np.where(chart.active[:, None], updated, 0.)


def repulsion(chart, moved):
    _, neighbors = cKDTree(moved).query(moved, k=10)
    neighbors = neighbors[:, 1:]
    delta = moved[neighbors] - moved[:, None]
    lateral = delta @ chart.basis
    tangent_distance = np.linalg.norm(lateral, axis=2)
    normal_cosine = np.abs((chart.normal[neighbors] * chart.normal[:, None]).sum(axis=2))
    separation = .52 * (chart.spacing[neighbors] + chart.spacing[:, None])
    same_surface = (normal_cosine > .82) & (np.abs((delta @ chart.normal[..., None])[..., 0]) < .24 * separation)
    shortfall = np.maximum(1 - tangent_distance / separation.clip(1e-8), 0) ** 2
    push = -lateral * (shortfall * same_surface / tangent_distance.clip(1e-12))[..., None]
    return (.7 * chart.spacing[:, None]) * push.sum(axis=1)


def quadrature(chart, count=8):
    ids = np.flatnonzero(chart.active)
    k = np.arange(count)[None, :]
    phase = 2.399963229728653 * (ids[:, None] + k)
    radial = .72 * chart.spacing[ids, None] * np.sqrt((k + .5) / count)
    coordinates = radial[..., None] * np.stack((np.cos(phase), np.sin(phase)), axis=-1)
    unit = coordinates / chart.radius[ids, None, None]
    height = (polynomial(unit) @ chart.coefficient[ids, :, None])[..., 0] * chart.radius[ids, None]
    xyz = (chart.origin[ids, None] + coordinates @ chart.basis[ids].transpose(0, 2, 1)
           + height[..., None] * chart.normal[ids, None])
    c = chart.coefficient[ids, :, None]
    gx = c[:, 0] + 2 * c[:, 2] * unit[..., 0] + c[:, 3] * unit[..., 1]
    gy = c[:, 1] + c[:, 3] * unit[..., 0] + 2 * c[:, 4] * unit[..., 1]
    area = np.sqrt(1 + gx * gx + gy * gy) * chart.spacing[ids, None] ** 2 / count
    return ids.repeat(count), xyz.reshape(-1, 3), area.reshape(-1)


def lloyd(chart, moved, quadrature_sites):
    chart_ids, xyz, area = quadrature_sites
    distance, owner = cKDTree(moved).query(xyz)
    cosine = np.abs((chart.normal[owner] * chart.normal[chart_ids]).sum(axis=1))
    permitted = chart.active[owner] & (cosine > .82) & (distance < .7 * chart.radius[owner])
    offset = xyz - moved[owner]
    permitted &= np.abs((chart.normal[owner] * offset).sum(axis=1)) < .35 * chart.spacing[owner]
    area = area * permitted
    count = len(moved)
    mass = np.bincount(owner, area, minlength=count)
    moment = np.stack([np.bincount(owner, area * axis, minlength=count) for axis in offset.T], axis=1)
    center = moment / mass.clip(1e-16)[:, None]
    return .7 * (center[:, None] @ chart.basis)[:, 0]


def iterate(chart, method, checkpoints):
    current = np.zeros((len(chart.origin), 2))
    points = chart.origin
    sites = quadrature(chart) if method == "lloyd" else None
    for step in range(1, max(checkpoints) + 1):
        proposal = lloyd(chart, points, sites) if sites is not None else repulsion(chart, points)
        current = move(chart, current, proposal)
        points = reproject(chart, current)
        if step in checkpoints:
            yield step, points


def as_completion(points, prior, active):
    evolved = np.ascontiguousarray(points, dtype=np.float32)
    evolved[~active] = prior[~active]
    return evolved


def redistribute(prior, *, steps=3):
    """Freeze same-surface charts fitted to Q and apply the audited repulsion."""
    if steps < 1:
        raise ValueError("Require at least one geometric update")
    chart = fit_surface(prior)
    _, updated = next(iterate(chart, "repulsion", (steps,)))
    return as_completion(updated, prior, chart.active)


def alternatives(prior, steps=(1, 3)):
    started = perf_counter()
    chart = fit_surface(prior)
    prepared = perf_counter() - started
    results = {}
    for method in ("repulsion", "lloyd"):
        started = perf_counter()
        for step, points in iterate(chart, method, steps):
            evolved = as_completion(points, prior, chart.active)
            stats = {"seconds": prepared + perf_counter() - started, "eligible": int(chart.active.sum()),
                     "moved": int(np.count_nonzero(np.any(evolved != prior, axis=1))),
                     "max_displacement": float(np.linalg.norm(evolved - prior, axis=1).max())}
            results[f"{method}-{step}"] = evolved, stats
    return results
