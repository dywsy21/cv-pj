"""Single-partial candidate grouping and geometric features for 16K source selection."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import expit

from oracle import N, RADIUS


@dataclass
class Slots:
    anchors: np.ndarray
    points: np.ndarray
    owners: np.ndarray
    features: np.ndarray
    step_mm: np.ndarray
    source: np.ndarray
    geometry: list


@dataclass
class LocalGeometry:
    cloud: np.ndarray
    tree: cKDTree


@dataclass
class LocalDescriptor:
    normal: np.ndarray
    roughness: np.ndarray
    curvature: np.ndarray
    span: np.ndarray
    fine_roughness: np.ndarray
    fine_span: np.ndarray
    plane_origin: np.ndarray


def observation_proposals(observed, anchors):
    sample = anchors.cloud[::4]
    clouds = [observed]
    reliability = [1.]
    for axis in (0, 2):
        limits = np.quantile(sample[:, axis], [.001, .999])
        bbox_center = float(limits.mean())
        offsets = {0., bbox_center, .5 * bbox_center, bbox_center - .006, bbox_center + .006}
        reflection = sample.copy()
        best_cost = np.inf
        best_center = 0.
        for center in sorted(offsets):
            reflection[:, axis] = 2. * center - sample[:, axis]
            d, _ = anchors.tree.query(reflection)
            cost = float(np.mean(np.minimum(d, .05)))
            if cost < best_cost:
                best_cost, best_center = cost, center
        reflected = observed.copy()
        reflected[:, axis] = 2. * best_center - observed[:, axis]
        clouds.append(reflected)
        reliability.append(float(np.exp(-best_cost / .012)))
    return clouds, reliability


def geometry(cloud):
    return LocalGeometry(cloud, cKDTree(cloud))


def descriptors(geometric, query_ids):
    cloud = geometric.cloud
    unique, inverse = np.unique(query_ids, return_inverse=True)
    k = min(24, len(cloud))
    dist, indices = geometric.tree.query(cloud[unique], k=k)
    if k == 1:
        zero = np.zeros(len(query_ids), np.float32)
        default_span = np.full(len(query_ids), .02, np.float32)
        return LocalDescriptor(np.zeros_like(cloud[query_ids]), zero, zero,
                               default_span, zero, default_span, cloud[query_ids])
    neighbor = cloud[indices]
    mean = neighbor.mean(1)
    centered = neighbor - mean[:, None]
    covariance = np.einsum("nki,nkj->nij", centered, centered) / k
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    variance = eigenvalues.clip(0)
    fine = min(k, 6)
    fine_neighbors = neighbor[:, :fine] - neighbor[:, :fine].mean(1, keepdims=True)
    fine_covariance = np.einsum("nki,nkj->nij", fine_neighbors, fine_neighbors) / fine
    fine_roughness = np.sqrt(np.linalg.eigvalsh(fine_covariance)[:, 0].clip(0))
    return LocalDescriptor(
        eigenvectors[inverse, :, 0],
        np.sqrt(variance[inverse, 0]),
        (variance[:, 0] / np.maximum(variance.sum(1), 1e-12))[inverse],
        dist[inverse, -1].astype(np.float32),
        fine_roughness[inverse], dist[inverse, fine - 1].astype(np.float32), mean[inverse],
    )


def log_mm(distance):
    return np.log1p(np.minimum(distance * 1000., 400.))


def concatenate_columns(columns):
    return np.ascontiguousarray(np.column_stack(columns), dtype=np.float32)


def choose_alternatives(anchors, alternative, max_step, per_source):
    dist, owner = anchors.tree.query(alternative)
    valid = np.flatnonzero(dist <= max_step)
    if not len(valid):
        return valid, owner[valid], dist[valid]
    order = valid[np.lexsort((valid, dist[valid], owner[valid]))]
    sorted_owner = owner[order]
    starts = np.flatnonzero(np.r_[True, sorted_owner[1:] != sorted_owner[:-1]])
    sizes = np.diff(np.r_[starts, len(order)])
    ordinal = np.arange(len(order)) - np.repeat(starts, sizes)
    keep = ordinal < max(per_source - 1, 1)
    if per_source > 1:
        keep |= ordinal == np.repeat(sizes - 1, sizes)
    chosen = order[keep]
    return chosen, owner[chosen], dist[chosen]


def make_slots(observed, parents, max_step=.065, per_source=4, only_slots=None):
    """Build anchored rows using only the raw partial and predicted parent point clouds."""

    geometries = [geometry(cloud) for cloud in parents]
    anchor_geom = geometries[0]
    observation_clouds, symmetry_reliability = observation_proposals(observed, anchor_geom)
    geometries.extend(geometry(cloud) for cloud in observation_clouds)
    anchor = anchor_geom.cloud
    anchor_rows = np.arange(len(anchor)) if only_slots is None else np.flatnonzero(only_slots)
    point_parts, owner_parts, distinct_parts, source_parts = [], [], [], []
    for source, geo in enumerate(geometries):
        if source == 0:
            point_index = anchor_rows
            owner = point_index
            step = np.zeros(len(anchor_rows))
        else:
            point_index, owner, step = choose_alternatives(anchor_geom, geo.cloud, max_step, per_source)
        if only_slots is not None and source:
            use = only_slots[owner]
            point_index, owner, step = point_index[use], owner[use], step[use]
        point_parts.append(geo.cloud[point_index])
        owner_parts.append(owner)
        distinct_parts.append(step)
        source_parts.append(np.full(len(point_index), source, dtype=np.int16))

    points = np.concatenate(point_parts)
    owners = np.concatenate(owner_parts)
    steps = np.concatenate(distinct_parts).astype(np.float32)
    sources = np.concatenate(source_parts)
    bbox = np.quantile(anchor, [.01, .99], axis=0)
    center = bbox.mean(0)
    size = np.maximum(bbox[1] - bbox[0], .025)
    normalized_xyz = (points - center) / size
    features = [
        normalized_xyz, np.abs(normalized_xyz),
        np.broadcast_to(np.log(size), (len(points), 3)),
        np.broadcast_to(symmetry_reliability[1:], (len(points), 2)),
    ]
    count = len(geometries)
    source_encoded = np.eye(count, dtype=np.float32)[sources]
    features.append(source_encoded)
    prior_normals = []
    context = []
    o_sample = observed[::max(1, len(observed) // 256)]
    anchor_sample = anchor[::64]
    for source, geometric in enumerate(geometries):
        d, index = geometric.tree.query(points, k=min(4, len(geometric.cloud)))
        if d.ndim == 1:
            d = d[:, None]
            index = index[:, None]
        nearest = index[:, 0]
        info = descriptors(geometric, nearest)
        if source == 0:
            anchor_span = info.span[:len(anchor_rows)]
        normal = info.normal
        offset = points - geometric.cloud[nearest]
        normal_residual = np.abs(np.einsum("ni,ni->n", offset, normal))
        plane_residual = np.abs(np.einsum("ni,ni->n", points - info.plane_origin, normal))
        cloud_spatial = np.linalg.norm(offset - normal * np.einsum("ni,ni->n", offset, normal)[:, None], axis=1)
        features.extend([
            log_mm(d[:, 0]),
            log_mm(d[:, -1]),
            log_mm(info.span),
            log_mm(info.fine_span),
            log_mm(info.roughness),
            log_mm(info.fine_roughness),
            info.curvature,
            log_mm(normal_residual),
            log_mm(plane_residual),
            log_mm(cloud_spatial),
        ])
        prior_normals.append(normal)
        h_dist = geometric.tree.query(anchor_sample)[0]
        o_dist = geometric.tree.query(o_sample)[0]
        context.extend([np.mean(log_mm(h_dist)), np.mean(h_dist < .01),
                        np.mean(log_mm(o_dist)), np.mean(o_dist < .006)])

    # Compare plane directions using sign-independent normal agreement.
    own_normal = np.zeros_like(points)
    for source, normals in enumerate(prior_normals):
        match = sources == source
        own_normal[match] = normals[match]
    features.extend(np.abs(np.einsum("ni,ni->n", own_normal, other)) for other in prior_normals)

    columns = concatenate_columns(features)
    anchor_row = owners if only_slots is None else np.searchsorted(anchor_rows, owners)
    feature_diff = columns - columns[anchor_row]
    delta = points - anchor[owners]
    step_mm = steps * 1000.
    features = concatenate_columns([
        columns, feature_diff, np.abs(delta) * 100., log_mm(steps),
        step_mm / np.maximum(anchor_span[anchor_row] * 1000., 1.),
        np.broadcast_to(context, (len(points), len(context))),
    ])
    return Slots(anchor, points, owners, features, step_mm, sources, geometries)


def thresholds(dist):
    return 8.0 * expit((dist - RADIUS) / .002) + 2.0 * (dist >= RADIUS)


def fit_labels(slots, gt):
    """Return forward risk and local reverse coverage changes for train rows."""

    anchor = slots.anchors
    gt_tree = cKDTree(gt)
    gt_d, gt_indices = cKDTree(anchor).query(gt, k=2)
    gt_owner = gt_indices[:, 0]
    n_anchor = len(anchor)
    n_choices = len(slots.points)
    d_anchor = gt_tree.query(anchor)[0]
    anchor_rows = np.flatnonzero(slots.source == 0)
    need = slice(len(anchor_rows), None)
    points = slots.points[need]
    owners = slots.owners[need]

    k = min(24, len(gt))
    distances, neighbors = gt_tree.query(points, k=k)
    valid = gt_owner[neighbors] != owners[:, None]
    previous = gt_d[neighbors, 0]
    improved = np.minimum(previous, distances)
    gain_dist = np.sum((improved - previous) * valid, axis=1)
    gain_threshold = np.sum((thresholds(improved) - thresholds(previous)) * valid, axis=1)
    old_gt_order = np.argsort(gt_owner, kind="stable")
    counts = np.bincount(gt_owner, minlength=n_anchor)
    starts = np.r_[0, np.cumsum(counts)]
    count = counts[owners]
    row = np.repeat(np.arange(len(points)), count)
    starts_at = np.cumsum(count) - count
    old_gt_id = old_gt_order[np.arange(len(row)) + (starts[owners] - starts_at)[row]]
    replaced = np.linalg.norm(points[row] - gt[old_gt_id], axis=1)
    new_dist = np.minimum(replaced, gt_d[old_gt_id, 1])
    old_dist = gt_d[old_gt_id, 0]
    loss_dist = np.bincount(row, weights=new_dist - old_dist, minlength=len(points))
    loss_threshold = np.bincount(
        row, weights=thresholds(new_dist) - thresholds(old_dist), minlength=len(points),
    )
    candidate_dist = distances[:, 0]
    labels = np.zeros((n_choices, 8), dtype=np.float32)
    labels[need, :4] = concatenate_columns([
        (candidate_dist - d_anchor[owners]) * 1000.,
        thresholds(candidate_dist) - thresholds(d_anchor[owners]),
        (gain_dist + loss_dist) * 1000.,
        gain_threshold + loss_threshold,
    ])
    # Absolute risk and readmission gain make it possible to swap across neighborhoods.
    anchor_ids = slots.owners[anchor_rows]
    anchor_deletion = np.bincount(gt_owner, weights=(gt_d[:, 1] - gt_d[:, 0]) * 1000.
                                  + .3 * (thresholds(gt_d[:, 1]) - thresholds(gt_d[:, 0])),
                                  minlength=n_anchor)
    labels[anchor_rows, 4] = d_anchor[anchor_ids] * 1000.
    labels[anchor_rows, 5] = thresholds(d_anchor[anchor_ids])
    labels[:, 6] = anchor_deletion[slots.owners]
    labels[need, 4] = candidate_dist * 1000.
    labels[need, 5] = thresholds(candidate_dist)
    labels[need, 7] = np.sum((previous - improved) * 1000.
                             + .3 * (thresholds(previous) - thresholds(improved)), axis=1)
    lower = [-42., -10., -85., -55., 0., 0., 0., 0.]
    upper = [42., 10., 60., 55., 65., 10., 35., 80.]
    return np.clip(labels, lower, upper).astype(np.float32)


@dataclass(frozen=True)
class Selection:
    soft: float
    cover: float
    penalty: float
    max_step_mm: float
    proxy: float = 0.
    spacing: float = 0.
    redistribution: float = 0.
    redistribution_gain: float = 1.


def proxy_costs(slots):
    """Estimate reverse marginal cost against alternate geometry; no GT argument."""

    proxy_clouds = [geo.cloud[::2] for geo in slots.geometry[1:-2]]
    proxy = np.concatenate(proxy_clouds)
    proxy_tree = cKDTree(proxy)
    nearest, nn = slots.geometry[0].tree.query(proxy, k=2)
    proxy_owners = nn[:, 0]
    d, ids = proxy_tree.query(slots.points, k=min(12, len(proxy)))
    previous = np.minimum(nearest[ids, 0], .045)
    external = np.sum((np.minimum(d, previous) - previous)
                      * (proxy_owners[ids] != slots.owners[:, None]), axis=1)
    order = np.argsort(proxy_owners, kind="stable")
    counts = np.bincount(proxy_owners, minlength=N)
    starts = np.r_[0, np.cumsum(counts)]
    count = counts[slots.owners]
    rows = np.repeat(np.arange(len(slots.points)), count)
    begin = np.cumsum(count) - count
    prox_id = order[np.arange(len(rows)) + (starts[slots.owners] - begin)[rows]]
    after = np.linalg.norm(slots.points[rows] - proxy[prox_id], axis=1)
    delta = np.minimum(after, nearest[prox_id, 1]) - nearest[prox_id, 0]
    own = np.bincount(rows, weights=delta, minlength=len(slots.points))
    result = (np.clip((own + external) * (N / len(proxy)) * 1000., -60., 60.)).astype(np.float32)
    result[slots.source == 0] = 0.
    return result


def spacing_costs(slots):
    tree = slots.geometry[0].tree
    distance = tree.query(slots.points, k=2)[0][:, 1]
    # Candidate points belong to their nearest anchor and may crowd its neighboring slot.
    anchor_distance = distance[:N][slots.owners]
    result = np.maximum(.9 * anchor_distance - distance, 0.) * 1000.
    return result.astype(np.float32)


def pick(slots, prediction, recipe, proxy=None, spacing=None):
    """Return the best legal union candidate at each original anchor slot."""

    fwd, soft_fwd, cover, soft_cover = prediction[:, :4].T
    costs = (fwd + recipe.soft * soft_fwd + recipe.cover * (cover + recipe.soft * soft_cover)
             + recipe.penalty * slots.step_mm)
    if recipe.proxy:
        costs += recipe.proxy * (proxy_costs(slots) if proxy is None else proxy)
    if recipe.spacing:
        costs += recipe.spacing * (spacing_costs(slots) if spacing is None else spacing)
    eligible = np.flatnonzero(slots.step_mm <= recipe.max_step_mm)
    order = eligible[np.lexsort((eligible, costs[eligible], slots.owners[eligible]))]
    ordered_owner = slots.owners[order]
    chosen = order[np.r_[True, ordered_owner[1:] != ordered_owner[:-1]]]
    if len(chosen) != N:
        raise ValueError(f"Expected {N} unique anchor slots, got {len(chosen)}")
    if recipe.redistribution:
        chosen = redistribute(slots, prediction, chosen, recipe)
    return chosen


def redistribute(slots, prediction, chosen, recipe):
    """Reassign redundant selected points to higher-value candidates across local regions."""

    current = slots.points[chosen]
    tree = cKDTree(current)
    nearby, neighbor = tree.query(current, k=2)
    current_id = np.arange(len(chosen))
    neighbor_id = np.where(neighbor[:, 0] == current_id, neighbor[:, 1], neighbor[:, 0])
    nearest = nearby[:, 1]
    selection_radius = float(np.clip(1.15 * np.quantile(nearest, .55), .0025, .007))
    precision_risk = np.maximum(prediction[:, 4], 0.) + recipe.soft * np.clip(prediction[:, 5], 0., 10.)
    deletion_risk = np.maximum(prediction[chosen, 6], 0.)
    removal_value = precision_risk[chosen] - recipe.redistribution_gain * deletion_risk
    deletion_pool = np.flatnonzero((nearest < .8 * selection_radius) & (slots.source[chosen] < len(slots.geometry) - 3))
    deletion_order = deletion_pool[np.argsort(-removal_value[deletion_pool], kind="stable")]

    nearest_current, _ = tree.query(slots.points)
    plausible = np.flatnonzero((slots.source != 0) & (nearest_current > selection_radius))
    increase = np.maximum(prediction[:, 7], 0.)
    insertion_cost = precision_risk - recipe.redistribution_gain * increase
    if not len(plausible) or not len(deletion_pool):
        return chosen
    # Each shortlisted hypothesis occupies a different spatial bin before the distance check.
    bins = np.floor(slots.points[plausible] / selection_radius).astype(np.int64)
    by_bin = np.lexsort((plausible, insertion_cost[plausible], bins[:, 2], bins[:, 1], bins[:, 0]))
    sorted_bins = bins[by_bin]
    distinct = np.r_[True, np.any(sorted_bins[1:] != sorted_bins[:-1], axis=1)]
    eligible = plausible[by_bin[distinct]]
    candidates = eligible[np.argsort(insertion_cost[eligible], kind="stable")]

    budget = int(round(N * recipe.redistribution))
    if budget == 0:
        return chosen
    keep = np.ones(N, dtype=bool)
    essential = np.zeros(N, dtype=bool)
    donors = []
    for donor in deletion_order:
        neighbor_slot = neighbor_id[donor]
        if essential[donor] or not keep[neighbor_slot]:
            continue
        keep[donor] = False
        essential[neighbor_slot] = True
        donors.append(donor)
        if len(donors) == budget:
            break

    competing = cKDTree(slots.points[candidates]).query_pairs(selection_radius, output_type="ndarray")
    competing = competing[np.argsort(competing[:, 0], kind="stable")]
    ends = np.r_[0, np.cumsum(np.bincount(competing[:, 0], minlength=len(candidates)))]
    blocked = np.zeros(len(candidates), dtype=bool)
    result = chosen.copy()
    transferred = 0
    for rank, new in enumerate(candidates):
        if blocked[rank]:
            continue
        donor = donors[transferred]
        if insertion_cost[new] >= removal_value[donor]:
            break
        result[donor] = new
        blocked[competing[ends[rank]:ends[rank + 1], 1]] = True
        transferred += 1
        if transferred == len(donors):
            break
    return result
