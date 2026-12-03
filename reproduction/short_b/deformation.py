"""Frozen bounded local deformation and a geometry-only two-family proposal."""
from itertools import combinations, product

import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree


SPACING = .075
SHORT = .032
LONG = .096
FREEZE = .012
TAPER_END = .042
OUTER = 5
INNER = 24
MATCH_RADIUS = .135
PARENT_RADIUS = .012
PAIR_GAP = .014
HIT = .01
FAR = .03
PARENT_CAP = .110


def limit(values, threshold):
    length = np.linalg.norm(values, axis=-1, keepdims=True)
    return values * (threshold / np.maximum(length, threshold))


def weighted_average(x, pred):
    return float(x[pred].mean()) if np.any(pred) else None


def plane_info(tree, points, n=12, *, with_center=False):
    distances, indices = tree.query(points, k=n)
    neighbors = tree.data[indices]
    center = neighbors.mean(axis=1, keepdims=True)
    residual = neighbors - center
    covariance = residual.transpose(0, 2, 1) @ residual
    eigen, basis = np.linalg.eigh(covariance)
    normal = basis[:, :, 0]
    reliable = ((distances[:, -1] < .032) & (eigen[:, 0] < .20 * eigen[:, 1]) &
                (eigen[:, 1] > .10 * eigen[:, 2]))
    if with_center:
        return normal, reliable, center[:, 0]
    return normal, reliable


class Lattice:
    """A continuous trilinear field with observation-gated translation vectors."""
    def __init__(self, q, raw):
        self.original = np.asarray(q, dtype=np.float32)
        self.q = np.asarray(q, dtype=np.float64)
        self.raw_tree = cKDTree(raw)
        distance, nearest = self.raw_tree.query(self.q)
        self.raw_distance = distance
        taper_u = np.clip((distance - FREEZE) / (TAPER_END - FREEZE), 0, 1)
        self.gate = taper_u * taper_u * (3 - 2 * taper_u)
        raw_grad = (self.q - raw[nearest]) / distance[:, None].clip(1e-12)
        self.gate_grad = raw_grad * (6 * taper_u * (1 - taper_u) / (TAPER_END - FREEZE))[:, None]
        origin = np.floor(self.q / SPACING).astype(np.int64)
        corners = np.asarray(tuple(product((0, 1), repeat=3)), dtype=np.int64)
        rel = self.q / SPACING - origin
        coeff = np.where(corners[None], rel[:, None], 1 - rel[:, None])
        self.weight = coeff.prod(axis=-1)
        self.nodes, flat = np.unique((origin[:, None] + corners).reshape(-1, 3), axis=0, return_inverse=True)
        self.indices = flat.reshape(-1, 8)
        sign = 2 * corners - 1
        self.derivative = np.stack([coeff[:, :, (dim + 1) % 3] * coeff[:, :, (dim + 2) % 3] * sign[None, :, dim] / SPACING
                                    for dim in range(3)], axis=-1)
        row = np.repeat(np.arange(len(q)), 8)
        self.basis = sp.csr_matrix(((self.weight * self.gate[:, None]).ravel(), (row, flat)),
                                   shape=(len(q), len(self.nodes)))
        self.laplacian_penalty = self._penalty()

    def _penalty(self):
        index = {tuple(x): j for j, x in enumerate(self.nodes)}
        links = []
        for i, x in enumerate(self.nodes):
            for axis in np.eye(3, dtype=np.int64):
                j = index.get(tuple(x + axis))
                if j is not None:
                    links.append((i, j))
        links = np.asarray(links).reshape(-1, 2)
        directed = sp.csr_matrix((np.ones(len(links)), (links[:, 0], links[:, 1])), shape=(len(index), len(index)))
        adjacency = directed + directed.T
        lap = sp.diags(np.asarray(adjacency.sum(axis=1)).ravel()) - adjacency
        sample_scale = len(self.q) / len(index)
        return (sample_scale * (.10 * lap + .03 * sp.eye(len(index)))).tocsr()

    def endpoints(self, coefficients):
        moved = np.ascontiguousarray(self.q + self.basis @ coefficients, dtype=np.float32)
        moved[self.gate == 0] = self.original[self.gate == 0]
        return moved

    def differential(self, coefficients):
        per_slot = coefficients[self.indices]
        displacement = np.einsum("ni,nio->no", self.weight, per_slot)
        jacobian = np.eye(3)[None] + self.gate[:, None, None] * np.einsum("nid,nio->nod", self.derivative, per_slot)
        jacobian += displacement[:, :, None] * self.gate_grad[:, None, :]
        det = np.linalg.det(jacobian)
        return {"det_jacobian_min": float(det.min()), "det_jacobian_p01": float(np.quantile(det, .01)),
                "det_jacobian_non_positive_slots": int((det <= 0).sum())}

    def solve(self, mass, moment, warm, radius):
        matrix = self.basis.T @ self.basis.multiply(mass[:, None]) + self.laplacian_penalty
        linear = self.basis.T @ moment
        lipschitz = float(np.asarray(np.abs(matrix).sum(axis=1)).max())
        candidate = extra = warm
        acceleration = 1.
        for _ in range(INNER):
            changed = limit(extra - (matrix @ extra - linear) / lipschitz, radius)
            updated_acceleration = (1 + np.sqrt(1 + 4 * acceleration * acceleration)) * .5
            extra = changed + (acceleration - 1) / updated_acceleration * (changed - candidate)
            acceleration, candidate = updated_acceleration, changed
        return candidate


class Target:
    """An observed fit half, consensus surface, or same-Q smoothing reference."""
    def __init__(self, lattice, points, *, deploy=False, stability=None):
        self.points = np.asarray(points, dtype=np.float64)
        self.ref_tree = cKDTree(self.points)
        self.deploy = deploy
        self.static = stability
        original_distance = cKDTree(lattice.q).query(self.points)[0]
        self.reverse_allowed = np.ones(len(self.points), dtype=bool)
        if deploy:
            self.reverse_allowed = (original_distance > .010) & (original_distance <= PARENT_CAP)
        self.reverse_mass = 1 + np.clip((original_distance - .010) / .040, 0, 1)

    @staticmethod
    def irls(dist, mask, total):
        mass = mask / np.sqrt(dist ** 2 + .006 ** 2)
        return mass * (total / max(mass.sum(), 1e-12))

    def match(self, q, current):
        df, idx = self.ref_tree.query(current)
        dr, owner = cKDTree(current).query(self.points)
        scale = len(q)
        forward = self.irls(df, df <= MATCH_RADIUS, .48 * scale)
        reverse = self.irls(dr, self.reverse_allowed * self.reverse_mass * (dr <= MATCH_RADIUS), .52 * scale)
        mass = forward + np.bincount(owner, weights=reverse, minlength=scale)
        moment = (self.points[idx] - q) * forward[:, None]
        target = (self.points - q[owner]) * reverse[:, None]
        moment += np.column_stack([np.bincount(owner, weights=data, minlength=scale) for data in target.T])
        if self.static is not None and self.static.any():
            mass[self.static] += .12 * scale / self.static.sum()
        return mass, moment


def fit(lattice, target, radius):
    coefficient = np.zeros((len(lattice.nodes), 3), dtype=np.float64)
    current = lattice.q
    for _ in range(OUTER):
        mass, moment = target.match(lattice.q, current)
        coefficient = lattice.solve(mass, moment, coefficient, radius)
        current = lattice.q + lattice.basis @ coefficient
    endpoint = lattice.endpoints(coefficient)
    from_q = np.linalg.norm(endpoint - lattice.q, axis=-1)
    assert np.all(from_q <= radius + 1e-7)
    assert np.array_equal(endpoint[lattice.gate == 0].view(np.int32), lattice.original[lattice.gate == 0].view(np.int32))
    outcome = lattice.differential(coefficient)
    outcome.update(nodes=len(coefficient), projected_cap=radius,
                   active_cap_nodes=int((np.linalg.norm(coefficient, axis=1) >= radius - 1e-6).sum()),
                   protected_pre_mls_rows=int((lattice.gate == 0).sum()))
    return endpoint, outcome


def local_plane_target(q):
    normal, usable, center = plane_info(cKDTree(q), q, n=17, with_center=True)
    orthogonal = (np.einsum("ni,ni->n", center - q, normal) * usable)[:, None] * normal
    return q + limit(orthogonal, .010)


class Family:
    """Count all three mirrors as one vote, with normals from the selected mirror."""
    def __init__(self, clouds):
        self.clouds = clouds
        self.xyz = np.concatenate(clouds, axis=0) if len(clouds) > 1 else clouds[0]
        self.tree = cKDTree(self.xyz)
        self.parts = [cKDTree(cloud) for cloud in clouds] if len(clouds) > 1 else [self.tree]

    def normals(self, index):
        available, inverse = np.unique(index, return_inverse=True)
        result = np.zeros((len(available), 3))
        okay = np.zeros(len(available), dtype=bool)
        for member, tree in enumerate(self.parts):
            mask = available // 16384 == member
            result[mask], okay[mask] = plane_info(tree, self.xyz[available[mask]])
        return result[inverse], okay[inverse]


def family_projections(points, families):
    projected = []
    for f in families:
        distance, index = f.tree.query(points)
        projected.append((distance, index, f.xyz[index]))
    return projected


def family_agreement(points, families, *, radius=PARENT_RADIUS):
    references = family_projections(points, families)
    normals = [family.normals(ind) for (_, ind, _), family in zip(references, families, strict=True)]
    score = np.full(len(points), np.inf)
    center = np.zeros((len(points), 3), dtype=np.float64)
    for i, j in combinations(range(len(families)), 2):
        d_i, _, point_i = references[i]
        d_j, _, point_j = references[j]
        n_i, good_i = normals[i]
        n_j, good_j = normals[j]
        closer = (d_i + d_j) < score
        pair = ((d_i < radius) & (d_j < radius) & closer & good_i & good_j &
                (np.linalg.norm(point_i - point_j, axis=-1) < PAIR_GAP) &
                (np.abs(np.sum(n_i * n_j, axis=-1)) >= .80))
        score[pair] = d_i[pair] + d_j[pair]
        center[pair] = (point_i[pair] + point_j[pair]) * .5
    return np.isfinite(score), center, np.stack([d for d, _, _ in references], axis=1)


def deploy_consensus(raw, q, families, raw_seed):
    rng = np.random.default_rng(raw_seed)
    queries = np.concatenate([family.xyz[np.sort(rng.choice(len(family.xyz), 4096, replace=False))]
                              for family in families], axis=0)
    accepted, midpoint, _ = family_agreement(queries, families)
    midpoint = midpoint[accepted]
    from_q = cKDTree(q).query(midpoint)[0]
    from_raw = cKDTree(raw).query(midpoint)[0]
    selected = midpoint[(from_q <= PARENT_CAP) & (from_raw > FAR)]
    _, keep = np.unique(np.floor(selected / .008).astype(np.int64), return_index=True, axis=0)
    return np.ascontiguousarray(selected[np.sort(keep)], dtype=np.float32)


def frozen_deployment(raw, q, source, seed):
    lattice = Lattice(q, raw)
    families = (Family([source[name] for name in ("x", "z", "xz")]), Family([source["symm"]]),
                Family([source["simba"]]))
    local = Target(lattice, local_plane_target(q))
    smooth, local_info = fit(lattice, local, LONG)
    proposal = deploy_consensus(raw, q, families, seed)
    if len(proposal):
        parent_stable = (np.stack([d for d, _, _ in family_projections(q, families)], axis=1) < PARENT_RADIUS).sum(axis=1) >= 2
        transport = Target(lattice, proposal, deploy=True, stability=parent_stable)
        short, sh_info = fit(lattice, transport, SHORT)
        long, lo_info = fit(lattice, transport, LONG)
    else:
        short = long = q.copy()
        sh_info = lo_info = lattice.differential(np.zeros((len(lattice.nodes), 3)))
    diagnostics = {"local_smooth": local_info, "parents_short": sh_info, "parents_long": lo_info}
    return lattice, families, proposal, {"local_smooth": smooth, "parents_short": short, "parents_long": long}, diagnostics
