"""Single-backbone adaptation of the release spatial velocity field."""
import math
from pathlib import Path
import sys

import torch
from torch import nn

# The frozen snapshot uses absolute imports rooted at short_b.
sys.path.append(str(Path(__file__).resolve().parent / "reproduction" / "short_b"))
from frontier_fm.geometry import PRIOR_CHANNELS, build_geometry, frame, gather
from frontier_fm.model import integrate
from spatial_fm.model import PLANES, Pyramid, SpatialConfig, SpatialContext, SpatialVelocity, splat


def density_pair(partial, prior, valid, center, extent, shape, axes):
    channels = []
    for cloud, mask in ((partial, valid), (prior, torch.ones_like(prior[..., 0]))):
        coord = ((cloud - center) * 2 / extent)[..., axes]
        mass = prior.shape[1] / mask.sum(1, keepdim=True).clamp_min(1)
        density = splat(coord, mask, *shape, mass)
        channels.append(-torch.expm1(-density))
    return torch.stack(channels, dim=1)


class HyperE10(SpatialVelocity):
    """Reuse E10 moving-position queries and geometric velocity readout."""
    def __init__(self, native_width=96):
        nn.Module.__init__(self)
        self.config = c = SpatialConfig(extra_sources=0)
        self.volume = Pyramid(2, (c.volume_width, 32, 48, 64), c.feature_dim, nn.Conv3d, 2)
        self.plane = Pyramid(2*c.plane_depth, (c.plane_width, 48), c.feature_dim, nn.Conv2d, 2*c.plane_depth)
        self.local = nn.Sequential(nn.Linear(PRIOR_CHANNELS + 3 + native_width, 64), nn.SiLU(), nn.Linear(64, 64))
        self.global_proj = nn.Linear(native_width, 64, bias=False)
        width = c.query_width
        self.head_in = nn.Linear(10*c.feature_dim + 64 + 6, width)
        self.time = nn.Sequential(nn.Linear(7, width), nn.SiLU(), nn.Linear(width, width))
        self.readout = nn.Sequential(nn.LayerNorm(width), nn.SiLU(), nn.Linear(width, width), nn.SiLU())
        self.velocity = nn.Linear(width, 7)
        nn.init.zeros_(self.velocity.weight)
        nn.init.zeros_(self.velocity.bias)
        self.added_velocity = None
        self.register_buffer("frequency", math.tau * torch.tensor([1., 2., 4.]), persistent=False)

    def encode(self, geometry, q, partial, valid, native):
        xyz, features, global_features, owner = native
        local = self.local(torch.cat((geometry.fine, q - gather(xyz, owner), gather(features, owner)), -1))
        local = local + self.global_proj(global_features).unsqueeze(1)
        center, extent = frame(q)
        extent = extent * 1.12 + .07
        c = self.config
        inputs = (partial, q, valid, center, extent)
        volume = self.volume(density_pair(*inputs, (c.volume_resolution,)*3, (0, 1, 2)))
        shape = (c.plane_depth, c.plane_resolution, c.plane_resolution)
        planes = tuple(self.plane(density_pair(*inputs, shape, axes).flatten(1, 2)) for axes in PLANES)
        return SpatialContext(volume, planes, center, extent, local, geometry)

    def complete(self, q, partial, valid, native, backend):
        geometry = build_geometry(q, partial, valid, (), backend, 1024)
        condition = self.encode(geometry, q, partial, valid, native)
        return integrate(self, q, condition, nfe=4)


def training_loss(model, q, partial, valid, native, gt, backend, generator):
    from types import SimpleNamespace
    from frontier_fm.objective import training_loss as matched_loss
    from spatial_fm.objective import Objective

    class Bound:
        config = model.config

        def condition(self, geometry):
            return model.encode(geometry, q, partial, valid, native)

        def __call__(self, *args):
            return model(*args)

    recipe = SimpleNamespace(**vars(Objective(backend=backend, precision="float32")), far_band_weight=0.)
    return matched_loss(Bound(), q, partial, valid, (), gt, recipe, generator)[0]
