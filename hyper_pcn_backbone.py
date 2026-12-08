"""Expose the downloaded Hyper-PCN's final decoder features to the spatial flow."""
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import torch

from pcn_experiment.data import sample_partial
from pcn_experiment.runtime import sha256_file


def create(spec, device):
    sys.path.insert(0, str(Path(spec["repo"]).resolve()))
    from models.Hyper_PCN import Hyper_PCN

    if sha256_file(Path(spec["checkpoint"])) != spec["checkpoint_sha256"]:
        raise ValueError("Hyper-PCN checkpoint differs from training spec")
    model = Hyper_PCN(SimpleNamespace(up_factors="2,8", include_input=False))
    state = torch.load(spec["checkpoint"], map_location="cpu", weights_only=True)["base_model"]
    model.load_state_dict({k.removeprefix("module."): v for k, v in state.items()})
    model.to(device).requires_grad_(False).eval()

    @torch.no_grad()
    def predict(raw, tokens):
        points = []
        for cloud, token in zip(raw, tokens, strict=True):
            digest = token.rsplit("/", 1)[-1]
            rng = np.random.default_rng(np.random.SeedSequence([17, int(digest[:16], 16)]))
            points.append(sample_partial(cloud, rng)[0])
        x = torch.as_tensor(np.stack(points), device=device)
        hidden = []
        hook = model.cfg_transformer_2.fc[-1].register_forward_pre_hook(
            lambda module, inputs: hidden.append(inputs[0]))
        try:
            _, parents, q = model(x)
        finally:
            hook.remove()
        features, = hidden
        # CFGTransformer expands each parent into eight consecutive children.
        owner = torch.arange(parents.size(1), device=device).repeat_interleave(8)
        return dict(q=q, xyz=parents, feat=features, global_feat=features.amax(1),
                    point2patch=owner.expand(len(x), -1))
    return predict
