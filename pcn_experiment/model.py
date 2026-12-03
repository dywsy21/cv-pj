"""PCN baseline and the two local folding variants."""

import torch
from torch import nn
from torch.nn import functional as F


VARIANTS = ("A", "B", "C")
COARSE_POINTS = 1024
GRID_SIZE = 4
FEATURE_WIDTH = 1024
LOCAL_WIDTH = 32
LOCAL_NEIGHBORS = 8
GATE_RADIUS = 0.05


class PCN(nn.Module):
    def __init__(self, variant):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f"Unknown PCN variant {variant!r}")
        self.variant = variant
        self.first_conv = nn.Sequential(
            nn.Conv1d(3, 128, 1),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Conv1d(128, 256, 1),
        )
        self.second_conv = nn.Sequential(
            nn.Conv1d(512, 512, 1),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Conv1d(512, FEATURE_WIDTH, 1),
        )
        self.coarse_mlp = nn.Sequential(
            nn.Linear(FEATURE_WIDTH, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, COARSE_POINTS * 3),
        )
        self.fold_input = nn.Linear(FEATURE_WIDTH + 2 + 3, 512)
        self.fold_mlp = nn.Sequential(
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Conv1d(512, 512, 1),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Conv1d(512, 3, 1),
        )
        ticks = torch.linspace(-0.05, 0.05, GRID_SIZE)
        # Standard PCN seed order advances the x coordinate first.
        self.register_buffer("grid", torch.cartesian_prod(ticks, ticks).flip(-1))

        # Instantiate all shared layers first so the seed gives A/B/C identical shared weights.
        if variant != "A":
            self.local_mlp = nn.Sequential(
                nn.Linear(256 + 3, 64),
                nn.ReLU(inplace=True),
                nn.Linear(64, LOCAL_WIDTH),
            )
            self.local_projection = nn.Linear(LOCAL_WIDTH, 512, bias=False)

    def _local_descriptor(self, partial, point_features, coarse, valid_mask):
        with torch.no_grad():
            anchor = coarse.detach().float()
            observed = partial.detach().float()
            distance = (anchor[:, :, 0, None] - observed[:, None, :, 0]).square_()
            for axis in (1, 2):
                delta = anchor[:, :, axis, None] - observed[:, None, :, axis]
                distance.addcmul_(delta, delta)
                del delta
            distance.masked_fill_(~valid_mask.unsqueeze(1), torch.inf)
            indices = distance.topk(LOCAL_NEIGHBORS, dim=-1, largest=False, sorted=True).indices

        batch = torch.arange(len(partial), device=partial.device)[:, None, None]
        valid = valid_mask[batch, indices]
        offsets = partial[batch, indices] - coarse.float().unsqueeze(2)
        features = point_features.transpose(1, 2)[batch, indices]
        encoded = self.local_mlp(torch.cat((offsets, features), dim=-1))
        local = encoded.masked_fill(~valid.unsqueeze(-1), -torch.inf).amax(dim=2)
        if self.variant == "C":
            nearest_squared = offsets[:, :, 0].square().sum(dim=-1, keepdim=True)
            gate = torch.exp(-nearest_squared / (2 * GATE_RADIUS**2))
            local = local * gate.to(local.dtype)
        return local

    def forward(self, partial, valid_mask):
        point_features = self.first_conv(partial.transpose(1, 2))
        pooled = point_features.max(dim=2, keepdim=True).values.expand_as(point_features)
        global_feature = self.second_conv(torch.cat((pooled, point_features), dim=1)).max(dim=2).values
        coarse = self.coarse_mlp(global_feature).reshape(-1, COARSE_POINTS, 3)

        # Split the first pointwise affine map across the broadcast operands.
        # This is the same folding map without materializing 1024 repeated features per fine point.
        weight = self.fold_input.weight
        global_hidden = F.linear(global_feature, weight[:, :FEATURE_WIDTH], self.fold_input.bias)
        grid_hidden = F.linear(self.grid, weight[:, FEATURE_WIDTH:FEATURE_WIDTH + 2])
        anchor_hidden = F.linear(coarse, weight[:, FEATURE_WIDTH + 2:]) + global_hidden.unsqueeze(1)
        if self.variant != "A":
            local = self._local_descriptor(partial, point_features, coarse, valid_mask)
            anchor_hidden = anchor_hidden + self.local_projection(local)

        fold_hidden = anchor_hidden.unsqueeze(2) + grid_hidden.view(1, 1, GRID_SIZE**2, -1)
        fold_hidden = fold_hidden.flatten(1, 2).transpose(1, 2).contiguous()
        offsets = self.fold_mlp(fold_hidden).transpose(1, 2).reshape(-1, COARSE_POINTS, GRID_SIZE**2, 3)
        fine = (offsets.float() + coarse.float().unsqueeze(2)).flatten(1, 2)
        return coarse.float(), fine


def load_qinglew_state(model, upstream):
    """Copy the released PCN-PyTorch tensors into the factored folding model."""
    folding = {
        "0": "fold_input",
        "1": "fold_mlp.0",
        "3": "fold_mlp.2",
        "4": "fold_mlp.3",
        "6": "fold_mlp.5",
    }
    converted = {"grid": model.grid}
    for name, value in upstream.items():
        name = name.removeprefix("module.")
        if name.startswith("mlp."):
            name = "coarse_mlp." + name.removeprefix("mlp.")
        elif name.startswith("final_conv."):
            _, layer, parameter = name.split(".")
            name = f"{folding[layer]}.{parameter}"
            if name == "fold_input.weight":
                value = value.squeeze(-1)
        if name in converted:
            raise ValueError(f"Repeated mapped parameter {name}")
        converted[name] = value
    expected = {name for name in model.state_dict() if not name.startswith("local_")}
    if expected != converted.keys():
        missing, extra = sorted(expected - converted.keys()), sorted(converted.keys() - expected)
        raise ValueError(f"Checkpoint is incompatible with standard PCN: missing {missing}, extra {extra}")
    model.load_state_dict(converted, strict=model.variant == "A")
