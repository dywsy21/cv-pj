"""Single frozen Hyper-PCN with optional four-step spatial flow refinement."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from pcn_experiment.data import read_cloud, sample_partial
from pcn_experiment.geometry import choose_backend
from pcn_experiment.runtime import resolved_device, sha256_file
from predict_pcn import write_cloud
from hyper_e10 import HyperE10, training_loss

FORMAT = "hyper-e10-v1"


def scan_inputs(backbone, path, device, need_features, layout=(256, 96)):
    raw = read_cloud(path)
    digest = sha256_file(path)
    with torch.no_grad():
        packet = backbone((raw,), (f"deployment/{digest}",))
    def tensor(key, shape):
        value = torch.as_tensor(packet[key], device=device).detach()
        if value.shape != shape or not torch.isfinite(value).all():
            raise ValueError(f"Invalid Hyper-PCN {key}: expected finite {shape}")
        return value

    q = tensor("q", (1, 16384, 3))
    if q.dtype != torch.float32:
        raise ValueError("Hyper-PCN q must be float32")
    if not need_features:
        return (q,)
    count, width = layout
    owner = tensor("point2patch", (1, 16384))
    if owner.is_floating_point() or owner.dtype == torch.bool or owner.min() < 0 or owner.max() >= count:
        raise ValueError("Invalid native Hyper-PCN point-to-token indices")
    native = (tensor("xyz", (1, count, 3)).float(), tensor("feat", (1, count, width)).float(),
              tensor("global_feat", (1, width)).float(), owner.long())
    rng = np.random.default_rng(np.random.SeedSequence([17, int(digest[:16], 16)]))
    points, mask, _ = sample_partial(raw, rng)
    return q, torch.as_tensor(points[None], device=device), torch.as_tensor(mask[None], device=device), native


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    predict = commands.add_parser("predict")
    predict.add_argument("--partial", required=True, type=Path)
    predict.add_argument("--e10", type=Path, help="trained single-source checkpoint")
    train = commands.add_parser("train")
    train.add_argument("--manifest", required=True, type=Path, help="JSON list of partial/complete path pairs")
    train.add_argument("--epochs", type=int, default=1)
    for cmd in (predict, train):
        cmd.add_argument("--hyper-spec", type=Path, required=True)
        cmd.add_argument("--device", default="auto")
        cmd.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose an unused output path")
    if args.action == "predict" and args.output.suffix not in (".npy", ".pcd"):
        parser.error("Output must be .npy or .pcd")
    if args.action == "train" and args.epochs < 1:
        parser.error("--epochs must be positive")
    spec = json.loads(args.hyper_spec.read_text())
    if spec.get("backbone") == "upstream-hyper-pcn":
        from hyper_pcn_backbone import create
        layout = (2048, 128)
    else:
        from frontier_hyper_native_factory import create
        layout = (256, 96)
    device = resolved_device(args.device)
    spec_id = sha256_file(args.hyper_spec)
    backbone = create(spec, device)
    backend = choose_backend("auto", device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.action == "predict":
        with torch.inference_mode():
            inputs = scan_inputs(backbone, args.partial, device, bool(args.e10), layout)
            result = inputs[0]
            if args.e10:
                ckpt = torch.load(args.e10, map_location="cpu", weights_only=True)
                if ckpt.get("format") != FORMAT or ckpt.get("hyper_spec_sha256") != spec_id:
                    raise ValueError("Checkpoint must match the Hyper-E10 architecture and Hyper spec")
                model = HyperE10(layout[1]).to(device).eval()
                model.load_state_dict(ckpt["model"])
                result = model.complete(*inputs, backend)
            if not torch.isfinite(result).all():
                raise ValueError("Non-finite completion")
            write_cloud(args.output, result[0].cpu().numpy())
        return
    rows = json.loads(args.manifest.read_text())
    if not rows:
        parser.error("Training manifest is empty")
    torch.manual_seed(17)
    model = HyperE10(layout[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    rng = torch.Generator(device=device).manual_seed(17)
    for epoch in range(args.epochs):
        for index in torch.randperm(len(rows)).tolist():
            row = rows[index]
            root = args.manifest.parent
            partial = row["partial"]
            if isinstance(partial, list):
                partial = partial[torch.randint(len(partial), ()).item()]
            inputs = scan_inputs(backbone, root / partial, device, True, layout)
            gt = torch.as_tensor(read_cloud(root / row["complete"])[None], device=device)
            opt.zero_grad(set_to_none=True)
            loss = training_loss(model, *inputs, gt, backend, rng)
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
        print(f"Epoch {epoch+1}: last loss {loss.item():.6f}", flush=True)
    torch.save({"format": FORMAT, "hyper_spec_sha256": spec_id, "model": model.state_dict()}, args.output)


if __name__ == "__main__":
    main()
