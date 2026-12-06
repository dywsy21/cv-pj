"""Run a validation-selected PCN checkpoint on one partial point cloud."""

import argparse
import os
from pathlib import Path

import numpy as np
import torch

from pcn_experiment.data import COMPLETE_POINTS, read_cloud, sample_partial
from pcn_experiment.runtime import (
    autocast_context,
    resolved_device,
    selected_checkpoint,
    sha256_file,
    write_json,
)


def write_cloud(path, prediction):
    pending = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with pending.open("wb") as stream:
            if path.suffix == ".npy":
                np.save(stream, prediction, allow_pickle=False)
            else:
                count = len(prediction)
                header = (
                    "VERSION 0.7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\n"
                    f"WIDTH {count}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS {count}\nDATA binary\n"
                )
                stream.write(header.encode("ascii"))
                stream.write(prediction.astype("<f4", copy=False).tobytes(order="C"))
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


@torch.no_grad()
def predict(args):
    source, output = args.partial.resolve(), args.output.resolve()
    details = output.with_suffix(output.suffix + ".json")
    if output.suffix not in (".pcd", ".npy"):
        raise ValueError("Prediction output must have a .pcd or .npy extension")
    if output == source or output.exists() or details.exists():
        raise FileExistsError(f"Choose a new output path for {output}")

    device = resolved_device(args.device)
    model, spec, state, checkpoint = selected_checkpoint(args.run, device)
    source_digest = sha256_file(source)
    sampled = read_cloud(source)
    seed = spec["seed"] if args.seed is None else args.seed
    rng = np.random.default_rng(np.random.SeedSequence([seed, int(source_digest[:16], 16)]))
    points, valid, source_index = sample_partial(sampled, rng)
    partial = torch.from_numpy(points).unsqueeze(0).to(device)
    mask = torch.from_numpy(valid).unsqueeze(0).to(device)
    with autocast_context(device, spec["mixed_precision"]):
        _, fine = model(partial, mask)
    prediction = fine[0].float().cpu().numpy()
    if prediction.shape != (COMPLETE_POINTS, 3) or not np.isfinite(prediction).all():
        raise ValueError(f"Prediction must contain {COMPLETE_POINTS} finite XYZ points")

    output.parent.mkdir(parents=True, exist_ok=True)
    write_cloud(output, prediction)
    write_json(details, {
        "variant": spec["variant"],
        "selected_checkpoint": str(checkpoint),
        "checkpoint_sha256": sha256_file(checkpoint),
        "validation_selected_step": state["best_step"],
        "source": str(source),
        "source_sha256": source_digest,
        "source_points": len(sampled),
        "sampling_seed": seed,
        "sampling_stream": "NumPy SeedSequence of sampling_seed and first 64 bits of source_sha256",
        "sampled_source_indices": source_index.tolist(),
        "valid_sampled_points": int(valid.sum()),
        "valid_slots": "the first valid_sampled_points entries in sampled_source_indices",
        "coordinates": "input coordinate frame without additional centering or scaling",
        "prediction_shape": list(prediction.shape),
        "prediction_sha256": sha256_file(output),
        "device": str(device),
        "precision": spec["mixed_precision"],
    })
    print(f"Wrote {len(prediction)} predicted XYZ points to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="directory of the validation-selected PCN run")
    parser.add_argument("--partial", type=Path, required=True, help="a .pcd or .npy partial point cloud")
    parser.add_argument("--output", type=Path, required=True, help="new .pcd or .npy file for the predicted XYZ cloud")
    parser.add_argument("--device", default="auto", help="auto, cpu or cuda")
    parser.add_argument("--seed", type=int, help="sampling seed; defaults to the training run seed")
    args = parser.parse_args()
    if args.seed is not None and args.seed < 0:
        parser.error("--seed must be nonnegative")
    predict(args)


if __name__ == "__main__":
    main()
