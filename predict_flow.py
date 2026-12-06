"""Complete a PCD or NPY file with a validation-selected PCN flow model."""

import argparse
import os
import time
from pathlib import Path

import numpy as np
import torch

from pcn_experiment.data import COMPLETE_POINTS, read_cloud, sample_partial
from pcn_experiment.geometry import BACKENDS
from pcn_experiment.runtime import resolved_device, sha256_file, write_json
from pcn_flow.__main__ import positive, selected_arguments
from pcn_flow.model import function_evaluations, predict_points
from pcn_flow.protocol import NFE, NFE_SWEEP, QINGLEW_CHECKPOINT_SHA256
from pcn_flow.runtime import inference_configuration, training_source
from predict_pcn import write_cloud


def main():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    parser = argparse.ArgumentParser(description=__doc__)
    selected_arguments(parser)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--partial", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--knn-backend", choices=BACKENDS, default="auto")
    parser.add_argument("--knn-chunk", type=positive, default=1024)
    parser.add_argument("--nfe", choices=NFE_SWEEP, type=int, default=NFE)
    args = parser.parse_args()
    if (args.run is None) != (args.seed is not None):
        parser.error("--seed is required with --variant prior and read from --run for trained checkpoints")
    source, output = args.partial.resolve(), args.output.resolve()
    details = output.with_suffix(output.suffix + ".json")
    if output.suffix not in (".pcd", ".npy"):
        parser.error("prediction output requires a .pcd or .npy extension")
    if output == source or output.exists() or details.exists():
        raise FileExistsError(f"Choose an unused output path: {output}")
    device = resolved_device(args.device)
    frozen, head, backend, settings = inference_configuration(args, device)
    started = time.perf_counter()
    cloud = read_cloud(source)
    digest = sha256_file(source)
    seed = settings["input_seed"]
    rng = np.random.default_rng(np.random.SeedSequence([seed, int(digest[:16], 16)]))
    points, valid, indices = sample_partial(cloud, rng)
    partial = torch.from_numpy(points).unsqueeze(0).to(device)
    mask = torch.from_numpy(valid).unsqueeze(0).to(device)
    fine = predict_points(
        frozen, head, partial, mask, keys=[digest], seed=seed, split="file", variant=settings["variant"],
        precision=settings["precision"], backend=backend, chunk=args.knn_chunk, nfe=args.nfe,
    )[0].cpu().numpy()
    if fine.shape != (COMPLETE_POINTS, 3) or not np.isfinite(fine).all():
        raise ValueError("Expected 16,384 finite predicted XYZ coordinates")
    output.parent.mkdir(parents=True, exist_ok=True)
    write_cloud(output, fine)
    write_json(details, {
        **settings, "frozen_pcn_sha256": QINGLEW_CHECKPOINT_SHA256, "training_source_sha256": training_source(),
        "source": str(source), "source_sha256": digest, "source_points": len(cloud),
        "sampled_source_indices": indices.tolist(), "valid_sampled_points": int(valid.sum()),
        "noise_key": digest, "noise_split": "file", "prediction_shape": list(fine.shape),
        "prediction_sha256": sha256_file(output), "device": str(device), "knn_backend": backend,
        "nfe": function_evaluations(settings["variant"], args.nfe),
        "input_to_output_seconds_excluding_model_load": time.perf_counter() - started,
    })
    print(f"Wrote {len(fine)} predicted XYZ points to {output}")


if __name__ == "__main__":
    main()
