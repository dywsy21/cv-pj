"""Complete a single PCD or NPY point cloud with a selected PCN refinement model."""

import argparse
import os
import time
from pathlib import Path

import numpy as np
import torch

from pcn_experiment.data import COMPLETE_POINTS, read_cloud, sample_partial
from pcn_experiment.geometry import BACKENDS
from pcn_experiment.runtime import resolved_device, sha256_file, write_json
from pcn_flow.__main__ import nonnegative, positive
from pcn_flow.protocol import QINGLEW_CHECKPOINT_SHA256
from pcn_refine.__main__ import check_selected, nonnegative_float
from pcn_refine.model import predict_points
from pcn_refine.preserve_far import FAR_PRESERVATION, predict_preserving_points
from pcn_refine.runtime import inference_configuration, training_source
from predict_pcn import write_cloud


def main():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    parser = argparse.ArgumentParser(description=__doc__)
    model_source = parser.add_mutually_exclusive_group(required=True)
    model_source.add_argument("--run", type=Path, help="training run containing the checkpoint")
    model_source.add_argument("--variant", choices=("prior",), help="frozen clean PCN")
    model_source.add_argument("--selection-lock", type=Path, help="formal flow checkpoint and solver selection")
    parser.add_argument("--seed", type=nonnegative, help="select a locked seed or set the frozen PCN input seed")
    parser.add_argument("--checkpoint", type=Path, help="explicit checkpoint belonging to --run")
    parser.add_argument("--nfe", type=nonnegative, help="Euler steps for an explicit run")
    parser.add_argument("--gain", type=nonnegative_float, help="velocity gain for an explicit run")
    parser.add_argument("--preserve-far", action="store_true", help="use the fixed far-preserving secondary solver")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--partial", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--knn-backend", choices=BACKENDS, default="auto")
    parser.add_argument("--knn-chunk", type=positive, default=1024)
    args = parser.parse_args()
    lock_metadata = {}
    target = None
    if args.selection_lock:
        if args.seed is None or any(value is not None for value in (args.checkpoint, args.nfe, args.gain)):
            parser.error("--selection-lock requires --seed and sets the checkpoint, NFE and gain")
        from pcn_refine.formal_protocol import below, read_lock

        root, lock, lock_sha = read_lock(args.selection_lock)
        target_id = f"{'secondary' if args.preserve_far else 'flow'}-s{args.seed}"
        target = lock["test_targets"].get(target_id)
        if target is None or target["input_seed"] != args.seed:
            parser.error(f"The lock does not select {target_id}")
        args.run, args.checkpoint = below(root, target["run"]), below(root, target["checkpoint"])
        args.nfe, args.gain = target["nfe"], target["gain"]
        lock_metadata = {"selection_lock_sha256": lock_sha,
                         "configuration_id": target["configuration_id"], "selection_target": target_id}
    else:
        check_selected(parser, args)
    if args.preserve_far and args.run is None:
        parser.error("--preserve-far requires a trained flow")
    gain = 1.0 if args.gain is None else args.gain
    source, output = args.partial.resolve(), args.output.resolve()
    details = output.with_suffix(output.suffix + ".json")
    if output.suffix not in (".pcd", ".npy"):
        parser.error("--output requires a .pcd or .npy extension")
    if source == output or output.exists() or details.exists():
        raise FileExistsError(f"Choose an unused output path: {output}")
    device = resolved_device(args.device)
    frozen, model, backend, settings = inference_configuration(args, device)
    if target is not None and any(
        target[key] != settings[key] for key in ("input_seed", "variant", "precision", "selected_checkpoint_sha256")
    ):
        raise ValueError("The checkpoint does not match the formal selection lock")
    nfe = settings["nfe"] if args.nfe is None else args.nfe
    started = time.perf_counter()
    cloud = read_cloud(source)
    digest = sha256_file(source)
    rng = np.random.default_rng(np.random.SeedSequence([settings["input_seed"], int(digest[:16], 16)]))
    points, valid, indices = sample_partial(cloud, rng)
    partial = torch.from_numpy(points).unsqueeze(0).to(device)
    mask = torch.from_numpy(valid).unsqueeze(0).to(device)
    predict = predict_preserving_points if args.preserve_far else predict_points
    prediction = predict(
        frozen, model, partial, mask, precision=settings["precision"],
        backend=backend, chunk=args.knn_chunk, nfe=nfe, gain=gain,
    )[0].cpu().numpy()
    if prediction.shape != (COMPLETE_POINTS, 3) or not np.isfinite(prediction).all():
        raise ValueError("Expected 16,384 finite predicted XYZ coordinates")
    output.parent.mkdir(parents=True, exist_ok=True)
    write_cloud(output, prediction)
    write_json(details, {
        **settings, **lock_metadata, "frozen_pcn_sha256": QINGLEW_CHECKPOINT_SHA256,
        "source": str(source), "source_sha256": digest, "source_points": len(cloud),
        "sampled_source_indices": indices.tolist(), "valid_sampled_points": int(valid.sum()),
        "prediction_shape": list(prediction.shape), "prediction_sha256": sha256_file(output),
        "device": str(device), "knn_backend": backend, "knn_chunk": args.knn_chunk,
        "nfe": nfe if model is not None else 0,
        "gain": gain, "far_preservation": FAR_PRESERVATION if args.preserve_far else None,
        "inference_source_sha256": training_source(),
        "predict_script_sha256": sha256_file(Path(__file__)),
        "input_to_output_seconds_excluding_model_load": time.perf_counter() - started,
    })
    print(f"Wrote {len(prediction)} predicted XYZ points to {output}")


if __name__ == "__main__":
    main()
