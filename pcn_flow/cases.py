"""Save same-batch point arrays for matched qualitative examples."""

from collections import defaultdict

import numpy as np
import torch
from torch.utils.data import default_collate

from pcn_experiment.data import COMPLETE_POINTS, PCNDataset
from pcn_experiment.runtime import environment, sha256_file, write_json

from .model import function_evaluations, predict_points
from .protocol import NFE, PROTOCOL
from .runtime import inference_configuration, training_source


def run_cases(args, root, splits, device):
    output = args.output.resolve()
    if (output / "cases.json").exists():
        raise FileExistsError(f"A completed case export already exists in {output}")
    frozen, model, backend, settings = inference_configuration(args, device)
    if args.split == "test" and model is not None and settings["training_epochs_completed"] != PROTOCOL["train_epochs"]:
        raise ValueError("Test cases require a completed formal training run")
    seed, variant = settings["input_seed"], settings["variant"]
    dataset = PCNDataset(root, splits, args.split, seed, fixed_view=True)
    indices = {record.key: index for index, record in enumerate(dataset.records)}
    keys = sorted(set(args.key))
    if not set(keys) <= indices.keys():
        raise ValueError(f"Unknown {args.split} object keys: {sorted(set(keys) - indices.keys())}")
    starts = defaultdict(list)
    for key in keys:
        index = indices[key]
        starts[index // args.batch_size * args.batch_size].append(key)
    output.mkdir(parents=True, exist_ok=True)
    files = []
    for start, group in starts.items():
        batch = default_collate([dataset[index] for index in range(start, min(start + args.batch_size, len(dataset)))])
        partial = batch["partial"].to(device)
        valid = batch["valid_mask"].to(device)
        prediction = predict_points(
            frozen, model, partial, valid, keys=batch["key"], seed=seed, split=args.split, variant=variant,
            precision=settings["precision"], backend=backend, chunk=args.knn_chunk, nfe=NFE,
        ).cpu().numpy()
        if prediction.shape != (len(partial), COMPLETE_POINTS, 3) or not np.isfinite(prediction).all():
            raise ValueError("Invalid case prediction")
        for key in group:
            index = indices[key] - start
            path = output / f"{key.replace('/', '_')}.npz"
            partial_np = batch["partial"][index][batch["valid_mask"][index]].numpy()
            pending = path.with_suffix(".npz.tmp")
            with pending.open("wb") as stream:
                np.savez_compressed(stream, input=partial_np, prediction=prediction[index], gt=batch["gt"][index].numpy())
            pending.replace(path)
            files.append({
                "object_key": key, "file": path.name, "sha256": sha256_file(path),
                "strict_eligible": key not in splits.overlap_keys[args.split], "batch_object_keys": batch["key"],
            })
    write_json(output / "cases.json", {
        **settings, "split": args.split, "input_view": 0, "training_source_sha256": training_source(),
        "knn_backend": backend, "environment": environment(device), "batch_size": args.batch_size,
        "nfe": function_evaluations(variant, NFE), "cases": files,
    })
    print(f"Wrote {len(files)} matched case arrays to {output}")
