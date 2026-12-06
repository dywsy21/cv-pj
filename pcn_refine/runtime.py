"""Reproducible run and checkpoint handling for conditioned refinement."""

import hashlib
from pathlib import Path

import torch

from pcn_experiment.geometry import choose_backend
from pcn_experiment.runtime import read_json, sha256_file, source_digest
from pcn_flow.model import load_prior
from pcn_flow.protocol import QINGLEW_CHECKPOINT_SHA256

from .model import DEFAULT_NFE, VelocityField
from .objective import VARIANTS


MODEL_VERSION = 1


def training_source():
    digest = hashlib.sha256()
    for name in ("measured_surface.py", "model.py", "objective.py", "runtime.py", "train.py"):
        digest.update(name.encode())
        digest.update(Path(__file__).with_name(name).read_bytes())
    return digest.hexdigest()


def inference_configuration(args, device):
    backend = choose_backend(args.knn_backend, device)
    frozen = load_prior(args.weights, device)
    if args.run is None:
        return frozen, None, backend, {
            "variant": "prior", "input_seed": args.seed, "precision": "bfloat16", "nfe": 0,
            "selected_step": 0, "selected_checkpoint": str(args.weights.resolve()),
            "selected_checkpoint_sha256": QINGLEW_CHECKPOINT_SHA256,
        }
    run = args.run.resolve()
    spec = read_json(run / "run.json")["settings"]
    state = read_json(run / "state.json")
    if spec["model_version"] != MODEL_VERSION or spec["variant"] not in VARIANTS:
        raise ValueError(f"The selected run has an incompatible model schema: {run}")
    if spec["pcn_source_sha256"] != source_digest():
        raise ValueError(f"The selected run used a different shared PCN source: {run}")
    requested = getattr(args, "checkpoint", None)
    if requested is None:
        if not state["best_checkpoint"]:
            raise ValueError(f"No validation-selected checkpoint in {run}")
        checkpoint = run / state["best_checkpoint"]
    else:
        checkpoint = Path(requested)
        if not checkpoint.is_absolute() and not checkpoint.is_file():
            checkpoint = run / checkpoint
    checkpoint = checkpoint.resolve()
    if checkpoint.parent != (run / "checkpoints").resolve():
        raise ValueError(f"Select a checkpoint inside {run / 'checkpoints'}")
    digest = sha256_file(checkpoint)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    step = payload["step"]
    if payload["settings"] != spec or not 0 < step <= state["step"]:
        raise ValueError(f"Checkpoint does not belong to the committed run: {checkpoint}")
    chosen = checkpoint == run / (state.get("best_checkpoint") or "")
    if chosen and (state["best_step"] != step or state["best_checkpoint_sha256"] != digest):
        raise ValueError(f"Checkpoint disagrees with the validation selection: {checkpoint}")
    model = VelocityField(spec["max_speed"], guided=spec["variant"] == "guided")
    model.load_state_dict(payload["model"])
    selection = payload.get("validation") or {}
    steps_per_epoch = spec["steps_per_epoch"]
    return frozen, model.to(device).eval(), backend, {
        "variant": spec["variant"], "input_seed": spec["seed"], "precision": spec["precision"],
        "nfe": spec.get("nfe", DEFAULT_NFE), "regime": spec["regime"],
        "selected_step": step, "selected_epoch": (step - 1) // steps_per_epoch + 1,
        "selected_val_cd_l1_raw": selection.get("strict_fine_cd_l1_raw"),
        "selected_val_f_at_0_01": selection.get("strict_f_at_0_01"),
        "selected_checkpoint": str(checkpoint), "selected_checkpoint_sha256": digest,
        "training_settings": spec, "training_steps_completed": state["step"],
        "training_epochs_completed": state["step"] // steps_per_epoch,
        "training_objects_presented": state["train_objects_presented"],
        "training_unique_objects_seen": state["training_unique_objects_seen"],
        "checkpoint_training_unique_objects_seen": payload["training_unique_objects_seen"],
        "training_source_sha256": spec["training_source_sha256"],
    }
