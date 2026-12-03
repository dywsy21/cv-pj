"""Provenance and selected-checkpoint loading for the flow runs."""

import hashlib
from pathlib import Path

import torch

from pcn_experiment.data import PCNSplits, find_data_root
from pcn_experiment.geometry import choose_backend
from pcn_experiment.runtime import read_json, sha256_file, source_digest

from .model import Velocity, load_prior
from .protocol import AUDIT_SHA256, PROTOCOL, QINGLEW_CHECKPOINT_SHA256, SPLIT_SHA256, VARIANTS


def training_source():
    digest = hashlib.sha256()
    for name in ("evaluate.py", "model.py", "pairing.py", "protocol.py", "runtime.py", "train.py"):
        digest.update(name.encode())
        digest.update(Path(__file__).with_name(name).read_bytes())
    return digest.hexdigest()


def data_inputs(args):
    root = find_data_root(args.data_root)
    splits = PCNSplits(args.split_file, args.overlap_evidence)
    if splits.sha256 != SPLIT_SHA256 or splits.overlap_evidence_sha256 != AUDIT_SHA256:
        raise ValueError("Expected the pinned PCN manifest and exact-GT overlap audit")
    return root, splits


def inference_configuration(args, device):
    backend = choose_backend(args.knn_backend, device)
    frozen = load_prior(args.weights, device)
    if args.run is None:
        return frozen, None, backend, {
            "variant": "prior", "input_seed": args.seed,
            "precision": PROTOCOL["model_precision"], "selected_step": 0,
            "selected_checkpoint": str(args.weights.resolve()),
            "selected_checkpoint_sha256": QINGLEW_CHECKPOINT_SHA256,
        }
    run = args.run.resolve()
    spec = read_json(run / "run.json")["settings"]
    state = read_json(run / "state.json")
    if (
        spec["protocol"] != PROTOCOL or spec["variant"] not in VARIANTS
        or spec["training_source_sha256"] != training_source()
        or spec["pcn_source_sha256"] != source_digest()
    ):
        raise ValueError(f"The selected run uses a different protocol or training source: {run}")
    if state["step"] != spec["total_steps"] or not state["best_checkpoint"]:
        raise ValueError(f"Finish the declared run before using the selected checkpoint: {run}")
    checkpoint = run / state["best_checkpoint"]
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if payload["settings"] != spec or payload["step"] != state["best_step"]:
        raise ValueError(f"The checkpoint disagrees with validation selection in {run}")
    model = Velocity()
    model.load_state_dict(payload["model"])
    return frozen, model.to(device).eval(), backend, {
        "variant": spec["variant"], "input_seed": spec["seed"], "precision": spec["precision"],
        "selected_step": state["best_step"], "selected_epoch": state["best_epoch"],
        "selected_val_cd_l1_raw": state["best_val_cd_l1_raw"],
        "selected_checkpoint": str(checkpoint), "selected_checkpoint_sha256": sha256_file(checkpoint),
        "training_epochs_completed": spec["epochs"], "training_steps_completed": state["step"],
    }
