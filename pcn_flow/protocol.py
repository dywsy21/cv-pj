"""Fixed settings shared by the PCN flow training and inference entry points."""

import hashlib

import torch

from pcn_experiment.data import COMPLETE_POINTS, PARTIAL_POINTS
from pcn_experiment.train import QINGLEW_CHECKPOINT_SHA256


VARIANTS = ("uniform", "distance", "residual")
SEEDS = (17, 29, 43)
EPOCHS = 10
TRAIN_BATCH = 8
EVAL_BATCH = 16
WORKERS = 6
NFE = 8
NFE_SWEEP = (1, 2, 4, 8, 16)
SIGMA = 0.01
DISTANCE_RADIUS = 0.03
WIDTH = 96
ADAMW = {"lr": 3e-4, "betas": (0.9, 0.999), "eps": 1e-8, "weight_decay": 0.01}
SPLIT_SHA256 = "ead83212d420fcee5fc461603e76bb88131f3faadeb6132e8657cfa04386c9d2"
AUDIT_SHA256 = "dcd26ad58da58a374c870a536d67f9e1e2ecdc97c0b049dfd755a8254cc5369e"
PROTOCOL = {
    "version": 1,
    "frozen_pcn_sha256": QINGLEW_CHECKPOINT_SHA256,
    "official_manifest_sha256": SPLIT_SHA256,
    "duplicate_audit_sha256": AUDIT_SHA256,
    "train_seeds": list(SEEDS),
    "train_epochs": EPOCHS,
    "train_batch_size": TRAIN_BATCH,
    "eval_batch_size": EVAL_BATCH,
    "default_workers": WORKERS,
    "train_objects": 28974,
    "official_validation_objects": 800,
    "strict_validation_objects": 797,
    "official_test_objects": 1200,
    "strict_test_objects": 1189,
    "train_views": list(range(8)),
    "holdout_view": 0,
    "partial_points": PARTIAL_POINTS,
    "complete_points": COMPLETE_POINTS,
    "model_precision": "bfloat16",
    "geometry_and_ode_precision": "float32",
    "velocity_hidden_width": WIDTH,
    "source_sigma": SIGMA,
    "distance_radius": DISTANCE_RADIUS,
    "distance_multiplier": "(.5 + clamp(d/.03,0,1)) normalized to unit per-object RMS",
    "optimizer": {"name": "AdamW", **ADAMW, "betas": list(ADAMW["betas"]), "schedule": "constant"},
    "target_coupling": "canonical XYZ then balanced joint-axis recursive partition of Q and GT",
    "objective": "equal-weight per-point, per-coordinate MSE of velocity; uniform t for flow, t=0 for residual",
    "solver": "fixed-step Euler for flow; independently trained one-pass regression for residual",
    "flow_test_nfe": NFE,
    "flow_validation_sweep": list(NFE_SWEEP),
    "selection": "minimum strict validation per-object CD-L1; exact ties go to the earlier epoch",
}


def evaluation_noise(keys, seed, split, device):
    """A CPU normal draw keyed by the seed, split, and sample, independent of batching."""
    draws = []
    for key in keys:
        identity = f"pcn-flow-v1\0{seed}\0{split}\0{key}".encode()
        digest = hashlib.blake2b(identity, digest_size=8).digest()
        rng = torch.Generator(device="cpu").manual_seed(int.from_bytes(digest, "little"))
        draws.append(torch.randn((COMPLETE_POINTS, 3), generator=rng, dtype=torch.float32))
    return torch.stack(draws).to(device, non_blocking=True)


def noise_multiplier(distance):
    multiplier = 0.5 + (distance / DISTANCE_RADIUS).clamp(0, 1)
    return multiplier / multiplier.square().mean(dim=1, keepdim=True).sqrt()


def source_points(prior, distance, noise, variant):
    if variant == "distance":
        noise = noise * noise_multiplier(distance).unsqueeze(-1)
    return prior + SIGMA * noise
