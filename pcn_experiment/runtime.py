"""Shared file and device handling for the experiment commands."""

import hashlib
import json
import os
import platform
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .model import PCN


def resolved_device(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    if device.type not in ("cpu", "cuda"):
        raise ValueError(f"Choose a CPU or CUDA device, got {device}")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but PyTorch cannot access a CUDA device")
    return device


def environment(device):
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "cuda_build": torch.version.cuda,
        "device_type": device.type,
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.machine(),
    }


def read_json(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def write_json(path, value):
    path = Path(path)
    pending = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with pending.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    pending.replace(path)


def atomic_checkpoint(path, value):
    pending = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    torch.save(value, pending)
    pending.replace(path)


def sha256_file(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source_digest():
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def initialization_digests(model):
    shared, local = hashlib.sha256(), hashlib.sha256()
    for name, tensor in model.state_dict().items():
        digest = local if name.startswith("local_") else shared
        digest.update(name.encode())
        digest.update(tensor.contiguous().numpy().tobytes())
    return shared.hexdigest(), local.hexdigest() if model.variant != "A" else None


def make_loader(dataset, batch_size, workers, device, sampler=None):
    generator = torch.Generator().manual_seed(0)
    return DataLoader(
        dataset, batch_size=batch_size, sampler=sampler, num_workers=workers,
        pin_memory=device.type == "cuda", persistent_workers=workers > 0, generator=generator,
        multiprocessing_context="spawn" if device.type == "cuda" and workers > 0 else None,
    )


def point_tensors(batch, device):
    return tuple(batch[name].to(device, non_blocking=True) for name in ("partial", "valid_mask", "gt"))


def selected_checkpoint(run_dir, device):
    run_dir = Path(run_dir).resolve()
    spec = read_json(run_dir / "run.json")["settings"]
    state = read_json(run_dir / "state.json")
    chosen = state["best_checkpoint"]
    if chosen is None:
        raise ValueError(f"No validation-selected checkpoint in {run_dir}")
    path = run_dir / chosen
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if (
        payload["settings"] != spec
        or payload["step"] != state["best_step"]
        or payload["val_cd_l1_raw"] != state["best_val_cd_l1_raw"]
    ):
        raise ValueError(f"Checkpoint and validation selection metadata disagree in {run_dir}")
    model = PCN(spec["variant"])
    model.load_state_dict(payload["model"])
    return model.to(device).eval(), spec, state, path


def autocast_context(device, precision):
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=precision == "bfloat16")
