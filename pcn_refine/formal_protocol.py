"""Identities shared by selection and locked evaluation."""

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re

from pcn_experiment.runtime import sha256_file


SEEDS = (17, 29, 43)
PRECISION = "bfloat16"
SPLIT_SHA256 = "ead83212d420fcee5fc461603e76bb88131f3faadeb6132e8657cfa04386c9d2"
AUDIT_SHA256 = "dcd26ad58da58a374c870a536d67f9e1e2ecdc97c0b049dfd755a8254cc5369e"
WEIGHTS_SHA256 = "1ca77c1f9326d1445fbbadac5232f7a4c23513d2ea4e49bd7cde3f3cba32351a"
PREREGISTRATION_SHA256 = "c2bc19fccdeb00acc484f94ed179301a24d1c3cc4ba0070af25a502ea1b30fb7"
REGISTRATION_SHA256 = "dd3ed6cbf2aba9a0b04e0dcdf7d667c97b3154e49e31d60d9d75f9dcb9e9c126"
SECONDARY_REGISTRATION_SHA256 = "37d294c949dc8578ce99130896767b41031edc3e9f5773d628ab9c094f08ad26"
ABLATION_REGISTRATION_SHA256 = "7745aaf60110977374bce9853a44ef4d8ee7d5d136e8b89227af52be3224694c"
ABLATION_ID = "velocity-only-nfe4-gain1"
COUNTS = {"val": (800, 797), "test": (1200, 1189)}
TRAIN_OBJECTS = 28_974
STRICT_TARGET = {"cd_l1_x1000": 10.47966, "f_at_0_01_percent": 65.74387}
LOCK_SCHEMA = 3
EVALUATION_SCHEMA = 1
LOCK_PATH = Path("provenance/selection-lock.json")
IDENTITY_FIELDS = (
    "mode", "configuration_id", "variant", "input_seed", "input_view",
    "nfe", "gain", "precision", "knn_backend", "knn_chunk", "batch_size",
    "selected_step", "selected_checkpoint_sha256",
)


def utc_now():
    return datetime.now(timezone.utc)


def utc_time(value):
    date = datetime.fromisoformat(value)
    if date.utcoffset() != timezone.utc.utcoffset(date):
        raise ValueError(f"Expected a UTC timestamp, got {value}")
    return date


def recipe_id(value):
    if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,95}", value) is None:
        raise ValueError(f"Invalid configuration ID {value!r}")
    return value


def below(root, relative):
    relative = Path(relative)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Expected a path relative to {root}: {relative}")
    root = root.resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"{relative} resolves outside {root}")
    return path


def evaluator_files():
    root = Path(__file__).resolve().parents[1]
    return {
        path.relative_to(root).as_posix(): sha256_file(path)
        for package in ("pcn_experiment", "pcn_flow", "pcn_refine")
        for path in sorted((root / package).glob("*.py"))
    }


def evaluator_source():
    """Identify Python code that can affect the prior, solver, scores or data."""
    digest = hashlib.sha256()
    for name, sha in evaluator_files().items():
        digest.update(name.encode())
        digest.update(b"\0")
        digest.update(bytes.fromhex(sha))
    return digest.hexdigest()


def snapshot_manifest():
    root = Path(__file__).resolve().parents[1]
    manifest = root / "SHA256SUMS"
    if manifest.is_file():
        digest = sha256_file(manifest)
        if root.parent.name == "source" and root.name != digest:
            raise ValueError("The staged evaluation manifest differs from its snapshot directory")
        return digest
    return None


def read_lock(path):
    path = path.resolve()
    root = path.parents[1]
    if path != root / LOCK_PATH:
        raise ValueError(f"Expected the round lock at {root / LOCK_PATH}")
    payload = path.read_bytes()
    lock = json.loads(payload)
    if (
        lock["schema"] != LOCK_SCHEMA
        or lock["paired_seeds"] != list(SEEDS)
        or lock["preregistration"]["sha256"] != PREREGISTRATION_SHA256
        or lock["candidate_registration"]["sha256"] != REGISTRATION_SHA256
        or lock["far_secondary"]["registration"]["sha256"] != SECONDARY_REGISTRATION_SHA256
        or lock["velocity_ablation"]["registration"]["sha256"] != ABLATION_REGISTRATION_SHA256
        or lock["frozen_pcn_sha256"] != WEIGHTS_SHA256
        or lock["split_sha256"] != SPLIT_SHA256
        or lock["overlap_evidence_sha256"] != AUDIT_SHA256
        or utc_time(lock["locked_utc"]) > utc_now()
    ):
        raise ValueError("Selection lock does not identify this PCN protocol")
    expected = {f"{mode}-s{seed}" for mode in locked_modes(lock) for seed in SEEDS}
    if set(lock["test_targets"]) != expected:
        raise ValueError("Selection lock does not enumerate the required paired evaluations")
    return root, lock, hashlib.sha256(payload).hexdigest()


def locked_modes(lock):
    modes = ("prior", "flow", "ablation")
    return (*modes, "secondary") if lock["far_secondary"]["admitted"] else modes
