"""Score a released Flow/Folding run on the official PCN split."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
SPLIT_COUNTS = {"val": 800, "test": 1200}


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checked_file(path, expected):
    if sha256(path) != expected:
        raise ValueError(f"SHA-256 mismatch for {path}")
    return str(path)


def prepare(args, profile, bundle, prepared, env):
    manifest = prepared / args.split / "manifest.json"
    if not manifest.is_file():
        if args.data is None:
            raise ValueError("Supply --data to prepare the official PCN split")
        source = args.data.resolve()
        checked_file(source / "PCN.json", profile["split_sha256"])
        checked_file(source / "PCN-train-exclusions.json", profile["overlap_sha256"])
        script = "prepare_full_pcn.py" if profile["layout"] == "full" else "prepare_pcn.py"
        options = ["--gt", "--views", "0"] if profile["layout"] == "full" else ["--train-per-category", "640"]
        prepared.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".pcn-prepare-", dir=prepared) as staging:
            subprocess.run(
                [sys.executable, script, "--dataset", str(source), "--output", staging,
                 "--splits", args.split, "--workers", str(args.workers), *options],
                cwd=bundle, env=env, check=True,
            )
            try:
                (Path(staging) / args.split).rename(manifest.parent)
            except OSError:
                if not manifest.is_file():
                    raise
    contents = json.loads(manifest.read_bytes())
    tokens = {row["token"] for row in contents["records"]}
    if (contents["source_split_sha256"] != profile["split_sha256"]
            or contents["split"] != args.split or len(tokens) != SPLIT_COUNTS[args.split]
            or len(tokens) != len(contents["records"]) or not all(token.endswith("/00") for token in tokens)):
        raise ValueError(f"Prepared split does not match {args.split} view 00")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--data", type=Path, help="Directory with PCN/, PCN.json and PCN-train-exclusions.json")
    parser.add_argument("--prepared", type=Path, help="Reuse or create the packed PCN data here")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=tuple(SPLIT_COUNTS), default="test")
    parser.add_argument("--roles", nargs="+", choices=("coarse", "gt-pretrained", "adapted"))
    parser.add_argument("--steps", type=int, help="Override the Heun step count for an ablation")
    parser.add_argument("--seed", type=int, help="Override the prediction seed")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    output = args.output.resolve()
    bundle = args.bundle.resolve()
    profile = json.loads(args.profile.read_bytes())
    if profile["layout"] not in {"pilot", "full"}:
        parser.error("Unknown published model profile")
    if output.exists():
        parser.error(f"Use a new score output directory: {output}")
    settings = profile["evaluation"]
    steps = settings["heun_steps"] if args.steps is None else args.steps
    seed = settings["seed"] if args.seed is None else args.seed
    if steps < 1 or args.workers < 1:
        parser.error("--steps and --workers must be positive")
    prepared = (args.prepared or output.parent / f"pcn-{profile['layout']}-prepared").resolve()
    weights = profile["weights"]
    coarse = checked_file(bundle / weights["coarse"]["path"], weights["coarse"]["sha256"])
    refiners = []
    for role in args.roles or list(weights):
        if role != "coarse":
            record = weights[role]
            refiners.extend(["--refine", role, checked_file(bundle / record["path"], record["sha256"])])
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(part for part in (str(ROOT), env.get("PYTHONPATH")) if part)
    for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
        env.setdefault(variable, "1")
    manifest = prepare(args, profile, bundle, prepared, env)
    size = str(settings["batch_size"])
    if profile["layout"] == "full":
        command = ["source/evaluate_full_pcn.py", "score", "--manifest", str(manifest),
                   "--steps", str(steps), "--seed", str(seed), "--batch-size", size]
    else:
        command = ["run_pcn_benchmark.py", "score", "--data", str(prepared), "--split", args.split,
                   "--heun-steps", str(steps), "--eval-seed", str(seed), "--eval-batch-size", size]
    subprocess.run(
        [sys.executable, *command, "--output", str(output), "--flow", coarse, *refiners],
        cwd=bundle, env=env, check=True,
    )


if __name__ == "__main__":
    main()
