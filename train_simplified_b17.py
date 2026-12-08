"""Train Hyper-PCN from scratch on PCN, then train the single-source E10."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import yaml


ROOT = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", required=True, type=Path, help="PCN directory containing train/ and val/")
    p.add_argument("--output", required=True, type=Path, help="new experiment directory")
    p.add_argument("--hyper-repo", type=Path, default=ROOT / "Hyper-PCN-master")
    p.add_argument("--split-file", type=Path, help="defaults to the upstream PCN.json")
    p.add_argument("--gpus", type=int, default=2, help="number of visible GPUs used in stage one")
    p.add_argument("--batch-size", type=int, default=64, help="global Hyper-PCN batch")
    p.add_argument("--e10-epochs", type=int, default=6)
    p.add_argument("--prepare-only", action="store_true", help="write inputs and print training commands")
    args = p.parse_args()
    if min(args.gpus, args.batch_size, args.e10_epochs) < 1 or args.batch_size % args.gpus:
        p.error("positive counts and a global batch divisible by GPU count are required")
    repo, data, out = (path.resolve() for path in (args.hyper_repo, args.data_root, args.output))
    split = (args.split_file or repo / "data/PCN/PCN.json").resolve()
    cfg = yaml.safe_load((repo / "cfgs/PCN_models/Hyper_PCN.yaml").read_text())
    dataset = yaml.safe_load((repo / "cfgs/dataset_configs/PCN.yaml").read_text())
    categories = json.loads(split.read_text())
    rows = []
    for category in categories:
        cat = category["taxonomy_id"]
        for subset in ("train", "val"):
            for obj in category[subset]:
                base = data / subset
                gt = base / "complete" / cat / (obj + ".pcd")
                scans = [base / "partial" / cat / obj / f"{i:02d}.pcd"
                         for i in range(8 if subset == "train" else 1)]
                for path in [gt, *scans]:
                    if not path.is_file():
                        p.error(f"Missing PCN {subset} file: {path}")
                if subset == "train":
                    rows.append(dict(complete=str(gt), partial=list(map(str, scans))))
    if not rows or not any(c["val"] for c in categories):
        p.error("Empty train or validation split")
    if not args.prepare_only:
        import torch
        if sys.version_info < (3, 11):
            p.error("Use Python 3.11+ for the existing E10 file-hashing runtime")
        if torch.cuda.device_count() < args.gpus:
            p.error(f"Requested {args.gpus} CUDA GPUs, found {torch.cuda.device_count()}")
    out.mkdir(parents=True, exist_ok=False)
    dataset.update(CATEGORY_FILE_PATH=str(split), PARTIAL_POINTS_PATH=str(data / "%s/partial/%s/%s/%02d.pcd"),
                   COMPLETE_POINTS_PATH=str(data / "%s/complete/%s/%s.pcd"))
    (out / "dataset.yaml").write_text(yaml.safe_dump(dataset))
    cfg["total_bs"] = args.batch_size
    for section in cfg["dataset"].values():
        section["_base_"] = str(out / "dataset.yaml")
    cfg["dataset"]["val"]["others"]["subset"] = "val"
    config = Path("configs/Hyper_PCN.yaml")
    (out / config.parent).mkdir()
    (out / config).write_text(yaml.safe_dump(cfg))
    (out / "train.json").write_text(json.dumps(rows))
    first = [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={args.gpus}",
             str(repo / "main.py"), "--launcher", "pytorch", "--sync_bn", "--config", str(config),
             "--exp_name", "backbone", "--val_freq", "10", "--val_interval", "50"]
    best = out / "experiments/Hyper_PCN/configs/backbone/ckpt-best.pth"
    second = [sys.executable, str(ROOT / "simple_completion.py"), "train", "--device", "cuda",
              "--hyper-spec", "hyper-spec.json", "--manifest", "train.json",
              "--epochs", str(args.e10_epochs), "--output", "hyper-e10.pt"]
    if args.prepare_only:
        print("Working directory:", out, "\nStage 1:", first, "\nExpected checkpoint:", best, "\nStage 2:", second)
        return
    # The upstream launcher creates these directories independently on each rank.
    best.parent.mkdir(parents=True)
    (best.parent.parent / "TFBoard" / "backbone").mkdir(parents=True)
    subprocess.run(first, cwd=out, check=True, env={"OMP_NUM_THREADS": "8", **os.environ})
    with best.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    (out / "hyper-spec.json").write_text(json.dumps(dict(backbone="upstream-hyper-pcn", repo=str(repo),
        checkpoint=str(best), checkpoint_sha256=digest.hexdigest()), indent=2))
    subprocess.run(second, cwd=out, check=True)


if __name__ == "__main__":
    main()
