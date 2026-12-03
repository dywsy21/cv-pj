"""Complete one PCN PCD with the fixed seed-17 registration-label student B."""

import argparse
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from pcn_frontier.adapter import atomic_json, read_json
from pcn_frontier.locked_bridge import worker_profile
from pcn_frontier.research_release import read_lock


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round-root", type=Path, required=True)
    parser.add_argument("raw", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--gpu", help="Override the standard CUDA UUID for this single-file request")
    args = parser.parse_args()
    root = args.round_root.resolve(strict=True)
    raw = args.raw.resolve(strict=True)
    output = args.output.resolve()
    if not raw.is_file() or raw.suffix.lower() != ".pcd" or output.exists() or output.is_relative_to(root):
        parser.error("Supply a PCN .pcd and a new output directory outside the benchmark workspace")
    lock, _ = read_lock(root)
    dataset = Path(lock["dataset"]["root"])
    if raw.is_relative_to(dataset / "test"):
        parser.error("The formal dataset is managed by the registered benchmark dispatcher")
    argv, environment = worker_profile(Path(lock["worker_spec"]["path"]), lock, lock["worker_files"])
    if args.gpu:
        environment["CUDA_VISIBLE_DEVICES"] = args.gpu
    profile = read_json(Path(lock["native_profile"]["path"]))
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="pcn-short-warp-single-") as temp:
        scope = Path(temp)
        profile["cache_root"] = str(scope / "content-cache")
        demonstration = scope / "profile.json"
        atomic_json(demonstration, profile, exclusive=True)
        environment.update({"TMPDIR": str(scope), "XDG_CACHE_HOME": str(scope / "xdg")})
        subprocess.run([*argv[:-4], "--profile", str(demonstration), "--target", "B", "--raw", str(raw),
                        "--output", str(output)], cwd=scope, env=environment, check=True)


if __name__ == "__main__":
    main()
