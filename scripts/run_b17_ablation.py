"""Generate all five B17 ablation predictions on the installed evaluation runtime."""

import argparse
import json
import os
from pathlib import Path
import subprocess


DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "reproduction/short_b/native-command-s17.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--raw", type=Path, help="One raw PCN PCD")
    inputs.add_argument("--inputs", type=Path, help="Anonymous input roster used by the native worker")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--gpu", help="Override the CUDA device selector for this run")
    args = parser.parse_args()

    config = json.loads(args.config.read_bytes())
    interpreter, worker, profile = (Path(config[key]) for key in ("python", "worker", "profile"))
    missing = [str(path) for path in (interpreter, worker, profile) if not path.is_file()]
    if missing:
        parser.error(f"Install the frozen B17 evaluation runtime first. Missing: {', '.join(missing)}")

    env = {**os.environ, **config["environment"]}
    if args.gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = args.gpu
    flag, source = ("--raw", args.raw) if args.raw is not None else ("--inputs", args.inputs)
    subprocess.run(
        [str(interpreter), str(worker), "--profile", str(profile), "--target", "all",
         flag, str(source.resolve(strict=True)), "--output", str(args.output.resolve())],
        env=env, check=True,
    )


if __name__ == "__main__":
    main()
