"""Single PCN + one lightweight geometry-conditioned flow (two Euler steps).

This preset reuses pcn_refine checkpoints and training, not B17 weights.
Run a subcommand with --help for the underlying data/checkpoint arguments.
"""

import argparse
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent


def build_command(action, arguments):
    """Set inexpensive defaults while allowing explicit solver overrides."""
    if action == "predict":
        return [sys.executable, str(ROOT / "predict_refine.py"),
                "--nfe", "2", *arguments]
    defaults = {
        "train": ["--variant", "hybrid", "--nfe", "2", "--rollout-steps", "2"],
        "evaluate": ["--nfe", "2"],
        "smoke": ["--variant", "hybrid", "--nfe", "2"],
    }
    return [sys.executable, "-m", "pcn_refine", action, *defaults[action], *arguments]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "predict", "evaluate", "smoke"))
    parser.add_argument("arguments", nargs=argparse.REMAINDER,
                        help="arguments forwarded to the existing refinement pipeline")
    args = parser.parse_args()
    # Preserve relative input paths while making repository modules importable.
    import os
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(ROOT), env.get("PYTHONPATH"))))
    raise SystemExit(subprocess.call(build_command(args.action, args.arguments), env=env))


if __name__ == "__main__":
    main()
