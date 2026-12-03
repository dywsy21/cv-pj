"""Train and validate a bounded conditioned PCN Flow Matching correction."""

import argparse
import json
import math
import os
from pathlib import Path

from pcn_experiment.runtime import resolved_device
from pcn_flow.__main__ import input_arguments, nonnegative, positive
from pcn_flow.runtime import data_inputs

from .model import DEFAULT_MAX_SPEED, DEFAULT_NFE
from .objective import DEFAULTS, VARIANTS
from .runtime import MODEL_VERSION, training_source


def nonnegative_float(value):
    real = float(value)
    if not math.isfinite(real) or real < 0:
        raise argparse.ArgumentTypeError("expected a finite nonnegative number")
    return real


def positive_float(value):
    real = nonnegative_float(value)
    if real == 0:
        raise argparse.ArgumentTypeError("expected a positive number")
    return real


def fraction(value):
    real = nonnegative_float(value)
    if real > 1:
        raise argparse.ArgumentTypeError("expected a value in [0, 1]")
    return real


def selected_arguments(parser):
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--run", type=Path, help="trained run with a validation-selected checkpoint")
    source.add_argument("--variant", choices=("prior",), help="evaluate the frozen clean PCN")
    parser.add_argument("--seed", type=nonnegative, help="required for the frozen clean PCN")
    parser.add_argument("--checkpoint", type=Path, help="explicit checkpoint belonging to --run")
    parser.add_argument("--nfe", type=nonnegative, help="override the trained solver step count")
    parser.add_argument("--gain", type=nonnegative_float, default=1.0, help="velocity gain over the integration interval")


def check_selected(parser, args):
    if (args.run is None) != (args.seed is not None):
        parser.error("--seed is required with --variant prior and read from --run otherwise")
    if args.checkpoint and args.run is None:
        parser.error("--checkpoint requires --run")


def main():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("protocol")
    train = commands.add_parser("train")
    smoke = commands.add_parser("smoke")
    evaluate = commands.add_parser("evaluate")
    for command in (train, smoke, evaluate):
        input_arguments(command)
        command.add_argument("--workers", type=nonnegative, default=0 if command is smoke else 6)
        command.add_argument("--batch-size", type=positive, default=16 if command is evaluate else 8)
    for command in (train, smoke):
        command.add_argument("--seed", type=nonnegative, default=17)
        command.add_argument("--precision", choices=("float32", "bfloat16"), default="bfloat16")
        command.add_argument("--nfe", type=positive, default=DEFAULT_NFE)
    train.add_argument("--variant", choices=VARIANTS, required=True)
    train.add_argument("--eval-batch-size", type=positive, default=16)
    train.add_argument("--epochs", type=positive, default=6)
    train.add_argument("--stop-after", type=positive)
    train.add_argument("--eval-every", type=positive, default=1000)
    train.add_argument("--save-every", type=positive, default=500)
    train.add_argument("--log-every", type=positive, default=50)
    train.add_argument("--resume", action="store_true")
    train.add_argument("--lr", type=positive_float, default=7e-4)
    train.add_argument("--max-speed", type=positive_float, default=DEFAULT_MAX_SPEED)
    train.add_argument("--coverage-mix", type=fraction, default=0.5)
    train.add_argument("--rollout-steps", type=positive, default=2)
    train.add_argument("--endpoint-weight", type=nonnegative_float)
    train.add_argument("--fscore-weight", type=nonnegative_float, default=0.25)
    train.add_argument("--surface-weight", type=nonnegative_float)
    smoke.add_argument("--variant", choices=VARIANTS, action="append")
    selected_arguments(evaluate)
    evaluate.add_argument("--split", choices=("val",), default="val")
    args = parser.parse_args()
    if args.command == "protocol":
        print(json.dumps({"model_version": MODEL_VERSION, "variants": DEFAULTS,
                          "training_source_sha256": training_source()}, indent=2))
        return
    if args.command == "evaluate":
        check_selected(parser, args)
    device = resolved_device(args.device)
    root, splits = data_inputs(args)
    if args.command == "train":
        from .train import run_training

        run_training(args, root, splits, device)
    elif args.command == "evaluate":
        from .evaluate import run_evaluation

        run_evaluation(args, root, splits, device)
    else:
        from .smoke import run_smoke

        run_smoke(args, root, splits, device)


if __name__ == "__main__":
    main()
