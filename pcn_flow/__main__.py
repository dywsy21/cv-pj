"""Run the preregistered PCN flow matching comparisons."""

import argparse
import json
import os
from pathlib import Path

from pcn_experiment.geometry import BACKENDS
from pcn_experiment.runtime import resolved_device

from .protocol import EPOCHS, EVAL_BATCH, NFE, NFE_SWEEP, PROTOCOL, SEEDS, TRAIN_BATCH, VARIANTS, WORKERS
from .runtime import data_inputs, training_source


def positive(value):
    integer = int(value)
    if integer <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return integer


def nonnegative(value):
    integer = int(value)
    if integer < 0:
        raise argparse.ArgumentTypeError("expected a nonnegative integer")
    return integer


def input_arguments(command):
    command.add_argument("--data-root", required=True, type=Path)
    command.add_argument("--split-file", required=True, type=Path)
    command.add_argument("--overlap-evidence", required=True, type=Path)
    command.add_argument("--weights", required=True, type=Path, help="pinned public best_l1_cd.pth")
    command.add_argument("--device", default="auto")
    command.add_argument("--knn-backend", choices=BACKENDS, default="auto")
    command.add_argument("--knn-chunk", type=positive, default=1024)
    command.add_argument("--output", required=True, type=Path)


def selected_arguments(command):
    source = command.add_mutually_exclusive_group(required=True)
    source.add_argument("--run", type=Path, help="completed training run with a validation-selected checkpoint")
    source.add_argument("--variant", choices=("prior",), help="evaluate the unmodified zero-step public PCN")
    command.add_argument("--seed", choices=SEEDS, type=int, help="required with --variant prior")


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("protocol", help="print locked settings and training source SHA-256")

    smoke = commands.add_parser("smoke", help="test on the fixed 32 real training objects and emit no-GT predictions")
    input_arguments(smoke)
    smoke.add_argument("--variant", choices=VARIANTS, action="append")
    smoke.add_argument("--seed", choices=SEEDS, type=int, default=SEEDS[0])
    smoke.add_argument("--workers", type=nonnegative, default=0)
    smoke.add_argument("--batch-size", type=positive, default=TRAIN_BATCH)
    smoke.add_argument("--passes", type=positive, default=1)
    smoke.add_argument("--precision", choices=("float32", "bfloat16"), default="float32")
    smoke.add_argument("--partial", type=Path, help="external PCD/NPY demonstration input")

    train = commands.add_parser("train", help="train under the matched data and model protocol")
    input_arguments(train)
    train.add_argument("--variant", choices=VARIANTS, required=True)
    train.add_argument("--seed", choices=SEEDS, type=int, required=True)
    train.add_argument("--workers", type=nonnegative, default=WORKERS)
    train.add_argument("--epochs", choices=(1, EPOCHS), type=int, default=EPOCHS)
    train.add_argument("--stop-after", type=positive, help="pause after an absolute step and persist exact training state")
    train.add_argument("--save-every", type=positive, default=500)
    train.add_argument("--log-every", type=positive, default=50)
    train.add_argument("--resume", action="store_true")

    evaluate = commands.add_parser("evaluate", help="write official and strict per-object evaluation")
    input_arguments(evaluate)
    selected_arguments(evaluate)
    evaluate.add_argument("--split", choices=("val", "test"), required=True)
    evaluate.add_argument("--nfe", choices=NFE_SWEEP, type=int, default=NFE, help="only validation permits a solver sweep")
    evaluate.add_argument("--batch-size", type=positive, default=EVAL_BATCH)
    evaluate.add_argument("--workers", type=nonnegative, default=WORKERS)

    bench = commands.add_parser("benchmark", help="time PCN and flow inference on a fixed validation cohort")
    input_arguments(bench)
    selected_arguments(bench)
    bench.add_argument("--nfe", choices=NFE_SWEEP, type=int, nargs="+", default=list(NFE_SWEEP))
    bench.add_argument("--batch-sizes", type=positive, nargs="+", default=[1, EVAL_BATCH])
    bench.add_argument("--objects-per-category", type=positive, default=16)
    bench.add_argument("--warmup", type=positive, default=5)
    bench.add_argument("--repeats", type=positive, default=1)

    cases = commands.add_parser("cases", help="export point arrays for selected matched examples")
    input_arguments(cases)
    selected_arguments(cases)
    cases.add_argument("--split", choices=("val", "test"), required=True)
    cases.add_argument("--key", required=True, action="append", help="taxonomy_id/model_id, repeat for each case")
    cases.add_argument("--batch-size", type=positive, default=EVAL_BATCH)
    return parser


def main(argv=None):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "protocol":
        print(json.dumps({**PROTOCOL, "training_source_sha256": training_source()}, indent=2))
        return
    if args.command in ("evaluate", "benchmark", "cases") and (args.run is None) != (args.seed is not None):
        parser.error("--seed is required with --variant prior and read from --run for trained checkpoints")
    device = resolved_device(args.device)
    root, splits = data_inputs(args)
    if args.command == "smoke":
        from .smoke import run_smoke

        run_smoke(args, root, splits, device)
    elif args.command == "train":
        from .train import run_training

        run_training(args, root, splits, device)
    elif args.command == "evaluate":
        from .evaluate import run_evaluation

        run_evaluation(args, root, splits, device)
    elif args.command == "benchmark":
        from .benchmark import run_benchmark

        run_benchmark(args, root, splits, device)
    elif args.command == "cases":
        from .cases import run_cases

        run_cases(args, root, splits, device)


if __name__ == "__main__":
    main()
