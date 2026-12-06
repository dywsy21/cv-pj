"""Train and run conditional Flow Matching on a frozen point-cloud prior."""

import argparse
import math
from pathlib import Path

from .export import export
from .run import evaluate, predict, train


def _positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return number


def _nonnegative_int(value):
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("Expected a nonnegative integer")
    return number


def _nonnegative(value):
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError("Expected a finite nonnegative number")
    return number


def _fraction(value):
    number = _nonnegative(value)
    if number > 1:
        raise argparse.ArgumentTypeError("Expected a number between zero and one")
    return number


def _compute(parser, *, output_required=True):
    parser.add_argument("--device", default="auto")
    parser.add_argument("--backend", default="auto",
                        choices=("auto", "triton", "chamfer", "pytorch3d", "scipy", "torch"))
    parser.add_argument("--knn-chunk", type=_positive_int, default=1024)
    parser.add_argument("--precision", choices=("float32", "bfloat16"), default="float32")
    parser.add_argument("--pcn-precision", choices=("float32", "bfloat16"), default="bfloat16")
    parser.add_argument("--nfe", type=_nonnegative_int, default=4)
    parser.add_argument("--solver", choices=("euler", "midpoint"), default="euler")
    parser.add_argument("--output", type=Path, required=output_required)


def _data(parser):
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--split-file", type=Path, required=True)
    parser.add_argument("--overlap-evidence", type=Path, required=True)
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument("--prior-cache", type=Path, action="append", default=[])
    sources.add_argument("--pcn-weights", type=Path)
    parser.add_argument("--val-limit", type=_positive_int)
    parser.add_argument("--val-batch-size", type=_positive_int, default=8)
    parser.add_argument("--val-workers", type=_nonnegative_int, default=4)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train")
    _compute(training)
    _data(training)
    training.add_argument("--train-seed", type=_nonnegative_int, default=17)
    training.add_argument("--sampling-seed", type=_nonnegative_int, default=17)
    training.add_argument("--steps", type=_positive_int, required=True)
    training.add_argument("--eval-every", type=_positive_int, default=1000)
    training.add_argument("--save-every", type=_positive_int, default=500)
    training.add_argument("--log-every", type=_positive_int, default=100)
    training.add_argument("--batch-size", type=_positive_int, default=8)
    training.add_argument("--workers", type=_nonnegative_int, default=8)
    training.add_argument("--train-tokens", type=Path)
    training.add_argument("--train-view-schedule", choices=("random", "cycle"), default="random")
    training.add_argument("--init-checkpoint", type=Path)
    training.add_argument("--train-limit", type=_positive_int)
    training.add_argument("--require-full-train", action="store_true")
    training.add_argument("--reflect", action="store_true")
    training.add_argument("--cross-view-weight", type=_nonnegative, default=0.0)
    training.add_argument("--resume", action="store_true")
    training.add_argument("--width", type=_positive_int, default=96)
    training.add_argument("--blocks", type=_nonnegative_int, default=2)
    training.add_argument("--max-speed", type=_nonnegative, default=0.04)
    training.add_argument("--lr", type=_nonnegative, default=0.0007)
    training.add_argument("--weight-decay", type=_nonnegative, default=0.01)
    training.add_argument("--transport", action="store_true")
    training.add_argument("--transport-target", type=_fraction, default=0.0)
    training.add_argument("--bridge-noise", type=_nonnegative, default=0.0)
    training.add_argument("--early-weight", type=_fraction, default=0.0)
    training.add_argument("--tail-weight", type=_nonnegative, default=0.0)
    training.add_argument("--far-band-weight", type=_nonnegative, default=0.0)
    training.add_argument("--plane-mix", type=_fraction, default=0.8)
    training.add_argument("--velocity-weight", type=_nonnegative, default=1.0)
    training.add_argument("--coverage-mix", type=_fraction, default=0.60)
    training.add_argument("--endpoint-weight", type=_nonnegative, default=1.5)
    training.add_argument("--f-weight", type=_nonnegative, default=0.45)
    training.add_argument("--f-temperature-start", type=_nonnegative, default=0.003)
    training.add_argument("--f-temperature-end", type=_nonnegative, default=0.003)
    training.add_argument("--select-by", choices=("cd", "f"), default="cd")
    training.add_argument("--retain-val-checkpoints", action="store_true")
    training.add_argument("--recall-weight", type=_fraction, default=0.55)
    training.add_argument("--recall-neighbor-weight", type=_fraction, default=0.0)
    training.add_argument("--smoothness", type=_nonnegative, default=0.02)
    training.add_argument("--noise", type=_nonnegative, default=0.0)
    training.add_argument("--rollout-nfe", type=_positive_int, default=2)
    training.add_argument("--gain", type=_nonnegative, default=1.0)
    training.set_defaults(handler=train)

    validation = commands.add_parser("evaluate")
    _compute(validation)
    _data(validation)
    validation.add_argument("--checkpoint", type=Path, required=True)
    validation.add_argument("--sampling-seed", type=_nonnegative_int)
    validation.add_argument("--include-components", action="store_true")
    validation.add_argument("--gains", type=_nonnegative, nargs="+", default=[1.0])
    validation.set_defaults(handler=evaluate)

    inference = commands.add_parser("predict")
    _compute(inference)
    inference.add_argument("--partial", type=Path, required=True)
    inference.add_argument("--checkpoint", type=Path, required=True)
    inference.add_argument("--sampling-seed", type=_nonnegative_int)
    inference.add_argument("--provider-spec", type=Path)
    inference.add_argument("--token")
    inference.add_argument("--gain", type=_nonnegative, default=1.0)
    sources = inference.add_mutually_exclusive_group(required=True)
    sources.add_argument("--prior", type=Path, action="append", default=[])
    sources.add_argument("--pcn-weights", type=Path)
    sources.add_argument("--provider", help="module:function returning prior clouds from the single raw XYZ input")
    inference.set_defaults(handler=predict)

    exporter = commands.add_parser("export")
    _compute(exporter, output_required=False)
    exporter.add_argument("--checkpoint", type=Path, required=True)
    exporter.add_argument("--sampling-seed", type=_nonnegative_int)
    exporter.add_argument("--gain", type=_nonnegative, default=1.0)
    exporter.add_argument("--batch-size", type=_positive_int, default=8)
    exporter.add_argument("--workers", type=_positive_int, default=4)
    exporter.add_argument("--provider-spec", type=Path)
    exporter.add_argument("--data-root", type=Path)
    exporter.add_argument("--split-file", type=Path)
    exporter.add_argument("--overlap-evidence", type=Path)
    exporter.add_argument("--tokens", type=Path)
    export_sources = exporter.add_mutually_exclusive_group(required=True)
    export_sources.add_argument("--prior-cache", type=Path, action="append", default=[])
    export_sources.add_argument("--provider")
    exporter.set_defaults(handler=export)

    args = parser.parse_args()
    if args.command in ("predict", "export") and bool(args.provider) != bool(args.provider_spec):
        parser.error("Use --provider and --provider-spec together")
    if args.solver == "midpoint" and args.nfe % 2:
        parser.error("Midpoint requires an even NFE")
    if args.command == "train" and (args.nfe == 0 or args.gain == 0):
        parser.error("Training selection requires a nonzero flow integration")
    if args.command == "train" and args.far_band_weight and not args.endpoint_weight:
        parser.error("Far-band supervision requires a positive endpoint weight")
    if args.command == "train" and min(args.f_temperature_start, args.f_temperature_end) <= 0:
        parser.error("Soft F-score temperatures must be positive")
    if args.command == "evaluate" and (args.nfe == 0 or any(gain == 0 for gain in args.gains)):
        parser.error("Supply a nonzero flow configuration; paired evaluation includes the velocity-off baseline")
    args.handler(args)


if __name__ == "__main__":
    main()
