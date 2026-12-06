"""Command-line entry point for auditing, training, evaluating, and rendering PCN."""

import argparse
import json
import math
from pathlib import Path

import torch

from .data import PCNDataset, PCNSplits, SPLIT_COUNTS, find_data_root
from .geometry import BACKENDS, bidirectional_distances, choose_backend
from .model import VARIANTS
from .runtime import resolved_device


def positive(value):
    count = int(value)
    if count < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return count


def nonnegative(value):
    count = int(value)
    if count < 0:
        raise argparse.ArgumentTypeError("must be nonnegative")
    return count


def add_data_arguments(command):
    command.add_argument("--data-root", required=True, type=Path, help="PCN directory containing the splits")
    command.add_argument("--split-file", required=True, type=Path, help="official PoinTr PCN.json")
    command.add_argument("--overlap-evidence", type=Path, help="verified PCN-train-exclusions.json content audit")


def add_backend_arguments(command):
    command.add_argument("--device", default="auto")
    command.add_argument("--knn-backend", choices=BACKENDS, default="auto")
    command.add_argument("--knn-chunk", type=positive, default=1024, help="block size for the torch fallback")


def verify_knn(args):
    device = resolved_device(args.device)
    backend = choose_backend(args.knn_backend, device)
    generator = torch.Generator().manual_seed(42)
    first = torch.randn((2, 37, 3), generator=generator).to(device).requires_grad_()
    second = torch.randn((2, 41, 3), generator=generator).to(device)
    second[:, 0] = first[:, 0].detach()
    second.requires_grad_()
    exact = torch.linalg.vector_norm(first.unsqueeze(2) - second.unsqueeze(1), dim=-1)
    expected = (exact.min(dim=2).values, exact.min(dim=1).values)
    actual = bidirectional_distances(first, second, backend, args.knn_chunk)
    for found, wanted in zip(actual, expected):
        torch.testing.assert_close(found, wanted)
    actual_grads = torch.autograd.grad(sum(value.mean() for value in actual), (first, second))
    expected_grads = torch.autograd.grad(sum(value.mean() for value in expected), (first, second))
    for found, wanted in zip(actual_grads, expected_grads):
        torch.testing.assert_close(found, wanted)
    max_error = max(float((found - wanted).detach().abs().max()) for found, wanted in zip(actual, expected))
    print(json.dumps({"backend": backend, "device": str(device), "distance_max_abs_error": max_error, "gradients": "pass"}))


def build_parser():
    parser = argparse.ArgumentParser(description="Controlled three-way PCN experiments")
    commands = parser.add_subparsers(dest="command", required=True)

    audit = commands.add_parser("data-check", help="audit split paths and decode one shape per category")
    add_data_arguments(audit)
    audit.add_argument("--regime", choices=("sanity", "full"), default="full")
    audit.add_argument("--splits", choices=tuple(SPLIT_COUNTS), nargs="+")
    audit.add_argument("--seed", type=nonnegative, default=42)

    check = commands.add_parser("check-knn", help="compare distances and gradients against a dense reference")
    add_backend_arguments(check)

    train = commands.add_parser("train", help="train one of A/B/C with validation-only checkpoint selection")
    add_data_arguments(train)
    add_backend_arguments(train)
    train.add_argument("--variant", choices=VARIANTS, required=True)
    train.add_argument("--regime", choices=("sanity", "full"), required=True)
    train.add_argument("--output", required=True, type=Path)
    train.add_argument("--steps", type=positive, help="default 100 for sanity; required for full")
    train.add_argument("--seed", type=nonnegative, default=42)
    train.add_argument("--batch-size", type=positive, default=4, help="global training batch size")
    train.add_argument("--eval-batch-size", type=positive, default=4, help="validation batch size per device")
    train.add_argument("--workers", type=nonnegative, default=4, help="data workers per device")
    train.add_argument("--lr", type=float, default=1e-4)
    train.add_argument("--precision", choices=("float32", "bfloat16"), default="float32")
    train.add_argument("--save-every", type=positive)
    train.add_argument("--log-every", type=positive)
    train.add_argument("--validate-every", type=positive)
    train.add_argument("--deterministic", action="store_true")
    train.add_argument("--resume", action="store_true")
    initial = train.add_mutually_exclusive_group()
    initial.add_argument("--init-from", type=Path, help="completed full A run with validation-selected shared weights")
    initial.add_argument("--init-pcn-pytorch", type=Path, help="released qinglew/PCN-PyTorch shared weights")

    evaluate = commands.add_parser("evaluate", help="evaluate the validation-selected checkpoint")
    add_data_arguments(evaluate)
    add_backend_arguments(evaluate)
    evaluate.add_argument("--run", required=True, type=Path)
    evaluate.add_argument("--output", type=Path)
    evaluate.add_argument("--split", choices=tuple(SPLIT_COUNTS), default="test")
    evaluate.add_argument("--batch-size", type=positive, default=4)
    evaluate.add_argument("--workers", type=nonnegative, default=4)

    render = commands.add_parser("render", help="plot loss and render matched A/B/C point-cloud comparisons")
    add_data_arguments(render)
    render.add_argument("--runs", type=Path, nargs=3, required=True)
    render.add_argument("--evaluations", type=Path, nargs=3, help="evaluation directories in the same order as --runs")
    render.add_argument("--output", type=Path, required=True)
    render.add_argument("--split", choices=tuple(SPLIT_COUNTS), default="test")
    render.add_argument("--cases-per-label", type=positive, default=2)
    render.add_argument("--device", default="auto")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "check-knn":
        verify_knn(args)
        return
    if args.command == "train":
        if args.steps is None and args.regime == "full":
            parser.error("train --regime full requires an explicit --steps budget")
        if not math.isfinite(args.lr) or args.lr <= 0:
            parser.error("--lr must be positive and finite")
        if args.seed >= 2**32:
            parser.error("--seed must fit in an unsigned 32-bit integer")
        if (args.init_from or args.init_pcn_pytorch) and args.regime != "full":
            parser.error("Warm-start options apply to the full training regime")

    root = find_data_root(args.data_root)
    default_audit = args.split_file.parent / "PCN-train-exclusions.json"
    evidence = args.overlap_evidence or (default_audit if default_audit.is_file() else None)
    splits = PCNSplits(args.split_file, evidence)
    if args.command == "train" and args.regime == "full" and evidence is None:
        parser.error("Full training requires --overlap-evidence for strict validation checkpoint selection")
    if args.command == "data-check":
        sanity = args.regime == "sanity"
        requested = args.splits or (["train", "val"] if sanity else list(SPLIT_COUNTS))
        counts = {
            split: PCNDataset(root, splits, split, args.seed, sanity=sanity, fixed_view=sanity).audit(read_examples=True)
            for split in requested
        }
        print(json.dumps({
            "data_root": str(root), "split_sha256": splits.sha256,
            "overlap_evidence_sha256": splits.overlap_evidence_sha256,
            "overlap_counts": {split: len(keys) for split, keys in splits.overlap_keys.items()},
            "official_counts": splits.counts(), "checked": counts,
        }, indent=2), flush=True)
    elif args.command == "train":
        from .train import run_training

        run_training(args, root, splits)
    elif args.command == "evaluate":
        from .evaluate import run_evaluation

        run_evaluation(args, root, splits)
    elif args.command == "render":
        from .render import run_render

        run_render(args, root, splits)


if __name__ == "__main__":
    main()
