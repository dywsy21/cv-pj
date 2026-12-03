"""Check real sampled objects, bitwise zero-head parity, and nonzero learning gradients."""

import torch

from pcn_experiment.data import COMPLETE_POINTS, PCNDataset
from pcn_experiment.geometry import choose_backend
from pcn_experiment.runtime import make_loader, point_tensors, write_json
from pcn_flow.model import load_prior, prior_points

from .model import VelocityField, predict_points
from .objective import DEFAULTS, training_loss


def run_smoke(args, root, splits, device):
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(args.seed)
    backend = choose_backend(args.knn_backend, device)
    dataset = PCNDataset(root, splits, "train", args.seed, sanity=True, fixed_view=True)
    batch = next(iter(make_loader(dataset, args.batch_size, args.workers, device)))
    partial, valid, _ = point_tensors(batch, device)
    frozen = load_prior(args.weights, device)
    reference = prior_points(frozen, partial, valid, args.precision)
    variants = args.variant or list(DEFAULTS)
    result = {"objects": batch["key"], "precision": args.precision, "knn_backend": backend, "variants": {}}
    for variant in variants:
        model = VelocityField(guided=variant == "guided").to(device)
        options = {"precision": args.precision, "knn_backend": backend, "knn_chunk": args.knn_chunk,
                   "coverage_mix": 0.5, "rollout_steps": 2, "fscore_weight": 0.25, **DEFAULTS[variant]}
        kwargs = {"precision": args.precision, "backend": backend, "chunk": args.knn_chunk}
        initial = predict_points(frozen, model.eval(), partial, valid, nfe=args.nfe, **kwargs)
        if not torch.equal(reference, initial):
            raise AssertionError(f"Zero initialized {variant} field changed clean PCN")
        rng = torch.Generator(device=device).manual_seed(args.seed)
        loss, components = training_loss(model.train(), frozen, batch, device, options, rng)
        loss.backward()
        gradient = model.field[-1].weight.grad
        if not (loss.isfinite().item() and gradient.isfinite().all().item() and gradient.abs().max().item() > 0):
            raise AssertionError(f"Expected a finite nonzero gradient for {variant}")
        if any(parameter.grad is not None for parameter in frozen.parameters()):
            raise AssertionError("Frozen PCN received gradients")
        torch.optim.AdamW(model.parameters(), lr=7e-4).step()
        prediction = predict_points(frozen, model.eval(), partial, valid, nfe=args.nfe, **kwargs)
        if (
            prediction.shape != (len(partial), COMPLETE_POINTS, 3)
            or not prediction.isfinite().all().item()
            or torch.equal(reference, prediction)
        ):
            raise AssertionError(f"One-update no-GT prediction failed for {variant}")
        result["variants"][variant] = {
            "zero_head_exact": True, "loss": loss.item(), "gradient_absmax": gradient.abs().max().item(),
            "frozen_gradients_absent": True, "prediction_shape": list(prediction.shape),
            "one_update_displacement_max": (prediction - reference).abs().max().item(),
            **{name: value.item() for name, value in components.items()},
        }
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "smoke.json", result)
    print(result, flush=True)
