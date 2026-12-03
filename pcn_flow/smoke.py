"""Exercise the fixed method on the 32 archived real training objects."""

from pathlib import Path

import numpy as np
import torch

from pcn_experiment.data import COMPLETE_POINTS, PCNDataset, read_cloud, sample_partial
from pcn_experiment.geometry import choose_backend
from pcn_experiment.runtime import environment, make_loader, point_tensors, sha256_file, write_json
from predict_pcn import write_cloud

from .model import Velocity, load_prior, observation_geometry, predict_points, prior_points
from .pairing import coupled_indices, gather_targets
from .protocol import ADAMW, NFE, VARIANTS, evaluation_noise, noise_multiplier, source_points
from .runtime import training_source
from .train import training_loss, training_rng


@torch.no_grad()
def _check_invariances(device, backend, chunk, seed):
    q = torch.tensor([[[-2.0, 0, 0], [0, -0.2, 0], [0, 0.2, 0], [2.0, 0, 0]]], device=device)
    gt = torch.tensor([[[-2.0, 0, 0], [-1, 0, 0], [1, 0, 0], [2.0, 0, 0]]], device=device)
    q_order = [2, 0, 1, 3]
    gt_order = [2, 3, 0, 1]
    matched = gather_targets(gt, coupled_indices(q, gt))
    torch.testing.assert_close(
        gather_targets(gt[:, gt_order], coupled_indices(q[:, q_order], gt[:, gt_order])),
        matched[:, q_order], rtol=0, atol=0,
    )
    # Both GT and the source have repeated primary-axis coordinates in this fixture.
    torch.testing.assert_close(
        gather_targets(q[:, q_order], coupled_indices(q, q[:, q_order])), q, rtol=0, atol=0,
    )
    partial = torch.tensor([[[0.01, 0, 0], [-0.01, 0, 0], [999, 999, 999]]], device=device)
    mask = torch.tensor([[True, True, False]], device=device)
    offset, distance = observation_geometry(q, partial, mask, backend, chunk)
    order = [2, 1, 0]
    offset_reordered, distance_reordered = observation_geometry(q, partial[:, order], mask[:, order], backend, chunk)
    torch.testing.assert_close(offset, offset_reordered, rtol=0, atol=0)
    torch.testing.assert_close(distance, distance_reordered, rtol=0, atol=0)
    model = Velocity().to(device).eval()
    noise = evaluation_noise(["first", "second"], seed, "smoke", device)
    reordered_noise = evaluation_noise(["second", "first"], seed, "smoke", device)
    torch.testing.assert_close(noise, reordered_noise.flip(0), rtol=0, atol=0)
    torch.testing.assert_close(noise[0], evaluation_noise(["first"], seed, "smoke", device)[0], rtol=0, atol=0)
    if torch.equal(noise[0], evaluation_noise(["first"], seed, "other", device)[0]):
        raise RuntimeError("The evaluation noise does not depend on the split")
    eps = noise[:1, :4]
    time_value = torch.tensor([0.25], device=device)
    above = source_points(q, distance, eps, "distance")
    below = source_points(q[:, q_order], distance[:, q_order], eps[:, q_order], "distance")
    velocity = model(above, time_value, q, model.condition(partial, mask, q, offset, distance))
    reordered_q = q[:, q_order]
    reordered = model(
        below, time_value, reordered_q,
        model.condition(partial, mask, reordered_q, offset[:, q_order], distance[:, q_order]),
    )
    torch.testing.assert_close(velocity[:, q_order], reordered, atol=1e-6, rtol=1e-6)


@torch.no_grad()
def _check_real_geometry(frozen, batch, device, precision, backend, chunk, seed):
    partial, valid, complete = point_tensors(batch, device)
    prior = prior_points(frozen, partial, valid, precision)
    _, distance = observation_geometry(prior, partial, valid, backend, chunk)
    rng = training_rng(device, seed)
    order = torch.randperm(COMPLETE_POINTS, generator=rng, device=device)
    indices = coupled_indices(prior, complete)
    expected = torch.arange(COMPLETE_POINTS, device=device).expand_as(indices)
    torch.testing.assert_close(indices.sort(dim=1).values, expected, rtol=0, atol=0)
    matched = gather_targets(complete, indices)
    torch.testing.assert_close(
        gather_targets(complete[:, order], coupled_indices(prior, complete[:, order])), matched, rtol=0, atol=0,
    )
    cost = torch.linalg.vector_norm(matched - prior, dim=-1)
    random_cost = torch.linalg.vector_norm(complete[:, order] - prior, dim=-1)
    if cost.mean() >= random_cost.mean():
        raise RuntimeError("Real geometric pairing did not reduce mean distance versus a random permutation")
    multiplier = noise_multiplier(distance)
    torch.testing.assert_close(multiplier.square().mean(dim=1), torch.ones(len(prior), device=device))
    eps = torch.randn(prior.shape, generator=rng, device=device)
    next_eps = torch.randn(prior.shape, generator=rng, device=device)
    if torch.equal(eps, next_eps):
        raise RuntimeError("The training noise did not advance")
    initial = source_points(prior, distance, eps, "uniform")
    adapted = source_points(prior, distance, eps, "distance")
    if torch.equal(initial, prior) or torch.equal(adapted, initial):
        raise RuntimeError("Real sources did not use the prescribed nonzero noise")
    return {
        "pair_mean_distance": float(cost.mean()), "pair_p95_distance": float(cost.flatten().quantile(0.95)),
        "random_pair_mean_distance": float(random_cost.mean()),
        "distance_multiplier_rms_min": float(multiplier.square().mean(dim=1).sqrt().min()),
        "distance_multiplier_rms_max": float(multiplier.square().mean(dim=1).sqrt().max()),
        "uniform_noise_mean_squared_xyz": float((initial - prior).square().sum(dim=-1).mean()),
        "distance_noise_mean_squared_xyz": float((adapted - prior).square().sum(dim=-1).mean()),
    }


def _prediction_example(args, first, device):
    if args.partial is None:
        return first["partial"][:1].to(device), first["valid_mask"][:1].to(device), first["key"][:1]
    path = Path(args.partial)
    raw = read_cloud(path)
    digest = sha256_file(path)
    sampling = np.random.default_rng(np.random.SeedSequence([args.seed, int(digest[:16], 16)]))
    partial, valid, _ = sample_partial(raw, sampling)
    return torch.from_numpy(partial).unsqueeze(0).to(device), torch.from_numpy(valid).unsqueeze(0).to(device), [digest]


def run_smoke(args, root, splits, device):
    torch.use_deterministic_algorithms(True)
    backend = choose_backend(args.knn_backend, device)
    output = args.output.resolve()
    if (output / "smoke.json").exists():
        raise FileExistsError(f"A completed smoke check already exists in {output}")
    frozen = load_prior(args.weights, device)
    dataset = PCNDataset(root, splits, "train", args.seed, sanity=True, fixed_view=True)
    loader = make_loader(dataset, args.batch_size, args.workers, device)
    _check_invariances(device, backend, args.knn_chunk, args.seed)
    first = next(iter(loader))
    geometry = _check_real_geometry(frozen, first, device, args.precision, backend, args.knn_chunk, args.seed)
    partial, valid, keys = _prediction_example(args, first, device)
    output.mkdir(parents=True, exist_ok=True)
    results = {}
    for variant in args.variant or VARIANTS:
        torch.manual_seed(args.seed)
        model = Velocity().to(device)
        optimizer = torch.optim.AdamW(model.parameters(), **ADAMW)
        generator = training_rng(device, args.seed)
        prediction_args = {
            "keys": keys, "seed": args.seed, "split": "smoke", "variant": variant, "precision": args.precision,
            "backend": backend, "chunk": args.knn_chunk, "nfe": NFE,
        }
        model.eval()
        before = predict_points(frozen, model, partial, valid, **prediction_args)
        model.train()
        visited = set()
        losses, gradient_maxima = [], []
        for _ in range(args.passes):
            for batch in loader:
                optimizer.zero_grad(set_to_none=True)
                loss = training_loss(
                    model, frozen, batch, device, variant, args.precision, backend, args.knn_chunk, generator,
                )
                if not loss.isfinite():
                    raise FloatingPointError(f"Invalid real smoke loss for {variant}")
                loss.backward()
                gradients = [parameter.grad for parameter in model.parameters()]
                if any(grad is None or not grad.isfinite().all() for grad in gradients):
                    raise FloatingPointError(f"Invalid real smoke gradient for {variant}")
                maximum = max(float(grad.abs().max()) for grad in gradients)
                if maximum == 0:
                    raise RuntimeError(f"No nonzero gradient for {variant}")
                optimizer.step()
                visited.update(batch["key"])
                losses.append(float(loss.detach()))
                gradient_maxima.append(maximum)
        model.eval()
        after = predict_points(frozen, model, partial, valid, **prediction_args)
        if len(visited) != 32 or after.shape != (1, COMPLETE_POINTS, 3) or not after.isfinite().all():
            raise RuntimeError(f"Incomplete smoke result for {variant}")
        if torch.equal(before, after):
            raise RuntimeError(f"Training did not change the actual {variant} completion")
        replay = predict_points(frozen, model, partial, valid, **prediction_args)
        torch.testing.assert_close(after, replay, rtol=0, atol=0)
        path = output / f"{variant}.pcd"
        write_cloud(path, after[0].cpu().numpy())
        results[variant] = {
            "unique_train_objects": len(visited), "steps": len(losses), "train_losses": losses,
            "largest_abs_gradients": gradient_maxima,
            "max_prediction_abs_change": float((before - after).abs().max()),
            "prediction_shape": list(after[0].shape), "prediction_sha256": sha256_file(path),
        }
        print(f"{variant}: {len(losses)} real updates, final loss={losses[-1]:.7g}; 16,384 finite output points", flush=True)
    write_json(output / "smoke.json", {
        "seed": args.seed, "precision": args.precision, "knn_backend": backend, "environment": environment(device),
        "training_source_sha256": training_source(), "geometry": geometry,
        "canonical_q_and_gt_reorder_with_ties": True, "velocity_equivariance": True,
        "object_keyed_noise_reorder_and_rebatch": True,
        "single_input": str(args.partial) if args.partial else keys[0], "variants": results,
    })
