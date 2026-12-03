"""Run the locked short-B model on exactly one original PCD."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from public_worker import (
    INPUT_KEY, SOURCE_ORDER, bind_json, exclusive, file_sha, points32, publish, read_bundle,
    require_plain, stable_function_hash, verify_file, write_bundle, xyz_sha,
)
import short_native_worker as canonical


EXPECTED_CARRIER_WORKER = "9b33570f1254516397414cecd62a0138c3a2b78ccf6ea3a387e03e0904cf2a64"
SEED = 17
STEPS = 4
POST_STEPS = 3


def read_pcd(path):
    from pcn_experiment.data import _read_pcd

    raw = np.ascontiguousarray(_read_pcd(path), dtype=np.float32)
    if raw.ndim != 2 or raw.shape[1] != 3 or len(raw) == 0 or not np.isfinite(raw).all():
        raise ValueError("Expected one nonempty PCD containing finite XYZ points")
    return raw


def load_B(carrier, weights):
    from spatial_fm.model import SpatialVelocity

    torch = carrier.gpu()
    assert stable_function_hash(SpatialVelocity.forward) == carrier.profile_source["field_sha256"]
    model = SpatialVelocity(carrier.model(SEED).config).to(carrier.device)
    state = torch.load(weights, map_location="cpu", weights_only=True)
    identity = state["identity"]
    assert state["step"] == 1280 and identity["role"] == "B" and identity["seed"] == SEED
    assert identity["frozen_carrier_sha256"] == canonical.E10_WEIGHT_SHA
    model.load_state_dict(state["model"], strict=True)
    return model.eval()


def student_endpoint(carrier, model, raw, key, parents, qstar):
    from frontier_fm.geometry import build_geometry
    from frontier_fm.model import integrate
    from pcn_experiment.data import sample_partial
    from pcn_experiment.runtime import autocast_context

    for name, fn in (("geometry_sha256", build_geometry), ("integrator_sha256", integrate),
                     ("sampling_sha256", sample_partial)):
        assert carrier.profile_source[name] == stable_function_hash(fn)
    torch = carrier.gpu()
    rng = np.random.default_rng(np.random.SeedSequence([SEED, int(key[:16], 16)]))
    partial_np, valid_np, _ = sample_partial(raw, rng)
    tensors = (qstar, partial_np, valid_np, *(parents[name] for name in SOURCE_ORDER[1:]))
    q, partial, valid, *extra = [torch.from_numpy(value[None]).to(carrier.device) for value in tensors]
    calls = 0

    def speed(position, t, start, context):
        nonlocal calls
        calls += 1
        return model(position, t, start, context)

    with torch.inference_mode():
        geom = build_geometry(q, partial, valid, extra, "triton", 1024)
        with autocast_context(carrier.device, "bfloat16"):
            condition = model.condition(geom, q, partial, valid, extra)
            evolved = integrate(speed, q, condition, nfe=STEPS, gain=1, solver="euler")
        prediction = points32(evolved[0].cpu().numpy())
    assert calls == STEPS
    return prediction, calls


class ShortB:
    def __init__(self, profile):
        import public_worker

        spec = json.loads(profile.read_text())
        assert set(spec) == {"schema", "carrier_profile", "B_checkpoint", "implementation_sha256"}
        assert spec["schema"] == 1
        assert spec["implementation_sha256"] == file_sha(Path(__file__))
        assert file_sha(Path(canonical.__file__)) == EXPECTED_CARRIER_WORKER
        assert file_sha(Path(public_worker.__file__)) == canonical.PUBLIC_WORKER_SHA
        assert spec["carrier_profile"]["sha256"] == canonical.NATIVE_E10_PROFILE_SHA
        assert spec["B_checkpoint"]["sha256"] == canonical.EXPECTED_A_B_WEIGHTS["B"]
        self.identity = file_sha(profile)
        self.source_sha = spec["implementation_sha256"]
        self.carrier_profile = verify_file(spec["carrier_profile"])
        self.weights = verify_file(spec["B_checkpoint"])
        self.carrier = None
        self.model = None

    def native_endpoints(self, raw, key):
        """Return the same native computation before the one common MLS."""
        start = perf_counter()
        if self.carrier is None:
            self.carrier = canonical.Carrier(self.carrier_profile)
            self.model = load_B(self.carrier, self.weights)
        prepared = perf_counter()
        factory = self.carrier
        start_builds = factory.stats["native_parent_builds"]
        parents = factory.native_clouds(key, raw)
        build_count = factory.stats["native_parent_builds"] - start_builds
        assert build_count == 1 and set(parents) == set(SOURCE_ORDER)
        parent_ready = perf_counter()
        velocity_count = factory.stats["velocity_calls"]
        qstar = factory.field_outputs(SEED, ("flow",), raw, key, parents)["flow"]
        carrier_calls = factory.stats["velocity_calls"] - velocity_count
        assert carrier_calls == STEPS
        carrier_ready = perf_counter()
        pre_b, student_calls = student_endpoint(factory, self.model, raw, key, parents, qstar)
        return qstar, pre_b, parents, {"model_setup": prepared-start, "native_six_parents": parent_ready-prepared,
                                     "e10_field_and_geometry": carrier_ready-parent_ready,
                                     "B_field_and_geometry": perf_counter()-carrier_ready}, {
            "native_factory_invocations": build_count, "generated_parent_clouds": len(parents),
            "E10_velocity": carrier_calls, "short_B_velocity": student_calls,
        }

    def complete(self, path, key, cache):
        location = cache / self.identity
        identity = {"raw_pcd_sha256": key, "profile_sha256": self.identity, "implementation_sha256": self.source_sha}
        bundle = location / "final" / f"{key}.npz"
        with exclusive(location / "locks" / f"{key}.lock"):
            if bundle.exists():
                arrays, proof = read_bundle(bundle, identity)
                assert set(arrays) == {"B"}
                return arrays["B"], proof, True
            start = perf_counter()
            raw = read_pcd(path)
            if file_sha(path) != key:
                raise ValueError("The raw PCD changed while reading")
            decoded = perf_counter()
            qstar, pre_b, parents, costs, calls = self.native_endpoints(raw, key)
            before_mls = perf_counter()
            mls_calls = 0
            final = self.carrier.mls(pre_b)
            mls_calls += 1
            finished = perf_counter()
            costs.update({"original_PCD_parse_and_verify": decoded-start,
                          "MLS": finished-before_mls, "generate_total": finished-start})
            counts = {**calls, "MLS_invocations": mls_calls, "MLS_steps_per_invocation": POST_STEPS}
            assert counts["E10_velocity"] + counts["short_B_velocity"] == 8 and mls_calls == 1
            rest = {"input_key": INPUT_KEY, "single_partial": True, "original_raw_points": len(raw),
                    "raw_xyz_sha256": xyz_sha(raw), "seed": SEED, "student_step": 1280,
                    "E10_weight_sha256": canonical.E10_WEIGHT_SHA,
                    "B_weight_sha256": canonical.EXPECTED_A_B_WEIGHTS["B"],
                    "parent_sha256": {name: xyz_sha(parents[name]) for name in SOURCE_ORDER},
                    "Qstar_preMLS_sha256": xyz_sha(qstar), "B_preMLS_sha256": xyz_sha(pre_b),
                    "output_shape": list(final.shape), "output_encoding": "numpy_float32_xyz",
                    "actual_formation_calls": counts, "actual_formation_seconds": costs}
            _, proof = write_bundle(bundle, {"B": final}, {**identity, **rest})
            return final, proof, False


def run(raw, output, profile, cache=None):
    t = perf_counter()
    path = raw.expanduser().resolve(strict=True)
    require_plain(path)
    key = file_sha(path)
    engine = ShortB(profile)
    out = output.expanduser().resolve()
    storage = cache.expanduser().resolve() if cache is not None else out / ".cache"
    with exclusive(out / ".output.lock"):
        array, proof, reused = engine.complete(path, key, storage)
        receipt = out / "receipt.json"
        bind_json(receipt, proof)
        publish(out / "completion.npy", array)
    modeled = proof["actual_formation_calls"]
    current = {k: 0 if reused else v for k, v in modeled.items()}
    print(json.dumps({"output": str(out / "completion.npy"), "receipt": str(receipt),
                      "raw_pcd_sha256": key, "content_cache_reused": reused,
                      "calls_this_request": current, "seconds_this_request": perf_counter()-t}, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", required=True, type=Path, help="One original XYZ PCD")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--profile", required=True, type=Path)
    parser.add_argument("--cache", type=Path, help="Optional persistent content-keyed cache")
    a = parser.parse_args()
    run(a.raw, a.output, a.profile.resolve(strict=True), a.cache)
