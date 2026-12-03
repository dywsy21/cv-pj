"""Complete one or more anonymous PCDs with the fixed seed-17 student pair."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from public_worker import (
    INPUT_KEY, SOURCE_ORDER, Predictor, bind_json, exact, exclusive, file_sha, input_rows,
    points32, publish, read_bundle, require_plain, verify_file, write_bundle, xyz_sha,
)


SEED = 17
STEPS = 4
ROLES = ("Qstar", "A", "B", "A-off", "B-off")
PUBLIC_WORKER_SHA = "cfbdfc0937091a5b835f6445b981e4f9c567f40214738fa361f42b68f8542167"
NATIVE_E10_PROFILE_SHA = "abe3b893e90c3eb59e75bc454611e215dc11fa4d6b5a670fc1c25fdf882055e6"
E10_WEIGHT_SHA = "313d403d2c601c7248e53f171405f0f9c8c704591ccf11f3ef2513674ccf087a"
EXPECTED_A_B_WEIGHTS = {
    "A": "b3a91076075d8b31ebf9493e10456eae3f4e0bb240cb5ed2e667078b5a9473db",
    "B": "cc9d246c3276704c4ccd66e6644da6e863077fe5680153dc0a66cbd54a4b3337",
}


class Carrier(Predictor):
    """Bind only the seed used here and inherit the native provider, field and MLS."""

    def __init__(self, path):
        profile = json.loads(path.read_text())
        assert file_sha(path) == NATIVE_E10_PROFILE_SHA
        assert profile["schema"] == 1 and profile["input_key"] == INPUT_KEY
        assert profile["sampling_seed"] == SEED and profile["nfe"] == STEPS
        assert profile["solver"] == "euler" and profile["precision"] == "bfloat16"
        assert tuple(profile["source_order"]) == SOURCE_ORDER and profile["postprocessing"]["steps"] == 3
        assert not profile.get("validation_parent_snapshot")
        assert profile["checkpoints"][str(SEED)]["sha256"] == E10_WEIGHT_SHA
        self.profile = profile
        self.profile_source = profile["code"]
        self.provider_path = verify_file(profile["provider"])
        self.post_path = verify_file(profile["postprocessing"])
        self.weights = {SEED: verify_file(profile["checkpoints"][str(SEED)])}
        self.models = {}
        self.provider = None
        self.device = None
        self.stats = {"native_parent_builds": 0, "velocity_calls": 0}


class StudentPair:
    def __init__(self, path):
        import public_worker

        settings = json.loads(path.read_text())
        assert set(settings) == {"schema", "cache_root", "carrier_profile", "students", "worker_sha256"}
        assert settings["schema"] == 1 and settings["worker_sha256"] == file_sha(Path(__file__))
        assert PUBLIC_WORKER_SHA == file_sha(Path(public_worker.__file__))
        assert settings["carrier_profile"]["sha256"] == NATIVE_E10_PROFILE_SHA
        assert {role: value["sha256"] for role, value in settings["students"].items()} == EXPECTED_A_B_WEIGHTS
        root = Path(settings["cache_root"])
        assert root.is_absolute()
        self.identity = file_sha(path)
        self.worker_sha = settings["worker_sha256"]
        self.cache = root / self.identity
        self.carrier = Carrier(verify_file(settings["carrier_profile"]))
        self.paths = {role: verify_file(record) for role, record in settings["students"].items()}
        self.models = {}
        self.cached_scans = 0

    def load_students(self):
        from spatial_fm.model import SpatialVelocity

        torch = self.carrier.gpu()
        config = self.carrier.model(SEED).config
        lineage = {}
        for role, path in self.paths.items():
            state = torch.load(path, map_location="cpu", weights_only=True)
            metadata = state["identity"]
            assert state["step"] == 1280
            assert metadata["role"] == role and metadata["seed"] == SEED and metadata["objects"] == 5120
            assert metadata["frozen_carrier_sha256"] == E10_WEIGHT_SHA
            model = SpatialVelocity(config).to(self.carrier.device)
            model.load_state_dict(state["model"], strict=True)
            self.models[role] = model.eval()
            lineage[role] = {key: value for key, value in metadata.items() if key != "role"}
        assert lineage["A"] == lineage["B"]

    def endpoints(self, raw, key):
        from frontier_fm.geometry import build_geometry
        from frontier_fm.model import integrate
        from pcn_experiment.data import sample_partial
        from pcn_experiment.runtime import autocast_context

        torch = self.carrier.gpu()
        if not self.models:
            self.load_students()
        with torch.inference_mode():
            before = perf_counter()
            parents = self.carrier.native_clouds(key, raw)
            parents_seconds = perf_counter() - before
            before = perf_counter()
            velocities = self.carrier.stats["velocity_calls"]
            qstar_np = self.carrier.field_outputs(SEED, ("flow",), raw, key, parents)["flow"]
            assert self.carrier.stats["velocity_calls"] - velocities == STEPS
            field_seconds = perf_counter() - before
            before = perf_counter()
            rng = np.random.default_rng(np.random.SeedSequence([SEED, int(key[:16], 16)]))
            partial_np, valid_np, _ = sample_partial(raw, rng)
            qstar, partial, valid, *extra = [torch.from_numpy(array[None]).to(self.carrier.device)
                                           for array in (qstar_np, partial_np, valid_np,
                                                         *(parents[name] for name in SOURCE_ORDER[1:]))]
            geometry = build_geometry(qstar, partial, valid, extra, "triton", 1024)
            pre = {"Qstar": qstar_np}
            measured_calls = {}
            with autocast_context(self.carrier.device, "bfloat16"):
                for role in ("A", "B"):
                    model = self.models[role]
                    context = model.condition(geometry, qstar, partial, valid, extra)
                    count = 0

                    def speed(position, t, start, condition):
                        nonlocal count
                        count += 1
                        return model(position, t, start, condition)

                    for target, gain in ((role, 1), (f"{role}-off", 0)):
                        start_count = count
                        value = integrate(speed, qstar, context, nfe=STEPS, gain=gain, solver="euler")
                        measured_calls[target] = count - start_count
                        assert measured_calls[target] == STEPS
                        pre[target] = points32(value[0].cpu().numpy())
            student_seconds = perf_counter() - before
            before = perf_counter()
            final = {role: self.carrier.mls(pre[role]) for role in ROLES}
            for role in ("A-off", "B-off"):
                assert exact(pre[role], pre["Qstar"]) and exact(final[role], final["Qstar"])
            runtime = {"six_parents": parents_seconds, "e10_e4": field_seconds,
                       "four_student_roles_and_one_geometry": student_seconds,
                       "five_mls_calls": perf_counter() - before}
        return pre, final, {name: xyz_sha(cloud) for name, cloud in parents.items()}, measured_calls, runtime

    def complete(self, key, raw_path):
        path = self.cache / "scan-bundles" / f"{key}.npz"
        identity = {"profile_sha256": self.identity, "raw_pcd_sha256": key,
                    "worker_sha256": self.worker_sha}
        with exclusive(self.cache / "locks" / f"{key}.lock"):
            if path.exists():
                clouds, receipt = read_bundle(path, identity)
                self.cached_scans += 1
                return clouds, receipt
            from pcn_experiment.data import read_cloud

            if file_sha(raw_path) != key:
                raise ValueError("Raw bytes changed before parsing")
            raw = read_cloud(raw_path)
            if file_sha(raw_path) != key:
                raise ValueError("Raw bytes changed while parsing")
            pre, final, parents, student_calls, runtime = self.endpoints(raw, key)
            stamp = {**identity, "raw_xyz_sha256": xyz_sha(raw), "sample_input_count": 1,
                     "parents_sha256": parents, "carrier_weight_sha256": E10_WEIGHT_SHA,
                     "student_weights_sha256": EXPECTED_A_B_WEIGHTS, "seed": SEED, "student_step": 1280,
                     "carrier_velocity_calls": STEPS, "student_velocity_calls": student_calls,
                     "postprocess_steps": 3, "postprocess_calls": len(ROLES),
                     "input_key": INPUT_KEY, "native_input_batch": 1,
                     "gain": {"A": 1, "B": 1, "A-off": 0, "B-off": 0}, "timings_seconds": runtime}
            clouds = {f"{phase}-{role}": data[role] for phase, data in (("pre", pre), ("post", final))
                      for role in ROLES}
            return write_bundle(path, clouds, stamp)


def sources(manifest, raw):
    if manifest is not None:
        entries = [(manifest.parent / name, key) for name, key in input_rows(manifest)]
        return entries, {"manifest_sha256": file_sha(manifest)}
    require_plain(raw)
    key = file_sha(raw)
    return [(raw, key)], {"input_mode": "single_raw", "raw_pcd_sha256": key}


def run(profile, manifest, raw, output, target):
    rows, binding = sources(manifest, raw)
    worker = StudentPair(profile)
    targets = ROLES if target == "all" else (target,)
    unique = {}
    for raw_path, key in rows:
        unique.setdefault(key, raw_path)
    with exclusive(output / ".worker.lock"):
        bind_json(output / ".binding.json", {**binding, "schema": 1, "profile_sha256": worker.identity,
                  "targets": list(targets), "rows": len(rows), "distinct_raw_sha256": len(unique)})
        digests = {role: hashlib.sha256() for role in targets}
        for index, (key, path) in enumerate(unique.items(), 1):
            clouds, stamp = worker.complete(key, path)
            baseline = stamp["cloud_sha256"]["pre-Qstar"]
            for role in targets:
                out = output / role if target == "all" else output
                pre = stamp["cloud_sha256"][f"pre-{role}"]
                post = stamp["cloud_sha256"][f"post-{role}"]
                student_calls = stamp["student_velocity_calls"].get(role, 0)
                receipt = {**stamp, "target": role, "qstar_preMLS_sha256": baseline,
                           "raw_endpoint_sha256": pre, "cloud_sha256": {"xyz": post},
                           "velocity_calls": student_calls or STEPS,
                           "total_velocity_calls": STEPS + student_calls,
                           "gain": stamp["gain"].get(role, 1)}
                bind_json(out / ".receipts" / f"{key}.json", receipt)
                publish(out / f"{key}.npy", clouds[f"post-{role}"])
                digests[role].update(bytes.fromhex(key) + bytes.fromhex(post))
            if index == 1 or index % 25 == 0 or index == len(unique):
                print(json.dumps({"published": index, "distinct_raw_inputs": len(unique),
                                  "native_parent_builds": worker.carrier.stats["native_parent_builds"],
                                  "carrier_velocity_calls": worker.carrier.stats["velocity_calls"],
                                  "cached_scans": worker.cached_scans}), flush=True)
        if manifest is not None and file_sha(manifest) != binding["manifest_sha256"]:
            raise ValueError("Anonymous roster changed")
        expected = {f"{key}.npy" for key in unique}
        for role in targets:
            out = output / role if target == "all" else output
            if {p.name for p in out.glob("*.npy")} != expected:
                raise ValueError("Published coordinate roster differs")
        bind_json(output / ".complete.json", {**binding, "profile_sha256": worker.identity,
                  "rows": len(rows), "distinct_raw_sha256": len(unique),
                  "coordinate_digests": {role: sha.hexdigest() for role, sha in digests.items()}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--inputs", type=Path)
    inputs.add_argument("--raw", type=Path)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--target", choices=("all", *ROLES), default="all")
    args = parser.parse_args()
    run(args.profile.resolve(strict=True), args.inputs, args.raw, args.output, args.target)
