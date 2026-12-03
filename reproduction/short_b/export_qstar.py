"""Use the unchanged locked wide E10 runner for one numeric beacon and clean train-only Q*."""
import argparse
import json
from pathlib import Path
import re
from time import perf_counter

import numpy as np

from pcn_experiment.data import read_cloud
from public_worker import Predictor, SOURCE_ORDER, atomic_file, exact, file_sha, points32, read_bundle, xyz_sha


ROUND = Path("/home/behavior/pcn-cv-pj-20261125/frontier-20261126.SR7SLnoa")
WIDE = ROUND / "ops/wide-e10-native-s17.RKHLlOJF"
PROFILE = "abe3b893e90c3eb59e75bc454611e215dc11fa4d6b5a670fc1c25fdf882055e6"
WORKER = "cfbdfc0937091a5b835f6445b981e4f9c567f40214738fa361f42b68f8542167"
CHECKPOINT = "313d403d2c601c7248e53f171405f0f9c8c704591ccf11f3ef2513674ccf087a"
FIXED = "8f7fe6541f7ec6b1b0e3b6e805f4d801453618deda58f19343f72951c93ed3e7"
RECEIPT = "543487e1f37c6220f5ab7f66736c2b773afdd70e86ae24c2311deaf8b52e7bdd"
BEACON = "b070645ba60ece337551f7c889e78a5bc71cf8ac54e9f2c851ac33a75d3bb513"
TRAIN_ROOT = ROUND.parent / "data/PCN/train/partial"


def checked(array, expected):
    assert xyz_sha(points32(array)) == expected
    return array


def write_json(path, value):
    text = json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n"
    atomic_file(path, lambda stream: stream.write(text.encode()))


def verify_anchor(predict):
    assert file_sha(WIDE / "cold/scan-0000.pcd") == BEACON
    raw = read_cloud(WIDE / "cold/scan-0000.pcd")
    parents, proof = read_bundle(WIDE / "content-cache" / PROFILE / "parents" / f"{BEACON}.npz",
                                 {"profile_sha256": PROFILE, "raw_pcd_sha256": BEACON, "raw_xyz_sha256": xyz_sha(raw)})
    computed = predict.field_outputs(17, ("flow", "zero_velocity"), raw, BEACON, parents)
    slot = ROUND / "ops/registered-wide-e10-qualification/seed-17/slots" / CHECKPOINT
    row = {}
    with np.load(slot / "field-endpoints" / f"{BEACON}.npz", allow_pickle=False) as known:
        for mode, one in computed.items():
            actual = predict.mls(one)
            mls = np.load(slot / "anonymous-outputs" / f"{mode}-s17" / f"{BEACON}.npy", allow_pickle=False)
            assert exact(one, known[mode]) and exact(actual, mls)
            row[mode] = {"pre_mls_xyz_sha256": xyz_sha(one), "after_mls_xyz_sha256": xyz_sha(actual), "bitwise": True}
    return row


def signed_source(identity, row):
    token = row["token"]
    key = row["object"]
    assert re.fullmatch(r"\d{8}/[a-f0-9]+", key) and token == f"train/{key}/00"
    raw_path = TRAIN_ROOT / key / "00.pcd"
    raw_hash = file_sha(raw_path)
    assert raw_hash == row["file_sha256"]["view00.pcd"]
    raw = read_cloud(raw_path)
    paths = {role: Path(identity["input_roots"]["geo" if role == "q" else role]) / f"{token}.npy"
             for role in SOURCE_ORDER}
    clouds = {}
    for role, path in paths.items():
        assert file_sha(path) == row["file_sha256"][f"{role}.npy"]
        clouds[role] = points32(np.load(path, allow_pickle=False))
    assert xyz_sha(clouds["q"]) == row["q_xyz_sha256"]
    return raw, raw_hash, clouds


def export_objects(args, predict, identity):
    first_time = perf_counter()
    output = args.output
    output.mkdir(exist_ok=True)
    if not (output / "beacon.json").exists():
        begin = perf_counter()
        anchor = verify_anchor(predict)
        write_json(output / "beacon.json", {"content_sha256": BEACON, "frozen_source_profile_sha256": PROFILE,
                                            "checkpoint_sha256": CHECKPOINT, "roles": anchor,
                                            "seconds": perf_counter() - begin, "scope": "existing signed coordinate replay only"})
    rows, skipped = [], 0
    for index, item in enumerate(identity["inputs"], 1):
        token = item["token"]
        file = output / f"{token}.npy"
        meta = file.with_suffix(".json")
        if file.exists() and not meta.exists():
            archive = file.with_suffix(".interrupted.npy")
            if archive.exists():
                raise FileExistsError(archive)
            file.rename(archive)
        if meta.exists():
            old = json.loads(meta.read_text())
            assert file_sha(file) == old["array_file_sha256"] and old["token"] == token and old["checkpoint"] == CHECKPOINT
            rows.append(old)
            skipped += 1
            continue
        start = perf_counter()
        raw, digest, clouds = signed_source(identity, item)
        ready = perf_counter()
        roles = ("flow", "zero_velocity") if not rows else ("flow",)
        endpoints = predict.field_outputs(17, roles, raw, digest, clouds)
        solved = perf_counter()
        y = endpoints["flow"]
        atomic_file(file, lambda stream: np.save(stream, y, allow_pickle=False))
        row = {"token": token, "qstar_xyz_sha256": xyz_sha(y), "raw_sha256": digest,
               "array_file_sha256": file_sha(file), "parent_xyz_sha256": {role: xyz_sha(cloud) for role, cloud in clouds.items()},
               "zero_checked": "zero_velocity" in endpoints, "checkpoint": CHECKPOINT, "seed": 17,
               "raw_sampling_key": f"deployment/{digest}", "velocity_calls": 4,
               "seconds_field": solved - ready, "seconds_signed_load": ready - start, "seconds_wall": perf_counter() - start}
        write_json(meta, row)
        rows.append(row)
        if index in (1, 4, 8) or index % 16 == 0:
            print(json.dumps({"event": "train_exports", "objects": index, "seconds": perf_counter() - first_time,
                              "last_e4_seconds": row["seconds_field"]}), flush=True)
    write_json(output / "qstar-ready.json", {"objects": len(rows), "split": "train only", "rows": rows,
      "skipped_verified": skipped, "seconds_all_export_and_beacon": perf_counter() - first_time,
      "checkpoint_sha256": CHECKPOINT, "profile_sha256": PROFILE, "producer_source_sha256": WORKER,
      "signed_parent_input_receipt_sha256": RECEIPT, "factory_train_arrays": "historical train token coordinates with matching raw hashes",
      "qstar_bytes": sum((output / f"{r['token']}.npy").stat().st_size for r in rows)})
    print(json.dumps({"event": "finished", "objects": len(rows), "sha256": file_sha(output / "qstar-ready.json")}), flush=True)


def time_factory(args, predict, identity):
    rows = []
    for entry in identity["inputs"][:2]:
        token = entry["token"]
        raw_path = TRAIN_ROOT / entry["object"] / "00.pcd"
        start = perf_counter()
        key = file_sha(raw_path)
        assert token == f"train/{entry['object']}/00" and key == entry["file_sha256"]["view00.pcd"]
        raw = read_cloud(raw_path)
        load = perf_counter()
        clouds = predict.native_clouds(key, raw)
        generated = perf_counter()
        end = predict.field_outputs(17, ("flow",), raw, key, clouds)["flow"]
        field = perf_counter()
        after_mls = predict.mls(end)
        mls = perf_counter()
        rows.append({"input": token, "raw_sha256": key, "pre_mls_xyz_sha256": xyz_sha(end),
                     "mls_xyz_sha256": xyz_sha(after_mls), "seconds_read": load - start,
                     "seconds_native_parents": generated - load, "seconds_field_E4": field - generated,
                     "seconds_mls": mls - field, "seconds_total": mls - start})
        print(json.dumps({"event": "native_full_pipeline_calibration", **rows[-1]}), flush=True)
    assert rows[0]["raw_sha256"] != rows[1]["raw_sha256"]
    write_json(args.output / "first_cold_then_new_cad_warm.json", {"rows": rows, "field_profile": PROFILE, "seed": 17,
                  "scope": "fresh process, same hardware and two different actual train CADs, benchmark only, no factory coordinates saved",
                  "active_native_parent_rebuilds": predict.stats["native_parent_builds"]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--receipts", type=Path, required=True)
    parser.add_argument("--fixed", type=Path, required=True)
    parser.add_argument("--factory", action="store_true")
    args = parser.parse_args()
    path = WIDE / "field-profile.json"
    assert file_sha(path) == PROFILE and file_sha(WIDE / "source/public_worker.py") == WORKER
    assert file_sha(args.receipts) == RECEIPT and file_sha(args.fixed) == FIXED
    data = json.loads(args.receipts.read_text())
    assert [row["object"] for row in data["inputs"]] == args.fixed.read_text().splitlines()
    assert all(row["token"].startswith("train/") for row in data["inputs"])
    main = time_factory if args.factory else export_objects
    main(args, Predictor(path), data)
