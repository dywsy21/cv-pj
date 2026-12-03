"""Score the retained native SymmCompletion arrays after the official results are published."""

import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np

from pcn_frontier import release
from pcn_frontier.adapter import (
    COUNTS, appearances, array_sha256, as_prediction, bind_cache, get_prediction, put_prediction, read_json, sha256_file,
)
from pcn_frontier.compare import read_evaluation, validate_pair
from pcn_frontier.evaluate import score_cache, utc_now
from pcn_frontier.locked_bridge import MAPPING_COLUMNS
from pcn_frontier.selection import exclusive_execution, put_once, token_digest, verify_data


def read_parent(path, raw_sha, raw_xyz_sha, profile_sha, provider_sha):
    if path.is_symlink():
        raise ValueError("The retained parent array cannot link to another payload")
    with np.load(path, allow_pickle=False) as bundle:
        stamp = json.loads(bundle["receipt"].item())
        cloud = as_prediction(bundle["symm"])
    expected = {"raw_pcd_sha256": raw_sha, "raw_xyz_sha256": raw_xyz_sha,
                "profile_sha256": profile_sha, "provider_sha256": provider_sha}
    if (any(stamp[name] != value for name, value in expected.items())
            or stamp["cloud_sha256"]["symm"] != array_sha256(cloud)):
        raise ValueError(f"Retained native geometry changed for {raw_sha}")
    return cloud


def public_transported_rows(path):
    receipt = read_json(path / "transport-complete.json")
    mapping = path / "map.csv"
    if sha256_file(mapping) != receipt["canonical_private_mapping_sha256"]:
        raise ValueError("The original public raw-to-content map changed")
    with mapping.open(newline="", encoding="utf-8") as stream:
        table = csv.DictReader(stream)
        if tuple(table.fieldnames) != MAPPING_COLUMNS:
            raise ValueError("The public transport mapping schema changed")
        rows = list(table)
    if len(rows) != COUNTS["test"][0]:
        raise ValueError("The retained parent reference requires the full official single-view roster")
    return rows


def score(plan_path, output, workers):
    plan = read_json(plan_path)
    publication_path = Path(plan["publication_path"])
    if not publication_path.is_file():
        return None
    with exclusive_execution(output):
        publication = read_json(publication_path)
        primary = publication["original_release"]
        root = Path(plan["public_release_root"])
        original_digest = sha256_file(root / release.RELEASE_LOCK)
        if (primary["release_lock_sha256"] != original_digest
                or release.checked_file(publication["original_core_report"]) != root / "release-report.json"
                or primary["scoring_sealed_sha256"] != sha256_file(root / release.SCORES)):
            raise ValueError("The original official results have no matching published release identity")
        receipt_path = output / "descriptive-reference.json"
        if "public-release" not in primary["results"]:
            result = {"scope": "descriptive native SymmCompletion", "state": "no_published_public_predictions",
                      "original_release_sha256": original_digest, "publication_sha256": sha256_file(publication_path)}
            put_once(receipt_path, result)
            return result
        decision = read_json(root / release.RELEASE_LOCK)["tracks"]["public-release"]
        public_lock_path = release.checked_file(plan["public_selection_lock"])
        if (decision["selection_lock_sha256"] != plan["public_selection_lock"]["sha256"]
                or public_lock_path.parent != Path(decision["round_root"])):
            raise ValueError("SymmCompletion reference cache is bound to the selected public run")
        profile_path = release.checked_file(plan["worker_profile"])
        profile = read_json(profile_path)
        for source in plan["producer_assets"].values():
            release.checked_file(source)
        if profile.get("validation_parent_snapshot") or "symm" not in profile["source_order"]:
            raise ValueError("The reference must come from the raw native production worker")
        profile_sha = plan["worker_profile"]["sha256"]
        provider_sha = profile["provider"]["sha256"]
        expected = {
            "scope": "post-publication descriptive reference, no candidate or inference",
            "original_release_sha256": original_digest, "publication_sha256": sha256_file(publication_path),
            "plan_sha256": sha256_file(plan_path), "profile_sha256": profile_sha, "provider_sha256": provider_sha,
            "checkpoint_sha256": plan["producer_assets"]["symm_checkpoint"]["sha256"],
        }
        if receipt_path.is_file():
            recorded = read_json(receipt_path)
            if any(recorded[name] != value for name, value in expected.items()):
                raise ValueError("The prior descriptive result used a different release or recipe")
            for item in recorded.get("scores", {}).values():
                release.checked_file(item)
            return recorded
        locked = read_json(public_lock_path)
        data, splits, _ = verify_data(locked["dataset"])
        samples = appearances(splits, "test")
        target = release.target_path(public_lock_path.parent, "prior-s17")
        pair, published_rows = read_evaluation(target / "metrics")
        mapped = public_transported_rows(target / "transport-receipts")
        prior_dir = Path(profile["cache_root"]) / profile_sha / "parents"
        missing = sum(not (prior_dir / f"{row['raw_pcd_sha256']}.npz").is_file() for row in mapped)
        if missing:
            result = {**expected, "state": "retained_parent_cache_incomplete", "missing_objects": missing,
                      "expected_objects": COUNTS["test"][0], "new_inference_calls": 0}
            put_once(receipt_path, result)
            return result
        score_inputs = output / "retained-native-coordinates"
        bind_cache(score_inputs, {**expected, "id": "symmcompletion-retained-native16k", "input_view": 0})
        digests = []
        for index, (sample, request) in enumerate(zip(samples, mapped, strict=True)):
            old = published_rows[sample.key]
            raw = request["raw_pcd_sha256"]
            if (sample.token != request["token"] or request["file"] != f"scan-{index:04d}.pcd"
                    or raw != old["raw_partial_sha256"]):
                raise ValueError("The cached SymmCompletion input differs from the published raw roster")
            cloud = read_parent(prior_dir / f"{raw}.npz", raw, old["raw_partial_xyz_sha256"], profile_sha, provider_sha)
            fingerprint = array_sha256(cloud)
            path = sample.cache_path(score_inputs)
            if not path.is_file():
                put_prediction(score_inputs, sample, cloud)
            if array_sha256(get_prediction(score_inputs, sample)) != fingerprint:
                raise ValueError("The derived scoring cache changed the retained parent coordinates")
            digests.append((sample.token, fingerprint))
        put_once(output / "retained-input-seal.json", {**expected, "coordinates_sha256": token_digest(digests),
                                                        "objects": len(digests), "source_arrays_inferred_now": 0})
        results = output / "metrics"
        if not (results / "evaluation.json").exists():
            score_cache(data, samples, splits.overlap_keys["test"], score_inputs, results, workers,
                        lock_sha256=sha256_file(output / "retained-input-seal.json"))
        value, scored = read_evaluation(results)
        validate_pair(published_rows, scored)
        if (value["raw_inputs_gt_sha256"] != pair["raw_inputs_gt_sha256"]
                or value["predictions_sha256"] != token_digest(digests)):
            raise ValueError("The descriptive scores do not use the exact original observations and ground truth")
        result = {**expected, "state": "verified", "new_inference_calls": 0,
                  "official1200": value["summary"]["category_macro"], "strict1189": value["strict_summary"]["category_macro"],
                  "score_registered_utc": utc_now(), "scores": {name: release.file_identity(results / name)
                                                                for name in ("evaluation.json", "per_object.csv")}}
        put_once(receipt_path, result)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--wait", action="store_true")
    args = parser.parse_args()
    while True:
        if sha256_file(args.plan) != args.plan_sha256:
            raise ValueError("The preregistered descriptive reference plan changed")
        result = score(args.plan, args.output, args.workers)
        if result is not None or not args.wait:
            print(json.dumps(result or {"status": "awaiting_published_official_results", "observed_utc": utc_now()}, indent=2))
            return
        time.sleep(60)


if __name__ == "__main__":
    main()
