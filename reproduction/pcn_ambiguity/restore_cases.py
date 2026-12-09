"""Join the distributed prediction arrays to the original PCN input and complete reference."""

import argparse
import csv
import hashlib
from pathlib import Path
from shutil import copyfile

import numpy as np
from pcn_frontier import adapter


def restore(bundle, data, output):
    with (bundle / "draw-index.csv").open(newline="") as source:
        index = {(r["token"], r["model"], int(r["slice_index"])): r for r in csv.DictReader(source)}
    with (bundle / "low-f-score.csv").open(newline="") as source:
        rows = list(csv.DictReader(source))
    if len(index) != len(rows) * 16:
        raise ValueError("Expected eight indexed predictions for each model and object")
    for row in rows:
        sample = adapter.Sample.parse(row["token"])
        raw = adapter.load_partial(data, sample)
        gt = adapter.load_complete(data, sample)
        seed_bytes = hashlib.blake2b(f"17/{sample.token}".encode(), digest_size=4).digest()
        rng = np.random.RandomState(int.from_bytes(seed_bytes, "little"))
        rng.uniform(0, 1)
        indices = rng.permutation(len(raw))[:2048]
        points = np.zeros((2048, 3), dtype="<f4")
        points[:len(indices)] = raw[indices]
        case = output / sample.key
        case.mkdir(parents=True, exist_ok=True)
        for name, value, check in (("partial_raw", raw, "raw_xyz_sha256"), ("gt", gt, "gt_xyz_sha256"),
                                   ("input", points, "input_xyz_sha256")):
            if adapter.array_sha256(value) != row[check]:
                raise ValueError(f"Coordinate hash mismatch for {sample.token}: {name}")
            np.save(case / f"{name}.npy", value, allow_pickle=False)
        for model in ("hyper-pcn", "simba"):
            path = bundle / "predictions" / sample.key / (model + ".npy")
            draws = np.load(path, mmap_mode="r", allow_pickle=False)
            if draws.shape != (8, 16384, 3) or draws.dtype != np.dtype("<f4"):
                raise ValueError(f"Wrong array format for {path}")
            for i, draw in enumerate(draws):
                if adapter.array_sha256(draw) != index[sample.token, model, i]["prediction_xyz_sha256"]:
                    raise ValueError(f"Draw {i} does not match its manifest: {path}")
            copyfile(path, case / path.name)
    print(f"Restored and verified inputs, GT and both models' eight draws for {len(rows)} objects")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("bundle", type=Path, help="Extracted release directory containing draw-index.csv")
    cli.add_argument("data", type=Path, help="PCN directory with test/partial and test/complete")
    cli.add_argument("output", type=Path, help="Destination case directory")
    args = cli.parse_args()
    restore(args.bundle, args.data, args.output)
