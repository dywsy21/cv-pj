"""Move blind validation inputs to a private remote model worker."""

import argparse
import csv
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile


def fingerprint(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_bytes())


def entries(manifest):
    rows = list(csv.DictReader(manifest.decode("utf-8").splitlines()))
    if not rows or not all(
        set(row) == {"file", "raw_pcd_sha256"} and re.fullmatch(r"scan-[0-9]{4}\.pcd", row["file"])
        and re.fullmatch(r"[0-9a-f]{64}", row["raw_pcd_sha256"])
        for row in rows
    ):
        raise ValueError("Remote rehearsal accepts only anonymous file aliases and content SHA-256")
    return [(row["file"], row["raw_pcd_sha256"]) for row in rows]


def publish(path, contents):
    if not path.is_file():
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            pending = Path(stream.name)
            try:
                stream.write(contents)
                stream.flush()
                os.fsync(stream.fileno())
                os.link(pending, path)
            finally:
                pending.unlink(missing_ok=True)
    if path.is_symlink() or path.read_bytes() != contents:
        raise ValueError(f"Published remote transport bytes changed at {path.name}")


def transmit(profile, inputs, output):
    manifest = inputs.read_bytes()
    rows = entries(manifest)
    request = BytesIO()
    with ZipFile(request, "w", ZIP_DEFLATED) as archive:
        archive.writestr("inputs.csv", manifest)
        for name, expected in rows:
            raw = (inputs.parent / name).read_bytes()
            if hashlib.sha256(raw).hexdigest() != expected:
                raise ValueError("Anonymous scan bytes changed before transport")
            archive.writestr(name, raw)
    argv = [*profile["ssh"], shlex.join(profile["remote_command"])]
    reply = subprocess.run(argv, input=request.getvalue(), stdout=subprocess.PIPE, check=True).stdout
    output.mkdir(parents=True, exist_ok=True)
    required = {f"{digest}.npy" for _, digest in rows} | {profile["receipt"], "worker.openat.log", "transport.json"}
    with ZipFile(BytesIO(reply)) as archive:
        if set(archive.namelist()) != required:
            raise ValueError("The remote worker did not return exactly the declared anonymized outputs")
        for name in sorted(required):
            publish(output / name, archive.read(name))


def serve(profile_path, expected_sha):
    if fingerprint(profile_path) != expected_sha:
        raise ValueError("Remote transport configuration changed")
    profile = read_json(profile_path)
    if fingerprint(Path(__file__)) != profile["runner_sha256"]:
        raise ValueError("Remote transport source changed")
    profile_file, frozen_file = Path(profile["worker_specification"]), Path(profile["frozen_dependencies"])
    if fingerprint(profile_file) != profile["worker_specification_sha256"] or fingerprint(frozen_file) != profile["frozen_dependencies_sha256"]:
        raise ValueError("Remote worker configuration changed")
    for filename, expected in read_json(frozen_file).items():
        if fingerprint(Path(filename)) != expected:
            raise ValueError(f"Frozen remote model dependency changed: {filename}")
    config = read_json(profile_file)
    root = Path(profile["root"])
    staged, output = root / "opaque/raw", root / "opaque/output"
    staged.mkdir(parents=True, exist_ok=True)
    output.mkdir(exist_ok=True)
    manifest = staged / "inputs.csv"
    with ZipFile(BytesIO(sys.stdin.buffer.read())) as archive:
        contents = archive.read("inputs.csv")
        rows = entries(contents)
        if set(archive.namelist()) != {"inputs.csv", *(name for name, _ in rows)}:
            raise ValueError("Remote transport received extra input files")
        publish(manifest, contents)
        for name, expected in rows:
            raw = archive.read(name)
            if hashlib.sha256(raw).hexdigest() != expected:
                raise ValueError("Remote scan bytes disagree with the anonymous manifest")
            publish(staged / name, raw)
    trace, log = root / "worker.openat.log", root / "worker.log"
    if not (output / profile["receipt"]).is_file():
        import time

        attempt = root / f"worker-{time.time_ns()}.openat.log"
        argv = [*config["command"], "--inputs", str(manifest), "--output", str(output)]
        try:
            with log.open("ab") as stream:
                subprocess.run(
                    ["/usr/bin/strace", "-f", "-ttt", "-qq", "-s", "4096", "-e", "trace=execve,openat,openat2",
                     "-o", str(attempt), *argv],
                    stdin=subprocess.DEVNULL, stdout=stream, stderr=stream, cwd=root / "opaque",
                    env={"PATH": os.defpath, "PYTHONDONTWRITEBYTECODE": "1", **config["environment"]}, check=True,
                )
        finally:
            if attempt.is_file():
                with trace.open("ab") as stream:
                    stream.write(attempt.read_bytes())
    required = {f"{digest}.npy" for _, digest in rows} | {profile["receipt"]}
    receipt = {
        "worker_specification_sha256": profile["worker_specification_sha256"],
        "frozen_dependencies_sha256": profile["frozen_dependencies_sha256"],
        "received_anonymous_manifest_sha256": fingerprint(manifest), "worker_openat_sha256": fingerprint(trace),
        "opaque_outputs_sha256": {name: fingerprint(output / name) for name in sorted(required)},
    }
    with ZipFile(sys.stdout.buffer, "w", ZIP_DEFLATED) as archive:
        for name in sorted(required):
            archive.write(output / name, name)
        archive.write(trace, "worker.openat.log")
        archive.writestr("transport.json", json.dumps(receipt, indent=2, sort_keys=True) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--serve-profile-sha256")
    args = parser.parse_args()
    if args.serve_profile_sha256:
        serve(args.profile, args.serve_profile_sha256)
    else:
        if args.inputs is None or args.output is None:
            parser.error("--inputs and --output are required for transport")
        transmit(read_json(args.profile), args.inputs, args.output)


if __name__ == "__main__":
    main()
