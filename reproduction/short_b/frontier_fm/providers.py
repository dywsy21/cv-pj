"""Compose single-partial priors with separate runtimes when needed."""

import atexit
import importlib
import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np


class _SubprocessProvider:
    def __init__(self, spec):
        # Some upstream models require incompatible Torch/CUDA extensions.
        # The worker protocol carries raw XYZ and appearance tokens only.
        self.directory = tempfile.TemporaryDirectory(prefix="frontier-prior-worker.")
        self.process = subprocess.Popen(spec["command"], cwd=spec.get("working_directory"),
                                        env=os.environ | spec.get("environment", {}),
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        text=True, encoding="utf-8")
        atexit.register(self.close)

    def __call__(self, raw_clouds, tokens):
        root = Path(self.directory.name)
        request, output = root / "request.npz", root / "output.npy"
        lengths = [len(points) for points in raw_clouds]
        offsets = np.asarray([0, *np.cumsum(lengths).tolist()], dtype=np.int64)
        try:
            np.savez(request, xyz=np.concatenate(raw_clouds), offsets=offsets, tokens=np.asarray(tokens, dtype=str))
            print(json.dumps({"input": str(request), "output": str(output)}), file=self.process.stdin, flush=True)
            reply = self.process.stdout.readline()
            if not reply:
                raise RuntimeError(f"Prior worker exited with status {self.process.poll()}")
            response = json.loads(reply)
            if "error" in response:
                raise RuntimeError(f"Prior worker reported {response['error']}")
            if response.get("output") != str(output) or response.get("objects") != len(tokens):
                raise RuntimeError("Prior worker returned a different output or batch length")
            return (np.load(output, allow_pickle=False),)
        finally:
            request.unlink(missing_ok=True)
            output.unlink(missing_ok=True)

    def close(self):
        if self.process.stdin and not self.process.stdin.closed:
            self.process.stdin.close()
        if self.process.poll() is None:
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.terminate()
                self.process.wait(timeout=10)
        if self.process.stdout and not self.process.stdout.closed:
            self.process.stdout.close()
        self.directory.cleanup()


def point_cloud_batches(value):
    if getattr(value, "ndim", None) == 3:
        return (value,)
    return tuple(value)


def create(spec, device):
    """Build priors in the order listed by the named factory and subprocess spec."""
    sources = []
    for entry in spec["sources"]:
        if "command" in entry:
            sources.append(_SubprocessProvider(entry))
        else:
            module, name = entry["factory"].rsplit(":", 1)
            factory = getattr(importlib.import_module(module), name)
            sources.append(factory(entry.get("spec", {}), device))
    if not sources:
        raise ValueError("The composite requires at least one prior producer")

    def predict(raw_clouds, tokens):
        return tuple(points for source in sources for points in point_cloud_batches(source(raw_clouds, tokens)))

    return predict
