"""Compose a frozen selector with live single-partial upstream predictors."""

from concurrent.futures import ThreadPoolExecutor
import importlib
from pathlib import Path

import numpy as np

from selector import Selection, Selector


def _array(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _factory(config, device):
    module, name = config["factory"].rsplit(":", 1)
    return getattr(importlib.import_module(module), name)(config.get("spec", {}), device)


def create(spec, device):
    """Provide selected Q followed by the requested unchanged conditioning priors."""

    from frontier_fm.providers import create as create_sources

    model = Selector(Path(spec["checkpoint"]))
    recipe = Selection(**spec["recipe"])
    use_native = model.metadata.get("use_native", False)
    native_source = _factory(spec["native_hyper"], device) if use_native else None
    other_sources = create_sources({"sources": spec["sources"]}, device) if spec["sources"] else None
    condition_indices = tuple(spec.get("flow_source_indices", ()))
    workers = int(spec.get("workers", 1))
    source_count = len(model.metadata["parent_names"])
    if not 1 <= workers <= 16 or any(i < 0 or i >= source_count for i in condition_indices):
        raise ValueError("Unexpected selector provider worker or conditioning index")

    def predict(raw_clouds, tokens):
        raw_clouds = tuple(_array(raw) for raw in raw_clouds)
        if not raw_clouds or len(raw_clouds) != len(tokens):
            raise ValueError("Expected one appearance token per original raw partial")
        parents = tuple(_array(clouds) for clouds in other_sources(raw_clouds, tokens)) if other_sources else ()
        features = None
        if use_native:
            from selector import NativeFeatures

            packet = native_source(raw_clouds, tokens)
            parents = (_array(packet["q"]), *parents)
            features = tuple(NativeFeatures(*fields) for fields in zip(
                _array(packet["xyz"]), _array(packet["feat"]),
                _array(packet["global_feat"]), _array(packet["point2patch"]),
                strict=True,
            ))
        if len(parents) != source_count or any(
            cloud.shape != (len(raw_clouds), 16384, 3) or cloud.dtype != np.float32 or not np.isfinite(cloud).all()
            for cloud in parents
        ):
            raise ValueError("Unexpected ordered prior array returned to the frozen point selector")

        def select(index):
            raw = raw_clouds[index]
            ordered = [prior[index] for prior in parents]
            if features is None:
                return model.predict(raw, ordered, recipe)[0]
            return model.predict(raw, ordered, recipe, features[index])[0]

        with ThreadPoolExecutor(max_workers=workers) as executor:
            output = np.stack(list(executor.map(select, range(len(raw_clouds)))))
        return (output, *(parents[i] for i in condition_indices))

    return predict
