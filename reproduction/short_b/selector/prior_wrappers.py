"""Adapt raw Hyper factories to the ordered multi-prior provider interface."""

import numpy as np


def create_native_q(spec, device):
    from frontier_hyper_native_factory import create

    hyper = create(spec, device)

    def predict(raw_clouds, tokens):
        return (hyper(raw_clouds, tokens)["q"],)

    return predict


def create_reflected_hyper(spec, device):
    from frontier_hyper_factory_v2 import create

    hyper = create(spec, device)

    def predict(raw_clouds, tokens):
        if not raw_clouds or len(raw_clouds) != len(tokens):
            raise ValueError("Expected one appearance token for each original partial")
        blocks = []
        for start in range(0, len(raw_clouds), 8):
            clouds = list(raw_clouds[start:start + 8])
            keys = list(tokens[start:start + 8])
            count = len(clouds)
            clouds.extend([clouds[-1]] * (8 - count))
            keys.extend([keys[-1]] * (8 - count))
            blocks.append(hyper(clouds, keys)[:count])
        return (np.concatenate(blocks, axis=0),)

    return predict
