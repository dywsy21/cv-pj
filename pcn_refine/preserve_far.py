"""Validation-locked secondary solver that preserves the prior's far-region hits."""

import torch

from pcn_experiment.runtime import autocast_context
from pcn_flow.model import observation_geometry, prior_points

from .model import DEFAULT_NFE, evolve, local_geometry, prior_with_features


FAR_PRESERVATION = {"version": 1, "full_speed_distance": 0.012, "frozen_distance": 0.019}


@torch.no_grad()
def predict_preserving_points(
    frozen, model, partial, valid, *, precision, backend, chunk, nfe=DEFAULT_NFE,
    gain=1.0, return_protection=False,
):
    """Scale each Euler velocity using its clean prior slot's measured-input distance."""
    if model is None or nfe == 0:
        prior = prior_points(frozen, partial, valid, precision)
        if return_protection:
            return prior, prior, prior.new_zeros(prior.shape[:2])
        return prior

    prior, global_feature = prior_with_features(frozen, partial, valid, precision)
    geometry_kwargs = {"guided": True} if getattr(model, "guided", False) else {}
    geometry = local_geometry(prior, partial, valid, backend, chunk, **geometry_kwargs)
    _, distance = observation_geometry(prior, partial, valid, backend, chunk)
    inner = FAR_PRESERVATION["full_speed_distance"]
    outer = FAR_PRESERVATION["frozen_distance"]
    gate = ((outer - distance) / (outer - inner)).clamp(0, 1)
    gate = torch.where(distance <= inner, 1.0, gate)

    def gated_velocity(position, time, source, condition):
        return model(position, time, source, condition) * gate.unsqueeze(-1)

    with autocast_context(prior.device, precision):
        condition = model.condition(global_feature, geometry, frozen.grid)
        prediction = evolve(gated_velocity, prior, condition, nfe, gain)
    # Select the source bytes explicitly for the frozen slots.
    prediction = torch.where((gate == 0).unsqueeze(-1), prior, prediction)
    if return_protection:
        return prediction, prior, gate
    return prediction
