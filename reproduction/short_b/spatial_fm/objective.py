"""Use the same target and endpoint loss as the matched six-source local field."""

from dataclasses import dataclass

from frontier_fm.objective import training_loss as matched_loss


@dataclass(frozen=True)
class Objective:
    backend: str = "triton"
    precision: str = "bfloat16"
    knn_chunk: int = 1024
    noise: float = .0006
    bridge_noise: float = .0006
    coverage_mix: float = .5
    plane_mix: float = .9
    transport_target: float = 0.
    early_weight: float = .35
    rollout_nfe: int = 2
    endpoint_weight: float = 2.
    recall_weight: float = .56
    recall_neighbor_weight: float = .25
    tail_weight: float = 0.
    f_weight: float = .75
    velocity_weight: float = 1.
    smoothness: float = .014
    cross_view_weight: float = .1


class BoundObservation:
    def __init__(self, field, prior, partial, valid, sources):
        self.field = field
        self.config = field.config
        self.inputs = (prior, partial, valid, sources)

    def condition(self, geometry):
        return self.field.condition(geometry, *self.inputs)

    def __call__(self, x, time, q, condition):
        return self.field(x, time, q, condition)


def training_loss(model, prior, partial, valid, sources, gt, recipe, generator, *, alternate, f_temperature):
    bound = BoundObservation(model, prior, partial, valid, sources)
    return matched_loss(bound, prior, partial, valid, sources, gt, recipe, generator,
                        alternate=alternate, f_temperature=f_temperature)
