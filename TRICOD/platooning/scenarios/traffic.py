from dataclasses import fields

import numpy as np

from TRICOD.platooning.config import BehaviorDistribution
from TRICOD.platooning.state import Driver


def sample_driver(distribution: BehaviorDistribution, rng: np.random.Generator) -> Driver:
    return Driver(
        **{
            field.name: float(rng.uniform(*getattr(distribution, field.name)))
            for field in fields(distribution)
        })
