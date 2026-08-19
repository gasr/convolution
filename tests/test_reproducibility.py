import numpy as np

from astroblur.utils.reproducibility import seed_everything


def test_seed_everything_returns_repeatable_generator() -> None:
    first = seed_everything(123).normal(size=8)
    second = seed_everything(123).normal(size=8)
    np.testing.assert_array_equal(first, second)
