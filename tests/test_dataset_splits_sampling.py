import numpy as np
import pytest

from astroblur.datasets import classify_patch, split_by_field


def test_split_by_field_is_disjoint_and_reproducible() -> None:
    fields = ["field-a", "field-b", "field-c", "field-d", "field-e", "field-f"]
    first = split_by_field(fields, validation_fraction=0.2, test_fraction=0.2, seed=12)
    second = split_by_field(fields, validation_fraction=0.2, test_fraction=0.2, seed=12)

    assert first == second
    assert set(first["train"]).isdisjoint(first["validation"])
    assert set(first["train"]).isdisjoint(first["test"])
    assert set(first["validation"]).isdisjoint(first["test"])
    assert set().union(*map(set, first.values())) == set(fields)


def test_split_by_field_rejects_invalid_fractions() -> None:
    with pytest.raises(ValueError):
        split_by_field(["a", "b"], validation_fraction=0.8, test_fraction=0.3)


def test_patch_classifier_distinguishes_point_source_and_background() -> None:
    background = np.ones((32, 32), dtype=np.float32)
    star = background.copy()
    star[16, 16] = 100.0

    assert classify_patch(background) == "background"
    assert classify_patch(star) == "star"
