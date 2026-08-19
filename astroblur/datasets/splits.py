"""Leakage-free dataset splits at complete-field level."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def split_by_field(
    field_ids: Sequence[str],
    validation_fraction: float = 0.15,
    test_fraction: float = 0.15,
    seed: int = 0,
) -> dict[str, tuple[str, ...]]:
    """Split unique field identifiers, never individual patches.

    The returned identifiers are sorted within each split and the assignment is
    deterministic for a given seed.
    """
    if not field_ids:
        raise ValueError("at least one field id is required")
    if not 0 <= validation_fraction < 1 or not 0 <= test_fraction < 1:
        raise ValueError("split fractions must be in [0, 1)")
    if validation_fraction + test_fraction >= 1:
        raise ValueError("validation and test fractions must leave training data")
    unique = np.array(sorted(set(field_ids)), dtype=object)
    rng = np.random.default_rng(seed)
    shuffled = unique[rng.permutation(len(unique))]
    total = len(shuffled)
    test_count = min(int(round(total * test_fraction)), max(total - 1, 0))
    validation_count = min(
        int(round(total * validation_fraction)),
        max(total - test_count - 1, 0),
    )
    test = shuffled[:test_count]
    validation = shuffled[test_count : test_count + validation_count]
    train = shuffled[test_count + validation_count :]
    return {
        "train": tuple(sorted(str(value) for value in train)),
        "validation": tuple(sorted(str(value) for value in validation)),
        "test": tuple(sorted(str(value) for value in test)),
    }
