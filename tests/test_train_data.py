from collections import Counter

import numpy as np
import pandas as pd
import pytest

from lookalike.train.groups import group_summary, training_groups
from lookalike.train.sampler import pk_batches


def items():
    return pd.DataFrame(
        {
            "article_id": [1, 2, 3, 4, 5, 6, 7],
            "product_type_name": ["Top", "Top", "Top", "Dress", "Dress", "Shoe", "Top"],
            "colour_group_name": ["Black", "Black", "Red", "Blue", "Blue", "Black", None],
            "graphical_appearance_name": ["Solid"] * 6 + ["Solid"],
        }
    )


def test_groups_keep_grade3_groups_of_two_or_more():
    kept, labels = training_groups(items())
    # (Top, Black, Solid) = {1, 2}; (Dress, Blue, Solid) = {4, 5}; 3 and 6 are alone; 7 has a gap
    assert sorted(kept.article_id) == [1, 2, 4, 5]
    by_id = dict(zip(kept.article_id, labels, strict=True))
    assert by_id[1] == by_id[2] != by_id[4] == by_id[5]
    assert group_summary(labels) == {
        "n_items": 4,
        "n_groups": 2,
        "median_group_size": 2.0,
        "max_group_size": 2,
    }


def labels_fixture():
    # 10 groups of uneven sizes: 1, 2, ..., 10 items
    return np.repeat(np.arange(10), np.arange(1, 11))


def test_pk_batches_shape_and_distinct_groups():
    labels = labels_fixture()
    batches = pk_batches(labels, p=4, k=3, seed=0, epoch=0)
    assert batches
    for b in batches:
        assert len(b) == 12
        counts = Counter(labels[b])
        assert len(counts) == 4 and set(counts.values()) == {3}  # 4 groups x 3 items


def test_pk_batches_cover_most_items_and_are_seeded():
    # Many groups of 2-6 items, like the real data (few groups are much larger than K).
    labels = np.repeat(np.arange(40), np.tile([2, 3, 4, 5, 6], 8))
    a = pk_batches(labels, 4, 3, seed=1, epoch=2)
    assert a == pk_batches(labels, 4, 3, seed=1, epoch=2)  # same seed and epoch: same batches
    assert a != pk_batches(labels, 4, 3, seed=1, epoch=3)  # next epoch: new order
    seen = {i for b in a for i in b}
    assert len(seen) >= 0.8 * len(labels)


def test_pk_batches_needs_enough_groups():
    with pytest.raises(ValueError):
        pk_batches(np.array([0, 0, 1, 1]), p=3, k=2, seed=0)
