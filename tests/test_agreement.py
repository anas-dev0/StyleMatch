import json

import numpy as np
import pytest

from lookalike.eval import agreement as ag


def test_confusion_counts():
    m = ag.confusion([0, 1, 1, 3], [0, 2, 1, 3])
    assert m.sum() == 4 and m[0, 0] == 1 and m[1, 2] == 1 and m[1, 1] == 1 and m[3, 3] == 1


def test_kappa_hand_computed():
    # a = [0,0,1,1], b = [0,1,1,1]: observed 3/4 agree.
    # Expected agreement: P(0)=0.5*0.25 + P(1)=0.5*0.75 = 0.5. kappa = (0.75-0.5)/(1-0.5) = 0.5
    assert ag.cohen_kappa([0, 0, 1, 1], [0, 1, 1, 1], labels=(0, 1)) == pytest.approx(0.5)


def test_kappa_perfect_and_constant():
    assert ag.cohen_kappa([0, 1, 2, 3], [0, 1, 2, 3]) == pytest.approx(1.0)
    assert ag.cohen_kappa([2, 2], [2, 2]) == 1.0


def test_quadratic_weights_forgive_near_misses():
    a = [0, 1, 2, 3, 0, 3]
    near = [1, 1, 2, 3, 0, 2]  # two misses by one grade
    far = [3, 1, 2, 3, 0, 0]  # two misses by three grades
    q_near = ag.cohen_kappa(a, near, weights="quadratic")
    q_far = ag.cohen_kappa(a, far, weights="quadratic")
    assert q_near > 0.5 > q_far


def test_compare_skips_ungraded_and_unmatched(tmp_path):
    a = tmp_path / "a.jsonl"
    a.write_text(
        "\n".join(
            json.dumps({"query_id": 1, "tile": t, "grade": g, "note": ""})
            for t, g in [(1, 0), (2, 2), (3, None), (4, 3)]
        ),
        encoding="utf-8",
    )
    b = tmp_path / "b.csv"
    b.write_text("query_index,query_id,tile,grade,note\n1,1,1,0,\n1,1,2,3,\n1,1,3,1,\n1,1,5,2,\n")
    r = ag.compare(ag.load_labels(a), ag.load_labels(b))
    assert r["n"] == 2  # tile 3 has no grade in a; tiles 4 and 5 are in one file only
    assert r["raw_agreement"] == 0.5
    assert r["kappa_binary_ge2"] == pytest.approx(1.0)
    assert np.array_equal(r["confusion"].sum(axis=1), [1, 0, 1, 0])
