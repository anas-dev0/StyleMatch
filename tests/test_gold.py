import sys

import numpy as np
import pandas as pd
import pytest
import yaml

from lookalike.config import load_config
from lookalike.eval import gold, pooling
from test_pooling import make_items


def test_gold_grades_maps_tiles_to_candidates():
    pool = pd.DataFrame({"query_id": [1, 1, 2], "tile": [1, 2, 1], "candidate_id": [10, 11, 10]})
    labels = pd.DataFrame({"query_id": [1, 2], "tile": [2, 1], "grade": [3, 1]})
    g = gold.gold_grades(pool, labels)
    assert g[1][11] == 3 and g[2][10] == 1
    assert np.isnan(g[1][10])  # pooled but not graded


def test_gold_grades_refuses_double_grades():
    pool = pd.DataFrame({"query_id": [1], "tile": [1], "candidate_id": [10]})
    labels = pd.DataFrame({"query_id": [1, 1], "tile": [1, 1], "grade": [3, 1]})
    with pytest.raises(ValueError):
        gold.gold_grades(pool, labels)


def test_pool_must_fit_labels():
    pool = pd.DataFrame({"query_id": [1, 1, 2], "tile": [1, 2, 1], "candidate_id": [10, 11, 10]})
    ok = pd.DataFrame({"query_id": [1, 1, 2], "tile": [1, 2, 1], "grade": [3, np.nan, 0]})
    gold.check_pool_matches_labels(pool, ok)
    short = ok.iloc[:2]  # query 2 missing
    with pytest.raises(ValueError, match=r"\[2\]"):
        gold.check_pool_matches_labels(pool, short)
    grown = pd.concat([pool, pool.iloc[[0]].assign(tile=3, candidate_id=12)])
    with pytest.raises(ValueError, match=r"\[1\]"):
        gold.check_pool_matches_labels(grown, ok)


def test_score_lists_hand_computed():
    # Query 1: judged grades {a:3, b:0, c:2}; system returns [b, a] (k=2).
    grades = {1: {100: 3.0, 101: 0.0, 102: 2.0}}
    r = gold.score_lists({1: [101, 100]}, grades, k=2)
    dcg = 0 + 3 / np.log2(3)
    ideal = 3 + 2 / np.log2(3)
    assert r["ndcg@2"][0] == pytest.approx(dcg / ideal)
    assert r["precision@2"][0] == 0.5
    assert r["mrr"][0] == 0.5
    assert r["mean_grade@2"][0] == 1.5
    assert r["unjudged@2"][0] == 0


def test_unjudged_and_null_count_as_zero():
    grades = {1: {100: 3.0, 101: np.nan}}
    r = gold.score_lists({1: [999, 101]}, grades, k=2)  # 999 not pooled, 101 null
    assert r["unjudged@2"][0] == 2
    assert r["ndcg@2"][0] == 0.0


def test_cli_scores_every_system_with_no_unjudged(tmp_path, monkeypatch):
    items = make_items()
    items.to_parquet(tmp_path / "subset.parquet")
    items.assign(split="test")[["article_id", "product_code", "split"]].to_csv(
        tmp_path / "splits.csv", index=False
    )
    rng = np.random.default_rng(0)
    d = tmp_path / "emb" / "fashionclip"
    d.mkdir(parents=True)
    np.save(d / "embeddings.npy", rng.normal(size=(len(items), 4)).astype(np.float32))
    np.save(d / "ids.npy", items.article_id.to_numpy())

    cfg = load_config("configs/eval/gold_pool.yaml")
    cfg.update(
        subset_path=str(tmp_path / "subset.parquet"),
        splits_path=str(tmp_path / "splits.csv"),
        embeddings_root=str(tmp_path / "emb"),
        pool_path=str(tmp_path / "pool.csv"),
        labels_path=str(tmp_path / "labels.csv"),
        results_path=str(tmp_path / "results" / "gold.csv"),
        mlflow_tracking_uri=f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}",
        n_queries=4,
        depth=3,
        candidates=10,
        n_boot=50,
        signals={k: cfg["signals"][k] for k in ("fashionclip", "bm25", "attributes")},
        systems={"fashionclip": ["fashionclip"], "bm25": ["bm25"], "attributes": ["attributes"]},
    )
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["x", "--config", str(path)])
    pooling.main()
    pool = pd.read_csv(tmp_path / "pool.csv")
    pool.assign(grade=pool.tile % 4)[["query_id", "tile", "grade"]].to_csv(
        tmp_path / "labels.csv", index=False
    )
    gold.main()

    res = pd.read_csv(tmp_path / "results" / "gold.csv")
    assert set(res.system) == {"fashionclip", "bm25", "attributes"}
    unjudged = res[res.metric == "unjudged@3"]["mean"]
    assert (unjudged == 0).all()  # every top-3 result is in the pool
    assert (tmp_path / "results" / "gold_paired.csv").exists()

    # Round 2: add a system, extend the judged pool, judge only the new tiles in a second file.
    v1_labels = pd.read_csv(tmp_path / "labels.csv")
    d = tmp_path / "emb" / "other"
    d.mkdir(parents=True)
    np.save(d / "embeddings.npy", rng.normal(size=(len(items), 4)).astype(np.float32))
    np.save(d / "ids.npy", items.article_id.to_numpy())
    cfg.update(
        base_pool_path=str(tmp_path / "pool.csv"),
        pool_path=str(tmp_path / "pool_v2.csv"),
        labels_path=[str(tmp_path / "labels.csv"), str(tmp_path / "labels_r2.csv")],
        results_path=str(tmp_path / "results" / "gold_v2.csv"),
        systems={**cfg["systems"], "other": ["other"]},
        signals={**cfg["signals"], "other": {"kind": "dense", "model": "other"}},
    )
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    pooling.main()
    v2 = pd.read_csv(tmp_path / "pool_v2.csv")
    kept = v2[v2["round"] == 1].merge(pool, on=["query_id", "candidate_id"])
    assert (kept.tile_x == kept.tile_y).all() and len(kept) == len(pool)
    new = v2[v2["round"] == 2]
    assert len(new) > 0
    with pytest.raises(ValueError, match="labels do not fit"):  # round 2 not judged yet
        gold.check_pool_matches_labels(v2, gold.load_all_labels(str(tmp_path / "labels.csv")))
    new.assign(grade=1)[["query_id", "tile", "grade"]].to_csv(
        tmp_path / "labels_r2.csv", index=False
    )
    gold.main()
    res = pd.read_csv(tmp_path / "results" / "gold_v2.csv")
    assert "other" in set(res.system)
    assert (res[res.metric == "unjudged@3"]["mean"] == 0).all()
    assert len(v1_labels) + len(new) == len(gold.load_all_labels(cfg["labels_path"]))
