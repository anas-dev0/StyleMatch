import sys

import numpy as np
import pandas as pd
import yaml

from lookalike.config import load_config
from lookalike.eval import pooling

TYPES = ["Shirt", "Dress", "Shoe", "Bag"]


def make_items(n_products: int = 24) -> pd.DataFrame:
    rows = []
    for p in range(n_products):
        for v in range(1 + p % 2):  # some products have two colour variants
            rows.append(
                {
                    "article_id": 1000 + 10 * p + v,
                    "product_code": p,
                    "product_type_name": TYPES[p % len(TYPES)],
                    "colour_group_name": ["Black", "Red"][v],
                    "graphical_appearance_name": "Solid",
                    "detail_desc": f"{TYPES[p % len(TYPES)].lower()} number {p}",
                }
            )
    return pd.DataFrame(rows)


def test_queries_are_one_per_product_and_cycle_through_types():
    items = make_items()
    q = pooling.select_queries(items, 8, seed=3)
    by_id = items.set_index("article_id")
    assert len(set(by_id.loc[q, "product_code"])) == 8  # never two variants of one product
    assert set(by_id.loc[q[:4], "product_type_name"]) == set(TYPES)  # every type before repeats
    assert pooling.select_queries(items, 8, seed=3) == q  # deterministic


def test_query_selection_is_prefix_stable():
    items = make_items()
    assert pooling.select_queries(items, 5, seed=7) == pooling.select_queries(items, 20, seed=7)[:5]


def test_query_selection_stops_when_products_run_out():
    items = make_items(4)
    assert len(pooling.select_queries(items, 100, seed=0)) == 4


def test_pool_merges_systems_and_keeps_best_rank():
    items = pd.DataFrame({"article_id": [1, 2, 3, 4, 5]})
    # Rankings over gallery rows; query 1 is row 0.
    a = np.array([[1, 2, -1]] + [[0, 0, 0]] * 4)
    b = np.array([[2, 3, 4]] + [[0, 0, 0]] * 4)
    pool = pooling.build_pool({"a": a, "b": b}, items, [1], depth=2, seed=0)

    assert sorted(pool.candidate_id) == [2, 3, 4]  # 5 is rank 3 of b: below depth 2
    row = pool.set_index("candidate_id")
    assert row.loc[3, "systems"] == "a;b" and row.loc[3, "best_rank"] == 1  # rank 2 in a, 1 in b
    assert row.loc[2, "systems"] == "a" and row.loc[4, "systems"] == "b"
    assert sorted(pool.tile) == [1, 2, 3]
    assert (pool.query_index == 1).all()


def test_tiles_do_not_depend_on_the_other_queries():
    items = pd.DataFrame({"article_id": [1, 2, 3, 4, 5, 6]})
    ranked = np.array([[1, 2, 3, 4], [0, 2, 3, 4], [5, 4, 3, 1]] + [[0, 1, 2, 3]] * 3)
    alone = pooling.build_pool({"s": ranked}, items, [2], depth=4, seed=1)
    together = pooling.build_pool({"s": ranked}, items, [1, 2], depth=4, seed=1)
    pick = ["candidate_id", "tile"]
    pd.testing.assert_frame_equal(
        alone[pick].reset_index(drop=True),
        together[together.query_id == 2][pick].reset_index(drop=True),
    )


def test_cli_writes_a_pool_without_the_query_product(tmp_path, monkeypatch):
    items = make_items()
    items.to_parquet(tmp_path / "subset.parquet")
    items.assign(split="test")[["article_id", "product_code", "split"]].to_csv(
        tmp_path / "splits.csv", index=False
    )
    rng = np.random.default_rng(0)
    for name in ("fashionclip", "fashionclip_text_desc"):
        d = tmp_path / "emb" / name
        d.mkdir(parents=True)
        np.save(d / "embeddings.npy", rng.normal(size=(len(items), 4)).astype(np.float32))
        np.save(d / "ids.npy", items.article_id.to_numpy())
    cfg = load_config("configs/eval/gold_pool.yaml")
    cfg.update(
        subset_path=str(tmp_path / "subset.parquet"),
        splits_path=str(tmp_path / "splits.csv"),
        embeddings_root=str(tmp_path / "emb"),
        pool_path=str(tmp_path / "pool.csv"),
        n_queries=6,
        depth=3,
        candidates=10,
        signals={k: cfg["signals"][k] for k in ("fashionclip", "text", "bm25", "attributes")},
        systems={
            "fashionclip": ["fashionclip"],
            "bm25": ["bm25"],
            "image+text": ["fashionclip", "text"],
            "attributes": ["attributes"],
        },
    )
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["pooling", "--config", str(path)])
    pooling.main()

    pool = pd.read_csv(tmp_path / "pool.csv")
    assert pool.query_id.nunique() == 6
    assert list(pool.drop_duplicates("query_id").query_index) == [1, 2, 3, 4, 5, 6]
    code = items.set_index("article_id")["product_code"]
    assert (code.loc[pool.query_id].to_numpy() != code.loc[pool.candidate_id].to_numpy()).all()
    for _, group in pool.groupby("query_id"):
        assert sorted(group.tile) == list(range(1, len(group) + 1))
        assert group.candidate_id.is_unique


def test_gold_pool_config_is_consistent():
    cfg = load_config("configs/eval/gold_pool.yaml")
    for signals in cfg["systems"].values():
        assert set(signals) <= set(cfg["signals"])
    assert cfg["candidates"] >= cfg["depth"]
    assert not str(cfg["sheets_dir"]).startswith(("gold", "splits", "results"))  # never in git
